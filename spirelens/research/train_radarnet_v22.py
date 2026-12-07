#!/usr/bin/env python3
"""RadarNet v2.2 + ArrivalHPHead v2.2 Two-Stage GPU Training & Bare-Model D1-D7 Acceptance Gate Suite.

Extends v2.1 with shared production feature builders (imports RadarFeatureBuilder,
RadarNetV21, RadarNetV21Config, ArrivalHPHead directly from spirelens/server):
  - Adds potion_policy conditioning (0=nopot, 1=natural, 2=all_in) gated by has_potions > 0.
  - Warm-starts cleanly from RadarNet_v21_PRETRAIN_6CHAR.pt (zero-init on new 16-d policy cols).
  - Supervises paired 3-arm CRN potion-policy deltas without assuming a universal order of strategies.
  - Enforces exact card_total_cnts split invariance (< 1e-4) on ALL 6 characters (fixing IRONCLAD
    and NECROBINDER from 0.011/0.036 down to < 1e-4).
  - Evaluates bare-model holdout gates D1-D7 + SHA-256 hashes + side-by-side comparison vs v2.1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

# Import the production model and feature builders.
_THIS_DIR = Path(__file__).resolve().parent
for _cand in (_THIS_DIR.parent / "server", _THIS_DIR / "server", _THIS_DIR):
    if (_cand / "radar_model.py").is_file() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from radar_dataset import (
    ACT_ENCOUNTERS,
    ACT_NAMES,
    CARD_STATIC_DIM_V21,
    ENCOUNTERS_24,
    POTION_STATIC_DIM_V21,
    RELIC_STATIC_DIM_V21,
    RadarFeatureBuilder,
    arrival_features,
    collate_radar_batch,
    load_radar_records,
)
from radar_model import (
    ARRIVAL_FEAT_DIM,
    ArrivalHPHead,
    RadarNetV21,
    RadarNetV21Config,
    count_parameters,
)

_RISKY_UPG_KWS = {"Innate", "Exhaust", "Ethereal", "Unplayable", "Eternal"}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return 0.0
    sa, sb = float(np.std(a)), float(np.std(b))
    if sa < 1e-8 or sb < 1e-8:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    if len(probs) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        m = (probs >= lo) & (probs <= hi if b == n_bins - 1 else probs < hi)
        if np.any(m):
            ece += (float(np.sum(m)) / n) * abs(float(np.mean(probs[m])) - float(np.mean(targets[m])))
    return float(ece)


def build_strict_dom_upgrades(builder: RadarFeatureBuilder) -> set[str]:
    out: set[str] = set()
    for cname, levels in builder.card_levels_by_name.items():
        if len(levels) < 2:
            continue
        lv0, lv1 = levels[0], levels[1]
        if int(lv0.get("max_upgrade_level", 0) or 0) < 1:
            continue
        c0 = float(lv0.get("energy_cost", 0) or 0)
        c1 = float(lv1.get("energy_cost", 0) or 0)
        kw0 = set(lv0.get("keywords", ()))
        kw1 = set(lv1.get("keywords", ()))
        if c1 <= c0 and not ((kw1 - kw0) & _RISKY_UPG_KWS):
            out.add(cname)
    return out


def extract_targets_v22(
    rec: dict[str, Any],
    enc_to_idx: dict[str, int],
    n_encounters: int = 36,
) -> dict[str, np.ndarray]:
    E = int(n_encounters)
    mask = np.zeros(E, dtype=np.float32)
    surv_mask = np.zeros(E, dtype=np.float32)
    p_death = np.zeros(E, dtype=np.float32)
    surv_mean_hp = np.zeros(E, dtype=np.float32)
    surv_p10_hp = np.zeros(E, dtype=np.float32)
    surv_p50_hp = np.zeros(E, dtype=np.float32)
    surv_p90_hp = np.zeros(E, dtype=np.float32)
    mean_pots = np.zeros(E, dtype=np.float32)
    exp_rem_hp_frac = np.zeros(E, dtype=np.float32)

    max_hp = max(1.0, float(rec.get("max_hp", 80)))
    for enc_nm, t in (rec.get("targets") or {}).items():
        idx = enc_to_idx.get(enc_nm)
        if idx is None or idx >= E:
            continue
        outcomes = t["outcome_k"]
        hp_ends = t["hp_end_k"]
        pots_k = t["pots_used_k"]
        valid_idx = [j for j, o in enumerate(outcomes) if o in (1, 2)]
        if not valid_idx:
            continue
        mask[idx] = 1.0
        hp_fork = int(t["hp_fork"])
        n_wiped = sum(1 for j in valid_idx if outcomes[j] == 2)
        p_death[idx] = float(n_wiped) / float(len(valid_idx))
        mean_pots[idx] = float(sum(pots_k[j] for j in valid_idx)) / float(len(valid_idx))

        rem_vals = [max(0.0, min(1.0, float(hp_ends[j]) / max_hp)) if outcomes[j] == 1 else 0.0 for j in valid_idx]
        exp_rem_hp_frac[idx] = float(sum(rem_vals)) / float(len(valid_idx))

        surv_losses = [max(0, hp_fork - int(hp_ends[j])) for j in valid_idx if outcomes[j] == 1]
        if surv_losses:
            surv_mask[idx] = 1.0
            arr = np.asarray(surv_losses, dtype=np.float32)
            surv_mean_hp[idx] = float(np.mean(arr))
            surv_p10_hp[idx] = float(np.quantile(arr, 0.10))
            surv_p50_hp[idx] = float(np.quantile(arr, 0.50))
            surv_p90_hp[idx] = float(np.quantile(arr, 0.90))

    return {
        "mask": mask,
        "surv_mask": surv_mask,
        "p_death": p_death,
        "surv_mean_hp": surv_mean_hp,
        "surv_p10_hp": surv_p10_hp,
        "surv_p50_hp": surv_p50_hp,
        "surv_p90_hp": surv_p90_hp,
        "mean_pots": mean_pots,
        "exp_rem_hp_frac": exp_rem_hp_frac,
    }


def random_split_token_augment(enc: dict[str, np.ndarray], rng: random.Random) -> dict[str, np.ndarray]:
    cnts = enc["card_cnts"]
    multi = [i for i in range(len(cnts)) if cnts[i] >= 2.0]
    if not multi:
        return enc
    pick = rng.choice(multi)
    c_old = float(cnts[pick])
    out = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in enc.items()}
    out["card_cnts"] = np.append(out["card_cnts"], np.float32(1.0))
    out["card_cnts"][pick] = np.float32(c_old - 1.0)
    out["card_ids"] = np.append(out["card_ids"], out["card_ids"][pick])
    out["card_upgs"] = np.append(out["card_upgs"], out["card_upgs"][pick])
    out["card_enchs"] = np.append(out["card_enchs"], out["card_enchs"][pick])
    out["card_total_cnts"] = np.append(out["card_total_cnts"], out["card_total_cnts"][pick])
    out["card_static"] = np.concatenate([out["card_static"], out["card_static"][pick : pick + 1]], axis=0)
    return out


def collate_v22(items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    out = collate_radar_batch(items)
    if "exp_rem_hp_frac" in items[0]:
        out["exp_rem_hp_frac"] = torch.from_numpy(np.stack([x["exp_rem_hp_frac"] for x in items], axis=0))
    return out


class RadarDatasetV22(Dataset):
    def __init__(
        self,
        records: list[dict[str, Any]],
        builder: RadarFeatureBuilder,
        strict_dom_upgrades: set[str],
        encounters: list[str],
        split_augment_prob: float = 0.0,
    ):
        self.records = records
        self.builder = builder
        self.encounters = list(encounters)
        self.enc_to_idx = {e: i for i, e in enumerate(self.encounters)}
        self.split_augment_prob = float(split_augment_prob)
        self._aug_rng = random.Random(20261207)

        self.encoded = [builder.encode_state(r) for r in records]
        self.targets = [extract_targets_v22(r, self.enc_to_idx, len(self.encounters)) for r in records]
        self.state_id_to_idx = {r["state_id"]: i for i, r in enumerate(records)}

        self.cf_pairs: list[tuple[int, int]] = []
        self.strict_relic_pairs: list[tuple[int, int]] = []
        self.upgrade_pairs: list[tuple[int, int, int]] = []
        self.hp_ladder_pairs: list[tuple[int, int]] = []
        self.potion_policy_triples: list[tuple[int, int, int]] = []  # (nopot, natural, all_in)

        quartet_buckets: dict[str, dict[str, int]] = {}
        hp_buckets: dict[str, list[tuple[int, int]]] = defaultdict(list)
        pot_pol_buckets: dict[str, dict[int, int]] = defaultdict(dict)

        for i, r in enumerate(records):
            cf_t = str(r.get("cf_type", ""))
            bid = r.get("base_state_id")
            if bid and bid in self.state_id_to_idx:
                bi = self.state_id_to_idx[bid]
                self.cf_pairs.append((bi, i))
                if cf_t == "upgrade_crn":
                    uc = str(r.get("upgraded_card", ""))
                    sdom = int(r.get("strict_dom_upgrade", 1 if uc in strict_dom_upgrades else 0))
                    self.upgrade_pairs.append((bi, i, sdom))
                elif cf_t == "relic_add":
                    if str(bid).endswith("_crnbase") or str(bid).endswith("_rel_base"):
                        self.strict_relic_pairs.append((bi, i))

            qid = r.get("synergy_group_id")
            qrole = r.get("synergy_role")
            if qid and qrole:
                quartet_buckets.setdefault(str(qid), {})[str(qrole)] = i

            hgid = r.get("hp_ladder_group_id")
            if hgid:
                hp_buckets[str(hgid)].append((int(r.get("hp", 0)), i))
            elif cf_t in ("act3_hp80", "act3_hp100") and bid:
                hp_buckets[f"v20_a3_{bid}"].append((int(r.get("hp", 0)), i))

            pgid = r.get("potion_policy_group_id")
            if pgid is not None and "potion_policy" in r:
                pot_pol_buckets[str(pgid)][int(r["potion_policy"])] = i

        self.synergy_quartets: list[tuple[int, int, int, int]] = []
        for bkt in quartet_buckets.values():
            if all(k in bkt for k in ("base", "a", "b", "ab")):
                self.synergy_quartets.append((bkt["base"], bkt["a"], bkt["b"], bkt["ab"]))

        for rows in hp_buckets.values():
            rows.sort(key=lambda x: x[0])
            for a_idx in range(len(rows)):
                for b_idx in range(a_idx + 1, len(rows)):
                    if rows[b_idx][0] > rows[a_idx][0]:
                        self.hp_ladder_pairs.append((rows[a_idx][1], rows[b_idx][1]))

        for pb in pot_pol_buckets.values():
            if 0 in pb and 1 in pb and 2 in pb:
                self.potion_policy_triples.append((pb[0], pb[1], pb[2]))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        enc = self.encoded[idx]
        if self.split_augment_prob > 0.0 and self._aug_rng.random() < self.split_augment_prob:
            enc = random_split_token_augment(enc, self._aug_rng)
        item = dict(enc)
        item.update(self.targets[idx])
        item["idx"] = idx
        return item


def warm_start_v21_into_v22(model: RadarNetV21, src_sd: dict[str, torch.Tensor], device: torch.device) -> None:
    """Load v2.1 (or v2.2) checkpoint into v2.2 cleanly; zero-pad new 16-d potion_policy_emb input cols."""
    cur = model.state_dict()
    loaded_exact = 0
    expanded = 0
    missing = set(cur).difference(src_sd, {"potion_policy_emb.weight"})
    if missing or set(src_sd) - set(cur):
        raise ValueError(f"Incompatible warm start, missing={sorted(missing)} unexpected={sorted(set(src_sd) - set(cur))}")
    with torch.no_grad():
        for k, v in src_sd.items():
            vt = v.to(device=device, dtype=cur[k].dtype)
            if cur[k].shape == vt.shape:
                cur[k].copy_(vt)
                loaded_exact += 1
            elif k == "run_proj.0.weight" and cur[k].shape[0] == vt.shape[0] and cur[k].shape[1] == vt.shape[1] + 16:
                cur[k].zero_()
                cur[k][:, : vt.shape[1]].copy_(vt)
                expanded += 1
            else:
                raise ValueError(f"Incompatible warm start shape for {k}: {vt.shape} vs {cur[k].shape}")
        if model.potion_policy_emb is not None and "potion_policy_emb.weight" not in src_sd:
            torch.nn.init.normal_(model.potion_policy_emb.weight, mean=0.0, std=0.05)
            model.potion_policy_emb.weight[1].zero_()  # policy=1 (natural) starts identical to v2.1
    model.load_state_dict(cur, strict=True)
    print(f"[WARM-START] loaded_exact={loaded_exact} expanded_run_proj={expanded}", flush=True)


@torch.no_grad()
def predict_dataset(model: RadarNetV21, ds: RadarDatasetV22, device: torch.device, batch_size: int = 256) -> dict[str, np.ndarray]:
    model.eval()
    keys = ("death_logit_raw", "p_death", "surv_mean_hp", "surv_p10_hp", "surv_p50_hp", "surv_p90_hp", "mean_pots", "exp_rem_hp_frac")
    outs: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())
    for off in range(0, len(ds), batch_size):
        items = [ds[i] for i in range(off, min(len(ds), off + batch_size))]
        batch = collate_v22(items)
        bdev = {k: v.to(device, non_blocking=True) for k, v in batch.items() if torch.is_tensor(v)}
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            o = model(bdev)
        for k in keys:
            outs[k].append(o[k].float().cpu().numpy())
    return {k: np.concatenate(v, axis=0) for k, v in outs.items()}


def fit_death_temperatures_2d(model: RadarNetV21, val_ds: RadarDatasetV22, device: torch.device) -> tuple[list[float], list[list[float]]]:
    preds = predict_dataset(model, val_ds, device)
    logits = preds["death_logit_raw"]
    masks = np.stack([t["mask"] for t in val_ds.targets], axis=0)
    y_pd = np.stack([t["p_death"] for t in val_ds.targets], axis=0)
    act_ids = np.array([int(e["act_id"]) % 4 for e in val_ds.encoded], dtype=np.int64)
    E = logits.shape[1]

    def _fit_1(lg: np.ndarray, yt: np.ndarray) -> float:
        best_t, best_nll = 1.0, 1e9
        for t in np.linspace(0.45, 2.60, 44):
            p = np.clip(1.0 / (1.0 + np.exp(-np.clip(lg / t, -20.0, 20.0))), 1e-6, 1.0 - 1e-6)
            nll = -float(np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p)))
            if nll < best_nll:
                best_nll, best_t = nll, float(t)
        return round(best_t, 3)

    temps_1d: list[float] = []
    for ei in range(E):
        m = masks[:, ei] > 0.5
        temps_1d.append(_fit_1(logits[m, ei], y_pd[m, ei]) if int(m.sum()) >= 20 else 1.0)

    temps_2d: list[list[float]] = []
    for a in range(4):
        row_t: list[float] = []
        for ei in range(E):
            m = (masks[:, ei] > 0.5) & (act_ids == a)
            row_t.append(_fit_1(logits[m, ei], y_pd[m, ei]) if int(m.sum()) >= 25 else temps_1d[ei])
        temps_2d.append(row_t)

    with torch.no_grad():
        model.death_temp.copy_(torch.tensor(temps_1d, dtype=torch.float32, device=device))
        model.death_temp_2d.copy_(torch.tensor(temps_2d, dtype=torch.float32, device=device))
    return temps_1d, temps_2d


def compute_structured_step_loss_v22(
    model: RadarNetV21,
    bdev: dict[str, torch.Tensor],
    tr_ds: RadarDatasetV22,
    pair_rng: random.Random,
    device: torch.device,
    step_idx: int,
) -> torch.Tensor:
    out = model(bdev)
    m = bdev["mask"]
    sm = bdev["surv_mask"]
    m_den = m.sum().clamp(min=1.0)
    sm_den = sm.sum().clamp(min=1.0)

    l_death = (F.binary_cross_entropy_with_logits(out["death_logit_raw"], bdev["p_death"], reduction="none") * m).sum() / m_den
    l_mean = (F.smooth_l1_loss(out["surv_mean_hp"] / 15.0, bdev["surv_mean_hp"] / 15.0, reduction="none", beta=0.25) * sm).sum() / sm_den
    l_p10 = (F.smooth_l1_loss(out["surv_p10_hp"] / 15.0, bdev["surv_p10_hp"] / 15.0, reduction="none", beta=0.25) * sm).sum() / sm_den
    l_p50 = (F.smooth_l1_loss(out["surv_p50_hp"] / 15.0, bdev["surv_p50_hp"] / 15.0, reduction="none", beta=0.25) * sm).sum() / sm_den
    l_p90 = (F.smooth_l1_loss(out["surv_p90_hp"] / 15.0, bdev["surv_p90_hp"] / 15.0, reduction="none", beta=0.25) * sm).sum() / sm_den
    l_pots = (F.smooth_l1_loss(out["mean_pots"], bdev["mean_pots"], reduction="none", beta=0.20) * m).sum() / m_den
    l_rem = (F.smooth_l1_loss(out["exp_rem_hp_frac"], bdev["exp_rem_hp_frac"], reduction="none", beta=0.05) * m).sum() / m_den

    cur_hp = (bdev["global_f"][:, 0:1] * 100.0).clamp(min=1.0)
    low_hp_w = torch.where(cur_hp <= 45.0, torch.full_like(cur_hp, 2.5), torch.ones_like(cur_hp))
    l_trunc = (F.relu(out["surv_p90_hp"] - (cur_hp - 1.5)) / 12.0 * low_hp_w * m).sum() / m_den

    pred_risk = (out["p_death"] * 100.0 + (1.0 - out["p_death"]) * out["surv_mean_hp"]) / 25.0
    true_risk = (bdev["p_death"] * 100.0 + (1.0 - bdev["p_death"]) * bdev["surv_mean_hp"]) / 25.0
    rm = m * sm
    pr24, tr24, m24 = pred_risk[:, :24], true_risk[:, :24], rm[:, :24]
    pair_m = m24.unsqueeze(2) * m24.unsqueeze(1)
    l_rank = (F.smooth_l1_loss(pr24.unsqueeze(2) - pr24.unsqueeze(1), tr24.unsqueeze(2) - tr24.unsqueeze(1), reduction="none", beta=0.20) * pair_m).sum() / pair_m.sum().clamp(min=1.0)

    loss = 2.5 * l_death + 1.2 * l_mean + 0.65 * (l_p10 + l_p50 + l_p90) + 0.45 * l_pots + 1.8 * l_rem + 1.35 * l_rank + 3.0 * l_trunc

    # 1. D1: HP Ladder Monotonicity + Paired Delta
    if tr_ds.hp_ladder_pairs and (step_idx % 2 == 0):
        k_h = min(32, len(tr_ds.hp_ladder_pairs))
        h_items = []
        for lo_i, hi_i in pair_rng.sample(tr_ds.hp_ladder_pairs, k_h):
            h_items.extend([tr_ds[lo_i], tr_ds[hi_i]])
        hb = {k: v.to(device, non_blocking=True) for k, v in collate_v22(h_items).items() if torch.is_tensor(v)}
        ho = model(hb)
        hm = hb["mask"][0::2] * hb["mask"][1::2]
        hm_den = hm.sum().clamp(min=1.0)
        l_h_mono = (
            F.relu(ho["p_death"][1::2] - ho["p_death"][0::2]).mean()
            + F.relu(ho["exp_rem_hp_frac"][0::2] - ho["exp_rem_hp_frac"][1::2]).mean()
        )
        dp_h = ho["p_death"][1::2] - ho["p_death"][0::2]
        dt_h = hb["p_death"][1::2] - hb["p_death"][0::2]
        dr_h = ho["exp_rem_hp_frac"][1::2] - ho["exp_rem_hp_frac"][0::2]
        drt_h = hb["exp_rem_hp_frac"][1::2] - hb["exp_rem_hp_frac"][0::2]
        l_h_delta = (
            (F.smooth_l1_loss(dp_h, dt_h, reduction="none", beta=0.05) * hm).sum() / hm_den
            + (F.smooth_l1_loss(dr_h, drt_h, reduction="none", beta=0.05) * hm).sum() / hm_den
        )
        h_cur_hp = (hb["global_f"][:, 0:1] * 100.0).clamp(min=1.0)
        l_h_trunc = (F.relu(ho["surv_p90_hp"] - (h_cur_hp - 1.5)) / 12.0).mean()
        loss = loss + 5.0 * l_h_mono + 2.8 * l_h_delta + 2.5 * l_h_trunc

    # 2. D3: Paired Upgrade CRN Delta + Strict-Dominance Hinge
    if tr_ds.upgrade_pairs and (step_idx % 2 == 0):
        k_u = min(36, len(tr_ds.upgrade_pairs))
        chosen_u = pair_rng.sample(tr_ds.upgrade_pairs, k_u)
        u_items, sdom_flags = [], []
        for bi, ui, sdom in chosen_u:
            u_items.extend([tr_ds[bi], tr_ds[ui]])
            sdom_flags.append(float(sdom))
        ub = {k: v.to(device, non_blocking=True) for k, v in collate_v22(u_items).items() if torch.is_tensor(v)}
        uo = model(ub)
        um = ub["mask"][0::2] * ub["mask"][1::2]
        usm = ub["surv_mask"][0::2] * ub["surv_mask"][1::2]
        sdom_t = torch.tensor(sdom_flags, dtype=torch.float32, device=device).unsqueeze(1)
        dp_u = uo["p_death"][1::2] - uo["p_death"][0::2]
        dt_u = ub["p_death"][1::2] - ub["p_death"][0::2]
        dr_u = uo["exp_rem_hp_frac"][1::2] - uo["exp_rem_hp_frac"][0::2]
        drt_u = ub["exp_rem_hp_frac"][1::2] - ub["exp_rem_hp_frac"][0::2]
        dh_u = (uo["surv_mean_hp"][1::2] - uo["surv_mean_hp"][0::2]) / 15.0
        dht_u = (ub["surv_mean_hp"][1::2] - ub["surv_mean_hp"][0::2]) / 15.0
        l_u_delta = (
            6.0 * (F.smooth_l1_loss(dp_u, dt_u, reduction="none", beta=0.03) * um).sum() / um.sum().clamp(min=1.0)
            + 4.5 * (F.smooth_l1_loss(dr_u, drt_u, reduction="none", beta=0.03) * um).sum() / um.sum().clamp(min=1.0)
            + 1.6 * (F.smooth_l1_loss(dh_u, dht_u, reduction="none", beta=0.12) * usm).sum() / usm.sum().clamp(min=1.0)
        )
        r_b = uo["p_death"][0::2] * 100.0 + (1.0 - uo["p_death"][0::2]) * uo["surv_mean_hp"][0::2]
        r_u = uo["p_death"][1::2] * 100.0 + (1.0 - uo["p_death"][1::2]) * uo["surv_mean_hp"][1::2]
        l_u_sdom = (
            (F.relu(dp_u) * sdom_t).mean()
            + (F.relu((r_u - r_b) / 20.0) * sdom_t).mean()
            + (F.relu(uo["exp_rem_hp_frac"][0::2] - uo["exp_rem_hp_frac"][1::2]) * sdom_t).mean()
        )
        loss = loss + l_u_delta + 3.0 * l_u_sdom

    # 3. D4: Strict-CRN Relic Pair Delta
    if tr_ds.strict_relic_pairs and (step_idx % 2 == 1):
        k_r = min(32, len(tr_ds.strict_relic_pairs))
        r_items = []
        for bi, ri in pair_rng.sample(tr_ds.strict_relic_pairs, k_r):
            r_items.extend([tr_ds[bi], tr_ds[ri]])
        rb = {k: v.to(device, non_blocking=True) for k, v in collate_v22(r_items).items() if torch.is_tensor(v)}
        ro = model(rb)
        rm0 = rb["mask"][0::2] * rb["mask"][1::2]
        rsm0 = rb["surv_mask"][0::2] * rb["surv_mask"][1::2]
        l_r = (
            5.0 * (F.smooth_l1_loss(ro["p_death"][1::2] - ro["p_death"][0::2], rb["p_death"][1::2] - rb["p_death"][0::2], reduction="none", beta=0.03) * rm0).sum() / rm0.sum().clamp(min=1.0)
            + 3.0 * (F.smooth_l1_loss(ro["exp_rem_hp_frac"][1::2] - ro["exp_rem_hp_frac"][0::2], rb["exp_rem_hp_frac"][1::2] - rb["exp_rem_hp_frac"][0::2], reduction="none", beta=0.03) * rm0).sum() / rm0.sum().clamp(min=1.0)
            + 1.2 * (F.smooth_l1_loss((ro["surv_mean_hp"][1::2] - ro["surv_mean_hp"][0::2]) / 15.0, (rb["surv_mean_hp"][1::2] - rb["surv_mean_hp"][0::2]) / 15.0, reduction="none", beta=0.12) * rsm0).sum() / rsm0.sum().clamp(min=1.0)
        )
        loss = loss + l_r

    # 4. D7 (NEW v2.2): Paired 3-Arm Potion-Policy CRN Delta (nopot / natural / all_in)
    if tr_ds.potion_policy_triples:
        k_p = min(20, len(tr_ds.potion_policy_triples))
        p_items = []
        for i0, i1, i2 in pair_rng.sample(tr_ds.potion_policy_triples, k_p):
            p_items.extend([tr_ds[i0], tr_ds[i1], tr_ds[i2]])
        pb = {k: v.to(device, non_blocking=True) for k, v in collate_v22(p_items).items() if torch.is_tensor(v)}
        po = model(pb)
        pm = pb["mask"][0::3] * pb["mask"][1::3] * pb["mask"][2::3]
        psm = pb["surv_mask"][0::3] * pb["surv_mask"][1::3] * pb["surv_mask"][2::3]
        pm_den = pm.sum().clamp(min=1.0)
        psm_den = psm.sum().clamp(min=1.0)

        # Direct point supervision on all 3 arms so rare potion-policy states are never washed out
        l_p_pt = (
            1.5 * (F.binary_cross_entropy_with_logits(po["death_logit_raw"], pb["p_death"], reduction="none") * pb["mask"]).sum() / pb["mask"].sum().clamp(min=1.0)
            + 1.5 * (F.smooth_l1_loss(po["mean_pots"], pb["mean_pots"], reduction="none", beta=0.15) * pb["mask"]).sum() / pb["mask"].sum().clamp(min=1.0)
            + 1.0 * (F.smooth_l1_loss(po["exp_rem_hp_frac"], pb["exp_rem_hp_frac"], reduction="none", beta=0.05) * pb["mask"]).sum() / pb["mask"].sum().clamp(min=1.0)
        )

        # Paired CRN deltas (all_in - natural, all_in - nopot, natural - nopot)
        pd0, pd1, pd2 = po["p_death"][0::3], po["p_death"][1::3], po["p_death"][2::3]
        yd0, yd1, yd2 = pb["p_death"][0::3], pb["p_death"][1::3], pb["p_death"][2::3]
        rm0, rm1, rm2 = po["exp_rem_hp_frac"][0::3], po["exp_rem_hp_frac"][1::3], po["exp_rem_hp_frac"][2::3]
        yr0, yr1, yr2 = pb["exp_rem_hp_frac"][0::3], pb["exp_rem_hp_frac"][1::3], pb["exp_rem_hp_frac"][2::3]
        hp0, hp1, hp2 = po["surv_mean_hp"][0::3] / 15.0, po["surv_mean_hp"][1::3] / 15.0, po["surv_mean_hp"][2::3] / 15.0
        yh0, yh1, yh2 = pb["surv_mean_hp"][0::3] / 15.0, pb["surv_mean_hp"][1::3] / 15.0, pb["surv_mean_hp"][2::3] / 15.0
        mp1, mp2 = po["mean_pots"][1::3], po["mean_pots"][2::3]
        ym1, ym2 = pb["mean_pots"][1::3], pb["mean_pots"][2::3]

        l_p_delta = (
            6.0 * (F.smooth_l1_loss(pd2 - pd1, yd2 - yd1, reduction="none", beta=0.03) * pm).sum() / pm_den
            + 4.0 * (F.smooth_l1_loss(pd2 - pd0, yd2 - yd0, reduction="none", beta=0.03) * pm).sum() / pm_den
            + 3.5 * (F.smooth_l1_loss(pd1 - pd0, yd1 - yd0, reduction="none", beta=0.03) * pm).sum() / pm_den
            + 4.5 * (F.smooth_l1_loss(rm2 - rm1, yr2 - yr1, reduction="none", beta=0.03) * pm).sum() / pm_den
            + 3.0 * (F.smooth_l1_loss(rm2 - rm0, yr2 - yr0, reduction="none", beta=0.03) * pm).sum() / pm_den
            + 2.0 * (F.smooth_l1_loss(hp2 - hp1, yh2 - yh1, reduction="none", beta=0.12) * psm).sum() / psm_den
            + 1.5 * (F.smooth_l1_loss(hp2 - hp0, yh2 - yh0, reduction="none", beta=0.12) * psm).sum() / psm_den
            + 3.5 * (F.smooth_l1_loss(mp2 - mp1, ym2 - ym1, reduction="none", beta=0.15) * pm).sum() / pm_den
        )

        # Each arm can lose more HP or die more often. Fit the observed signed deltas only.
        loss = loss + l_p_pt + l_p_delta

    return loss


@torch.no_grad()
def evaluate_bare_model_gates_v22(
    model: RadarNetV21,
    test_ds: RadarDatasetV22,
    builder: RadarFeatureBuilder,
    encounters: list[str],
    hard_normals_12: list[str],
    device: torch.device,
) -> dict[str, Any]:
    preds = predict_dataset(model, test_ds, device)
    masks = np.stack([t["mask"] for t in test_ds.targets], axis=0)
    surv_masks = np.stack([t["surv_mask"] for t in test_ds.targets], axis=0)
    y_pd = np.stack([t["p_death"] for t in test_ds.targets], axis=0)
    y_mean = np.stack([t["surv_mean_hp"] for t in test_ds.targets], axis=0)
    y_p10 = np.stack([t["surv_p10_hp"] for t in test_ds.targets], axis=0)
    y_p50 = np.stack([t["surv_p50_hp"] for t in test_ds.targets], axis=0)
    y_p90 = np.stack([t["surv_p90_hp"] for t in test_ds.targets], axis=0)
    y_pots = np.stack([t["mean_pots"] for t in test_ds.targets], axis=0)
    y_rem = np.stack([t["exp_rem_hp_frac"] for t in test_ds.targets], axis=0)

    p_pd, p_mean = preds["p_death"], preds["surv_mean_hp"]
    p_p10, p_p50, p_p90 = preds["surv_p10_hp"], preds["surv_p50_hp"], preds["surv_p90_hp"]
    p_pots, p_rem = preds["mean_pots"], preds["exp_rem_hp_frac"]

    def _subset_metrics(row_mask: np.ndarray, col_indices: list[int]) -> dict[str, Any]:
        mm = masks[row_mask][:, col_indices] > 0.5
        sm = surv_masks[row_mask][:, col_indices] > 0.5
        if int(mm.sum()) == 0:
            return {"n_evals": 0}
        pp, yp = p_pd[row_mask][:, col_indices][mm], y_pd[row_mask][:, col_indices][mm]
        pr, yr = p_rem[row_mask][:, col_indices][mm], y_rem[row_mask][:, col_indices][mm]
        out_m: dict[str, Any] = {
            "n_evals": int(mm.sum()),
            "death_ece": round(compute_ece(pp, yp), 4),
            "death_mae": round(float(np.mean(np.abs(pp - yp))), 4),
            "death_brier": round(float(np.mean((pp - yp) ** 2)), 4),
            "exp_rem_hp_r": round(safe_pearson(pr, yr), 4),
            "exp_rem_hp_mae": round(float(np.mean(np.abs(pr - yr))), 4),
        }
        if int(sm.sum()) > 0:
            pm, ym = p_mean[row_mask][:, col_indices][sm], y_mean[row_mask][:, col_indices][sm]
            out_m["surv_hp_r"] = round(safe_pearson(pm, ym), 4)
            out_m["surv_hp_mae"] = round(float(np.mean(np.abs(pm - ym))), 2)
            out_m["p10_mae"] = round(float(np.mean(np.abs(p_p10[row_mask][:, col_indices][sm] - y_p10[row_mask][:, col_indices][sm]))), 2)
            out_m["p50_mae"] = round(float(np.mean(np.abs(p_p50[row_mask][:, col_indices][sm] - y_p50[row_mask][:, col_indices][sm]))), 2)
            out_m["p90_mae"] = round(float(np.mean(np.abs(p_p90[row_mask][:, col_indices][sm] - y_p90[row_mask][:, col_indices][sm]))), 2)
            out_m["pots_mae"] = round(float(np.mean(np.abs(p_pots[row_mask][:, col_indices][mm] - y_pots[row_mask][:, col_indices][mm]))), 3)
        return out_m

    N = len(test_ds)
    # Exclude v22_pot_* from legacy overall_36 comparison? Keep both overall_36 (all) AND v21_only_36 for apples-to-apples!
    all_rows = np.ones(N, dtype=bool)
    v21_rows = np.array([not str(r.get("cf_type", "")).startswith("v22_pot_") for r in test_ds.records], dtype=bool)
    enc_to_idx = {e: i for i, e in enumerate(encounters)}
    idx_24 = list(range(min(24, len(encounters))))
    idx_hn = [enc_to_idx[e] for e in hard_normals_12 if e in enc_to_idx]
    idx_a3 = [enc_to_idx[b] for b in ACT_ENCOUNTERS["GLORY"]["bosses"] if b in enc_to_idx]

    el_hits = el_tot = el_m15_h = el_m15_t = 0
    for i, rec in enumerate(test_ds.records):
        act_nm = rec.get("act_name", "")
        if act_nm not in ACT_ENCOUNTERS:
            continue
        eids = [enc_to_idx[e] for e in ACT_ENCOUNTERS[act_nm]["elites"] if e in enc_to_idx]
        if len(eids) == 3 and all(masks[i, ei] > 0.5 for ei in eids):
            true_r = [100.0 * y_pd[i, ei] + (1.0 - y_pd[i, ei]) * y_mean[i, ei] for ei in eids]
            pred_r = [100.0 * p_pd[i, ei] + (1.0 - p_pd[i, ei]) * p_mean[i, ei] for ei in eids]
            sr = sorted(true_r)
            ok = int(np.argmax(true_r)) == int(np.argmax(pred_r))
            if sr[-1] - sr[0] >= 3.0:
                el_tot += 1
                if ok: el_hits += 1
            if sr[-1] - sr[-2] >= 15.0:
                el_m15_t += 1
                if ok: el_m15_h += 1

    # D1 Gate: Holdout HP ladder + synthetic 7-HP-grid stress test
    hp_inv_cnt = hp_tot_cnt = 0
    hp_max_inv_pp = 0.0
    for lo_i, hi_i in test_ds.hp_ladder_pairs:
        both_m = (masks[lo_i] > 0.5) & (masks[hi_i] > 0.5)
        for ei in np.flatnonzero(both_m):
            hp_tot_cnt += 1
            inv = float(p_pd[hi_i, ei] - p_pd[lo_i, ei])
            if inv > 1e-4:
                hp_inv_cnt += 1
                hp_max_inv_pp = max(hp_max_inv_pp, inv * 100.0)

    grid_inv = grid_tot = 0
    grid_max_inv_pp = 0.0
    grid_hps = [20, 35, 48, 56, 64, 72, 80]
    probe_recs = [r for r in test_ds.records if r.get("cf_type", "").endswith("base") or r.get("cf_type") == "base_36"][:24]
    if not probe_recs:
        probe_recs = test_ds.records[:24]
    model.eval()
    for rec in probe_recs:
        mhp = max(80, int(rec.get("max_hp", 80)))
        items = [builder.encode_state(dict(rec, hp=min(mhp, h), max_hp=mhp)) for h in grid_hps]
        gb = {k: v.to(device) for k, v in collate_v22(items).items() if torch.is_tensor(v)}
        gp = model(gb)["p_death"].float().cpu().numpy()
        for ei in idx_a3:
            for j in range(len(grid_hps) - 1):
                grid_tot += 1
                inv = float(gp[j + 1, ei] - gp[j, ei])
                if inv > 1e-4:
                    grid_inv += 1
                    grid_max_inv_pp = max(grid_max_inv_pp, inv * 100.0)

    hp_arr = np.array([float(r.get("hp", 80)) for r in test_ds.records], dtype=np.float32)[:, None]
    low_hp_m = (hp_arr <= 35.0) & (masks > 0.5) & (p_pd < 0.95)
    trunc_viol = float(np.mean(p_p90[low_hp_m] >= hp_arr.repeat(len(encounters), axis=1)[low_hp_m])) if int(low_hp_m.sum()) > 0 else 0.0

    # D2 Gate: Exact Token Split Invariance (pure FP32 without TF32 noise)
    max_split_diff = 0.0
    split_checked = 0
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for rec in test_ds.records:
            if split_checked >= 32:
                break
            if any(int(c[3]) >= 2 for c in rec.get("deck", [])):
                e0 = builder.encode_state(rec)
                e1 = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in e0.items()}
                multi = next(idx for idx, c in enumerate(e0["card_cnts"]) if c >= 2.0)
                c_old = float(e0["card_cnts"][multi])
                e1["card_cnts"] = np.append(e0["card_cnts"].copy(), np.float32(1.0))
                e1["card_cnts"][multi] = np.float32(c_old - 1.0)
                for ak in ("card_ids", "card_upgs", "card_enchs", "card_total_cnts"):
                    e1[ak] = np.append(e0[ak], e0[ak][multi])
                e1["card_static"] = np.concatenate([e0["card_static"], e0["card_static"][multi : multi + 1]], axis=0)
                sb0 = {k: v.to(device) for k, v in collate_v22([e0]).items() if torch.is_tensor(v)}
                sb1 = {k: v.to(device) for k, v in collate_v22([e1]).items() if torch.is_tensor(v)}
                so0, so1 = model(sb0), model(sb1)
                r0 = so0["p_death"][0] * 100.0 + (1.0 - so0["p_death"][0]) * so0["surv_mean_hp"][0]
                r1 = so1["p_death"][0] * 100.0 + (1.0 - so1["p_death"][0]) * so1["surv_mean_hp"][0]
                max_split_diff = max(max_split_diff, float((r1 - r0).abs().max().item()))
                split_checked += 1
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    # D3 Gate: Upgrade CRN
    upg_true_d, upg_pred_d, upg_true_r, upg_pred_r = [], [], [], []
    strict_fp = strict_tot = 0
    for bi, ui, sdom in test_ds.upgrade_pairs:
        both_m = (masks[bi] > 0.5) & (masks[ui] > 0.5)
        for ei in np.flatnonzero(both_m):
            upg_true_d.append(float(y_pd[ui, ei] - y_pd[bi, ei]))
            upg_pred_d.append(float(p_pd[ui, ei] - p_pd[bi, ei]))
            upg_true_r.append(float(y_rem[ui, ei] - y_rem[bi, ei]))
            upg_pred_r.append(float(p_rem[ui, ei] - p_rem[bi, ei]))
            if sdom:
                r_b = float(100.0 * p_pd[bi, ei] + (1.0 - p_pd[bi, ei]) * p_mean[bi, ei])
                r_u = float(100.0 * p_pd[ui, ei] + (1.0 - p_pd[ui, ei]) * p_mean[ui, ei])
                strict_tot += 1
                if (r_u - r_b) > 0.5:
                    strict_fp += 1

    # D4 Gate: Strict-CRN Relic
    rel_true_d, rel_pred_d, rel_true_r, rel_pred_r = [], [], [], []
    for bi, ri in test_ds.strict_relic_pairs:
        both_m = (masks[bi] > 0.5) & (masks[ri] > 0.5)
        for ei in np.flatnonzero(both_m):
            rel_true_d.append(float(y_pd[ri, ei] - y_pd[bi, ei]))
            rel_pred_d.append(float(p_pd[ri, ei] - p_pd[bi, ei]))
            rel_true_r.append(float(y_rem[ri, ei] - y_rem[bi, ei]))
            rel_pred_r.append(float(p_rem[ri, ei] - p_rem[bi, ei]))

    # D7 Gate (NEW v2.2): 3-Arm Potion-Policy CRN (nopot vs natural vs all_in)
    pp_td_21, pp_pd_21, pp_tr_21, pp_pr_21, pp_tp_21, pp_pp_21 = [], [], [], [], [], []
    pp_td_20, pp_pd_20, pp_tr_20, pp_pr_20 = [], [], [], []
    inv_21 = inv_10 = inv_pots = 0
    arm_true = {0: [0.0, 0.0, 0.0], 1: [0.0, 0.0, 0.0], 2: [0.0, 0.0, 0.0]}
    arm_pred = {0: [0.0, 0.0, 0.0], 1: [0.0, 0.0, 0.0], 2: [0.0, 0.0, 0.0]}
    for i0, i1, i2 in test_ds.potion_policy_triples:
        tm = (masks[i0] > 0.5) & (masks[i1] > 0.5) & (masks[i2] > 0.5)
        for ei in np.flatnonzero(tm):
            pp_td_21.append(float(y_pd[i2, ei] - y_pd[i1, ei]))
            pp_pd_21.append(float(p_pd[i2, ei] - p_pd[i1, ei]))
            pp_tr_21.append(float(y_rem[i2, ei] - y_rem[i1, ei]))
            pp_pr_21.append(float(p_rem[i2, ei] - p_rem[i1, ei]))
            pp_tp_21.append(float(y_pots[i2, ei] - y_pots[i1, ei]))
            pp_pp_21.append(float(p_pots[i2, ei] - p_pots[i1, ei]))
            pp_td_20.append(float(y_pd[i2, ei] - y_pd[i0, ei]))
            pp_pd_20.append(float(p_pd[i2, ei] - p_pd[i0, ei]))
            pp_tr_20.append(float(y_rem[i2, ei] - y_rem[i0, ei]))
            pp_pr_20.append(float(p_rem[i2, ei] - p_rem[i0, ei]))
            if p_pd[i2, ei] > p_pd[i1, ei] + 1e-4:
                inv_21 += 1
            if p_pd[i1, ei] > p_pd[i0, ei] + 1e-4:
                inv_10 += 1
            if p_pots[i2, ei] < p_pots[i1, ei] - 1e-3:
                inv_pots += 1
            for pol, idx_a in ((0, i0), (1, i1), (2, i2)):
                arm_true[pol][0] += float(y_pd[idx_a, ei])
                arm_true[pol][1] += float(y_rem[idx_a, ei])
                arm_true[pol][2] += float(y_pots[idx_a, ei])
                arm_pred[pol][0] += float(p_pd[idx_a, ei])
                arm_pred[pol][1] += float(p_rem[idx_a, ei])
                arm_pred[pol][2] += float(p_pots[idx_a, ei])

    n_pp = len(pp_td_21)
    d7_arm_cmp = {}
    for pol, nm in ((0, "nopot"), (1, "natural"), (2, "all_in")):
        den = max(1, n_pp)
        d7_arm_cmp[nm] = {
            "true_p_death": round(arm_true[pol][0] / den, 4),
            "pred_p_death": round(arm_pred[pol][0] / den, 4),
            "true_rem_hp_frac": round(arm_true[pol][1] / den, 4),
            "pred_rem_hp_frac": round(arm_pred[pol][1] / den, 4),
            "true_pots": round(arm_true[pol][2] / den, 4),
            "pred_pots": round(arm_pred[pol][2] / den, 4),
        }

    ut, up = np.array(upg_true_d), np.array(upg_pred_d)
    utr, upr = np.array(upg_true_r), np.array(upg_pred_r)
    rt, rp = np.array(rel_true_d), np.array(rel_pred_d)
    rtr, rpr = np.array(rel_true_r), np.array(rel_pred_r)
    sig_r = np.abs(rt) >= 0.02
    cross_a3_rows = np.array([r.get("act_name", "") != "GLORY" for r in test_ds.records], dtype=bool)
    pot_rows = np.array([str(r.get("cf_type", "")).startswith("pot_subset") for r in test_ds.records], dtype=bool)

    return {
        "n_test_records": N,
        "d1_hp_mono": {
            "n_pairs": hp_tot_cnt,
            "inv_rate": round(hp_inv_cnt / max(1, hp_tot_cnt), 4),
            "max_inv_pp": round(hp_max_inv_pp, 3),
            "grid_7hp_inv_rate": round(grid_inv / max(1, grid_tot), 4),
            "grid_7hp_max_inv_pp": round(grid_max_inv_pp, 3),
            "low_hp_trunc_viol_rate": round(trunc_viol, 4),
        },
        "d2_split_invariance": {"checked_states": split_checked, "max_abs_delta_risk": round(max_split_diff, 6)},
        "d3_upgrade_crn": {
            "n_evals": len(upg_true_d),
            "delta_death_r": round(safe_pearson(ut, up), 4),
            "delta_rem_hp_r": round(safe_pearson(utr, upr), 4),
            "strict_dom_fp_gt05_rate": round(strict_fp / max(1, strict_tot), 4),
            "strict_dom_n": strict_tot,
        },
        "d4_relic_crn": {
            "n_evals": len(rel_true_d),
            "delta_death_r": round(safe_pearson(rt, rp), 4),
            "delta_rem_hp_r": round(safe_pearson(rtr, rpr), 4),
            "sign_acc_gt2pp": round(float(np.mean(np.sign(rt[sig_r]) == np.sign(rp[sig_r]))), 4) if int(sig_r.sum()) else 0.0,
        },
        "d7_potion_policy_crn": {
            "n_triples": n_pp,
            "allin_vs_nat_delta_death_r": round(safe_pearson(np.array(pp_td_21), np.array(pp_pd_21)), 4),
            "allin_vs_nat_delta_rem_hp_r": round(safe_pearson(np.array(pp_tr_21), np.array(pp_pr_21)), 4),
            "allin_vs_nat_delta_pots_r": round(safe_pearson(np.array(pp_tp_21), np.array(pp_pp_21)), 4),
            "allin_vs_nopot_delta_death_r": round(safe_pearson(np.array(pp_td_20), np.array(pp_pd_20)), 4),
            "allin_vs_nopot_delta_rem_hp_r": round(safe_pearson(np.array(pp_tr_20), np.array(pp_pr_20)), 4),
            "pred_allin_gt_nat_count": inv_21,
            "true_allin_gt_nat_count": sum(d > 0 for d in pp_td_21),
            "true_allin_lt_nat_count": sum(d < 0 for d in pp_td_21),
            "true_allin_eq_nat_count": sum(d == 0 for d in pp_td_21),
            "mono_inv_allin_gt_nat_rate": round(inv_21 / max(1, n_pp), 4),
            "mono_inv_nat_gt_nopot_rate": round(inv_10 / max(1, n_pp), 4),
            "mono_inv_pots_rate": round(inv_pots / max(1, n_pp), 4),
            "arms": d7_arm_cmp,
        },
        "top1_elite_acc": round(el_hits / max(1, el_tot), 4),
        "top1_elite_m15": round(el_m15_h / max(1, el_m15_t), 4),
        "overall_36": _subset_metrics(all_rows, list(range(len(encounters)))),
        "overall_36_v21_only": _subset_metrics(v21_rows, list(range(len(encounters)))),
        "orig_24": _subset_metrics(all_rows, idx_24),
        "hard_normals_12": _subset_metrics(all_rows, idx_hn),
        "act3_cross_act": _subset_metrics(cross_a3_rows, idx_a3),
        "potion_subsets": _subset_metrics(pot_rows, list(range(len(encounters)))),
    }


def radar_data_dirs(work: Path, v22: Path, ch: str) -> list[Path]:
    cl = ch.lower()
    legacy = [work / f"data/v2_truth_{cl}"]
    if ch == "IRONCLAD":
        legacy = [work / "data/radar_v1", work / "data/radar_v12_act3probe", *legacy,
                  work / "data/v2_truth_ironclad_vt"]
    return [*legacy, work / f"v21/data/v21_truth_{cl}", v22 / f"data/v22_potion_policy_{cl}"]


def panel_splits(v21: Path, character: str) -> dict[int, str]:
    path = v21 / f"data/manifests/{character}_v21_manifest.json"
    panel = json.loads(path.read_text(encoding="utf-8"))
    expected = {s["reset_int"]: s["split"] for s in panel["seeds"]}
    if (panel["character"] != character or len(expected) != len(panel["seeds"])
            or set(expected.values()) != {"train", "val", "test"}):
        raise ValueError(f"{path}: invalid character, duplicate seeds or incomplete splits")
    return expected


def check_panel_row(row: dict, expected: dict[int, str], character: str, source: Path):
    seed = row.get("seed_int")
    if row.get("character") != character or seed not in expected or expected[seed] != row.get("split"):
        raise ValueError(f"{source}: {character} seed {seed} conflicts with v21 manifest")


def seed_key(row: dict) -> int | None:
    if row.get("seed_int") is not None:
        return int(row["seed_int"])
    seed = row.get("seed")
    return int(seed, 36) if isinstance(seed, str) else seed


def load_char_splits(data_dirs: list[Path], *, character: str | None = None,
                     expected: dict[int, str] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    tr, va, te = [], [], []
    buckets = {"train": tr, "val": va, "test": te}
    seen = {}
    seed_splits = {}
    for dd in data_dirs:
        panel_source = expected is not None and dd.name.startswith(("v21_truth_", "v22_potion_policy_"))
        if not dd.exists():
            if panel_source:
                raise FileNotFoundError(f"Missing radar source {dd}")
            continue
        rows = load_radar_records(dd, split=None, include_cf=True)
        if not rows:
            raise ValueError(f"{dd}: no radar records in flat, shards or split layout")
        if panel_source and {r.get("split") for r in rows} != set(buckets):
            raise ValueError(f"{dd}: incomplete radar splits")
        for r in rows:
            if panel_source:
                check_panel_row(r, expected, character, dd)
            if character and r.get("character", character) != character:
                raise ValueError(f"{dd}: unexpected character for {character}")
            sid = r.get("state_id")
            sp = r.get("split")
            if not sid or sp not in buckets:
                raise ValueError(f"{dd}: invalid state_id or split {sid!r}/{sp!r}")
            previous = seen.setdefault(sid, r)
            if previous is not r:
                if previous != r:
                    raise ValueError(f"{dd}: conflicting state_id {sid!r}")
                continue
            seed = seed_key(r)
            if expected is not None and seed is None:
                raise ValueError(f"{dd}: missing seed for {sid!r}")
            if expected is None and seed is not None and seed_splits.setdefault(seed, sp) != sp:
                raise ValueError(f"{dd}: seed crosses splits for {sid!r}")
            buckets[sp].append(r)
    return tr, va, te


def load_training_splits(work: Path, v22: Path, char_list: list[str]):
    """Protect the frozen panels across every character sharing the backbone."""
    frozen = {}
    splits = {}
    for ch in char_list:
        expected = panel_splits(work / "v21", ch)
        if frozen.keys() & expected.keys():
            raise ValueError(f"{ch}: duplicate seed across v21 character manifests")
        frozen.update(expected)
        splits[ch] = load_char_splits(radar_data_dirs(work, v22, ch), character=ch, expected=expected)
    # For legacy-only collisions, retain test over val over train. Never relabel a row.
    owners = dict(frozen)
    for i in (2, 1, 0):
        for parts in splits.values():
            for row in parts[i]:
                owners.setdefault(seed_key(row), row["split"])
    excluded = {}
    for ch, parts in splits.items():
        counts = {}
        for name, rows in zip(("train", "val", "test"), parts):
            n = len(rows)
            rows[:] = [row for row in rows if owners[seed_key(row)] == name]
            counts[name] = n - len(rows)
        excluded[ch] = counts
        print(f"[SPLIT {ch}] excluded_legacy={counts}", flush=True)
    return splits, excluded


def pretrain_shared_backbone_v22(
    all_tr_recs: list[dict[str, Any]],
    all_va_recs: list[dict[str, Any]],
    builder: RadarFeatureBuilder,
    strict_dom: set[str],
    encounters_36: list[str],
    cfg: RadarNetV21Config,
    init_v21_ckpt: Path | None,
    out_ckpt: Path,
    device: torch.device,
    epochs: int = 8,
    batch_size: int = 128,
    lr: float = 4e-4,
) -> dict[str, torch.Tensor]:
    t0 = time.perf_counter()
    tr_ds = RadarDatasetV22(all_tr_recs, builder, strict_dom, encounters=encounters_36, split_augment_prob=0.15)
    va_ds = RadarDatasetV22(all_va_recs, builder, strict_dom, encounters=encounters_36, split_augment_prob=0.0)

    char_counts = Counter(str(r.get("character", "IRONCLAD")) for r in all_tr_recs)
    # Upweight v22 potion-policy records 3x in sampling so shared backbone absorbs all_in physics fast
    sample_w = [
        (3.0 if str(r.get("cf_type", "")).startswith("v22_pot_") else 1.0)
        / max(1, char_counts[str(r.get("character", "IRONCLAD"))])
        for r in all_tr_recs
    ]
    sampler = WeightedRandomSampler(sample_w, num_samples=min(len(all_tr_recs), 72_000), replacement=True)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, sampler=sampler, collate_fn=collate_v22, num_workers=2, pin_memory=(device.type == "cuda"))

    model = RadarNetV21(cfg).to(device)
    if init_v21_ckpt is not None and init_v21_ckpt.is_file():
        ck = torch.load(str(init_v21_ckpt), map_location="cpu", weights_only=True)
        warm_start_v21_into_v22(model, ck["model_state_dict"], device)

    print(
        f"[STAGE 1 v2.2 PRETRAIN] params={count_parameters(model):,} | tr={len(tr_ds)} pot_triples={len(tr_ds.potion_policy_triples)} | epochs={epochs}",
        flush=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    total_steps = max(1, epochs * len(tr_loader))
    warmup_steps = max(1, min(len(tr_loader), total_steps // 6))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup_steps if s < warmup_steps else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup_steps) / max(1, total_steps - warmup_steps)))),
    )
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())
    pair_rng = random.Random(20261207)
    best_vl, best_st = 1e9, None

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss, n_steps = 0.0, 0
        for batch in tr_loader:
            bdev = {k: v.to(device, non_blocking=True) for k, v in batch.items() if torch.is_tensor(v)}
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = compute_structured_step_loss_v22(model, bdev, tr_ds, pair_rng, device, n_steps)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.detach().item())
            n_steps += 1

        vp = predict_dataset(model, va_ds, device)
        vm = np.stack([t["mask"] for t in va_ds.targets], axis=0) > 0.5
        vsm = np.stack([t["surv_mask"] for t in va_ds.targets], axis=0) > 0.5
        v_brier = float(np.mean((vp["p_death"][vm] - np.stack([t["p_death"] for t in va_ds.targets])[vm]) ** 2))
        v_hp = float(np.mean(np.abs(vp["surv_mean_hp"][vsm] - np.stack([t["surv_mean_hp"] for t in va_ds.targets])[vsm])))
        v_score = v_brier * 20.0 + v_hp / 15.0
        if v_score < best_vl:
            best_vl = v_score
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        el = time.perf_counter() - t0
        eta = (el / ep) * (epochs - ep)
        print(f"  [PRETRAIN v2.2] ep {ep:02d}/{epochs} | tr_loss={ep_loss/max(1,n_steps):.4f} | val_brier={v_brier:.4f} val_hp={v_hp:.2f} el={el:.0f}s ETA={eta:.0f}s", flush=True)

    assert best_st is not None
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"version": "radarnet_v2.2_pretrain", "model_config": cfg.to_dict(), "model_state_dict": best_st}, str(out_ckpt))
    print(f"[STAGE 1 v2.2 SAVED] {out_ckpt} (wall={time.perf_counter()-t0:.0f}s)", flush=True)
    return best_st


def finetune_radarnet_v22_char(
    char_name: str,
    tr_recs: list[dict[str, Any]],
    va_recs: list[dict[str, Any]],
    te_recs: list[dict[str, Any]],
    builder: RadarFeatureBuilder,
    strict_dom: set[str],
    encounters_36: list[str],
    hard_normals_by_act: dict[str, list[str]],
    cfg: RadarNetV21Config,
    pretrain_state: dict[str, torch.Tensor] | None,
    out_ckpt: Path,
    device: torch.device,
    epochs: int = 22,
    batch_size: int = 128,
    lr: float = 3.2e-4,
) -> tuple[RadarNetV21, dict[str, Any]]:
    t0 = time.perf_counter()
    tr_ds = RadarDatasetV22(tr_recs, builder, strict_dom, encounters=encounters_36, split_augment_prob=0.15)
    va_ds = RadarDatasetV22(va_recs, builder, strict_dom, encounters=encounters_36, split_augment_prob=0.0)
    te_ds = RadarDatasetV22(te_recs, builder, strict_dom, encounters=encounters_36, split_augment_prob=0.0)
    print(
        f"[STAGE 2 v2.2 {char_name}] tr/va/te={len(tr_ds)}/{len(va_ds)}/{len(te_ds)} | "
        f"HP={len(tr_ds.hp_ladder_pairs)}/{len(te_ds.hp_ladder_pairs)} | "
        f"Upg={len(tr_ds.upgrade_pairs)}/{len(te_ds.upgrade_pairs)} | "
        f"Rel={len(tr_ds.strict_relic_pairs)}/{len(te_ds.strict_relic_pairs)} | "
        f"PotTriples={len(tr_ds.potion_policy_triples)}/{len(te_ds.potion_policy_triples)}",
        flush=True,
    )

    model = RadarNetV21(cfg).to(device)
    if pretrain_state is not None:
        warm_start_v21_into_v22(model, pretrain_state, device)
    n_params = count_parameters(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_v22, num_workers=2, pin_memory=(device.type == "cuda"))
    total_steps = max(1, epochs * len(tr_loader))
    warmup_steps = max(1, min(2 * len(tr_loader), total_steps // 8))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup_steps if s < warmup_steps else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup_steps) / max(1, total_steps - warmup_steps)))),
    )

    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())
    best_val_loss, best_state = 1e9, None
    pair_rng = random.Random(20261207 ^ hash(char_name))

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss, n_steps = 0.0, 0
        for batch in tr_loader:
            bdev = {k: v.to(device, non_blocking=True) for k, v in batch.items() if torch.is_tensor(v)}
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = compute_structured_step_loss_v22(model, bdev, tr_ds, pair_rng, device, n_steps)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.detach().item())
            n_steps += 1

        vp = predict_dataset(model, va_ds, device)
        vm = np.stack([t["mask"] for t in va_ds.targets], axis=0) > 0.5
        vsm = np.stack([t["surv_mask"] for t in va_ds.targets], axis=0) > 0.5
        vy_pd = np.stack([t["p_death"] for t in va_ds.targets], axis=0)
        vy_hp = np.stack([t["surv_mean_hp"] for t in va_ds.targets], axis=0)
        vy_rm = np.stack([t["exp_rem_hp_frac"] for t in va_ds.targets], axis=0)
        vy_pt = np.stack([t["mean_pots"] for t in va_ds.targets], axis=0)
        v_brier = float(np.mean((vp["p_death"][vm] - vy_pd[vm]) ** 2))
        v_hp_mae = float(np.mean(np.abs(vp["surv_mean_hp"][vsm] - vy_hp[vsm])))
        v_rm_mae = float(np.mean(np.abs(vp["exp_rem_hp_frac"][vm] - vy_rm[vm])))
        v_pt_mae = float(np.mean(np.abs(vp["mean_pots"][vm] - vy_pt[vm])))
        v_score = v_brier * 20.0 + v_hp_mae / 15.0 + v_rm_mae * 5.0 + v_pt_mae * 0.8
        if v_score < best_val_loss:
            best_val_loss = v_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            el = time.perf_counter() - t0
            print(f"  [{char_name}] ep {ep:02d}/{epochs} | tr_loss={ep_loss/max(1,n_steps):.4f} | val_brier={v_brier:.4f} val_hp={v_hp_mae:.2f} val_pots={v_pt_mae:.3f} el={el:.0f}s", flush=True)

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    temps_1d, temps_2d = fit_death_temperatures_2d(model, va_ds, device)
    hard_12 = [e for a in ACT_NAMES for e in hard_normals_by_act.get(a, [])]
    holdout_metrics = evaluate_bare_model_gates_v22(model, te_ds, builder, encounters_36, hard_12, device)
    holdout_metrics["train_wall_seconds"] = round(time.perf_counter() - t0, 1)
    holdout_metrics["n_params"] = n_params

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "version": "radarnet_v2.2",
        "character": char_name,
        "rollout_policy": f"SpireNet_v2.2_{char_name}",
        "potion_policies": ["nopot", "natural", "all_in"],
        "n_params": n_params,
        "encounters": encounters_36,
        "hard_normals_by_act": hard_normals_by_act,
        "death_temp": temps_1d,
        "death_temp_2d": temps_2d,
        "model_config": cfg.to_dict(),
        "model_state_dict": {k: v.detach().float().cpu() for k, v in model.state_dict().items()},
        "holdout_summary": holdout_metrics,
    }, str(out_ckpt))
    holdout_metrics["sha256"] = file_sha256(out_ckpt)
    print(f"[{char_name}] Saved {out_ckpt} (sha256={holdout_metrics['sha256'][:12]}) | Gate={json.dumps(holdout_metrics)}", flush=True)
    return model, holdout_metrics


def iter_arrival_rows(arrival_dirs: list[Path], character: str, *, expected: dict[int, str] | None = None):
    """Reject incomplete observations before they can fall through serving defaults."""
    required = ("total_floor", "max_energy", "combats_won", "elites_won", "bosses_won",
                "last_elite_encounter", "reached_boss", "boss_door_hp", "max_hp",
                "hp", "deck", "act_name", "act_index", "act_floor", "split", "character")
    if expected is not None:
        required += ("state_id", "seed_int", "gold", "relics", "potions", "potion_slots", "e_elites",
                     "e_rests", "e_shops", "e_combats", "forced_elites", "dist_rest", "dist_shop", "unk_monster")
    seeds = {}
    seen = {}
    for dd in arrival_dirs:
        merged = dd / "arrival_hp_dataset.jsonl"
        files = [merged] if merged.is_file() else sorted((dd / "arrival_shards").glob("*.jsonl"))
        for fp in files:
            with fp.open(encoding="utf-8") as fh:
                for n, line in enumerate(fh, 1):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    missing = [k for k in required if row.get(k) is None]
                    if missing:
                        raise ValueError(
                            f"{fp}:{n}: missing arrival fields {', '.join(missing)}. "
                            "Recollect with upgrade_arrival_collector.py and --arrival-root, "
                            "or use --skip-arrival for RadarNet only."
                        )
                    split = row["split"]
                    if split not in ("train", "val", "test") or row["character"] != character:
                        raise ValueError(f"{fp}:{n}: invalid split or character for {character}")
                    if row["reached_boss"] not in (0, 1) or row["max_hp"] <= 0:
                        raise ValueError(f"{fp}:{n}: invalid arrival target or max HP")
                    if expected is not None:
                        check_panel_row(row, expected, character, fp)
                    seed = row.get("seed_int", row.get("seed"))
                    if seed is not None and seeds.setdefault(seed, split) != split:
                        raise ValueError(f"{fp}:{n}: arrival seed crosses splits")
                    # Old rows may repeat a floor legitimately. Only deduplicate explicit IDs.
                    sid = row.get("state_id")
                    if sid:
                        digest = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).digest()
                        if sid in seen:
                            if seen[sid] != digest:
                                raise ValueError(f"{fp}:{n}: conflicting arrival state_id {sid!r}")
                            continue
                        seen[sid] = digest
                    yield row


def arrival_metrics(pred_hp, raw_hp, max_hp, wipe_prob, wipe):
    """Score a bounded prediction against both actual boss-frame HP and the training target."""
    reached = wipe == 0
    pred, truth = pred_hp[reached], raw_hp[reached]
    clipped = np.clip(truth, 0, max_hp[reached])

    def mae(y):
        return round(float(np.mean(np.abs(pred - y))), 6) if len(y) else None

    def pearson(y):
        if len(y) < 3 or np.ptp(y) == 0 or np.ptp(pred) == 0:
            return None
        return round(safe_pearson(pred, y), 4)

    return {
        "n_reached": int(reached.sum()), "n_wipes": int((~reached).sum()),
        "n_above_max": int(np.sum(truth > max_hp[reached])),
        "door_hp_mae": mae(truth), "door_hp_r": pearson(truth),
        "door_hp_mae_raw": mae(truth), "door_hp_mae_clipped": mae(clipped),
        "door_hp_r_clipped": pearson(clipped),
        "route_wipe_ece": compute_ece(wipe_prob, wipe) if len(wipe) else None,
        "route_wipe_brier": float(np.mean((wipe_prob - wipe) ** 2)) if len(wipe) else None,
        "route_wipe_both_classes": bool(reached.any() and (~reached).any()),
    }


def train_arrival_head_v22(
    char_name: str,
    arrival_dirs: list[Path],
    radar_model: RadarNetV21,
    builder: RadarFeatureBuilder,
    encounters_36: list[str],
    hard_normals_by_act: dict[str, list[str]],
    out_ckpt: Path,
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rows = list(iter_arrival_rows(arrival_dirs, char_name))
    if not rows:
        return {"skipped": True, "reason": "No arrival rows found"}
    if len(rows) > 160_000:
        rng = random.Random(42)
        tr_r = [r for r in rows if r.get("split") not in ("val", "test")]
        va_r = [r for r in rows if r.get("split") == "val"]
        te_r = [r for r in rows if r.get("split") == "test"]
        rng.shuffle(tr_r)
        rows = tr_r[:140_000] + va_r + te_r

    enc_to_idx = {e: i for i, e in enumerate(encounters_36)}
    encoded_all = [builder.encode_state(r) for r in rows]
    radar_model.eval()
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())
    p_death_all, surv_hp_all = [], []
    with torch.no_grad():
        for off in range(0, len(encoded_all), 512):
            batch = collate_v22(encoded_all[off : off + 512])
            bdev = {k: v.to(device, non_blocking=True) for k, v in batch.items() if torch.is_tensor(v)}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = radar_model(bdev)
            p_death_all.append(out["p_death"].float().cpu().numpy())
            surv_hp_all.append(out["surv_mean_hp"].float().cpu().numpy())
    pds = np.concatenate(p_death_all, axis=0)
    hps = np.concatenate(surv_hp_all, axis=0)

    X = np.stack([
        arrival_features(row, encoded_all[i], row, enc_to_idx, hard_normals_by_act, pds[i], hps[i])
        for i, row in enumerate(rows)
    ])
    mhp = np.array([row["max_hp"] for row in rows], dtype=np.float32)
    raw_hp = np.array([row["boss_door_hp"] for row in rows], dtype=np.float32)
    y_hp = np.clip(raw_hp / mhp, 0, 1)
    y_wipe = np.array([1 - row["reached_boss"] for row in rows], dtype=np.float32)
    sp_arr = np.array([row["split"] for row in rows])
    tr_m, va_m, te_m = sp_arr == "train", sp_arr == "val", sp_arr == "test"

    head = ArrivalHPHead(in_dim=ARRIVAL_FEAT_DIM, hidden=128, dropout=0.10).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=1e-2)
    X_tr, yhp_tr, yw_tr = torch.from_numpy(X[tr_m]).to(device), torch.from_numpy(y_hp[tr_m]).to(device), torch.from_numpy(y_wipe[tr_m]).to(device)
    X_va, yhp_va, yw_va = torch.from_numpy(X[va_m]).to(device), torch.from_numpy(y_hp[va_m]).to(device), torch.from_numpy(y_wipe[va_m]).to(device)

    best_vl, best_st = 1e9, None
    for _ep in range(1, 41):
        head.train()
        perm = torch.randperm(len(X_tr), device=device)
        for off in range(0, len(X_tr), 512):
            idx = perm[off : off + 512]
            opt.zero_grad(set_to_none=True)
            out = head(X_tr[idx])
            sw = 1.0 - yw_tr[idx]
            loss = 2.0 * (F.smooth_l1_loss(out["door_hp_frac"], yhp_tr[idx], reduction="none", beta=0.05) * sw).sum() / sw.sum().clamp(min=1.0) + 0.5 * F.binary_cross_entropy_with_logits(out["wipe_logit_raw"], yw_tr[idx])
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            vo = head(X_va)
            vs = 1.0 - yw_va
            vl = float((F.smooth_l1_loss(vo["door_hp_frac"], yhp_va, reduction="none", beta=0.05) * vs).sum() / vs.sum().clamp(min=1.0)) + 0.3 * float(F.binary_cross_entropy_with_logits(vo["wipe_logit_raw"], yw_va))
            if vl < best_vl:
                best_vl = vl
                best_st = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    if best_st is not None:
        head.load_state_dict({k: v.to(device) for k, v in best_st.items()})

    head.eval()
    with torch.no_grad():
        va_wl = head(X_va)["wipe_logit_raw"].cpu().numpy()
        va_yw = y_wipe[va_m]
        best_wt, best_nll = 1.0, 1e9
        for t in np.linspace(0.5, 2.5, 41):
            p = np.clip(1.0 / (1.0 + np.exp(-np.clip(va_wl / t, -20, 20))), 1e-6, 1 - 1e-6)
            nll = -float(np.mean(va_yw * np.log(p) + (1.0 - va_yw) * np.log(1.0 - p)))
            if nll < best_nll:
                best_nll, best_wt = nll, float(t)
        head.wipe_temp.fill_(best_wt)

        te_out = head(torch.from_numpy(X[te_m]).to(device))
        te_hp_pred = np.clip(te_out["door_hp_frac"].cpu().numpy() * mhp[te_m], 1, mhp[te_m])
        te_wp = te_out["wipe_prob"].cpu().numpy()

    metrics = {
        "n_train": int(tr_m.sum()), "n_val": int(va_m.sum()), "n_test": int(te_m.sum()),
        **arrival_metrics(te_hp_pred, raw_hp[te_m], mhp[te_m], te_wp, y_wipe[te_m]),
        "wipe_temp": round(best_wt, 3),
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    torch.save({
        "version": "arrival_hp_head_v2.2",
        "character": char_name,
        "in_dim": ARRIVAL_FEAT_DIM,
        "hidden": 128,
        "model_state_dict": {k: v.detach().float().cpu() for k, v in head.state_dict().items()},
        "holdout_metrics": metrics,
    }, str(out_ckpt))
    metrics["sha256"] = file_sha256(out_ckpt)
    print(f"[{char_name}] Saved {out_ckpt} (sha256={metrics['sha256'][:12]}) | Arrival={json.dumps(metrics)}", flush=True)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="runtime/interp-advisor-20261205")
    ap.add_argument("--vocab-dir", default=_THIS_DIR.parent / "vocab")
    ap.add_argument("--v22-dir", type=Path)
    ap.add_argument("--output-dir", type=Path, help="New directory for this run only (default: V22/models_candidate)")
    ap.add_argument("--hard-normals", type=Path, help="Override WORK/data/m2_scan/hard_normals_12.json")
    ap.add_argument("--chars", default="IRONCLAD,SILENT,DEFECT,REGENT,NECROBINDER,FOOL")
    ap.add_argument("--pretrain-epochs", type=int, default=8)
    ap.add_argument("--epochs-ironclad", type=int, default=20)
    ap.add_argument("--epochs-other", type=int, default=22)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr-pretrain", type=float, default=4.0e-4)
    ap.add_argument("--lr-finetune", type=float, default=3.2e-4)
    ap.add_argument("--seed", type=int, default=20261207)
    arrival = ap.add_mutually_exclusive_group()
    arrival.add_argument("--arrival-root", type=Path, help="Use only ROOT/v21_truth_<lowercase character> for arrival data")
    arrival.add_argument("--skip-arrival", action="store_true", help="Train RadarNet only, without opening arrival data")
    ap.add_argument("--check-data-only", action="store_true", help="Validate data splits and schemas without training or writing models")
    ap.add_argument("--strict-inputs", action="store_true", help="Also verify frozen manifests, vocab, warm start and encounter inputs during preflight")
    args = ap.parse_args()

    work = Path(args.work_dir)
    v21 = work / "v21"
    v22 = args.v22_dir or work / "v22"
    models_out = args.output_dir or v22 / "models_candidate"
    if (args.output_dir is not None or not args.check_data_only) and models_out.exists():
        raise FileExistsError(f"Refusing to reuse output directory {models_out}. Choose a new --output-dir.")
    char_list = [c.strip().upper() for c in args.chars.split(",") if c.strip()]
    if not char_list or len(set(char_list)) != len(char_list) or any(
        c not in {"IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL"} for c in char_list
    ):
        ap.error("--chars requires distinct supported characters")
    strict = args.strict_inputs or not args.check_data_only
    char_splits, excluded = {}, {}
    arr_dirs_by_char: dict[str, list[Path]] = {}
    for ch in char_list:
        cl = ch.lower()
        if ch == "IRONCLAD":
            arr_dirs_by_char[ch] = [
                work / "data/m2_scan",
                work / "data/v2_truth_ironclad",
                v21 / f"data/v21_truth_{cl}",
            ]
        else:
            arr_dirs_by_char[ch] = [work / f"data/v2_truth_{cl}", v21 / f"data/v21_truth_{cl}"]
        if args.arrival_root is not None:
            arr_dirs_by_char[ch] = [args.arrival_root / f"v21_truth_{cl}"]
        if not args.skip_arrival:
            expected = panel_splits(v21, ch) if strict and args.arrival_root else None
            counts = Counter(r["split"] for r in iter_arrival_rows(arr_dirs_by_char[ch], ch, expected=expected))
            if any(not counts[k] for k in ("train", "val", "test")):
                raise ValueError(f"{ch}: incomplete arrival splits {dict(counts)}. Supply --arrival-root or --skip-arrival.")
            print(f"[ARRIVAL {ch}] {dict(counts)}", flush=True)
    if strict:
        char_splits, excluded = load_training_splits(work, v22, char_list)
    else:
        char_splits = {ch: load_char_splits(radar_data_dirs(work, v22, ch)) for ch in char_list}
    for ch in char_list:
        if not all(char_splits[ch]):
            raise ValueError(f"{ch}: empty radar split(s), check --work-dir and --v22-dir")
        print(f"[LOAD {ch}] tr={len(char_splits[ch][0])} va={len(char_splits[ch][1])} te={len(char_splits[ch][2])}", flush=True)

    if not strict:
        return

    vocab_json = Path(args.vocab_dir) / "vocab.json"
    catalog_json = Path(args.vocab_dir) / "catalog.json"
    hn_path = args.hard_normals or work / "data/m2_scan/hard_normals_12.json"
    hn_raw = json.loads(hn_path.read_text(encoding="utf-8"))
    hard_normals_by_act = {act: [r["encounter_id"] for r in rows[:3]] for act, rows in hn_raw["hard_normals_top3_by_act"].items()}
    hard_12 = [e for a in ACT_NAMES for e in hard_normals_by_act.get(a, [])]
    encounters_36 = list(ENCOUNTERS_24) + hard_12
    if len(encounters_36) != 36 or len(set(encounters_36)) != 36:
        raise ValueError(f"{hn_path}: expected 36 distinct encounters")

    builder = RadarFeatureBuilder(vocab_json, catalog_json, CARD_STATIC_DIM_V21, RELIC_STATIC_DIM_V21, POTION_STATIC_DIM_V21)
    strict_dom = build_strict_dom_upgrades(builder)
    cfg = RadarNetV21Config(
        n_cards=builder.n_cards,
        n_relics=builder.n_relics,
        n_potions=builder.n_potions,
        n_enchants=builder.n_enchants,
        n_chars=max(16, builder.n_chars),
        n_acts=4,
        n_encounters=len(encounters_36),
        n_outputs=7,
        d_model=256,
        n_heads=4,
        n_enc_layers=3,
        n_dec_layers=2,
        d_ff=768,
        dropout=0.10,
        card_static_dim=CARD_STATIC_DIM_V21,
        relic_static_dim=RELIC_STATIC_DIM_V21,
        potion_static_dim=POTION_STATIC_DIM_V21,
        use_count_weighted_attn=True,
        use_2d_death_temp=True,
        n_potion_policies=3,
    )

    init_v21_pre = v21 / "models/RadarNet_v21_PRETRAIN_6CHAR.pt"
    if any(sum(counts.values()) for counts in excluded.values()):
        # A historical backbone may have seen a newly excluded seed during fitting or selection.
        print("[PRETRAIN] Legacy split conflicts detected. Starting from scratch.", flush=True)
        init_v21_pre = None
    else:
        state = torch.load(str(init_v21_pre), map_location="cpu", weights_only=True)["model_state_dict"]
        warm_start_v21_into_v22(RadarNetV21(cfg), state, torch.device("cpu"))
        del state
    if args.check_data_only:
        return

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TRAIN v2.2 2-STAGE] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)
    models_out.mkdir(parents=True, exist_ok=False)
    pretrain_ckpt = models_out / "RadarNet_v22_PRETRAIN_6CHAR.pt"
    all_tr = [r for ch in char_list for r in char_splits[ch][0]]
    all_va = [r for ch in char_list for r in char_splits[ch][1]]
    pretrain_state = pretrain_shared_backbone_v22(
        all_tr, all_va, builder, strict_dom, encounters_36, cfg,
        init_v21_pre,
        pretrain_ckpt, device,
        epochs=args.pretrain_epochs, batch_size=args.batch_size, lr=args.lr_pretrain,
    )

    summary_path = models_out / "eval_v22_all_chars_summary.json"
    summary: dict[str, Any] = {
        "version": "v2.2",
        "encounters_36": encounters_36,
        "potion_policies": ["nopot", "natural", "all_in"],
        "potion_loss": "observed_signed_deltas",
        "door_hp_mae_target": "uncapped_boss_frame_hp",
        "legacy_rows_excluded": excluded,
        "warm_start_sha256": file_sha256(init_v21_pre) if init_v21_pre else None,
        "sha256": {},
        "characters": {},
    }
    for ch in char_list:
        tr_r, va_r, te_r = char_splits[ch]
        ep = args.epochs_ironclad if ch == "IRONCLAD" else args.epochs_other
        # Retain release-compatible filenames only inside this run's isolated directory.
        rad_out = models_out / f"RadarNet_v21_{ch}.pt"
        arr_out = models_out / f"ArrivalHPHead_v21_{ch}.pt"
        model, rad_m = finetune_radarnet_v22_char(
            ch, tr_r, va_r, te_r, builder, strict_dom, encounters_36, hard_normals_by_act, cfg,
            pretrain_state, rad_out, device,
            epochs=ep, batch_size=args.batch_size, lr=args.lr_finetune,
        )
        arr_m = {"skipped": True, "reason": "--skip-arrival"} if args.skip_arrival else train_arrival_head_v22(
            ch, arr_dirs_by_char[ch], model, builder, encounters_36, hard_normals_by_act,
            arr_out, device,
        )
        summary["characters"][ch] = {"radar": rad_m, "arrival": arr_m}
        summary["sha256"][rad_out.name] = rad_m["sha256"]
        if not arr_m.get("skipped"):
            summary["sha256"][arr_out.name] = arr_m["sha256"]
        (models_out / f"eval_v22_{ch}.json").write_text(
            json.dumps({"version": "v2.2", "character": ch, "radar": rad_m, "arrival": arr_m}, indent=2),
            encoding="utf-8",
        )
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Side-by-side comparison vs v2.1 baseline if available
    v21_sum_p = v21 / "models_final/eval_v21_all_chars_summary.json"
    if v21_sum_p.is_file():
        v21_sum = json.loads(v21_sum_p.read_text(encoding="utf-8"))
        print("\n=== SIDE-BY-SIDE v2.2 vs v2.1 BARE-MODEL HOLDOUT GATES ===", flush=True)
        for ch in char_list:
            m2 = summary["characters"][ch]["radar"]
            m1 = (v21_sum.get("characters", {}).get(ch, {}) or {}).get("radar", {})
            d7 = m2["d7_potion_policy_crn"]
            print(
                f"[{ch:<11}] "
                f"ece={m2['overall_36_v21_only'].get('death_ece')} (v21:{m1.get('overall_36',{}).get('death_ece')}) | "
                f"hp_mae={m2['overall_36_v21_only'].get('surv_hp_mae')} (v21:{m1.get('overall_36',{}).get('surv_hp_mae')}) | "
                f"d2_split={m2['d2_split_invariance']['max_abs_delta_risk']} (v21:{m1.get('d2_split_invariance',{}).get('max_abs_delta_risk')}) | "
                f"d3_upg_r={m2['d3_upgrade_crn']['delta_rem_hp_r']} (v21:{m1.get('d3_upgrade_crn',{}).get('delta_rem_hp_r')}) | "
                f"d7_21_dr={d7['allin_vs_nat_delta_death_r']} d7_pots_r={d7['allin_vs_nat_delta_pots_r']} "
                f"d7_inv={d7['mono_inv_allin_gt_nat_rate']}/{d7['mono_inv_nat_gt_nopot_rate']}",
                flush=True,
            )

    print("[ALL V2.2 2-STAGE TRAINING DONE]", flush=True)


if __name__ == "__main__":
    main()
