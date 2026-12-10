#!/usr/bin/env python3
"""RadarNet v2.3 + Dual-Mode ArrivalHPHead v2.3 Two-Stage GPU Training & Linux CPU FP32 Head-to-Head Gate Suite.

Implements W2-03 & W2-10 from docs/spirelens-whitebox-v2-optimization-plan.md:
  1. Hard TF32 disable lock (`--disable-tf32`, enforced unconditionally at startup on CUDA matmul & cuDNN).
  2. Full 6,000-seed zero-leakage panel (`v21` 2,750 + `v23_6k` +3,250 = 1,000 seeds/char: 800 train / 100 val / 100 test)
     plus `v22` 3-arm potion-policy CRN dataset (`nopot` / `natural` / `all_in`).
  3. Structural `RadarNet v2.3` (`bounded_low_hp_head=True` + 7th head `uncond_rem_hp_frac` / `exp_rem_hp_frac`),
     warm-started from `RadarNet_v22_PRETRAIN_6CHAR.pt` or `RadarNet_v21_PRETRAIN_6CHAR.pt`:
       - Stage 1: 6-character balanced shared pretraining (10-12 epochs)
       - Stage 2: Per-character expert finetuning (22 epochs) with explicit minibatch `L_relic_delta`
         (`relic_add`, `relic_remove`, `relic_pickup_mut` >= 1,200 pairs/char), upgrade CRN delta,
         potion-policy 3-arm delta, 7th head unconditional remaining HP loss, and `D1` HP ladder monotonicity.
  4. Dual-Mode `ArrivalHPHead v2.3` (`unclipped_residual=True, h_final_dim=384`):
       - Trained jointly on `tier12k` (`12,000` runs unclipped Boss-door HP + `h_final[:, 0]`, 50% `h_final` dropout!)
         and `v21`/`v23_6k` pure-coach arrival records (`has_h_final=0`).
       - Evaluates both Pure-Coach (`has_h_final=0`) and Whitebox-Fusion (`has_h_final=1`) on held-out test sets.
  5. Mandatory Linux CPU FP32 Head-to-Head Gate Verification against release `v2.2`:
       - `D2` homogeneous token split invariance `max |delta_risk| <= 5.0e-5` on CPU FP32 across 6/6 classes;
       - Low-HP (`HP <= 35`) bare-model `surv_p90_hp >= HP` violation count `== 0` across 6/6 classes;
       - Side-by-side comparison vs release `v2.2` on held-out test (`d4_relic_crn.delta_death_r`,
         `act3_cross_act.surv_hp_r`, `overall_36.death_mae`, and unclipped raw `door_hp_mae_raw`, plus
         `has_h_final=1` beating `has_h_final=0` on `6/6` classes).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import stat
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

# W2-03 / W2-10: Unconditionally disable TF32 before any CUDA context initialization!
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

_THIS_DIR = Path(__file__).resolve().parent
for _cand in (_THIS_DIR.parent / "server", _THIS_DIR / "server", _THIS_DIR):
    if (_cand / "radar_model.py").is_file() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from radar_dataset import (  # noqa: E402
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
from radar_model import (  # noqa: E402
    ARRIVAL_FEAT_DIM,
    ArrivalHPHead,
    RadarNetV21,
    RadarNetV21Config,
    count_parameters,
    load_radar_model_from_ckpt,
)

SUPPORTED_CHARS = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")
EXPECTED_WB_EVAL_FINAL_SHA256 = "967507b3f46d92def9a6400c2116cb63196a3daf8ad89f15e6267fc5ab86c5c9"
_RISKY_UPG_KWS = {"Innate", "Exhaust", "Ethereal", "Unplayable", "Eternal"}


def enforce_no_tf32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
        raise RuntimeError("TF32 MUST remain disabled for W2-10 exact FP32 split invariance!")


def set_seed(seed: int) -> None:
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


def verify_sealed_wb_eval_final(wb_prep_dir: Path) -> dict[str, Any]:
    ef = wb_prep_dir / "seeds/wb_eval_final.txt"
    if not ef.is_file():
        raise FileNotFoundError(f"Missing sealed wb_eval_final.txt at {ef}")
    mode_oct = stat.S_IMODE(ef.stat().st_mode)
    if mode_oct not in (0o400, 0o444):
        raise PermissionError(f"wb_eval_final.txt mode changed to {oct(mode_oct)} (expected 0400)!")
    sha = file_sha256(ef)
    if sha != EXPECTED_WB_EVAL_FINAL_SHA256:
        raise ValueError(f"wb_eval_final.txt SHA-256 mismatch: {sha} != {EXPECTED_WB_EVAL_FINAL_SHA256}")
    return {"path": str(ef), "mode": oct(mode_oct), "sha256": sha}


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


class RadarDatasetV23(Dataset):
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
        self._aug_rng = random.Random(20261210)

        self.encoded = [builder.encode_state(r) for r in records]
        self.targets = [builder.extract_targets(r, self.enc_to_idx, len(self.encounters)) for r in records]
        self.state_id_to_idx = {r["state_id"]: i for i, r in enumerate(records)}

        self.cf_pairs: list[tuple[int, int]] = []
        self.strict_relic_pairs: list[tuple[int, int]] = []
        self.upgrade_pairs: list[tuple[int, int, int]] = []
        self.hp_ladder_pairs: list[tuple[int, int]] = []
        self.potion_policy_triples: list[tuple[int, int, int]] = []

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
                elif cf_t in ("relic_add", "relic_remove", "relic_pickup_mut") or (
                    cf_t.startswith("relic_")
                    and (
                        str(bid).endswith("_crnbase")
                        or str(bid).endswith("_rel_base")
                        or str(bid).endswith("_base")
                    )
                ):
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


def warm_start_into_v23(model: RadarNetV21, src_sd: dict[str, torch.Tensor], device: torch.device) -> None:
    """Load v2.2 (or v2.1) checkpoint weights cleanly into RadarNet v2.3 (`bounded_low_hp_head=True`)."""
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
            model.potion_policy_emb.weight[1].zero_()
    model.load_state_dict(cur, strict=True)
    print(f"[WARM-START v2.3] loaded_exact={loaded_exact} expanded_run_proj={expanded}", flush=True)


@torch.no_grad()
def predict_dataset(
    model: nn.Module,
    ds: RadarDatasetV23,
    device: torch.device,
    batch_size: int = 256,
    *,
    allow_bf16: bool = False,
) -> dict[str, np.ndarray]:
    model.eval()
    keys = (
        "death_logit_raw",
        "p_death",
        "surv_mean_hp",
        "surv_p10_hp",
        "surv_p50_hp",
        "surv_p90_hp",
        "mean_pots",
        "exp_rem_hp_frac",
    )
    outs: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    use_bf16 = bool(allow_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    for off in range(0, len(ds), batch_size):
        items = [ds[i] for i in range(off, min(len(ds), off + batch_size))]
        batch = collate_radar_batch(items)
        bdev = {k: v.to(device, non_blocking=True) for k, v in batch.items() if torch.is_tensor(v)}
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            o = model(bdev)
        for k in keys:
            outs[k].append(o[k].float().cpu().numpy())
    res = {k: np.concatenate(v, axis=0) for k, v in outs.items()}
    res["uncond_rem_hp_frac"] = res["exp_rem_hp_frac"]
    return res


def fit_death_temperatures_2d(model: RadarNetV21, val_ds: RadarDatasetV23, device: torch.device) -> tuple[list[float], list[list[float]]]:
    preds = predict_dataset(model, val_ds, device, allow_bf16=False)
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


def compute_structured_step_loss_v23(
    model: RadarNetV21,
    bdev: dict[str, torch.Tensor],
    tr_ds: RadarDatasetV23,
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
    l_rem = (F.smooth_l1_loss(out["uncond_rem_hp_frac"], bdev["exp_rem_hp_frac"], reduction="none", beta=0.05) * m).sum() / m_den

    pred_risk = (out["p_death"] * 100.0 + (1.0 - out["p_death"]) * out["surv_mean_hp"]) / 25.0
    true_risk = (bdev["p_death"] * 100.0 + (1.0 - bdev["p_death"]) * bdev["surv_mean_hp"]) / 25.0
    rm = m * sm
    pr24, tr24, m24 = pred_risk[:, :24], true_risk[:, :24], rm[:, :24]
    pair_m = m24.unsqueeze(2) * m24.unsqueeze(1)
    l_rank = (
        F.smooth_l1_loss(pr24.unsqueeze(2) - pr24.unsqueeze(1), tr24.unsqueeze(2) - tr24.unsqueeze(1), reduction="none", beta=0.20)
        * pair_m
    ).sum() / pair_m.sum().clamp(min=1.0)

    loss = 2.6 * l_death + 1.25 * l_mean + 0.65 * (l_p10 + l_p50 + l_p90) + 0.45 * l_pots + 2.0 * l_rem + 1.35 * l_rank

    # 1. D1: HP Ladder Monotonicity + Paired Delta
    if tr_ds.hp_ladder_pairs and (step_idx % 2 == 0):
        k_h = min(32, len(tr_ds.hp_ladder_pairs))
        h_items = []
        for lo_i, hi_i in pair_rng.sample(tr_ds.hp_ladder_pairs, k_h):
            h_items.extend([tr_ds[lo_i], tr_ds[hi_i]])
        hb = {k: v.to(device, non_blocking=True) for k, v in collate_radar_batch(h_items).items() if torch.is_tensor(v)}
        ho = model(hb)
        hm = hb["mask"][0::2] * hb["mask"][1::2]
        hm_den = hm.sum().clamp(min=1.0)
        l_h_mono = (
            F.relu(ho["p_death"][1::2] - ho["p_death"][0::2]).mean()
            + F.relu(ho["uncond_rem_hp_frac"][0::2] - ho["uncond_rem_hp_frac"][1::2]).mean()
        )
        dp_h = ho["p_death"][1::2] - ho["p_death"][0::2]
        dt_h = hb["p_death"][1::2] - hb["p_death"][0::2]
        dr_h = ho["uncond_rem_hp_frac"][1::2] - ho["uncond_rem_hp_frac"][0::2]
        drt_h = hb["exp_rem_hp_frac"][1::2] - hb["exp_rem_hp_frac"][0::2]
        l_h_delta = (
            (F.smooth_l1_loss(dp_h, dt_h, reduction="none", beta=0.05) * hm).sum() / hm_den
            + (F.smooth_l1_loss(dr_h, drt_h, reduction="none", beta=0.05) * hm).sum() / hm_den
        )
        loss = loss + 5.0 * l_h_mono + 2.8 * l_h_delta

    # 2. D3: Paired Upgrade CRN Delta + Strict-Dominance Hinge
    if tr_ds.upgrade_pairs and (step_idx % 2 == 0):
        k_u = min(36, len(tr_ds.upgrade_pairs))
        chosen_u = pair_rng.sample(tr_ds.upgrade_pairs, k_u)
        u_items, sdom_flags = [], []
        for bi, ui, sdom in chosen_u:
            u_items.extend([tr_ds[bi], tr_ds[ui]])
            sdom_flags.append(float(sdom))
        ub = {k: v.to(device, non_blocking=True) for k, v in collate_radar_batch(u_items).items() if torch.is_tensor(v)}
        uo = model(ub)
        um = ub["mask"][0::2] * ub["mask"][1::2]
        usm = ub["surv_mask"][0::2] * ub["surv_mask"][1::2]
        sdom_t = torch.tensor(sdom_flags, dtype=torch.float32, device=device).unsqueeze(1)
        dp_u = uo["p_death"][1::2] - uo["p_death"][0::2]
        dt_u = ub["p_death"][1::2] - ub["p_death"][0::2]
        dr_u = uo["uncond_rem_hp_frac"][1::2] - uo["uncond_rem_hp_frac"][0::2]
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
            + (F.relu(uo["uncond_rem_hp_frac"][0::2] - uo["uncond_rem_hp_frac"][1::2]) * sdom_t).mean()
        )
        loss = loss + l_u_delta + 3.0 * l_u_sdom

    # 3. D4 (W2-10 Strengthened): Every-Step Dense Strict-CRN Relic Pair Delta (`L_relic_delta`)
    if tr_ds.strict_relic_pairs:
        k_r = min(48, len(tr_ds.strict_relic_pairs))
        r_items = []
        for bi, ri in pair_rng.sample(tr_ds.strict_relic_pairs, k_r):
            r_items.extend([tr_ds[bi], tr_ds[ri]])
        rb = {k: v.to(device, non_blocking=True) for k, v in collate_radar_batch(r_items).items() if torch.is_tensor(v)}
        ro = model(rb)
        rm0 = rb["mask"][0::2] * rb["mask"][1::2]
        rsm0 = rb["surv_mask"][0::2] * rb["surv_mask"][1::2]
        l_r = (
            7.5 * (F.smooth_l1_loss(ro["p_death"][1::2] - ro["p_death"][0::2], rb["p_death"][1::2] - rb["p_death"][0::2], reduction="none", beta=0.025) * rm0).sum() / rm0.sum().clamp(min=1.0)
            + 4.5 * (F.smooth_l1_loss(ro["uncond_rem_hp_frac"][1::2] - ro["uncond_rem_hp_frac"][0::2], rb["exp_rem_hp_frac"][1::2] - rb["exp_rem_hp_frac"][0::2], reduction="none", beta=0.025) * rm0).sum() / rm0.sum().clamp(min=1.0)
            + 1.8 * (F.smooth_l1_loss((ro["surv_mean_hp"][1::2] - ro["surv_mean_hp"][0::2]) / 15.0, (rb["surv_mean_hp"][1::2] - rb["surv_mean_hp"][0::2]) / 15.0, reduction="none", beta=0.10) * rsm0).sum() / rsm0.sum().clamp(min=1.0)
        )
        loss = loss + l_r

    # 4. D7: Paired 3-Arm Potion-Policy CRN Delta (nopot / natural / all_in)
    if tr_ds.potion_policy_triples and (step_idx % 2 == 1):
        k_p = min(20, len(tr_ds.potion_policy_triples))
        p_items = []
        for i0, i1, i2 in pair_rng.sample(tr_ds.potion_policy_triples, k_p):
            p_items.extend([tr_ds[i0], tr_ds[i1], tr_ds[i2]])
        pb = {k: v.to(device, non_blocking=True) for k, v in collate_radar_batch(p_items).items() if torch.is_tensor(v)}
        po = model(pb)
        pm = pb["mask"][0::3] * pb["mask"][1::3] * pb["mask"][2::3]
        psm = pb["surv_mask"][0::3] * pb["surv_mask"][1::3] * pb["surv_mask"][2::3]
        pm_den = pm.sum().clamp(min=1.0)
        psm_den = psm.sum().clamp(min=1.0)

        l_p_pt = (
            1.5 * (F.binary_cross_entropy_with_logits(po["death_logit_raw"], pb["p_death"], reduction="none") * pb["mask"]).sum() / pb["mask"].sum().clamp(min=1.0)
            + 1.5 * (F.smooth_l1_loss(po["mean_pots"], pb["mean_pots"], reduction="none", beta=0.15) * pb["mask"]).sum() / pb["mask"].sum().clamp(min=1.0)
            + 1.0 * (F.smooth_l1_loss(po["uncond_rem_hp_frac"], pb["exp_rem_hp_frac"], reduction="none", beta=0.05) * pb["mask"]).sum() / pb["mask"].sum().clamp(min=1.0)
        )
        pd0, pd1, pd2 = po["p_death"][0::3], po["p_death"][1::3], po["p_death"][2::3]
        yd0, yd1, yd2 = pb["p_death"][0::3], pb["p_death"][1::3], pb["p_death"][2::3]
        rm0, rm1, rm2 = po["uncond_rem_hp_frac"][0::3], po["uncond_rem_hp_frac"][1::3], po["uncond_rem_hp_frac"][2::3]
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
        loss = loss + l_p_pt + l_p_delta

    return loss


@torch.no_grad()
def evaluate_bare_model_gates_v23(
    model: nn.Module,
    test_ds: RadarDatasetV23,
    builder: RadarFeatureBuilder,
    encounters: list[str],
    hard_normals_12: list[str],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate bare-model D1-D8 gates strictly in FP32 (allow_bf16=False)."""
    enforce_no_tf32()
    preds = predict_dataset(model, test_ds, device, allow_bf16=False)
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
            "death_ece": round(compute_ece(pp, yp), 5),
            "death_mae": round(float(np.mean(np.abs(pp - yp))), 5),
            "death_brier": round(float(np.mean((pp - yp) ** 2)), 5),
            "exp_rem_hp_r": round(safe_pearson(pr, yr), 4),
            "exp_rem_hp_mae": round(float(np.mean(np.abs(pr - yr))), 5),
        }
        if int(sm.sum()) > 0:
            pm, ym = p_mean[row_mask][:, col_indices][sm], y_mean[row_mask][:, col_indices][sm]
            out_m["surv_hp_r"] = round(safe_pearson(pm, ym), 4)
            out_m["surv_hp_mae"] = round(float(np.mean(np.abs(pm - ym))), 3)
            out_m["p10_mae"] = round(float(np.mean(np.abs(p_p10[row_mask][:, col_indices][sm] - y_p10[row_mask][:, col_indices][sm]))), 3)
            out_m["p50_mae"] = round(float(np.mean(np.abs(p_p50[row_mask][:, col_indices][sm] - y_p50[row_mask][:, col_indices][sm]))), 3)
            out_m["p90_mae"] = round(float(np.mean(np.abs(p_p90[row_mask][:, col_indices][sm] - y_p90[row_mask][:, col_indices][sm]))), 3)
            out_m["pots_mae"] = round(float(np.mean(np.abs(p_pots[row_mask][:, col_indices][mm] - y_pots[row_mask][:, col_indices][mm]))), 4)
        return out_m

    N = len(test_ds)
    all_rows = np.ones(N, dtype=bool)
    non_pot_pol_rows = np.array([not str(r.get("cf_type", "")).startswith("v22_pot_") for r in test_ds.records], dtype=bool)
    enc_to_idx = {e: i for i, e in enumerate(encounters)}
    idx_24 = list(range(min(24, len(encounters))))
    idx_hn = [enc_to_idx[e] for e in hard_normals_12 if e in enc_to_idx]
    idx_a3 = [enc_to_idx[b] for b in ACT_ENCOUNTERS["GLORY"]["bosses"] if b in enc_to_idx]

    # D1 Gate + Exact Low-HP Violation Cell Count (HP <= 35)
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

    hp_arr = np.array([float(r.get("hp", 80)) for r in test_ds.records], dtype=np.float32)[:, None]
    hp_grid_full = hp_arr.repeat(len(encounters), axis=1)
    low_hp_all_cells = hp_arr <= 35.0
    low_hp_masked = low_hp_all_cells & (masks > 0.5) & (p_pd < 0.95)
    low_hp_viol_cells_all = int(np.sum(p_p90[low_hp_all_cells.repeat(len(encounters), axis=1)] >= hp_grid_full[low_hp_all_cells.repeat(len(encounters), axis=1)]))
    low_hp_viol_cells_masked = int(np.sum(p_p90[low_hp_masked] >= hp_grid_full[low_hp_masked]))
    trunc_viol = float(low_hp_viol_cells_masked / max(1, int(low_hp_masked.sum())))

    # Synthetic 1..35 HP sweep on real test states to stress-test every HP integer <= 35
    synth_low_hp_viol = 0
    probe_recs = [r for r in test_ds.records if r.get("cf_type", "base").endswith("base")][:30] or test_ds.records[:30]
    synth_items = []
    synth_hps = []
    for ri_p, pr_rec in enumerate(probe_recs):
        for h_probe in (1, 2, 5, 12, 20, 28, 35):
            mhp_p = max(45, int(pr_rec.get("max_hp", 80)))
            synth_items.append(builder.encode_state(dict(pr_rec, hp=h_probe, max_hp=mhp_p)))
            synth_hps.append(h_probe)
    if synth_items:
        sb = {k: v.to(device) for k, v in collate_radar_batch(synth_items).items() if torch.is_tensor(v)}
        sp90 = model(sb)["surv_p90_hp"].float().cpu().numpy()
        shp_col = np.asarray(synth_hps, dtype=np.float32)[:, None]
        synth_low_hp_viol = int(np.sum(sp90 >= shp_col))

    # D2 Gate: Exact Token Split Invariance in pure FP32 (checked across up to 64 multi-copy test states)
    max_split_diff = 0.0
    split_checked = 0
    for rec in test_ds.records:
        if split_checked >= 64:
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
            sb0 = {k: v.to(device) for k, v in collate_radar_batch([e0]).items() if torch.is_tensor(v)}
            sb1 = {k: v.to(device) for k, v in collate_radar_batch([e1]).items() if torch.is_tensor(v)}
            so0, so1 = model(sb0), model(sb1)
            r0 = so0["p_death"][0] * 100.0 + (1.0 - so0["p_death"][0]) * so0["surv_mean_hp"][0]
            r1 = so1["p_death"][0] * 100.0 + (1.0 - so1["p_death"][0]) * so1["surv_mean_hp"][0]
            max_split_diff = max(max_split_diff, float((r1 - r0).abs().max().item()))
            split_checked += 1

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

    ut, up = np.array(upg_true_d), np.array(upg_pred_d)
    utr, upr = np.array(upg_true_r), np.array(upg_pred_r)
    rt, rp = np.array(rel_true_d), np.array(rel_pred_d)
    rtr, rpr = np.array(rel_true_r), np.array(rel_pred_r)
    sig_r = np.abs(rt) >= 0.02
    cross_a3_rows = np.array([r.get("act_name", "") != "GLORY" for r in test_ds.records], dtype=bool)

    return {
        "n_test_records": N,
        "eval_device": str(device),
        "tf32_disabled": (not torch.backends.cuda.matmul.allow_tf32) and (not torch.backends.cudnn.allow_tf32),
        "d1_hp_mono": {
            "n_pairs": hp_tot_cnt,
            "inv_rate": round(hp_inv_cnt / max(1, hp_tot_cnt), 4),
            "max_inv_pp": round(hp_max_inv_pp, 3),
            "low_hp_p90_ge_hp_cells_masked": low_hp_viol_cells_masked,
            "low_hp_p90_ge_hp_cells_all": low_hp_viol_cells_all,
            "synth_1_to_35_p90_ge_hp_cells": synth_low_hp_viol,
            "low_hp_trunc_viol_rate": round(trunc_viol, 6),
        },
        "d2_split_invariance": {
            "checked_states": split_checked,
            "max_abs_delta_risk": round(max_split_diff, 8),
            "passes_5e5_gate": bool(max_split_diff <= 5.0e-5),
        },
        "d3_upgrade_crn": {
            "n_pairs": len(test_ds.upgrade_pairs),
            "n_evals": len(upg_true_d),
            "delta_death_r": round(safe_pearson(ut, up), 4),
            "delta_rem_hp_r": round(safe_pearson(utr, upr), 4),
            "strict_dom_fp_gt05_rate": round(strict_fp / max(1, strict_tot), 4),
        },
        "d4_relic_crn": {
            "n_pairs": len(test_ds.strict_relic_pairs),
            "n_evals": len(rel_true_d),
            "delta_death_r": round(safe_pearson(rt, rp), 4),
            "delta_rem_hp_r": round(safe_pearson(rtr, rpr), 4),
            "sign_acc_gt2pp": round(float(np.mean(np.sign(rt[sig_r]) == np.sign(rp[sig_r]))), 4) if int(sig_r.sum()) else 0.0,
        },
        "overall_36": _subset_metrics(all_rows, list(range(len(encounters)))),
        "overall_36_non_potpol": _subset_metrics(non_pot_pol_rows, list(range(len(encounters)))),
        "orig_24": _subset_metrics(all_rows, idx_24),
        "hard_normals_12": _subset_metrics(all_rows, idx_hn),
        "act3_cross_act": _subset_metrics(cross_a3_rows, idx_a3),
    }


def _parse_manifest_seed_splits(manifest_path: Path, character: str) -> dict[int, str]:
    panel = json.loads(manifest_path.read_text(encoding="utf-8"))
    if panel.get("character") and str(panel["character"]).upper() != character:
        raise ValueError(f"{manifest_path}: character {panel.get('character')} != {character}")
    seed_entries = panel.get("seeds") or panel.get("all_seeds") or panel.get("supplement_seeds") or []
    out: dict[int, str] = {}
    for s in seed_entries:
        raw_int = s.get("reset_int", s.get("seed_int"))
        if raw_int is None and isinstance(s.get("seed"), str):
            raw_int = int(s["seed"], 36)
        if raw_int is None:
            raise ValueError(f"{manifest_path}: seed entry missing reset_int/seed_int: {s}")
        sp = str(s["split"])
        if sp not in ("train", "val", "test"):
            raise ValueError(f"{manifest_path}: invalid split {sp!r}")
        k = int(raw_int)
        if k in out and out[k] != sp:
            raise ValueError(f"{manifest_path}: conflicting split for seed {k}")
        out[k] = sp
    return out


def panel_splits_6k(v21_dir: Path, v23_dir: Path, character: str) -> dict[int, str]:
    m21 = _parse_manifest_seed_splits(v21_dir / f"data/manifests/{character}_v21_manifest.json", character)
    m23_path: Path | None = None
    for cand in (
        v23_dir / f"manifests/{character}_v23_combined_1000_manifest.json",
        v23_dir / f"manifests/{character}_v23_supplement_manifest.json",
        v23_dir / f"manifests/{character}_v23_manifest.json",
        v23_dir / f"data/manifests/{character}_v23_combined_1000_manifest.json",
        v23_dir / f"data/manifests/{character}_v23_manifest.json",
    ):
        if cand.is_file():
            m23_path = cand
            break
    if m23_path is None:
        raise FileNotFoundError(f"Missing v23 manifest for {character} under {v23_dir / 'manifests'}")
    m23 = _parse_manifest_seed_splits(m23_path, character)

    merged = dict(m21)
    for k, sp in m23.items():
        if k in merged and merged[k] != sp:
            raise ValueError(f"{character}: seed {k} split conflict between v21 ({merged[k]}) and v23 ({sp})!")
        merged[k] = sp
    sp_counts = Counter(merged.values())
    if len(merged) != 1000 or sp_counts["train"] != 800 or sp_counts["val"] != 100 or sp_counts["test"] != 100:
        raise ValueError(
            f"{character}: expected 1,000 seeds (800/100/100), got total={len(merged)} splits={dict(sp_counts)}"
        )
    return merged


def seed_key(row: dict[str, Any]) -> int | None:
    if row.get("seed_int") is not None:
        return int(row["seed_int"])
    seed = row.get("seed")
    return int(seed, 36) if isinstance(seed, str) else seed


def radar_data_dirs_v23(work: Path, v22: Path, v23: Path, ch: str) -> list[Path]:
    cl = ch.lower()
    legacy = [work / f"data/v2_truth_{cl}"]
    if ch == "IRONCLAD":
        legacy = [
            work / "data/radar_v1",
            work / "data/radar_v12_act3probe",
            *legacy,
            work / "data/v2_truth_ironclad_vt",
        ]
    v23_sub = v23 / f"v23_truth_{cl}"
    if not v23_sub.exists():
        v23_sub = v23 / f"data/v23_truth_{cl}"
    return [*legacy, work / f"v21/data/v21_truth_{cl}", v22 / f"data/v22_potion_policy_{cl}", v23_sub]


def load_char_splits_v23(
    data_dirs: list[Path],
    *,
    character: str,
    expected_6k: dict[int, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    tr: list[dict[str, Any]] = []
    va: list[dict[str, Any]] = []
    te: list[dict[str, Any]] = []
    buckets = {"train": tr, "val": va, "test": te}
    seen: dict[str, dict[str, Any]] = {}
    seed_splits: dict[int, str] = {}

    for dd in data_dirs:
        is_panel = dd.name.startswith(("v21_truth_", "v22_potion_policy_", "v23_truth_"))
        if not dd.exists():
            if is_panel:
                raise FileNotFoundError(f"Missing required radar panel directory {dd}")
            continue
        rows = load_radar_records(dd, split=None, include_cf=True)
        if not rows:
            raise ValueError(f"{dd}: 0 records loaded")
        for r in rows:
            if r.get("character", character) != character:
                raise ValueError(f"{dd}: unexpected character {r.get('character')} != {character}")
            sid = r.get("state_id")
            sp = r.get("split")
            if not sid or sp not in buckets:
                raise ValueError(f"{dd}: invalid state_id/split {sid!r}/{sp!r}")
            seed = seed_key(r)
            if is_panel:
                if seed is None or seed not in expected_6k or expected_6k[seed] != sp:
                    raise ValueError(f"{dd}: {character} seed {seed} split {sp} conflicts with 6k manifest")
            previous = seen.setdefault(sid, r)
            if previous is not r:
                continue
            if not is_panel and seed is not None and seed_splits.setdefault(seed, sp) != sp:
                raise ValueError(f"{dd}: legacy seed {seed} crosses splits")
            buckets[sp].append(r)
    return tr, va, te


def load_training_splits_v23(work: Path, v22: Path, v23: Path, char_list: list[str]):
    frozen_all: dict[int, str] = {}
    splits: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]] = {}
    for ch in char_list:
        exp = panel_splits_6k(work / "v21", v23, ch)
        if frozen_all.keys() & exp.keys():
            raise ValueError(f"{ch}: duplicate seed across 6,000-seed character manifests!")
        frozen_all.update(exp)
        splits[ch] = load_char_splits_v23(radar_data_dirs_v23(work, v22, v23, ch), character=ch, expected_6k=exp)

    owners = dict(frozen_all)
    for i in (2, 1, 0):
        for parts in splits.values():
            for row in parts[i]:
                k = seed_key(row)
                if k is not None:
                    owners.setdefault(k, row["split"])

    excluded: dict[str, dict[str, int]] = {}
    for ch, parts in splits.items():
        counts: dict[str, int] = {}
        for name, rows in zip(("train", "val", "test"), parts):
            n0 = len(rows)
            rows[:] = [row for row in rows if owners.get(seed_key(row), name) == name]
            counts[name] = n0 - len(rows)
        excluded[ch] = counts
        print(f"[SPLIT v2.3 {ch}] tr={len(parts[0])} va={len(parts[1])} te={len(parts[2])} excluded_legacy={counts}", flush=True)
    return splits, excluded


def pretrain_shared_backbone_v23(
    all_tr_recs: list[dict[str, Any]],
    all_va_recs: list[dict[str, Any]],
    builder: RadarFeatureBuilder,
    strict_dom: set[str],
    encounters_36: list[str],
    cfg: RadarNetV21Config,
    init_ckpt: Path | None,
    out_ckpt: Path,
    device: torch.device,
    epochs: int = 11,
    batch_size: int = 128,
    lr: float = 3.8e-4,
) -> dict[str, torch.Tensor]:
    enforce_no_tf32()
    t0 = time.perf_counter()
    tr_ds = RadarDatasetV23(all_tr_recs, builder, strict_dom, encounters=encounters_36, split_augment_prob=0.15)
    va_ds = RadarDatasetV23(all_va_recs, builder, strict_dom, encounters=encounters_36, split_augment_prob=0.0)

    char_counts = Counter(str(r.get("character", "IRONCLAD")) for r in all_tr_recs)
    sample_w = [
        (2.5 if str(r.get("cf_type", "")).startswith(("v22_pot_", "relic_")) else 1.0)
        / max(1, char_counts[str(r.get("character", "IRONCLAD"))])
        for r in all_tr_recs
    ]
    sampler = WeightedRandomSampler(sample_w, num_samples=min(len(all_tr_recs), 96_000), replacement=True)
    tr_loader = DataLoader(
        tr_ds,
        batch_size=batch_size,
        sampler=sampler,
        collate_fn=collate_radar_batch,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    model = RadarNetV21(cfg).to(device)
    if init_ckpt is not None and init_ckpt.is_file():
        ck = torch.load(str(init_ckpt), map_location="cpu", weights_only=True)
        warm_start_into_v23(model, ck["model_state_dict"], device)

    print(
        f"[STAGE 1 v2.3 PRETRAIN] params={count_parameters(model):,} | tr={len(tr_ds)} "
        f"relic_pairs={len(tr_ds.strict_relic_pairs)} pot_triples={len(tr_ds.potion_policy_triples)} | epochs={epochs}",
        flush=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    total_steps = max(1, epochs * len(tr_loader))
    warmup_steps = max(1, min(len(tr_loader), total_steps // 6))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup_steps
        if s < warmup_steps
        else 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup_steps) / max(1, total_steps - warmup_steps)))),
    )
    pair_rng = random.Random(20261210)
    best_vl, best_st = 1e9, None

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss, n_steps = 0.0, 0
        for batch in tr_loader:
            bdev = {k: v.to(device, non_blocking=True) for k, v in batch.items() if torch.is_tensor(v)}
            opt.zero_grad(set_to_none=True)
            loss = compute_structured_step_loss_v23(model, bdev, tr_ds, pair_rng, device, n_steps)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.detach().item())
            n_steps += 1

        vp = predict_dataset(model, va_ds, device, allow_bf16=False)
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
        print(
            f"  [PRETRAIN v2.3] ep {ep:02d}/{epochs} | tr_loss={ep_loss/max(1,n_steps):.4f} | "
            f"val_brier={v_brier:.4f} val_hp={v_hp:.2f} el={el:.0f}s ETA={eta:.0f}s",
            flush=True,
        )

    assert best_st is not None
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"version": "radarnet_v2.3_pretrain", "model_config": cfg.to_dict(), "model_state_dict": best_st}, str(out_ckpt))
    print(f"[STAGE 1 v2.3 SAVED] {out_ckpt} (wall={time.perf_counter()-t0:.0f}s)", flush=True)
    return best_st


def finetune_radarnet_v23_char(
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
    v22_ckpt: Path | None,
    device: torch.device,
    epochs: int = 22,
    batch_size: int = 128,
    lr: float = 3.0e-4,
) -> tuple[RadarNetV21, dict[str, Any]]:
    enforce_no_tf32()
    t0 = time.perf_counter()
    tr_ds = RadarDatasetV23(tr_recs, builder, strict_dom, encounters=encounters_36, split_augment_prob=0.15)
    va_ds = RadarDatasetV23(va_recs, builder, strict_dom, encounters=encounters_36, split_augment_prob=0.0)
    te_ds = RadarDatasetV23(te_recs, builder, strict_dom, encounters=encounters_36, split_augment_prob=0.0)
    print(
        f"[STAGE 2 v2.3 {char_name}] tr/va/te={len(tr_ds)}/{len(va_ds)}/{len(te_ds)} | "
        f"HP={len(tr_ds.hp_ladder_pairs)}/{len(te_ds.hp_ladder_pairs)} | "
        f"Upg={len(tr_ds.upgrade_pairs)}/{len(te_ds.upgrade_pairs)} | "
        f"Rel={len(tr_ds.strict_relic_pairs)}/{len(te_ds.strict_relic_pairs)} | "
        f"PotTriples={len(tr_ds.potion_policy_triples)}/{len(te_ds.potion_policy_triples)}",
        flush=True,
    )

    model = RadarNetV21(cfg).to(device)
    if pretrain_state is not None:
        warm_start_into_v23(model, pretrain_state, device)
    n_params = count_parameters(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    tr_loader = DataLoader(
        tr_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_radar_batch,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )
    total_steps = max(1, epochs * len(tr_loader))
    warmup_steps = max(1, min(2 * len(tr_loader), total_steps // 8))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup_steps
        if s < warmup_steps
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup_steps) / max(1, total_steps - warmup_steps)))),
    )

    best_val_loss, best_state = 1e9, None
    pair_rng = random.Random(20261210 ^ sum(ord(c) for c in char_name))

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss, n_steps = 0.0, 0
        for batch in tr_loader:
            bdev = {k: v.to(device, non_blocking=True) for k, v in batch.items() if torch.is_tensor(v)}
            opt.zero_grad(set_to_none=True)
            loss = compute_structured_step_loss_v23(model, bdev, tr_ds, pair_rng, device, n_steps)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.detach().item())
            n_steps += 1

        vp = predict_dataset(model, va_ds, device, allow_bf16=False)
        vm = np.stack([t["mask"] for t in va_ds.targets], axis=0) > 0.5
        vsm = np.stack([t["surv_mask"] for t in va_ds.targets], axis=0) > 0.5
        vy_pd = np.stack([t["p_death"] for t in va_ds.targets], axis=0)
        vy_hp = np.stack([t["surv_mean_hp"] for t in va_ds.targets], axis=0)
        vy_rm = np.stack([t["exp_rem_hp_frac"] for t in va_ds.targets], axis=0)
        vy_pt = np.stack([t["mean_pots"] for t in va_ds.targets], axis=0)
        v_brier = float(np.mean((vp["p_death"][vm] - vy_pd[vm]) ** 2))
        v_mae = float(np.mean(np.abs(vp["p_death"][vm] - vy_pd[vm])))
        v_hp_mae = float(np.mean(np.abs(vp["surv_mean_hp"][vsm] - vy_hp[vsm])))
        v_rm_mae = float(np.mean(np.abs(vp["exp_rem_hp_frac"][vm] - vy_rm[vm])))
        v_pt_mae = float(np.mean(np.abs(vp["mean_pots"][vm] - vy_pt[vm])))
        v_score = v_brier * 18.0 + v_mae * 4.0 + v_hp_mae / 15.0 + v_rm_mae * 5.0 + v_pt_mae * 0.8
        if v_score < best_val_loss:
            best_val_loss = v_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            el = time.perf_counter() - t0
            print(
                f"  [{char_name}] ep {ep:02d}/{epochs} | tr_loss={ep_loss/max(1,n_steps):.4f} | "
                f"val_brier={v_brier:.4f} val_mae={v_mae:.4f} val_hp={v_hp_mae:.2f} el={el:.0f}s",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    temps_1d, temps_2d = fit_death_temperatures_2d(model, va_ds, device)
    hard_12 = [e for a in ACT_NAMES for e in hard_normals_by_act.get(a, [])]

    # Mandatory Linux CPU FP32 gate verification + head-to-head comparison against release v2.2 on exact same test_ds!
    cpu_dev = torch.device("cpu")
    model_cpu = RadarNetV21(cfg).to(cpu_dev).eval()
    model_cpu.load_state_dict({k: v.detach().float().cpu() for k, v in model.state_dict().items()})
    holdout_cpu = evaluate_bare_model_gates_v23(model_cpu, te_ds, builder, encounters_36, hard_12, cpu_dev)

    v22_cpu_metrics: dict[str, Any] | None = None
    if v22_ckpt is not None and v22_ckpt.is_file():
        ck22 = torch.load(str(v22_ckpt), map_location=cpu_dev, weights_only=False)
        m22_cpu = load_radar_model_from_ckpt(ck22, cpu_dev)
        v22_cpu_metrics = evaluate_bare_model_gates_v23(m22_cpu, te_ds, builder, encounters_36, hard_12, cpu_dev)
        holdout_cpu["v22_head_to_head_cpu_fp32"] = v22_cpu_metrics

    holdout_cpu["train_wall_seconds"] = round(time.perf_counter() - t0, 1)
    holdout_cpu["n_params"] = n_params

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": "radarnet_v2.3",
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
            "holdout_summary": holdout_cpu,
        },
        str(out_ckpt),
    )
    holdout_cpu["sha256"] = file_sha256(out_ckpt)
    print(f"[{char_name}] Saved {out_ckpt} (sha256={holdout_cpu['sha256'][:12]})", flush=True)
    return model, holdout_cpu


def _load_static_arrival_rows(arrival_dirs: list[Path], character: str) -> list[dict[str, Any]]:
    import gzip

    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for dd in arrival_dirs:
        if not dd.exists():
            continue
        merged_jl = dd / "arrival_hp_dataset.jsonl"
        merged_gz = dd / "arrival_hp_dataset.jsonl.gz"
        if merged_jl.is_file():
            files = [merged_jl]
        elif merged_gz.is_file():
            files = [merged_gz]
        else:
            files = sorted(list((dd / "arrival_shards").glob("*.jsonl")) + list((dd / "arrival_shards").glob("*.jsonl.gz")))
        for fp in files:
            opener = gzip.open if fp.name.endswith(".gz") else open
            with opener(fp, "rt", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if r.get("character") != character or r.get("split") not in ("train", "val", "test"):
                        continue
                    if r.get("reached_boss") not in (0, 1) or float(r.get("max_hp", 0)) <= 0:
                        continue
                    sid = str(r.get("state_id") or "")
                    if sid:
                        if sid in seen_ids:
                            continue
                        seen_ids.add(sid)
                    rows.append(r)
    return rows


def _load_tier12k_arrival_bundle(tier12k_dir: Path, character: str) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Load `arrival_tier12k_<CHAR>.pt` (or merge `_shards/<CHAR>/shard_*.pt` if unmerged), splitting 300 wb_val runs
    cleanly by whole `run_idx` into 150 `val` (`run_idx < 1850`) and 150 held-out `test` (`run_idx >= 1850`)."""
    pt_path = tier12k_dir / f"arrival_tier12k_{character}.pt"
    if pt_path.is_file():
        b = torch.load(str(pt_path), map_location="cpu", weights_only=False)
        raw_rows = list(b["rows"])
        h0 = b["h_final_0"].detach().float().cpu().numpy()
    else:
        shard_dir = tier12k_dir / "_shards" / character
        shard_pts = sorted(shard_dir.glob("shard_*.pt")) if shard_dir.exists() else []
        raw_rows = []
        h0_parts = []
        for sp in shard_pts:
            sb = torch.load(str(sp), map_location="cpu", weights_only=False)
            arr_recs = sb.get("arrival_records") or []
            for item in arr_recs:
                raw_rows.append(item["row"])
                h0_parts.append(np.asarray(item["h_final_0"], dtype=np.float32))
        h0 = np.stack(h0_parts, axis=0) if h0_parts else np.zeros((0, 384), dtype=np.float32)

    rows_out: list[dict[str, Any]] = []
    keep_idx: list[int] = []
    for idx, r in enumerate(raw_rows):
        rc = dict(r)
        r_idx = int(rc.get("run_idx", 0))
        sp_orig = str(rc.get("split", "train"))
        if sp_orig == "val":
            rc["split"] = "val" if r_idx < 1850 else "test"
        else:
            rc["split"] = "train"
        rows_out.append(rc)
        keep_idx.append(idx)
    return rows_out, (h0[keep_idx] if keep_idx else np.zeros((0, 384), dtype=np.float32))


def arrival_metrics_unclipped(pred_hp: np.ndarray, raw_hp: np.ndarray, max_hp: np.ndarray, wipe_prob: np.ndarray, wipe: np.ndarray) -> dict[str, Any]:
    reached = wipe == 0
    pred, truth = pred_hp[reached], raw_hp[reached]
    clipped_truth = np.clip(truth, 0, max_hp[reached])
    above_m = truth > max_hp[reached]
    return {
        "n_total": int(len(wipe)),
        "n_reached": int(reached.sum()),
        "n_wipes": int((~reached).sum()),
        "n_above_max": int(above_m.sum()),
        "door_hp_mae_raw": round(float(np.mean(np.abs(pred - truth))), 4) if len(truth) else None,
        "door_hp_r_raw": round(safe_pearson(pred, truth), 4) if len(truth) >= 3 else None,
        "door_hp_mae_above_max": round(float(np.mean(np.abs(pred[above_m] - truth[above_m]))), 4) if int(above_m.sum()) else None,
        "door_hp_mae_clipped": round(float(np.mean(np.abs(np.minimum(pred, max_hp[reached]) - clipped_truth))), 4) if len(truth) else None,
        "route_wipe_ece": round(compute_ece(wipe_prob, wipe), 4) if len(wipe) else None,
        "route_wipe_brier": round(float(np.mean((wipe_prob - wipe) ** 2)), 4) if len(wipe) else None,
    }


def train_dual_mode_arrival_head_v23(
    char_name: str,
    static_arrival_dirs: list[Path],
    tier12k_dir: Path,
    radar_model_v23: RadarNetV21,
    v22_radar_ckpt: Path | None,
    v22_arrival_ckpt: Path | None,
    builder: RadarFeatureBuilder,
    encounters_36: list[str],
    hard_normals_by_act: dict[str, list[str]],
    out_ckpt: Path,
    device: torch.device,
) -> dict[str, Any]:
    enforce_no_tf32()
    t0 = time.perf_counter()
    static_rows = _load_static_arrival_rows(static_arrival_dirs, char_name)
    wb_rows, wb_h0 = _load_tier12k_arrival_bundle(tier12k_dir, char_name)
    if not wb_rows and not static_rows:
        return {"skipped": True, "reason": "No arrival rows found"}

    enc_to_idx = {e: i for i, e in enumerate(encounters_36)}

    def _featurize(rows_in: list[dict[str, Any]], r_model: nn.Module, dev: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if not rows_in:
            return (
                np.zeros((0, ARRIVAL_FEAT_DIM), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.array([], dtype=str),
            )
        enc_list = [builder.encode_state(r) for r in rows_in]
        r_model.eval()
        pds_l, hps_l = [], []
        with torch.no_grad():
            for off in range(0, len(enc_list), 512):
                b = collate_radar_batch(enc_list[off : off + 512])
                bdev = {k: v.to(dev, non_blocking=True) for k, v in b.items() if torch.is_tensor(v)}
                o = r_model(bdev)
                pds_l.append(o["p_death"].float().cpu().numpy())
                hps_l.append(o["surv_mean_hp"].float().cpu().numpy())
        pds = np.concatenate(pds_l, axis=0)
        hps = np.concatenate(hps_l, axis=0)
        X_arr = np.stack(
            [arrival_features(row, enc_list[i], row, enc_to_idx, hard_normals_by_act, pds[i], hps[i]) for i, row in enumerate(rows_in)],
            axis=0,
        )
        mhp = np.array([float(r["max_hp"]) for r in rows_in], dtype=np.float32)
        raw_hp = np.array([float(r["boss_door_hp"]) for r in rows_in], dtype=np.float32)
        y_wipe = np.array([1.0 - float(r["reached_boss"]) for r in rows_in], dtype=np.float32)
        sp = np.array([str(r["split"]) for r in rows_in])
        return X_arr, mhp, raw_hp, y_wipe, sp

    X_wb, mhp_wb, raw_wb, yw_wb, sp_wb = _featurize(wb_rows, radar_model_v23, device)
    X_st, mhp_st, raw_st, yw_st, sp_st = _featurize(static_rows, radar_model_v23, device)

    # Combine training & validation pools (`wb` has has_h=1, `st` has has_h=0)
    H_st = np.zeros((len(X_st), 384), dtype=np.float32)
    has_wb = np.ones((len(X_wb), 1), dtype=np.float32)
    has_st = np.zeros((len(X_st), 1), dtype=np.float32)

    X_all = np.concatenate([X_wb, X_st], axis=0)
    H_all = np.concatenate([wb_h0, H_st], axis=0)
    G_all = np.concatenate([has_wb, has_st], axis=0)
    mhp_all = np.concatenate([mhp_wb, mhp_st], axis=0)
    raw_all = np.concatenate([raw_wb, raw_st], axis=0)
    # W2-03: UNCLIPPED target ratio raw_hp / mhp (NO upper cap at 1.0!)
    y_frac_all = np.maximum(0.0, raw_all / np.maximum(1.0, mhp_all))
    yw_all = np.concatenate([yw_wb, yw_st], axis=0)
    sp_all = np.concatenate([sp_wb, sp_st], axis=0)

    tr_m = sp_all == "train"
    va_m = sp_all == "val"

    head = ArrivalHPHead(
        in_dim=ARRIVAL_FEAT_DIM,
        hidden=128,
        dropout=0.10,
        unclipped_residual=True,
        h_final_dim=384,
    ).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1.8e-3, weight_decay=1e-2)

    X_tr = torch.from_numpy(X_all[tr_m]).to(device)
    H_tr = torch.from_numpy(H_all[tr_m]).to(device)
    G_tr = torch.from_numpy(G_all[tr_m]).to(device)
    yf_tr = torch.from_numpy(y_frac_all[tr_m]).to(device)
    yw_tr = torch.from_numpy(yw_all[tr_m]).to(device)

    X_va = torch.from_numpy(X_all[va_m]).to(device)
    H_va = torch.from_numpy(H_all[va_m]).to(device)
    G_va = torch.from_numpy(G_all[va_m]).to(device)
    yf_va = torch.from_numpy(y_frac_all[va_m]).to(device)
    yw_va = torch.from_numpy(yw_all[va_m]).to(device)

    best_vl, best_st = 1e9, None
    for ep in range(1, 46):
        head.train()
        perm = torch.randperm(len(X_tr), device=device)
        for off in range(0, len(X_tr), 512):
            idx = perm[off : off + 512]
            opt.zero_grad(set_to_none=True)
            # W2-03: 50% h_final modality dropout during training so a single head excels at BOTH has_h=0 and has_h=1!
            drop_mask = (torch.rand((len(idx), 1), device=device) >= 0.50).float()
            gate_b = G_tr[idx] * drop_mask
            hf_b = H_tr[idx] * gate_b
            out = head(X_tr[idx], h_final=hf_b, has_h_final=gate_b)
            sw = 1.0 - yw_tr[idx]
            # Extra weight 1.5x on above-max-HP trajectories so unclipped Max-HP growth delta isn't regressed down
            above_w = torch.where(yf_tr[idx] > 1.0, torch.full_like(sw, 1.5), torch.ones_like(sw))
            w_eff = sw * above_w
            l_hp = (F.smooth_l1_loss(out["door_hp_frac"], yf_tr[idx], reduction="none", beta=0.05) * w_eff).sum() / w_eff.sum().clamp(min=1.0)
            l_wp = F.binary_cross_entropy_with_logits(out["wipe_logit_raw"], yw_tr[idx])
            loss = 2.4 * l_hp + 0.55 * l_wp
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()

        head.eval()
        with torch.no_grad():
            vo_pure = head(X_va, h_final=None, has_h_final=0.0)
            vo_fused = head(X_va, h_final=H_va, has_h_final=G_va)
            vs = 1.0 - yw_va
            vl_p = float((F.smooth_l1_loss(vo_pure["door_hp_frac"], yf_va, reduction="none", beta=0.05) * vs).sum() / vs.sum().clamp(min=1.0))
            vl_f = float((F.smooth_l1_loss(vo_fused["door_hp_frac"], yf_va, reduction="none", beta=0.05) * vs).sum() / vs.sum().clamp(min=1.0))
            vl_w = 0.5 * (
                float(F.binary_cross_entropy_with_logits(vo_pure["wipe_logit_raw"], yw_va))
                + float(F.binary_cross_entropy_with_logits(vo_fused["wipe_logit_raw"], yw_va))
            )
            vl = 0.5 * (vl_p + vl_f) + 0.3 * vl_w
            if vl < best_vl:
                best_vl = vl
                best_st = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    if best_st is not None:
        head.load_state_dict({k: v.to(device) for k, v in best_st.items()})

    # Fit wipe_temp on val average logits
    head.eval()
    with torch.no_grad():
        va_wl = 0.5 * (
            head(X_va, h_final=None, has_h_final=0.0)["wipe_logit_raw"]
            + head(X_va, h_final=H_va, has_h_final=G_va)["wipe_logit_raw"]
        ).cpu().numpy()
        va_yw = yw_all[va_m]
        best_wt, best_nll = 1.0, 1e9
        for t in np.linspace(0.5, 2.5, 41):
            p = np.clip(1.0 / (1.0 + np.exp(-np.clip(va_wl / t, -20, 20))), 1e-6, 1 - 1e-6)
            nll = -float(np.mean(va_yw * np.log(p) + (1.0 - va_yw) * np.log(1.0 - p)))
            if nll < best_nll:
                best_nll, best_wt = nll, float(t)
        head.wipe_temp.fill_(best_wt)

    # Evaluate on Linux CPU FP32 across BOTH held-out test sets:
    #   (A) tier12k held-out test (`sp_wb == "test"`, 150 runs/char): has_h_final=0 vs has_h_final=1 vs release v2.2
    #   (B) static v21 held-out test (`sp_st == "test"`): has_h_final=0 vs release v2.2
    cpu_dev = torch.device("cpu")
    head_cpu = ArrivalHPHead(
        in_dim=ARRIVAL_FEAT_DIM,
        hidden=128,
        dropout=0.0,
        unclipped_residual=True,
        h_final_dim=384,
    ).to(cpu_dev).eval()
    head_cpu.load_state_dict({k: v.detach().float().cpu() for k, v in head.state_dict().items()})

    te_wb_m = sp_wb == "test"
    te_st_m = sp_st == "test"
    metrics: dict[str, Any] = {
        "n_train": int(tr_m.sum()),
        "n_val": int(va_m.sum()),
        "n_test_tier12k": int(te_wb_m.sum()),
        "n_test_v21_static": int(te_st_m.sum()),
        "wipe_temp": round(best_wt, 3),
    }

    with torch.no_grad():
        if int(te_wb_m.sum()) > 0:
            x_w_te = torch.from_numpy(X_wb[te_wb_m])
            h_w_te = torch.from_numpy(wb_h0[te_wb_m])
            o_pure = head_cpu(x_w_te, h_final=None, has_h_final=0.0)
            o_fused = head_cpu(x_w_te, h_final=h_w_te, has_h_final=1.0)
            hp_pure = np.maximum(1.0, o_pure["door_hp_frac"].numpy() * mhp_wb[te_wb_m])
            hp_fused = np.maximum(1.0, o_fused["door_hp_frac"].numpy() * mhp_wb[te_wb_m])
            metrics["tier12k_test_pure_coach_h0"] = arrival_metrics_unclipped(
                hp_pure, raw_wb[te_wb_m], mhp_wb[te_wb_m], o_pure["wipe_prob"].numpy(), yw_wb[te_wb_m]
            )
            metrics["tier12k_test_whitebox_fused_h1"] = arrival_metrics_unclipped(
                hp_fused, raw_wb[te_wb_m], mhp_wb[te_wb_m], o_fused["wipe_prob"].numpy(), yw_wb[te_wb_m]
            )

        if int(te_st_m.sum()) > 0:
            x_s_te = torch.from_numpy(X_st[te_st_m])
            o_s_pure = head_cpu(x_s_te, h_final=None, has_h_final=0.0)
            hp_s_pure = np.maximum(1.0, o_s_pure["door_hp_frac"].numpy() * mhp_st[te_st_m])
            metrics["v21_test_pure_coach_h0"] = arrival_metrics_unclipped(
                hp_s_pure, raw_st[te_st_m], mhp_st[te_st_m], o_s_pure["wipe_prob"].numpy(), yw_st[te_st_m]
            )

        # Head-to-head vs release v2.2 ArrivalHPHead (using its own v2.2 RadarNet features!)
        if v22_arrival_ckpt is not None and v22_arrival_ckpt.is_file() and v22_radar_ckpt is not None and v22_radar_ckpt.is_file():
            ck_r22 = torch.load(str(v22_radar_ckpt), map_location=cpu_dev, weights_only=False)
            m_r22 = load_radar_model_from_ckpt(ck_r22, cpu_dev)
            ack22 = torch.load(str(v22_arrival_ckpt), map_location=cpu_dev, weights_only=False)
            h22 = ArrivalHPHead(
                in_dim=int(ack22.get("in_dim", ARRIVAL_FEAT_DIM)),
                hidden=int(ack22.get("hidden", 128)),
                dropout=0.0,
                unclipped_residual=bool(ack22.get("unclipped_residual", False)),
                h_final_dim=int(ack22.get("h_final_dim", 0) or 0),
            ).to(cpu_dev).eval()
            h22.load_state_dict(ack22["model_state_dict"])

            if int(te_wb_m.sum()) > 0:
                wb_te_rows = [wb_rows[i] for i in np.flatnonzero(te_wb_m)]
                X22_wb, m22_wb, raw22_wb, yw22_wb, _ = _featurize(wb_te_rows, m_r22, cpu_dev)
                o22_wb = h22(torch.from_numpy(X22_wb))
                hp22_wb = np.clip(o22_wb["door_hp_frac"].numpy() * m22_wb, 1.0, m22_wb)
                metrics["tier12k_test_v22_baseline"] = arrival_metrics_unclipped(
                    hp22_wb, raw22_wb, m22_wb, o22_wb["wipe_prob"].numpy(), yw22_wb
                )
            if int(te_st_m.sum()) > 0:
                st_te_rows = [static_rows[i] for i in np.flatnonzero(te_st_m)]
                X22_st, m22_st, raw22_st, yw22_st, _ = _featurize(st_te_rows, m_r22, cpu_dev)
                o22_st = h22(torch.from_numpy(X22_st))
                hp22_st = np.clip(o22_st["door_hp_frac"].numpy() * m22_st, 1.0, m22_st)
                metrics["v21_test_v22_baseline"] = arrival_metrics_unclipped(
                    hp22_st, raw22_st, m22_st, o22_st["wipe_prob"].numpy(), yw22_st
                )

    metrics["wall_seconds"] = round(time.perf_counter() - t0, 1)
    torch.save(
        {
            "version": "arrival_hp_head_v2.3",
            "character": char_name,
            "in_dim": ARRIVAL_FEAT_DIM,
            "hidden": 128,
            "unclipped_residual": True,
            "h_final_dim": 384,
            "model_state_dict": {k: v.detach().float().cpu() for k, v in head.state_dict().items()},
            "holdout_metrics": metrics,
        },
        str(out_ckpt),
    )
    metrics["sha256"] = file_sha256(out_ckpt)
    print(f"[{char_name}] Saved {out_ckpt} (sha256={metrics['sha256'][:12]}) | Arrival={json.dumps(metrics)}", flush=True)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="RadarNet v2.3 + Dual-Mode ArrivalHPHead v2.3 Two-Stage Training & Gate Suite")
    ap.add_argument("--work-dir", default="/inspire/hdd/global_user/260107800031/sts2-parity/interp-advisor-20261205")
    ap.add_argument("--v22-dir", default="/inspire/hdd/global_user/260107800031/sts2-parity/interp-advisor-20261205/v22")
    ap.add_argument("--v23-dir", default="/inspire/hdd/global_user/260107800031/sts2-parity/interp-advisor-20261205/v23_6k")
    ap.add_argument("--tier12k-dir", default="/inspire/hdd/global_user/260107800031/sts2-parity/whitebox-v2-20261210/tier12k")
    ap.add_argument("--wb-prep-dir", default="/inspire/hdd/global_user/260107800031/sts2-parity/whitebox-prep-20261208")
    ap.add_argument("--v22-release-models", default="/inspire/hdd/global_user/260107800031/sts2-parity/interp-advisor-20261205/v22/models_final")
    ap.add_argument("--vocab-dir", default="/inspire/hdd/global_user/260107800031/sts2-parity/v22-eval-20261205/spire-advisor-v1.7.4/vocab")
    ap.add_argument("--output-dir", type=Path, required=True, help="Isolated new output directory for this v2.3 training run")
    ap.add_argument("--chars", default="IRONCLAD,SILENT,DEFECT,REGENT,NECROBINDER,FOOL")
    ap.add_argument("--pretrain-epochs", type=int, default=11)
    ap.add_argument("--finetune-epochs", type=int, default=22)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr-pretrain", type=float, default=3.8e-4)
    ap.add_argument("--lr-finetune", type=float, default=3.0e-4)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--disable-tf32", action="store_true", required=True, help="Mandatory W2-10 flag locking CUDA TF32 off")
    ap.add_argument("--pretrain-ckpt-in", type=Path, default=None, help="Skip Stage 1 and finetune --chars from an existing Stage-1 v2.3 checkpoint")
    ap.add_argument("--pretrain-only", action="store_true", help="Run Stage 1 shared 6-character pretraining only and exit")
    ap.add_argument("--merge-eval-only", action="store_true", help="Merge per-character eval_v23_<CHAR>.json files into eval_v23_all_chars_summary.json")
    ap.add_argument("--check-data-only", action="store_true")
    args = ap.parse_args()

    if not args.disable_tf32:
        raise RuntimeError("--disable-tf32 is mandatory for W2-10!")
    enforce_no_tf32()
    os.umask(0o077)

    work = Path(args.work_dir)
    v21 = work / "v21"
    v22 = Path(args.v22_dir)
    v23 = Path(args.v23_dir)
    tier12k = Path(args.tier12k_dir)
    v22_rel = Path(args.v22_release_models)
    if not v22_rel.exists() and (v22 / "models").exists():
        v22_rel = v22 / "models"
    models_out: Path = args.output_dir
    if not args.check_data_only and not args.merge_eval_only and models_out.exists() and args.pretrain_ckpt_in is None:
        raise FileExistsError(f"Refusing to overwrite {models_out}; choose a fresh --output-dir.")

    sealed_audit = verify_sealed_wb_eval_final(Path(args.wb_prep_dir))
    print(f"[ZERO-LEAKAGE SEALED GATE] {sealed_audit}", flush=True)

    if args.merge_eval_only:
        vocab_json_m = Path(args.vocab_dir) / "vocab.json"
        catalog_json_m = Path(args.vocab_dir) / "catalog.json"
        builder_m = RadarFeatureBuilder(vocab_json_m, catalog_json_m, CARD_STATIC_DIM_V21, RELIC_STATIC_DIM_V21, POTION_STATIC_DIM_V21)
        strict_dom_m = build_strict_dom_upgrades(builder_m)
        hn_raw_m = json.loads((work / "data/m2_scan/hard_normals_12.json").read_text(encoding="utf-8"))
        hard_normals_by_act_m = {act: [r["encounter_id"] for r in rows[:3]] for act, rows in hn_raw_m["hard_normals_top3_by_act"].items()}
        hard_12_m = [e for a in ACT_NAMES for e in hard_normals_by_act_m.get(a, [])]
        encounters_36_m = list(ENCOUNTERS_24) + hard_12_m
        enc_to_idx_m = {e: i for i, e in enumerate(encounters_36_m)}
        splits_m, excluded_m = load_training_splits_v23(work, v22, v23, list(SUPPORTED_CHARS))
        cpu_dev_m = torch.device("cpu")
        merged: dict[str, Any] = {
            "version": "v2.3",
            "tf32_disabled": True,
            "sealed_wb_eval_final": sealed_audit,
            "encounters_36": encounters_36_m,
            "legacy_rows_excluded": excluded_m,
            "sha256": {},
            "characters": {},
            "gate_verdict_by_char": {},
        }
        for ch in SUPPORTED_CHARS:
            ev_p = models_out / f"eval_v23_{ch}.json"
            if not ev_p.is_file():
                raise FileNotFoundError(f"Missing per-char evaluation file: {ev_p}")
            ev_d = json.loads(ev_p.read_text(encoding="utf-8"))
            rad_m = ev_d["radar"]
            arr_m = ev_d["arrival"]
            v22_rad_ck = v22_rel / f"RadarNet_v21_{ch}.pt"
            v22_arr_ck = v22_rel / f"ArrivalHPHead_v21_{ch}.pt"
            if "v22_head_to_head_cpu_fp32" not in rad_m and v22_rad_ck.is_file():
                te_ds_m = RadarDatasetV23(splits_m[ch][2], builder_m, strict_dom_m, encounters=encounters_36_m, split_augment_prob=0.0)
                ck22 = torch.load(str(v22_rad_ck), map_location=cpu_dev_m, weights_only=False)
                m22_cpu = load_radar_model_from_ckpt(ck22, cpu_dev_m)
                rad_m["v22_head_to_head_cpu_fp32"] = evaluate_bare_model_gates_v23(
                    m22_cpu, te_ds_m, builder_m, encounters_36_m, hard_12_m, cpu_dev_m
                )
            if "tier12k_test_v22_baseline" not in arr_m and v22_rad_ck.is_file() and v22_arr_ck.is_file():
                ck22 = torch.load(str(v22_rad_ck), map_location=cpu_dev_m, weights_only=False)
                m22_cpu = load_radar_model_from_ckpt(ck22, cpu_dev_m)
                ack22 = torch.load(str(v22_arr_ck), map_location=cpu_dev_m, weights_only=False)
                h22 = ArrivalHPHead(
                    in_dim=int(ack22.get("in_dim", ARRIVAL_FEAT_DIM)),
                    hidden=int(ack22.get("hidden", 128)),
                    dropout=0.0,
                    unclipped_residual=bool(ack22.get("unclipped_residual", False)),
                    h_final_dim=int(ack22.get("h_final_dim", 0) or 0),
                ).to(cpu_dev_m).eval()
                h22.load_state_dict(ack22["model_state_dict"])
                wb_rows_m, _ = _load_tier12k_arrival_bundle(tier12k, ch)
                wb_te = [r for r in wb_rows_m if r.get("split") == "test"]
                if wb_te:
                    enc_l = [builder_m.encode_state(r) for r in wb_te]
                    pds_l, hps_l = [], []
                    with torch.no_grad():
                        for off in range(0, len(enc_l), 512):
                            b = collate_radar_batch(enc_l[off : off + 512])
                            o = m22_cpu({k: v.to(cpu_dev_m) for k, v in b.items() if torch.is_tensor(v)})
                            pds_l.append(o["p_death"].float().cpu().numpy())
                            hps_l.append(o["surv_mean_hp"].float().cpu().numpy())
                        pds = np.concatenate(pds_l, axis=0)
                        hps = np.concatenate(hps_l, axis=0)
                        X22_wb = np.stack(
                            [arrival_features(row, enc_l[i], row, enc_to_idx_m, hard_normals_by_act_m, pds[i], hps[i]) for i, row in enumerate(wb_te)],
                            axis=0,
                        )
                        m22_wb = np.array([float(r["max_hp"]) for r in wb_te], dtype=np.float32)
                        raw22_wb = np.array([float(r["boss_door_hp"]) for r in wb_te], dtype=np.float32)
                        yw22_wb = np.array([1.0 - float(r["reached_boss"]) for r in wb_te], dtype=np.float32)
                        o22_wb = h22(torch.from_numpy(X22_wb))
                        hp22_wb = np.clip(o22_wb["door_hp_frac"].numpy() * m22_wb, 1.0, m22_wb)
                        arr_m["tier12k_test_v22_baseline"] = arrival_metrics_unclipped(
                            hp22_wb, raw22_wb, m22_wb, o22_wb["wipe_prob"].numpy(), yw22_wb
                        )

            v22_h2h = rad_m.get("v22_head_to_head_cpu_fp32") or {}
            d2_ok = bool(rad_m["d2_split_invariance"]["max_abs_delta_risk"] <= 5.0e-5)
            low_hp_ok = (
                rad_m["d1_hp_mono"]["low_hp_p90_ge_hp_cells_masked"] == 0
                and rad_m["d1_hp_mono"]["low_hp_p90_ge_hp_cells_all"] == 0
                and rad_m["d1_hp_mono"]["synth_1_to_35_p90_ge_hp_cells"] == 0
            )
            t12_h0 = (arr_m.get("tier12k_test_pure_coach_h0") or {}).get("door_hp_mae_raw")
            t12_h1 = (arr_m.get("tier12k_test_whitebox_fused_h1") or {}).get("door_hp_mae_raw")
            t12_22 = (arr_m.get("tier12k_test_v22_baseline") or {}).get("door_hp_mae_raw")
            verdict = {
                "d2_split_le_5e5": d2_ok,
                "low_hp_zero_p90_violations": low_hp_ok,
                "relic_crn_beats_v22": (
                    rad_m["d4_relic_crn"]["delta_death_r"] > v22_h2h.get("d4_relic_crn", {}).get("delta_death_r", -1.0)
                ) if v22_h2h else None,
                "act3_surv_hp_r_beats_v22": (
                    rad_m["act3_cross_act"].get("surv_hp_r", 0.0) > v22_h2h.get("act3_cross_act", {}).get("surv_hp_r", -1.0)
                ) if v22_h2h else None,
                "death_mae_beats_v22": (
                    rad_m["overall_36"].get("death_mae", 9.0) < v22_h2h.get("overall_36", {}).get("death_mae", 9.0)
                ) if v22_h2h else None,
                "arrival_raw_mae_beats_v22": (t12_h0 < t12_22 and t12_h1 < t12_22) if (t12_h0 and t12_h1 and t12_22) else None,
                "whitebox_h1_beats_static_h0": (t12_h1 < t12_h0) if (t12_h0 and t12_h1) else None,
            }
            ev_d["gate_verdict"] = verdict
            ev_p.write_text(json.dumps(ev_d, indent=2), encoding="utf-8")

            rad_ck = models_out / f"RadarNet_v21_{ch}.pt"
            arr_ck = models_out / f"ArrivalHPHead_v21_{ch}.pt"
            merged["characters"][ch] = {
                "radar": rad_m,
                "arrival": arr_m,
                "gate_verdict": verdict,
            }
            merged["gate_verdict_by_char"][ch] = verdict
            merged["sha256"][rad_ck.name] = file_sha256(rad_ck)
            merged["sha256"][arr_ck.name] = file_sha256(arr_ck)
            print(f"[H2H VERDICT {ch}] {verdict}", flush=True)
        out_s = models_out / "eval_v23_all_chars_summary.json"
        out_s.write_text(json.dumps(merged, indent=2), encoding="utf-8")
        print(f"[MERGED ALL 6 CHARS V2.3 SUMMARY] {out_s}", flush=True)
        return

    char_list = [c.strip().upper() for c in args.chars.split(",") if c.strip()]
    if any(c not in SUPPORTED_CHARS for c in char_list):
        ap.error(f"Unsupported character in {char_list}")

    # Load all 6 characters' 6,000-seed splits to guarantee cross-character seed isolation
    char_splits, excluded = load_training_splits_v23(work, v22, v23, list(SUPPORTED_CHARS))

    vocab_json = Path(args.vocab_dir) / "vocab.json"
    catalog_json = Path(args.vocab_dir) / "catalog.json"
    hn_raw = json.loads((work / "data/m2_scan/hard_normals_12.json").read_text(encoding="utf-8"))
    hard_normals_by_act = {act: [r["encounter_id"] for r in rows[:3]] for act, rows in hn_raw["hard_normals_top3_by_act"].items()}
    hard_12 = [e for a in ACT_NAMES for e in hard_normals_by_act.get(a, [])]
    encounters_36 = list(ENCOUNTERS_24) + hard_12
    assert len(encounters_36) == 36

    builder = RadarFeatureBuilder(vocab_json, catalog_json, CARD_STATIC_DIM_V21, RELIC_STATIC_DIM_V21, POTION_STATIC_DIM_V21)
    strict_dom = build_strict_dom_upgrades(builder)
    cfg = RadarNetV21Config(
        n_cards=builder.n_cards,
        n_relics=builder.n_relics,
        n_potions=builder.n_potions,
        n_enchants=builder.n_enchants,
        n_chars=max(16, builder.n_chars),
        n_acts=4,
        n_encounters=36,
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
        bounded_low_hp_head=True,
    )

    if args.check_data_only:
        for ch in SUPPORTED_CHARS:
            wb_r, wb_h = _load_tier12k_arrival_bundle(tier12k, ch)
            print(f"[CHECK ARRIVAL12K {ch}] rows={len(wb_r)} h0_shape={wb_h.shape} splits={dict(Counter(r['split'] for r in wb_r))}", flush=True)
        print("[CHECK DATA ONLY PASSED]", flush=True)
        return

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enforce_no_tf32()
    print(
        f"[TRAIN v2.3] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) "
        f"matmul_tf32={torch.backends.cuda.matmul.allow_tf32} cudnn_tf32={torch.backends.cudnn.allow_tf32}",
        flush=True,
    )
    models_out.mkdir(parents=True, exist_ok=True)

    if args.pretrain_ckpt_in is not None and args.pretrain_ckpt_in.is_file():
        pretrain_state = torch.load(str(args.pretrain_ckpt_in), map_location="cpu", weights_only=True)["model_state_dict"]
        print(f"[STAGE 1 REUSED] {args.pretrain_ckpt_in}", flush=True)
    else:
        init_ckpt: Path | None = None
        for cand_init in (
            v22_rel / "RadarNet_v22_PRETRAIN_6CHAR.pt",
            v22 / "models/RadarNet_v22_PRETRAIN_6CHAR.pt",
            v21 / "models/RadarNet_v21_PRETRAIN_6CHAR.pt",
        ):
            if cand_init.is_file():
                init_ckpt = cand_init
                break
        if any(sum(counts.values()) for counts in excluded.values()):
            print("[PRETRAIN] Legacy split exclusions detected; training shared backbone from scratch for zero leakage.", flush=True)
            init_ckpt = None
        all_tr = [r for ch in SUPPORTED_CHARS for r in char_splits[ch][0]]
        all_va = [r for ch in SUPPORTED_CHARS for r in char_splits[ch][1]]
        pretrain_state = pretrain_shared_backbone_v23(
            all_tr,
            all_va,
            builder,
            strict_dom,
            encounters_36,
            cfg,
            init_ckpt,
            models_out / "RadarNet_v23_PRETRAIN_6CHAR.pt",
            device,
            epochs=args.pretrain_epochs,
            batch_size=args.batch_size,
            lr=args.lr_pretrain,
        )
        if args.pretrain_only:
            print(f"[STAGE 1 PRETRAIN ONLY DONE] {models_out / 'RadarNet_v23_PRETRAIN_6CHAR.pt'}", flush=True)
            return

    summary_path = models_out / "eval_v23_all_chars_summary.json"
    summary: dict[str, Any] = {
        "version": "v2.3",
        "tf32_disabled": True,
        "sealed_wb_eval_final": sealed_audit,
        "encounters_36": encounters_36,
        "legacy_rows_excluded": excluded,
        "sha256": {},
        "characters": {},
        "gate_verdict_by_char": {},
    }

    for ch in char_list:
        cl = ch.lower()
        tr_r, va_r, te_r = char_splits[ch]
        static_arr_dirs = (
            [work / "data/m2_scan", work / "data/v2_truth_ironclad", v21 / f"data/v21_truth_{cl}", v23 / f"v23_truth_{cl}"]
            if ch == "IRONCLAD"
            else [work / f"data/v2_truth_{cl}", v21 / f"data/v21_truth_{cl}", v23 / f"v23_truth_{cl}"]
        )
        v22_rad_ck = v22_rel / f"RadarNet_v21_{ch}.pt"
        v22_arr_ck = v22_rel / f"ArrivalHPHead_v21_{ch}.pt"
        rad_out = models_out / f"RadarNet_v21_{ch}.pt"
        arr_out = models_out / f"ArrivalHPHead_v21_{ch}.pt"

        model_ch, rad_m = finetune_radarnet_v23_char(
            ch,
            tr_r,
            va_r,
            te_r,
            builder,
            strict_dom,
            encounters_36,
            hard_normals_by_act,
            cfg,
            pretrain_state,
            rad_out,
            v22_rad_ck if v22_rad_ck.is_file() else None,
            device,
            epochs=args.finetune_epochs,
            batch_size=args.batch_size,
            lr=args.lr_finetune,
        )
        arr_m = train_dual_mode_arrival_head_v23(
            ch,
            static_arr_dirs,
            tier12k,
            model_ch,
            v22_rad_ck if v22_rad_ck.is_file() else None,
            v22_arr_ck if v22_arr_ck.is_file() else None,
            builder,
            encounters_36,
            hard_normals_by_act,
            arr_out,
            device,
        )

        v22_h2h = rad_m.get("v22_head_to_head_cpu_fp32") or {}
        d2_ok = bool(rad_m["d2_split_invariance"]["max_abs_delta_risk"] <= 5.0e-5)
        low_hp_ok = (
            rad_m["d1_hp_mono"]["low_hp_p90_ge_hp_cells_masked"] == 0
            and rad_m["d1_hp_mono"]["low_hp_p90_ge_hp_cells_all"] == 0
            and rad_m["d1_hp_mono"]["synth_1_to_35_p90_ge_hp_cells"] == 0
        )
        t12_h0 = (arr_m.get("tier12k_test_pure_coach_h0") or {}).get("door_hp_mae_raw")
        t12_h1 = (arr_m.get("tier12k_test_whitebox_fused_h1") or {}).get("door_hp_mae_raw")
        t12_22 = (arr_m.get("tier12k_test_v22_baseline") or {}).get("door_hp_mae_raw")
        verdict = {
            "d2_split_le_5e5": d2_ok,
            "low_hp_zero_p90_violations": low_hp_ok,
            "relic_crn_beats_v22": (
                rad_m["d4_relic_crn"]["delta_death_r"] > v22_h2h.get("d4_relic_crn", {}).get("delta_death_r", -1.0)
            ) if v22_h2h else None,
            "act3_surv_hp_r_beats_v22": (
                rad_m["act3_cross_act"].get("surv_hp_r", 0.0) > v22_h2h.get("act3_cross_act", {}).get("surv_hp_r", -1.0)
            ) if v22_h2h else None,
            "death_mae_beats_v22": (
                rad_m["overall_36"].get("death_mae", 9.0) < v22_h2h.get("overall_36", {}).get("death_mae", 9.0)
            ) if v22_h2h else None,
            "arrival_raw_mae_beats_v22": (t12_h0 < t12_22 and t12_h1 < t12_22) if (t12_h0 and t12_h1 and t12_22) else None,
            "whitebox_h1_beats_static_h0": (t12_h1 < t12_h0) if (t12_h0 and t12_h1) else None,
        }

        summary["characters"][ch] = {"radar": rad_m, "arrival": arr_m, "gate_verdict": verdict}
        summary["gate_verdict_by_char"][ch] = verdict
        summary["sha256"][rad_out.name] = rad_m["sha256"]
        if "sha256" in arr_m:
            summary["sha256"][arr_out.name] = arr_m["sha256"]
        (models_out / f"eval_v23_{ch}.json").write_text(
            json.dumps({"version": "v2.3", "character": ch, "radar": rad_m, "arrival": arr_m, "gate_verdict": verdict}, indent=2),
            encoding="utf-8",
        )
        if len(char_list) == len(SUPPORTED_CHARS):
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("[ALL V2.3 2-STAGE TRAINING & CPU FP32 HEAD-TO-HEAD GATES DONE]", flush=True)


if __name__ == "__main__":
    main()
