#!/usr/bin/env python3
"""RadarNet v2.1 + ArrivalHPHead v2.1 Two-Stage GPU Training & Bare-Model D1-D6 Acceptance Gate Suite.

Stage 1: Balanced 6-character shared backbone pretraining (shares 36-encounter mechanics, 316 relics,
         68 potions, HP physics, and upgrade-delta generalization across all 6 characters).
Stage 2: Per-character specialist fine-tuning with 2D per-act temperature calibration `death_temp_2d[4, 36]`
         and full bare-model D1-D6 acceptance gate auditing (zero inference guardrails).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from radar_dataset_v21 import (
    ACT_ENCOUNTERS,
    ACT_NAMES,
    CARD_STATIC_DIM_V21,
    ENCOUNTERS_24,
    POTION_STATIC_DIM_V21,
    RELIC_STATIC_DIM_V21,
    RadarDatasetV21,
    RadarFeatureBuilderV21,
    collate_radar_batch_v21,
    load_radar_records,
)
from radar_model_v21 import (
    ARRIVAL_FEAT_DIM,
    ArrivalHPHead,
    RadarNetV21,
    RadarNetV21Config,
    count_parameters,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


@torch.no_grad()
def predict_dataset(model: RadarNetV21, ds: RadarDatasetV21, device: torch.device, batch_size: int = 256) -> dict[str, np.ndarray]:
    model.eval()
    keys = ("death_logit_raw", "p_death", "surv_mean_hp", "surv_p10_hp", "surv_p50_hp", "surv_p90_hp", "mean_pots", "exp_rem_hp_frac")
    outs: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())
    for off in range(0, len(ds), batch_size):
        items = [ds[i] for i in range(off, min(len(ds), off + batch_size))]
        batch = collate_radar_batch_v21(items)
        bdev = {k: v.to(device, non_blocking=True) for k, v in batch.items() if torch.is_tensor(v)}
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            o = model(bdev)
        for k in keys:
            outs[k].append(o[k].float().cpu().numpy())
    return {k: np.concatenate(v, axis=0) for k, v in outs.items()}


def fit_death_temperatures_2d(model: RadarNetV21, val_ds: RadarDatasetV21, device: torch.device) -> tuple[list[float], list[list[float]]]:
    """Fit 1D death_temp[E] and 2D per-act death_temp_2d[4, E] on val set (eliminates cross-act ECE drift)."""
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


def compute_structured_step_loss(
    model: RadarNetV21,
    bdev: dict[str, torch.Tensor],
    tr_ds: RadarDatasetV21,
    pair_rng: random.Random,
    device: torch.device,
    step_idx: int,
    syn_weight: float = 3.0,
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

    # Physical survival truncation penalty: surv_p90 <= cur_hp - 1.5 across ALL valid low-HP states (not just surv_mask!)
    cur_hp = (bdev["global_f"][:, 0:1] * 100.0).clamp(min=1.0)
    low_hp_w = torch.where(cur_hp <= 45.0, torch.full_like(cur_hp, 2.5), torch.ones_like(cur_hp))
    l_trunc = (F.relu(out["surv_p90_hp"] - (cur_hp - 1.5)) / 12.0 * low_hp_w * m).sum() / m_den

    # Within-state 24-encounter relative risk ranking loss (sharpens Top-1 Elite!)
    pred_risk = (out["p_death"] * 100.0 + (1.0 - out["p_death"]) * out["surv_mean_hp"]) / 25.0
    true_risk = (bdev["p_death"] * 100.0 + (1.0 - bdev["p_death"]) * bdev["surv_mean_hp"]) / 25.0
    rm = m * sm
    pr24, tr24, m24 = pred_risk[:, :24], true_risk[:, :24], rm[:, :24]
    pair_m = m24.unsqueeze(2) * m24.unsqueeze(1)
    l_rank = (F.smooth_l1_loss(pr24.unsqueeze(2) - pr24.unsqueeze(1), tr24.unsqueeze(2) - tr24.unsqueeze(1), reduction="none", beta=0.20) * pair_m).sum() / pair_m.sum().clamp(min=1.0)

    loss = 2.5 * l_death + 1.2 * l_mean + 0.65 * (l_p10 + l_p50 + l_p90) + 0.35 * l_pots + 1.8 * l_rem + 1.35 * l_rank + 3.0 * l_trunc

    # 1. D1: HP Ladder Monotonicity + Paired Delta
    if tr_ds.hp_ladder_pairs and (step_idx % 2 == 0):
        k_h = min(32, len(tr_ds.hp_ladder_pairs))
        h_items = []
        for lo_i, hi_i in pair_rng.sample(tr_ds.hp_ladder_pairs, k_h):
            h_items.extend([tr_ds[lo_i], tr_ds[hi_i]])
        hb = {k: v.to(device, non_blocking=True) for k, v in collate_radar_batch_v21(h_items).items() if torch.is_tensor(v)}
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

    # 2. D3: Paired Upgrade CRN Delta + Strict-Dominance Hinge (boosted without noisy 2nd-order synergy interference)
    if tr_ds.upgrade_pairs and (step_idx % 2 == 0):
        k_u = min(36, len(tr_ds.upgrade_pairs))
        chosen_u = pair_rng.sample(tr_ds.upgrade_pairs, k_u)
        u_items, sdom_flags = [], []
        for bi, ui, sdom in chosen_u:
            u_items.extend([tr_ds[bi], tr_ds[ui]])
            sdom_flags.append(float(sdom))
        ub = {k: v.to(device, non_blocking=True) for k, v in collate_radar_batch_v21(u_items).items() if torch.is_tensor(v)}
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
            5.5 * (F.smooth_l1_loss(dp_u, dt_u, reduction="none", beta=0.03) * um).sum() / um.sum().clamp(min=1.0)
            + 4.0 * (F.smooth_l1_loss(dr_u, drt_u, reduction="none", beta=0.03) * um).sum() / um.sum().clamp(min=1.0)
            + 1.5 * (F.smooth_l1_loss(dh_u, dht_u, reduction="none", beta=0.12) * usm).sum() / usm.sum().clamp(min=1.0)
        )
        # Strict dominance hinge on both p_death and risk score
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
        rb = {k: v.to(device, non_blocking=True) for k, v in collate_radar_batch_v21(r_items).items() if torch.is_tensor(v)}
        ro = model(rb)
        rm0 = rb["mask"][0::2] * rb["mask"][1::2]
        rsm0 = rb["surv_mask"][0::2] * rb["surv_mask"][1::2]
        l_r = (
            5.0 * (F.smooth_l1_loss(ro["p_death"][1::2] - ro["p_death"][0::2], rb["p_death"][1::2] - rb["p_death"][0::2], reduction="none", beta=0.03) * rm0).sum() / rm0.sum().clamp(min=1.0)
            + 3.0 * (F.smooth_l1_loss(ro["exp_rem_hp_frac"][1::2] - ro["exp_rem_hp_frac"][0::2], rb["exp_rem_hp_frac"][1::2] - rb["exp_rem_hp_frac"][0::2], reduction="none", beta=0.03) * rm0).sum() / rm0.sum().clamp(min=1.0)
            + 1.2 * (F.smooth_l1_loss((ro["surv_mean_hp"][1::2] - ro["surv_mean_hp"][0::2]) / 15.0, (rb["surv_mean_hp"][1::2] - rb["surv_mean_hp"][0::2]) / 15.0, reduction="none", beta=0.12) * rsm0).sum() / rsm0.sum().clamp(min=1.0)
        )
        loss = loss + l_r

    # 4. D4: Synergy 2nd-order residual disabled when syn_weight <= 0 (K=10 4-point MC SE ~14pp >> ~2pp true effect)
    if syn_weight > 0.0 and tr_ds.synergy_quartets and (step_idx % 2 == 1):
        k_q = min(16, len(tr_ds.synergy_quartets))
        q_items = []
        for i0, ia, ib, iab in pair_rng.sample(tr_ds.synergy_quartets, k_q):
            q_items.extend([tr_ds[i0], tr_ds[ia], tr_ds[ib], tr_ds[iab]])
        qb = {k: v.to(device, non_blocking=True) for k, v in collate_radar_batch_v21(q_items).items() if torch.is_tensor(v)}
        qo = model(qb)
        qm = qb["mask"][0::4] * qb["mask"][1::4] * qb["mask"][2::4] * qb["mask"][3::4]
        qsm = qb["surv_mask"][0::4] * qb["surv_mask"][1::4] * qb["surv_mask"][2::4] * qb["surv_mask"][3::4]
        s_pd_p = (qo["p_death"][3::4] - qo["p_death"][1::4]) - (qo["p_death"][2::4] - qo["p_death"][0::4])
        s_pd_t = (qb["p_death"][3::4] - qb["p_death"][1::4]) - (qb["p_death"][2::4] - qb["p_death"][0::4])
        s_rm_p = (qo["exp_rem_hp_frac"][3::4] - qo["exp_rem_hp_frac"][1::4]) - (qo["exp_rem_hp_frac"][2::4] - qo["exp_rem_hp_frac"][0::4])
        s_rm_t = (qb["exp_rem_hp_frac"][3::4] - qb["exp_rem_hp_frac"][1::4]) - (qb["exp_rem_hp_frac"][2::4] - qb["exp_rem_hp_frac"][0::4])
        s_hp_p = ((qo["surv_mean_hp"][3::4] - qo["surv_mean_hp"][1::4]) - (qo["surv_mean_hp"][2::4] - qo["surv_mean_hp"][0::4])) / 15.0
        s_hp_t = ((qb["surv_mean_hp"][3::4] - qb["surv_mean_hp"][1::4]) - (qb["surv_mean_hp"][2::4] - qb["surv_mean_hp"][0::4])) / 15.0
        l_syn = (
            syn_weight * (F.smooth_l1_loss(s_pd_p, s_pd_t, reduction="none", beta=0.04) * qm).sum() / qm.sum().clamp(min=1.0)
            + 2.0 * (F.smooth_l1_loss(s_rm_p, s_rm_t, reduction="none", beta=0.04) * qm).sum() / qm.sum().clamp(min=1.0)
            + 0.8 * (F.smooth_l1_loss(s_hp_p, s_hp_t, reduction="none", beta=0.15) * qsm).sum() / qsm.sum().clamp(min=1.0)
        )
        loss = loss + l_syn

    return loss


@torch.no_grad()
def evaluate_bare_model_gates(
    model: RadarNetV21,
    test_ds: RadarDatasetV21,
    builder: RadarFeatureBuilderV21,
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
    all_rows = np.ones(N, dtype=bool)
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

    # D1 Gate: Holdout HP ladder + synthetic 7-HP-grid [20,35,48,56,64,72,80] stress test on 24 test states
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

    # Synthetic 7-HP-grid stress test across test states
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
        gb = {k: v.to(device) for k, v in collate_radar_batch_v21(items).items() if torch.is_tensor(v)}
        gp = model(gb)["p_death"].float().cpu().numpy()  # [7, 36]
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

    # D2 Gate: Token split invariance (pure FP32 without TF32 noise, matching CPU production inference!)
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
                sb0 = {k: v.to(device) for k, v in collate_radar_batch_v21([e0]).items() if torch.is_tensor(v)}
                sb1 = {k: v.to(device) for k, v in collate_radar_batch_v21([e1]).items() if torch.is_tensor(v)}
                so0, so1 = model(sb0), model(sb1)
                r0 = so0["p_death"][0] * 100.0 + (1.0 - so0["p_death"][0]) * so0["surv_mean_hp"][0]
                r1 = so1["p_death"][0] * 100.0 + (1.0 - so1["p_death"][0]) * so1["surv_mean_hp"][0]
                max_split_diff = max(max_split_diff, float((r1 - r0).abs().max().item()))
                split_checked += 1
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    # D3 Gate: Upgrade CRN (both delta_death_r AND delta_rem_hp_r)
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

    # D4 Gate: Strict-CRN Relic & Synergy Quartet & Potion Subsets
    rel_true_d, rel_pred_d, rel_true_r, rel_pred_r = [], [], [], []
    for bi, ri in test_ds.strict_relic_pairs:
        both_m = (masks[bi] > 0.5) & (masks[ri] > 0.5)
        for ei in np.flatnonzero(both_m):
            rel_true_d.append(float(y_pd[ri, ei] - y_pd[bi, ei]))
            rel_pred_d.append(float(p_pd[ri, ei] - p_pd[bi, ei]))
            rel_true_r.append(float(y_rem[ri, ei] - y_rem[bi, ei]))
            rel_pred_r.append(float(p_rem[ri, ei] - p_rem[bi, ei]))

    syn_true, syn_pred = [], []
    for i0, ia, ib, iab in test_ds.synergy_quartets:
        qm = (masks[i0] > 0.5) & (masks[ia] > 0.5) & (masks[ib] > 0.5) & (masks[iab] > 0.5)
        for ei in np.flatnonzero(qm):
            syn_true.append(float(((1.0 - y_pd[iab, ei]) - (1.0 - y_pd[ia, ei])) - ((1.0 - y_pd[ib, ei]) - (1.0 - y_pd[i0, ei]))))
            syn_pred.append(float(((1.0 - p_pd[iab, ei]) - (1.0 - p_pd[ia, ei])) - ((1.0 - p_pd[ib, ei]) - (1.0 - p_pd[i0, ei]))))

    ut, up = np.array(upg_true_d), np.array(upg_pred_d)
    utr, upr = np.array(upg_true_r), np.array(upg_pred_r)
    rt, rp = np.array(rel_true_d), np.array(rel_pred_d)
    rtr, rpr = np.array(rel_true_r), np.array(rel_pred_r)
    st, sp = np.array(syn_true), np.array(syn_pred)
    sig_r = np.abs(rt) >= 0.02
    sig_s = np.abs(st) >= 0.02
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
        "d4_synergy_2nd": {
            "n_evals": len(syn_true),
            "pearson_r": round(safe_pearson(st, sp), 4),
            "sign_acc_gt2pp": round(float(np.mean(np.sign(st[sig_s]) == np.sign(sp[sig_s]))), 4) if int(sig_s.sum()) else 0.0,
        },
        "top1_elite_acc": round(el_hits / max(1, el_tot), 4),
        "top1_elite_m15": round(el_m15_h / max(1, el_m15_t), 4),
        "overall_36": _subset_metrics(all_rows, list(range(len(encounters)))),
        "orig_24": _subset_metrics(all_rows, idx_24),
        "hard_normals_12": _subset_metrics(all_rows, idx_hn),
        "act3_cross_act": _subset_metrics(cross_a3_rows, idx_a3),
        "potion_subsets": _subset_metrics(pot_rows, list(range(len(encounters)))),
    }


def load_char_splits(data_dirs: list[Path]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    tr, va, te = [], [], []
    seen: set[str] = set()
    for dd in data_dirs:
        if not dd.exists():
            continue
        for r in load_radar_records(dd, split=None, include_cf=True):
            sid = str(r.get("state_id", ""))
            if sid and sid in seen:
                continue
            seen.add(sid)
            sp = r.get("split", "train")
            if sp == "test":
                te.append(r)
            elif sp == "val":
                va.append(r)
            else:
                tr.append(r)
    return tr, va, te


def pretrain_shared_backbone(
    all_tr_recs: list[dict[str, Any]],
    all_va_recs: list[dict[str, Any]],
    builder: RadarFeatureBuilderV21,
    encounters_36: list[str],
    cfg: RadarNetV21Config,
    out_ckpt: Path,
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 6e-4,
) -> dict[str, torch.Tensor]:
    t0 = time.perf_counter()
    tr_ds = RadarDatasetV21(all_tr_recs, builder, encounters=encounters_36, split_augment_prob=0.15)
    va_ds = RadarDatasetV21(all_va_recs, builder, encounters=encounters_36, split_augment_prob=0.0)

    # Balanced per-character sampling so smaller characters get equal gradient share!
    char_counts = Counter(str(r.get("character", "IRONCLAD")) for r in all_tr_recs)
    sample_w = [1.0 / max(1, char_counts[str(r.get("character", "IRONCLAD"))]) for r in all_tr_recs]
    sampler = WeightedRandomSampler(sample_w, num_samples=min(len(all_tr_recs), 80_000), replacement=True)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, sampler=sampler, collate_fn=collate_radar_batch_v21, num_workers=2, pin_memory=(device.type == "cuda"))

    model = RadarNetV21(cfg).to(device)
    print(f"[STAGE 1 PRETRAIN] params={count_parameters(model):,} | char_counts={dict(char_counts)} | epochs={epochs}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    total_steps = max(1, epochs * len(tr_loader))
    warmup_steps = max(1, min(2 * len(tr_loader), total_steps // 8))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup_steps if s < warmup_steps else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup_steps) / max(1, total_steps - warmup_steps)))),
    )
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())
    pair_rng = random.Random(20261206)
    best_vl, best_st = 1e9, None

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss, n_steps = 0.0, 0
        for batch in tr_loader:
            bdev = {k: v.to(device, non_blocking=True) for k, v in batch.items() if torch.is_tensor(v)}
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = compute_structured_step_loss(model, bdev, tr_ds, pair_rng, device, n_steps, syn_weight=2.5)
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
        if ep == 1 or ep % 3 == 0 or ep == epochs:
            print(f"  [PRETRAIN] ep {ep:02d}/{epochs} | tr_loss={ep_loss/max(1,n_steps):.4f} | val_brier={v_brier:.4f} val_hp={v_hp:.2f} el={time.perf_counter()-t0:.0f}s", flush=True)

    assert best_st is not None
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"version": "radarnet_v2.1_pretrain", "model_config": cfg.to_dict(), "model_state_dict": best_st}, str(out_ckpt))
    print(f"[STAGE 1 SAVED] {out_ckpt} (wall={time.perf_counter()-t0:.0f}s)", flush=True)
    return best_st


def finetune_radarnet_v21_char(
    char_name: str,
    tr_recs: list[dict[str, Any]],
    va_recs: list[dict[str, Any]],
    te_recs: list[dict[str, Any]],
    builder: RadarFeatureBuilderV21,
    encounters_36: list[str],
    hard_normals_by_act: dict[str, list[str]],
    cfg: RadarNetV21Config,
    pretrain_state: dict[str, torch.Tensor] | None,
    out_ckpt: Path,
    device: torch.device,
    epochs: int = 26,
    batch_size: int = 128,
    lr: float = 3.5e-4,
) -> tuple[RadarNetV21, dict[str, Any]]:
    t0 = time.perf_counter()
    tr_ds = RadarDatasetV21(tr_recs, builder, encounters=encounters_36, split_augment_prob=0.15)
    va_ds = RadarDatasetV21(va_recs, builder, encounters=encounters_36, split_augment_prob=0.0)
    te_ds = RadarDatasetV21(te_recs, builder, encounters=encounters_36, split_augment_prob=0.0)
    print(
        f"[STAGE 2 {char_name}] tr/va/te={len(tr_ds)}/{len(va_ds)}/{len(te_ds)} | "
        f"HP={len(tr_ds.hp_ladder_pairs)}/{len(te_ds.hp_ladder_pairs)} | "
        f"Upg={len(tr_ds.upgrade_pairs)}/{len(te_ds.upgrade_pairs)} | "
        f"Rel={len(tr_ds.strict_relic_pairs)}/{len(te_ds.strict_relic_pairs)} | "
        f"Syn={len(tr_ds.synergy_quartets)}/{len(te_ds.synergy_quartets)}",
        flush=True,
    )

    model = RadarNetV21(cfg).to(device)
    if pretrain_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in pretrain_state.items()}, strict=True)
    n_params = count_parameters(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_radar_batch_v21, num_workers=2, pin_memory=(device.type == "cuda"))
    total_steps = max(1, epochs * len(tr_loader))
    warmup_steps = max(1, min(2 * len(tr_loader), total_steps // 8))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup_steps if s < warmup_steps else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup_steps) / max(1, total_steps - warmup_steps)))),
    )

    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())
    best_val_loss, best_state = 1e9, None
    pair_rng = random.Random(20261206 ^ hash(char_name))

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss, n_steps = 0.0, 0
        for batch in tr_loader:
            bdev = {k: v.to(device, non_blocking=True) for k, v in batch.items() if torch.is_tensor(v)}
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = compute_structured_step_loss(model, bdev, tr_ds, pair_rng, device, n_steps, syn_weight=0.0)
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
        v_brier = float(np.mean((vp["p_death"][vm] - vy_pd[vm]) ** 2))
        v_hp_mae = float(np.mean(np.abs(vp["surv_mean_hp"][vsm] - vy_hp[vsm])))
        v_rm_mae = float(np.mean(np.abs(vp["exp_rem_hp_frac"][vm] - vy_rm[vm])))
        v_score = v_brier * 20.0 + v_hp_mae / 15.0 + v_rm_mae * 5.0
        if v_score < best_val_loss:
            best_val_loss = v_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"  [{char_name}] ep {ep:02d}/{epochs} | tr_loss={ep_loss/max(1,n_steps):.4f} | val_brier={v_brier:.4f} val_hp={v_hp_mae:.2f} val_rem={v_rm_mae:.4f} el={time.perf_counter()-t0:.0f}s", flush=True)

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    temps_1d, temps_2d = fit_death_temperatures_2d(model, va_ds, device)
    hard_12 = [e for a in ACT_NAMES for e in hard_normals_by_act.get(a, [])]
    holdout_metrics = evaluate_bare_model_gates(model, te_ds, builder, encounters_36, hard_12, device)
    holdout_metrics["train_wall_seconds"] = round(time.perf_counter() - t0, 1)
    holdout_metrics["n_params"] = n_params

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "version": "radarnet_v2.1",
        "character": char_name,
        "rollout_policy": f"SpireNet_v2.2_{char_name}",
        "n_params": n_params,
        "encounters": encounters_36,
        "hard_normals_by_act": hard_normals_by_act,
        "death_temp": temps_1d,
        "death_temp_2d": temps_2d,
        "model_config": cfg.to_dict(),
        "model_state_dict": {k: v.detach().float().cpu() for k, v in model.state_dict().items()},
        "holdout_summary": holdout_metrics,
    }, str(out_ckpt))
    print(f"[{char_name}] Saved {out_ckpt} | Bare-Model Gate Report={json.dumps(holdout_metrics)}", flush=True)
    return model, holdout_metrics


def train_arrival_head_v21(
    char_name: str,
    arrival_dirs: list[Path],
    radar_model: RadarNetV21,
    builder: RadarFeatureBuilderV21,
    encounters_36: list[str],
    hard_normals_by_act: dict[str, list[str]],
    out_ckpt: Path,
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for dd in arrival_dirs:
        jf = dd / "arrival_hp_dataset.jsonl"
        if jf.is_file():
            for line in jf.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
        elif (dd / "arrival_shards").is_dir():
            for fp in sorted((dd / "arrival_shards").glob("*.jsonl")):
                for line in fp.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        rows.append(json.loads(line))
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
    a3_idxs = [enc_to_idx[b] for b in ACT_ENCOUNTERS["GLORY"]["bosses"] if b in enc_to_idx]
    encoded_all = [builder.encode_state(r) for r in rows]
    radar_model.eval()
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())
    p_death_all, surv_hp_all = [], []
    with torch.no_grad():
        for off in range(0, len(encoded_all), 512):
            batch = collate_radar_batch_v21(encoded_all[off : off + 512])
            bdev = {k: v.to(device, non_blocking=True) for k, v in batch.items() if torch.is_tensor(v)}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = radar_model(bdev)
            p_death_all.append(out["p_death"].float().cpu().numpy())
            surv_hp_all.append(out["surv_mean_hp"].float().cpu().numpy())
    pds = np.concatenate(p_death_all, axis=0)
    hps = np.concatenate(surv_hp_all, axis=0)

    X_list, y_hp_list, y_wipe_list, mhp_list, splits = [], [], [], [], []
    for i, r in enumerate(rows):
        act_nm = str(r.get("act_name", "OVERGROWTH"))
        if act_nm not in ACT_ENCOUNTERS:
            act_nm = "OVERGROWTH"
        el_idxs = [enc_to_idx[e] for e in ACT_ENCOUNTERS[act_nm]["elites"] if e in enc_to_idx]
        bo_idxs = [enc_to_idx[b] for b in ACT_ENCOUNTERS[act_nm]["bosses"] if b in enc_to_idx]
        hn_idxs = [enc_to_idx[h] for h in hard_normals_by_act.get(act_nm, []) if h in enc_to_idx]
        act_oh = np.zeros(4, dtype=np.float32)
        act_oh[int(encoded_all[i]["act_id"]) % 4] = 1.0
        dag_v = np.array([
            float(r.get("e_elites", 1.0)) / 4.0,
            float(r.get("e_rests", 1.5)) / 4.0,
            float(r.get("e_shops", 1.0)) / 3.0,
            float(r.get("e_combats", 5.0)) / 10.0,
            float(r.get("forced_elites", 0.0)) / 3.0,
            min(15.0, float(r.get("dist_rest", 4.0))) / 15.0,
            min(15.0, float(r.get("dist_shop", 4.0))) / 15.0,
            float(r.get("unk_monster", 0.25)),
        ], dtype=np.float32)
        rad_v = np.array([
            float(np.mean(pds[i, el_idxs])) if el_idxs else 0.0,
            float(np.max(pds[i, el_idxs])) if el_idxs else 0.0,
            (float(np.mean(hps[i, el_idxs])) if el_idxs else 15.0) / 50.0,
            (float(np.mean(hps[i, hn_idxs])) if hn_idxs else 8.0) / 50.0,
            float(np.mean(pds[i, bo_idxs])) if bo_idxs else 0.0,
            (float(np.mean(hps[i, bo_idxs])) if bo_idxs else 25.0) / 50.0,
            float(np.mean(1.0 - pds[i, a3_idxs])) if a3_idxs else 0.5,
            1.0 if r.get("potions") else 0.0,
        ], dtype=np.float32)
        X_list.append(np.concatenate([encoded_all[i]["global_f"], act_oh, dag_v, rad_v], axis=0))
        max_hp = max(1.0, float(r.get("max_hp", 80)))
        reached = int(r.get("reached_boss", 0))
        y_hp_list.append(max(0.0, min(1.0, float(r.get("boss_door_hp", 0)) / max_hp)))
        y_wipe_list.append(float(1 - reached))
        mhp_list.append(max_hp)
        splits.append(str(r.get("split", "train")))

    X = np.stack(X_list, axis=0)
    y_hp = np.array(y_hp_list, dtype=np.float32)
    y_wipe = np.array(y_wipe_list, dtype=np.float32)
    mhp = np.array(mhp_list, dtype=np.float32)
    sp_arr = np.array(splits)
    tr_m, va_m, te_m = (sp_arr != "val") & (sp_arr != "test"), (sp_arr == "val"), (sp_arr == "test")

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
        te_hp_pred = te_out["door_hp_frac"].cpu().numpy() * mhp[te_m]
        te_hp_true = y_hp[te_m] * mhp[te_m]
        te_surv = (y_wipe[te_m] < 0.5)
        te_wp = te_out["wipe_prob"].cpu().numpy()
        te_wt = y_wipe[te_m]

    metrics = {
        "n_train": int(tr_m.sum()), "n_val": int(va_m.sum()), "n_test": int(te_m.sum()),
        "door_hp_mae": round(float(np.mean(np.abs(te_hp_pred[te_surv] - te_hp_true[te_surv]))), 2) if int(te_surv.sum()) else 0.0,
        "door_hp_r": round(safe_pearson(te_hp_pred[te_surv], te_hp_true[te_surv]), 4) if int(te_surv.sum()) else 0.0,
        "route_wipe_ece": round(compute_ece(te_wp, te_wt), 4),
        "route_wipe_brier": round(float(np.mean((te_wp - te_wt) ** 2)), 4),
        "wipe_temp": round(best_wt, 3),
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    torch.save({
        "version": "arrival_hp_head_v2.1",
        "character": char_name,
        "in_dim": ARRIVAL_FEAT_DIM,
        "hidden": 128,
        "model_state_dict": {k: v.detach().float().cpu() for k, v in head.state_dict().items()},
        "holdout_metrics": metrics,
    }, str(out_ckpt))
    print(f"[{char_name}] Saved {out_ckpt} | Arrival Holdout={json.dumps(metrics)}", flush=True)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--vocab-dir", required=True)
    ap.add_argument("--chars", default="DEFECT,FOOL,SILENT,REGENT,NECROBINDER,IRONCLAD")
    ap.add_argument("--pretrain-epochs", type=int, default=12)
    ap.add_argument("--pretrain-only", action="store_true")
    ap.add_argument("--resume-pretrain", default="")
    ap.add_argument("--epochs-ironclad", type=int, default=22)
    ap.add_argument("--epochs-other", type=int, default=26)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr-pretrain", type=float, default=6e-4)
    ap.add_argument("--lr-finetune", type=float, default=3.5e-4)
    ap.add_argument("--seed", type=int, default=20261206)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TRAIN v2.1 2-STAGE] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    work = Path(args.work_dir)
    v21 = work / "v21"
    vocab_json = Path(args.vocab_dir) / "vocab.json"
    catalog_json = Path(args.vocab_dir) / "catalog.json"
    hn_raw = json.loads((work / "data/m2_scan/hard_normals_12.json").read_text(encoding="utf-8"))
    hard_normals_by_act = {act: [r["encounter_id"] for r in rows[:3]] for act, rows in hn_raw["hard_normals_top3_by_act"].items()}
    hard_12 = [e for a in ACT_NAMES for e in hard_normals_by_act.get(a, [])]
    encounters_36 = list(ENCOUNTERS_24) + hard_12
    assert len(encounters_36) == 36

    builder = RadarFeatureBuilderV21(vocab_json, catalog_json, CARD_STATIC_DIM_V21, RELIC_STATIC_DIM_V21, POTION_STATIC_DIM_V21)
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
    )

    char_list = [c.strip().upper() for c in args.chars.split(",") if c.strip()]
    char_splits: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]] = {}
    arr_dirs_by_char: dict[str, list[Path]] = {}
    for ch in char_list:
        cl = ch.lower()
        if ch == "IRONCLAD":
            data_dirs = [
                work / "data/radar_v1",
                work / "data/radar_v12_act3probe",
                work / "data/v2_truth_ironclad",
                work / "data/v2_truth_ironclad_vt",
                v21 / f"data/v21_truth_{cl}",
            ]
            arr_dirs_by_char[ch] = [
                work / "data/m2_scan",
                work / "data/v2_truth_ironclad",
                v21 / f"data/v21_truth_{cl}",
            ]
        else:
            data_dirs = [work / f"data/v2_truth_{cl}", v21 / f"data/v21_truth_{cl}"]
            arr_dirs_by_char[ch] = [work / f"data/v2_truth_{cl}", v21 / f"data/v21_truth_{cl}"]
        char_splits[ch] = load_char_splits(data_dirs)

    models_out = v21 / "models"
    models_out.mkdir(parents=True, exist_ok=True)

    pretrain_state: dict[str, torch.Tensor] | None = None
    if args.resume_pretrain and Path(args.resume_pretrain).is_file():
        ck = torch.load(args.resume_pretrain, map_location="cpu", weights_only=False)
        pretrain_state = ck["model_state_dict"]
        print(f"[STAGE 1 RESUMED] {args.resume_pretrain}", flush=True)
    elif args.pretrain_epochs > 0 and len(char_list) >= 2:
        all_tr = [r for ch in char_list for r in char_splits[ch][0]]
        all_va = [r for ch in char_list for r in char_splits[ch][1]]
        pretrain_state = pretrain_shared_backbone(
            all_tr, all_va, builder, encounters_36, cfg,
            models_out / "RadarNet_v21_PRETRAIN_6CHAR.pt",
            device, epochs=args.pretrain_epochs, batch_size=args.batch_size, lr=args.lr_pretrain,
        )
        if args.pretrain_only:
            print("[STAGE 1 PRETRAIN-ONLY DONE]", flush=True)
            return

    summary_path = models_out / "eval_v21_all_chars_summary.json"
    summary: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {"version": "v2.1", "encounters_36": encounters_36, "characters": {}}
    for ch in char_list:
        tr_r, va_r, te_r = char_splits[ch]
        ep = args.epochs_ironclad if ch == "IRONCLAD" else args.epochs_other
        model, rad_m = finetune_radarnet_v21_char(
            ch, tr_r, va_r, te_r, builder, encounters_36, hard_normals_by_act, cfg,
            pretrain_state, models_out / f"RadarNet_v21_{ch}.pt",
            device, epochs=ep, batch_size=args.batch_size, lr=args.lr_finetune,
        )
        arr_m = train_arrival_head_v21(
            ch, arr_dirs_by_char[ch], model, builder, encounters_36, hard_normals_by_act,
            models_out / f"ArrivalHPHead_v21_{ch}.pt", device,
        )
        summary["characters"][ch] = {"radar": rad_m, "arrival": arr_m}
        (models_out / f"eval_v21_{ch}.json").write_text(json.dumps({"version": "v2.1", "character": ch, "radar": rad_m, "arrival": arr_m}, indent=2), encoding="utf-8")
        if len(char_list) > 1:
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("[ALL V2.1 2-STAGE TRAINING DONE]", flush=True)


if __name__ == "__main__":
    main()
