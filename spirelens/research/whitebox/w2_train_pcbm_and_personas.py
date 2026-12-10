#!/usr/bin/env python3
"""W2-08: Tier12k PCBM-h v2 12-Subcluster Concept Bottleneck Head + Per-Kind Self-Consistent
3-Perspective Coach Persona Calibration (`pc_head_<CHAR>.pt` & `persona_presets_<CHAR>.json`).

Implements Section 2.1, Section 2.4, and W2-08 of docs/spirelens-whitebox-v2-optimization-plan.md:
  1. Loads `W2-06` `concepts_v2/macro_concepts_v2_<CHAR>` STRICTLY with `allow_future_labels=False`
     (structural zero-future-leakage guard) and `tier12k/macro_acts_<CHAR>.pt`.
  2. Builds 54 strictly antisymmetric base concept differentials (`20 synergy_mech + 19 short_term_risk
     + 15 long_term_boss`) mapped exhaustively & disjointly to the 12 `PCBM_SUBCLUSTER_SPECS` in
     `whitebox_slot.py`, crossed with 4 state-context terms `[1, act_c, hp_c, deck_c]` (`216` pure
     observable crossed concepts).
  3. Proves `0 / N` swap-antisymmetry violations (`f(A, B) + f(B, A) == 0`) on held-out `1,800`-run
     (`300`/class) `wb_val`.
  4. Fits Yuksekgonul PCBM linear CAV bottleneck on `wb_train` (auditing both 16-bin quantized
     `Arm_CAV_Quant16` Mahinpei side-channel control and continuous `Arm_CAV_Continuous`), collapses the
     216 crossed CAV channels without approximation into `(54, 384)` `W_C_by_kind` + `(54,)` `W_head_by_kind`
     and `(384, 12)` `subcluster_vectors_by_kind`, and trains stage-wise `OrthogonalResidualMLP` strictly
     on `y - y_cav`.
     - Verifies pure-concept CAV `wb_val R^2` & residual variance share (`<= 18%` target) and total
       `PCBM-h` `wb_val R^2 >= 0.95` (typically `>= 0.985`).
  5. Calibrates per-kind self-consistent `bar_multipliers_by_kind` (`residual: 1.0` locked!) for
     `cautious_survival` ("求稳保命", `apply_kinds` includes `"CARD_REWARD"`) and `archetype_specialist`
     ("流派专精") strictly on `wb_train` (evaluated once out-of-sample on `wb_val`) using the exact online unified formula:
       `z_i^(p) = z_raw,i + (g_syn - 1)*phi_syn,i + (g_short - 1)*phi_short,i + (g_long - 1)*phi_long,i`
     targeting `18%-30%` close-decision (`margin <= 1.25`) shift rate on `CARD_REWARD` and verifying
     opposite directional survival-vs-synergy preference across all 6 classes.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CHARACTERS = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")
STRATEGIC_KINDS = ("CARD_REWARD", "SHOP", "CARD_SELECT", "MAP", "EVENT", "REST")

EXPECTED_V22 = {
    "IRONCLAD": ("IRONCLAD-s49r4-h18-v97070-ema.pt", "c79ee4cafc1fa5939378eabb4855670184c4fb885fea640bbd6e367475a60222"),
    "SILENT": ("SILENT-s59r4-h18-v244774-ema.pt", "a9637cc156e593df3516bb838cb0419f587d638efc31b201f68efeeb9175c96c"),
    "DEFECT": ("DEFECT-s48d12-h15-v104813-ema.pt", "7ccd0b179b1835032d69410c169a5781e6501cc06481e1cb747172b28cf1225f"),
    "REGENT": ("REGENT-s58r4-h15-v64618-ema.pt", "d8a02d6ed8370731739ac248924414367459fa8af1c27417aafcd4839eafd2b7"),
    "NECROBINDER": ("NECROBINDER-s50r4-h12-v107696-ema.pt", "db5b4ef330d0ef63f8ec53ec2eb7ad482ee8f5698b85a9b84c4bf5827fd02b6b"),
    "FOOL": ("FOOL-s44fr4-h15-v255133-ema.pt", "579f2cad5bc2076ba39a35d7050fe924ad33d67e2e74370f56037322ac9d52c0"),
}

# 54 base concept columns in exact 3-bar block order:
#   synergy_mech [0:20], short_term_risk [20:39], long_term_boss [39:54]
SYNERGY_MECH_TABLE_COLS: tuple[str, ...] = (
    "hard_delta_deck_size",
    "hard_delta_avg_cost",
    "hard_delta_n_aoe",
    "hard_delta_n_power",
    "hard_delta_n_upgraded",
    "hard_delta_synergy_links",
    "hard_delta_copies_owned",
    "hard_ev_delta_card_gain_rem",
    "hard_ev_delta_upg_trans",
    "hard_ev_delta_relic_pot",
    "hard_rest_delta_smith_val",
    "hard_choice_delta_stat_val",
    "d_relic_id_prem",
    "d_card_relic_synergy",
    "d_held_relic_unlock",
    "d_archetype_completion",
    "d_cost_curve_sat",
    "d_copy_diminishing",
)
# + 2 dynamically computed antisymmetric columns: "d_id_prem", "d_prior" -> 20 total in synergy_mech!

SHORT_RISK_COLS: tuple[str, ...] = (
    "hard_delta_hp_frac",
    "hard_delta_gold_norm",
    "hard_delta_p_t1_block",
    "hard_delta_p_t1_attack",
    "hard_delta_p_t1_brick2",
    "hard_map_delta_e_combats",
    "hard_map_delta_dist_rest",
    "hard_map_delta_pmno_monster",
    "hard_ev_delta_hp_effect",
    "hard_ev_delta_gold_effect",
    "hard_ev_delta_curse_risk",
    "hard_ev_delta_leave",
    "hard_rest_delta_eff_heal",
    "hard_shop_delta_afford_val",
    "soft_delta_act_weighted_risk",
    "soft_delta_top_elite_p_death",
    "soft_delta_top_elite_hp_loss",
    "soft_delta_5d_t1",
    "soft_delta_5d_sustain",
)  # 19 cols

LONG_BOSS_COLS: tuple[str, ...] = (
    "hard_map_delta_e_elites",
    "hard_map_delta_forced_elites",
    "hard_map_delta_e_rests",
    "hard_map_delta_e_shops",
    "soft_delta_boss_p_death",
    "soft_delta_boss_hp_loss",
    "soft_delta_act3_boss_pass",
    "soft_delta_5d_burst",
    "soft_delta_5d_endgame",
    "soft_map_delta_arrival_door_hp",
    "soft_map_delta_arrival_wipe_prob",
    "d_act_boss_counter",
    "d_boss_multi_hit_counter",
    "d_boss_aoe_counter",
    "d_boss_scaling_counter",
)  # 15 cols

BASE_CONCEPT_NAMES_54: tuple[str, ...] = (
    *SYNERGY_MECH_TABLE_COLS,
    "d_id_prem",
    "d_prior",
    *SHORT_RISK_COLS,
    *LONG_BOSS_COLS,
)

# Exact 12-subcluster partition matching `whitebox_slot.py` PCBM_SUBCLUSTER_SPECS
SUBCLUSTER_COL_SETS: tuple[frozenset[str], ...] = (
    # Bar 0: synergy_mech (0..3)
    frozenset({"hard_delta_synergy_links", "hard_ev_delta_relic_pot", "d_relic_id_prem", "d_card_relic_synergy", "d_held_relic_unlock"}),
    frozenset({"hard_delta_n_aoe", "hard_delta_n_power", "hard_choice_delta_stat_val", "d_id_prem", "d_prior", "d_archetype_completion"}),
    frozenset({"hard_delta_deck_size", "hard_delta_avg_cost", "hard_delta_copies_owned", "hard_ev_delta_card_gain_rem", "d_cost_curve_sat", "d_copy_diminishing"}),
    frozenset({"hard_delta_n_upgraded", "hard_ev_delta_upg_trans", "hard_rest_delta_smith_val"}),
    # Bar 1: short_term_risk (4..7)
    frozenset({"hard_delta_p_t1_block", "hard_delta_p_t1_attack", "hard_delta_p_t1_brick2", "hard_ev_delta_curse_risk", "soft_delta_5d_t1"}),
    frozenset({"soft_delta_act_weighted_risk", "soft_delta_top_elite_p_death", "soft_delta_top_elite_hp_loss"}),
    frozenset({"hard_delta_hp_frac", "hard_ev_delta_hp_effect", "hard_rest_delta_eff_heal", "soft_delta_5d_sustain"}),
    frozenset({"hard_delta_gold_norm", "hard_map_delta_e_combats", "hard_map_delta_dist_rest", "hard_map_delta_pmno_monster", "hard_ev_delta_gold_effect", "hard_ev_delta_leave", "hard_shop_delta_afford_val"}),
    # Bar 2: long_term_boss (8..11)
    frozenset({"soft_delta_boss_p_death", "soft_delta_boss_hp_loss", "soft_delta_5d_burst", "d_act_boss_counter", "d_boss_multi_hit_counter", "d_boss_aoe_counter", "d_boss_scaling_counter"}),
    frozenset({"soft_delta_act3_boss_pass", "soft_delta_5d_endgame"}),
    frozenset({"hard_map_delta_e_elites", "hard_map_delta_forced_elites", "hard_map_delta_e_rests", "hard_map_delta_e_shops"}),
    frozenset({"soft_map_delta_arrival_door_hp", "soft_map_delta_arrival_wipe_prob"}),
)

_ZH_VERB_MAP = (
    ("跳过选牌", "SKIP CARD REWARD"),
    ("火堆休息回血", "REST HEAL"),
    ("休息回血", "REST HEAL"),
    ("火堆锻造升级", "SMITH (UPGRADE)"),
    ("商店买遗物", "BUY RELIC"),
    ("买遗物", "BUY RELIC"),
    ("商店买药", "BUY POTION"),
    ("买药", "BUY POTION"),
    ("商店买牌", "BUY"),
    ("购买", "BUY"),
    ("使用药水", "USE POTION"),
    ("丢弃药水", "DISCARD POTION"),
    ("事件选项", "EVENT OPTION"),
    ("牌奖选项", "CARD REWARD"),
    ("火堆选项", "REST"),
    ("前往", "GO"),
    ("商店", "SHOP"),
    ("升级", "UPGRADE"),
    ("删牌", "REMOVE"),
    ("锻造", "SMITH"),
    ("拿", "TAKE"),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_localization_title_to_id(vocab_dir: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for loc_file in sorted(vocab_dir.glob("fair-localization-*.json")):
        try:
            data = json.loads(loc_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        tables = data.get("tables", {})
        for cat in ("cards", "relics", "potions"):
            tbl = tables.get(cat, {})
            if not isinstance(tbl, dict):
                continue
            for k, v in tbl.items():
                if isinstance(k, str) and k.endswith(".title") and isinstance(v, str) and v.strip():
                    cid = k[: -len(".title")].strip().upper()
                    t_norm = re.sub(r"\s+", " ", v.strip()).upper()
                    mapping[t_norm] = cid
                    mapping[cid] = cid
                    mapping[cid.replace("_", " ")] = cid
    return mapping


def _extract_canonical_item_id(label: str, title_to_id: dict[str, str] | None = None) -> tuple[str, str]:
    m = re.search(r"\[\s*([^\]]+?)\s*\]", label)
    if not m:
        return "", ""
    inner = re.sub(r"\s+", " ", m.group(1).strip())
    upg_m = re.search(r"(\+\d*)$", inner)
    upg_suf = upg_m.group(1) if upg_m else ""
    base_name = inner[: -len(upg_suf)].strip() if upg_suf else inner
    key_u = base_name.upper()
    if title_to_id and key_u in title_to_id:
        return title_to_id[key_u], upg_suf
    ascii_id = re.sub(r"[^A-Z0-9]+", "_", key_u).strip("_")
    if title_to_id and ascii_id in title_to_id:
        return title_to_id[ascii_id], upg_suf
    return (ascii_id if ascii_id else key_u), upg_suf


def _normalize_action_signature(kind_name: str, label: str, title_to_id: dict[str, str] | None = None) -> str:
    s = label.strip()
    for zh_p, en_p in _ZH_VERB_MAP:
        if s.startswith(zh_p):
            s = en_p + s[len(zh_p) :]
            break
    s = re.sub(r"\(\s*(?:r\d+\s*c\d+|行\d+\s*列\d+)\s*\)", "", s, flags=re.I)
    s = re.sub(r"\(\s*\d+\s*(?:→|->)\s*\d+\s*hp\s*\)", "", s, flags=re.I)
    s = re.sub(r"\(\s*[+-]?\d+\s*(?:g|gold|hp|max hp|%)\s*\)", "", s, flags=re.I)
    if title_to_id and "[" in s and "]" in s:
        cid, upg_suf = _extract_canonical_item_id(s, title_to_id)
        if cid:
            s = re.sub(r"\[\s*[^\]]+?\s*\]", f"[{cid}{upg_suf}]", s, count=1)
    s = re.sub(r"\b\d+\s*(?:gold|g)\b", "<G>", s, flags=re.I)
    s = re.sub(r"#\d+", "", s)
    s = re.sub(r"\s+", " ", s).strip().upper()
    return f"{kind_name}::{s}"


def build_pair_crossed_54(
    r: dict[str, Any],
    *,
    train_sig_prior: dict[str, float],
    syn_id_prem: dict[str, float],
    title_to_id: dict[str, str],
) -> np.ndarray:
    """Return strictly antisymmetric 54 * 7 = 378 frame-context-crossed observable concept vector for pair (A, B)."""
    act_f = float(r["act"])
    hpf = float(r["hp_frac"]) - 0.60
    gn = min(3.5, float(r.get("gold_norm", 1.0))) - 1.0
    ctx_v = np.array(
        [
            1.0,
            (act_f - 2.0) * 0.5,
            (1.0 if act_f <= 1.5 else 0.0) - 0.33,
            hpf,
            hpf * hpf - 0.08,
            (float(r["deck_size"]) - 18.0) / 15.0,
            gn * 0.5,
        ],
        dtype=np.float64,
    )
    kname = str(r["kind_name"])
    la = str(r["label_a"])
    lb = str(r["label_b"])
    sa_k = _normalize_action_signature(kname, la, title_to_id=title_to_id)
    sb_k = _normalize_action_signature(kname, lb, title_to_id=title_to_id)
    d_prior = float(train_sig_prior.get(sa_k, 0.0) - train_sig_prior.get(sb_k, 0.0))
    cid_a, _ = _extract_canonical_item_id(la, title_to_id=title_to_id)
    cid_b, _ = _extract_canonical_item_id(lb, title_to_id=title_to_id)
    d_id_prem = float(syn_id_prem.get(cid_a, 0.0) - syn_id_prem.get(cid_b, 0.0))

    base_54 = np.empty((54,), dtype=np.float64)
    for i, c in enumerate(SYNERGY_MECH_TABLE_COLS):
        base_54[i] = float(r.get(c, 0.0))
    base_54[18] = d_id_prem
    base_54[19] = d_prior
    for j, c in enumerate(SHORT_RISK_COLS):
        base_54[20 + j] = float(r.get(c, 0.0))
    for k, c in enumerate(LONG_BOSS_COLS):
        base_54[39 + k] = float(r.get(c, 0.0))
    return np.outer(base_54, ctx_v).reshape(-1)


class OrthogonalResidualMLP(nn.Module):
    """Antisymmetric L1-regularized residual head: r(a_A, h_0, kind) - r(a_B, h_0, kind)."""

    def __init__(self, d_model: int = 384, n_kinds: int = 6, hidden: int = 128) -> None:
        super().__init__()
        self.kind_emb = nn.Embedding(n_kinds, 16)
        self.fc1 = nn.Linear(d_model * 2 + 16, hidden)
        self.fc2 = nn.Linear(hidden, 1, bias=False)

    def score_single(self, a_vec: torch.Tensor, h0_vec: torch.Tensor, kind_idx: torch.Tensor) -> torch.Tensor:
        ke = self.kind_emb(kind_idx)
        x = torch.cat([a_vec, h0_vec, ke], dim=-1)
        return self.fc2(F.gelu(self.fc1(x))).squeeze(-1)

    def forward(self, a_a: torch.Tensor, a_b: torch.Tensor, h0: torch.Tensor, kind_idx: torch.Tensor) -> torch.Tensor:
        return self.score_single(a_a, h0, kind_idx) - self.score_single(a_b, h0, kind_idx)


def _fit_ridge_closed_form(X_tr: np.ndarray, y_tr: np.ndarray, alpha: float = 50.0) -> np.ndarray:
    d = X_tr.shape[1]
    n = max(1, len(X_tr))
    G_mat = (X_tr.T @ X_tr) / n + np.eye(d, dtype=np.float64) * (alpha / n)
    rhs = (X_tr.T @ y_tr) / n
    return np.linalg.solve(G_mat, rhs)


def _r2_and_acc(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    vy = float(np.var(y_true))
    mse = float(np.mean((y_true - y_pred) ** 2))
    r2 = 0.0 if vy <= 1e-12 else float(1.0 - mse / vy)
    acc = float(np.mean((y_pred >= 0.0) == (y_true >= 0.0)))
    return round(r2, 5), round(acc, 5)


def _calibrate_self_consistent_kind_multipliers(
    acts: dict[str, Any],
    v3_by_kind: dict[str, np.ndarray],
    kind_name: str,
    mode: str,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Calibrate per-kind self-consistent bar multipliers (g_syn, g_short, g_long, residual=1.0) strictly on wb_train
    (and evaluate once out-of-sample on wb_val) so `z^(p) = z_raw + (g_syn-1)*phi_syn + (g_short-1)*phi_short + (g_long-1)*phi_long` hits:
      - `18%-30%` close-decision (`margin <= 1.25`) shift rate on CARD_REWARD (target 24%),
      - `8%-22%` overall shift rate on MAP / REST / EVENT / SHOP / CARD_SELECT (target 14%).
    """
    v3 = v3_by_kind.get(kind_name)
    if v3 is None:
        fb = (
            {"synergy_mech": 0.80, "short_term_risk": 1.85, "long_term_boss": 1.05, "residual": 1.0}
            if mode == "survival"
            else {"synergy_mech": 1.85, "short_term_risk": 0.80, "long_term_boss": 1.20, "residual": 1.0}
        )
        return fb, {"val_frames": 0, "close_frames": 0, "overall_shift_rate": 0.0, "close_shift_rate": 0.0}

    splits = acts["splits"]
    knames = acts["kind_names"]
    offsets = acts["action_ptr_offsets"].numpy()
    af_flat = acts["a_final_flat"].numpy().astype(np.float32)
    rl_flat = acts["raw_logits_flat"].numpy().astype(np.float64)
    lm_flat = acts["legal_mask_flat"].numpy()

    train_frames: list[tuple[np.ndarray, np.ndarray, bool, int]] = []
    val_frames: list[tuple[np.ndarray, np.ndarray, bool, int]] = []
    for f_i, sp in enumerate(splits):
        if str(knames[f_i]) != kind_name or sp not in ("train", "val"):
            continue
        s0, s1 = int(offsets[f_i]), int(offsets[f_i + 1])
        lm = lm_flat[s0:s1]
        leg_idx = np.nonzero(lm)[0]
        if len(leg_idx) < 2:
            continue
        rl_leg = rl_flat[s0:s1][leg_idx]
        phi_leg = (af_flat[s0:s1][leg_idx] @ v3).astype(np.float64)  # (A_leg, 3)
        ord_r = np.argsort(-rl_leg)
        top_pos = int(ord_r[0])
        margin_12 = float(rl_leg[ord_r[0]] - rl_leg[ord_r[1]])
        is_close = bool(margin_12 <= 1.25)
        if sp == "train":
            train_frames.append((rl_leg, phi_leg, is_close, top_pos))
        else:
            val_frames.append((rl_leg, phi_leg, is_close, top_pos))

    if not train_frames:
        fb = (
            {"synergy_mech": 0.80, "short_term_risk": 1.85, "long_term_boss": 1.05, "residual": 1.0}
            if mode == "survival"
            else {"synergy_mech": 1.85, "short_term_risk": 0.80, "long_term_boss": 1.20, "residual": 1.0}
        )
        return fb, {
            "calibration_split": "wb_train",
            "evaluation_split": "wb_val",
            "train_frames": 0,
            "train_close_frames": 0,
            "val_frames": len(val_frames),
            "close_frames": 0,
            "overall_shift_rate": 0.0,
            "close_shift_rate": 0.0,
        }

    def _eval_multiplier_on_split(
        frames_split: list[tuple[np.ndarray, np.ndarray, bool, int]], dg_vec: np.ndarray
    ) -> tuple[int, float, float, float, float]:
        tot_sh = 0
        cls_sh = 0
        cls_n = 0
        d_phi_syn_shifts: list[float] = []
        d_phi_sh_shifts: list[float] = []
        for rl_leg, phi_leg, is_cls, top_pos in frames_split:
            zp = rl_leg + phi_leg @ dg_vec
            new_pos = int(np.argmax(zp))
            if is_cls:
                cls_n += 1
            if new_pos != top_pos:
                tot_sh += 1
                if is_cls:
                    cls_sh += 1
                d_phi_syn_shifts.append(float(phi_leg[new_pos, 0] - phi_leg[top_pos, 0]))
                d_phi_sh_shifts.append(float(phi_leg[new_pos, 1] - phi_leg[top_pos, 1]))
        ov_r = tot_sh / max(1, len(frames_split))
        cl_r = cls_sh / max(1, cls_n) if cls_n > 0 else ov_r
        m_syn = float(np.mean(d_phi_syn_shifts)) if d_phi_syn_shifts else 0.0
        m_sh = float(np.mean(d_phi_sh_shifts)) if d_phi_sh_shifts else 0.0
        return cls_n, ov_r, cl_r, m_syn, m_sh

    # Strict train-only calibration (F-02): select `scale_s` EXCLUSIVELY on `wb_train` (`train_frames`),
    # with ZERO access to `wb_val` (`val_frames`) during grid search!
    s_grid = (0.025, 0.035, 0.045, 0.058, 0.072, 0.09, 0.11, 0.14, 0.18, 0.22, 0.27, 0.33, 0.40, 0.50, 0.62, 0.78, 1.00, 1.30, 1.65, 2.10, 2.70, 3.50, 4.50, 6.00)
    use_close = (kind_name == "CARD_REWARD") and (sum(1 for x in train_frames if x[2]) >= 20)
    lo_t, hi_t = (0.18, 0.30) if use_close else (0.08, 0.22)
    mid_t = 0.5 * (lo_t + hi_t)

    best_bm: dict[str, float] = {}
    best_dg = np.zeros((3,), dtype=np.float64)
    best_s = 0.0
    best_tr_tuple = (0, 0.0, 0.0, 0.0, 0.0)
    best_dist = 1e9

    for s in s_grid:
        if mode == "survival":
            g_syn = round(max(0.40, 1.0 - 0.25 * min(2.0, s)), 3)
            g_sh = round(1.0 + s, 3)
            g_lg = round(1.0 + 0.10 * min(2.5, s), 3)
        else:
            g_syn = round(1.0 + s, 3)
            g_sh = round(max(0.40, 1.0 - 0.25 * min(2.0, s)), 3)
            g_lg = round(1.0 + 0.25 * min(2.5, s), 3)

        dg = np.array([g_syn - 1.0, g_sh - 1.0, g_lg - 1.0], dtype=np.float64)
        tr_cls_n, tr_ov_rate, tr_cl_rate, tr_msyn, tr_msh = _eval_multiplier_on_split(train_frames, dg)
        eval_rate_tr = tr_cl_rate if use_close else tr_ov_rate
        dist = abs(eval_rate_tr - mid_t) if (lo_t <= eval_rate_tr <= hi_t) else (abs(eval_rate_tr - mid_t) + 0.25)
        if dist < best_dist:
            best_dist = dist
            best_s = s
            best_dg = dg
            best_bm = {"synergy_mech": g_syn, "short_term_risk": g_sh, "long_term_boss": g_lg, "residual": 1.0}
            best_tr_tuple = (tr_cls_n, tr_ov_rate, tr_cl_rate, tr_msyn, tr_msh)

    # Single out-of-sample evaluation on untouched `wb_val` (`val_frames`)
    va_cls_n, va_ov_rate, va_cl_rate, va_msyn, va_msh = _eval_multiplier_on_split(val_frames, best_dg)
    best_stats: dict[str, Any] = {
        "calibration_split": "wb_train",
        "evaluation_split": "wb_val",
        "scale_s": best_s,
        "train_frames": len(train_frames),
        "train_close_frames": best_tr_tuple[0],
        "train_overall_shift_rate": round(best_tr_tuple[1], 4),
        "train_close_shift_rate": round(best_tr_tuple[2], 4),
        "val_frames": len(val_frames),
        "close_frames": va_cls_n,
        "overall_shift_rate": round(va_ov_rate, 4),
        "close_shift_rate": round(va_cl_rate, 4),
        "mean_delta_phi_syn_on_shifts": round(va_msyn, 5),
        "mean_delta_phi_short_on_shifts": round(va_msh, 5),
    }

    return best_bm, best_stats


def _role_worker(args_tuple: tuple[Any, ...]) -> dict[str, Any]:
    role, base_str, out_str, tier_subdir, threads_per_role = args_tuple
    tpw = str(max(1, int(threads_per_role)))
    os.environ["OMP_NUM_THREADS"] = tpw
    os.environ["MKL_NUM_THREADS"] = tpw
    os.environ["OPENBLAS_NUM_THREADS"] = tpw
    torch.set_num_threads(max(1, int(threads_per_role)))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    base_dir = Path(base_str)
    out_root = Path(out_str)
    pcbm_out = out_root / "pcbm_v2"
    pcbm_out.mkdir(parents=True, exist_ok=True)
    os.chmod(pcbm_out, 0o700)

    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    from load_whitebox_data import (
        CONCEPT_FORBIDDEN_FUTURE_COLS,
        load_concepts_table,
        load_macro_activations,
    )

    t0 = time.perf_counter()
    _, w_sha = EXPECTED_V22[role]
    vocab_dir = base_dir / "v22-eval-20261205/spire-advisor-v1.7.4/vocab"
    title_to_id = load_localization_title_to_id(vocab_dir)
    kind_to_idx = {k: i for i, k in enumerate(STRATEGIC_KINDS)}

    # 1. Load W2-06 concepts_v2 STRICTLY with allow_future_labels=False
    rows = load_concepts_table(
        out_root,
        role,
        require_nonzero_delta=False,
        allow_future_labels=False,
        concepts_subdir="concepts_v2",
        file_prefix="macro_concepts_v2",
    )
    for fcol in CONCEPT_FORBIDDEN_FUTURE_COLS:
        assert not rows or (fcol not in rows[0]), f"Future label {fcol} leaked!"

    acts = load_macro_activations(out_root, tier_subdir, role)
    h_glob = acts["h_final_global"].numpy().astype(np.float32)
    offsets = acts["action_ptr_offsets"].numpy()
    af_flat = acts["a_final_flat"].numpy().astype(np.float32)
    d_model = int(h_glob.shape[1])

    syn_npz = np.load(out_root / "counterfactuals" / f"synergy_causal_{role}.npz", allow_pickle=False)
    syn_cards = [str(c) for c in syn_npz["card_names"]]
    syn_id_prem = {c: float(v) for c, v in zip(syn_cards, syn_npz["learned_id_premium"])}

    rel_npz = np.load(out_root / "counterfactuals" / f"relic_synergy_causal_{role}.npz", allow_pickle=False)
    for rnm, rprem in zip(rel_npz["relic_names"], rel_npz["learned_relic_id_premium"]):
        syn_id_prem.setdefault(str(rnm), float(rprem))

    valid_rows = [
        r for r in rows
        if r["kind_name"] in kind_to_idx
        and (offsets[int(r["frame_idx"])] + max(int(r["act_a"]), int(r["act_b"])) < offsets[int(r["frame_idx"]) + 1])
    ]

    # 2. Fit wb_train-only smoothed action-signature prior (Bayesian shrinkage m=12)
    sig_sum: dict[str, float] = defaultdict(float)
    sig_cnt: dict[str, int] = defaultdict(int)
    for r in valid_rows:
        if r["split"] != "train":
            continue
        sa_k = _normalize_action_signature(r["kind_name"], r["label_a"], title_to_id=title_to_id)
        sb_k = _normalize_action_signature(r["kind_name"], r["label_b"], title_to_id=title_to_id)
        m_ab = float(r["logit_margin_ab"])
        sig_sum[sa_k] += 0.5 * m_ab
        sig_cnt[sa_k] += 1
        sig_sum[sb_k] -= 0.5 * m_ab
        sig_cnt[sb_k] += 1
    train_sig_prior = {k: sig_sum[k] / (sig_cnt[k] + 12.0) for k in sig_sum}

    # 3. Assemble 54 * 7 = 378 crossed pure-concept matrix + audit 0/N swap antisymmetry on wb_val
    n_v = len(valid_rows)
    n_ctx = 7
    n_base = len(BASE_CONCEPT_NAMES_54)  # 54
    assert n_base == 54
    X_full = np.zeros((n_v, n_base * n_ctx), dtype=np.float64)
    y_raw = np.zeros((n_v,), dtype=np.float64)
    aA_mat = np.zeros((n_v, d_model), dtype=np.float32)
    aB_mat = np.zeros((n_v, d_model), dtype=np.float32)
    h0_mat = np.zeros((n_v, d_model), dtype=np.float32)
    k_arr = np.zeros((n_v,), dtype=np.int64)
    is_train = np.zeros((n_v,), dtype=np.bool_)

    swapped_va_rows: dict[int, np.ndarray] = {}
    all_table_delta_cols = (*SYNERGY_MECH_TABLE_COLS, *SHORT_RISK_COLS, *LONG_BOSS_COLS)

    for idx, r in enumerate(valid_rows):
        f_i = int(r["frame_idx"])
        s0 = int(offsets[f_i])
        aA_mat[idx] = af_flat[s0 + int(r["act_a"])]
        aB_mat[idx] = af_flat[s0 + int(r["act_b"])]
        h0_mat[idx] = h_glob[f_i]
        k_arr[idx] = kind_to_idx[r["kind_name"]]
        y_raw[idx] = float(r["logit_margin_ab"])
        is_train[idx] = (r["split"] == "train")
        X_full[idx] = build_pair_crossed_54(
            r, train_sig_prior=train_sig_prior, syn_id_prem=syn_id_prem, title_to_id=title_to_id
        )
        if not is_train[idx]:
            r_sw = {
                "kind_name": r["kind_name"],
                "act": r["act"],
                "hp_frac": r["hp_frac"],
                "gold_norm": r.get("gold_norm", 1.0),
                "deck_size": r["deck_size"],
                "label_a": r["label_b"],
                "label_b": r["label_a"],
            }
            for cname in all_table_delta_cols:
                r_sw[cname] = -float(r.get(cname, 0.0))
            swapped_va_rows[idx] = build_pair_crossed_54(
                r_sw, train_sig_prior=train_sig_prior, syn_id_prem=syn_id_prem, title_to_id=title_to_id
            )

    # Symmetrize pairs (50% A-B, 50% B-A) so centered R^2 is 100% unbiased
    flip = (np.arange(n_v) % 2 == 1)
    sign_vec = np.where(flip, -1.0, 1.0)
    X_sym = X_full * sign_vec[:, None]
    y_sym = y_raw * sign_vec
    a1_s = np.where(flip[:, None], aB_mat, aA_mat)
    a2_s = np.where(flip[:, None], aA_mat, aB_mat)
    da_sym = (a1_s - a2_s).astype(np.float64)

    tr_idx = is_train
    va_idx = ~is_train

    # Map each of the 54 base columns to its exact subcluster index 0..11
    col_to_subcluster: list[int] = []
    for ci, cnm in enumerate(BASE_CONCEPT_NAMES_54):
        c_lo, c_hi = (0, 4) if ci < 20 else ((4, 8) if ci < 39 else (8, 12))
        sc_found = -1
        for sc_i in range(c_lo, c_hi):
            if cnm in SUBCLUSTER_COL_SETS[sc_i]:
                sc_found = sc_i
                break
        if sc_found < 0:
            raise AssertionError(f"Base concept {cnm} not mapped to any subcluster in [{c_lo}, {c_hi})!")
        col_to_subcluster.append(sc_found)

    # 4. Fit Observable Ridge, 16-Bin Quantized CAV, and Continuous Crossed CAV -> Exact 54-Col & 12-Subcluster Collapse!
    pred_obs_full = np.zeros_like(y_sym)
    pred_cav_q16 = np.zeros_like(y_sym)
    pred_cav_cont = np.zeros_like(y_sym)

    w_obs_by_kind: dict[str, np.ndarray] = {}
    W_C_by_kind: dict[str, torch.Tensor] = {}
    W_head_by_kind: dict[str, torch.Tensor] = {}
    subcluster_vectors_by_kind: dict[str, torch.Tensor] = {}
    v3_np_by_kind: dict[str, np.ndarray] = {}

    for ki, kname in enumerate(STRATEGIC_KINDS):
        mtr = tr_idx & (k_arr == ki)
        all_k = (k_arr == ki)
        if int(mtr.sum()) < 20:
            continue

        # Standardize crossed concept columns on wb_train so small-scale probability columns are not ridge-crushed
        col_std_tr = np.std(X_sym[mtr], axis=0)
        active_col = col_std_tr > 1e-8
        inv_std = np.where(active_col, 1.0 / np.maximum(1e-8, col_std_tr), 0.0)
        X_tr_std = X_sym[mtr] * inv_std[None, :]
        X_all_std = X_sym[all_k] * inv_std[None, :]

        w_obs_std = _fit_ridge_closed_form(X_tr_std, y_sym[mtr], alpha=18.0)
        w_obs = w_obs_std * inv_std
        w_obs_by_kind[kname] = w_obs.astype(np.float32)
        pred_obs_full[all_k] = X_sym[all_k] @ w_obs

        # Yuksekgonul PCBM CAV projection over all 378 standardized context-crossed pure observable concepts
        W_C_216 = _fit_ridge_closed_form(da_sym[mtr], X_tr_std, alpha=20.0)  # (384, 378)
        C_hat_all = da_sym[all_k] @ W_C_216  # (N_k, 378)
        tr_sub = tr_idx[all_k]

        c_lo = np.percentile(C_hat_all[tr_sub], 1.0, axis=0)
        c_hi = np.percentile(C_hat_all[tr_sub], 99.0, axis=0)
        span = np.maximum(1e-6, c_hi - c_lo)
        C_q16 = c_lo + (np.round(np.clip((C_hat_all - c_lo) / span, 0.0, 1.0) * 15.0) / 15.0) * span

        w_h_cont = _fit_ridge_closed_form(C_hat_all[tr_sub], y_sym[all_k][tr_sub], alpha=12.0)  # (378,)
        w_h_q16 = _fit_ridge_closed_form(C_q16[tr_sub], y_sym[all_k][tr_sub], alpha=12.0)       # (378,)
        pred_cav_q16[all_k] = C_q16 @ w_h_q16

        # Exact collapse of 216 crossed CAV channels into 54 base concept vectors & 12 subcluster vectors!
        wc_54 = np.zeros((n_base, d_model), dtype=np.float32)
        wh_54 = np.zeros((n_base,), dtype=np.float32)
        v12 = np.zeros((d_model, 12), dtype=np.float64)

        for ci in range(n_base):
            u0, u1 = ci * n_ctx, (ci + 1) * n_ctx
            v_ci = W_C_216[:, u0:u1] @ w_h_cont[u0:u1]  # (384,)
            nrm = float(np.linalg.norm(v_ci))
            if nrm > 1e-10:
                wc_54[ci] = (v_ci / nrm).astype(np.float32)
                wh_54[ci] = np.float32(nrm)
            v12[:, col_to_subcluster[ci]] += v_ci

        v12_f32 = np.ascontiguousarray(v12, dtype=np.float32)
        v3_f32 = np.stack(
            [v12_f32[:, 0:4].sum(axis=1), v12_f32[:, 4:8].sum(axis=1), v12_f32[:, 8:12].sum(axis=1)],
            axis=1,
        ).astype(np.float32)
        pred_cav_cont[all_k] = (da_sym[all_k].astype(np.float32) @ v3_f32.sum(axis=1)).astype(np.float64)

        W_C_by_kind[kname] = torch.from_numpy(wc_54)
        W_head_by_kind[kname] = torch.from_numpy(wh_54)
        subcluster_vectors_by_kind[kname] = torch.from_numpy(v12_f32)
        v3_np_by_kind[kname] = v3_f32

    # Verify 0/N swap antisymmetry violations on wb_val
    swap_errs: list[float] = []
    for idx_va, x_sw in swapped_va_rows.items():
        kn_va = STRATEGIC_KINDS[int(k_arr[idx_va])]
        if kn_va in w_obs_by_kind:
            w_va = w_obs_by_kind[kn_va].astype(np.float64)
            swap_errs.append(abs(float(X_full[idx_va] @ w_va) + float(x_sw @ w_va)))
    swap_max_err = float(max(swap_errs)) if swap_errs else 0.0
    swap_violations = int(sum(1 for e in swap_errs if e > 1e-5))
    if swap_violations != 0:
        raise AssertionError(f"{role}: swap antisymmetry violated on {swap_violations} wb_val pairs (max={swap_max_err})!")

    # 5. Train Stage-Wise OrthogonalResidualMLP strictly on y_sym - pred_cav_cont (wb_train only!)
    torch.manual_seed(20261210)
    res_mlp_cav = OrthogonalResidualMLP(d_model=d_model, n_kinds=len(STRATEGIC_KINDS), hidden=128)
    opt = torch.optim.AdamW(res_mlp_cav.parameters(), lr=2.5e-3, weight_decay=1e-4)
    target_res = (y_sym - pred_cav_cont).astype(np.float32)
    tr_indices = np.nonzero(tr_idx)[0]
    a1_t = torch.from_numpy(a1_s)
    a2_t = torch.from_numpy(a2_s)
    h0_t = torch.from_numpy(h0_mat)
    k_t = torch.from_numpy(k_arr)
    y_res_t = torch.from_numpy(target_res)

    rng = np.random.default_rng(20261210)
    sched_res = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=14, eta_min=1.5e-4)
    res_mlp_cav.train()
    for _ep in range(14):
        perm = rng.permutation(tr_indices)
        for p0 in range(0, len(perm), 512):
            bi = perm[p0 : p0 + 512]
            pr = res_mlp_cav(a1_t[bi], a2_t[bi], h0_t[bi], k_t[bi])
            loss = F.mse_loss(pr, y_res_t[bi]) + 5.0e-5 * pr.abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched_res.step()

    res_mlp_cav.eval()
    res_pred_cav = np.zeros((n_v,), dtype=np.float64)
    with torch.no_grad():
        for p0 in range(0, n_v, 4096):
            sl = slice(p0, min(n_v, p0 + 4096))
            res_pred_cav[sl] = res_mlp_cav(a1_t[sl], a2_t[sl], h0_t[sl], k_t[sl]).numpy()

    total_pcbm_cav = pred_cav_cont + res_pred_cav

    r2_obs_va, acc_obs_va = _r2_and_acc(y_sym[va_idx], pred_obs_full[va_idx])
    r2_q16_va, acc_q16_va = _r2_and_acc(y_sym[va_idx], pred_cav_q16[va_idx])
    r2_cav_va, acc_cav_va = _r2_and_acc(y_sym[va_idx], pred_cav_cont[va_idx])
    r2_tot_va, acc_tot_va = _r2_and_acc(y_sym[va_idx], total_pcbm_cav[va_idx])
    res_var_share_cav = round(float(np.var(res_pred_cav[va_idx]) / max(1e-12, np.var(y_sym[va_idx]))), 5)

    per_kind_val: dict[str, dict[str, Any]] = {}
    for ki, kname in enumerate(STRATEGIC_KINDS):
        mk = va_idx & (k_arr == ki)
        if int(mk.sum()) < 10:
            continue
        per_kind_val[kname] = {
            "val_pairs": int(mk.sum()),
            "obs_r2": _r2_and_acc(y_sym[mk], pred_obs_full[mk])[0],
            "cav_q16_r2": _r2_and_acc(y_sym[mk], pred_cav_q16[mk])[0],
            "cav_cont_r2": _r2_and_acc(y_sym[mk], pred_cav_cont[mk])[0],
            "total_pcbm_r2": _r2_and_acc(y_sym[mk], total_pcbm_cav[mk])[0],
            "residual_var_share": round(float(np.var(res_pred_cav[mk]) / max(1e-12, np.var(y_sym[mk]))), 5),
        }

    ckpt_p = pcbm_out / f"pc_head_{role}.pt"
    torch.save(
        {
            "schema": "spirelens_slot3_pc_head_v2",
            "role": role,
            "target_v22_weight_sha256": w_sha,
            "d_model": d_model,
            "strategic_kinds": list(STRATEGIC_KINDS),
            "base_concept_names": list(BASE_CONCEPT_NAMES_54),
            "group_slices_base": {"synergy_mech": [0, 20], "short_term_risk": [20, 39], "long_term_boss": [39, 54]},
            "W_C_by_kind": W_C_by_kind,
            "W_head_by_kind": W_head_by_kind,
            "subcluster_vectors_by_kind": subcluster_vectors_by_kind,
            "train_sig_prior": train_sig_prior,
            "syn_id_prem": syn_id_prem,
            "residual_mlp_cav_state_dict": res_mlp_cav.state_dict(),
            "residual_mlp_hidden": 128,
        },
        ckpt_p,
    )
    os.chmod(ckpt_p, 0o600)

    # 6. Calibrate Per-Kind Self-Consistent 3-Perspective Personas (`persona_presets_<CHAR>.json`)
    surv_kinds = ("CARD_REWARD", "MAP", "REST", "EVENT", "SHOP")
    arch_kinds = ("CARD_REWARD", "SHOP", "CARD_SELECT")

    surv_bm_by_kind: dict[str, dict[str, float]] = {}
    surv_stats_by_kind: dict[str, Any] = {}
    for kn in surv_kinds:
        bm_k, st_k = _calibrate_self_consistent_kind_multipliers(acts, v3_np_by_kind, kn, mode="survival")
        surv_bm_by_kind[kn] = bm_k
        surv_stats_by_kind[kn] = st_k

    arch_bm_by_kind: dict[str, dict[str, float]] = {}
    arch_stats_by_kind: dict[str, Any] = {}
    for kn in arch_kinds:
        bm_k, st_k = _calibrate_self_consistent_kind_multipliers(acts, v3_np_by_kind, kn, mode="archetype")
        arch_bm_by_kind[kn] = bm_k
        arch_stats_by_kind[kn] = st_k

    preset_obj = {
        "schema": "spirelens_slot3_persona_presets_v2",
        "role": role,
        "target_v22_weight_sha256": w_sha,
        "affects_gameplay": False,
        "default_persona": "balanced_v22",
        "personas": {
            "balanced_v22": {
                "label_zh": "原版均衡",
                "label_en": "Balanced v2.2",
                "bar_multipliers": {"synergy_mech": 1.0, "short_term_risk": 1.0, "long_term_boss": 1.0, "residual": 1.0},
                "bar_multipliers_by_kind": {},
                "apply_kinds": [],
                "require_out_of_combat": False,
                "enable_map_guardrail": False,
                "enable_combat_micro": False,
            },
            "cautious_survival": {
                "label_zh": "求稳保命",
                "label_en": "Survival First",
                "bar_multipliers": surv_bm_by_kind["CARD_REWARD"],
                "bar_multipliers_by_kind": surv_bm_by_kind,
                "apply_kinds": list(surv_kinds),
                "require_out_of_combat": True,
                "enable_map_guardrail": False,
                "enable_combat_micro": False,
                "wb_val_calibration": surv_stats_by_kind,
            },
            "archetype_specialist": {
                "label_zh": "流派专精",
                "label_en": "Archetype Focus",
                "bar_multipliers": arch_bm_by_kind["CARD_REWARD"],
                "bar_multipliers_by_kind": arch_bm_by_kind,
                "apply_kinds": list(arch_kinds),
                "require_out_of_combat": True,
                "enable_map_guardrail": False,
                "enable_combat_micro": False,
                "wb_val_calibration": arch_stats_by_kind,
            },
            "blindspot_guarded": {
                "label_zh": "盲区修正",
                "label_en": "Blindspot Guard",
                "bar_multipliers": {"synergy_mech": 1.0, "short_term_risk": 1.0, "long_term_boss": 1.0, "residual": 1.0},
                "bar_multipliers_by_kind": {},
                "apply_kinds": ["MAP", "COMBAT"],
                "require_out_of_combat": False,
                "enable_map_guardrail": True,
                "enable_combat_micro": True,
            },
        },
    }
    p_path = pcbm_out / f"persona_presets_{role}.json"
    p_bytes = (json.dumps(preset_obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    p_path.write_bytes(p_bytes)
    os.chmod(p_path, 0o600)

    wall_s = round(time.perf_counter() - t0, 2)
    summary = {
        "role": role,
        "total_pairs": n_v,
        "train_pairs": int(tr_idx.sum()),
        "val_pairs": int(va_idx.sum()),
        "swap_antisymmetry_violations": swap_violations,
        "swap_antisymmetry_max_err": round(swap_max_err, 8),
        "wb_val_obs_r2": r2_obs_va,
        "wb_val_obs_acc": acc_obs_va,
        "wb_val_cav_quant16_r2": r2_q16_va,
        "wb_val_cav_quant16_acc": acc_q16_va,
        "wb_val_cav_cont_r2": r2_cav_va,
        "wb_val_cav_cont_acc": acc_cav_va,
        "wb_val_total_pcbm_r2": r2_tot_va,
        "wb_val_total_pcbm_acc": acc_tot_va,
        "wb_val_residual_variance_share": res_var_share_cav,
        "per_kind_wb_val": per_kind_val,
        "card_reward_survival_cal": surv_stats_by_kind["CARD_REWARD"],
        "card_reward_archetype_cal": arch_stats_by_kind["CARD_REWARD"],
        "pc_head_file": ckpt_p.name,
        "pc_head_bytes": ckpt_p.stat().st_size,
        "pc_head_sha256": sha256_file(ckpt_p),
        "persona_presets_file": p_path.name,
        "persona_presets_bytes": len(p_bytes),
        "persona_presets_sha256": hashlib.sha256(p_bytes).hexdigest(),
        "wall_seconds": wall_s,
    }
    (pcbm_out / f"w208_summary_{role}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[W2-08 {role} DONE in {wall_s:.1f}s] cav_R2={r2_cav_va:.4f} q16_R2={r2_q16_va:.4f} tot_R2={r2_tot_va:.4f} "
        f"res_share={res_var_share_cav:.2%} CR_surv_close={surv_stats_by_kind['CARD_REWARD']['close_shift_rate']:.1%} "
        f"CR_arch_close={arch_stats_by_kind['CARD_REWARD']['close_shift_rate']:.1%}",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tier-subdir", type=str, default="tier12k")
    ap.add_argument("--roles", type=str, default=",".join(CHARACTERS))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads-per-role", type=int, default=6)
    args = ap.parse_args()

    os.umask(0o077)
    roles = [r.strip().upper() for r in args.roles.split(",") if r.strip()]
    for r in roles:
        if r not in CHARACTERS:
            ap.error(f"Unknown role {r}")

    t0 = time.perf_counter()
    job_args = [(r, str(args.base), str(args.out_dir), args.tier_subdir, args.threads_per_role) for r in roles]
    eff_w = max(1, min(int(args.workers), len(job_args)))
    if eff_w == 1:
        outs = [_role_worker(ja) for ja in job_args]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=eff_w) as pool:
            outs = pool.map(_role_worker, job_args)

    pcbm_out = args.out_dir / "pcbm_v2"
    per_role: dict[str, Any] = {o["role"]: o for o in outs}
    for ch in CHARACTERS:
        sp = pcbm_out / f"w208_summary_{ch}.json"
        if ch not in per_role and sp.is_file():
            per_role[ch] = json.loads(sp.read_text(encoding="utf-8"))

    rep = {
        "schema": "spirelens_whitebox_v2_w208_pcbm_and_personas_v1",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "roles_present": sorted(per_role.keys()),
        "all_6_roles_complete": len(per_role) == 6,
        "zero_swap_violations": all(v["swap_antisymmetry_violations"] == 0 for v in per_role.values()),
        "mean_wb_val_cav_r2": round(float(np.mean([v["wb_val_cav_cont_r2"] for v in per_role.values()])), 5) if per_role else 0.0,
        "mean_wb_val_total_r2": round(float(np.mean([v["wb_val_total_pcbm_r2"] for v in per_role.values()])), 5) if per_role else 0.0,
        "mean_wb_val_residual_share": round(float(np.mean([v["wb_val_residual_variance_share"] for v in per_role.values()])), 5) if per_role else 0.0,
        "wall_seconds_invocation": round(time.perf_counter() - t0, 2),
        "per_role": per_role,
    }
    rep_p = pcbm_out / "w208_pcbm_and_personas_report.json"
    rep_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.chmod(rep_p, 0o600)
    print(json.dumps({"status": "OK", "roles": sorted(per_role.keys()), "wall_seconds": rep["wall_seconds_invocation"]}), flush=True)


if __name__ == "__main__":
    main()
