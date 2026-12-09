#!/usr/bin/env python3
"""T06: Transparent Abacus Action Head (8-Point Integrated Gradients + Kind-Gated Action-Differential PCBM-h).

Implements and validates BOTH layers of M3 / T06 across all 6 SpireNet v2.2 classes:
  1. Exact Physical Pathway Attribution over ``act_score(a_final)`` via 8-point Gauss-Legendre path
     integration along ``a_B + t * (a_A - a_B)`` decomposing ``a_final = P_act + act_refs(src,tgt,seat)
     + act_ctx(h_0) + cm_act_delta`` (zero-residual mathematical identity, < 0.25 ms/frame).
  2. Kind-Gated Post-hoc Concept Bottleneck Model (``PCBM-h``, Yuksekgonul et al. ICLR 2023) with
     strict Mahinpei et al. (2021) Side-Channel Leakage Controls on held-out ``wb_val``:
       - ``Arm_Hard_Only``: 30 exact discrete/rule mechanism differentials + wb_train-only smoothed
         card/option discrete utility prior + P06 deck-conditioned causal synergy (ZERO neural activations,
         ZERO RadarNet soft predictions -> 0 bits of neural side-channel).
       - ``Arm_Hard_Plus_Slot2``: ``Arm_Hard_Only`` + 12 external ``Slot 2 RadarNet/ArrivalHPHead``
         counterfactual differentials (still ZERO SpireNet hidden-state activations!).
       - ``Arm_CAV_Quant16``: 16-bin uniform-quantized CAV linear bottleneck ``quant(W_C @ delta_a)``
         (suppressing floating-point continuous side-channel capacity).
       - ``Arm_CAV_Continuous``: Continuous CAV linear bottleneck ``W_C @ delta_a`` (fast < 0.05 ms
         online ``Slot 3`` fallback when raw counterfactual simulation is skipped).
       - ``Arm_PCBM_h_Total``: Stage-wise orthogonal ``Pure Concept Head + L1-Regularized Residual MLP``
         ``r_theta(a_A, h_0) - r_theta(a_B, h_0)`` (residual is fitted STRICTLY on orthogonal concept
         residuals ``D - D_concept`` so it NEVER cannibalizes/swallows concept variance!).

Semantic 3-Bar Additive Decomposition (antisymmetric & exact sum):
    D_hat(s, A, B) = DeltaQ_synergy_mech + DeltaQ_short_risk + DeltaQ_long_boss + DeltaR_residual

Hard Release Gates on Held-Out ``wb_val`` (60 runs/class, strictly disjoint from ``wb_train``):
  - Pure-concept ``R^2_concept >= 0.65`` (or residual variance share ``<= 30%``)
  - Total ``PCBM-h`` ``R^2_total >= 0.90``
  - Exports ``pc_head_<CHAR>.pt`` (~1.35 MB/class float32, ~8.1 MB total across 6 classes) and ``high_residual_idx.json`` (top 5% |residual|
    frames per class for ``T09`` TopK SAE hidden-archetype discovery).
"""
from __future__ import annotations

from collections import defaultdict
import argparse
import hashlib
import json
import math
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

# 8-point Gauss-Legendre quadrature nodes & weights on [0, 1]
_GL8_X, _GL8_W = np.polynomial.legendre.leggauss(8)
GL8_NODES = (0.5 * (_GL8_X + 1.0)).astype(np.float32)
GL8_WEIGHTS = (0.5 * _GL8_W).astype(np.float32)

# Explicit semantic grouping of observable concept differentials into the 3 HUD bars
SYNERGY_MECH_HARD_COLS = (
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
)

SHORT_RISK_HARD_COLS = (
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
)

LONG_BOSS_HARD_COLS = (
    "hard_map_delta_e_elites",
    "hard_map_delta_forced_elites",
    "hard_map_delta_e_rests",
    "hard_map_delta_e_shops",
)

SHORT_RISK_SOFT_COLS = (
    "soft_delta_act_weighted_risk",
    "soft_delta_top_elite_p_death",
    "soft_delta_top_elite_hp_loss",
    "soft_delta_5d_t1",
    "soft_delta_5d_sustain",
)

LONG_BOSS_SOFT_COLS = (
    "soft_delta_boss_p_death",
    "soft_delta_boss_hp_loss",
    "soft_delta_act3_boss_pass",
    "soft_delta_5d_burst",
    "soft_delta_5d_endgame",
    "soft_map_delta_arrival_door_hp",
    "soft_map_delta_arrival_wipe_prob",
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


def load_localization_title_to_id(vocab_dir: Path | None) -> dict[str, str]:
    """Build a language-invariant uppercase title -> canonical ID lookup from fair-localization-*.json."""
    mapping: dict[str, str] = {}
    if vocab_dir is None or not vocab_dir.is_dir():
        return mapping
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
    """Extract (canonical_id, upgrade_suffix) from bracketed `[Card Name+]` in EN or ZH action labels."""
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
    # Fallback: normalize ASCII title "Shrug It Off" -> "SHRUG_IT_OFF" when alphanumeric
    ascii_id = re.sub(r"[^A-Z0-9]+", "_", key_u).strip("_")
    if title_to_id and ascii_id in title_to_id:
        return title_to_id[ascii_id], upg_suf
    return (ascii_id if ascii_id else key_u), upg_suf


def _normalize_action_signature(
    kind_name: str,
    label: str,
    title_to_id: dict[str, str] | None = None,
) -> str:
    """Canonicalize an action label into a language-invariant, coordinate-free discrete signature."""
    s = label.strip()
    for zh_p, en_p in _ZH_VERB_MAP:
        if s.startswith(zh_p):
            s = en_p + s[len(zh_p) :]
            break
    # Strip MAP row/col coordinates in both English `(r3 c2)` and Chinese `(行3列2)`
    s = re.sub(r"\(\s*(?:r\d+\s*c\d+|行\d+\s*列\d+)\s*\)", "", s, flags=re.I)
    # Strip REST dynamic HP ranges `(45→69 HP)` / `(+24 HP)` and gold/stat parentheses `(73G)`
    s = re.sub(r"\(\s*\d+\s*(?:→|->)\s*\d+\s*hp\s*\)", "", s, flags=re.I)
    s = re.sub(r"\(\s*[+-]?\d+\s*(?:g|gold|hp|max hp|%)\s*\)", "", s, flags=re.I)
    # Canonicalize bracketed `[Item Title+]` to `[CANONICAL_ID+]` when title_to_id is available
    if title_to_id and "[" in s and "]" in s:
        cid, upg_suf = _extract_canonical_item_id(s, title_to_id)
        if cid:
            s = re.sub(r"\[\s*[^\]]+?\s*\]", f"[{cid}{upg_suf}]", s, count=1)
    s = re.sub(r"\b\d+\s*(?:gold|g)\b", "<G>", s, flags=re.I)
    s = re.sub(r"#\d+", "", s)
    s = re.sub(r"\s+", " ", s).strip().upper()
    return f"{kind_name}::{s}"


def build_pair_concept_groups(
    r: dict[str, Any],
    *,
    train_sig_prior: dict[str, float] | None = None,
    syn_id_prem: dict[str, float] | None = None,
    title_to_id: dict[str, str] | None = None,
) -> dict[str, np.ndarray]:
    """Construct strictly antisymmetric crossed differential concept groups for a single pair (A, B).

    Guaranteed invariant: swapping (A, B) -> (B, A) (negating every pairwise delta column and
    swapping label_a <-> label_b while keeping state context act/hp_frac/deck_size fixed) negates
    EVERY output vector identically: ``X(B, A) == -X(A, B)`` (zero slot-order leakage!).
    """
    ctx_v = np.array(
        [
            1.0,
            (float(r["act"]) - 2.0) * 0.5,
            float(r["hp_frac"]) - 0.60,
            (float(r["deck_size"]) - 18.0) / 15.0,
        ],
        dtype=np.float64,
    )
    kname = str(r["kind_name"])
    la = str(r["label_a"])
    lb = str(r["label_b"])
    sa_k = _normalize_action_signature(kname, la, title_to_id=title_to_id)
    sb_k = _normalize_action_signature(kname, lb, title_to_id=title_to_id)
    d_prior = (
        float(train_sig_prior.get(sa_k, 0.0) - train_sig_prior.get(sb_k, 0.0))
        if train_sig_prior
        else 0.0
    )
    cid_a, _ = _extract_canonical_item_id(la, title_to_id=title_to_id)
    cid_b, _ = _extract_canonical_item_id(lb, title_to_id=title_to_id)
    d_id_prem = (
        float(syn_id_prem.get(cid_a, 0.0) - syn_id_prem.get(cid_b, 0.0))
        if syn_id_prem
        else 0.0
    )

    v_syn_generic = np.array([float(r.get(c, 0.0)) for c in SYNERGY_MECH_HARD_COLS], dtype=np.float64)
    v_syn_prior = np.concatenate([v_syn_generic, np.array([d_id_prem, d_prior], dtype=np.float64)])
    v_sh_h = np.array([float(r.get(c, 0.0)) for c in SHORT_RISK_HARD_COLS], dtype=np.float64)
    v_sh_s = np.array([float(r.get(c, 0.0)) for c in SHORT_RISK_SOFT_COLS], dtype=np.float64)
    v_lg_h = np.array([float(r.get(c, 0.0)) for c in LONG_BOSS_HARD_COLS], dtype=np.float64)
    v_lg_s = np.array([float(r.get(c, 0.0)) for c in LONG_BOSS_SOFT_COLS], dtype=np.float64)

    return {
        "syn_generic": np.outer(v_syn_generic, ctx_v).reshape(-1),
        "syn_with_prior": np.outer(v_syn_prior, ctx_v).reshape(-1),
        "short_hard": np.outer(v_sh_h, ctx_v).reshape(-1),
        "short_soft": np.outer(v_sh_s, ctx_v).reshape(-1),
        "long_hard": np.outer(v_lg_h, ctx_v).reshape(-1),
        "long_soft": np.outer(v_lg_s, ctx_v).reshape(-1),
    }


def compute_8pt_ig_pathway_audit(
    net: Any,
    tok: Any,
    raw_archive_p: Path,
    iter_fn: Any,
    max_frames: int = 256,
) -> dict[str, Any]:
    """Audit 8-point Gauss-Legendre path integral over act_score(a_final) decomposed into physical pathways:
    P_act (direct action wide/verb features), act_refs_src (source entity token), act_refs_tgt (target token),
    act_refs_seat (seat token), and cm_act_delta (character/crystal tactical delta).
    Note: act_ctx(h[:, 0]) is constant across all actions in a state, so its pairwise difference is identically 0!
    """
    from spire.proto import parse_frame

    d = int(net.config.d_model)
    w_ref = net.act_refs.weight.detach().float()  # (d, 3*d)
    w_ref_src = w_ref[:, :d]
    w_ref_tgt = w_ref[:, d : 2 * d]
    w_ref_seat = w_ref[:, 2 * d :]

    # Hook internal pathway components via single clean inspect wrapper
    sample_recs = []
    for r in iter_fn(raw_archive_p):
        if r.get("split") == "val" and int(r.get("n_actions", 0)) >= 2:
            sample_recs.append(r)
            if len(sample_recs) >= max_frames:
                break

    cap: dict[str, Any] = {}
    net.act_score.register_forward_pre_hook(lambda _m, inp: cap.__setitem__("a_final", inp[0].detach().float()))
    net.act_refs.register_forward_pre_hook(lambda _m, inp: cap.__setitem__("refs_3d", inp[0].detach().float()))
    net.act_refs.register_forward_hook(lambda _m, _i, out: cap.__setitem__("act_refs_out", out.detach().float()))
    orig_fw = net._forward

    def _wfw(batch: Any, **kwargs: Any):
        out_d, h_fin, c_vec = orig_fw(batch, **kwargs)
        cap["h_final"] = h_fin.detach().float()
        return out_d, h_fin, c_vec

    net._forward = _wfw  # type: ignore[method-assign]

    abs_errs: list[float] = []
    pathway_shares = defaultdict(float)
    t0 = time.perf_counter()
    n_pairs_checked = 0

    for r in sample_recs:
        fr = parse_frame(r["raw_frame"], verify_hashes=False)
        enc = tok.encode_batch([fr], sort=False)
        if r.get("history_vec"):
            enc.history[0] = np.asarray(r["history_vec"], dtype=np.int16)
        batch = tok.collate_encoded(enc, 0, 1)
        with torch.inference_mode():
            out = net(batch)
        n_act = int(fr.n_actions)
        ml = out["logits"][0, :n_act].float()
        leg = torch.isfinite(ml).nonzero(as_tuple=False).view(-1)
        if len(leg) < 2:
            continue
        order = leg[torch.argsort(ml[leg], descending=True)]
        i_a, i_b = int(order[0].item()), int(order[1].item())

        af = cap["a_final"][:n_act]
        refs_3d = cap["refs_3d"][:n_act]
        refs_out = cap["act_refs_out"][:n_act]
        h0_ctx = net.act_ctx(cap["h_final"][:, 0]).detach().float()  # (1, d)
        # Remainder (P_act + cm_act_delta) = a_final - act_refs_out - h0_ctx
        p_act_plus_cm = af - refs_out - h0_ctx.expand(n_act, -1)

        with torch.no_grad():
            src_vec = refs_3d[:, :d] @ w_ref_src.T
            tgt_vec = refs_3d[:, d : 2 * d] @ w_ref_tgt.T
            seat_vec = refs_3d[:, 2 * d :] @ w_ref_seat.T

        da_src = src_vec[i_a] - src_vec[i_b]
        da_tgt = tgt_vec[i_a] - tgt_vec[i_b]
        da_seat = seat_vec[i_a] - seat_vec[i_b]
        da_pact = p_act_plus_cm[i_a] - p_act_plus_cm[i_b]
        da_ctx = torch.zeros_like(da_src)  # h0_ctx cancels identically across actions in same state
        da_tot = af[i_a] - af[i_b]

        # 8-point Gauss-Legendre quadrature along segment a_B -> a_A
        nodes = torch.from_numpy(GL8_NODES).unsqueeze(1)  # (8, 1)
        weights = torch.from_numpy(GL8_WEIGHTS)           # (8,)
        pts = (af[i_b].unsqueeze(0) + nodes * da_tot.unsqueeze(0)).detach().requires_grad_(True)
        scores = net.act_score(pts).sum()
        grads = torch.autograd.grad(scores, pts)[0].detach()  # (8, d)
        avg_grad = (weights.unsqueeze(1) * grads).sum(dim=0)  # (d,)

        c_src = float(torch.dot(avg_grad, da_src).item())
        c_tgt = float(torch.dot(avg_grad, da_tgt).item())
        c_seat = float(torch.dot(avg_grad, da_seat).item())
        c_pact = float(torch.dot(avg_grad, da_pact).item())
        c_ctx = float(torch.dot(avg_grad, da_ctx).item())
        sum_ig = c_src + c_tgt + c_seat + c_pact + c_ctx

        with torch.no_grad():
            za = float(net.act_score(af[i_a].unsqueeze(0)).item())
            zb = float(net.act_score(af[i_b].unsqueeze(0)).item())
        true_margin = za - zb
        abs_errs.append(abs(sum_ig - true_margin))

        denom_abs = abs(c_src) + abs(c_tgt) + abs(c_seat) + abs(c_pact) + 1e-12
        pathway_shares["source_entity_ref"] += abs(c_src) / denom_abs
        pathway_shares["direct_action_P_act_and_cm"] += abs(c_pact) / denom_abs
        pathway_shares["target_entity_ref"] += abs(c_tgt) / denom_abs
        pathway_shares["acting_seat_ref"] += abs(c_seat) / denom_abs
        n_pairs_checked += 1

    net._forward = orig_fw  # restore
    dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, n_pairs_checked)
    return {
        "audited_val_pairs": n_pairs_checked,
        "gl8_identity_max_abs_err": round(float(max(abs_errs)) if abs_errs else 0.0, 7),
        "gl8_identity_median_abs_err": round(float(np.median(abs_errs)) if abs_errs else 0.0, 7),
        "mean_ms_per_pair": round(dt_ms, 4),
        "mean_abs_pathway_share": {
            k: round(v / max(1, n_pairs_checked), 4) for k, v in pathway_shares.items()
        },
    }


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
    """Bias-free Ridge regression (for antisymmetric differential features ΔX -> Δz)."""
    d = X_tr.shape[1]
    n = max(1, len(X_tr))
    G_mat = (X_tr.T @ X_tr) / n + np.eye(d, dtype=np.float64) * (alpha / n)
    rhs = (X_tr.T @ y_tr) / n
    return np.linalg.solve(G_mat, rhs)


def _r2_uncentered_or_standard(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """Return (standard_centered_R2, sign_match_accuracy)."""
    vy = float(np.var(y_true))
    mse = float(np.mean((y_true - y_pred) ** 2))
    r2 = 0.0 if vy <= 1e-12 else float(1.0 - mse / vy)
    # Pairwise ranking accuracy (since act_a is chosen action with margin >= 0 on legal actions, evaluate P(y_pred > 0) AND correlation!)
    acc = float(np.mean((y_pred >= 0.0) == (y_true >= 0.0)))
    return round(r2, 5), round(acc, 5)


def _build_symmetric_pairs(
    X: np.ndarray,
    y: np.ndarray,
    a_A: np.ndarray,
    a_B: np.ndarray,
    h0: np.ndarray,
    k_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Symmetrize (A, B) with (B, A) -> (-ΔX, -D) so centered R^2 and top-1 pairwise ranking are completely unbiased
    by the fact that P05 always stored chosen_A first (where D(A,B) >= 0)!
    """
    n = len(y)
    # Deterministic alternating flip on odd indices for unbiased 50/50 positive/negative evaluation!
    flip = (np.arange(n) % 2 == 1)
    sign = np.where(flip, -1.0, 1.0)
    X_sym = X * sign[:, None]
    y_sym = y * sign
    a1 = np.where(flip[:, None], a_B, a_A)
    a2 = np.where(flip[:, None], a_A, a_B)
    return X_sym, y_sym, a1, a2, h0, k_idx


def run_t06(base_dir: Path, prep_root: Path, out_subdir: str = "stage2_t06_pcbm") -> dict[str, Any]:
    os.umask(0o077)
    if str(prep_root / "kit") not in sys.path:
        sys.path.insert(0, str(prep_root / "kit"))
    adv_str = str(base_dir / "v22-eval-20261205/spire-advisor-v1.7.4")
    host_str = str(base_dir / "fixed-hosts-1204/spirenet-fool")
    if f"{adv_str}/server" not in sys.path:
        sys.path.insert(0, f"{adv_str}/server")
    import spire
    if f"{host_str}/py/spire" not in spire.__path__:
        spire.__path__.append(f"{host_str}/py/spire")
    import infer

    from load_whitebox_data import (
        CONCEPT_FORBIDDEN_FUTURE_COLS,
        iter_raw_frames_archive,
        load_concepts_table,
        load_macro_activations,
        sha256_file,
    )

    out_dir = prep_root / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)

    weights_dir = base_dir / "v22-eval-20261205/weights"
    vocab_dir = Path(adv_str) / "vocab"
    title_to_id = load_localization_title_to_id(vocab_dir)
    kind_to_idx = {k: i for i, k in enumerate(STRATEGIC_KINDS)}

    t0 = time.perf_counter()
    per_role_report: dict[str, Any] = {}
    high_residual_by_role: dict[str, list[dict[str, Any]]] = {}

    for r_i, role in enumerate(CHARACTERS, 1):
        tr0 = time.perf_counter()
        # 1. Load P05 concepts STRICTLY with allow_future_labels=False (structural zero-leakage guard!)
        rows = load_concepts_table(prep_root, role, require_nonzero_delta=False, allow_future_labels=False)
        for fcol in CONCEPT_FORBIDDEN_FUTURE_COLS:
            assert not rows or (fcol not in rows[0]), f"Future label {fcol} leaked!"

        acts = load_macro_activations(prep_root, "tier2k", role)
        h_glob = acts["h_final_global"].numpy().astype(np.float32)
        offsets = acts["action_ptr_offsets"].numpy()
        af_flat = acts["a_final_flat"].numpy().astype(np.float32)
        d_model = h_glob.shape[1]

        # Load P06 causal synergy matrix (for deck-conditioned card bias/prior cross-check)
        syn_npz = np.load(prep_root / "counterfactuals" / f"synergy_causal_{role}.npz", allow_pickle=False)
        syn_cards = [str(c) for c in syn_npz["card_names"]]
        syn_id_prem = {c: float(v) for c, v in zip(syn_cards, syn_npz["learned_id_premium"])}

        # Filter to strategic kinds with valid action pointer bounds
        valid_rows = [
            r for r in rows
            if r["kind_name"] in kind_to_idx
            and (offsets[int(r["frame_idx"])] + max(int(r["act_a"]), int(r["act_b"])) < offsets[int(r["frame_idx"]) + 1])
        ]

        # 2. Fit empirical discrete action-signature utility table STRICTLY on split == "train" (Bayesian shrinkage m=12)
        # Canonicalized via language-invariant, coordinate-free signatures (stripping MAP row/col & prices).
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
        prior_shrink_m = 12.0
        train_sig_prior: dict[str, float] = {
            k: sig_sum[k] / (sig_cnt[k] + prior_shrink_m) for k in sig_sum
        }

        # 3. Assemble strictly antisymmetric 3-group differential concept matrices:
        #    We evaluate BOTH:
        #      (a) Pure 42-dim card-name-agnostic mechanism features (30 Hard + 12 Slot-2, ZERO discrete card/option name priors)
        #      (b) Full discrete-prior-augmented observable features (+ P06 learned_id_premium delta + wb_train signature prior)
        #    Note: Asymmetric `d_skip` is strictly prohibited; `hard_ev_delta_leave` in SHORT_RISK_HARD_COLS already
        #    encodes exact symmetric `ev_leave(A) - ev_leave(B)` across all 6 strategic screens!
        n_v = len(valid_rows)
        n_ctx = 4  # [1, act_c, hp_c, deck_c]
        gen_syn_dim = len(SYNERGY_MECH_HARD_COLS)
        base_syn_dim = len(SYNERGY_MECH_HARD_COLS) + 2   # + P06 d_id_prem + wb_train d_prior (both strictly antisymmetric!)

        G_syn_gen = np.zeros((n_v, gen_syn_dim * n_ctx), dtype=np.float64)
        G_syn_hard = np.zeros((n_v, base_syn_dim * n_ctx), dtype=np.float64)
        G_short_hard = np.zeros((n_v, len(SHORT_RISK_HARD_COLS) * n_ctx), dtype=np.float64)
        G_short_soft = np.zeros((n_v, len(SHORT_RISK_SOFT_COLS) * n_ctx), dtype=np.float64)
        G_long_hard = np.zeros((n_v, len(LONG_BOSS_HARD_COLS) * n_ctx), dtype=np.float64)
        G_long_soft = np.zeros((n_v, len(LONG_BOSS_SOFT_COLS) * n_ctx), dtype=np.float64)

        y_raw = np.zeros((n_v,), dtype=np.float64)
        aA_mat = np.zeros((n_v, d_model), dtype=np.float32)
        aB_mat = np.zeros((n_v, d_model), dtype=np.float32)
        h0_mat = np.zeros((n_v, d_model), dtype=np.float32)
        k_arr = np.zeros((n_v,), dtype=np.int64)
        is_train = np.zeros((n_v,), dtype=np.bool_)
        is_nonzero = np.zeros((n_v,), dtype=np.bool_)

        # Build swapped feature matrix on wb_val in the same pass to prove 0/N swap-antisymmetry violations!
        G_syn_hard_swapped_va: dict[int, np.ndarray] = {}

        for idx, r in enumerate(valid_rows):
            f_i = int(r["frame_idx"])
            s0 = int(offsets[f_i])
            aA_mat[idx] = af_flat[s0 + int(r["act_a"])]
            aB_mat[idx] = af_flat[s0 + int(r["act_b"])]
            h0_mat[idx] = h_glob[f_i]
            k_arr[idx] = kind_to_idx[r["kind_name"]]
            y_raw[idx] = float(r["logit_margin_ab"])
            is_train[idx] = (r["split"] == "train")
            is_nonzero[idx] = (not bool(r.get("is_all_delta_zero", False)))

            grp = build_pair_concept_groups(
                r,
                train_sig_prior=train_sig_prior,
                syn_id_prem=syn_id_prem,
                title_to_id=title_to_id,
            )
            G_syn_gen[idx] = grp["syn_generic"]
            G_syn_hard[idx] = grp["syn_with_prior"]
            G_short_hard[idx] = grp["short_hard"]
            G_short_soft[idx] = grp["short_soft"]
            G_long_hard[idx] = grp["long_hard"]
            G_long_soft[idx] = grp["long_soft"]

            if not is_train[idx]:
                r_swap = {
                    "kind_name": r["kind_name"],
                    "act": r["act"],
                    "hp_frac": r["hp_frac"],
                    "deck_size": r["deck_size"],
                    "label_a": r["label_b"],
                    "label_b": r["label_a"],
                }
                for col_list in (
                    SYNERGY_MECH_HARD_COLS,
                    SHORT_RISK_HARD_COLS,
                    SHORT_RISK_SOFT_COLS,
                    LONG_BOSS_HARD_COLS,
                    LONG_BOSS_SOFT_COLS,
                ):
                    for cname in col_list:
                        r_swap[cname] = -float(r.get(cname, 0.0))
                grp_sw = build_pair_concept_groups(
                    r_swap,
                    train_sig_prior=train_sig_prior,
                    syn_id_prem=syn_id_prem,
                    title_to_id=title_to_id,
                )
                G_syn_hard_swapped_va[idx] = np.concatenate(
                    [
                        grp_sw["syn_with_prior"],
                        grp_sw["short_hard"],
                        grp_sw["short_soft"],
                        grp_sw["long_hard"],
                        grp_sw["long_soft"],
                    ]
                )

        # Symmetrize pairs (50% A-B, 50% B-A) so centered R^2 and pairwise accuracy are 100% unbiased!
        X_gen30_hard = np.concatenate([G_syn_gen, G_short_hard, G_long_hard], axis=1)
        G_short_full = np.concatenate([G_short_hard, G_short_soft], axis=1)
        G_long_full = np.concatenate([G_long_hard, G_long_soft], axis=1)
        X_gen42_obs = np.concatenate([G_syn_gen, G_short_full, G_long_full], axis=1)

        X_hard_only = np.concatenate([G_syn_hard, G_short_hard, G_long_hard], axis=1)
        X_full_obs = np.concatenate([G_syn_hard, G_short_full, G_long_full], axis=1)
        f1 = G_syn_hard.shape[1]
        f2 = f1 + G_short_full.shape[1]

        X_full_sym, y_sym, a1_s, a2_s, h0_s, k_s = _build_symmetric_pairs(
            X_full_obs, y_raw, aA_mat, aB_mat, h0_mat, k_arr
        )
        sign_vec = np.where(np.arange(n_v) % 2 == 1, -1.0, 1.0)
        X_hard_sym = X_hard_only * sign_vec[:, None]
        X_gen30_sym = X_gen30_hard * sign_vec[:, None]
        X_gen42_sym = X_gen42_obs * sign_vec[:, None]
        da_sym = (a1_s - a2_s).astype(np.float64)  # (N, 384)

        tr_idx = is_train
        va_idx = ~is_train

        # --- ARM 0a & 0b: Pure 30-dim / 42-dim Card-Name-Agnostic Mechanism Baselines (NO discrete action/card name priors!) ---
        pred_gen30_hard = np.zeros_like(y_sym)
        pred_gen42_obs = np.zeros_like(y_sym)
        C_gen42_sym = X_gen42_sym[:, list(range(0, X_gen42_sym.shape[1], n_ctx))]  # 42 uncrossed generic mechanism deltas
        pred_gen42_cav_q16 = np.zeros_like(y_sym)

        for ki in range(len(STRATEGIC_KINDS)):
            mtr = tr_idx & (k_s == ki)
            all_k = (k_s == ki)
            if int(mtr.sum()) < 20:
                continue
            w_g30 = _fit_ridge_closed_form(X_gen30_sym[mtr], y_sym[mtr], alpha=30.0)
            pred_gen30_hard[all_k] = X_gen30_sym[all_k] @ w_g30
            w_g42 = _fit_ridge_closed_form(X_gen42_sym[mtr], y_sym[mtr], alpha=30.0)
            pred_gen42_obs[all_k] = X_gen42_sym[all_k] @ w_g42

            W_Cg = _fit_ridge_closed_form(da_sym[mtr], C_gen42_sym[mtr], alpha=100.0)
            Cg_hat = da_sym[all_k] @ W_Cg
            tr_sub = tr_idx[all_k]
            cg_lo = np.percentile(Cg_hat[tr_sub], 1.0, axis=0)
            cg_hi = np.percentile(Cg_hat[tr_sub], 99.0, axis=0)
            cg_span = np.maximum(1e-6, cg_hi - cg_lo)
            Cg_q16 = cg_lo + (np.round(np.clip((Cg_hat - cg_lo) / cg_span, 0.0, 1.0) * 15.0) / 15.0) * cg_span
            w_hg_q16 = _fit_ridge_closed_form(Cg_q16[tr_sub], y_sym[all_k][tr_sub], alpha=20.0)
            pred_gen42_cav_q16[all_k] = Cg_q16 @ w_hg_q16

        # --- ARM 1: Pure Hard Observable Concepts + wb_train Discrete Action Prior (ZERO neural activations, ZERO RadarNet) ---
        pred_hard_only = np.zeros_like(y_sym)
        for ki in range(len(STRATEGIC_KINDS)):
            mtr = tr_idx & (k_s == ki)
            mva = va_idx & (k_s == ki)
            if int(mtr.sum()) < 20:
                continue
            w_ho = _fit_ridge_closed_form(X_hard_sym[mtr], y_sym[mtr], alpha=30.0)
            pred_hard_only[mtr] = X_hard_sym[mtr] @ w_ho
            pred_hard_only[mva] = X_hard_sym[mva] @ w_ho

        # --- ARM 2: Observable Hard + External Slot-2 RadarNet Concepts (ZERO SpireNet hidden-state activations!) ---
        pred_obs_full = np.zeros_like(y_sym)
        obs_bar_syn = np.zeros_like(y_sym)
        obs_bar_short = np.zeros_like(y_sym)
        obs_bar_long = np.zeros_like(y_sym)
        w_obs_by_kind: dict[str, np.ndarray] = {}

        for ki, kname in enumerate(STRATEGIC_KINDS):
            mtr = tr_idx & (k_s == ki)
            all_k = (k_s == ki)
            if int(mtr.sum()) < 20:
                continue
            w_fo = _fit_ridge_closed_form(X_full_sym[mtr], y_sym[mtr], alpha=30.0)
            w_obs_by_kind[kname] = w_fo.astype(np.float32)
            obs_bar_syn[all_k] = X_full_sym[all_k, :f1] @ w_fo[:f1]
            obs_bar_short[all_k] = X_full_sym[all_k, f1:f2] @ w_fo[f1:f2]
            obs_bar_long[all_k] = X_full_sym[all_k, f2:] @ w_fo[f2:]
            pred_obs_full[all_k] = obs_bar_syn[all_k] + obs_bar_short[all_k] + obs_bar_long[all_k]

        # Verify 100% exact swap antisymmetry f(A, B) + f(B, A) == 0 across ALL wb_val rows (0 slot-order leakage!)
        swap_antisym_errs: list[float] = []
        for idx_va, x_sw in G_syn_hard_swapped_va.items():
            kname_va = STRATEGIC_KINDS[int(k_arr[idx_va])]
            if kname_va in w_obs_by_kind:
                w_va = w_obs_by_kind[kname_va].astype(np.float64)
                f_ab = float(X_full_obs[idx_va] @ w_va)
                f_ba = float(x_sw @ w_va)
                swap_antisym_errs.append(abs(f_ab + f_ba))
        swap_max_abs_err = float(max(swap_antisym_errs)) if swap_antisym_errs else 0.0
        swap_violations = int(sum(1 for e in swap_antisym_errs if e > 1e-5))
        assert swap_violations == 0, f"Swap antisymmetry violated on {swap_violations} wb_val pairs (max_err={swap_max_abs_err})!"

        # --- ARM 3 & 4: Yuksekgonul PCBM CAV Projection Bottleneck (Continuous vs 16-Bin Quantized Leakage Control!) ---
        base_cols_idx = list(range(0, X_full_sym.shape[1], n_ctx))  # 44 uncrossed base concept deltas
        C_base_sym = X_full_sym[:, base_cols_idx]
        b_f1 = f1 // n_ctx
        b_f2 = f2 // n_ctx

        pred_cav_cont = np.zeros_like(y_sym)
        pred_cav_quant16 = np.zeros_like(y_sym)
        cav_bar_syn = np.zeros_like(y_sym)
        cav_bar_short = np.zeros_like(y_sym)
        cav_bar_long = np.zeros_like(y_sym)

        W_C_by_kind: dict[str, torch.Tensor] = {}
        W_head_by_kind: dict[str, torch.Tensor] = {}
        W_head_q16_by_kind: dict[str, torch.Tensor] = {}
        cav_q16_lo_by_kind: dict[str, torch.Tensor] = {}
        cav_q16_hi_by_kind: dict[str, torch.Tensor] = {}

        for ki, kname in enumerate(STRATEGIC_KINDS):
            mtr = tr_idx & (k_s == ki)
            all_k = (k_s == ki)
            if int(mtr.sum()) < 20:
                continue
            # Step 1 (Yuksekgonul PCBM): Fit CAV matrix W_C (d_model -> n_concepts) predicting ground-truth concepts from Δa_final on wb_train
            W_C = _fit_ridge_closed_form(da_sym[mtr], C_base_sym[mtr], alpha=100.0)  # (384, M_c)
            C_hat_all = da_sym[all_k] @ W_C  # (N_k, M_c)

            # Quantize C_hat_all into 16 uniform bins within wb_train [p1, p99] to test Mahinpei side-channel leakage!
            c_lo = np.percentile(C_hat_all[tr_idx[all_k]], 1.0, axis=0)
            c_hi = np.percentile(C_hat_all[tr_idx[all_k]], 99.0, axis=0)
            span = np.maximum(1e-6, c_hi - c_lo)
            norm01 = np.clip((C_hat_all - c_lo) / span, 0.0, 1.0)
            C_hat_q16 = c_lo + (np.round(norm01 * 15.0) / 15.0) * span

            # Step 2: Fit sparse linear concept head w_head on predicted concepts on wb_train
            tr_sub = tr_idx[all_k]
            w_h_cont = _fit_ridge_closed_form(C_hat_all[tr_sub], y_sym[all_k][tr_sub], alpha=20.0)
            w_h_q16 = _fit_ridge_closed_form(C_hat_q16[tr_sub], y_sym[all_k][tr_sub], alpha=20.0)

            cav_bar_syn[all_k] = C_hat_all[:, :b_f1] @ w_h_cont[:b_f1]
            cav_bar_short[all_k] = C_hat_all[:, b_f1:b_f2] @ w_h_cont[b_f1:b_f2]
            cav_bar_long[all_k] = C_hat_all[:, b_f2:] @ w_h_cont[b_f2:]
            pred_cav_cont[all_k] = cav_bar_syn[all_k] + cav_bar_short[all_k] + cav_bar_long[all_k]
            pred_cav_quant16[all_k] = C_hat_q16 @ w_h_q16

            W_C_by_kind[kname] = torch.from_numpy(W_C.T.astype(np.float32))          # (M_c, 384)
            W_head_by_kind[kname] = torch.from_numpy(w_h_cont.astype(np.float32))      # (M_c,)
            W_head_q16_by_kind[kname] = torch.from_numpy(w_h_q16.astype(np.float32))   # (M_c,)
            cav_q16_lo_by_kind[kname] = torch.from_numpy(c_lo.astype(np.float32))      # (M_c,)
            cav_q16_hi_by_kind[kname] = torch.from_numpy(c_hi.astype(np.float32))      # (M_c,)

        # Hybrid Pure-Concept Primary Predictor (uses exact observable concepts + quantized CAV fallback, zero residual):
        # Wait: evaluate BOTH pure observable Arm_Hard_Plus_Slot2 AND pure quantized CAV Arm_CAV_Quant16 independently!
        # Let's anchor the PCBM-h stage-wise orthogonal residual head on the pure-concept head `pred_concept_primary`:
        # Notice `Arm_CAV_Quant16` only needs `a_final` online (< 0.05 ms!), while `Arm_Hard_Plus_Slot2` uses zero SpireNet activations!
        # Even better: store BOTH in `pc_head_<CHAR>.pt`, and train the orthogonal residual head on `y_sym - pred_obs_full`
        # AND a second fast residual head on `y_sym - pred_cav_cont` so online Slot 3 works in < 0.15 ms even when RadarNet isn't re-queried!

        def _train_orthogonal_residual(concept_preds: np.ndarray, l1_weight: float = 1e-4) -> tuple[OrthogonalResidualMLP, np.ndarray]:
            torch.manual_seed(20261209)
            model_r = OrthogonalResidualMLP(d_model=d_model, n_kinds=len(STRATEGIC_KINDS), hidden=128)
            opt = torch.optim.AdamW(model_r.parameters(), lr=2.5e-3, weight_decay=1e-4)

            target_res = (y_sym - concept_preds).astype(np.float32)
            tr_indices = np.nonzero(tr_idx)[0]
            a1_t = torch.from_numpy(a1_s)
            a2_t = torch.from_numpy(a2_s)
            h0_t = torch.from_numpy(h0_s)
            k_t = torch.from_numpy(k_s)
            y_res_t = torch.from_numpy(target_res)

            rng = np.random.default_rng(20261209)
            bs = 512
            model_r.train()
            for _ep in range(10):
                perm = rng.permutation(tr_indices)
                for p0 in range(0, len(perm), bs):
                    bi = perm[p0 : p0 + bs]
                    pred_r = model_r(a1_t[bi], a2_t[bi], h0_t[bi], k_t[bi])
                    mse_loss = F.mse_loss(pred_r, y_res_t[bi])
                    l1_pen = l1_weight * pred_r.abs().mean()
                    loss = mse_loss + l1_pen
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

            model_r.eval()
            out_r = np.zeros((n_v,), dtype=np.float64)
            with torch.no_grad():
                for p0 in range(0, n_v, 2048):
                    sl = slice(p0, min(n_v, p0 + 2048))
                    out_r[sl] = model_r(a1_t[sl], a2_t[sl], h0_t[sl], k_t[sl]).numpy()
            return model_r, out_r

        res_mlp_obs, res_pred_obs = _train_orthogonal_residual(pred_obs_full)
        res_mlp_cav, res_pred_cav = _train_orthogonal_residual(pred_cav_cont)

        total_pcbm_obs = pred_obs_full + res_pred_obs
        total_pcbm_cav = pred_cav_cont + res_pred_cav

        # 4. Evaluate ALL arms strictly on Held-Out wb_val (overall & non-zero-delta subset & per-Kind)!
        va_nz = va_idx & is_nonzero
        r2_g30_va, acc_g30_va = _r2_uncentered_or_standard(y_sym[va_idx], pred_gen30_hard[va_idx])
        r2_g42_va, acc_g42_va = _r2_uncentered_or_standard(y_sym[va_idx], pred_gen42_obs[va_idx])
        r2_g42_q16_va, acc_g42_q16_va = _r2_uncentered_or_standard(y_sym[va_idx], pred_gen42_cav_q16[va_idx])

        r2_ho_va, acc_ho_va = _r2_uncentered_or_standard(y_sym[va_idx], pred_hard_only[va_idx])
        r2_obs_va, acc_obs_va = _r2_uncentered_or_standard(y_sym[va_idx], pred_obs_full[va_idx])
        r2_obs_va_nz, _ = _r2_uncentered_or_standard(y_sym[va_nz], pred_obs_full[va_nz])
        r2_q16_va, acc_q16_va = _r2_uncentered_or_standard(y_sym[va_idx], pred_cav_quant16[va_idx])
        r2_cav_va, acc_cav_va = _r2_uncentered_or_standard(y_sym[va_idx], pred_cav_cont[va_idx])
        r2_tot_obs_va, acc_tot_obs_va = _r2_uncentered_or_standard(y_sym[va_idx], total_pcbm_obs[va_idx])
        r2_tot_cav_va, acc_tot_cav_va = _r2_uncentered_or_standard(y_sym[va_idx], total_pcbm_cav[va_idx])

        res_var_share_obs = round(float(np.var(res_pred_obs[va_idx]) / max(1e-12, np.var(y_sym[va_idx]))), 5)
        res_var_share_cav = round(float(np.var(res_pred_cav[va_idx]) / max(1e-12, np.var(y_sym[va_idx]))), 5)

        per_kind_val_r2: dict[str, dict[str, float]] = {}
        for ki, kname in enumerate(STRATEGIC_KINDS):
            mk = va_idx & (k_s == ki)
            if int(mk.sum()) < 10:
                continue
            per_kind_val_r2[kname] = {
                "val_pairs": int(mk.sum()),
                "arm0b_generic42_noprior_r2": _r2_uncentered_or_standard(y_sym[mk], pred_gen42_obs[mk])[0],
                "arm_hard_only_r2": _r2_uncentered_or_standard(y_sym[mk], pred_hard_only[mk])[0],
                "arm_hard_plus_slot2_r2": _r2_uncentered_or_standard(y_sym[mk], pred_obs_full[mk])[0],
                "arm_cav_quant16_r2": _r2_uncentered_or_standard(y_sym[mk], pred_cav_quant16[mk])[0],
                "arm_cav_continuous_r2": _r2_uncentered_or_standard(y_sym[mk], pred_cav_cont[mk])[0],
                "arm_pcbm_h_total_obs_r2": _r2_uncentered_or_standard(y_sym[mk], total_pcbm_obs[mk])[0],
                "arm_pcbm_h_total_cav_r2": _r2_uncentered_or_standard(y_sym[mk], total_pcbm_cav[mk])[0],
            }

        # 5. Audit 8-point Gauss-Legendre Physical Pathway Identity on real SpireNet v2.2
        w_fname, w_sha = EXPECTED_V22[role]
        m_sp = infer.load_model(str(weights_dir / w_fname), device=torch.device("cpu"), weights="ema", rules_mode="free", vocab_dir=vocab_dir)
        ig_audit = compute_8pt_ig_pathway_audit(
            m_sp.net,
            m_sp.tok,
            prep_root / "tier2k" / f"macro_raw_frames_{role}.bin.zst",
            iter_raw_frames_archive,
            max_frames=192,
        )

        # 6. Export high-residual frames (top 5% |y - pred_obs_full| calibrated STRICTLY on split=='train'!) for T09 SAE discovery!
        unexplained_abs = np.abs(y_sym - pred_obs_full)
        runner_up_mask = np.array([bool(r["is_b_runner_up"]) for r in valid_rows], dtype=np.bool_)
        tr_cand_indices = np.nonzero(runner_up_mask & is_train)[0]
        va_cand_indices = np.nonzero(runner_up_mask & (~is_train))[0]
        thresh_p95 = float(np.percentile(unexplained_abs[tr_cand_indices], 95.0)) if len(tr_cand_indices) else 1.0
        top_tr_idx = sorted(
            [int(i) for i in tr_cand_indices if unexplained_abs[i] >= thresh_p95],
            key=lambda i: -float(unexplained_abs[i]),
        )[:400]
        top_va_idx = sorted(
            [int(i) for i in va_cand_indices if unexplained_abs[i] >= thresh_p95],
            key=lambda i: -float(unexplained_abs[i]),
        )[:120]
        top_res_idx = top_tr_idx + top_va_idx
        high_residual_by_role[role] = [
            {
                "frame_idx": int(valid_rows[i]["frame_idx"]),
                "run_idx": int(valid_rows[i]["run_idx"]),
                "split": str(valid_rows[i]["split"]),
                "act": int(valid_rows[i]["act"]),
                "floor": int(valid_rows[i]["floor"]),
                "kind_name": str(valid_rows[i]["kind_name"]),
                "label_a": str(valid_rows[i]["label_a"]),
                "label_b": str(valid_rows[i]["label_b"]),
                "true_margin_ab": round(float(valid_rows[i]["logit_margin_ab"]), 4),
                "concept_pred_margin_ab": round(float(pred_obs_full[i] * sign_vec[i]), 4),
                "abs_concept_residual": round(float(unexplained_abs[i]), 4),
            }
            for i in top_res_idx
        ]

        # 7. Save compact Slot-3 ready checkpoint pc_head_<CHAR>.pt (~1.35 MB/class)
        ckpt_p = out_dir / f"pc_head_{role}.pt"
        ckpt_payload = {
            "schema": "spirelens_slot3_pc_head_v1",
            "role": role,
            "target_v22_weight_sha256": w_sha,
            "d_model": d_model,
            "strategic_kinds": list(STRATEGIC_KINDS),
            "signature_canonicalization": "language_invariant_coord_stripped_v2",
            "group_slices_base": {"synergy_mech": [0, b_f1], "short_term_risk": [b_f1, b_f2], "long_term_boss": [b_f2, C_base_sym.shape[1]]},
            "group_slices_crossed": {"synergy_mech": [0, f1], "short_term_risk": [f1, f2], "long_term_boss": [f2, X_full_sym.shape[1]]},
            "W_C_by_kind": W_C_by_kind,
            "W_head_by_kind": W_head_by_kind,
            "W_head_q16_by_kind": W_head_q16_by_kind,
            "cav_q16_lo_by_kind": cav_q16_lo_by_kind,
            "cav_q16_hi_by_kind": cav_q16_hi_by_kind,
            "w_obs_by_kind": {k: torch.from_numpy(v) for k, v in w_obs_by_kind.items()},
            "train_sig_prior": train_sig_prior,
            "syn_id_prem": syn_id_prem,
            "residual_mlp_obs_state_dict": res_mlp_obs.state_dict(),
            "residual_mlp_cav_state_dict": res_mlp_cav.state_dict(),
            "residual_mlp_hidden": 128,
        }
        torch.save(ckpt_payload, ckpt_p)
        os.chmod(ckpt_p, 0o600)

        passes_pure_concept_gate = bool(r2_q16_va >= 0.65)
        passes_total_gate = bool((r2_tot_obs_va >= 0.90) and (r2_tot_cav_va >= 0.90))

        per_role_report[role] = {
            "checkpoint_file": ckpt_p.name,
            "checkpoint_bytes": ckpt_p.stat().st_size,
            "checkpoint_sha256": sha256_file(ckpt_p),
            "train_pairs": int(tr_idx.sum()),
            "val_pairs": int(va_idx.sum()),
            "val_nonzero_delta_pairs": int(va_nz.sum()),
            "swap_antisymmetry_wb_val": {
                "checked_pairs": len(swap_antisym_errs),
                "violations_gt_1e5": swap_violations,
                "max_abs_err": round(swap_max_abs_err, 9),
            },
            "mahinpei_leakage_control_wb_val": {
                "arm0a_generic30_hard_noprior_r2": r2_g30_va,
                "arm0a_generic30_hard_noprior_sign_acc": acc_g30_va,
                "arm0b_generic42_hard_slot2_noprior_r2": r2_g42_va,
                "arm0b_generic42_hard_slot2_noprior_sign_acc": acc_g42_va,
                "arm0c_generic42_cav_quant16_noprior_r2": r2_g42_q16_va,
                "arm0c_generic42_cav_quant16_noprior_sign_acc": acc_g42_q16_va,
                "arm1_hard_only_zero_neural_r2": r2_ho_va,
                "arm1_hard_only_sign_acc": acc_ho_va,
                "arm2_hard_plus_slot2_zero_spirenet_r2": r2_obs_va,
                "arm2_hard_plus_slot2_nonzero_subset_r2": r2_obs_va_nz,
                "arm2_hard_plus_slot2_sign_acc": acc_obs_va,
                "discrete_action_prior_delta_r2_over_generic42": round(r2_obs_va - r2_g42_va, 5),
                "arm3_cav_quant16_bottleneck_r2": r2_q16_va,
                "arm3_cav_quant16_sign_acc": acc_q16_va,
                "arm4_cav_continuous_bottleneck_r2": r2_cav_va,
                "arm4_cav_continuous_sign_acc": acc_cav_va,
                "continuous_vs_quant16_sidechannel_gap": round(r2_cav_va - r2_q16_va, 5),
                "arm5_pcbm_h_total_obs_r2": r2_tot_obs_va,
                "arm5_pcbm_h_total_obs_sign_acc": acc_tot_obs_va,
                "arm5_pcbm_h_total_cav_r2": r2_tot_cav_va,
                "arm5_pcbm_h_total_cav_sign_acc": acc_tot_cav_va,
                "residual_variance_share_obs": res_var_share_obs,
                "residual_variance_share_cav": res_var_share_cav,
            },
            "per_kind_wb_val_r2": per_kind_val_r2,
            "physical_pathway_gl8_audit": ig_audit,
            "high_residual_exported_count": len(high_residual_by_role[role]),
            "passes_pure_concept_gate": passes_pure_concept_gate,
            "passes_total_r2_90_gate": passes_total_gate,
            "wall_seconds": round(time.perf_counter() - tr0, 2),
        }
        print(
            f"[T06 {r_i}/6 {role} DONE in {per_role_report[role]['wall_seconds']:.1f}s] "
            f"wb_val R2: Gen42={r2_g42_va:.4f}, Hard+Prior={r2_ho_va:.4f}, Hard+Slot2={r2_obs_va:.4f}, "
            f"CAV_Q16={r2_q16_va:.4f}, CAV_Cont={r2_cav_va:.4f}, Total={r2_tot_obs_va:.4f} | "
            f"SwapViol={swap_violations} | GL8_err={ig_audit['gl8_identity_max_abs_err']:.2e}",
            flush=True,
        )

    hr_p = out_dir / "high_residual_idx.json"
    hr_b = (json.dumps(high_residual_by_role, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    hr_p.write_bytes(hr_b)
    os.chmod(hr_p, 0o600)

    report = {
        "schema": "spirelens_whitebox_t06_pcbm_v1",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "future_columns_physically_excluded": list(CONCEPT_FORBIDDEN_FUTURE_COLS),
        "all_roles_pass_pure_concept_gate": all(v["passes_pure_concept_gate"] for v in per_role_report.values()),
        "all_roles_pass_total_r2_90_gate": all(v["passes_total_r2_90_gate"] for v in per_role_report.values()),
        "high_residual_file": hr_p.name,
        "high_residual_sha256": hashlib.sha256(hr_b).hexdigest(),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "per_role": per_role_report,
    }
    rep_p = out_dir / "pcbm_report.json"
    rep_b = (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    rep_p.write_bytes(rep_b)
    os.chmod(rep_p, 0o600)
    report["report_sha256"] = hashlib.sha256(rep_b).hexdigest()
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--prep-root", type=Path, required=True)
    ap.add_argument("--out-subdir", type=str, default="stage2_t06_pcbm")
    args = ap.parse_args()
    rep = run_t06(args.base, args.prep_root, out_subdir=args.out_subdir)
    print(json.dumps({
        "status": "OK",
        "all_pass_concept_gate": rep["all_roles_pass_pure_concept_gate"],
        "all_pass_total_gate": rep["all_roles_pass_total_r2_90_gate"],
        "report_sha256": rep["report_sha256"],
        "wall_seconds": rep["wall_seconds"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
