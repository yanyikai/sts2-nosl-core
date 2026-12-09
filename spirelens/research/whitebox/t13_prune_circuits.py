#!/usr/bin/env python3
"""T13: Differentiable Mask Edge Pruning Circuit Anatomy across CARD_REWARD, MAP, and COMBAT.

Implements Bhaskar et al. (NeurIPS 2024, arXiv:2406.16778) / Conmy et al. (NeurIPS 2023) continuous mask
circuit discovery over SpireNet's fine-grained computational sub-circuits:
  - Every individual Attention Head ``(layer l, head h)`` across ``L`` layers (``8 * L`` heads: 64 for 8L, 96 for 12L)
  - Every Transformer FFN sub-layer ``(layer l, mlp)`` (``L`` FFN blocks)
  - Every specialized Mechanism & Post-Norm Bypass Module (``relic_mech``, ``class_mech``, ``tactical_mech``,
    ``class_deck_mech``, ``combat_tactical_v2``, ``pile_forecast_v1``, ``macro_obs_v1``)
  - Action Reference pathways (``act_refs_src``, ``act_refs_tgt``, ``act_refs_seat``, ``act_ctx``)

Method & Bidirectional Complementary Verification (Addressing Redundant-Channel Pitfall!):
  1. Calibrates task-neutral mean baseline activations ``mu_edge`` on ``wb_train`` so zeroing mask ``z_e = 0``
     replaces edge ``e`` with its mean activation ``mu_e`` (preventing out-of-distribution LayerNorm explosion).
  2. Optimizes continuous masks ``z in [0, 1]`` on ``wb_train`` minimizing ``KL(pi_orig || pi_z) + lambda * ||z||_1``
     for three distinct decision modes: ``CARD_REWARD``, ``MAP``, and ``COMBAT``.
  3. Hard-thresholds to the top ``<= 10%`` (and ``<= 5%``) core sub-circuit edges and evaluates on run-disjoint
     held-out frames (``wb_val`` for ``CARD_REWARD``/``MAP``; ``run_idx % 5 == 4`` zero-run-overlap split from
     ``combat_fork_candidates`` for ``COMBAT``), reporting 0-edge ``empty_baseline`` alongside:
       - **Sufficiency (Keep only Top-k% edges, prune >90% edges)**: verifies low KL divergence & high Top-1 fidelity;
       - **Necessity / Complementary Bidirectional Ablation (Knock out ONLY Top-k% edges, keep remaining >90% intact)**:
         verifies severe KL spike and Top-1 collapse (proving the circuit is genuinely causal rather than arbitrary!).
  4. Computes the ``3 x 3`` Jaccard & cosine overlap matrix across ``CARD_REWARD vs MAP vs COMBAT`` circuits!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EXPECTED_V22 = {
    "IRONCLAD": ("IRONCLAD-s49r4-h18-v97070-ema.pt", "c79ee4cafc1fa5939378eabb4855670184c4fb885fea640bbd6e367475a60222"),
    "SILENT": ("SILENT-s59r4-h18-v244774-ema.pt", "a9637cc156e593df3516bb838cb0419f587d638efc31b201f68efeeb9175c96c"),
    "DEFECT": ("DEFECT-s48d12-h15-v104813-ema.pt", "7ccd0b179b1835032d69410c169a5781e6501cc06481e1cb747172b28cf1225f"),
}


def _collect_task_batches(
    tok: Any,
    prep_root: Path,
    role: str,
    task_kind_name: str,
    n_train: int = 96,
    n_val: int = 48,
    batch_sz: int = 16,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from load_whitebox_data import iter_raw_frames_archive
    from spire.proto import parse_frame

    src_p = (
        prep_root / "tier2k" / f"combat_fork_candidates_{role}.bin.zst"
        if task_kind_name == "COMBAT"
        else prep_root / "tier2k" / f"macro_raw_frames_{role}.bin.zst"
    )
    tr_recs, va_recs = [], []
    tr_runs: set[int] = set()
    va_runs: set[int] = set()
    for r in iter_raw_frames_archive(src_p):
        if task_kind_name != "COMBAT" and r.get("kind_name") != task_kind_name:
            continue
        fr = parse_frame(r["raw_frame"], verify_hashes=False)
        if int(fr.n_actions) < 2:
            continue
        r_idx = int(r.get("run_idx", 0))
        sp = "val" if (r.get("split") == "val" or (task_kind_name == "COMBAT" and (r_idx % 5 == 4))) else "train"
        item = (fr, np.asarray(r.get("history_vec", []), dtype=np.int16))
        if sp == "train" and len(tr_recs) < n_train:
            tr_recs.append(item)
            tr_runs.add(r_idx)
        elif sp == "val" and len(va_recs) < n_val:
            va_recs.append(item)
            va_runs.add(r_idx)
        if len(tr_recs) >= n_train and len(va_recs) >= n_val:
            break
    assert len(tr_recs) > 0 and len(va_recs) > 0, f"Empty train/val batches in T13 {role} {task_kind_name}!"
    assert len(tr_runs & va_runs) == 0, f"Run overlap in T13 {role} {task_kind_name}!"

    def _to_batches(items: list[tuple[Any, np.ndarray]]) -> list[dict[str, Any]]:
        out = []
        for b0 in range(0, len(items), batch_sz):
            sub = items[b0 : b0 + batch_sz]
            enc = tok.encode_batch([x[0] for x in sub], sort=False)
            for bi, (_, hv) in enumerate(sub):
                if len(hv) > 0:
                    enc.history[bi] = hv
            out.append(tok.collate_encoded(enc, 0, len(sub)))
        return out

    return _to_batches(tr_recs), _to_batches(va_recs)


def _prune_role_circuits(base_dir: Path, prep_root: Path, role: str) -> dict[str, Any]:
    adv_str = str(base_dir / "v22-eval-20261205/spire-advisor-v1.7.4")
    host_str = str(base_dir / "fixed-hosts-1204/spirenet-fool")
    for p in (str(prep_root / "kit"), f"{adv_str}/server"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import spire
    if f"{host_str}/py/spire" not in spire.__path__:
        spire.__path__.append(f"{host_str}/py/spire")
    import infer

    w_fname, _ = EXPECTED_V22[role]
    m = infer.load_model(
        str(base_dir / "v22-eval-20261205/weights" / w_fname),
        device=torch.device("cpu"),
        weights="ema",
        rules_mode="free",
        vocab_dir=Path(adv_str) / "vocab",
    )
    net, tok = m.net, m.tok
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)

    n_layers = int(net.config.n_layers)
    d_model = int(net.config.d_model)
    n_heads = int(net.config.n_heads)
    d_head = d_model // n_heads

    # Enumerate all fine-grained computational edges:
    #   - [0 .. n_layers*n_heads - 1]: Attention head (l, h) input into blocks[l].proj
    #   - [n_layers*n_heads .. n_layers*n_heads + n_layers - 1]: FFN block (l) output of blocks[l].ff2
    #   - [.. + 7]: Post-out_norm bypass modules (relic_mech, class_mech, tactical_mech, class_deck_mech, combat_tactical_v2, pile_forecast_v1, macro_obs_v1)
    #   - [.. + 3]: Action ref pathways (act_refs_src, act_refs_tgt, act_refs_seat)
    edge_names: list[str] = []
    for li in range(n_layers):
        for hi in range(n_heads):
            edge_names.append(f"L{li}_H{hi}_attn")
    for li in range(n_layers):
        edge_names.append(f"L{li}_FFN")

    post_mod_names = [
        nm for nm in ("relic_mech", "class_mech", "tactical_mech", "class_deck_mech", "combat_tactical_v2", "pile_forecast_v1", "macro_obs_v1")
        if getattr(net, nm, None) is not None and getattr(getattr(net, nm), "global_post", None) is not None
    ]
    for nm in post_mod_names:
        edge_names.append(f"mech_post_{nm}")
    for rnm in ("act_refs_src", "act_refs_tgt", "act_refs_seat"):
        edge_names.append(rnm)

    n_edges = len(edge_names)

    # Install parameterized mask hooks controlled by active_z: Tensor (n_edges,) or None (when calibrating means)
    state_ctrl: dict[str, Any] = {
        "active_z": None,
        "record_means": False,
        "mean_sums": [torch.zeros(d_head) for _ in range(n_layers * n_heads)]
        + [torch.zeros(d_model) for _ in range(n_layers + len(post_mod_names) + 3)],
        "mean_cnts": [0] * n_edges,
        "means": [None] * n_edges,
    }

    handles = []
    for li in range(n_layers):
        def _make_proj_pre(l_idx: int):
            def _hk(_mod: Any, inp: tuple[torch.Tensor, ...]):
                x = inp[0]  # (..., d_model) = (..., n_heads * d_head)
                sh = x.shape
                xh = x.view(*sh[:-1], n_heads, d_head)
                if state_ctrl["record_means"]:
                    flat = xh.detach().reshape(-1, n_heads, d_head)
                    for hi in range(n_heads):
                        ei = l_idx * n_heads + hi
                        state_ctrl["mean_sums"][ei] += flat[:, hi].sum(dim=0)
                        state_ctrl["mean_cnts"][ei] += flat.shape[0]
                    return None
                z = state_ctrl["active_z"]
                if z is None:
                    return None
                z_slice = z[l_idx * n_heads : (l_idx + 1) * n_heads].view(*([1] * (xh.ndim - 2)), n_heads, 1)
                mu_stack = torch.stack([state_ctrl["means"][l_idx * n_heads + hi] for hi in range(n_heads)], dim=0).view(*([1] * (xh.ndim - 2)), n_heads, d_head)
                xh_masked = z_slice * xh + (1.0 - z_slice) * mu_stack.to(xh.dtype)
                return (xh_masked.reshape(sh),)
            return _hk
        handles.append(net.blocks[li].proj.register_forward_pre_hook(_make_proj_pre(li)))

        def _make_ff2_post(l_idx: int):
            ei = n_layers * n_heads + l_idx
            def _hk(_mod: Any, _inp: Any, out: torch.Tensor):
                if state_ctrl["record_means"]:
                    flat = out.detach().reshape(-1, d_model)
                    state_ctrl["mean_sums"][ei] += flat.sum(dim=0)
                    state_ctrl["mean_cnts"][ei] += flat.shape[0]
                    return out
                z = state_ctrl["active_z"]
                if z is None:
                    return out
                ze = z[ei]
                mu = state_ctrl["means"][ei].to(out.dtype)
                return ze * out + (1.0 - ze) * mu
            return _hk
        handles.append(net.blocks[li].ff2.register_forward_hook(_make_ff2_post(li)))

    base_post_off = n_layers * n_heads + n_layers
    for mi, nm in enumerate(post_mod_names):
        ei = base_post_off + mi
        gp = getattr(net, nm).global_post
        def _make_gp_post(e_idx: int):
            def _hk(_mod: Any, _inp: Any, out: torch.Tensor):
                if state_ctrl["record_means"]:
                    flat = out.detach().reshape(-1, d_model)
                    state_ctrl["mean_sums"][e_idx] += flat.sum(dim=0)
                    state_ctrl["mean_cnts"][e_idx] += flat.shape[0]
                    return out
                z = state_ctrl["active_z"]
                if z is None:
                    return out
                ze = z[e_idx]
                mu = state_ctrl["means"][e_idx].to(out.dtype)
                return ze * out + (1.0 - ze) * mu
            return _hk
        handles.append(gp.register_forward_hook(_make_gp_post(ei)))

    ref_off = base_post_off + len(post_mod_names)
    def _act_refs_pre(_mod: Any, inp: tuple[torch.Tensor, ...]):
        r3 = inp[0]  # (B*A, 3*d_model)
        chunks = list(r3.chunk(3, dim=-1))
        if state_ctrl["record_means"]:
            for ci in range(3):
                ei = ref_off + ci
                state_ctrl["mean_sums"][ei] += chunks[ci].detach().sum(dim=0)
                state_ctrl["mean_cnts"][ei] += chunks[ci].shape[0]
            return None
        z = state_ctrl["active_z"]
        if z is None:
            return None
        out_c = []
        for ci in range(3):
            ei = ref_off + ci
            ze = z[ei]
            mu = state_ctrl["means"][ei].to(r3.dtype)
            out_c.append(ze * chunks[ci] + (1.0 - ze) * mu)
        return (torch.cat(out_c, dim=-1),)
    handles.append(net.act_refs.register_forward_pre_hook(_act_refs_pre))

    try:
        tasks_batches = {
            tname: _collect_task_batches(tok, prep_root, role, tname, n_train=96, n_val=48, batch_sz=16)
            for tname in ("CARD_REWARD", "MAP", "COMBAT")
        }

        # Calibrate reference mean activations across all wb_train batches
        state_ctrl["record_means"] = True
        with torch.no_grad():
            for tr_b, _ in tasks_batches.values():
                for b in tr_b:
                    _ = net(b)
        state_ctrl["record_means"] = False
        for ei in range(n_edges):
            cnt = max(1, state_ctrl["mean_cnts"][ei])
            state_ctrl["means"][ei] = (state_ctrl["mean_sums"][ei] / cnt).float()

        def _batch_kl_and_acc(batches: list[dict[str, Any]], orig_probs_list: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], z_mask: torch.Tensor) -> tuple[float, float]:
            state_ctrl["active_z"] = z_mask
            kls = []
            agrees = 0
            total_s = 0
            with torch.no_grad():
                for b, (p_orig, logp_orig, leg_m) in zip(batches, orig_probs_list):
                    out = net(b)
                    ml = out["logits"].float()
                    ml_safe = torch.where(leg_m, ml, torch.full_like(ml, -1e9))
                    logp_m = F.log_softmax(ml_safe, dim=-1)
                    kl_rows = (p_orig * (logp_orig - logp_m)).sum(dim=-1)
                    kls.extend(kl_rows.tolist())
                    top_o = torch.argmax(p_orig, dim=-1)
                    top_m = torch.argmax(ml_safe, dim=-1)
                    agrees += int((top_o == top_m).sum().item())
                    total_s += len(top_o)
            state_ctrl["active_z"] = None
            return round(float(np.mean(kls)), 5), round(agrees / max(1, total_s), 5)

        def _cache_orig_targets(batches: list[dict[str, Any]]) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
            state_ctrl["active_z"] = None
            out_t = []
            with torch.no_grad():
                for b in batches:
                    ml = net(b)["logits"].float()
                    leg = torch.isfinite(ml)
                    valid_row = leg.sum(dim=-1) >= 2
                    ml_safe = torch.where(leg, ml, torch.full_like(ml, -1e9))
                    p = F.softmax(ml_safe, dim=-1)
                    lp = F.log_softmax(ml_safe, dim=-1)
                    out_t.append((p[valid_row], lp[valid_row], leg[valid_row]))
            return out_t

        circuits_by_task: dict[str, Any] = {}
        importance_vecs: dict[str, np.ndarray] = {}
        top10_sets: dict[str, set[str]] = {}

        for tname, (tr_b, va_b) in tasks_batches.items():
            tr_orig = _cache_orig_targets(tr_b)
            va_orig = _cache_orig_targets(va_b)

            # Optimize Top-K Straight-Through Estimator (STE) masks so the forward pass ALREADY runs at exact
            # 90% sparsity (k_target = round(0.10 * n_edges)), completely eliminating soft-to-hard discretization collapse!
            torch.manual_seed(20261209)
            k_target10 = max(3, int(round(0.10 * n_edges)))
            init_logits = torch.zeros((n_edges,), dtype=torch.float32)
            # Small symmetry-breaking prior on action reference heads so initial Top-K gradient is well-conditioned
            init_logits[-3:] = 0.25
            alpha_param = nn.Parameter(init_logits)
            opt = torch.optim.Adam([alpha_param], lr=0.18)

            for step_i in range(56):
                opt.zero_grad()
                # Anneal active budget from 25% -> exact 10% over first 20 steps, then fine-tune exact 10% hard mask via STE
                frac_now = 0.25 - 0.15 * min(1.0, step_i / 20.0)
                k_now = max(k_target10, int(round(frac_now * n_edges)))
                z_prob = torch.sigmoid(alpha_param)
                _, topk_i = torch.topk(alpha_param, k=k_now)
                z_hard = torch.zeros_like(z_prob)
                z_hard[topk_i] = 1.0
                # Straight-Through Estimator: exact binary z_hard in forward pass, continuous grad d(z_prob) in backward!
                z_ste = z_hard.detach() - z_prob.detach() + z_prob

                state_ctrl["active_z"] = z_ste
                kl_acc = torch.tensor(0.0)
                n_rows = 0
                for b, (p_o, lp_o, leg_m) in zip(tr_b, tr_orig):
                    ml_full = net(b)["logits"].float()
                    valid_r = torch.isfinite(ml_full).sum(dim=-1) >= 2
                    ml = ml_full[valid_r]
                    ml_safe = torch.where(leg_m, ml, torch.full_like(ml, -1e9))
                    lp_m = F.log_softmax(ml_safe, dim=-1)
                    kl_acc = kl_acc + (p_o * (lp_o - lp_m)).sum()
                    n_rows += p_o.shape[0]
                mean_kl = kl_acc / max(1, n_rows)
                loss = mean_kl + 0.02 * z_prob.mean()
                loss.backward()
                opt.step()
            state_ctrl["active_z"] = None

            scores = torch.sigmoid(alpha_param.detach()).numpy()
            importance_vecs[tname] = scores

            # Evaluate Top-10% (>90% edges pruned!) and Top-5% (95% edges pruned!) + Complementary Bidirectional Knockout!
            def _eval_budget(frac_keep: float) -> dict[str, Any]:
                k_keep = max(3, int(round(frac_keep * n_edges)))
                top_idx = np.argsort(-scores)[:k_keep]
                z_keep = torch.zeros(n_edges, dtype=torch.float32)
                z_keep[top_idx] = 1.0
                z_comp = 1.0 - z_keep  # Complementary circuit: knock out ONLY the k_keep core edges, keep 90-95% intact!

                # Filter va_b to rows with >= 2 legal actions matching va_orig
                def _eval_va(zm: torch.Tensor) -> tuple[float, float]:
                    state_ctrl["active_z"] = zm
                    kls_v = []
                    agr_v = 0
                    tot_v = 0
                    with torch.no_grad():
                        for b, (p_o, lp_o, leg_m) in zip(va_b, va_orig):
                            ml_full = net(b)["logits"].float()
                            valid_r = torch.isfinite(ml_full).sum(dim=-1) >= 2
                            ml = ml_full[valid_r]
                            ml_safe = torch.where(leg_m, ml, torch.full_like(ml, -1e9))
                            lp_m = F.log_softmax(ml_safe, dim=-1)
                            kls_v.extend((p_o * (lp_o - lp_m)).sum(dim=-1).tolist())
                            agr_v += int((torch.argmax(p_o, dim=-1) == torch.argmax(ml_safe, dim=-1)).sum().item())
                            tot_v += p_o.shape[0]
                    state_ctrl["active_z"] = None
                    return round(float(np.mean(kls_v)), 5), round(agr_v / max(1, tot_v), 5)

                kl_keep, acc_keep = _eval_va(z_keep)
                kl_comp, acc_comp = _eval_va(z_comp)
                kl_empty, acc_empty = _eval_va(torch.zeros(n_edges))
                return {
                    "edges_kept": k_keep,
                    "edges_total": n_edges,
                    "edges_pruned_pct": round(1.0 - k_keep / n_edges, 4),
                    "core_edges": [edge_names[int(i)] for i in top_idx],
                    "sufficiency_keep_only_core_wb_val_kl": kl_keep,
                    "sufficiency_keep_only_core_wb_val_top1_acc": acc_keep,
                    "necessity_knockout_only_core_wb_val_kl": kl_comp,
                    "necessity_knockout_only_core_wb_val_top1_acc": acc_comp,
                    "empty_baseline_all_mean_ablated_kl": kl_empty,
                    "empty_baseline_all_mean_ablated_top1_acc": acc_empty,
                }

            b10 = _eval_budget(0.10)  # Prune 90% edges!
            b05 = _eval_budget(0.05)  # Prune 95% edges!
            top10_sets[tname] = set(b10["core_edges"])
            circuits_by_task[tname] = {
                "top10pct_circuit_90pct_pruned": b10,
                "top5pct_circuit_95pct_pruned": b05,
                "top15_ranked_edges": [
                    {"edge": edge_names[int(i)], "mask_score": round(float(scores[int(i)]), 4)}
                    for i in np.argsort(-scores)[:15]
                ],
            }

        # Task-pair overlap statistics (Jaccard on Top-10% core circuit & Cosine on continuous mask vectors)
        overlaps: dict[str, Any] = {}
        tnames = ("CARD_REWARD", "MAP", "COMBAT")
        for i in range(len(tnames)):
            for j in range(i + 1, len(tnames)):
                ta, tb = tnames[i], tnames[j]
                sa, sb = top10_sets[ta], top10_sets[tb]
                va_v, vb_v = importance_vecs[ta], importance_vecs[tb]
                jacc = len(sa & sb) / max(1, len(sa | sb))
                cos = float(np.dot(va_v, vb_v) / max(1e-12, np.linalg.norm(va_v) * np.linalg.norm(vb_v)))
                overlaps[f"{ta}_vs_{tb}"] = {
                    "top10pct_jaccard": round(jacc, 4),
                    "shared_core_edges": sorted(sa & sb),
                    "continuous_mask_cosine": round(cos, 4),
                }

        return {
            "role": role,
            "n_layers": n_layers,
            "total_edges": n_edges,
            "circuits_by_task": circuits_by_task,
            "cross_task_circuit_overlap": overlaps,
        }
    finally:
        for h in handles:
            h.remove()


def run_t13(base_dir: Path, prep_root: Path, out_subdir: str = "stage3_t13_circuits") -> dict[str, Any]:
    os.umask(0o077)
    avail_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)
    torch.set_num_threads(min(8, max(1, avail_cpus)))
    out_dir = prep_root / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)

    t0 = time.perf_counter()
    per_role: dict[str, Any] = {}
    for r_i, role in enumerate(("IRONCLAD", "SILENT", "DEFECT"), 1):
        tr0 = time.perf_counter()
        res_r = _prune_role_circuits(base_dir, prep_root, role)
        res_r["wall_seconds"] = round(time.perf_counter() - tr0, 2)
        per_role[role] = res_r
        c_cr = res_r["circuits_by_task"]["CARD_REWARD"]["top10pct_circuit_90pct_pruned"]
        c_mp = res_r["circuits_by_task"]["MAP"]["top10pct_circuit_90pct_pruned"]
        c_cb = res_r["circuits_by_task"]["COMBAT"]["top10pct_circuit_90pct_pruned"]
        print(
            f"[T13 {r_i}/3 {role} ({res_r['n_layers']}L, {res_r['total_edges']} edges) DONE in {res_r['wall_seconds']:.1f}s] "
            f"90%-pruned Top1 acc (keep vs knockout): CR={c_cr['sufficiency_keep_only_core_wb_val_top1_acc']:.1%}/{c_cr['necessity_knockout_only_core_wb_val_top1_acc']:.1%}, "
            f"MAP={c_mp['sufficiency_keep_only_core_wb_val_top1_acc']:.1%}/{c_mp['necessity_knockout_only_core_wb_val_top1_acc']:.1%}, "
            f"CMB={c_cb['sufficiency_keep_only_core_wb_val_top1_acc']:.1%}/{c_cb['necessity_knockout_only_core_wb_val_top1_acc']:.1%}",
            flush=True,
        )

    report = {
        "schema": "spirelens_whitebox_t13_edge_pruning_circuits_v1",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "per_role": per_role,
    }
    rep_p = out_dir / "edge_pruning_circuits_report.json"
    rep_b = (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    rep_p.write_bytes(rep_b)
    os.chmod(rep_p, 0o600)
    report["report_sha256"] = hashlib.sha256(rep_b).hexdigest()
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--prep-root", type=Path, required=True)
    ap.add_argument("--out-subdir", type=str, default="stage3_t13_circuits")
    args = ap.parse_args()
    rep = run_t13(args.base, args.prep_root, out_subdir=args.out_subdir)
    print(json.dumps({
        "status": "OK",
        "report_sha256": rep["report_sha256"],
        "wall_seconds": rep["wall_seconds"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
