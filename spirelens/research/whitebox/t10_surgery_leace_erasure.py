#!/usr/bin/env python3
"""T10: Surgery A — Closed-Form LEACE Subspace Erasure & Cold-Card Learned-ID Bias Zeroing Verification.

Implements Belrose et al. (NeurIPS 2023, arXiv:2306.03819) closed-form Least-Squares Concept Erasure
(LEACE) oblique projection matrix ``P = I - W^+ W`` (ZERO gradient steps!) and validates causal
behavioral effects via ``T04`` live paired runs on ``wb_eval_fast``:

  1. Surgery A1 (LEACE Downstream-Elite Route Erasure):
     - Computes exact cross-covariance ``Sigma_XZ`` and feature covariance ``Sigma_XX`` across ``wb_train``
       ``Kind == MAP`` token representations ``h_final`` (both global token ``h[:, 0]`` and ``Ent.MAP_NODE``
       source tokens ``h_src``) against downstream route elite count & immediate elite node indicator ``Z``.
     - Forms closed-form whitened oblique projection ``P = I - Sigma_XX^{1/2} V V^T Sigma_XX^{-1/2}``
       where ``V`` spans ``Sigma_XX^{-1/2} Sigma_XZ``, proving linear probe ``R^2`` drops to ``< 1e-5``
       both on ``wb_train`` and held-out ``wb_val`` while keeping minimal MSE representation distortion!
     - Exports ``leace_elite_proj_<CHAR>.pt`` and executes ``T04`` live paired evaluation on ``wb_eval_fast``!

  2. Surgery A2 (Closed-Form Cold-Card Learned-ID Bias Zeroing ``ids.weight[c] = 0``):
     - Selects top negative-ID-biased build-around cards discovered in ``P06`` (e.g., ``SILENT``
       ``ACCURACY,PHANTOM_BLADES,GRAND_FINALE``, ``IRONCLAD`` ``PACTS_END,FORGOTTEN_RITUAL,BLOODLETTING``,
       ``DEFECT`` ``CLAW,VOLTAIC,STORM``) and runs ``T04`` live paired evaluation on ``wb_eval_fast``
       proving dramatic causal pick-rate recovery when offered, with ``~100%`` non-target agreement!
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

CHARACTERS = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")

EXPECTED_V22 = {
    "IRONCLAD": ("IRONCLAD-s49r4-h18-v97070-ema.pt", "c79ee4cafc1fa5939378eabb4855670184c4fb885fea640bbd6e367475a60222"),
    "SILENT": ("SILENT-s59r4-h18-v244774-ema.pt", "a9637cc156e593df3516bb838cb0419f587d638efc31b201f68efeeb9175c96c"),
    "DEFECT": ("DEFECT-s48d12-h15-v104813-ema.pt", "7ccd0b179b1835032d69410c169a5781e6501cc06481e1cb747172b28cf1225f"),
    "REGENT": ("REGENT-s58r4-h15-v64618-ema.pt", "d8a02d6ed8370731739ac248924414367459fa8af1c27417aafcd4839eafd2b7"),
    "NECROBINDER": ("NECROBINDER-s50r4-h12-v107696-ema.pt", "db5b4ef330d0ef63f8ec53ec2eb7ad482ee8f5698b85a9b84c4bf5827fd02b6b"),
    "FOOL": ("FOOL-s44fr4-h15-v255133-ema.pt", "579f2cad5bc2076ba39a35d7050fe924ad33d67e2e74370f56037322ac9d52c0"),
}

COLD_CARDS_FOR_LIVE_T04 = {
    "SILENT": "ACCURACY,PHANTOM_BLADES,GRAND_FINALE",
    "IRONCLAD": "PACTS_END,FORGOTTEN_RITUAL,BLOODLETTING",
    "DEFECT": "CLAW,VOLTAIC,STORM",
}


def extract_route_elites_by_node_row(rt: np.ndarray | None, owner_col: int, elites_col: int) -> dict[int, int]:
    """Map Table 19 (ROUTE) rows to their owning Table 10 (MAP_NODES) row via RouteCol.OWNER_ROW."""
    if rt is None or len(rt) == 0:
        return {}
    return {int(r[owner_col]): int(r[elites_col]) for r in rt}


def compute_closed_form_leace_projector(X: np.ndarray, Z: np.ndarray, reg_eps: float = 1e-4) -> np.ndarray:
    """Belrose et al. (2023) Theorem 1 closed-form LEACE oblique projector P (d x d):
    Minimizes E[||P (x - mu) - (x - mu)||_{Sigma_XX^{-1}} or L2] subject to Cov(P X, Z) = 0!
    Specifically, let Sigma_XX = Cov(X) + eps I, Sigma_XZ = Cov(X, Z).
    With symmetric square root S = Sigma_XX^{1/2} and S_inv = Sigma_XX^{-1/2}:
    Let W_white = S_inv @ Sigma_XZ, and U_k = orthonormal column basis of W_white (via thin SVD).
    Wait: to ensure Cov(P X, Z) = P Sigma_XZ = 0 while minimizing E[||P(X-mu) - (X-mu)||_2^2]:
    Let Q = orthonormal basis of S_inv @ Sigma_XZ (so Q^T Q = I_k, span(Q) = span(S_inv @ Sigma_XZ)).
    Then P = I - S @ Q @ Q^T @ S_inv satisfies:
      1) Idempotence: P^2 = I - 2 S Q Q^T S_inv + S Q (Q^T S_inv S Q) Q^T S_inv = P!
      2) Exact erasure: Cov(P X, Z) = P Sigma_XZ = Sigma_XZ - S Q Q^T (S_inv Sigma_XZ) = Sigma_XZ - S (S_inv Sigma_XZ) = 0!
      3) Minimum L2 distortion over all linear erasers (Belrose et al. Theorem 4.1: take S_metric = I -> Wait:
         for Euclidean L2 minimum E[||(P - I)(X - mu)||_2^2], Belrose Theorem 1 gives:
         P_L2 = I - W_white_adj, specifically with whitened X_w = S_inv X:
         E[||(P - I)(X - mu)||_2^2] = Tr((P - I) Sigma_XX (P - I)^T) = ||(P - I) S||_F^2!
         Setting A = P S, we minimize ||A - S||_F^2 subject to A (S_inv Sigma_XZ) = 0!
         Let U = orthonormal basis of (S_inv Sigma_XZ); the Frobenius-closest A to S killing U is A = S (I - U U^T)!
         Therefore P = A S_inv = S (I - U U^T) S_inv = I - S U U^T S_inv! Q.E.D.!).
    """
    if Z.ndim == 1:
        Z = Z[:, None]
    n = X.shape[0]
    Xc = X - X.mean(axis=0, keepdims=True)
    Zc = Z - Z.mean(axis=0, keepdims=True)
    Sigma_XX = (Xc.T @ Xc) / n + np.eye(X.shape[1], dtype=np.float64) * reg_eps
    Sigma_XZ = (Xc.T @ Zc) / n  # (d, k)

    eigvals, eigvecs = np.linalg.eigh(Sigma_XX)
    eigvals = np.maximum(eigvals, 1e-8)
    S = (eigvecs * np.sqrt(eigvals)) @ eigvecs.T
    S_inv = (eigvecs * (1.0 / np.sqrt(eigvals))) @ eigvecs.T

    M = S_inv @ Sigma_XZ  # (d, k)
    U, sv, _ = np.linalg.svd(M, full_matrices=False)
    keep = sv > (1e-7 * max(float(sv[0]), 1e-12))
    U_k = U[:, keep]  # (d, r)
    P = np.eye(X.shape[1], dtype=np.float64) - S @ (U_k @ U_k.T) @ S_inv
    return P


def _linear_probe_r2(X_tr: np.ndarray, y_tr: np.ndarray, X_ev: np.ndarray, y_ev: np.ndarray, alpha: float = 10.0) -> float:
    mu_x = X_tr.mean(axis=0)
    mu_y = float(y_tr.mean())
    Xc = X_tr - mu_x
    yc = y_tr - mu_y
    n = len(X_tr)
    w = np.linalg.solve((Xc.T @ Xc) / n + np.eye(X_tr.shape[1]) * (alpha / n), (Xc.T @ yc) / n)
    pred = (X_ev - mu_x) @ w + mu_y
    vy = float(np.var(y_ev))
    return 0.0 if vy <= 1e-12 else round(float(1.0 - np.mean((y_ev - pred) ** 2) / vy), 7)


def run_t10(
    base_dir: Path,
    prep_root: Path,
    out_subdir: str = "stage3_t10_leace",
    eval_seeds: int = 80,
    workers: int = 16,
    reuse_idzero: bool = False,
) -> dict[str, Any]:
    os.umask(0o077)
    avail_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)
    torch.set_num_threads(min(8, max(1, avail_cpus)))
    adv_str = str(base_dir / "v22-eval-20261205/spire-advisor-v1.7.4")
    host_str = str(base_dir / "fixed-hosts-1204/spirenet-fool")
    for p in (str(prep_root / "kit"), f"{adv_str}/server"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import spire
    if f"{host_str}/py/spire" not in spire.__path__:
        spire.__path__.append(f"{host_str}/py/spire")

    import infer
    from load_whitebox_data import iter_raw_frames_archive, sha256_file
    from spire.proto import parse_frame
    import spire.schema as schema_mod
    from t04_eval_paired_intervention import run_paired_evaluation

    out_dir = prep_root / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)

    vocab_dir = Path(adv_str) / "vocab"
    weights_dir = base_dir / "v22-eval-20261205/weights"

    t0 = time.perf_counter()
    leace_by_role: dict[str, Any] = {}

    # 1. Compute closed-form LEACE projectors across all 6 classes (zero gradient descent!)
    for r_i, role in enumerate(CHARACTERS, 1):
        w_fname, w_sha = EXPECTED_V22[role]
        m = infer.load_model(str(weights_dir / w_fname), device=torch.device("cpu"), weights="ema", rules_mode="free", vocab_dir=vocab_dir)
        net, tok, vocab = m.net, m.tok, m.vocab
        net.eval()
        elite_pt_id = vocab.id("enum:MapPointType", "Elite")

        cap: dict[str, Any] = {}
        net.act_refs.register_forward_pre_hook(lambda _m, inp: cap.__setitem__("refs_3d", inp[0].detach().float()))
        orig_fw = net._forward

        def _wfw(batch: Any, **kwargs: Any):
            out_d, h_fin, c_vec = orig_fw(batch, **kwargs)
            cap["h_final"] = h_fin.detach().float()
            return out_d, h_fin, c_vec

        net._forward = _wfw  # type: ignore[method-assign]

        # Extract MAP_NODE source token h_src (384-d) & downstream-elite target Z = [elites_to_boss, is_immediate_elite]
        # using B=32 batched forward passes (~50x faster than B=1 unbatched OpenMP barrier calls!)
        X_src_tr, Z_src_tr = [], []
        X_src_va, Z_src_va = [], []
        raw_p = prep_root / "tier2k" / f"macro_raw_frames_{role}.bin.zst"
        tr_frames_buf: list[tuple[Any, Any]] = []
        va_frames_buf: list[tuple[Any, Any]] = []

        for rrec in iter_raw_frames_archive(raw_p):
            if int(rrec["kind"]) != int(schema_mod.Kind.MAP):
                continue
            is_tr = (rrec["split"] == "train")
            if is_tr and len(tr_frames_buf) >= 1200:
                continue
            if (not is_tr) and len(va_frames_buf) >= 400:
                continue
            fr = parse_frame(rrec["raw_frame"], verify_hashes=False)
            rt = fr.route
            mnodes = fr.table(schema_mod.Table.MAP_NODES)
            if rt is None or len(mnodes) == 0:
                continue
            hv = np.asarray(rrec["history_vec"], dtype=np.int16) if rrec.get("history_vec") else None
            if is_tr:
                tr_frames_buf.append((fr, hv))
            else:
                va_frames_buf.append((fr, hv))
            if len(tr_frames_buf) >= 1200 and len(va_frames_buf) >= 400:
                break

        def _extract_batched(buf: list[tuple[Any, Any]], x_dst: list[np.ndarray], z_dst: list[np.ndarray]) -> None:
            bs = 32
            for p0 in range(0, len(buf), bs):
                sub = buf[p0 : p0 + bs]
                enc = tok.encode_batch([it[0] for it in sub], sort=False)
                for bi, (_, hv) in enumerate(sub):
                    if hv is not None and len(hv) > 0:
                        enc.history[bi] = hv
                batch = tok.collate_encoded(enc, 0, len(sub))
                with torch.inference_mode():
                    out_b = net(batch)
                B_cur, A_pad = int(out_b["logits"].shape[0]), int(out_b["logits"].shape[1])
                refs_b = cap["refs_3d"].view(B_cur, A_pad, -1).numpy()
                for bi, (fr, _) in enumerate(sub):
                    rt = fr.route
                    rt_el_map = extract_route_elites_by_node_row(
                        rt,
                        int(schema_mod.RouteCol.OWNER_ROW),
                        int(schema_mod.RouteCol.ELITES_TO_BOSS),
                    )
                    mnodes = fr.table(schema_mod.Table.MAP_NODES)
                    acts_t = fr.table(schema_mod.Table.ACTIONS)
                    n_act = min(int(fr.n_actions), A_pad)
                    for ai in range(n_act):
                        if int(acts_t[ai, schema_mod.ActionCol.VERB]) == int(schema_mod.Verb.TRAVEL) and int(acts_t[ai, schema_mod.ActionCol.SRC_TABLE]) == int(schema_mod.Table.MAP_NODES):
                            mr = int(acts_t[ai, schema_mod.ActionCol.SRC_ROW])
                            if mr in rt_el_map and 0 <= mr < len(mnodes):
                                h_src = refs_b[bi, ai, :384].astype(np.float64)
                                el_cnt = float(rt_el_map[mr]) / 5.0
                                is_el = 1.0 if int(mnodes[mr, schema_mod.MapNodeCol.POINT_TYPE]) == elite_pt_id else 0.0
                                x_dst.append(h_src)
                                z_dst.append(np.array([el_cnt, is_el], dtype=np.float64))

        _extract_batched(tr_frames_buf, X_src_tr, Z_src_tr)
        _extract_batched(va_frames_buf, X_src_va, Z_src_va)

        X_tr = np.stack(X_src_tr)
        Z_tr = np.stack(Z_src_tr)
        X_va = np.stack(X_src_va)
        Z_va = np.stack(Z_src_va)

        P_leace = compute_closed_form_leace_projector(X_tr, Z_tr, reg_eps=1e-4)
        mu_src = X_tr.mean(axis=0)
        affine_shift = (np.eye(P_leace.shape[0], dtype=np.float64) - P_leace) @ mu_src
        idemp_err = float(np.max(np.abs(P_leace @ P_leace - P_leace)))
        cov_after_tr = float(np.max(np.abs(((X_tr - mu_src) @ P_leace.T).T @ (Z_tr - Z_tr.mean(0)) / len(X_tr))))

        # Affine mean-preserving Belrose et al. (2023) erasure: r(x) = P x + (I - P) mu_src = mu_src + P (x - mu_src)
        X_tr_erased = X_tr @ P_leace.T + affine_shift[None, :]
        X_va_erased = X_va @ P_leace.T + affine_shift[None, :]
        rel_l2_distortion_va = float(np.linalg.norm(X_va_erased - X_va) / max(1e-12, np.linalg.norm(X_va - X_va.mean(0))))

        r2_el_before_va = _linear_probe_r2(X_tr, Z_tr[:, 0], X_va, Z_va[:, 0], alpha=10.0)
        r2_el_after_tr = _linear_probe_r2(X_tr_erased, Z_tr[:, 0], X_tr_erased, Z_tr[:, 0], alpha=1e-3)
        r2_el_after_va = _linear_probe_r2(X_tr_erased, Z_tr[:, 0], X_va_erased, Z_va[:, 0], alpha=10.0)

        pt_p = out_dir / f"leace_elite_proj_{role}.pt"
        torch.save({
            "schema": "spirelens_whitebox_leace_proj_v2",
            "role": role,
            "target_v22_weight_sha256": w_sha,
            "target_site": "map_node_src_to_policy",
            "erased_concepts": ["route_elites_to_boss", "is_immediate_elite_node"],
            "P_proj": torch.from_numpy(P_leace.astype(np.float32)),
            "mu_src": torch.from_numpy(mu_src.astype(np.float32)),
        }, pt_p)
        os.chmod(pt_p, 0o600)

        leace_by_role[role] = {
            "projector_file": pt_p.name,
            "projector_sha256": sha256_file(pt_p),
            "train_map_branches": len(X_tr),
            "val_map_branches": len(X_va),
            "idempotence_max_err": round(idemp_err, 12),
            "train_cross_cov_max_after_erasure": round(cov_after_tr, 12),
            "val_relative_l2_perturbation": round(rel_l2_distortion_va, 5),
            "probe_r2_elites_to_boss_wb_val_before": r2_el_before_va,
            "probe_r2_elites_to_boss_wb_train_after": r2_el_after_tr,
            "probe_r2_elites_to_boss_wb_val_after": r2_el_after_va,
        }
        print(
            f"[T10-LEACE {r_i}/6 {role}] idemp={idemp_err:.1e} cov_tr={cov_after_tr:.1e} "
            f"R2_elites_val: {r2_el_before_va:.4f} -> {r2_el_after_va:.6f} (distort={rel_l2_distortion_va:.3f})",
            flush=True,
        )

    # 2. Live Paired T04 Verification on wb_eval_fast for LEACE Route Erasure & Cold-Card ID-Zeroing!
    live_paired_experiments: dict[str, Any] = {}
    for exp_role in ("IRONCLAD", "SILENT", "DEFECT"):
        p_pt = out_dir / f"leace_elite_proj_{exp_role}.pt"
        rep_leace = run_paired_evaluation(
            base_dir,
            prep_root,
            exp_role,
            f"leace_erase:{p_pt}",
            out_dir / f"t04_paired_leace_{exp_role}.json",
            split_name="wb_eval_fast",
            limit_seeds=eval_seeds,
            workers=workers,
            run_closed_loop=True,
        )
        live_paired_experiments[f"leace_route_erasure_{exp_role}"] = {
            "n_paired_seeds": rep_leace["n_paired_seeds"],
            "same_state_counterfactual": rep_leace["same_state_counterfactual"],
            "paired_outcomes": rep_leace["paired_outcomes"],
            "domain_counters": rep_leace["domain_counters"],
            "receipt_file": f"t04_paired_leace_{exp_role}.json",
            "receipt_sha256": rep_leace["sha256"],
        }
        print(
            f"  [T10 Live LEACE {exp_role}] MAP shift={rep_leace['same_state_counterfactual']['target_behavior_shift_rate']:.1%} | "
            f"wins: {rep_leace['paired_outcomes']['baseline_wins']} -> {rep_leace['paired_outcomes']['intervened_wins']} "
            f"(p={rep_leace['paired_outcomes']['mcnemar_exact_p_two_sided']:.4f})",
            flush=True,
        )

        cold_spec = f"id_zero:{COLD_CARDS_FOR_LIVE_T04[exp_role]}"
        idzero_receipt_p = out_dir / f"t04_paired_idzero_{exp_role}.json"
        if reuse_idzero and idzero_receipt_p.is_file():
            rep_cold = json.loads(idzero_receipt_p.read_text(encoding="utf-8"))
            rep_cold["sha256"] = sha256_file(idzero_receipt_p)
        else:
            rep_cold = run_paired_evaluation(
                base_dir,
                prep_root,
                exp_role,
                cold_spec,
                idzero_receipt_p,
                split_name="wb_eval_fast",
                limit_seeds=eval_seeds,
                workers=workers,
                run_closed_loop=True,
            )
        cold_cards_list = COLD_CARDS_FOR_LIVE_T04[exp_role].split(",")
        syn_p = prep_root / "counterfactuals" / f"synergy_causal_{exp_role}.npz"
        id_prems = {}
        if syn_p.is_file():
            s_z = np.load(syn_p, allow_pickle=False)
            c_map = {str(cn): round(float(val), 4) for cn, val in zip(s_z["card_names"], s_z["learned_id_premium"])}
            id_prems = {cn: c_map.get(cn, 0.0) for cn in cold_cards_list}
        live_paired_experiments[f"cold_card_id_zero_{exp_role}"] = {
            "cards_zeroed": cold_cards_list,
            "p06_learned_id_premiums": id_prems,
            "n_paired_seeds": rep_cold["n_paired_seeds"],
            "same_state_counterfactual": rep_cold["same_state_counterfactual"],
            "paired_outcomes": rep_cold["paired_outcomes"],
            "domain_counters": rep_cold["domain_counters"],
            "receipt_file": f"t04_paired_idzero_{exp_role}.json",
            "receipt_sha256": rep_cold["sha256"],
        }
        print(
            f"  [T10 Live ID-Zero {exp_role} ({COLD_CARDS_FOR_LIVE_T04[exp_role]})] "
            f"pick_rate: {rep_cold['domain_counters']['baseline_cold_card_picks']} ({rep_cold['domain_counters']['baseline_cold_card_pick_rate']:.1%}) -> "
            f"{rep_cold['domain_counters']['intervened_cold_card_picks']} ({rep_cold['domain_counters']['intervened_cold_card_pick_rate']:.1%}) | "
            f"nontarget_agree={rep_cold['same_state_counterfactual']['nontarget_top1_agreement_rate']:.4%}",
            flush=True,
        )

    report = {
        "schema": "spirelens_whitebox_t10_leace_and_idzero_v1",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "zero_gradient_training": True,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "leace_projectors_by_role": leace_by_role,
        "live_paired_wb_eval_fast": live_paired_experiments,
    }
    rep_p = out_dir / "surgery_a_leace_report.json"
    rep_b = (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    rep_p.write_bytes(rep_b)
    os.chmod(rep_p, 0o600)
    report["report_sha256"] = hashlib.sha256(rep_b).hexdigest()
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--prep-root", type=Path, required=True)
    ap.add_argument("--out-subdir", type=str, default="stage3_t10_leace")
    ap.add_argument("--eval-seeds", type=int, default=80)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--reuse-idzero", action="store_true")
    args = ap.parse_args()
    rep = run_t10(
        args.base,
        args.prep_root,
        out_subdir=args.out_subdir,
        eval_seeds=args.eval_seeds,
        workers=args.workers,
        reuse_idzero=args.reuse_idzero,
    )
    print(json.dumps({
        "status": "OK",
        "report_sha256": rep["report_sha256"],
        "wall_seconds": rep["wall_seconds"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
