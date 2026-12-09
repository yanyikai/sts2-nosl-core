#!/usr/bin/env python3
"""T05: Dynamic 1..L Layer Brain-CT Linear Probes, Route Foresight & h_final vs Slot-2 RadarNet Comparison.

Strictly adheres to split isolation (Zero train/val leakage):
  1. Fits centered Ridge probes across all L+3 layer sites (11 sites for 8L classes, 15 sites for 12L DEFECT)
     ONLY on ``train_*`` (``wb_train``, 300 runs/class), choosing regularization ``alpha`` by run-grouped
     5-fold cross-validation on ``wb_train`` ``h_final``.
  2. Evaluates UNCLAMPED out-of-sample R^2 strictly on held-out ``val_*`` (``wb_val``, 60 runs/class),
     including dedicated ``Kind == MAP`` reachable-Unknown ``PMNO`` & 2-3 hop elite foresight curves.
  3. Performs a paired head-to-head benchmark on held-out ``wb_val`` ``Kind == MAP`` frames comparing:
       - ``SpireNet h_final[:, 0]`` linear probe (fitted on ``wb_train`` ``Kind == MAP`` frames)
       - ``Slot 2 ArrivalHPHead v2.2 / RadarNet v2.2`` (independent external baseline)
     on raw Act-Boss Door HP MAE (in HP) and Act-Boss Survival Brier Score / AUROC, with run-clustered
     bootstrap 95% confidence intervals.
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

CHARACTERS = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")


def _auroc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    pos = y_true > 0.5
    neg = ~pos
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    # Tie-aware average ranks (1-indexed)
    sorted_s = y_score[order]
    n = len(sorted_s)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(ranks[pos].sum())
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg)
    return round(float(auc), 5)


def _select_alpha_run_grouped_cv(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    runs_tr: np.ndarray,
    alphas: tuple[float, ...] = (10.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0),
    n_folds: int = 5,
) -> tuple[float, dict[str, float]]:
    """Select Ridge alpha on wb_train using run-grouped K-fold CV (preventing within-run frame autocorrelation)."""
    uniq_runs = np.unique(runs_tr)
    d = X_tr.shape[1]
    cv_r2_by_alpha: dict[str, float] = {}
    best_a = alphas[len(alphas) // 2]
    best_r2 = -1e18

    fold_ids = {int(r): (idx % n_folds) for idx, r in enumerate(uniq_runs)}
    f_arr = np.array([fold_ids[int(r)] for r in runs_tr], dtype=np.int32)

    for a in alphas:
        preds = np.zeros_like(y_tr, dtype=np.float64)
        for fi in range(n_folds):
            va_m = f_arr == fi
            tr_m = ~va_m
            if int(tr_m.sum()) < 10 or int(va_m.sum()) < 2:
                continue
            Xf_tr = X_tr[tr_m]
            yf_tr = y_tr[tr_m]
            mu_x = Xf_tr.mean(axis=0)
            mu_y = float(yf_tr.mean())
            Xc = Xf_tr - mu_x
            yc = yf_tr - mu_y
            n_f = len(Xf_tr)
            cov_xx = (Xc.T @ Xc) / n_f
            cov_xy = (Xc.T @ yc) / n_f
            w = np.linalg.solve(cov_xx + np.eye(d, dtype=np.float64) * (a / n_f), cov_xy)
            preds[va_m] = (X_tr[va_m] - mu_x) @ w + mu_y
        vy = float(np.var(y_tr))
        r2 = 0.0 if vy <= 1e-12 else float(1.0 - np.mean((y_tr - preds) ** 2) / vy)
        cv_r2_by_alpha[str(a)] = round(r2, 5)
        if r2 > best_r2:
            best_r2 = r2
            best_a = a
    return best_a, cv_r2_by_alpha


def _eval_cov_probe_across_sites(
    z: dict[str, np.ndarray],
    prefix: str,
    site_names: list[str],
    target_names: list[str],
    alpha_by_target: dict[str, float],
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]], dict[str, np.ndarray]]:
    """Fit centered Ridge on <prefix>train_* and evaluate unclamped R^2 on <prefix>train_* and <prefix>val_*."""
    tr_n = int(z[f"{prefix}train_n"])
    va_n = int(z[f"{prefix}val_n"])
    tr_sx, tr_sxx, tr_sxy, tr_sy, tr_syy = (
        z[f"{prefix}train_sum_x"],
        z[f"{prefix}train_sum_xx"],
        z[f"{prefix}train_sum_xy"],
        z[f"{prefix}train_sum_y"],
        z[f"{prefix}train_sum_yy"],
    )
    va_sx, va_sxx, va_sxy, va_sy, va_syy = (
        z[f"{prefix}val_sum_x"],
        z[f"{prefix}val_sum_xx"],
        z[f"{prefix}val_sum_xy"],
        z[f"{prefix}val_sum_y"],
        z[f"{prefix}val_sum_yy"],
    )
    mu_y_tr = tr_sy / tr_n
    var_y_tr = np.diag(tr_syy / tr_n - np.outer(mu_y_tr, mu_y_tr))
    mu_y_va = va_sy / va_n
    var_y_va = np.diag(va_syy / va_n - np.outer(mu_y_va, mu_y_va))

    d = tr_sx.shape[1]
    tr_curves: dict[str, dict[str, float]] = {t: {} for t in target_names}
    va_curves: dict[str, dict[str, float]] = {t: {} for t in target_names}
    weights_out: dict[str, np.ndarray] = {}

    for s_idx, sname in enumerate(site_names):
        mu_x_tr = tr_sx[s_idx] / tr_n
        cov_xx_tr = tr_sxx[s_idx] / tr_n - np.outer(mu_x_tr, mu_x_tr)
        cov_xy_tr = tr_sxy[s_idx] / tr_n - np.outer(mu_x_tr, mu_y_tr)
        exx_va = va_sxx[s_idx] / va_n
        ex_va = va_sx[s_idx] / va_n

        w_site = np.zeros((d, len(target_names)), dtype=np.float64)
        b_site = np.zeros((len(target_names),), dtype=np.float64)

        for k_idx, tname in enumerate(target_names):
            a_k = float(alpha_by_target.get(tname, 1000.0))
            wk = np.linalg.solve(cov_xx_tr + np.eye(d, dtype=np.float64) * (a_k / tr_n), cov_xy_tr[:, k_idx])
            bk = float(mu_y_tr[k_idx] - np.dot(mu_x_tr, wk))
            w_site[:, k_idx] = wk
            b_site[k_idx] = bk

            vy_tr = float(var_y_tr[k_idx])
            if vy_tr <= 1e-12:
                tr_curves[tname][sname] = 0.0
            else:
                cxy = cov_xy_tr[:, k_idx]
                mse_tr = vy_tr - 2.0 * float(np.dot(wk, cxy)) + float(wk @ (cov_xx_tr @ wk))
                tr_curves[tname][sname] = round(1.0 - mse_tr / vy_tr, 5)

            vy_va = float(var_y_va[k_idx])
            if vy_va <= 1e-12:
                va_curves[tname][sname] = 0.0
            else:
                exy_va = va_sxy[s_idx, :, k_idx] / va_n
                ey_va = float(mu_y_va[k_idx])
                eyy_va = float(va_syy[k_idx, k_idx] / va_n)
                mse_va = (
                    float(wk @ (exx_va @ wk))
                    + bk * bk
                    + eyy_va
                    + 2.0 * bk * float(np.dot(ex_va, wk))
                    - 2.0 * float(np.dot(wk, exy_va))
                    - 2.0 * bk * ey_va
                )
                va_curves[tname][sname] = round(1.0 - mse_va / vy_va, 5)

        weights_out[f"W_{prefix}{sname}"] = w_site.astype(np.float32)
        weights_out[f"b_{prefix}{sname}"] = b_site.astype(np.float32)

    return tr_curves, va_curves, weights_out


def _run_cluster_bootstrap_diff_ci(
    runs_va: np.ndarray,
    err_probe: np.ndarray,
    err_radar: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20261209,
) -> tuple[float, float]:
    """Run-clustered bootstrap 95% CI on mean(err_probe - err_radar)."""
    uniq = np.unique(runs_va)
    if len(uniq) < 2:
        d = float(np.mean(err_probe - err_radar))
        return (d, d)
    # Pre-aggregate sum of diffs and count per run so bootstrap is O(n_boot * n_runs)
    diffs = err_probe - err_radar
    run_sums = np.array([float(diffs[runs_va == r].sum()) for r in uniq], dtype=np.float64)
    run_cnts = np.array([int((runs_va == r).sum()) for r in uniq], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot_means = run_sums[idx].sum(axis=1) / np.maximum(1.0, run_cnts[idx].sum(axis=1))
    return (round(float(np.percentile(boot_means, 2.5)), 4), round(float(np.percentile(boot_means, 97.5)), 4))


def run_t05(base_dir: Path, prep_root: Path, lens_ro_dir: Path, out_subdir: str = "stage2_t05_probes") -> dict[str, Any]:
    import torch

    os.umask(0o077)
    if str(prep_root / "kit") not in sys.path:
        sys.path.insert(0, str(prep_root / "kit"))
    adv_str = str(base_dir / "v22-eval-20261205/spire-advisor-v1.7.4")
    host_str = str(base_dir / "fixed-hosts-1204/spirenet-fool")
    for p in (str(lens_ro_dir), f"{adv_str}/server"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import spire
    if f"{host_str}/py/spire" not in spire.__path__:
        spire.__path__.append(f"{host_str}/py/spire")

    from frame_extractor import extract_public_state, resolve_analysis_state
    from load_whitebox_data import iter_raw_frames_archive, load_layer_ct_stats, load_macro_activations, sha256_file
    from p05_build_concepts import _extract_map_branch_dag
    from radar_engine import IndependentRadarEngine
    from spire.proto import parse_frame
    import spire.schema as schema_mod
    from spire.vocab import Vocab

    out_dir = prep_root / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)

    vocab_dir = Path(adv_str) / "vocab"
    vocab = Vocab.load(vocab_dir / "vocab.json")
    radar_dir = base_dir / "interp-advisor-20261205/v22/models"

    t0 = time.perf_counter()
    per_role_report: dict[str, Any] = {}

    for r_i, role in enumerate(CHARACTERS, 1):
        tr0 = time.perf_counter()
        z = load_layer_ct_stats(prep_root, "tier2k", role)
        acts = load_macro_activations(prep_root, "tier2k", role)
        site_names = [str(s) for s in z["site_names"]]
        target_names = [str(t) for t in z["target_names"]]

        h_all = acts["h_final_global"].numpy().astype(np.float64)
        splits = np.array(acts["splits"])
        runs = acts["run_idx"].numpy()
        tr_m = splits == "train"
        va_m = splits == "val"

        max_hp = np.maximum(1.0, acts["max_hp"].numpy().astype(np.float64))
        pwin_l = np.clip(acts["model_pwin_logit"].numpy().astype(np.float64), -40.0, 40.0)
        y_by_name = {
            "run_won": acts["run_won"].numpy().astype(np.float64),
            "act_boss_reached": acts["act_boss_reached"].numpy().astype(np.float64),
            "act_boss_door_hp_ratio": acts["act_boss_door_hp"].numpy().astype(np.float64) / max_hp,
            "model_pwin_prob": 1.0 / (1.0 + np.exp(-pwin_l)),
            "floor_progress": np.minimum(1.0, acts["floor"].numpy().astype(np.float64) / 50.0),
        }

        alpha_by_target: dict[str, float] = {}
        cv_curves_by_target: dict[str, dict[str, float]] = {}
        for tname in target_names:
            if tname in y_by_name:
                best_a, cv_map = _select_alpha_run_grouped_cv(h_all[tr_m], y_by_name[tname][tr_m], runs[tr_m])
                alpha_by_target[tname] = best_a
                cv_curves_by_target[tname] = cv_map
            else:
                alpha_by_target[tname] = 1000.0

        tr_curves, va_curves, weights_main = _eval_cov_probe_across_sites(z, "", site_names, target_names, alpha_by_target)
        map_alpha = {t: 300.0 for t in target_names}
        mtr_curves, mva_curves, weights_map = _eval_cov_probe_across_sites(z, "map_unk_", site_names, target_names, map_alpha)

        # Head-to-head on held-out wb_val Kind == MAP frames: h_final[:, 0] Linear Probe vs Slot-2 ArrivalHPHead / RadarNet!
        kinds = acts["kind"].numpy()
        is_map = kinds == int(schema_mod.Kind.MAP)
        map_tr_m = tr_m & is_map
        map_va_m = va_m & is_map

        # Fit Door-HP-Ratio probe and Boss-Reached probe strictly on wb_train Kind == MAP frames
        X_map_tr = h_all[map_tr_m]
        reached_tr = (acts["act_boss_reached"].numpy()[map_tr_m] > 0)
        X_door_tr = X_map_tr[reached_tr]
        y_door_ratio_tr = y_by_name["act_boss_door_hp_ratio"][map_tr_m][reached_tr]
        runs_door_tr = runs[map_tr_m][reached_tr]
        a_door, _ = _select_alpha_run_grouped_cv(X_door_tr, y_door_ratio_tr, runs_door_tr)

        d = X_door_tr.shape[1]
        mu_xd = X_door_tr.mean(axis=0)
        mu_yd = float(y_door_ratio_tr.mean())
        Xdc = X_door_tr - mu_xd
        w_door = np.linalg.solve((Xdc.T @ Xdc) / len(Xdc) + np.eye(d) * (a_door / len(Xdc)), (Xdc.T @ (y_door_ratio_tr - mu_yd)) / len(Xdc))

        y_surv_tr = y_by_name["act_boss_reached"][map_tr_m]
        a_surv, _ = _select_alpha_run_grouped_cv(X_map_tr, y_surv_tr, runs[map_tr_m])
        mu_xs = X_map_tr.mean(axis=0)
        mu_ys = float(y_surv_tr.mean())
        Xsc = X_map_tr - mu_xs
        w_surv = np.linalg.solve((Xsc.T @ Xsc) / len(Xsc) + np.eye(d) * (a_surv / len(Xsc)), (Xsc.T @ (y_surv_tr - mu_ys)) / len(Xsc))

        # Evaluate Slot-2 ArrivalHPHead v2.2 on exact same held-out wb_val Kind == MAP chosen-action frames
        radar_ckpt = next(
            (radar_dir / nm for nm in (f"RadarNet_v22_{role}.pt", f"RadarNet_v21_{role}.pt") if (radar_dir / nm).is_file()),
            radar_dir / f"RadarNet_v21_{role}.pt",
        )
        loc_json = vocab_dir / "fair-localization-eng.json"
        engine = IndependentRadarEngine(
            [radar_ckpt],
            vocab_json=vocab_dir / "vocab.json",
            catalog_json=vocab_dir / "catalog.json",
            loc_json=loc_json if loc_json.is_file() else None,
            device="cpu",
            num_threads=4,
            use_bf16_batch=False,
        )

        raw_p = prep_root / "tier2k" / f"macro_raw_frames_{role}.bin.zst"
        probe_door_preds_hp: list[float] = []
        radar_door_preds_hp: list[float] = []
        true_door_hps: list[float] = []
        door_val_runs: list[int] = []

        probe_surv_probs: list[float] = []
        radar_surv_probs: list[float] = []
        true_surv_labels: list[float] = []
        surv_val_runs: list[int] = []
        spirenet_native_pwin: list[float] = []

        for f_idx, rrec in enumerate(iter_raw_frames_archive(raw_p)):
            if rrec["split"] != "val" or int(rrec["kind"]) != int(schema_mod.Kind.MAP):
                continue
            fr = parse_frame(rrec["raw_frame"], verify_hashes=False)
            pub_st, _ = extract_public_state(fr, vocab)
            eff_st = resolve_analysis_state(pub_st)
            dag_map = _extract_map_branch_dag(fr, eff_st, vocab, schema_mod)
            ch_act = int(rrec["chosen_row"])
            if ch_act not in dag_map:
                if not dag_map:
                    continue
                ch_act = next(iter(dag_map.keys()))
            arr_res = engine.predict_arrival_hp_batch(eff_st, [dag_map[ch_act]])
            if not arr_res:
                continue
            rad_door_hp = float(arr_res[0]["door_hp"])
            rad_surv = float(1.0 - arr_res[0]["wipe_prob"])

            hf_vec = h_all[f_idx]
            mhp_i = float(max(1, int(rrec["max_hp"])))
            pr_ratio = float(np.clip((hf_vec - mu_xd) @ w_door + mu_yd, 0.0, 1.25))
            pr_door_hp = pr_ratio * mhp_i
            pr_surv = float(np.clip((hf_vec - mu_xs) @ w_surv + mu_ys, 0.0, 1.0))

            true_surv = float(rrec["act_boss_reached"])
            true_surv_labels.append(true_surv)
            probe_surv_probs.append(pr_surv)
            radar_surv_probs.append(rad_surv)
            surv_val_runs.append(int(rrec["run_idx"]))
            spirenet_native_pwin.append(float(y_by_name["model_pwin_prob"][f_idx]))

            if int(rrec["act_boss_reached"]) > 0:
                true_door_hps.append(float(rrec["act_boss_door_hp"]))
                probe_door_preds_hp.append(pr_door_hp)
                radar_door_preds_hp.append(rad_door_hp)
                door_val_runs.append(int(rrec["run_idx"]))

        td_arr = np.asarray(true_door_hps, dtype=np.float64)
        pd_arr = np.asarray(probe_door_preds_hp, dtype=np.float64)
        rd_arr = np.asarray(radar_door_preds_hp, dtype=np.float64)
        druns_arr = np.asarray(door_val_runs, dtype=np.int32)

        err_p = np.abs(pd_arr - td_arr)
        err_r = np.abs(rd_arr - td_arr)
        mae_ci = _run_cluster_bootstrap_diff_ci(druns_arr, err_p, err_r)

        ts_arr = np.asarray(true_surv_labels, dtype=np.float64)
        ps_arr = np.asarray(probe_surv_probs, dtype=np.float64)
        rs_arr = np.asarray(radar_surv_probs, dtype=np.float64)

        npz_p = out_dir / f"ct_probes_{role}.npz"
        np.savez_compressed(
            npz_p,
            site_names=np.array(site_names),
            target_names=np.array(target_names),
            w_map_door=w_door.astype(np.float32),
            mu_x_map_door=mu_xd.astype(np.float32),
            mu_y_map_door=np.array(mu_yd, dtype=np.float32),
            w_map_surv=w_surv.astype(np.float32),
            mu_x_map_surv=mu_xs.astype(np.float32),
            mu_y_map_surv=np.array(mu_ys, dtype=np.float32),
            **weights_main,
            **weights_map,
        )
        os.chmod(npz_p, 0o600)

        per_role_report[role] = {
            "n_layers": 12 if role == "DEFECT" else 8,
            "n_sites": len(site_names),
            "site_names": site_names,
            "probe_npz_file": npz_p.name,
            "probe_npz_sha256": sha256_file(npz_p),
            "train_frames": int(tr_m.sum()),
            "val_frames": int(va_m.sum()),
            "map_unk_train_frames": int(z["map_unk_train_n"]),
            "map_unk_val_frames": int(z["map_unk_val_n"]),
            "selected_alphas_run_cv": alpha_by_target,
            "run_cv_r2_h_final": {k: v[str(alpha_by_target[k])] for k, v in cv_curves_by_target.items()},
            "all_macro_train_r2": tr_curves,
            "all_macro_val_heldout_r2": va_curves,
            "map_unk_subset_train_r2": mtr_curves,
            "map_unk_subset_val_heldout_r2": mva_curves,
            "head_to_head_wb_val_map": {
                "n_val_map_frames_total": len(ts_arr),
                "n_val_map_frames_boss_reached": len(td_arr),
                "n_val_distinct_runs": int(len(np.unique(surv_val_runs))),
                "h_final_probe_door_hp_mae": round(float(err_p.mean()), 4),
                "slot2_arrival_head_door_hp_mae": round(float(err_r.mean()), 4),
                "door_hp_mae_diff_probe_minus_slot2": round(float((err_p - err_r).mean()), 4),
                "door_hp_mae_diff_run_cluster_ci95": list(mae_ci),
                "h_final_probe_door_hp_rmse": round(float(np.sqrt(np.mean((pd_arr - td_arr) ** 2))), 4),
                "slot2_arrival_head_door_hp_rmse": round(float(np.sqrt(np.mean((rd_arr - td_arr) ** 2))), 4),
                "h_final_probe_boss_surv_brier": round(float(np.mean((ps_arr - ts_arr) ** 2)), 5),
                "slot2_arrival_head_boss_surv_brier": round(float(np.mean((rs_arr - ts_arr) ** 2)), 5),
                "h_final_probe_boss_surv_auroc": _auroc_binary(ts_arr, ps_arr),
                "slot2_arrival_head_boss_surv_auroc": _auroc_binary(ts_arr, rs_arr),
            },
            "wall_seconds": round(time.perf_counter() - tr0, 2),
        }
        h2h = per_role_report[role]["head_to_head_wb_val_map"]
        pmno_b0 = mva_curves["max_pmno_monster_prob"].get("block_0_out", 0.0)
        pmno_hf = mva_curves["max_pmno_monster_prob"].get("h_final", 0.0)
        el_b0 = mva_curves["max_elites_ahead_norm"].get("block_0_in", 0.0)
        el_hf = mva_curves["max_elites_ahead_norm"].get("h_final", 0.0)
        print(
            f"[T05 {r_i}/6 {role} DONE in {per_role_report[role]['wall_seconds']:.1f}s] "
            f"MAP_UNK val R2: PMNO({pmno_b0:.3f}->{pmno_hf:.3f}) Elites({el_b0:.3f}->{el_hf:.3f}) | "
            f"DoorHP MAE: h_final={h2h['h_final_probe_door_hp_mae']:.2f} vs Slot2={h2h['slot2_arrival_head_door_hp_mae']:.2f}",
            flush=True,
        )

    report = {
        "schema": "spirelens_whitebox_t05_probes_ct_v1",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "split_isolation_enforced": True,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "per_role": per_role_report,
    }
    rep_p = out_dir / "ct_probes_report.json"
    rep_b = (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    rep_p.write_bytes(rep_b)
    os.chmod(rep_p, 0o600)
    report["report_sha256"] = hashlib.sha256(rep_b).hexdigest()
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--prep-root", type=Path, required=True)
    ap.add_argument("--lens-ro-dir", type=Path, required=True)
    ap.add_argument("--out-subdir", type=str, default="stage2_t05_probes")
    args = ap.parse_args()
    rep = run_t05(args.base, args.prep_root, args.lens_ro_dir, out_subdir=args.out_subdir)
    print(json.dumps({
        "status": "OK",
        "report_sha256": rep["report_sha256"],
        "wall_seconds": rep["wall_seconds"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
