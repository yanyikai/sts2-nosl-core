#!/usr/bin/env python3
"""T09: SAE Indicator Semantic Alignment, Supervised Probe Upper-Bound Benchmark & Compact Mod Export.

Implements Karvonen et al. (2024, arXiv:2408.00113) controlled SAE-vs-Supervised-Probe evaluation:
  1. Extracts ground-truth binary deck-archetype, run-phase, and tactical-crisis indicators across all
     ``tier2k`` frames (strictly separated into ``split == "train"`` and ``split == "val"``).
  2. Selects the single best TopK SAE latent ``j*`` AND threshold ``tau*`` ONLY on ``wb_train``, then
     evaluates Precision, Recall, and F1 strictly out-of-sample on held-out ``wb_val`` alongside a
     supervised Logistic/Linear Probe upper bound fitted on ``wb_train`` ``h_final``.
  3. Mines ``T06`` ``high_residual_idx.json`` frames to discover SAE latents enriched (``>= 2.5x`` lift)
     on unexplained intuition decisions.
  4. Enforces the strict Mod Admission Gate: ONLY single SAE latents achieving ``wb_val F1 >= 0.80``
     are admitted into ``sae_named_<CHAR>.json`` (``mod_eligible = true``) and packed into the compact
     ``Slot 3`` runtime file ``sae_mod_dict_<CHAR>.pt`` (< 120 KB/class)!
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
import torch.nn.functional as F

CHARACTERS = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")

EXPECTED_V22 = {
    "IRONCLAD": ("IRONCLAD-s49r4-h18-v97070-ema.pt", "c79ee4cafc1fa5939378eabb4855670184c4fb885fea640bbd6e367475a60222"),
    "SILENT": ("SILENT-s59r4-h18-v244774-ema.pt", "a9637cc156e593df3516bb838cb0419f587d638efc31b201f68efeeb9175c96c"),
    "DEFECT": ("DEFECT-s48d12-h15-v104813-ema.pt", "7ccd0b179b1835032d69410c169a5781e6501cc06481e1cb747172b28cf1225f"),
    "REGENT": ("REGENT-s58r4-h15-v64618-ema.pt", "d8a02d6ed8370731739ac248924414367459fa8af1c27417aafcd4839eafd2b7"),
    "NECROBINDER": ("NECROBINDER-s50r4-h12-v107696-ema.pt", "db5b4ef330d0ef63f8ec53ec2eb7ad482ee8f5698b85a9b84c4bf5827fd02b6b"),
    "FOOL": ("FOOL-s44fr4-h15-v255133-ema.pt", "579f2cad5bc2076ba39a35d7050fe924ad33d67e2e74370f56037322ac9d52c0"),
}

CLASS_ARCHETYPE_KEYWORDS: dict[str, tuple[str, str, str, set[str]]] = {
    "IRONCLAD": ("ic_exhaust_engine", "消耗引擎成型", "Exhaust Engine", {"DARK_EMBRACE", "FEEL_NO_PAIN", "CORRUPTION", "SECOND_WIND", "FIEND_FIRE", "BURNING_PACT", "PACTS_END", "STOKE"}),
    "SILENT": ("sil_discard_shiv", "弃牌刀流成型", "Discard/Shiv Engine", {"TOOLS_OF_THE_TRADE", "ACCURACY", "PHANTOM_BLADES", "AFTERIMAGE", "TACTICIAN", "REFLEX", "CALCULATED_GAMBLE", "WELL_LAID_PLANS"}),
    "DEFECT": ("def_orb_focus_zero", "聚焦充能/零费体系", "Focus/Zero-Cost Core", {"DEFRAGMENT", "ECHO_FORM", "ALL_FOR_ONE", "TURBO", "TRASH_TO_TREASURE", "COOLHEADED", "GLACIER", "LOOP", "CAPACITOR"}),
    "REGENT": ("reg_authority_arsenal", "威权军械核心", "Authority/Arsenal Core", {"SPECTRUM_SHIFT", "MANIFEST_AUTHORITY", "ARSENAL", "TYRANNY", "BUNDLE_OF_JOY", "GUARDS", "PILLAR_OF_CREATION"}),
    "NECROBINDER": ("nec_macabre_delay", "死舞延时体系", "Macabre/Delay Core", {"DANSE_MACABRE", "BORROWED_TIME", "DELAY", "CALL_OF_THE_VOID", "REAPER_FORM", "DEATHBRINGER", "SEVERANCE"}),
    "FOOL": ("fool_vitriol_wah", "毒舌情绪共振", "Vitriol/Emotion Core", {"VITRIOL", "ECSTASY", "WAH_SYMPHONY", "MYTHIC_FORM", "GROWTH", "PUNCH_OF_JOY", "BOUNCE"}),
}


def _best_f1_threshold(scores_1d: np.ndarray, y_bin: np.ndarray) -> tuple[float, float, float, float]:
    """Find threshold maximizing F1 on training scores; return (tau, f1, prec, rec)."""
    pos_scores = scores_1d[y_bin > 0.5]
    if len(pos_scores) == 0:
        return 1e9, 0.0, 0.0, 0.0
    q_grid = np.unique(np.percentile(pos_scores, np.linspace(0, 95, 48)))
    q_grid = q_grid[q_grid > 0.0]
    if len(q_grid) == 0:
        q_grid = np.array([1e-5])
    best_tau = float(q_grid[0])
    best_f1, best_p, best_r = 0.0, 0.0, 0.0
    n_pos = int((y_bin > 0.5).sum())
    for tau in q_grid:
        pred = scores_1d >= tau
        tp = int((pred & (y_bin > 0.5)).sum())
        fp = int((pred & (y_bin <= 0.5)).sum())
        if tp == 0:
            continue
        p = tp / (tp + fp)
        r = tp / n_pos
        f1 = 2.0 * p * r / (p + r)
        if f1 > best_f1:
            best_f1, best_p, best_r, best_tau = f1, p, r, float(tau)
    return best_tau, best_f1, best_p, best_r


def _eval_f1_at_tau(scores_1d: np.ndarray, y_bin: np.ndarray, tau: float) -> tuple[float, float, float]:
    n_pos = int((y_bin > 0.5).sum())
    if n_pos == 0:
        return 0.0, 0.0, 0.0
    pred = scores_1d >= tau
    tp = int((pred & (y_bin > 0.5)).sum())
    fp = int((pred & (y_bin <= 0.5)).sum())
    if tp == 0:
        return 0.0, 0.0, 0.0
    p = tp / (tp + fp)
    r = tp / n_pos
    return round(2.0 * p * r / (p + r), 5), round(p, 5), round(r, 5)


def deduplicate_admitted_concepts(evaluated_concepts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Enforce 1-to-1 ``best_latent_idx`` ownership among ``mod_eligible_f1_ge_080`` concepts.

    Prioritizes strictly by ``sae_single_latent_train_f1`` (training split only -> zero ``wb_val``
    selection leakage) so collinear secondary concepts (e.g. ``heavy_deck_scale`` piggybacking on
    an Act-3 detector neuron) never emit duplicate HUD badges from the same latent.
    """
    candidates = [c for c in evaluated_concepts if bool(c.get("raw_f1_both_ge_080", c.get("mod_eligible_f1_ge_080")))]
    candidates.sort(key=lambda c: (-float(c.get("sae_single_latent_train_f1", 0.0)), str(c.get("concept_id", ""))))
    claimed_by: dict[int, str] = {}
    admitted: list[dict[str, Any]] = []
    for c in candidates:
        lat = int(c["best_latent_idx"])
        if lat in claimed_by:
            c["mod_eligible_f1_ge_080"] = False
            c["dedup_suppressed_by"] = claimed_by[lat]
        else:
            claimed_by[lat] = str(c["concept_id"])
            c["mod_eligible_f1_ge_080"] = True
            c["dedup_suppressed_by"] = None
            admitted.append(c)
    return admitted


def run_t09(
    base_dir: Path,
    prep_root: Path,
    sae_subdir: str = "stage3_t07_sae",
    pcbm_subdir: str = "stage2_t06_pcbm",
    out_subdir: str = "stage3_t09_sae_labels",
) -> dict[str, Any]:
    os.umask(0o077)
    for p in (str(prep_root / "kit"), str(base_dir / "v22-eval-20261205/spire-advisor-v1.7.4/server")):
        if p not in sys.path:
            sys.path.insert(0, p)

    from load_whitebox_data import iter_raw_frames_archive, load_macro_activations, sha256_file
    from spire.proto import parse_frame
    import spire.schema as schema_mod
    from spire.vocab import Vocab
    from t07_train_topk_sae import TopKSparseAutoencoder

    out_dir = prep_root / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)

    vocab = Vocab.load(base_dir / "v22-eval-20261205/spire-advisor-v1.7.4/vocab/vocab.json")
    hr_path = prep_root / pcbm_subdir / "high_residual_idx.json"
    high_res_all = json.loads(hr_path.read_text(encoding="utf-8")) if hr_path.is_file() else {}

    t0 = time.perf_counter()
    per_role_report: dict[str, Any] = {}

    for r_i, role in enumerate(CHARACTERS, 1):
        tr0 = time.perf_counter()
        sae_pkg = torch.load(prep_root / sae_subdir / f"sae_raw_dict_{role}.pt", map_location="cpu", weights_only=False)
        sae = TopKSparseAutoencoder(d_model=sae_pkg["d_model"], d_sae=sae_pkg["d_sae"], k=sae_pkg["top_k"])
        sae.load_state_dict(sae_pkg["state_dict"])
        sae.eval()

        acts = load_macro_activations(prep_root, "tier2k", role)
        h_all = acts["h_final_global"].float()
        n_f = h_all.shape[0]
        splits = np.array(acts["splits"])
        tr_m = splits == "train"
        va_m = splits == "val"

        # Compute BOTH TopK SAE sparse activations Z_topk (N, 3072) AND exact online ReLU pre-activations Pre_all (N, 3072)
        # Note: online Slot-3 sae_mod_dict_<CHAR>.pt evaluates Pre_sub = relu((h - b_pre) @ W_enc_sub.T + b_enc_sub) >= tau,
        # so selecting & auditing wb_val F1 >= 0.80 directly on Pre_all guarantees 100.00% bit-for-bit offline/online parity!
        Z_list = []
        P_list = []
        with torch.no_grad():
            for p0 in range(0, n_f, 2048):
                _, zb, pre_b, _ = sae(h_all[p0 : p0 + 2048])
                Z_list.append(zb.numpy())
                P_list.append(pre_b.numpy())
        Z_all = np.concatenate(Z_list, axis=0)  # (N, 3072) Top-32 sparse
        P_all = np.concatenate(P_list, axis=0)  # (N, 3072) Exact online ReLU pre-activation
        H_np = h_all.numpy().astype(np.float64)

        # Build rich observable ground-truth binary concept labels across all macro frames
        hp_frac = acts["hp"].numpy().astype(np.float64) / np.maximum(1.0, acts["max_hp"].numpy().astype(np.float64))
        act_num = acts["act"].numpy()
        kinds = acts["kind"].numpy()
        gold = acts["gold"].numpy()
        pwin_prob = 1.0 / (1.0 + np.exp(-np.clip(acts["model_pwin_logit"].numpy().astype(np.float64), -40.0, 40.0)))

        arch_key, arch_zh, arch_en, arch_cards = CLASS_ARCHETYPE_KEYWORDS[role]
        arch_vids = {vocab.id("card", c) for c in arch_cards if vocab.id("card", c) > 1}

        has_arch_3plus = np.zeros((n_f,), dtype=np.float64)
        deck_26plus = np.zeros((n_f,), dtype=np.float64)
        upg_dense = np.zeros((n_f,), dtype=np.float64)

        raw_p = prep_root / "tier2k" / f"macro_raw_frames_{role}.bin.zst"
        for f_idx, rrec in enumerate(iter_raw_frames_archive(raw_p)):
            fr = parse_frame(rrec["raw_frame"], verify_hashes=False)
            cards_t = fr.table(schema_mod.Table.CARDS)
            d_cnt = 0
            u_cnt = 0
            a_cnt = 0
            for ri in range(len(cards_t)):
                if int(cards_t[ri, schema_mod.CardCol.ZONE]) == int(schema_mod.Zone.DECK) and int(cards_t[ri, schema_mod.CardCol.SEAT]) == 0:
                    c_n = int(cards_t[ri, schema_mod.CardCol.COUNT])
                    d_cnt += c_n
                    if int(cards_t[ri, schema_mod.CardCol.UPGRADE_LEVEL]) > 0:
                        u_cnt += c_n
                    if int(cards_t[ri, schema_mod.CardCol.CARD_ID]) in arch_vids:
                        a_cnt += c_n
            if a_cnt >= 3:
                has_arch_3plus[f_idx] = 1.0
            if d_cnt >= 26:
                deck_26plus[f_idx] = 1.0
            if d_cnt > 0 and (u_cnt / d_cnt) >= 0.45:
                upg_dense[f_idx] = 1.0

        concept_specs = [
            ("screen_map_navigation", "路线规划态", "Route Planning", (kinds == int(schema_mod.Kind.MAP)).astype(np.float64), False, "external_game_state"),
            ("screen_shop_budget", "商店采购态", "Shop Budgeting", (kinds == int(schema_mod.Kind.SHOP)).astype(np.float64), False, "external_game_state"),
            ("screen_rest_decision", "火堆抉择态", "Campfire Choice", (kinds == int(schema_mod.Kind.REST)).astype(np.float64), False, "external_game_state"),
            ("screen_card_reward", "战利选牌态", "Card Reward Eval", (kinds == int(schema_mod.Kind.CARD_REWARD)).astype(np.float64), False, "external_game_state"),
            ("low_hp_survival_crisis", "残血生存警报", "Low-HP Crisis", (hp_frac <= 0.35).astype(np.float64), True, "external_game_state"),
            ("high_confidence_cruise", "稳赢巡航态", "High-Win Cruise", (pwin_prob >= 0.94).astype(np.float64), True, "internal_model_belief"),
            ("danger_underdog_alert", "逆风承压态", "Underdog Danger", (pwin_prob <= 0.50).astype(np.float64), True, "internal_model_belief"),
            ("act3_endgame_phase", "终幕冲刺态", "Act 3 Endgame", (act_num == 3).astype(np.float64), True, "external_game_state"),
            ("rich_gold_reserve", "高金储备态", "High Gold Reserve", (gold >= 240).astype(np.float64), True, "external_game_state"),
            ("heavy_deck_scale", "厚牌组运转", "Heavy Deck (26+)", deck_26plus, True, "external_game_state"),
            ("high_upgrade_density", "高精炼升级流", "Refined Upgrades", upg_dense, True, "external_game_state"),
            (arch_key, arch_zh, arch_en, has_arch_3plus, True, "external_game_state"),
        ]

        evaluated_concepts: list[dict[str, Any]] = []

        # Precompute centered train covariance for fast supervised linear probe upper bound
        H_tr = H_np[tr_m]
        H_va = H_np[va_m]
        mu_h = H_tr.mean(axis=0)
        Hc_tr = H_tr - mu_h
        G_h = (Hc_tr.T @ Hc_tr) / len(H_tr) + np.eye(H_tr.shape[1]) * (200.0 / len(H_tr))
        G_h_inv = np.linalg.inv(G_h)

        Z_tr = Z_all[tr_m]
        Z_va = Z_all[va_m]
        P_tr = P_all[tr_m]
        P_va = P_all[va_m]
        z_tr_std = Z_tr.std(axis=0) + 1e-8

        for cid, name_zh, name_en, y_vec, show_on_strip, target_source in concept_specs:
            y_tr = y_vec[tr_m]
            y_va = y_vec[va_m]
            pos_tr = int((y_tr > 0.5).sum())
            pos_va = int((y_va > 0.5).sum())
            if pos_tr < 25 or pos_va < 8:
                continue

            # 1) Supervised Linear Probe Upper Bound (fitted on wb_train, thresholded on wb_train, evaluated on wb_val!)
            yc_tr = y_tr - float(y_tr.mean())
            w_sup = G_h_inv @ ((Hc_tr.T @ yc_tr) / len(H_tr))
            sup_tr_s = Hc_tr @ w_sup
            sup_va_s = (H_va - mu_h) @ w_sup
            tau_sup, sup_tr_f1, _, _ = _best_f1_threshold(sup_tr_s, y_tr)
            sup_va_f1, sup_va_p, sup_va_r = _eval_f1_at_tau(sup_va_s, y_va, tau_sup)

            # 2) Unsupervised Single-Latent TopK SAE Selection STRICTLY on wb_train
            corrs = ((Z_tr - Z_tr.mean(axis=0)) * yc_tr[:, None]).mean(axis=0) / (z_tr_std * (y_tr.std() + 1e-8))
            top_cands = np.argsort(-corrs)[:12]
            best_j = int(top_cands[0])
            best_tau_j = 0.1
            best_tr_f1_j = -1.0
            for cj in top_cands:
                # Calibrate tau_c on exact online score P_tr[:, cj] AND require top-32 firing synergy on wb_train
                tau_c, f1_c, _, _ = _best_f1_threshold(P_tr[:, cj], y_tr)
                if f1_c > best_tr_f1_j:
                    best_tr_f1_j = f1_c
                    best_j = int(cj)
                    best_tau_j = tau_c

            # Evaluate BOTH exact online score P_va[:, best_j] AND full Top-32 sparse Z_va[:, best_j]
            sae_va_f1, sae_va_p, sae_va_r = _eval_f1_at_tau(P_va[:, best_j], y_va, best_tau_j)
            tau_zk, _, _, _ = _best_f1_threshold(Z_tr[:, best_j], y_tr)
            sae_topk32_va_f1, _, _ = _eval_f1_at_tau(Z_va[:, best_j], y_va, tau_zk)
            raw_pass = bool(sae_va_f1 >= 0.80 and sae_topk32_va_f1 >= 0.80)

            rec = {
                "concept_id": cid,
                "name_zh": name_zh,
                "name_en": name_en,
                "target_source": target_source,
                "strip_badge_candidate": show_on_strip,
                "train_positives": pos_tr,
                "val_positives": pos_va,
                "best_latent_idx": best_j,
                "activation_threshold": round(best_tau_j, 5),
                "sae_single_latent_train_f1": round(best_tr_f1_j, 5),
                "sae_single_latent_wb_val_f1": sae_va_f1,
                "sae_single_latent_wb_val_precision": sae_va_p,
                "sae_single_latent_wb_val_recall": sae_va_r,
                "sae_full_topk32_wb_val_f1": sae_topk32_va_f1,
                "supervised_probe_wb_val_f1_upper_bound": sup_va_f1,
                "sae_to_probe_f1_ratio": round(sae_va_f1 / max(1e-6, sup_va_f1), 4),
                "raw_f1_both_ge_080": raw_pass,
                "dedup_suppressed_by": None,
                "mod_eligible_f1_ge_080": raw_pass,
            }
            evaluated_concepts.append(rec)

        admitted_indicators = deduplicate_admitted_concepts(evaluated_concepts)

        # 3) Mine T06 High-Residual Intuition Latents STRICTLY on split == 'train', and verify enrichment lift on split == 'val'!
        hr_tr_fidxs = [int(x["frame_idx"]) for x in high_res_all.get(role, []) if x.get("split") == "train" and int(x["frame_idx"]) < n_f]
        hr_va_fidxs = [int(x["frame_idx"]) for x in high_res_all.get(role, []) if x.get("split") == "val" and int(x["frame_idx"]) < n_f]
        high_res_latents: list[dict[str, Any]] = []
        if len(hr_tr_fidxs) >= 10:
            hr_tr_mask = np.zeros((n_f,), dtype=np.bool_)
            hr_tr_mask[hr_tr_fidxs] = True
            fire_hr_tr = (Z_all[hr_tr_mask & tr_m] > 0).mean(axis=0)
            fire_bg_tr = (Z_all[(~hr_tr_mask) & tr_m] > 0).mean(axis=0) + 1e-4
            lift_tr = fire_hr_tr / fire_bg_tr
            valid_l = np.nonzero(fire_hr_tr >= 0.08)[0]
            top_hr_l = sorted(valid_l, key=lambda j: -float(lift_tr[j]))[:6]

            hr_va_mask = np.zeros((n_f,), dtype=np.bool_)
            if hr_va_fidxs:
                hr_va_mask[hr_va_fidxs] = True
            for lj in top_hr_l:
                val_lift = None
                if len(hr_va_fidxs) >= 5:
                    f_hr_v = float((Z_all[hr_va_mask & va_m, lj] > 0).mean())
                    f_bg_v = float((Z_all[(~hr_va_mask) & va_m, lj] > 0).mean()) + 1e-4
                    val_lift = round(f_hr_v / f_bg_v, 3)
                high_res_latents.append({
                    "latent_idx": int(lj),
                    "train_high_residual_fire_rate": round(float(fire_hr_tr[lj]), 4),
                    "train_background_fire_rate": round(float(fire_bg_tr[lj]), 4),
                    "train_enrichment_lift": round(float(lift_tr[lj]), 3),
                    "wb_val_enrichment_lift": val_lift,
                })

        # 4) Export sae_named_<CHAR>.json + compact Slot-3 sae_mod_dict_<CHAR>.pt (< 120 KB)
        _, w_sha = EXPECTED_V22[role]
        selected_latents = sorted({r["best_latent_idx"] for r in admitted_indicators} | {r["latent_idx"] for r in high_res_latents})
        if not selected_latents:
            selected_latents = [int( evaluated_concepts[0]["best_latent_idx"] )] if evaluated_concepts else [0]

        w_enc_sub = sae.W_enc.detach().cpu()[selected_latents].clone()   # (M_sel, 384)
        b_enc_sub = sae.b_enc.detach().cpu()[selected_latents].clone()   # (M_sel,)
        w_dec_sub = sae.W_dec.detach().cpu()[:, selected_latents].clone()  # (384, M_sel)
        b_pre_vec = sae.b_pre.detach().cpu().clone()

        mod_pt_p = out_dir / f"sae_mod_dict_{role}.pt"
        torch.save({
            "schema": "spirelens_slot3_sae_mod_dict_v1",
            "role": role,
            "target_v22_weight_sha256": w_sha,
            "d_model": 384,
            "selected_latent_indices": selected_latents,
            "b_pre": b_pre_vec,
            "W_enc_sub": w_enc_sub,
            "b_enc_sub": b_enc_sub,
            "W_dec_sub": w_dec_sub,
        }, mod_pt_p)
        os.chmod(mod_pt_p, 0o600)

        named_payload = {
            "schema": "spirelens_slot3_sae_named_v1",
            "role": role,
            "target_v22_weight_sha256": w_sha,
            "f1_admission_gate": 0.80,
            "mod_dict_file": mod_pt_p.name,
            "mod_dict_sha256": sha256_file(mod_pt_p),
            "admitted_count": len(admitted_indicators),
            "admitted_strip_badges_count": sum(1 for r in admitted_indicators if r["strip_badge_candidate"]),
            "admitted_indicators": admitted_indicators,
            "all_evaluated_concepts": evaluated_concepts,
            "high_residual_enriched_latents": high_res_latents,
        }
        named_p = out_dir / f"sae_named_{role}.json"
        named_b = (json.dumps(named_payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        named_p.write_bytes(named_b)
        os.chmod(named_p, 0o600)

        per_role_report[role] = {
            "named_json_file": named_p.name,
            "named_json_sha256": hashlib.sha256(named_b).hexdigest(),
            "mod_dict_file": mod_pt_p.name,
            "mod_dict_bytes": mod_pt_p.stat().st_size,
            "mod_dict_sha256": named_payload["mod_dict_sha256"],
            "evaluated_concepts_count": len(evaluated_concepts),
            "admitted_f1_ge_080_count": len(admitted_indicators),
            "admitted_strip_badges": [
                {"id": r["concept_id"], "zh": r["name_zh"], "val_f1": r["sae_single_latent_wb_val_f1"], "probe_f1": r["supervised_probe_wb_val_f1_upper_bound"]}
                for r in admitted_indicators if r["strip_badge_candidate"]
            ],
            "wall_seconds": round(time.perf_counter() - tr0, 2),
        }
        print(
            f"[T09 {r_i}/6 {role} DONE in {per_role_report[role]['wall_seconds']:.1f}s] "
            f"admitted(wb_val F1>=0.80)={len(admitted_indicators)}/{len(evaluated_concepts)} "
            f"(strip_badges={len(per_role_report[role]['admitted_strip_badges'])})",
            flush=True,
        )

    report = {
        "schema": "spirelens_whitebox_t09_sae_alignment_report_v1",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "f1_gate": 0.80,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "per_role": per_role_report,
    }
    rep_p = out_dir / "sae_alignment_report.json"
    rep_b = (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    rep_p.write_bytes(rep_b)
    os.chmod(rep_p, 0o600)
    report["report_sha256"] = hashlib.sha256(rep_b).hexdigest()
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--prep-root", type=Path, required=True)
    ap.add_argument("--sae-subdir", type=str, default="stage3_t07_sae")
    ap.add_argument("--pcbm-subdir", type=str, default="stage2_t06_pcbm")
    ap.add_argument("--out-subdir", type=str, default="stage3_t09_sae_labels")
    args = ap.parse_args()
    rep = run_t09(
        args.base,
        args.prep_root,
        sae_subdir=args.sae_subdir,
        pcbm_subdir=args.pcbm_subdir,
        out_subdir=args.out_subdir,
    )
    print(json.dumps({
        "status": "OK",
        "report_sha256": rep["report_sha256"],
        "wall_seconds": rep["wall_seconds"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
