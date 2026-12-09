#!/usr/bin/env python3
"""T12: Surgery C — Read-Only Coach Persona Knobs & Thought-Imprint Calibration (persona_presets_<CHAR>.json).

Calibrates 4 read-only coaching perspectives per class for ``SpireLens v4.2+`` (``affects_gameplay: false``):
  1. ``balanced_v22`` ("原版均衡" / "Balanced v2.2"): 1.0x concept bars, 0.0 steering (exact Slot-1 parity).
  2. ``cautious_survival`` ("求稳保命" / "Survival First"): scales up ``T06`` ``short_term_risk`` CAV action
     direction + ``T09`` survival SAE decoder steering vector, calibrated on ``wb_val`` to achieve a
     clean ``6%–20%`` macro decision shift toward safer HP/rest/block lines without deck collapse!
  3. ``archetype_specialist`` ("流派专精" / "Archetype Focus"): scales up ``T06`` ``synergy_mech`` CAV action
     direction + ``T09`` class-archetype SAE decoder steering vector.
  4. ``blindspot_guarded`` ("盲区修正" / "Blindspot Guard"): enables ``T11`` MAP ``PMNO`` 2-frame/LoRA
     guardrail + ``T08`` high-``P(Win)`` combat micro HP-saving head.

Strictly sweeps steering multiplier ``alpha`` ONLY on ``wb_val``, then executes independent ``T04``
live paired rollouts on held-out ``wb_eval_fast`` to prove style migration without win-rate collapse!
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


def _calibrate_action_alpha_on_wb_val(
    acts: dict[str, Any],
    w_dir: np.ndarray,
    apply_kind_names: tuple[str, ...] | None = None,
    target_shift_range: tuple[float, float] = (0.07, 0.18),
    alpha_grid: tuple[float, ...] = (0.50, 0.80, 1.20, 1.80, 2.60, 3.60, 5.00, 7.00, 9.50, 12.50, 16.00, 20.00, 25.00),
) -> tuple[float, list[dict[str, float]]]:
    """Sweep action-space steering multiplier alpha on wb_val macro frames (within apply_kind_names) to hit target_shift_range."""
    splits = acts["splits"]
    kind_names = acts.get("kind_names")
    offsets = acts["action_ptr_offsets"].numpy()
    af_flat = acts["a_final_flat"].numpy()
    rl_flat = acts["raw_logits_flat"].numpy()
    lm_flat = acts["legal_mask_flat"].numpy()
    allowed_set = set(apply_kind_names) if apply_kind_names else None

    val_frames: list[tuple[np.ndarray, np.ndarray]] = []
    for f_i, sp in enumerate(splits):
        if sp != "val":
            continue
        if allowed_set is not None and kind_names is not None and str(kind_names[f_i]) not in allowed_set:
            continue
        s0, s1 = int(offsets[f_i]), int(offsets[f_i + 1])
        lm = lm_flat[s0:s1]
        if int(lm.sum()) < 2:
            continue
        rl = np.where(lm, rl_flat[s0:s1], -1e9)
        dz = af_flat[s0:s1] @ w_dir
        val_frames.append((rl, dz))

    lo_t, hi_t = target_shift_range
    mid_t = 0.5 * (lo_t + hi_t)
    curve: list[dict[str, float]] = []
    best_a = alpha_grid[2]
    best_dist = 1e9

    for a in alpha_grid:
        shifts = 0
        for rl, dz in val_frames:
            if int(np.argmax(rl + a * dz)) != int(np.argmax(rl)):
                shifts += 1
        rate = shifts / max(1, len(val_frames))
        curve.append({"alpha": a, "wb_val_macro_top1_shift_rate": round(rate, 5)})
        dist = abs(rate - mid_t) if (lo_t <= rate <= hi_t) else (abs(rate - mid_t) + 0.2)
        if dist < best_dist:
            best_dist = dist
            best_a = a
    return best_a, curve


def run_t12(
    base_dir: Path,
    prep_root: Path,
    pcbm_subdir: str = "stage2_t06_pcbm",
    sae_subdir: str = "stage3_t07_sae",
    sae_label_subdir: str = "stage3_t09_sae_labels",
    out_subdir: str = "stage3_t12_personas",
    eval_seeds: int = 80,
    workers: int = 16,
) -> dict[str, Any]:
    os.umask(0o077)
    if str(prep_root / "kit") not in sys.path:
        sys.path.insert(0, str(prep_root / "kit"))
    from load_whitebox_data import load_macro_activations, sha256_file
    from t04_eval_paired_intervention import run_paired_evaluation

    out_dir = prep_root / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)

    t0 = time.perf_counter()
    per_role_summary: dict[str, Any] = {}

    for r_i, role in enumerate(CHARACTERS, 1):
        pc_pkg = torch.load(prep_root / pcbm_subdir / f"pc_head_{role}.pt", map_location="cpu", weights_only=False)
        sae_pkg = torch.load(prep_root / sae_subdir / f"sae_raw_dict_{role}.pt", map_location="cpu", weights_only=False)
        named_j = json.loads((prep_root / sae_label_subdir / f"sae_named_{role}.json").read_text(encoding="utf-8"))
        acts = load_macro_activations(prep_root, "tier2k", role)

        # Extract effective 384-d linear action directions from T06 CAV bottleneck for short_term_risk & synergy_mech!
        s_syn0, s_syn1 = pc_pkg["group_slices_base"]["synergy_mech"]
        s_sh0, s_sh1 = pc_pkg["group_slices_base"]["short_term_risk"]

        # Pool across MAP/REST/SHOP for survival direction and CARD_REWARD/SHOP/CARD_SELECT for synergy direction
        def _extract_bar_direction(kinds_use: tuple[str, ...], sl0: int, sl1: int) -> np.ndarray:
            acc = np.zeros((384,), dtype=np.float64)
            cnt = 0
            for kn in kinds_use:
                if kn in pc_pkg["W_C_by_kind"] and kn in pc_pkg["W_head_by_kind"]:
                    wc = pc_pkg["W_C_by_kind"][kn].numpy()[sl0:sl1]     # (m_sub, 384)
                    wh = pc_pkg["W_head_by_kind"][kn].numpy()[sl0:sl1]  # (m_sub,)
                    v = wc.T @ wh
                    nrm = float(np.linalg.norm(v))
                    if nrm > 1e-8:
                        acc += v / nrm
                        cnt += 1
            if cnt == 0:
                return np.zeros((384,), dtype=np.float32)
            out_v = acc / cnt
            return (out_v / max(1e-8, float(np.linalg.norm(out_v)))).astype(np.float32)

        w_surv_dir = _extract_bar_direction(("MAP", "REST", "EVENT", "SHOP"), s_sh0, s_sh1)
        w_syn_dir = _extract_bar_direction(("CARD_REWARD", "SHOP", "CARD_SELECT"), s_syn0, s_syn1)

        # Extract unit-norm SAE decoder column vectors ONLY when the target concept passed T09 mod_eligible_f1_ge_080!
        # Never embed unverified low-purity (< 0.80 F1) SAE vectors into Slot-3 persona_presets_<CHAR>.json.
        W_dec = sae_pkg["state_dict"]["W_dec"].numpy()  # (384, 3072)
        all_eval_c = {c["concept_id"]: c for c in named_j["all_evaluated_concepts"]}
        surv_rec = all_eval_c.get("low_hp_survival_crisis")
        if surv_rec and bool(surv_rec.get("mod_eligible_f1_ge_080")):
            sae_surv_vec = [round(float(x), 6) for x in (-W_dec[:, int(surv_rec["best_latent_idx"])]).astype(np.float32)]
            surv_steer_alpha = 0.15
        else:
            sae_surv_vec = []
            surv_steer_alpha = 0.0

        arch_cands = [
            c for cid, c in all_eval_c.items()
            if cid.startswith(("ic_", "sil_", "def_", "reg_", "nec_", "fool_")) and bool(c.get("mod_eligible_f1_ge_080"))
        ]
        if arch_cands:
            sae_arch_vec = [round(float(x), 6) for x in W_dec[:, int(arch_cands[0]["best_latent_idx"])].astype(np.float32)]
            arch_steer_alpha = 0.15
        else:
            sae_arch_vec = []
            arch_steer_alpha = 0.0

        alpha_surv, curve_surv = _calibrate_action_alpha_on_wb_val(
            acts, w_surv_dir, apply_kind_names=("MAP", "REST", "EVENT", "SHOP"), target_shift_range=(0.08, 0.18)
        )
        alpha_syn, curve_syn = _calibrate_action_alpha_on_wb_val(
            acts, w_syn_dir, apply_kind_names=("CARD_REWARD", "SHOP", "CARD_SELECT"), target_shift_range=(0.08, 0.18)
        )

        _, w_sha = EXPECTED_V22[role]
        preset_obj = {
            "schema": "spirelens_slot3_persona_presets_v1",
            "role": role,
            "target_v22_weight_sha256": w_sha,
            "affects_gameplay": False,
            "default_persona": "balanced_v22",
            "personas": {
                "balanced_v22": {
                    "label_zh": "原版均衡",
                    "label_en": "Balanced v2.2",
                    "bar_multipliers": {"synergy_mech": 1.0, "short_term_risk": 1.0, "long_term_boss": 1.0, "residual": 1.0},
                    "action_alpha": 0.0,
                    "action_linear_w": [],
                    "steer_alpha": 0.0,
                    "steer_vec": [],
                    "apply_kinds": [],
                    "require_out_of_combat": False,
                    "enable_map_guardrail": False,
                    "enable_combat_micro": False,
                },
                "cautious_survival": {
                    "label_zh": "求稳保命",
                    "label_en": "Survival First",
                    "bar_multipliers": {"synergy_mech": 0.85, "short_term_risk": 1.65, "long_term_boss": 1.05, "residual": 0.90},
                    "action_alpha": alpha_surv,
                    "action_linear_w": [round(float(x), 6) for x in w_surv_dir],
                    "steer_alpha": surv_steer_alpha,
                    "steer_vec": sae_surv_vec,
                    "apply_kinds": ["MAP", "REST", "EVENT", "SHOP"],
                    "require_out_of_combat": True,
                    "enable_map_guardrail": True,
                    "enable_combat_micro": True,
                    "wb_val_alpha_sweep": curve_surv,
                },
                "archetype_specialist": {
                    "label_zh": "流派专精",
                    "label_en": "Archetype Focus",
                    "bar_multipliers": {"synergy_mech": 1.65, "short_term_risk": 0.90, "long_term_boss": 1.15, "residual": 0.95},
                    "action_alpha": alpha_syn,
                    "action_linear_w": [round(float(x), 6) for x in w_syn_dir],
                    "steer_alpha": arch_steer_alpha,
                    "steer_vec": sae_arch_vec,
                    "apply_kinds": ["CARD_REWARD", "SHOP", "CARD_SELECT"],
                    "require_out_of_combat": True,
                    "enable_map_guardrail": False,
                    "enable_combat_micro": False,
                    "wb_val_alpha_sweep": curve_syn,
                },
                "blindspot_guarded": {
                    "label_zh": "盲区修正",
                    "label_en": "Blindspot Guard",
                    "bar_multipliers": {"synergy_mech": 1.0, "short_term_risk": 1.15, "long_term_boss": 1.05, "residual": 1.0},
                    "action_alpha": 0.0,
                    "action_linear_w": [],
                    "steer_alpha": 0.0,
                    "steer_vec": [],
                    "apply_kinds": ["MAP", "COMBAT"],
                    "require_out_of_combat": False,
                    "enable_map_guardrail": True,
                    "enable_combat_micro": True,
                },
            },
        }
        p_path = out_dir / f"persona_presets_{role}.json"
        p_bytes = (json.dumps(preset_obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        p_path.write_bytes(p_bytes)
        os.chmod(p_path, 0o600)

        per_role_summary[role] = {
            "preset_file": p_path.name,
            "preset_bytes": len(p_bytes),
            "preset_sha256": hashlib.sha256(p_bytes).hexdigest(),
            "calibrated_alpha_cautious_survival": alpha_surv,
            "calibrated_alpha_archetype_specialist": alpha_syn,
            "wb_val_sweep_cautious": curve_surv,
            "wb_val_sweep_archetype": curve_syn,
        }
        print(f"[T12 {r_i}/6 {role} CALIBRATED] alpha_surv={alpha_surv} alpha_syn={alpha_syn}", flush=True)

    # Live T04 paired verification on held-out wb_eval_fast for IRONCLAD & SILENT personas!
    live_verifications: dict[str, Any] = {}
    for test_role, p_key in (("IRONCLAD", "cautious_survival"), ("SILENT", "archetype_specialist")):
        p_json = out_dir / f"persona_presets_{test_role}.json"
        rep_p = run_paired_evaluation(
            base_dir,
            prep_root,
            test_role,
            f"persona:{p_json}:{p_key}",
            out_dir / f"t04_paired_persona_{test_role}_{p_key}.json",
            split_name="wb_eval_fast",
            limit_seeds=eval_seeds,
            workers=workers,
            run_closed_loop=True,
        )
        live_verifications[f"{test_role}_{p_key}"] = {
            "n_paired_seeds": rep_p["n_paired_seeds"],
            "same_state_counterfactual": rep_p["same_state_counterfactual"],
            "paired_outcomes": rep_p["paired_outcomes"],
            "domain_counters": rep_p["domain_counters"],
            "receipt_sha256": rep_p["sha256"],
        }
        print(
            f"  [T12 Live {test_role} {p_key}] shift={rep_p['same_state_counterfactual']['target_behavior_shift_rate']:.1%} | "
            f"wins: {rep_p['paired_outcomes']['baseline_wins']} -> {rep_p['paired_outcomes']['intervened_wins']} "
            f"(p={rep_p['paired_outcomes']['mcnemar_exact_p_two_sided']:.4f})",
            flush=True,
        )

    report = {
        "schema": "spirelens_whitebox_t12_personas_report_v1",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "per_role": per_role_summary,
        "live_paired_wb_eval_fast": live_verifications,
    }
    rep_p = out_dir / "personas_calibration_report.json"
    rep_b = (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    rep_p.write_bytes(rep_b)
    os.chmod(rep_p, 0o600)
    report["report_sha256"] = hashlib.sha256(rep_b).hexdigest()
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--prep-root", type=Path, required=True)
    ap.add_argument("--pcbm-subdir", type=str, default="stage2_t06_pcbm")
    ap.add_argument("--sae-subdir", type=str, default="stage3_t07_sae")
    ap.add_argument("--sae-label-subdir", type=str, default="stage3_t09_sae_labels")
    ap.add_argument("--out-subdir", type=str, default="stage3_t12_personas")
    ap.add_argument("--eval-seeds", type=int, default=80)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    rep = run_t12(
        args.base,
        args.prep_root,
        pcbm_subdir=args.pcbm_subdir,
        sae_subdir=args.sae_subdir,
        sae_label_subdir=args.sae_label_subdir,
        out_subdir=args.out_subdir,
        eval_seeds=args.eval_seeds,
        workers=args.workers,
    )
    print(json.dumps({
        "status": "OK",
        "report_sha256": rep["report_sha256"],
        "wall_seconds": rep["wall_seconds"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
