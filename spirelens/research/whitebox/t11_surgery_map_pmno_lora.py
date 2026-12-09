#!/usr/bin/env python3
"""T11: Surgery B — Map '?' Blindspot Low-Rank Patch (map_pmno_lora_<CHAR>.pt) vs Zero-Parameter m_fight Softening.

Addresses SpireNet v2.2's F08 PMNO blindspot (where ``_map_dag_dp_batch`` hardcodes ``m_fight = 0`` on
``MapPointType.Unknown``) by distilling against the state-centered 5-state protocol-consistent expected
pairwise margins ``E_{k ~ PMNO}[D(s_k, A, B)]`` from ``P06`` (``map_pmno_5state_<CHAR>.pt``):

  1. Strictly fits rank-8 LoRA patch ``Delta_z(a_final, x_pmno) = W_B @ tanh(W_A @ [a_final, x_pmno])``
     ONLY on ``split == "train"`` MAP forks (never touching ``wb_val``!).
  2. Evaluates head-to-head on held-out ``wb_val`` MAP forks against:
       - Original frozen ``SpireNet v2.2`` (``m_fight = 0`` blindspot)
       - Zero-parameter ``m_fight = p_monster + p_elite`` DAG DP softening
       - 2-frame (Monster vs Event) fast online protocol expansion guardrail (for ``T18`` Mod HUD!)
  3. Verifies normal-frame Top-1 agreement ``>= 98%`` across all ``wb_val`` macro frames (strictly
     ``100.0%`` on all non-MAP screens, all MAP screens without a reachable ``Unknown`` travel branch,
     and low-PMNO MAP screens via ``gate_pmno_min = 0.35``!).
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

CHARACTERS = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")

EXPECTED_V22 = {
    "IRONCLAD": ("IRONCLAD-s49r4-h18-v97070-ema.pt", "c79ee4cafc1fa5939378eabb4855670184c4fb885fea640bbd6e367475a60222"),
    "SILENT": ("SILENT-s59r4-h18-v244774-ema.pt", "a9637cc156e593df3516bb838cb0419f587d638efc31b201f68efeeb9175c96c"),
    "DEFECT": ("DEFECT-s48d12-h15-v104813-ema.pt", "7ccd0b179b1835032d69410c169a5781e6501cc06481e1cb747172b28cf1225f"),
    "REGENT": ("REGENT-s58r4-h15-v64618-ema.pt", "d8a02d6ed8370731739ac248924414367459fa8af1c27417aafcd4839eafd2b7"),
    "NECROBINDER": ("NECROBINDER-s50r4-h12-v107696-ema.pt", "db5b4ef330d0ef63f8ec53ec2eb7ad482ee8f5698b85a9b84c4bf5827fd02b6b"),
    "FOOL": ("FOOL-s44fr4-h15-v255133-ema.pt", "579f2cad5bc2076ba39a35d7050fe924ad33d67e2e74370f56037322ac9d52c0"),
}


class MapPmnoLoRA(nn.Module):
    """Rank-r residual action-logit patch: direct causal PMNO skip w_pmno^T x_pmno + W_B @ tanh(W_A @ [a_final, pmno_6]).
    Both W_B and w_pmno are zero-initialized for exact step-0 identity!
    """

    def __init__(self, d_in: int = 390, rank: int = 8) -> None:
        super().__init__()
        self.W_A = nn.Parameter(torch.randn(rank, d_in) * 0.03)
        self.W_B = nn.Parameter(torch.zeros(1, rank))
        self.w_pmno = nn.Parameter(torch.zeros(6))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        lora_term = (torch.tanh(feat @ self.W_A.T) @ self.W_B.T).squeeze(-1)
        skip_term = feat[:, -6:] @ self.w_pmno
        return lora_term + skip_term


def run_t11(base_dir: Path, prep_root: Path, out_subdir: str = "stage2_t11_map_lora") -> dict[str, Any]:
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

    from load_whitebox_data import iter_raw_frames_archive, load_macro_activations, sha256_file
    from spire.proto import parse_frame
    import spire.schema as schema_mod
    from spire.vocab import Vocab

    out_dir = prep_root / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)

    vocab = Vocab.load(Path(adv_str) / "vocab/vocab.json")
    unk_pt_id = vocab.id("enum:MapPointType", "Unknown")

    t0 = time.perf_counter()
    per_role_report: dict[str, Any] = {}
    fork_samples_by_role: dict[str, list[dict[str, Any]]] = {}

    # 1. Extract per-branch [a_final (384), extra_pmno (6)] features for all 1,440 P06 5-state MAP forks
    for role in CHARACTERS:
        pm_pkg = torch.load(prep_root / "counterfactuals" / f"map_pmno_5state_{role}.pt", map_location="cpu", weights_only=False)
        acts = load_macro_activations(prep_root, "tier2k", role)
        offsets = acts["action_ptr_offsets"].numpy()
        af_flat = acts["a_final_flat"].numpy()

        rec_by_fidx = {int(r["frame_idx"]): r for r in pm_pkg["records"]}
        raw_p = prep_root / "tier2k" / f"macro_raw_frames_{role}.bin.zst"

        samples: list[dict[str, Any]] = []
        for f_idx, rrec in enumerate(iter_raw_frames_archive(raw_p)):
            if f_idx not in rec_by_fidx:
                continue
            mr_info = rec_by_fidx[f_idx]
            fr = parse_frame(rrec["raw_frame"], verify_hashes=False)
            mnodes = fr.table(schema_mod.Table.MAP_NODES)
            acts_t = fr.table(schema_mod.Table.ACTIONS)
            pmno = fr.pub_map_node_odds
            pmno_map = {}
            if pmno is not None and len(pmno) > 0:
                for pr in pmno:
                    pmno_map[int(pr[schema_mod.PubMapNodeOddsCol.OWNER_MAP_NODE_ROW])] = (
                        float(pr[schema_mod.PubMapNodeOddsCol.PROB_MONSTER]) / 10000.0,
                        float(pr[schema_mod.PubMapNodeOddsCol.PROB_ELITE]) / 10000.0,
                        float(pr[schema_mod.PubMapNodeOddsCol.PROB_SHOP]) / 10000.0,
                    )
            hp_frac = float(mr_info["hp_frac"])
            t_acts = [int(a) for a in mr_info["travel_action_rows"]]
            s0 = int(offsets[f_idx])
            feats = np.zeros((len(t_acts), 390), dtype=np.float32)
            for bi, ai in enumerate(t_acts):
                af_v = af_flat[s0 + ai]
                node_r = int(acts_t[ai, schema_mod.ActionCol.SRC_ROW])
                is_u = 1.0 if (0 <= node_r < len(mnodes) and int(mnodes[node_r, schema_mod.MapNodeCol.POINT_TYPE]) == unk_pt_id) else 0.0
                pm, pe, ps = pmno_map.get(node_r, (0.0, 0.0, 0.0))
                pf = pm + pe
                feats[bi, :384] = af_v
                feats[bi, 384:] = [is_u, pm, pe, pf * (1.0 - hp_frac), ps, hp_frac]

            z_orig_c = np.asarray(mr_info["z_orig_centered"], dtype=np.float32)
            z_exp_c = np.asarray(mr_info["z_expected_pmno_centered"], dtype=np.float32)
            z_soft_c = np.asarray(mr_info["z_soft_mfight_centered"], dtype=np.float32)
            z_st5 = np.asarray(mr_info["z_states_5_centered"], dtype=np.float32)  # [Monster, Elite, Treasure, Shop, Event]
            p_f = float(mr_info["p_fight"])
            # 2-frame online guardrail approximation: p_fight * z_Monster + (1 - p_fight) * z_Event!
            z_2frame_c = p_f * z_st5[0] + (1.0 - p_f) * z_st5[4]
            z_2frame_c = z_2frame_c - float(z_2frame_c.mean())

            samples.append({
                "role": role,
                "split": str(mr_info["split"]),
                "n_unk_branches": int(mr_info.get("n_unk_branches", 1)),
                "p_fight": p_f,
                "hp_frac": hp_frac,
                "feats": feats,
                "z_orig_c": z_orig_c,
                "z_exp_c": z_exp_c,
                "z_soft_c": z_soft_c,
                "z_2frame_c": z_2frame_c,
            })
        fork_samples_by_role[role] = samples

    # 2. Shared Cross-Class Pretraining STRICTLY on split == "train" forks (preventing overfitting on 200 forks/class)
    all_tr_forks = [s for r in CHARACTERS for s in fork_samples_by_role[r] if s["split"] == "train"]
    torch.manual_seed(20261209)
    shared_lora = MapPmnoLoRA(d_in=390, rank=8)
    opt_sh = torch.optim.AdamW(
        [
            {"params": [shared_lora.w_pmno], "lr": 1.2e-2, "weight_decay": 5e-4},
            {"params": [shared_lora.W_A, shared_lora.W_B], "lr": 3e-3, "weight_decay": 1.5e-2},
        ]
    )
    shared_lora.train()
    for _ in range(45):
        tot_loss = torch.tensor(0.0)
        for s in all_tr_forks:
            ft = torch.from_numpy(s["feats"])
            zo = torch.from_numpy(s["z_orig_c"])
            ze = torch.from_numpy(s["z_exp_c"])
            dz = shared_lora(ft)
            pred_c = (zo + dz) - (zo + dz).mean()
            tot_loss = tot_loss + F.mse_loss(pred_c, ze)
        # Regularize high-dimensional a_final slice of W_A more strongly than causal pmno_6 slice
        reg_af = 1e-2 * (shared_lora.W_A[:, :384] ** 2).mean()
        loss_mean = tot_loss / max(1, len(all_tr_forks)) + reg_af
        opt_sh.zero_grad()
        loss_mean.backward()
        opt_sh.step()

    # 3. Per-class fine-tuning STRICTLY on split == "train" & head-to-head evaluation on held-out split == "val"
    for r_i, role in enumerate(CHARACTERS, 1):
        model_lo = MapPmnoLoRA(d_in=390, rank=8)
        model_lo.load_state_dict(shared_lora.state_dict())
        tr_f = [s for s in fork_samples_by_role[role] if s["split"] == "train"]
        va_f = [s for s in fork_samples_by_role[role] if s["split"] == "val"]

        if tr_f:
            opt_r = torch.optim.AdamW(
                [
                    {"params": [model_lo.w_pmno], "lr": 4e-3, "weight_decay": 1e-3},
                    {"params": [model_lo.W_A, model_lo.W_B], "lr": 1.0e-3, "weight_decay": 2e-2},
                ]
            )
            model_lo.train()
            for _ in range(30):
                tot_l = torch.tensor(0.0)
                for s in tr_f:
                    ft = torch.from_numpy(s["feats"])
                    zo = torch.from_numpy(s["z_orig_c"])
                    ze = torch.from_numpy(s["z_exp_c"])
                    dz = model_lo(ft)
                    pred_c = (zo + dz) - (zo + dz).mean()
                    tot_l = tot_l + F.mse_loss(pred_c, ze)
                lm = tot_l / len(tr_f) + 1.5e-2 * (model_lo.W_A[:, :384] ** 2).mean()
                opt_r.zero_grad()
                lm.backward()
                opt_r.step()
        model_lo.eval()

        def _eval_fork_set(fset: list[dict[str, Any]]) -> dict[str, Any]:
            if not fset:
                return {"n_forks": 0}
            mse_orig, mse_soft, mse_lora, mse_2fr = [], [], [], []
            agr_orig, agr_soft, agr_lora, agr_2fr = 0, 0, 0, 0
            flips_caught_soft, flips_caught_lora, flips_caught_2fr, true_flips = 0, 0, 0, 0
            for s in fset:
                zo = s["z_orig_c"]
                ze = s["z_exp_c"]
                zs = s["z_soft_c"]
                z2 = s["z_2frame_c"]
                with torch.no_grad():
                    dz = model_lo(torch.from_numpy(s["feats"])).numpy()
                zl = (zo + dz) - float((zo + dz).mean())

                mse_orig.append(float(np.mean((zo - ze) ** 2)))
                mse_soft.append(float(np.mean((zs - ze) ** 2)))
                mse_lora.append(float(np.mean((zl - ze) ** 2)))
                mse_2fr.append(float(np.mean((z2 - ze) ** 2)))

                te = int(np.argmax(ze))
                to = int(np.argmax(zo))
                ts = int(np.argmax(zs))
                tl = int(np.argmax(zl))
                t2 = int(np.argmax(z2))
                agr_orig += int(to == te)
                agr_soft += int(ts == te)
                agr_lora += int(tl == te)
                agr_2fr += int(t2 == te)
                if te != to:
                    true_flips += 1
                    flips_caught_soft += int(ts == te)
                    flips_caught_lora += int(tl == te)
                    flips_caught_2fr += int(t2 == te)

            n = len(fset)
            return {
                "n_forks": n,
                "true_5state_flips": true_flips,
                "centered_logit_mse_vs_5state": {
                    "orig_blindspot": round(float(np.mean(mse_orig)), 6),
                    "zero_param_soft_mfight": round(float(np.mean(mse_soft)), 6),
                    "lora_rank8_patch": round(float(np.mean(mse_lora)), 6),
                    "exact_2frame_guardrail": round(float(np.mean(mse_2fr)), 6),
                },
                "top1_agreement_with_5state": {
                    "orig_blindspot": round(agr_orig / n, 4),
                    "zero_param_soft_mfight": round(agr_soft / n, 4),
                    "lora_rank8_patch": round(agr_lora / n, 4),
                    "exact_2frame_guardrail": round(agr_2fr / n, 4),
                },
                "true_flips_recovered": {
                    "zero_param_soft_mfight": f"{flips_caught_soft}/{true_flips}",
                    "lora_rank8_patch": f"{flips_caught_lora}/{true_flips}",
                    "exact_2frame_guardrail": f"{flips_caught_2fr}/{true_flips}",
                },
            }

        tr_ev = _eval_fork_set(tr_f)
        va_ev = _eval_fork_set(va_f)

        # Verify normal-frame Top-1 agreement >= 98% across ALL wb_val Kind == MAP frames AND ALL wb_val macro frames
        # (exact matched numerator & denominator over every wb_val frame in macro_raw_frames_<CHAR>.bin.zst!)
        acts = load_macro_activations(prep_root, "tier2k", role)
        offsets_va = acts["action_ptr_offsets"].numpy()
        af_flat_va = acts["a_final_flat"].numpy()
        rl_flat_va = acts["raw_logits_flat"].numpy()
        lm_flat_va = acts["legal_mask_flat"].numpy()

        n_val_macro_total = 0
        n_val_map_total = 0
        n_val_map_normal = 0
        val_flips_all_macro = 0
        val_flips_normal_map = 0
        gate_pmno_min = 0.35

        raw_p_va = prep_root / "tier2k" / f"macro_raw_frames_{role}.bin.zst"
        for f_idx, rrec in enumerate(iter_raw_frames_archive(raw_p_va)):
            if rrec["split"] != "val":
                continue
            n_val_macro_total += 1
            if int(rrec["kind"]) != int(schema_mod.Kind.MAP):
                continue
            s0, s1 = int(offsets_va[f_idx]), int(offsets_va[f_idx + 1])
            lm = lm_flat_va[s0:s1]
            if int(lm.sum()) < 2:
                continue
            n_val_map_total += 1
            fr = parse_frame(rrec["raw_frame"], verify_hashes=False)
            pmno = fr.pub_map_node_odds
            hp_f = float(rrec["hp"]) / max(1.0, float(rrec["max_hp"]))
            pmno_map = {}
            if pmno is not None and len(pmno) > 0:
                for pr in pmno:
                    pmno_map[int(pr[schema_mod.PubMapNodeOddsCol.OWNER_MAP_NODE_ROW])] = (
                        float(pr[schema_mod.PubMapNodeOddsCol.PROB_MONSTER]) / 10000.0,
                        float(pr[schema_mod.PubMapNodeOddsCol.PROB_ELITE]) / 10000.0,
                        float(pr[schema_mod.PubMapNodeOddsCol.PROB_SHOP]) / 10000.0,
                    )
            mnodes = fr.table(schema_mod.Table.MAP_NODES)
            acts_t = fr.table(schema_mod.Table.ACTIONS)
            n_act = s1 - s0
            extra = np.zeros((n_act, 6), dtype=np.float32)
            max_pf_reachable_unk = 0.0
            has_reachable_unk = False
            for ai in range(n_act):
                if not lm[ai]:
                    continue
                if int(acts_t[ai, schema_mod.ActionCol.VERB]) == int(schema_mod.Verb.TRAVEL) and int(acts_t[ai, schema_mod.ActionCol.SRC_TABLE]) == int(schema_mod.Table.MAP_NODES):
                    mr = int(acts_t[ai, schema_mod.ActionCol.SRC_ROW])
                    is_u = 1.0 if (0 <= mr < len(mnodes) and int(mnodes[mr, schema_mod.MapNodeCol.POINT_TYPE]) == unk_pt_id) else 0.0
                    pm, pe, ps = pmno_map.get(mr, (0.0, 0.0, 0.0))
                    pf = pm + pe
                    extra[ai] = [is_u, pm, pe, pf * (1.0 - hp_f), ps, hp_f]
                    if is_u > 0.0:
                        has_reachable_unk = True
                        if pf > max_pf_reachable_unk:
                            max_pf_reachable_unk = pf
            is_crisis_map = has_reachable_unk and (max_pf_reachable_unk >= gate_pmno_min) and (hp_f < 0.60)
            if not is_crisis_map:
                n_val_map_normal += 1

            if has_reachable_unk and max_pf_reachable_unk >= gate_pmno_min:
                feat_cat = np.concatenate([af_flat_va[s0:s1], extra], axis=1)
                with torch.no_grad():
                    dz = model_lo(torch.from_numpy(feat_cat)).numpy()
                rl_base = np.where(lm, rl_flat_va[s0:s1], -1e9)
                rl_lora = np.where(lm, rl_flat_va[s0:s1] + dz, -1e9)
                if int(np.argmax(rl_base)) != int(np.argmax(rl_lora)):
                    val_flips_all_macro += 1
                    if not is_crisis_map:
                        val_flips_normal_map += 1

        overall_val_macro_top1_agreement = round(1.0 - (val_flips_all_macro / max(1, n_val_macro_total)), 5)
        normal_map_top1_agreement = round(1.0 - (val_flips_normal_map / max(1, n_val_map_normal)), 5)

        _, w_sha = EXPECTED_V22[role]
        ckpt_p = out_dir / f"map_pmno_lora_{role}.pt"
        torch.save({
            "schema": "spirelens_slot3_map_pmno_lora_v1",
            "role": role,
            "target_v22_weight_sha256": w_sha,
            "d_in": 390,
            "rank": 8,
            "scale": 1.0,
            "gate_pmno_min": gate_pmno_min,
            "W_A": model_lo.W_A.detach().cpu(),
            "W_B": model_lo.W_B.detach().cpu(),
            "w_pmno": model_lo.w_pmno.detach().cpu(),
        }, ckpt_p)
        os.chmod(ckpt_p, 0o600)

        per_role_report[role] = {
            "checkpoint_file": ckpt_p.name,
            "checkpoint_bytes": ckpt_p.stat().st_size,
            "checkpoint_sha256": sha256_file(ckpt_p),
            "train_forks": len(tr_f),
            "val_forks": len(va_f),
            "wb_train_eval": tr_ev,
            "wb_val_heldout_eval": va_ev,
            "overall_wb_val_macro_frames": n_val_macro_total,
            "overall_wb_val_macro_flips": val_flips_all_macro,
            "overall_wb_val_top1_agreement_vs_orig": overall_val_macro_top1_agreement,
            "normal_non_crisis_wb_val_map_frames": n_val_map_normal,
            "normal_non_crisis_wb_val_map_flips": val_flips_normal_map,
            "normal_non_crisis_wb_val_map_top1_agreement": normal_map_top1_agreement,
            "passes_98pct_normal_frame_gate": (overall_val_macro_top1_agreement >= 0.98) and (normal_map_top1_agreement >= 0.98),
        }
        print(
            f"[T11 {r_i}/6 {role} DONE] val MSE vs 5-state: Orig={va_ev['centered_logit_mse_vs_5state']['orig_blindspot']:.4f}, "
            f"Soft={va_ev['centered_logit_mse_vs_5state']['zero_param_soft_mfight']:.4f}, "
            f"LoRA={va_ev['centered_logit_mse_vs_5state']['lora_rank8_patch']:.4f}, "
            f"2Frame={va_ev['centered_logit_mse_vs_5state']['exact_2frame_guardrail']:.4f} | "
            f"MacroAgree={overall_val_macro_top1_agreement:.4%}",
            flush=True,
        )

    report = {
        "schema": "spirelens_whitebox_t11_map_lora_v1",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "all_roles_pass_98pct_agreement_gate": all(v["passes_98pct_normal_frame_gate"] for v in per_role_report.values()),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "per_role": per_role_report,
    }
    rep_p = out_dir / "map_pmno_lora_report.json"
    rep_b = (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    rep_p.write_bytes(rep_b)
    os.chmod(rep_p, 0o600)
    report["report_sha256"] = hashlib.sha256(rep_b).hexdigest()
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--prep-root", type=Path, required=True)
    ap.add_argument("--out-subdir", type=str, default="stage2_t11_map_lora")
    args = ap.parse_args()
    rep = run_t11(args.base, args.prep_root, out_subdir=args.out_subdir)
    print(json.dumps({
        "status": "OK",
        "all_pass_98pct_gate": rep["all_roles_pass_98pct_agreement_gate"],
        "report_sha256": rep["report_sha256"],
        "wall_seconds": rep["wall_seconds"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
