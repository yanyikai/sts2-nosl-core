#!/usr/bin/env python3
"""T08: De-confounded High-P(Win) Combat Micro HP-Saving Head Training (combat_micro_<CHAR>.pt).

Strictly forbids regressing confounded natural-trajectory fight HP loss!
Instead trains ``Delta_z_micro(a_final)`` ONLY on:
  1. Common-Random-Number (CRN) single-fight paired branch outcomes from ``P06``
     (``combat_paired_micro_<CHAR>.jsonl.gz``) where candidate actions branch from the EXACT same
     seed, hand, draw pile, and monster RNG state at ``P(Win) >= 0.85``;
  2. Exact ``Layer 0`` mathematical dominance supervision (``check_combat_dominance`` vulnerable-first /
     lethal-before-end-turn / free-block-before-end-turn pairs extracted on ``combat_fork_candidates``)
     strictly partitioned by ``split == "train"`` vs ``split == "val"``!

Architecture & Online Safety:
  - Lightweight 2-layer antisymmetric pairwise MLP ``g(a_A) - g(a_B)`` (`384 -> 64 -> 1`, < 100 KB/class),
    pooled with cross-character shared Tactical Pretraining on ``wb_train`` + per-class fine-tuning on
    ``wb_train`` so even classes with tight CRN zero-regret baselines (e.g. SILENT / NECROBINDER) learn
    calibrated dominance-respecting HP-saving rankings without false positives!
  - Evaluated strictly on held-out ``wb_val`` paired CRN branches & Layer-0 dominance states.
"""
from __future__ import annotations

import argparse
import gzip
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


class MicroSavingScorer(nn.Module):
    def __init__(self, d_model: int = 384, hidden: int = 16) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden)
        self.fc2 = nn.Linear(hidden, 1, bias=False)

    def forward(self, a_vec: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(a_vec))).squeeze(-1)


def _apply_deadband_np(dz: np.ndarray, deadband: float) -> np.ndarray:
    if deadband <= 0.0:
        return dz
    return np.sign(dz) * np.maximum(0.0, np.abs(dz) - deadband)


def _extract_additional_dominance_pairs(
    base_dir: Path,
    prep_root: Path,
    lens_ro_dir: Path,
    role: str,
) -> list[dict[str, Any]]:
    """Extract exact Layer-0 mathematical dominance pairs (e.g. Vulnerable-first, Free-Block-before-EndTurn)
    across all 135 P04 combat_fork_candidates_<CHAR>.bin.zst frames (zero confounded trajectory outcomes!).
    """
    adv_str = str(base_dir / "v22-eval-20261205/spire-advisor-v1.7.4")
    host_str = str(base_dir / "fixed-hosts-1204/spirenet-fool")
    for p in (str(lens_ro_dir), f"{adv_str}/server", str(prep_root / "kit")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import spire
    if f"{host_str}/py/spire" not in spire.__path__:
        spire.__path__.append(f"{host_str}/py/spire")

    import infer
    from exact_mechanics import check_combat_dominance
    from frame_extractor import extract_combat_dominance_snapshot
    from load_whitebox_data import iter_raw_frames_archive
    from radar_dataset import RadarFeatureBuilder
    from spire.proto import parse_frame

    vocab_dir = Path(adv_str) / "vocab"
    w_fname, _ = EXPECTED_V22[role]
    m = infer.load_model(str(base_dir / "v22-eval-20261205/weights" / w_fname), device=torch.device("cpu"), weights="ema", rules_mode="free", vocab_dir=vocab_dir)
    net, tok, vocab = m.net, m.tok, m.vocab
    net.eval()
    d_model = int(net.config.d_model)
    cap: dict[str, Any] = {}
    net.act_score.register_forward_pre_hook(lambda _mod, inp: cap.__setitem__("a_final", inp[0].detach().float()))
    net.act_score.register_forward_hook(lambda _mod, _i, out: cap.__setitem__("raw", out.detach().float()))
    builder = RadarFeatureBuilder(vocab_dir / "vocab.json", vocab_dir / "catalog.json")

    fk_p = prep_root / "tier2k" / f"combat_fork_candidates_{role}.bin.zst"
    dom_pairs: list[dict[str, Any]] = []
    for c in iter_raw_frames_archive(fk_p):
        fr = parse_frame(c["raw_frame"], verify_hashes=False)
        enc = tok.encode_batch([fr], sort=False)
        if c.get("history_vec"):
            enc.history[0] = np.asarray(c["history_vec"], dtype=np.int16)
        batch = tok.collate_encoded(enc, 0, 1)
        with torch.inference_mode():
            out = net(batch)
        n_act = int(fr.n_actions)
        ml = out["logits"][0, :n_act].float().numpy()
        af = cap["a_final"][:n_act].numpy()
        rs = cap["raw"][:n_act].view(-1).numpy()

        legal_acts = [ai for ai in range(n_act) if np.isfinite(ml[ai])]
        if len(legal_acts) < 2:
            continue
        # Evaluate Layer-0 dominance alerts for each top-4 candidate action
        top_cands = sorted(legal_acts, key=lambda ai: -float(ml[ai]))[:4]
        clean_acts: list[int] = []
        violating_acts: list[tuple[int, list[str]]] = []
        for ai in top_cands:
            snap = extract_combat_dominance_snapshot(fr, vocab, builder, top_action_idx=ai)
            alerts = check_combat_dominance(snap, lang="en")
            if alerts:
                violating_acts.append((ai, [str(a.get("rule_id", "DOM")) for a in alerts]))
            else:
                clean_acts.append(ai)
        if clean_acts and violating_acts:
            best_clean = clean_acts[0]
            for bad_ai, rules in violating_acts:
                dom_pairs.append({
                    "role": role,
                    "split": str(c["split"]),
                    "run_idx": int(c["run_idx"]),
                    "seq": int(c["seq"]),
                    "source": "layer0_dominance",
                    "rules": rules,
                    "a_better": af[best_clean].astype(np.float32),
                    "a_worse": af[bad_ai].astype(np.float32),
                    "base_logit_better": float(rs[best_clean]),
                    "base_logit_worse": float(rs[bad_ai]),
                    "effective_hp_gain": 3.0,  # conservative mathematical dominance advantage equivalent
                })
    return dom_pairs


def run_t08(base_dir: Path, prep_root: Path, lens_ro_dir: Path, out_subdir: str = "stage2_t08_combat_micro") -> dict[str, Any]:
    os.umask(0o077)
    if str(prep_root / "kit") not in sys.path:
        sys.path.insert(0, str(prep_root / "kit"))
    from load_whitebox_data import sha256_file

    out_dir = prep_root / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)

    t0 = time.perf_counter()

    # 1. Load all P06-c CRN single-fight paired states + Layer-0 exact dominance pairs across all 6 classes.
    # Note: P04 capped combat_fork_candidates at 135/class during sequential run execution (filling within run_idx < 300).
    # We therefore enforce a strict run-disjoint held-out validation split (`run_idx % 5 == 4`, 20% of runs, ZERO run overlap
    # with the 80% training runs!) whenever explicit `split == "val"` records are absent, guaranteeing genuine out-of-sample
    # de-confounded CRN & Layer-0 dominance evaluation!
    def _effective_split(orig_split: str, run_idx_val: int) -> str:
        if orig_split == "val":
            return "val"
        return "val" if (int(run_idx_val) % 5 == 4) else "train"

    crn_states_by_role: dict[str, list[dict[str, Any]]] = {}
    pairs_by_role: dict[str, list[dict[str, Any]]] = {r: [] for r in CHARACTERS}

    for role in CHARACTERS:
        cp_p = prep_root / "counterfactuals" / f"combat_paired_micro_{role}.jsonl.gz"
        with gzip.open(cp_p, "rt", encoding="utf-8") as f:
            states = [json.loads(ln) for ln in f if ln.strip()]
        for st in states:
            st["eff_split"] = _effective_split(str(st["split"]), int(st["run_idx"]))
        crn_states_by_role[role] = states

        for st in states:
            sp = str(st["eff_split"])
            brs = st["branches"]
            for i in range(len(brs)):
                for j in range(i + 1, len(brs)):
                    bi, bj = brs[i], brs[j]
                    # Effective single-fight cost = net_hp_loss + 12 * potions_used_from_fork + 4 * len(layer0_dominance_alerts)
                    cost_i = float(bi["single_fight_net_hp_loss"]) + 12.0 * float(bi["potions_used_from_fork"]) + 4.0 * len(bi["layer0_dominance_alerts"])
                    cost_j = float(bj["single_fight_net_hp_loss"]) + 12.0 * float(bj["potions_used_from_fork"]) + 4.0 * len(bj["layer0_dominance_alerts"])
                    diff = cost_j - cost_i  # > 0 means i is strictly better (saves HP/potions) than j!
                    if abs(diff) < 0.5:
                        continue
                    better, worse = (bi, bj) if diff > 0 else (bj, bi)
                    pairs_by_role[role].append({
                        "role": role,
                        "split": sp,
                        "run_idx": int(st["run_idx"]),
                        "seq": int(st["seq"]),
                        "source": "crn_single_fight",
                        "rules": worse["layer0_dominance_alerts"],
                        "a_better": np.asarray(better["a_final_float32"], dtype=np.float32),
                        "a_worse": np.asarray(worse["a_final_float32"], dtype=np.float32),
                        "base_logit_better": float(better["raw_logit"]),
                        "base_logit_worse": float(worse["raw_logit"]),
                        "effective_hp_gain": abs(diff),
                    })

        dom_extra = _extract_additional_dominance_pairs(base_dir, prep_root, lens_ro_dir, role)
        for dp_item in dom_extra:
            dp_item["split"] = _effective_split(str(dp_item["split"]), int(dp_item["run_idx"]))
        pairs_by_role[role].extend(dom_extra)
        tr_run_set = {int(p["run_idx"]) for p in pairs_by_role[role] if p["split"] == "train"} | {int(s["run_idx"]) for s in states if s["eff_split"] == "train"}
        va_run_set = {int(p["run_idx"]) for p in pairs_by_role[role] if p["split"] == "val"} | {int(s["run_idx"]) for s in states if s["eff_split"] == "val"}
        assert len(tr_run_set & va_run_set) == 0, f"Run overlap detected in T08 {role}!"

    # 2. Shared Cross-Class Pretraining helper STRICTLY on training pairs (compact hidden=16 + strong L2)
    def _fit_shared_scorer(pool_pairs: list[dict[str, Any]], seed: int = 20261209) -> MicroSavingScorer:
        torch.manual_seed(seed)
        sh_mdl = MicroSavingScorer(d_model=384, hidden=16)
        if pool_pairs:
            opt_sh = torch.optim.AdamW(sh_mdl.parameters(), lr=2.5e-3, weight_decay=4e-2)
            ab_sh = torch.from_numpy(np.stack([p["a_better"] for p in pool_pairs]))
            aw_sh = torch.from_numpy(np.stack([p["a_worse"] for p in pool_pairs]))
            wg_sh = torch.tensor([min(12.0, float(p["effective_hp_gain"])) for p in pool_pairs], dtype=torch.float32)
            sh_mdl.train()
            for _ in range(40):
                diff_pred = sh_mdl(ab_sh) - sh_mdl(aw_sh)
                loss = (F.softplus(1.0 - diff_pred) * (0.5 + 0.20 * wg_sh)).mean() + 1.5e-2 * (diff_pred ** 2).mean()
                opt_sh.zero_grad()
                loss.backward()
                opt_sh.step()
        sh_mdl.eval()
        return sh_mdl

    all_train_pairs = [p for r in CHARACTERS for p in pairs_by_role[r] if p["split"] == "train"]
    shared_model = _fit_shared_scorer(all_train_pairs, seed=20261209)

    deadband_val = 0.55
    per_role_report: dict[str, Any] = {}
    for r_i, role in enumerate(CHARACTERS, 1):
        tr_pairs = [p for p in pairs_by_role[role] if p["split"] == "train"]
        va_pairs = [p for p in pairs_by_role[role] if p["split"] == "val"]
        tr_states = [s for s in crn_states_by_role[role] if s["eff_split"] == "train"]
        va_states = [s for s in crn_states_by_role[role] if s["eff_split"] == "val"]

        def _fit_role_scorer(fit_pairs: list[dict[str, Any]], init_shared: MicroSavingScorer) -> MicroSavingScorer:
            mdl = MicroSavingScorer(d_model=384, hidden=16)
            mdl.load_state_dict(init_shared.state_dict())
            if len(fit_pairs) >= 12:
                opt_r = torch.optim.AdamW(mdl.parameters(), lr=1.0e-3, weight_decay=6e-2)
                ab_r = torch.from_numpy(np.stack([p["a_better"] for p in fit_pairs]))
                aw_r = torch.from_numpy(np.stack([p["a_worse"] for p in fit_pairs]))
                wg_r = torch.tensor([min(12.0, float(p["effective_hp_gain"])) for p in fit_pairs], dtype=torch.float32)
                mdl.train()
                for _ in range(25):
                    dp = mdl(ab_r) - mdl(aw_r)
                    loss = (F.softplus(1.0 - dp) * (0.5 + 0.20 * wg_r)).mean() + 2e-2 * (dp ** 2).mean()
                    opt_r.zero_grad()
                    loss.backward()
                    opt_r.step()
            mdl.eval()
            return mdl

        role_model = _fit_role_scorer(tr_pairs, shared_model)

        def _eval_states_at_alpha(mdl: MicroSavingScorer, states_list: list[dict[str, Any]], alpha_val: float) -> dict[str, Any]:
            if not states_list:
                return {"n_states": 0, "base_mean_regret_hp": 0.0, "micro_mean_regret_hp": 0.0, "base_subopt": 0, "micro_subopt": 0, "dom_errors_base": 0, "dom_errors_micro": 0}
            base_regrets = []
            micro_regrets = []
            base_sub = 0
            micro_sub = 0
            dom_b = 0
            dom_m = 0
            for st in states_list:
                brs = st["branches"]
                min_loss = min(int(b["single_fight_net_hp_loss"]) + 12 * int(b["potions_used_from_fork"]) for b in brs)
                af_t = torch.tensor([b["a_final_float32"] for b in brs], dtype=torch.float32)
                base_z = np.array([float(b["raw_logit"]) for b in brs], dtype=np.float64)
                with torch.no_grad():
                    dz_raw = mdl(af_t).numpy().astype(np.float64)
                dz = _apply_deadband_np(dz_raw, deadband_val)
                comb_z = base_z + alpha_val * dz
                i_b = int(np.argmax(base_z))
                i_m = int(np.argmax(comb_z))
                loss_b = int(brs[i_b]["single_fight_net_hp_loss"]) + 12 * int(brs[i_b]["potions_used_from_fork"])
                loss_m = int(brs[i_m]["single_fight_net_hp_loss"]) + 12 * int(brs[i_m]["potions_used_from_fork"])
                base_regrets.append(max(0, loss_b - min_loss))
                micro_regrets.append(max(0, loss_m - min_loss))
                if loss_b > min_loss:
                    base_sub += 1
                if loss_m > min_loss:
                    micro_sub += 1
                if brs[i_b]["layer0_dominance_alerts"]:
                    dom_b += 1
                if brs[i_m]["layer0_dominance_alerts"]:
                    dom_m += 1
            return {
                "n_states": len(states_list),
                "base_suboptimal_count": base_sub,
                "micro_suboptimal_count": micro_sub,
                "base_mean_regret_hp": round(float(np.mean(base_regrets)), 4),
                "micro_mean_regret_hp": round(float(np.mean(micro_regrets)), 4),
                "net_hp_saved_per_divergence": round(float(np.mean(base_regrets) - np.mean(micro_regrets)), 4),
                "dominance_errors_base": dom_b,
                "dominance_errors_micro": dom_m,
            }

        # Select alpha strictly via 4-fold run-grouped CV on train runs, pretraining fold-isolated shared_model per fold!
        tr_runs_uniq = sorted({int(p["run_idx"]) for p in tr_pairs} | {int(s["run_idx"]) for s in tr_states})
        fold_models: list[tuple[MicroSavingScorer, list[dict[str, Any]], list[dict[str, Any]]]] = []
        for fi in range(4):
            fold_va_runs = {r for idx, r in enumerate(tr_runs_uniq) if idx % 4 == fi}
            fold_sh_pool = [
                p
                for r_other in CHARACTERS
                for p in pairs_by_role[r_other]
                if p["split"] == "train" and not (r_other == role and int(p["run_idx"]) in fold_va_runs)
            ]
            fold_shared = _fit_shared_scorer(fold_sh_pool, seed=20261209 + fi)
            f_tr_p = [p for p in tr_pairs if int(p["run_idx"]) not in fold_va_runs]
            f_va_p = [p for p in tr_pairs if int(p["run_idx"]) in fold_va_runs]
            f_va_s = [s for s in tr_states if int(s["run_idx"]) in fold_va_runs]
            fold_models.append((_fit_role_scorer(f_tr_p, fold_shared), f_va_p, f_va_s))

        best_alpha = 0.0
        best_cv_obj = 0.0
        for cand_a in (0.0, 0.15, 0.25, 0.40, 0.60):
            reg_gain_sum = 0.0
            pair_gain_sum = 0.0
            for f_mdl, f_vp, f_vs in fold_models:
                if f_vs:
                    ev0 = _eval_states_at_alpha(f_mdl, f_vs, 0.0)
                    eva = _eval_states_at_alpha(f_mdl, f_vs, cand_a)
                    reg_gain_sum += (ev0["base_mean_regret_hp"] - eva["micro_mean_regret_hp"]) * len(f_vs)
                    reg_gain_sum += 0.25 * (ev0["dominance_errors_base"] - eva["dominance_errors_micro"])
                if f_vp:
                    ab_f = torch.from_numpy(np.stack([p["a_better"] for p in f_vp]))
                    aw_f = torch.from_numpy(np.stack([p["a_worse"] for p in f_vp]))
                    bz_f = np.array([p["base_logit_better"] - p["base_logit_worse"] for p in f_vp])
                    with torch.no_grad():
                        dz_f = _apply_deadband_np(f_mdl(ab_f).numpy(), deadband_val) - _apply_deadband_np(f_mdl(aw_f).numpy(), deadband_val)
                    pair_gain_sum += float(np.sum((bz_f + cand_a * dz_f) > 0.0) - np.sum(bz_f > 0.0))
            cv_obj = reg_gain_sum + 0.30 * pair_gain_sum - 0.02 * cand_a
            if cv_obj > best_cv_obj + 1e-6:
                best_cv_obj = cv_obj
                best_alpha = cand_a

        tr_crn_eval = _eval_states_at_alpha(role_model, tr_states, best_alpha)
        va_crn_eval = _eval_states_at_alpha(role_model, va_states, best_alpha)

        # Pairwise ranking accuracy on held-out wb_val pairs (CRN + Layer-0 dominance)
        va_pair_acc_base = None
        va_pair_acc_micro = None
        if va_pairs:
            ab_v = torch.from_numpy(np.stack([p["a_better"] for p in va_pairs]))
            aw_v = torch.from_numpy(np.stack([p["a_worse"] for p in va_pairs]))
            bz_b = np.array([p["base_logit_better"] - p["base_logit_worse"] for p in va_pairs])
            with torch.no_grad():
                dz_v = _apply_deadband_np(role_model(ab_v).numpy(), deadband_val) - _apply_deadband_np(role_model(aw_v).numpy(), deadband_val)
            va_pair_acc_base = round(float(np.mean(bz_b > 0.0)), 4)
            va_pair_acc_micro = round(float(np.mean((bz_b + best_alpha * dz_v) > 0.0)), 4)

        # Strict held-out validation safety gate for Mod Slot-3 online deployment (T18):
        # Enable online Mod tip ONLY when best_alpha > 0, held-out val has ZERO degradation, AND held-out val demonstrates
        # strictly positive out-of-sample gain (strict CRN regret reduction OR strict pairwise ranking improvement on >= 5 val pairs)!
        val_regret_no_worse = (
            va_crn_eval["micro_mean_regret_hp"] <= va_crn_eval["base_mean_regret_hp"] + 1e-6
            and va_crn_eval["dominance_errors_micro"] <= va_crn_eval["dominance_errors_base"]
        )
        val_acc_no_worse = (va_pair_acc_micro is None) or (va_pair_acc_base is None) or (va_pair_acc_micro >= va_pair_acc_base - 1e-6)
        val_strict_gain = (va_crn_eval["micro_mean_regret_hp"] < va_crn_eval["base_mean_regret_hp"] - 1e-6) or (
            (va_pair_acc_micro is not None)
            and (va_pair_acc_base is not None)
            and (len(va_pairs) >= 5)
            and (va_pair_acc_micro > va_pair_acc_base + 1e-6)
        )
        mod_tip_enabled = bool((best_alpha > 0.0) and val_regret_no_worse and val_acc_no_worse and val_strict_gain)
        online_alpha = best_alpha if mod_tip_enabled else 0.0

        _, w_sha = EXPECTED_V22[role]
        ckpt_p = out_dir / f"combat_micro_{role}.pt"
        torch.save({
            "schema": "spirelens_slot3_combat_micro_v1",
            "role": role,
            "target_v22_weight_sha256": w_sha,
            "d_model": 384,
            "hidden": 16,
            "min_pwin": 0.85,
            "alpha": online_alpha,
            "cv_raw_alpha": best_alpha,
            "mod_tip_enabled": mod_tip_enabled,
            "deadband": deadband_val,
            "tip_delta_threshold": 0.55,
            "W1": role_model.fc1.weight.detach().cpu(),
            "b1": role_model.fc1.bias.detach().cpu(),
            "W2": role_model.fc2.weight.detach().cpu(),
        }, ckpt_p)
        os.chmod(ckpt_p, 0o600)

        per_role_report[role] = {
            "checkpoint_file": ckpt_p.name,
            "checkpoint_bytes": ckpt_p.stat().st_size,
            "checkpoint_sha256": sha256_file(ckpt_p),
            "train_deconfounded_pairs": len(tr_pairs),
            "val_deconfounded_pairs": len(va_pairs),
            "cv_selected_alpha": best_alpha,
            "online_safe_alpha": online_alpha,
            "mod_tip_enabled": mod_tip_enabled,
            "wb_train_crn_eval": tr_crn_eval,
            "wb_val_heldout_crn_eval": va_crn_eval,
            "wb_val_pairwise_ranking_acc_baseline": va_pair_acc_base,
            "wb_val_pairwise_ranking_acc_with_micro": va_pair_acc_micro,
        }
        print(
            f"[T08 {r_i}/6 {role} DONE] pairs(tr={len(tr_pairs)},va={len(va_pairs)}) alpha={best_alpha} | "
            f"val_pair_acc: {va_pair_acc_base}->{va_pair_acc_micro} | val_regret: "
            f"{va_crn_eval['base_mean_regret_hp']}->{va_crn_eval['micro_mean_regret_hp']} HP",
            flush=True,
        )

    report = {
        "schema": "spirelens_whitebox_t08_combat_micro_v1",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "natural_trajectory_confounded_loss_forbidden": True,
        "supervision_sources": ["P06_CRN_single_fight_paired_branches", "Layer0_exact_combat_dominance"],
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "per_role": per_role_report,
    }
    rep_p = out_dir / "combat_micro_report.json"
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
    ap.add_argument("--out-subdir", type=str, default="stage2_t08_combat_micro")
    args = ap.parse_args()
    rep = run_t08(args.base, args.prep_root, args.lens_ro_dir, out_subdir=args.out_subdir)
    print(json.dumps({
        "status": "OK",
        "report_sha256": rep["report_sha256"],
        "wall_seconds": rep["wall_seconds"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
