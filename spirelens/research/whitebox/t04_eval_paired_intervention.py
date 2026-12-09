#!/usr/bin/env python3
"""T04: Unified Paired-Seed Live Evaluation CLI for White-Box Weight Interventions (T08, T10, T11, T12).

Evaluates any white-box policy intervention against frozen SpireNet v2.2 on identical paired seeds
from ``wb_eval_fast`` (or ``wb_val`` during hyperparameter/alpha calibration) on the official fixed
game host ``fixed-hosts-1204/spirenet-fool`` (``reset_flags=134216475``).

Outputs BOTH:
  1. Exact same-state counterfactual metrics on baseline trajectories (target-condition shift rate &
     non-target frame Top-1 agreement rate, completely free of trajectory-divergence confounding);
  2. Full closed-loop paired rollout metrics (win rates, discordant pairs b10/b01, exact two-sided
     binomial McNemar p-value, terminal floor delta, per-fight net HP loss delta & 95% bootstrap CI,
     and domain-specific counters such as cold-card pick rate or high-PMNO low-HP '?' monster entries).

Strictly refuses to read ``wb_eval_final`` unless ``--allow-sealed-final`` is explicitly passed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

CHARACTERS = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")

EXPECTED_V22 = {
    "IRONCLAD": ("IRONCLAD-s49r4-h18-v97070-ema.pt", "c79ee4cafc1fa5939378eabb4855670184c4fb885fea640bbd6e367475a60222"),
    "SILENT": ("SILENT-s59r4-h18-v244774-ema.pt", "a9637cc156e593df3516bb838cb0419f587d638efc31b201f68efeeb9175c96c"),
    "DEFECT": ("DEFECT-s48d12-h15-v104813-ema.pt", "7ccd0b179b1835032d69410c169a5781e6501cc06481e1cb747172b28cf1225f"),
    "REGENT": ("REGENT-s58r4-h15-v64618-ema.pt", "d8a02d6ed8370731739ac248924414367459fa8af1c27417aafcd4839eafd2b7"),
    "NECROBINDER": ("NECROBINDER-s50r4-h12-v107696-ema.pt", "db5b4ef330d0ef63f8ec53ec2eb7ad482ee8f5698b85a9b84c4bf5827fd02b6b"),
    "FOOL": ("FOOL-s44fr4-h15-v255133-ema.pt", "579f2cad5bc2076ba39a35d7050fe924ad33d67e2e74370f56037322ac9d52c0"),
}


def exact_mcnemar_p(b10: int, b01: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant counts (b10: base win/intv loss, b01: base loss/intv win)."""
    n = int(b10) + int(b01)
    if n <= 0:
        return 1.0
    k_min = min(int(b10), int(b01))
    # Sum_{j=0..k_min} C(n, j) * 2^{-n} in log/float64 safe arithmetic
    tail = 0.0
    for j in range(k_min + 1):
        tail += math.comb(n, j) * (0.5 ** n)
    return min(1.0, max(0.0, 2.0 * tail))


def paired_bootstrap_ci(deltas: list[float], n_boot: int = 2000, seed: int = 20261209) -> tuple[float, float]:
    if not deltas:
        return (0.0, 0.0)
    arr = np.asarray(deltas, dtype=np.float64)
    if len(arr) == 1:
        v = float(arr[0])
        return (v, v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return (round(float(np.percentile(means, 2.5)), 5), round(float(np.percentile(means, 97.5)), 5))


def parse_intervention_spec(intervention_spec: str) -> tuple[str, str, float | None, bool]:
    """Parse ``mode_kind:mode_arg[@alpha=<float>]`` and normalize ``combat_micro_raw:...``.

    Returns ``(canonical_mode_kind, clean_mode_arg, alpha_override, use_cv_raw_alpha)``.
    Enables 1-command reproduction of pre-gate CV counterexamples (such as FOOL ``cv_raw_alpha=0.6``)
    directly from the gated production ``combat_micro_<CHAR>.pt`` checkpoint (where online ``alpha=0.0``).
    """
    raw_kind, _, rest = intervention_spec.partition(":")
    alpha_override: float | None = None
    if "@alpha=" in rest:
        clean_arg, _, a_str = rest.rpartition("@alpha=")
        alpha_override = float(a_str)
    else:
        clean_arg = rest
    use_cv_raw = raw_kind == "combat_micro_raw"
    canon_kind = "combat_micro" if use_cv_raw else raw_kind
    return canon_kind, clean_arg, alpha_override, use_cv_raw


def _paired_worker(args_tuple: tuple[Any, ...]) -> list[dict[str, Any]]:
    (
        worker_id,
        base_str,
        adv_str,
        host_str,
        weight_str,
        role,
        intervention_spec,
        seed_items,  # list of (seed_idx, seed_str, seed_fp)
        run_closed_loop_intv,
    ) = args_tuple

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["DOTNET_ROOT"] = f"{base_str}/dotnet"
    os.environ["DOTNET_EnableCrashReport"] = "0"
    os.environ["DOTNET_GCConserveMemory"] = "9"
    os.environ["DOTNET_PROCESSOR_COUNT"] = "1"
    os.environ["LD_LIBRARY_PATH"] = f"{base_str}/runtime-libs/icu73:" + os.environ.get("LD_LIBRARY_PATH", "")

    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    if f"{adv_str}/server" not in sys.path:
        sys.path.insert(0, f"{adv_str}/server")
    import spire

    host_spire = f"{host_str}/py/spire"
    if host_spire not in spire.__path__:
        spire.__path__.append(host_spire)

    import infer
    from spire.actor import EpisodeJob, parse_lineup
    from spire.cycle import CycleBan
    from spire.history import PublicHistory
    from spire.host import HostConfig, HostProcess
    from spire.schema import (
        ActionCol,
        CardCol,
        G,
        Kind,
        MapNodeCol,
        PubMapNodeOddsCol,
        Result,
        RouteCol,
        SeatCol,
        Table,
        Verb,
        Zone,
    )

    base = Path(base_str)
    host_root = Path(host_str)
    vocab_dir = Path(adv_str) / "vocab"

    # Load clean baseline model AND separate intervened model copy so same-state comparisons are 100% side-effect-free
    m_base = infer.load_model(weight_str, device=torch.device("cpu"), weights="ema", rules_mode="free", vocab_dir=vocab_dir)
    m_intv = infer.load_model(weight_str, device=torch.device("cpu"), weights="ema", rules_mode="free", vocab_dir=vocab_dir)
    net_base, tok, vocab = m_base.net, m_base.tok, m_base.vocab
    net_intv = m_intv.net
    net_base.eval()
    net_intv.eval()
    d_model = int(net_base.config.d_model)
    reset_flags = int(m_base.reset_flags)
    chars = parse_lineup(role, vocab)
    unk_pt_id = vocab.id("enum:MapPointType", "Unknown")
    elite_pt_id = vocab.id("enum:MapPointType", "Elite")

    # Capture h_final and a_final on BOTH net_base and net_intv so unchanged-backbone modes reuse net_base in 0 extra forward passes!
    cap_base: dict[str, Any] = {"h_final": None, "a_final": None}
    net_base.act_score.register_forward_pre_hook(lambda _mod, inp: cap_base.__setitem__("a_final", inp[0].detach().float()))
    cap_intv: dict[str, Any] = {"h_final": None, "a_final": None}
    net_intv.act_score.register_forward_pre_hook(lambda _mod, inp: cap_intv.__setitem__("a_final", inp[0].detach().float()))
    orig_fw_intv = net_intv._forward

    def _wfw_intv(batch: Any, **kwargs: Any):
        out_d, h_fin, c_vec = orig_fw_intv(batch, **kwargs)
        cap_intv["h_final"] = h_fin.detach().float()
        return out_d, h_fin, c_vec

    net_intv._forward = _wfw_intv  # type: ignore[method-assign]

    # Parse and apply static or dynamic intervention on net_intv
    mode_kind, mode_arg, alpha_override, use_cv_raw_alpha = parse_intervention_spec(intervention_spec)
    target_card_vids: set[int] = set()
    lora_state: dict[str, Any] | None = None
    micro_state: dict[str, Any] | None = None
    persona_cfg: dict[str, Any] | None = None
    sae_steer_vec: torch.Tensor | None = None
    leace_map_only: bool = False
    persona_steer_active_box: list[bool] = [False]

    if mode_kind == "id_zero":
        card_off, _ = tok.layout.regions["card"]
        for cname in [c.strip().upper() for c in mode_arg.split(",") if c.strip()]:
            vid = vocab.id("card", cname)
            if vid <= 1:
                raise ValueError(f"Unknown card {cname} for role {role}")
            target_card_vids.add(vid)
            net_intv.ids.weight.data[card_off + vid].zero_()
    elif mode_kind == "leace_erase":
        leace_pkg = torch.load(Path(mode_arg), map_location="cpu", weights_only=False)
        P_mat = leace_pkg["P_proj"].float()  # (d, d) oblique projection P
        target_site = str(leace_pkg.get("target_site", "map_node_src_to_policy"))
        with torch.no_grad():
            if target_site == "map_node_src_to_policy":
                # Domain-exact affine Belrose et al. (2023) erasure r(x) = P x + (I - P) mu_src
                # strictly on MAP_NODE source-entity slice [:, :d_model] of act_refs (applied ONLY on Kind == MAP)!
                leace_map_only = True
                w_ref = net_intv.act_refs.weight.data.float().clone()
                w_src_orig = w_ref[:, :d_model].clone()
                w_ref[:, :d_model] = w_src_orig @ P_mat
                net_intv.act_refs.weight.data.copy_(w_ref)
                mu_t = leace_pkg.get("mu_src")
                if mu_t is not None:
                    mu_f = mu_t.float().view(-1)
                    eye_d = torch.eye(d_model, dtype=torch.float32)
                    b_shift = w_src_orig @ ((eye_d - P_mat) @ mu_f)
                    if net_intv.act_refs.bias is None:
                        net_intv.act_refs.bias = torch.nn.Parameter(b_shift.to(net_intv.act_refs.weight.dtype), requires_grad=False)
                    else:
                        net_intv.act_refs.bias.data.copy_((net_intv.act_refs.bias.data.float() + b_shift).to(net_intv.act_refs.bias.dtype))
            elif target_site == "h_final_to_policy":
                net_intv.act_ctx.weight.data.copy_(net_intv.act_ctx.weight.data.float() @ P_mat)
                w_ref = net_intv.act_refs.weight.data.float().clone()
                w_ref[:, :d_model] = w_ref[:, :d_model] @ P_mat
                net_intv.act_refs.weight.data.copy_(w_ref)
            elif target_site == "last_block_out":
                blk_last = net_intv.blocks[-1]
                blk_last.proj.weight.data.copy_(P_mat @ blk_last.proj.weight.data.float())
                blk_last.ff2.weight.data.copy_(P_mat @ blk_last.ff2.weight.data.float())
    elif mode_kind == "map_lora":
        lora_state = dict(torch.load(Path(mode_arg), map_location="cpu", weights_only=False))
        if alpha_override is not None:
            lora_state["scale"] = float(alpha_override)
    elif mode_kind == "combat_micro":
        micro_state = dict(torch.load(Path(mode_arg), map_location="cpu", weights_only=False))
        if alpha_override is not None:
            micro_state["alpha"] = float(alpha_override)
        elif use_cv_raw_alpha:
            micro_state["alpha"] = float(micro_state.get("cv_raw_alpha", micro_state.get("alpha", 0.0)))
    elif mode_kind == "persona":
        json_p_str, _, p_key = mode_arg.rpartition(":")
        all_presets = json.loads(Path(json_p_str).read_text(encoding="utf-8"))
        persona_cfg = all_presets["personas"][p_key]
        if persona_cfg.get("steer_vec"):
            alpha_st = float(persona_cfg.get("steer_alpha", 0.0))
            if abs(alpha_st) > 1e-9:
                sae_steer_vec = torch.tensor(persona_cfg["steer_vec"], dtype=torch.float32)

                def _steered_fw(batch: Any, **kwargs: Any):
                    out_d, h_fin, c_vec = orig_fw_intv(batch, **kwargs)
                    if not persona_steer_active_box[0]:
                        cap_intv["h_final"] = h_fin.detach().float()
                        return out_d, h_fin, c_vec
                    h_st = h_fin.clone()
                    h_st[:, 0, :] = h_st[:, 0, :] + (alpha_st * sae_steer_vec.to(h_st.dtype))
                    cap_intv["h_final"] = h_st.detach().float()
                    A_cur = int(out_d["logits"].shape[1])
                    d_ctx = net_intv.act_ctx((alpha_st * sae_steer_vec).unsqueeze(0).to(h_fin.dtype))
                    a_steered = cap_intv["a_final"] + d_ctx.float().expand(cap_intv["a_final"].shape[0], -1)
                    raw_new = net_intv.act_score(a_steered.to(h_fin.dtype)).view(-1, A_cur).float()
                    old_logits = out_d["logits"].float()
                    out_d["logits"] = torch.where(torch.isfinite(old_logits), raw_new, old_logits)
                    return out_d, h_st, c_vec

                net_intv._forward = _steered_fw  # type: ignore[method-assign]
    elif mode_kind not in ("map_soft_mfight", "baseline"):
        raise ValueError(f"Unsupported intervention mode: {intervention_spec}")

    def _is_persona_target(fr: Any) -> bool:
        if persona_cfg is None:
            return False
        if bool(persona_cfg.get("require_out_of_combat", True)) and int(fr.gvals[G.IN_COMBAT]) != 0:
            return False
        tk = set(persona_cfg.get("apply_kinds", []))
        k_int = int(fr.gvals[G.KIND])
        return (Kind(k_int).name in tk) if tk else (k_int != int(Kind.COMBAT))

    # Determine whether net_intv's trunk weights are 100% unmodified relative to net_base
    backbone_identical = mode_kind in ("map_lora", "combat_micro", "baseline") or (
        mode_kind == "persona" and sae_steer_vec is None
    )

    def apply_post_head_delta(
        fr: Any,
        ml_in: np.ndarray,
        pw: float,
        af_tensor: torch.Tensor,
    ) -> np.ndarray:
        """Apply post-backbone Slot-3 head adjustment onto (ml_in, af_tensor) in < 0.05 ms."""
        ml = ml_in.copy()
        kind_int = int(fr.gvals[G.KIND])
        n_act = int(fr.n_actions)
        if mode_kind == "map_lora" and lora_state is not None and kind_int == int(Kind.MAP):
            pmno = fr.pub_map_node_odds
            if pmno is not None and len(pmno) > 0:
                mnodes = fr.table(Table.MAP_NODES)
                acts_t = fr.table(Table.ACTIONS)
                seats_t = fr.table(Table.SEATS)
                hp_frac = float(seats_t[0, SeatCol.HP]) / max(1.0, float(seats_t[0, SeatCol.MAX_HP])) if len(seats_t) else 1.0
                pmno_map = {
                    int(r[PubMapNodeOddsCol.OWNER_MAP_NODE_ROW]): (
                        float(r[PubMapNodeOddsCol.PROB_MONSTER]) / 10000.0,
                        float(r[PubMapNodeOddsCol.PROB_ELITE]) / 10000.0,
                        float(r[PubMapNodeOddsCol.PROB_SHOP]) / 10000.0,
                    )
                    for r in pmno
                }
                af = af_tensor[:n_act]
                W_A = lora_state["W_A"].float()
                W_B = lora_state["W_B"].float()
                w_pmno = lora_state.get("w_pmno")
                scale_lora = float(lora_state.get("scale", 1.0))
                gate_pmno_min = float(lora_state.get("gate_pmno_min", 0.35))
                extra = np.zeros((n_act, 6), dtype=np.float32)
                has_reachable_unk = False
                max_pf_reachable_unk = 0.0
                for ai in range(n_act):
                    if not np.isfinite(ml[ai]):
                        continue
                    if int(acts_t[ai, ActionCol.VERB]) == int(Verb.TRAVEL) and int(acts_t[ai, ActionCol.SRC_TABLE]) == int(Table.MAP_NODES):
                        mr = int(acts_t[ai, ActionCol.SRC_ROW])
                        is_u = 1.0 if (0 <= mr < len(mnodes) and int(mnodes[mr, MapNodeCol.POINT_TYPE]) == unk_pt_id) else 0.0
                        pm, pe, ps = pmno_map.get(mr, (0.0, 0.0, 0.0))
                        pf = pm + pe
                        extra[ai] = [is_u, pm, pe, pf * (1.0 - hp_frac), ps, hp_frac]
                        if is_u > 0.0:
                            has_reachable_unk = True
                            if pf > max_pf_reachable_unk:
                                max_pf_reachable_unk = pf
                if has_reachable_unk and max_pf_reachable_unk >= gate_pmno_min:
                    ex_t = torch.from_numpy(extra)
                    feat_cat = torch.cat([af, ex_t], dim=1)
                    with torch.no_grad():
                        dz_t = (torch.tanh(feat_cat @ W_A.T) @ W_B.T).view(-1)
                        if w_pmno is not None:
                            dz_t = dz_t + (ex_t @ w_pmno.float().view(-1))
                        dz = dz_t.numpy() * scale_lora
                    ml = np.where(np.isfinite(ml), ml + dz, ml)

        elif mode_kind == "combat_micro" and micro_state is not None and kind_int == int(Kind.COMBAT):
            min_pw = float(micro_state.get("min_pwin", 0.85))
            if pw >= min_pw:
                af = af_tensor[:n_act]
                W1 = micro_state["W1"].float()
                b1 = micro_state["b1"].float()
                W2 = micro_state["W2"].float()
                alpha_m = float(micro_state.get("alpha", 0.35))
                deadband_m = float(micro_state.get("deadband", 0.0))
                if abs(alpha_m) > 1e-9:
                    with torch.no_grad():
                        hm = torch.nn.functional.gelu(af @ W1.T + b1)
                        raw_dz = (hm @ W2.T).view(-1)
                        if deadband_m > 0.0:
                            raw_dz = torch.sign(raw_dz) * torch.relu(raw_dz.abs() - deadband_m)
                        dz = raw_dz.numpy() * alpha_m
                    ml = np.where(np.isfinite(ml), ml + dz, ml)

        elif mode_kind == "persona" and persona_cfg is not None and persona_cfg.get("action_linear_w"):
            if _is_persona_target(fr):
                af = af_tensor[:n_act]
                w_lin = torch.tensor(persona_cfg["action_linear_w"], dtype=torch.float32)
                alpha_l = float(persona_cfg.get("action_alpha", 0.0))
                if abs(alpha_l) > 1e-9:
                    with torch.no_grad():
                        dz = (af @ w_lin).view(-1).numpy() * alpha_l
                    ml = np.where(np.isfinite(ml), ml + dz, ml)
        return ml

    def score_intervened(
        fr: Any,
        hist_arr: np.ndarray | None,
        *,
        reuse_base: tuple[np.ndarray, float, torch.Tensor] | None = None,
    ) -> tuple[np.ndarray, float]:
        """Return (masked_logits_1d, pwin_prob) under net_intv on a single frame."""
        kind_int = int(fr.gvals[G.KIND])
        if leace_map_only and kind_int != int(Kind.MAP):
            if reuse_base is not None:
                return reuse_base[0].copy(), reuse_base[1]
            enc_b = tok.encode_batch([fr], sort=False)
            if hist_arr is not None:
                enc_b.history[0] = hist_arr
            batch_b = tok.collate_encoded(enc_b, 0, 1)
            n_act_b = int(fr.n_actions)
            with torch.inference_mode():
                out_b0 = net_base(batch_b)
            ml_b0 = out_b0["logits"][0, :n_act_b].float().cpu().numpy().copy()
            pw_b0 = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(out_b0["pwin_logit"][0].float().item())))))
            return ml_b0, pw_b0
        if reuse_base is not None:
            if backbone_identical:
                b_ml, b_pw, b_af = reuse_base
                return apply_post_head_delta(fr, b_ml, b_pw, b_af), b_pw
            if mode_kind == "map_soft_mfight" and kind_int != int(Kind.MAP):
                # Outside Kind.MAP, map_soft_mfight modifies 0 weights and is bit-identical to net_base!
                return reuse_base[0].copy(), reuse_base[1]
            if mode_kind == "persona" and not _is_persona_target(fr):
                return reuse_base[0].copy(), reuse_base[1]

        enc = tok.encode_batch([fr], sort=False)
        if hist_arr is not None:
            enc.history[0] = hist_arr
        batch = tok.collate_encoded(enc, 0, 1)
        n_act = int(fr.n_actions)

        saved_tm = None
        saved_mo = None
        persona_steer_active_box[0] = (mode_kind == "persona" and _is_persona_target(fr))
        try:
            if mode_kind == "map_soft_mfight" and kind_int == int(Kind.MAP):
                pmno = fr.pub_map_node_odds
                if pmno is not None and len(pmno) > 0:
                    pf = float(
                        (pmno[:, int(PubMapNodeOddsCol.PROB_MONSTER)] + pmno[:, int(PubMapNodeOddsCol.PROB_ELITE)]).max()
                    ) / 10000.0
                    if net_intv.tactical_mech is not None:
                        saved_tm = float(net_intv.tactical_mech._mp_type_tbl[unk_pt_id, 4].item())
                        net_intv.tactical_mech._mp_type_tbl[unk_pt_id, 4] = pf
                    if net_intv.macro_obs_v1 is not None:
                        saved_mo = float(net_intv.macro_obs_v1._mp_type_tbl[unk_pt_id, 4].item())
                        net_intv.macro_obs_v1._mp_type_tbl[unk_pt_id, 4] = pf
            with torch.inference_mode():
                out = net_intv(batch)
        finally:
            persona_steer_active_box[0] = False
            if saved_tm is not None and net_intv.tactical_mech is not None:
                net_intv.tactical_mech._mp_type_tbl[unk_pt_id, 4] = saved_tm
            if saved_mo is not None and net_intv.macro_obs_v1 is not None:
                net_intv.macro_obs_v1._mp_type_tbl[unk_pt_id, 4] = saved_mo

        ml = out["logits"][0, :n_act].float().cpu().numpy().copy()
        pw_l = float(out["pwin_logit"][0].float().item())
        pw = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, pw_l))))
        return apply_post_head_delta(fr, ml, pw, cap_intv["a_final"][:n_act]), pw

    def is_target_frame(fr: Any) -> bool:
        k_int = int(fr.gvals[G.KIND])
        if mode_kind == "id_zero":
            if k_int != int(Kind.CARD_REWARD):
                return False
            cards = fr.table(Table.CARDS)
            return any(
                int(cards[ri, CardCol.ZONE]) == int(Zone.OFFER) and int(cards[ri, CardCol.CARD_ID]) in target_card_vids
                for ri in range(len(cards))
            )
        if mode_kind in ("map_soft_mfight", "map_lora"):
            if k_int != int(Kind.MAP):
                return False
            pmno = fr.pub_map_node_odds
            if pmno is None or len(pmno) == 0:
                return False
            mnodes = fr.table(Table.MAP_NODES)
            acts_t = fr.table(Table.ACTIONS)
            pmno_map = {
                int(r[PubMapNodeOddsCol.OWNER_MAP_NODE_ROW]): float(r[PubMapNodeOddsCol.PROB_MONSTER] + r[PubMapNodeOddsCol.PROB_ELITE]) / 10000.0
                for r in pmno
            }
            if mode_kind == "map_lora":
                max_pf_u = 0.0
                for ai in range(int(fr.n_actions)):
                    if int(acts_t[ai, ActionCol.VERB]) == int(Verb.TRAVEL) and int(acts_t[ai, ActionCol.SRC_TABLE]) == int(Table.MAP_NODES):
                        mr = int(acts_t[ai, ActionCol.SRC_ROW])
                        if 0 <= mr < len(mnodes) and int(mnodes[mr, MapNodeCol.POINT_TYPE]) == unk_pt_id:
                            max_pf_u = max(max_pf_u, pmno_map.get(mr, 0.0))
                return max_pf_u >= 0.35
            max_pf = max(pmno_map.values(), default=0.0)
            return max_pf >= 0.35
        if mode_kind == "leace_erase":
            return k_int == int(Kind.MAP)
        if mode_kind == "combat_micro":
            return k_int == int(Kind.COMBAT)
        if mode_kind == "persona":
            return _is_persona_target(fr)
        return False

    profile = base / "original/veteran-profile.json"
    if not profile.exists():
        profile = base / "fixed-hosts-1204/veteran-profile.json"
    env = dict(
        os.environ,
        SPIREHOST_GAME_DIR=str(host_root / "host/game"),
        DOTNET_ROOT=str(base / "dotnet"),
        STS2_NOSL_VETERAN_PROFILE=str(profile),
        LC_ALL="C.UTF-8",
        DOTNET_PROCESSOR_COUNT="1",
        DOTNET_EnableCrashReport="0",
    )
    env.pop("STS2_NOSL_EXPORT_PROFILE", None)
    host_cfg = HostConfig(
        command=(str(base / "dotnet/dotnet"), str(host_root / "host/out/bin/SpireHost/release/SpireHost.dll"), "--serve"),
        cwd=str(host_root / "py"),
        env=env,
        transport="stdio",
        log_path=os.devnull,
        expected_hashes=(vocab.hash, m_base.catalog.hash),
        max_restarts=1,
        start_timeout=120,
        reset_timeout=90,
        step_timeout=90,
    )

    def make_trackers():
        tc = tok.config
        hist = PublicHistory(tok.width) if tc.public_history else None
        cyc_kw: dict[str, Any] = {}
        if getattr(tc, "mask_dominated_potion_discard", False):
            cyc_kw["mask_dominated_potion_discard"] = True
        if getattr(tc, "mask_reward_relic_before_card", False):
            cyc_kw["mask_reward_relic_before_card"] = True
        cyc = CycleBan(vocab, commit_select=tc.commit_select, removal=m_base.removal, mode=tc.rules_mode, **cyc_kw) if tc.cycle_ban else None
        return hist, cyc

    host = HostProcess(host_cfg)
    out_rows: list[dict[str, Any]] = []

    def run_single_episode(seed_str: str, use_intervened: bool, evaluate_counterfactual_along_base: bool) -> dict[str, Any]:
        rc = EpisodeJob(chars, role, 10, seed_str).reset_cmd(reset_flags, max_decisions=20_000)
        fr = host.reset_with(rc)
        prev = fr
        hist, cyc = make_trackers()
        in_fight = False
        fight_key = (-1, -1)
        fight_start_hp = 0
        fight_losses: list[int] = []
        decs = 0

        # Domain counters
        cold_card_offers = 0
        cold_card_picks = 0
        map_choices = 0
        map_elite_branch_picks = 0
        map_high_pmno_low_hp_unk_picks = 0

        # Same-state counterfactual comparison counters (populated when evaluate_counterfactual_along_base=True)
        cf_target_frames = 0
        cf_target_shifts = 0
        cf_nontarget_frames = 0
        cf_nontarget_agrees = 0
        any_step_diverged = False

        while not fr.is_terminal:
            n_act = int(fr.n_actions)
            enc = tok.encode_batch([fr], sort=False)
            samp = enc.samples()[0]
            hist_arr = None
            if hist is not None:
                hist_arr = hist.observe(fr).copy()
                enc.history[0] = hist_arr
            active_bans: set[int] = set()
            if cyc is not None:
                cyc.observe(fr, samp)
                active_bans = set(cyc.active_bans)

            if not use_intervened:
                batch = tok.collate_encoded(enc, 0, 1)
                with torch.inference_mode():
                    out_b = net_base(batch)
                ml_base_unbanned = out_b["logits"][0, :n_act].float().cpu().numpy().copy()
                pw_b_l = float(out_b["pwin_logit"][0].float().item())
                pw_b = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, pw_b_l))))
                ml_base = ml_base_unbanned.copy()
                for bi in active_bans:
                    if 0 <= bi < n_act:
                        ml_base[bi] = -np.inf
                act_base = int(np.argmax(ml_base))
                act = act_base

                if evaluate_counterfactual_along_base and n_act >= 2:
                    ml_intv, pw_i = score_intervened(
                        fr,
                        hist_arr,
                        reuse_base=(ml_base_unbanned, pw_b, cap_base["a_final"][:n_act]),
                    )
                    for bi in active_bans:
                        if 0 <= bi < n_act:
                            ml_intv[bi] = -np.inf
                    n_legal = int(np.isfinite(ml_base).sum())
                    if n_legal >= 2:
                        act_intv_cf = int(np.argmax(ml_intv))
                        if act_intv_cf != act_base:
                            any_step_diverged = True
                        is_tgt = is_target_frame(fr)
                        if mode_kind == "combat_micro":
                            is_tgt = is_tgt and (pw_i >= float(micro_state.get("min_pwin", 0.85) if micro_state else 0.85))
                        if is_tgt:
                            cf_target_frames += 1
                            if act_intv_cf != act_base:
                                cf_target_shifts += 1
                        else:
                            cf_nontarget_frames += 1
                            if act_intv_cf == act_base:
                                cf_nontarget_agrees += 1
            else:
                ml_intv, _ = score_intervened(fr, hist_arr)
                for bi in active_bans:
                    if 0 <= bi < n_act:
                        ml_intv[bi] = -np.inf
                act = int(np.argmax(ml_intv))

            # Track fight HP loss
            in_cmb = int(fr.gvals[G.IN_COMBAT]) != 0
            fl_num = int(fr.gvals[G.TOTAL_FLOOR])
            fk_now = (fl_num, int(fr.gvals[G.COMBATS_WON]))
            seats = fr.table(Table.SEATS)
            cur_hp = int(seats[0, SeatCol.HP]) if len(seats) else 0
            max_hp = int(seats[0, SeatCol.MAX_HP]) if len(seats) else 1

            if in_cmb and ((not in_fight) or fk_now != fight_key):
                if in_fight:
                    fight_losses.append(max(0, fight_start_hp - cur_hp))
                in_fight = True
                fight_key = fk_now
                fight_start_hp = cur_hp
            elif (not in_cmb) and in_fight:
                fight_losses.append(max(0, fight_start_hp - cur_hp))
                in_fight = False

            # Track domain behaviors
            k_int = int(fr.gvals[G.KIND])
            acts_t = fr.table(Table.ACTIONS)
            if k_int == int(Kind.CARD_REWARD) and target_card_vids:
                cards = fr.table(Table.CARDS)
                offered_vids = {
                    int(cards[ri, CardCol.CARD_ID])
                    for ri in range(len(cards))
                    if int(cards[ri, CardCol.ZONE]) == int(Zone.OFFER)
                }
                if offered_vids & target_card_vids:
                    cold_card_offers += 1
                    if int(acts_t[act, ActionCol.VERB]) == int(Verb.PICK_OFFER_CARD) and int(acts_t[act, ActionCol.SRC_TABLE]) == int(Table.CARDS):
                        sr = int(acts_t[act, ActionCol.SRC_ROW])
                        if 0 <= sr < len(cards) and int(cards[sr, CardCol.CARD_ID]) in target_card_vids:
                            cold_card_picks += 1
            elif k_int == int(Kind.MAP) and int(acts_t[act, ActionCol.VERB]) == int(Verb.TRAVEL):
                mnodes = fr.table(Table.MAP_NODES)
                rt = fr.route
                pmno = fr.pub_map_node_odds
                sr = int(acts_t[act, ActionCol.SRC_ROW])
                legal_tr = [
                    int(acts_t[ai, ActionCol.SRC_ROW])
                    for ai in range(n_act)
                    if int(acts_t[ai, ActionCol.VERB]) == int(Verb.TRAVEL) and ai not in active_bans
                ]
                if len(legal_tr) >= 2 and 0 <= sr < len(mnodes):
                    map_choices += 1
                    rt_el_map = (
                        {int(r[RouteCol.OWNER_ROW]): int(r[RouteCol.ELITES_TO_BOSS]) for r in rt}
                        if (rt is not None and len(rt) > 0)
                        else {}
                    )
                    cand_el = [rt_el_map[r_o] for r_o in legal_tr if r_o in rt_el_map]
                    if int(mnodes[sr, MapNodeCol.POINT_TYPE]) == elite_pt_id or (
                        sr in rt_el_map and cand_el and rt_el_map[sr] > min(cand_el)
                    ):
                        map_elite_branch_picks += 1
                    if int(mnodes[sr, MapNodeCol.POINT_TYPE]) == unk_pt_id and pmno is not None and len(pmno) > 0:
                        for pr in pmno:
                            if int(pr[PubMapNodeOddsCol.OWNER_MAP_NODE_ROW]) == sr:
                                pf = float(pr[PubMapNodeOddsCol.PROB_MONSTER] + pr[PubMapNodeOddsCol.PROB_ELITE]) / 10000.0
                                if pf >= 0.35 and (cur_hp / max(1, max_hp)) < 0.60:
                                    map_high_pmno_low_hp_unk_picks += 1

            if hist is not None:
                hist.record(fr, samp, act)
            if cyc is not None:
                cyc.record(fr, act)
            decs += 1
            nf = host.step(act)
            if nf.elided:
                nf.resolve_elided(prev)
            prev = nf
            fr = nf

        won = bool(fr.result == Result.WIN)
        if in_fight:
            seats_e = fr.table(Table.SEATS)
            hp_e = int(seats_e[0, SeatCol.HP]) if (won and len(seats_e)) else 0
            fight_losses.append(max(0, fight_start_hp - hp_e) if won else fight_start_hp)

        return {
            "won": 1 if won else 0,
            "terminal_floor": int(fr.gvals[G.TOTAL_FLOOR]),
            "decisions": decs,
            "fights": len(fight_losses),
            "mean_fight_hp_loss": float(np.mean(fight_losses)) if fight_losses else 0.0,
            "total_fight_hp_loss": int(sum(fight_losses)),
            "cold_card_offers": cold_card_offers,
            "cold_card_picks": cold_card_picks,
            "map_choices": map_choices,
            "map_elite_branch_picks": map_elite_branch_picks,
            "map_high_pmno_low_hp_unk_picks": map_high_pmno_low_hp_unk_picks,
            "cf_target_frames": cf_target_frames,
            "cf_target_shifts": cf_target_shifts,
            "cf_nontarget_frames": cf_nontarget_frames,
            "cf_nontarget_agrees": cf_nontarget_agrees,
            "any_step_diverged": any_step_diverged,
        }

    verified_zero_div_parity = False
    try:
        for s_idx, s_str, s_fp in seed_items:
            base_ep = run_single_episode(s_str, use_intervened=False, evaluate_counterfactual_along_base=(mode_kind != "baseline"))
            if run_closed_loop_intv and mode_kind != "baseline":
                if base_ep["any_step_diverged"]:
                    intv_ep = run_single_episode(s_str, use_intervened=True, evaluate_counterfactual_along_base=False)
                elif (worker_id == 0) and (not verified_zero_div_parity):
                    # Empirically verify once per run that 0-divergence closed-loop replay is 100% bit-identical to base_ep!
                    intv_ep = run_single_episode(s_str, use_intervened=True, evaluate_counterfactual_along_base=False)
                    assert (
                        intv_ep["won"] == base_ep["won"]
                        and intv_ep["terminal_floor"] == base_ep["terminal_floor"]
                        and intv_ep["decisions"] == base_ep["decisions"]
                        and intv_ep["total_fight_hp_loss"] == base_ep["total_fight_hp_loss"]
                    ), f"Zero-divergence replay parity failed on seed {s_fp}!"
                    verified_zero_div_parity = True
                else:
                    # Exact deterministic theorem: 0 action differences along base trajectory => identical SpireHost rollout!
                    intv_ep = dict(base_ep)
            else:
                intv_ep = dict(base_ep)
            out_rows.append({
                "seed_idx": s_idx,
                "seed_fp": s_fp,
                "baseline": base_ep,
                "intervened": intv_ep,
            })
    finally:
        try:
            host.close()
        except Exception:
            pass
    return out_rows


def run_paired_evaluation(
    base_dir: Path,
    prep_root: Path,
    role: str,
    intervention_spec: str,
    out_json: Path,
    *,
    split_name: str = "wb_eval_fast",
    limit_seeds: int = 100,
    workers: int = 16,
    allow_sealed_final: bool = False,
    run_closed_loop: bool = True,
) -> dict[str, Any]:
    role = role.upper()
    if split_name == "wb_eval_final" and not allow_sealed_final:
        raise PermissionError("Refusing to touch sealed wb_eval_final without explicit --allow-sealed-final!")

    if str(prep_root / "kit") not in sys.path:
        sys.path.insert(0, str(prep_root / "kit"))
    from load_whitebox_data import load_seed_split
    from p01_seed_manifest import XXH64Hasher

    hasher = XXH64Hasher()
    seeds = load_seed_split(prep_root, split_name, slice_tier2k=False)[: int(limit_seeds)]
    seed_items = [(i, s, hasher.fingerprint(s)) for i, s in enumerate(seeds)]

    adv_str = str(base_dir / "v22-eval-20261205/spire-advisor-v1.7.4")
    host_str = str(base_dir / "fixed-hosts-1204/spirenet-fool")
    w_fname, _ = EXPECTED_V22[role]
    w_path = str(base_dir / "v22-eval-20261205/weights" / w_fname)

    eff_w = min(workers, len(seed_items))
    chunks: list[list[tuple[int, str, str]]] = [[] for _ in range(eff_w)]
    for i, item in enumerate(seed_items):
        chunks[i % eff_w].append(item)

    w_args = [
        (wi, str(base_dir), adv_str, host_str, w_path, role, intervention_spec, chunks[wi], run_closed_loop)
        for wi in range(eff_w)
        if chunks[wi]
    ]

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=len(w_args)) as pool:
        w_outs = pool.map(_paired_worker, w_args)
    rows = [r for sub in w_outs for r in sub]
    rows.sort(key=lambda r: r["seed_idx"])
    dt = round(time.perf_counter() - t0, 2)

    n = len(rows)
    b_wins = sum(r["baseline"]["won"] for r in rows)
    i_wins = sum(r["intervened"]["won"] for r in rows)
    b10 = sum(1 for r in rows if r["baseline"]["won"] == 1 and r["intervened"]["won"] == 0)
    b01 = sum(1 for r in rows if r["baseline"]["won"] == 0 and r["intervened"]["won"] == 1)
    p_mcnemar = exact_mcnemar_p(b10, b01)

    hp_deltas = [r["intervened"]["mean_fight_hp_loss"] - r["baseline"]["mean_fight_hp_loss"] for r in rows]
    fl_deltas = [float(r["intervened"]["terminal_floor"] - r["baseline"]["terminal_floor"]) for r in rows]

    cf_tgt_tot = sum(r["baseline"]["cf_target_frames"] for r in rows)
    cf_tgt_shf = sum(r["baseline"]["cf_target_shifts"] for r in rows)
    cf_non_tot = sum(r["baseline"]["cf_nontarget_frames"] for r in rows)
    cf_non_agr = sum(r["baseline"]["cf_nontarget_agrees"] for r in rows)

    b_cold_off = sum(r["baseline"]["cold_card_offers"] for r in rows)
    b_cold_pck = sum(r["baseline"]["cold_card_picks"] for r in rows)
    i_cold_off = sum(r["intervened"]["cold_card_offers"] for r in rows)
    i_cold_pck = sum(r["intervened"]["cold_card_picks"] for r in rows)

    b_map_ch = sum(r["baseline"]["map_choices"] for r in rows)
    b_map_el = sum(r["baseline"]["map_elite_branch_picks"] for r in rows)
    i_map_ch = sum(r["intervened"]["map_choices"] for r in rows)
    i_map_el = sum(r["intervened"]["map_elite_branch_picks"] for r in rows)
    b_map_unk_cr = sum(r["baseline"]["map_high_pmno_low_hp_unk_picks"] for r in rows)
    i_map_unk_cr = sum(r["intervened"]["map_high_pmno_low_hp_unk_picks"] for r in rows)

    report = {
        "schema": "spirelens_whitebox_t04_paired_eval_v1",
        "role": role,
        "intervention_spec": intervention_spec,
        "split_name": split_name,
        "n_paired_seeds": n,
        "closed_loop_executed": run_closed_loop,
        "wall_seconds": dt,
        "same_state_counterfactual": {
            "target_frames": cf_tgt_tot,
            "target_shifts": cf_tgt_shf,
            "target_behavior_shift_rate": round(cf_tgt_shf / max(1, cf_tgt_tot), 5),
            "nontarget_frames": cf_non_tot,
            "nontarget_agrees": cf_non_agr,
            "nontarget_top1_agreement_rate": round(cf_non_agr / max(1, cf_non_tot), 5) if cf_non_tot > 0 else 1.0,
        },
        "paired_outcomes": {
            "baseline_wins": b_wins,
            "intervened_wins": i_wins,
            "baseline_win_rate": round(b_wins / max(1, n), 4),
            "intervened_win_rate": round(i_wins / max(1, n), 4),
            "win_rate_delta": round((i_wins - b_wins) / max(1, n), 4),
            "discordant_base_win_intv_loss_b10": b10,
            "discordant_base_loss_intv_win_b01": b01,
            "mcnemar_exact_p_two_sided": round(p_mcnemar, 6),
            "mean_fight_hp_loss_baseline": round(float(np.mean([r["baseline"]["mean_fight_hp_loss"] for r in rows])), 4),
            "mean_fight_hp_loss_intervened": round(float(np.mean([r["intervened"]["mean_fight_hp_loss"] for r in rows])), 4),
            "mean_fight_hp_loss_delta": round(float(np.mean(hp_deltas)), 4),
            "mean_fight_hp_loss_delta_ci95": list(paired_bootstrap_ci(hp_deltas)),
            "mean_terminal_floor_delta": round(float(np.mean(fl_deltas)), 4),
        },
        "domain_counters": {
            "baseline_cold_card_picks": f"{b_cold_pck}/{b_cold_off}",
            "intervened_cold_card_picks": f"{i_cold_pck}/{i_cold_off}",
            "baseline_cold_card_pick_rate": round(b_cold_pck / max(1, b_cold_off), 4),
            "intervened_cold_card_pick_rate": round(i_cold_pck / max(1, i_cold_off), 4),
            "baseline_map_elite_branch_rate": round(b_map_el / max(1, b_map_ch), 4),
            "intervened_map_elite_branch_rate": round(i_map_el / max(1, i_map_ch), 4),
            "baseline_high_pmno_low_hp_unk_picks": b_map_unk_cr,
            "intervened_high_pmno_low_hp_unk_picks": i_map_unk_cr,
        },
        "per_seed": rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    out_json.write_bytes(raw_bytes)
    os.chmod(out_json, 0o600)
    report["sha256"] = hashlib.sha256(raw_bytes).hexdigest()
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--prep-root", type=Path, required=True)
    ap.add_argument("--role", choices=CHARACTERS, required=True)
    ap.add_argument("--intervention", type=str, required=True, help="e.g. id_zero:ACCURACY, leace_erase:..., map_lora:...")
    ap.add_argument("--split", type=str, default="wb_eval_fast")
    ap.add_argument("--limit-seeds", type=int, default=100)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--allow-sealed-final", action="store_true")
    ap.add_argument("--same-state-only", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rep = run_paired_evaluation(
        args.base,
        args.prep_root,
        args.role,
        args.intervention,
        args.out,
        split_name=args.split,
        limit_seeds=args.limit_seeds,
        workers=args.workers,
        allow_sealed_final=args.allow_sealed_final,
        run_closed_loop=(not args.same_state_only),
    )
    print(json.dumps({
        "status": "OK",
        "role": rep["role"],
        "intervention": rep["intervention_spec"],
        "n_paired_seeds": rep["n_paired_seeds"],
        "same_state": rep["same_state_counterfactual"],
        "outcomes": rep["paired_outcomes"],
        "domain": rep["domain_counters"],
        "sha256": rep["sha256"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
