#!/usr/bin/env python3
"""P03 & P04: Dual-layer non-combat raw 32-table frame + float32 final activation collector,
dynamic 8L/12L streaming cross-layer covariance accumulator, and hook/precision empirical auditor.

Supports:
  --mode pilot200 : 34 seeds/char x 6 chars = 204 runs (from wb_train tail [1666:1700], disjoint from tier2k!)
                    + full empirical audit of old out_norm hook error & float16 vs float32 act_score error.
  --mode tier2k   : 300 wb_train_tier2k + 60 wb_val_tier2k = 360 runs/char x 6 chars = 2,160 runs.
  --mode tier10k  : 1,700 wb_train + 300 wb_val = 2,000 runs/char x 6 chars = 12,000 runs.

Zero intrusion on SpireLens mod/server files; runs strictly in float32 deterministic eval mode.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import resource
import struct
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

# 7 target variables tracked in streaming cross-layer Brain-CT covariance:
# [run_won, act_boss_reached, act_boss_door_hp_ratio, model_pwin_prob, floor_norm, max_pmno_monster_prob, max_elites_ahead_norm]
CT_TARGET_NAMES = (
    "run_won",
    "act_boss_reached",
    "act_boss_door_hp_ratio",
    "model_pwin_prob",
    "floor_norm",
    "max_pmno_monster_prob",
    "max_elites_ahead_norm",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _materialize_full_payload(fr: Any, N_TABLES: int, N_COLS: Any, DIR_STRIDE: int, DATA_OFFSET: int, WORD: int, H: Any, fnv1a32: Any) -> bytes:
    """Ensure a Frame's binary payload is 100% self-contained (zero elided -1 tables)."""
    if not fr.elided:
        return bytes(fr.payload)
    v1_bytes: list[bytes] = []
    dir_arr = np.zeros((N_TABLES, DIR_STRIDE), dtype="<i4")
    cur_off = DATA_OFFSET
    for tid in range(N_TABLES):
        arr = np.ascontiguousarray(fr.table(tid), dtype="<i4")
        raw_b = arr.tobytes()
        h_u32 = fnv1a32(raw_b)
        h_i32 = h_u32 - (1 << 32) if h_u32 >= (1 << 31) else h_u32
        dir_arr[tid, 0] = tid
        dir_arr[tid, 1] = arr.shape[0]
        dir_arr[tid, 2] = int(N_COLS[tid])
        dir_arr[tid, 3] = cur_off
        dir_arr[tid, 4] = h_i32
        v1_bytes.append(raw_b)
        cur_off += len(raw_b)

    orig_hdr = np.array(fr.header, dtype="<i4", copy=True)
    gvals = np.array(fr.gvals, dtype="<i4", copy=True)
    n_tab_total = int(orig_hdr[int(H.N_TABLES)])
    trailer_bytes = bytearray()
    if n_tab_total > N_TABLES:
        old_x0 = DATA_OFFSET + sum(
            int(r) * int(c) * WORD for r, c in zip(fr.rows, N_COLS) if int(r) > 0
        )
        raw_payload = bytes(fr.payload)
        pos = old_x0
        dir_sz = DIR_STRIDE * WORD
        while pos < len(raw_payload):
            tid, nr, nc, _off, h_val = struct.unpack_from("<5i", raw_payload, pos)
            data_len = nr * nc * WORD
            new_off = cur_off + len(trailer_bytes) + dir_sz
            chunk = raw_payload[pos + dir_sz : pos + dir_sz + data_len]
            trailer_bytes.extend(struct.pack("<5i", tid, nr, nc, new_off, h_val))
            trailer_bytes.extend(chunk)
            pos += dir_sz + data_len

    total_bytes = cur_off + len(trailer_bytes)
    orig_hdr[int(H.FRAME_BYTES)] = total_bytes
    out = bytearray()
    out.extend(orig_hdr.tobytes())
    out.extend(gvals.tobytes())
    out.extend(dir_arr.tobytes())
    for b in v1_bytes:
        out.extend(b)
    out.extend(trailer_bytes)
    return bytes(out)


def _worker_run(args_tuple: tuple[Any, ...]) -> dict[str, Any]:
    (
        worker_id,
        base_str,
        adv_str,
        host_str,
        weights_str,
        role,
        job_items,  # list of (run_idx, split_tag, seed_str, seed_fp)
        envs_per_worker,
        threads_per_worker,
        run_hook_audit,
        max_fork_cands_per_worker,
    ) = args_tuple

    tpw = str(max(1, int(threads_per_worker)))
    os.environ["OMP_NUM_THREADS"] = tpw
    os.environ["MKL_NUM_THREADS"] = tpw
    os.environ["OPENBLAS_NUM_THREADS"] = tpw
    os.environ["DOTNET_ROOT"] = f"{base_str}/dotnet"
    os.environ["DOTNET_EnableCrashReport"] = "0"
    os.environ["DOTNET_GCConserveMemory"] = "9"
    os.environ["DOTNET_PROCESSOR_COUNT"] = "1"
    os.environ["LD_LIBRARY_PATH"] = f"{base_str}/runtime-libs/icu73:" + os.environ.get("LD_LIBRARY_PATH", "")
    torch.set_num_threads(max(1, int(threads_per_worker)))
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
    from spire.proto import fnv1a32, parse_frame
    from spire.schema import (
        DATA_OFFSET,
        DIR_STRIDE,
         ActionCol,
        CardCol,
        CreatureCol,
        G,
        H,
        IntentCol,
        Kind,
        N_COLS,
        N_TABLES,
        PowerCol,
        PubMapNodeOddsCol,
        Result,
        RouteCol,
        SeatCol,
        Table,
        Verb,
        WORD,
    )

    m = infer.load_model(
        weights_str,
        device=torch.device("cpu"),
        weights="ema",
        rules_mode="free",
        vocab_dir=Path(adv_str) / "vocab",
    )
    net, tok = m.net, m.tok
    net.eval()
    n_layers = int(net.config.n_layers)
    d_model = int(net.config.d_model)
    reset_flags = int(m.reset_flags)

    # Set up white-box capture hooks on net (zero mutation of outputs)
    cap_box: dict[str, Any] = {
        "block_0_in": None,
        "block_outs": [None] * n_layers,
        "out_norm": None,
        "h_final": None,
        "a_final": None,
        "raw_score": None,
    }

    net.blocks[0].register_forward_pre_hook(lambda _mod, inp: cap_box.__setitem__("block_0_in", inp[0].detach()))
    for li in range(n_layers):
        def _make_blk_hook(idx: int):
            def _hk(_mod: Any, _inp: Any, out: torch.Tensor) -> None:
                cap_box["block_outs"][idx] = out.detach()
            return _hk
        net.blocks[li].register_forward_hook(_make_blk_hook(li))

    net.out_norm.register_forward_hook(lambda _mod, _inp, out: cap_box.__setitem__("out_norm", out.detach()))

    def _act_pre(_mod: Any, inp: Any) -> None:
        cap_box["a_final"] = inp[0].detach()

    def _act_post(_mod: Any, _inp: Any, out: torch.Tensor) -> None:
        cap_box["raw_score"] = out.detach()

    net.act_score.register_forward_pre_hook(_act_pre)
    net.act_score.register_forward_hook(_act_post)

    orig_forward_internal = net._forward

    def _wrapped_forward(batch: Any, **kwargs: Any):
        out_d, h_fin, c_vec = orig_forward_internal(batch, **kwargs)
        cap_box["h_final"] = h_fin.detach()
        return out_d, h_fin, c_vec

    net._forward = _wrapped_forward  # type: ignore[method-assign]

    # Build card vulnerability/damage lookup for micro-mistake tagging
    base = Path(base_str)
    host_root = Path(host_str)
    loc = {}
    for cand_loc in (
        Path(adv_str) / "vocab/fair-localization-eng.json",
        host_root / "host/game/fair-localization-eng.json",
        base / "game/fair-localization-eng.json",
    ):
        if cand_loc.exists():
            loc = json.loads(cand_loc.read_text(encoding="utf-8"))
            break
    cards_loc = loc.get("tables", {}).get("cards", {})
    vuln_cids: set[int] = set()
    pure_dmg_cids: set[int] = set()
    vuln_pid = tok.vocab.id("power", "VULNERABLE_POWER") if "VULNERABLE_POWER" in tok.vocab["power"].entries else -1
    for cid, cname in enumerate(tok.vocab["card"].entries):
        desc = str(cards_loc.get(f"{cname}.description", "")).lower()
        if not desc:
            continue
        if "vulnerable" in desc:
            vuln_cids.add(cid)
        elif "damage" in desc and not any(
            k in desc for k in ("draw", "energy", "cost", "next", "vulnerable", "strength", "weak", "block", "exhaust", "discard")
        ):
            pure_dmg_cids.add(cid)

    room_entries = tok.vocab["enum:RoomType"].entries

    def room_cat_v(rt: int) -> str:
        name = room_entries[rt] if 0 <= rt < len(room_entries) else "Other"
        if "Boss" in name:
            return "Boss"
        if "Elite" in name:
            return "Elite"
        if "Monster" in name:
            return "Monster"
        return "Other"

    def incoming_damage(fr: Any) -> int:
        intents = fr.table(Table.INTENTS)
        total = 0
        for row in intents:
            dmg = int(row[IntentCol.DMG_SEAT0])
            hits = max(1, int(row[IntentCol.HITS]))
            if dmg > 0:
                total += dmg * hits
        return total

    def extract_map_features_quick(fr: Any) -> tuple[float, float]:
        """(max_pmno_monster_prob in [0,1], max_elites_ahead_norm in [0,1]) for Brain-CT target Y."""
        max_pmno = 0.0
        pmno = fr.pub_map_node_odds
        if pmno is not None and len(pmno) > 0:
            max_pmno = float(pmno[:, int(PubMapNodeOddsCol.PROB_MONSTER)].max()) / 10000.0
        max_el = 0.0
        rt = fr.route
        if rt is not None and len(rt) > 0:
            max_el = min(1.0, float(rt[:, int(RouteCol.ELITES_TO_BOSS)].max()) / 5.0)
        return max_pmno, max_el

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
        expected_hashes=(m.vocab.hash, m.catalog.hash),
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
        cyc = CycleBan(m.vocab, commit_select=tc.commit_select, removal=m.removal, mode=tc.rules_mode, **cyc_kw) if tc.cycle_ban else None
        return hist, cyc

    chars = parse_lineup(role, m.vocab)
    n_slots = min(envs_per_worker, len(job_items))
    hosts = [HostProcess(host_cfg) for _ in range(n_slots)]
    job_iter = iter(job_items)

    # Split-isolated streaming Brain-CT covariance accumulators (train vs val, plus Kind==MAP with PMNO>0)
    n_sites = n_layers + 3
    n_targets = len(CT_TARGET_NAMES)

    def _empty_ct_bucket() -> dict[str, Any]:
        return {
            "n": 0,
            "sum_x": np.zeros((n_sites, d_model), dtype=np.float64),
            "sum_xx": np.zeros((n_sites, d_model, d_model), dtype=np.float64),
            "sum_xy": np.zeros((n_sites, d_model, n_targets), dtype=np.float64),
            "sum_y": np.zeros((n_targets,), dtype=np.float64),
            "sum_yy": np.zeros((n_targets, n_targets), dtype=np.float64),
        }

    ct_buckets: dict[str, dict[str, Any]] = {
        "train": _empty_ct_bucket(),
        "val": _empty_ct_bucket(),
        "map_unk_train": _empty_ct_bucket(),
        "map_unk_val": _empty_ct_bucket(),
    }

    macro_records: list[dict[str, Any]] = []
    combat_records: list[dict[str, Any]] = []
    fork_candidates: list[dict[str, Any]] = []
    run_summaries: list[dict[str, Any]] = []

    # Hook & precision empirical audit accumulators
    audit_frames = 0
    max_fp32_logit_err = 0.0
    max_fp32_margin_err = 0.0
    old_hook_post_delta_norms: list[float] = []
    old_hook_logit_errs: list[float] = []
    old_hook_margin_errs: list[float] = []
    old_hook_pwin_errs: list[float] = []
    old_hook_top1_flips = 0
    fp16_logit_errs: list[float] = []
    fp16_margin_errs: list[float] = []
    fp16_violate_1e5 = 0
    bf16_logit_errs: list[float] = []

    def open_ep(h: HostProcess, item: tuple[int, str, str, str]) -> dict[str, Any]:
        run_idx, split_tag, seed_str, seed_fp = item
        rc = EpisodeJob(chars, role, 10, seed_str).reset_cmd(reset_flags, max_decisions=20_000)
        fr = h.reset_with(rc)
        hist, cyc = make_trackers()
        return {
            "host": h,
            "run_idx": run_idx,
            "split": split_tag,
            "seed": seed_str,
            "seed_fp": seed_fp,
            "frame": fr,
            "prev": fr,
            "hist": hist,
            "cyc": cyc,
            "seq": 0,
            "combat_decs": 0,
            "in_fight": False,
            "fight_idx": -1,
            "fight_key": (-1, -1),
            "fight_start_hp": 0,
            "fight_pots": 0,
            "fight_room": "Monster",
            "fight_act": 1,
            "fork_saved_in_fight": False,
            "fight_samples": {},  # tag -> captured dict
            "fights_meta": [],    # list of finished fight outcomes
            "boss_door_hp_by_act": {},  # act(1..3) -> hp at first Boss combat frame
            "ep_macros": [],      # buffered macro frames for end-of-episode label backfill
            "ep_combats": [],     # buffered sampled combat frames for backfill
            "t0": time.perf_counter(),
        }

    t_worker0 = time.perf_counter()
    total_decs_worker = 0
    speed_probed = False

    try:
        active = []
        for h in hosts:
            try:
                active.append(open_ep(h, next(job_iter)))
            except StopIteration:
                break

        while active:
            B_cur = len(active)
            frames = [ep["frame"] for ep in active]
            enc = tok.encode_batch(frames, sort=False)
            samples = enc.samples()
            active_bans_list: list[set[int]] = []
            for i, ep in enumerate(active):
                if ep["hist"] is not None:
                    enc.history[i] = ep["hist"].observe(frames[i])
                if ep["cyc"] is not None:
                    ep["cyc"].observe(frames[i], samples[i])
                    active_bans_list.append(set(ep["cyc"].active_bans))
                else:
                    active_bans_list.append(set())

            batch = tok.collate_encoded(enc, 0, B_cur)
            with torch.inference_mode():
                out = net(batch)

            A_pad = int(batch["act_mask"].shape[1])
            masked_logits_b = out["logits"].float()  # (B_cur, A_pad)
            raw_scores_b = cap_box["raw_score"].float().view(B_cur, A_pad)
            a_final_b = cap_box["a_final"].float().view(B_cur, A_pad, d_model)
            h_final_b = cap_box["h_final"].float()       # (B_cur, T, d_model)
            h_out_norm_b = cap_box["out_norm"].float()   # (B_cur, T, d_model)
            b0_in_b = cap_box["block_0_in"].float()
            blk_outs_b = [t.float() for t in cap_box["block_outs"]]

            val_b = out["value"].float().numpy()
            pwin_logit_b = out["pwin_logit"].float().numpy()
            floors_b = (out["floors_pred"].float() * m.floors_scale).numpy()
            hp_pred_b = out["hp_pred"].float().numpy()

            next_active = []
            for i, ep in enumerate(active):
                fr = ep["frame"]
                n_act = int(fr.n_actions)
                bans_i = active_bans_list[i]
                ml_row = masked_logits_b[i, :n_act].numpy()
                rl_row = raw_scores_b[i, :n_act].numpy()
                legal_mask = np.isfinite(ml_row)
                act = int(np.argmax(np.where(legal_mask, ml_row, -np.inf)))

                pwin_logit_val = float(pwin_logit_b[i])
                pw = float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, pwin_logit_val)))))
                in_combat_flag = int(fr.gvals[G.IN_COMBAT]) != 0
                kind_int = int(fr.gvals[G.KIND])
                act_num = int(fr.gvals[G.ACT_INDEX]) + 1
                fl_num = int(fr.gvals[G.TOTAL_FLOOR])
                fight_key = (fl_num, int(fr.gvals[G.COMBATS_WON]))
                seats = fr.table(Table.SEATS)
                cur_hp = int(seats[0, SeatCol.HP]) if len(seats) else 0
                max_hp = int(seats[0, SeatCol.MAX_HP]) if len(seats) else 1
                cur_gold = int(seats[0, SeatCol.GOLD]) if len(seats) else 0
                player_cr = int(seats[0, SeatCol.CREATURE_ROW]) if len(seats) else 0
                rc_str = room_cat_v(int(fr.gvals[G.ROOM_TYPE]))

                # Close previous fight when leaving combat or entering a new fight_key
                if ep["in_fight"] and ((not in_combat_flag) or (fight_key != ep["fight_key"])):
                    ep["in_fight"] = False
                    f_loss = max(0, ep["fight_start_hp"] - cur_hp)
                    ep["fights_meta"].append({
                        "fight_idx": ep["fight_idx"],
                        "act": ep["fight_act"],
                        "room": ep["fight_room"],
                        "net_hp_loss": f_loss,
                        "pots_used": ep["fight_pots"],
                        "survived": True,
                    })
                    for s_item in ep["fight_samples"].values():
                        ep["ep_combats"].append(s_item)
                    ep["fight_samples"] = {}

                if in_combat_flag and (not ep["in_fight"]):
                    ep["in_fight"] = True
                    ep["fight_idx"] += 1
                    ep["fight_key"] = fight_key
                    ep["fight_start_hp"] = cur_hp
                    ep["fight_pots"] = 0
                    ep["fight_room"] = rc_str
                    ep["fight_act"] = act_num
                    ep["fork_saved_in_fight"] = False
                    if rc_str == "Boss" and act_num not in ep["boss_door_hp_by_act"]:
                        ep["boss_door_hp_by_act"][act_num] = cur_hp

                acts_tbl = fr.table(Table.ACTIONS)
                ar = acts_tbl[act]
                verb = int(ar[ActionCol.VERB])
                if verb == int(Verb.USE_POTION):
                    ep["fight_pots"] += 1

                a_fin_i = a_final_b[i, :n_act].clone()  # (n_act, 384) float32
                h_fin_g = h_final_b[i, 0].clone()       # (384,) float32

                # --- NON-COMBAT MACRO DECISION CAPTURE (100% of non-combat steps) ---
                if not in_combat_flag:
                    # Verify float32 recompute parity on every macro frame; run full hook/fp16 audit when enabled
                    with torch.inference_mode():
                        re_logits = net.act_score(a_fin_i).view(-1).float().numpy()
                    err32 = float(np.max(np.abs(re_logits - rl_row)))
                    if err32 > max_fp32_logit_err:
                        max_fp32_logit_err = err32
                    if n_act >= 2:
                        d_orig = rl_row[:, None] - rl_row[None, :]
                        d_re = re_logits[:, None] - re_logits[None, :]
                        merr32 = float(np.max(np.abs(d_re - d_orig)))
                        if merr32 > max_fp32_margin_err:
                            max_fp32_margin_err = merr32

                    if run_hook_audit:
                        audit_frames += 1
                        h_on_g = h_out_norm_b[i, 0]
                        pdelta = float((h_fin_g - h_on_g).norm().item())
                        old_hook_post_delta_norms.append(pdelta)

                        with torch.inference_mode():
                            ctx_diff = net.act_ctx(h_on_g.unsqueeze(0)) - net.act_ctx(h_fin_g.unsqueeze(0))
                            a_old_hook = a_fin_i + ctx_diff.expand(n_act, -1)
                            logits_old_hook = net.act_score(a_old_hook).view(-1).float().numpy()
                            pwin_old_hook = float(net.aux_head(h_on_g.unsqueeze(0))[0, 0].float().item())

                            a_fp16 = a_fin_i.to(torch.float16).to(torch.float32)
                            logits_fp16 = net.act_score(a_fp16).view(-1).float().numpy()
                            a_bf16 = a_fin_i.to(torch.bfloat16).to(torch.float32)
                            logits_bf16 = net.act_score(a_bf16).view(-1).float().numpy()

                        old_l_err = float(np.max(np.abs(logits_old_hook - rl_row)))
                        old_hook_logit_errs.append(old_l_err)
                        old_hook_pwin_errs.append(abs(pwin_old_hook - pwin_logit_val))
                        if n_act >= 2:
                            d_old = logits_old_hook[:, None] - logits_old_hook[None, :]
                            old_hook_margin_errs.append(float(np.max(np.abs(d_old - (rl_row[:, None] - rl_row[None, :])))))
                            top_old = int(np.argmax(np.where(legal_mask, logits_old_hook, -np.inf)))
                            if top_old != act:
                                old_hook_top1_flips += 1

                        e16 = float(np.max(np.abs(logits_fp16 - rl_row)))
                        fp16_logit_errs.append(e16)
                        if e16 > 1e-5:
                            fp16_violate_1e5 += 1
                        if n_act >= 2:
                            d16 = logits_fp16[:, None] - logits_fp16[None, :]
                            fp16_margin_errs.append(float(np.max(np.abs(d16 - (rl_row[:, None] - rl_row[None, :])))))
                        bf16_logit_errs.append(float(np.max(np.abs(logits_bf16 - rl_row))))

                    # Collect per-layer global vectors for Brain-CT streaming covariance (backfilled once episode ends)
                    layer_vecs = np.empty((n_sites, d_model), dtype=np.float32)
                    layer_vecs[0] = b0_in_b[i, 0].numpy()
                    for li in range(n_layers):
                        layer_vecs[1 + li] = blk_outs_b[li][i, 0].numpy()
                    layer_vecs[1 + n_layers] = h_out_norm_b[i, 0].numpy()
                    layer_vecs[2 + n_layers] = h_fin_g.numpy()

                    max_pmno, max_el = extract_map_features_quick(fr)
                    full_raw_bytes = _materialize_full_payload(
                        fr, N_TABLES, N_COLS, DIR_STRIDE, DATA_OFFSET, WORD, H, fnv1a32
                    )
                    ep["ep_macros"].append({
                        "run_idx": ep["run_idx"],
                        "seed_fp": ep["seed_fp"],
                        "split": ep["split"],
                        "seq": ep["seq"],
                        "act": act_num,
                        "floor": fl_num,
                        "kind": kind_int,
                        "kind_name": Kind(kind_int).name,
                        "hp": cur_hp,
                        "max_hp": max_hp,
                        "gold": cur_gold,
                        "n_actions": n_act,
                        "chosen_row": act,
                        "banned_rows": sorted(bans_i),
                        "history_vec": enc.history[i].astype(np.int16).tolist(),
                        "next_fight_idx": ep["fight_idx"] + 1,
                        "raw_frame": full_raw_bytes,
                        "h_final_global": h_fin_g.numpy(),
                        "a_final": a_fin_i.numpy(),
                        "raw_logits": rl_row.astype(np.float32),
                        "legal_mask": legal_mask.astype(np.bool_),
                        "model_value": float(val_b[i]),
                        "model_pwin_logit": pwin_logit_val,
                        "model_floors_pred": float(floors_b[i]),
                        "model_hp_pred": float(hp_pred_b[i]),
                        "max_pmno": max_pmno,
                        "max_el": max_el,
                        "layer_vecs": layer_vecs,
                    })

                # --- COMBAT REPRESENTATIVE & DIVERGENCE SAMPLING ---
                elif kind_int == int(Kind.COMBAT):
                    ep["combat_decs"] += 1
                    n_unbanned = int(legal_mask.sum())
                    zm = np.where(legal_mask, ml_row, -np.inf)
                    z_max = float(np.max(zm))
                    exp_z = np.where(legal_mask, np.exp(zm - z_max), 0.0)
                    probs = exp_z / max(float(exp_z.sum()), 1e-12)
                    ent_norm = 0.0
                    if n_unbanned > 1:
                        ent = -float(np.sum(np.where(probs > 1e-12, probs * np.log(np.maximum(probs, 1e-12)), 0.0)))
                        ent_norm = ent / math.log(n_unbanned)

                    # Detect vulnerability ordering opportunity & avoidable END_TURN opportunity
                    has_vuln_opp = False
                    has_avoid_et_opp = False
                    if n_unbanned > 1:
                        cards = fr.table(Table.CARDS)
                        powers = fr.table(Table.POWERS)
                        vuln_owners = {
                            int(pr[PowerCol.OWNER_ROW])
                            for pr in powers
                            if int(pr[PowerCol.POWER_ID]) == vuln_pid and int(pr[PowerCol.OWNER_ROW]) != player_cr
                        } if vuln_pid >= 0 else set()
                        legal_play_cids = set()
                        has_non_end = False
                        for ai in range(n_act):
                            if not legal_mask[ai]:
                                continue
                            ar_i = acts_tbl[ai]
                            vb_i = int(ar_i[ActionCol.VERB])
                            if vb_i != int(Verb.END_TURN):
                                has_non_end = True
                            if vb_i == int(Verb.PLAY_CARD) and int(ar_i[ActionCol.SRC_TABLE]) == int(Table.CARDS):
                                sr_i = int(ar_i[ActionCol.SRC_ROW])
                                if 0 <= sr_i < len(cards):
                                    legal_play_cids.add(int(cards[sr_i, CardCol.CARD_ID]))
                        if (legal_play_cids & vuln_cids) and (legal_play_cids & pure_dmg_cids) and not vuln_owners:
                            has_vuln_opp = True
                        creatures = fr.table(Table.CREATURES)
                        p_blk = int(creatures[player_cr, CreatureCol.BLOCK]) if 0 <= player_cr < len(creatures) else 0
                        if has_non_end and incoming_damage(fr) > p_blk:
                            has_avoid_et_opp = True

                    def pack_combat_snap(sample_tag: str, score_key: float) -> dict[str, Any]:
                        return {
                            "sample_tag": sample_tag,
                            "score_key": score_key,
                            "run_idx": ep["run_idx"],
                            "seed_fp": ep["seed_fp"],
                            "split": ep["split"],
                            "fight_idx": ep["fight_idx"],
                            "seq": ep["seq"],
                            "act": act_num,
                            "floor": fl_num,
                            "hp": cur_hp,
                            "max_hp": max_hp,
                            "n_actions": n_act,
                            "chosen_row": act,
                            "entropy_norm": round(ent_norm, 6),
                            "has_vuln_opp": has_vuln_opp,
                            "has_avoid_et_opp": has_avoid_et_opp,
                            "h_final_global": h_fin_g.numpy(),
                            "a_final": a_fin_i.numpy(),
                            "raw_logits": rl_row.astype(np.float32),
                            "legal_mask": legal_mask.astype(np.bool_),
                            "model_value": float(val_b[i]),
                            "model_pwin_logit": pwin_logit_val,
                            "model_hp_pred": float(hp_pred_b[i]),
                        }

                    fs = ep["fight_samples"]
                    if "first_turn_open" not in fs:
                        fs["first_turn_open"] = pack_combat_snap("first_turn_open", 0.0)
                    crisis_score = (1.0 - pw) + incoming_damage(fr) / max(max_hp, 1)
                    if "peak_crisis" not in fs or crisis_score > fs["peak_crisis"]["score_key"]:
                        fs["peak_crisis"] = pack_combat_snap("peak_crisis", crisis_score)
                    if pw >= 0.85 and n_unbanned >= 2:
                        div_score = ent_norm + (1.0 if has_vuln_opp else 0.0) + (0.5 if has_avoid_et_opp else 0.0)
                        if "high_pwin_divergence" not in fs or div_score > fs["high_pwin_divergence"]["score_key"]:
                            fs["high_pwin_divergence"] = pack_combat_snap("high_pwin_divergence", div_score)
                        # Save candidate prefix & full frame for P06-c CombatFork single-fight paired rollouts
                        if (
                            len(fork_candidates) < max_fork_cands_per_worker
                            and (has_vuln_opp or has_avoid_et_opp or ent_norm >= 0.55)
                            and (not ep["fork_saved_in_fight"])
                        ):
                            ep["fork_saved_in_fight"] = True
                            full_c_raw = _materialize_full_payload(
                                fr, N_TABLES, N_COLS, DIR_STRIDE, DATA_OFFSET, WORD, H, fnv1a32
                            )
                            sorted_legal = sorted(
                                [ai for ai in range(n_act) if legal_mask[ai]],
                                key=lambda ai: -float(ml_row[ai]),
                            )[:3]
                            fork_candidates.append({
                                "run_idx": ep["run_idx"],
                                "seed": ep["seed"],
                                "seed_fp": ep["seed_fp"],
                                "split": ep["split"],
                                "seq": ep["seq"],
                                "act": act_num,
                                "floor": fl_num,
                                "hp": cur_hp,
                                "max_hp": max_hp,
                                "pwin": round(pw, 5),
                                "entropy_norm": round(ent_norm, 5),
                                "has_vuln_opp": has_vuln_opp,
                                "has_avoid_et_opp": has_avoid_et_opp,
                                "top_legal_actions": sorted_legal,
                                "action_prefix": list(ep.get("action_history", [])),
                                "history_vec": enc.history[i].astype(np.int16).tolist(),
                                "raw_frame": full_c_raw,
                            })

                # Advance trackers & host
                ep.setdefault("action_history", []).append(act)
                if ep["hist"] is not None:
                    ep["hist"].record(fr, samples[i], act)
                if ep["cyc"] is not None:
                    ep["cyc"].record(fr, act)
                ep["seq"] += 1
                total_decs_worker += 1
                if worker_id == 0 and (not speed_probed) and total_decs_worker >= 200:
                    speed_probed = True
                    dt = max(time.perf_counter() - t_worker0, 1e-6)
                    rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
                    print(
                        f"  [SPEED-PROBE {role} w0] {total_decs_worker} decs in {dt:.1f}s | "
                        f"w0_dec/s={total_decs_worker/dt:.1f} | w0_rss={rss_gib:.2f} GiB",
                        flush=True,
                    )

                nf = ep["host"].step(act)
                if nf.elided:
                    nf.resolve_elided(ep["prev"])
                ep["prev"] = nf
                ep["frame"] = nf

                if nf.is_terminal:
                    won = bool(nf.result == Result.WIN)
                    term_act = int(nf.gvals[G.ACT_INDEX]) + 1
                    term_fl = int(nf.gvals[G.TOTAL_FLOOR])
                    if ep["in_fight"]:
                        seats_end = nf.table(Table.SEATS)
                        hp_end = int(seats_end[0, SeatCol.HP]) if len(seats_end) else 0
                        f_loss = max(0, ep["fight_start_hp"] - hp_end) if won else ep["fight_start_hp"]
                        ep["fights_meta"].append({
                            "fight_idx": ep["fight_idx"],
                            "act": ep["fight_act"],
                            "room": ep["fight_room"],
                            "net_hp_loss": f_loss,
                            "pots_used": ep["fight_pots"],
                            "survived": won,
                        })
                        for s_item in ep["fight_samples"].values():
                            if s_item is not None:
                                ep["ep_combats"].append(s_item)
                        ep["fight_samples"] = {}

                    fight_lookup = {fm["fight_idx"]: fm for fm in ep["fights_meta"]}

                    # Backfill episode outcome & Brain-CT streaming covariance across all buffered macro frames
                    for mrec in ep["ep_macros"]:
                        m_act = mrec["act"]
                        b_hp = ep["boss_door_hp_by_act"].get(m_act, 0)
                        b_reached = 1 if m_act in ep["boss_door_hp_by_act"] else 0
                        nxt_f = fight_lookup.get(mrec["next_fight_idx"])
                        mrec["run_won"] = 1 if won else 0
                        mrec["terminal_act"] = term_act
                        mrec["terminal_floor"] = term_fl
                        mrec["act_boss_reached"] = b_reached
                        mrec["act_boss_door_hp"] = int(b_hp)
                        mrec["next_combat_net_hp_loss"] = int(nxt_f["net_hp_loss"]) if nxt_f is not None else -1

                        lvecs = mrec.pop("layer_vecs").astype(np.float64)  # (n_sites, d)
                        m_pw = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, mrec["model_pwin_logit"]))))
                        pmno_v = float(mrec.pop("max_pmno"))
                        el_v = float(mrec.pop("max_el"))
                        y_vec = np.array([
                            float(mrec["run_won"]),
                            float(b_reached),
                            float(b_hp) / max(float(mrec["max_hp"]), 1.0),
                            m_pw,
                            min(1.0, float(mrec["floor"]) / 50.0),
                            pmno_v,
                            el_v,
                        ], dtype=np.float64)
                        sp_key = "val" if mrec["split"] == "val" else "train"
                        xx_i = lvecs[:, :, None] * lvecs[:, None, :]
                        xy_i = lvecs[:, :, None] * y_vec[None, None, :]
                        yy_i = np.outer(y_vec, y_vec)
                        b_main = ct_buckets[sp_key]
                        b_main["n"] += 1
                        b_main["sum_x"] += lvecs
                        b_main["sum_xx"] += xx_i
                        b_main["sum_xy"] += xy_i
                        b_main["sum_y"] += y_vec
                        b_main["sum_yy"] += yy_i
                        if int(mrec["kind"]) == int(Kind.MAP) and pmno_v > 0.0:
                            b_map = ct_buckets[f"map_unk_{sp_key}"]
                            b_map["n"] += 1
                            b_map["sum_x"] += lvecs
                            b_map["sum_xx"] += xx_i
                            b_map["sum_xy"] += xy_i
                            b_map["sum_y"] += y_vec
                            b_map["sum_yy"] += yy_i
                        macro_records.append(mrec)

                    for crec in ep["ep_combats"]:
                        fm = fight_lookup.get(crec["fight_idx"], {})
                        crec["run_won"] = 1 if won else 0
                        crec["fight_net_hp_loss"] = int(fm.get("net_hp_loss", 0))
                        crec["fight_potions_used"] = int(fm.get("pots_used", 0))
                        crec["fight_survived"] = 1 if fm.get("survived", False) else 0
                        combat_records.append(crec)

                    run_summaries.append({
                        "run_idx": ep["run_idx"],
                        "seed_fp": ep["seed_fp"],
                        "split": ep["split"],
                        "won": won,
                        "terminal_act": term_act,
                        "terminal_floor": term_fl,
                        "decisions": ep["seq"],
                        "combat_decisions": ep["combat_decs"],
                        "macro_decisions": len(ep["ep_macros"]),
                        "fights_count": len(ep["fights_meta"]),
                        "elapsed_s": round(time.perf_counter() - ep["t0"], 2),
                    })

                    try:
                        next_active.append(open_ep(ep["host"], next(job_iter)))
                    except StopIteration:
                        pass
                else:
                    next_active.append(ep)
            active = next_active
    finally:
        for h in hosts:
            try:
                h.close()
            except Exception:
                pass

    return {
        "worker_id": worker_id,
        "total_decs": total_decs_worker,
        "run_summaries": run_summaries,
        "macro_records": macro_records,
        "combat_records": combat_records,
        "fork_candidates": fork_candidates,
        "ct_buckets": ct_buckets,
        "audit": {
            "frames": audit_frames,
            "max_fp32_logit_err": max_fp32_logit_err,
            "max_fp32_margin_err": max_fp32_margin_err,
            "old_hook_post_delta_norms": old_hook_post_delta_norms,
            "old_hook_logit_errs": old_hook_logit_errs,
            "old_hook_margin_errs": old_hook_margin_errs,
            "old_hook_pwin_errs": old_hook_pwin_errs,
            "old_hook_top1_flips": old_hook_top1_flips,
            "fp16_logit_errs": fp16_logit_errs,
            "fp16_margin_errs": fp16_margin_errs,
            "fp16_violate_1e5": fp16_violate_1e5,
            "bf16_logit_errs": bf16_logit_errs,
        },
    }


def _compute_split_ridge_r2_curves(
    train_b: dict[str, Any],
    val_b: dict[str, Any],
    site_names: list[str],
    ridge_alpha: float = 1000.0,
) -> dict[str, dict[str, dict[str, float]]]:
    """Fit centered Ridge strictly on ``train_b`` and evaluate UNCLAMPED R^2 on both ``train_b`` and ``val_b``.

    If ``val_b['n'] == 0`` (e.g. pilot200 single-split mode), ``val_r2`` is omitted (`{}`).
    """
    n_tr = int(train_b["n"])
    n_va = int(val_b["n"])
    if n_tr < 10:
        return {"train_in_sample": {}, "val_heldout": {}}

    mu_y_tr = train_b["sum_y"] / n_tr
    var_y_tr = np.diag(train_b["sum_yy"] / n_tr - np.outer(mu_y_tr, mu_y_tr))
    has_val = n_va >= 10
    if has_val:
        mu_y_va = val_b["sum_y"] / n_va
        var_y_va = np.diag(val_b["sum_yy"] / n_va - np.outer(mu_y_va, mu_y_va))
    else:
        mu_y_va = np.zeros_like(mu_y_tr)
        var_y_va = np.zeros_like(var_y_tr)

    tr_curves: dict[str, dict[str, float]] = {tname: {} for tname in CT_TARGET_NAMES}
    va_curves: dict[str, dict[str, float]] = {tname: {} for tname in CT_TARGET_NAMES} if has_val else {}
    d = int(train_b["sum_x"].shape[1])
    eye = np.eye(d, dtype=np.float64) * (float(ridge_alpha) / float(n_tr))

    for s_idx, sname in enumerate(site_names):
        mu_x_tr = train_b["sum_x"][s_idx] / n_tr
        cov_xx_tr = train_b["sum_xx"][s_idx] / n_tr - np.outer(mu_x_tr, mu_x_tr)
        cov_xy_tr = train_b["sum_xy"][s_idx] / n_tr - np.outer(mu_x_tr, mu_y_tr)
        w = np.linalg.solve(cov_xx_tr + eye, cov_xy_tr)  # (d, K)
        b_vec = mu_y_tr - (mu_x_tr @ w)  # (K,)

        for k_idx, tname in enumerate(CT_TARGET_NAMES):
            vy_tr = float(var_y_tr[k_idx])
            if vy_tr <= 1e-12:
                tr_curves[tname][sname] = 0.0
            else:
                wk = w[:, k_idx]
                cxy = cov_xy_tr[:, k_idx]
                mse_tr = vy_tr - 2.0 * float(np.dot(wk, cxy)) + float(wk @ (cov_xx_tr @ wk))
                tr_curves[tname][sname] = round(1.0 - mse_tr / vy_tr, 5)

            if has_val:
                vy_va = float(var_y_va[k_idx])
                if vy_va <= 1e-12:
                    va_curves[tname][sname] = 0.0
                else:
                    wk = w[:, k_idx]
                    bk = float(b_vec[k_idx])
                    # Exact out-of-sample MSE = E_val[(x^T w + b - y)^2] from val sufficient statistics
                    exx_va = val_b["sum_xx"][s_idx] / n_va
                    exy_va = val_b["sum_xy"][s_idx, :, k_idx] / n_va
                    ex_va = val_b["sum_x"][s_idx] / n_va
                    ey_va = float(mu_y_va[k_idx])
                    eyy_va = float(val_b["sum_yy"][k_idx, k_idx] / n_va)
                    mse_va = (
                        float(wk @ (exx_va @ wk))
                        + bk * bk
                        + eyy_va
                        + 2.0 * bk * float(np.dot(ex_va, wk))
                        - 2.0 * float(np.dot(wk, exy_va))
                        - 2.0 * bk * ey_va
                    )
                    va_curves[tname][sname] = round(1.0 - mse_va / vy_va, 5)

    return {"train_in_sample": tr_curves, "val_heldout": va_curves}


def _pack_split_ct_npz_and_preview(
    ct_path: Path,
    merged_buckets: dict[str, dict[str, Any]],
    site_names: list[str],
) -> tuple[str, dict[str, Any]]:
    tr_b = merged_buckets["train"]
    va_b = merged_buckets["val"]
    mtr_b = merged_buckets["map_unk_train"]
    mva_b = merged_buckets["map_unk_val"]
    np.savez_compressed(
        ct_path,
        site_names=np.array(site_names),
        target_names=np.array(CT_TARGET_NAMES),
        train_n=np.array(tr_b["n"], dtype=np.int64),
        train_sum_x=tr_b["sum_x"],
        train_sum_xx=tr_b["sum_xx"],
        train_sum_xy=tr_b["sum_xy"],
        train_sum_y=tr_b["sum_y"],
        train_sum_yy=tr_b["sum_yy"],
        val_n=np.array(va_b["n"], dtype=np.int64),
        val_sum_x=va_b["sum_x"],
        val_sum_xx=va_b["sum_xx"],
        val_sum_xy=va_b["sum_xy"],
        val_sum_y=va_b["sum_y"],
        val_sum_yy=va_b["sum_yy"],
        map_unk_train_n=np.array(mtr_b["n"], dtype=np.int64),
        map_unk_train_sum_x=mtr_b["sum_x"],
        map_unk_train_sum_xx=mtr_b["sum_xx"],
        map_unk_train_sum_xy=mtr_b["sum_xy"],
        map_unk_train_sum_y=mtr_b["sum_y"],
        map_unk_train_sum_yy=mtr_b["sum_yy"],
        map_unk_val_n=np.array(mva_b["n"], dtype=np.int64),
        map_unk_val_sum_x=mva_b["sum_x"],
        map_unk_val_sum_xx=mva_b["sum_xx"],
        map_unk_val_sum_xy=mva_b["sum_xy"],
        map_unk_val_sum_y=mva_b["sum_y"],
        map_unk_val_sum_yy=mva_b["sum_yy"],
    )
    ct_sha = sha256_file(ct_path)
    curves_a1k = _compute_split_ridge_r2_curves(tr_b, va_b, site_names, ridge_alpha=1000.0)
    curves_a10k = _compute_split_ridge_r2_curves(tr_b, va_b, site_names, ridge_alpha=10000.0)
    map_unk_curves = _compute_split_ridge_r2_curves(mtr_b, mva_b, site_names, ridge_alpha=200.0)
    preview = {
        "train_frames": int(tr_b["n"]),
        "val_frames": int(va_b["n"]),
        "map_unk_train_frames": int(mtr_b["n"]),
        "map_unk_val_frames": int(mva_b["n"]),
        "alpha_1000": curves_a1k,
        "alpha_10000_run_scaled": {
            "val_heldout_run_won": curves_a10k["val_heldout"].get("run_won", {}),
            "train_in_sample_run_won": curves_a10k["train_in_sample"].get("run_won", {}),
        },
        "map_unk_subset_alpha_200": {
            "val_heldout_pmno": map_unk_curves["val_heldout"].get("max_pmno_monster_prob", {}),
            "train_in_sample_pmno": map_unk_curves["train_in_sample"].get("max_pmno_monster_prob", {}),
        },
    }
    return ct_sha, preview


def _pack_pt_bundle(records: list[dict[str, Any]], is_combat: bool) -> dict[str, Any]:
    if not records:
        return {"h_final_global": torch.zeros((0, 384), dtype=torch.float32)}
    h_glob = torch.from_numpy(np.stack([r["h_final_global"] for r in records]).astype(np.float32))
    offsets = [0]
    a_list, rl_list, lm_list = [], [], []
    for r in records:
        af = r["a_final"]
        offsets.append(offsets[-1] + int(af.shape[0]))
        a_list.append(af)
        rl_list.append(r["raw_logits"])
        lm_list.append(r["legal_mask"])

    bundle: dict[str, Any] = {
        "h_final_global": h_glob,
        "action_ptr_offsets": torch.tensor(offsets, dtype=torch.int64),
        "a_final_flat": torch.from_numpy(np.concatenate(a_list, axis=0).astype(np.float32)),
        "raw_logits_flat": torch.from_numpy(np.concatenate(rl_list, axis=0).astype(np.float32)),
        "legal_mask_flat": torch.from_numpy(np.concatenate(lm_list, axis=0).astype(np.bool_)),
        "run_idx": torch.tensor([r["run_idx"] for r in records], dtype=torch.int32),
        "seq": torch.tensor([r["seq"] for r in records], dtype=torch.int32),
        "act": torch.tensor([r["act"] for r in records], dtype=torch.int16),
        "floor": torch.tensor([r["floor"] for r in records], dtype=torch.int16),
        "hp": torch.tensor([r["hp"] for r in records], dtype=torch.int16),
        "max_hp": torch.tensor([r["max_hp"] for r in records], dtype=torch.int16),
        "n_actions": torch.tensor([r["n_actions"] for r in records], dtype=torch.int16),
        "chosen_row": torch.tensor([r["chosen_row"] for r in records], dtype=torch.int16),
        "run_won": torch.tensor([r["run_won"] for r in records], dtype=torch.int8),
        "model_value": torch.tensor([r["model_value"] for r in records], dtype=torch.float32),
        "model_pwin_logit": torch.tensor([r["model_pwin_logit"] for r in records], dtype=torch.float32),
        "model_hp_pred": torch.tensor([r["model_hp_pred"] for r in records], dtype=torch.float32),
        "splits": [r["split"] for r in records],
        "seed_fps": [r["seed_fp"] for r in records],
    }
    if not is_combat:
        bundle["kind"] = torch.tensor([r["kind"] for r in records], dtype=torch.int16)
        bundle["gold"] = torch.tensor([r["gold"] for r in records], dtype=torch.int32)
        bundle["model_floors_pred"] = torch.tensor([r["model_floors_pred"] for r in records], dtype=torch.float32)
        bundle["act_boss_reached"] = torch.tensor([r["act_boss_reached"] for r in records], dtype=torch.int8)
        bundle["act_boss_door_hp"] = torch.tensor([r["act_boss_door_hp"] for r in records], dtype=torch.int16)
        bundle["next_combat_net_hp_loss"] = torch.tensor([r["next_combat_net_hp_loss"] for r in records], dtype=torch.int16)
    else:
        bundle["sample_tags"] = [r["sample_tag"] for r in records]
        bundle["entropy_norm"] = torch.tensor([r["entropy_norm"] for r in records], dtype=torch.float32)
        bundle["has_vuln_opp"] = torch.tensor([r["has_vuln_opp"] for r in records], dtype=torch.bool)
        bundle["has_avoid_et_opp"] = torch.tensor([r["has_avoid_et_opp"] for r in records], dtype=torch.bool)
        bundle["fight_net_hp_loss"] = torch.tensor([r["fight_net_hp_loss"] for r in records], dtype=torch.int16)
        bundle["fight_potions_used"] = torch.tensor([r["fight_potions_used"] for r in records], dtype=torch.int16)
        bundle["fight_survived"] = torch.tensor([r["fight_survived"] for r in records], dtype=torch.int8)
    return bundle


def run_collection(
    base_dir: Path,
    out_dir: Path,
    mode: str,
    workers: int = 24,
    envs_per_worker: int = 2,
    threads_per_worker: int = 2,
    resume: bool = False,
    roles: tuple[str, ...] = CHARACTERS,
) -> dict[str, Any]:
    os.umask(0o077)
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    from load_whitebox_data import load_seed_split, write_raw_frames_archive
    from p01_seed_manifest import XXH64Hasher

    hasher = XXH64Hasher()
    sub_name = {"pilot200": "pilot200", "tier2k": "tier2k", "tier10k": "tier10k"}[mode]
    stage_dir = out_dir / sub_name
    stage_dir.mkdir(parents=True, exist_ok=True)
    run_hook_audit = (mode == "pilot200")

    adv_str = str(base_dir / "v22-eval-20261205/spire-advisor-v1.7.4")
    host_str = str(base_dir / "fixed-hosts-1204/spirenet-fool")
    weights_dir = base_dir / "v22-eval-20261205/weights"

    t_global0 = time.perf_counter()
    per_role_manifest: dict[str, Any] = {}
    hook_audit_by_role: dict[str, Any] = {}
    global_max_fp32_err = 0.0
    global_decs = 0
    global_runs = 0
    global_macro_frames = 0
    global_combat_frames = 0

    ctx = mp.get_context("spawn")

    for r_i, role in enumerate(roles, 1):
        role_ckpt_p = stage_dir / f"role_summary_{role}.json"
        if resume and role_ckpt_p.is_file() and (not run_hook_audit):
            cached = json.loads(role_ckpt_p.read_text(encoding="utf-8"))
            raw_ok = (stage_dir / cached["raw_archive"]["file"]).is_file()
            pt_ok = (stage_dir / cached["macro_acts_pt"]["file"]).is_file()
            if raw_ok and pt_ok:
                per_role_manifest[role] = cached
                global_decs += int(cached["total_decisions"])
                global_runs += int(cached["runs_completed"])
                global_macro_frames += int(cached["macro_frames"])
                global_combat_frames += int(cached["combat_sampled_frames"])
                global_max_fp32_err = max(global_max_fp32_err, float(cached["max_float32_logit_recompute_err"]))
                print(f"[{mode} {r_i}/{len(roles)} {role} RESUMED] {cached['runs_completed']} runs already verified on disk.", flush=True)
                continue

        t_role0 = time.perf_counter()
        w_fname, w_sha = EXPECTED_V22[role]
        w_path = weights_dir / w_fname
        if sha256_file(w_path) != w_sha:
            raise ValueError(f"Weight SHA-256 mismatch on {w_path}")

        # Select disjoint seeds strictly from P01 manifest
        jobs: list[tuple[int, str, str, str]] = []
        if mode == "pilot200":
            full_tr = load_seed_split(out_dir, f"wb_train_{role}", slice_tier2k=False)
            pilot_seeds = full_tr[-34:]  # indices [1666:1700], 100% disjoint from tier2k [0:300]!
            for idx, s in enumerate(pilot_seeds):
                jobs.append((idx, "pilot", s, hasher.fingerprint(s)))
        elif mode == "tier2k":
            tr_s = load_seed_split(out_dir, f"wb_train_{role}", slice_tier2k=True)
            va_s = load_seed_split(out_dir, f"wb_val_{role}", slice_tier2k=True)
            for idx, s in enumerate(tr_s):
                jobs.append((idx, "train", s, hasher.fingerprint(s)))
            for idx, s in enumerate(va_s, start=len(tr_s)):
                jobs.append((idx, "val", s, hasher.fingerprint(s)))
        else:
            tr_s = load_seed_split(out_dir, f"wb_train_{role}", slice_tier2k=False)
            va_s = load_seed_split(out_dir, f"wb_val_{role}", slice_tier2k=False)
            for idx, s in enumerate(tr_s):
                jobs.append((idx, "train", s, hasher.fingerprint(s)))
            for idx, s in enumerate(va_s, start=len(tr_s)):
                jobs.append((idx, "val", s, hasher.fingerprint(s)))

        eff_workers = min(workers, len(jobs))
        chunks: list[list[tuple[int, str, str, str]]] = [[] for _ in range(eff_workers)]
        for j_i, item in enumerate(jobs):
            chunks[j_i % eff_workers].append(item)

        max_fork_per_w = max(4, 140 // max(1, eff_workers))
        worker_args = [
            (
                wi,
                str(base_dir),
                adv_str,
                host_str,
                str(w_path),
                role,
                chunks[wi],
                envs_per_worker,
                threads_per_worker,
                run_hook_audit,
                max_fork_per_w,
            )
            for wi in range(eff_workers)
            if chunks[wi]
        ]

        print(
            f"[{mode} {r_i}/{len(roles)} {role}] launching {len(worker_args)} workers x {envs_per_worker} envs "
            f"for {len(jobs)} runs...",
            flush=True,
        )
        with ctx.Pool(processes=len(worker_args)) as pool:
            w_outs = pool.map(_worker_run, worker_args)

        w_outs.sort(key=lambda x: x["worker_id"])
        all_runs = [r for wo in w_outs for r in wo["run_summaries"]]
        all_runs.sort(key=lambda r: r["run_idx"])
        all_macros = [r for wo in w_outs for r in wo["macro_records"]]
        all_macros.sort(key=lambda r: (r["run_idx"], r["seq"]))
        all_combats = [r for wo in w_outs for r in wo["combat_records"]]
        all_combats.sort(key=lambda r: (r["run_idx"], r["seq"], r["sample_tag"]))
        all_forks = [r for wo in w_outs for r in wo["fork_candidates"]]
        all_forks.sort(key=lambda r: (r["run_idx"], r["seq"]))

        role_decs = sum(wo["total_decs"] for wo in w_outs)
        role_wins = sum(1 for r in all_runs if r["won"])
        n_layers_role = 12 if role == "DEFECT" else 8
        site_names = ["block_0_in", *[f"block_{li}_out" for li in range(n_layers_role)], "out_norm_only", "h_final"]

        merged_ct: dict[str, dict[str, Any]] = {}
        for bkey in ("train", "val", "map_unk_train", "map_unk_val"):
            merged_ct[bkey] = {
                "n": sum(wo["ct_buckets"][bkey]["n"] for wo in w_outs),
                "sum_x": sum(wo["ct_buckets"][bkey]["sum_x"] for wo in w_outs),
                "sum_xx": sum(wo["ct_buckets"][bkey]["sum_xx"] for wo in w_outs),
                "sum_xy": sum(wo["ct_buckets"][bkey]["sum_xy"] for wo in w_outs),
                "sum_y": sum(wo["ct_buckets"][bkey]["sum_y"] for wo in w_outs),
                "sum_yy": sum(wo["ct_buckets"][bkey]["sum_yy"] for wo in w_outs),
            }

        # Write 1: Raw 32-table frames (.bin.zst)
        raw_archive_entries = [
            {
                "run_idx": r["run_idx"],
                "seed_fp": r["seed_fp"],
                "split": r["split"],
                "seq": r["seq"],
                "act": r["act"],
                "floor": r["floor"],
                "kind": r["kind"],
                "kind_name": r["kind_name"],
                "hp": r["hp"],
                "max_hp": r["max_hp"],
                "gold": r["gold"],
                "n_actions": r["n_actions"],
                "chosen_row": r["chosen_row"],
                "banned_rows": r["banned_rows"],
                "history_vec": r["history_vec"],
                "run_won": r["run_won"],
                "terminal_act": r["terminal_act"],
                "terminal_floor": r["terminal_floor"],
                "act_boss_reached": r["act_boss_reached"],
                "act_boss_door_hp": r["act_boss_door_hp"],
                "next_combat_net_hp_loss": r["next_combat_net_hp_loss"],
                "raw_frame": r["raw_frame"],
            }
            for r in all_macros
        ]
        raw_meta = write_raw_frames_archive(stage_dir / f"macro_raw_frames_{role}.bin.zst", raw_archive_entries)

        # Write 2: Macro float32 activations (.pt)
        macro_pt_path = stage_dir / f"macro_acts_{role}.pt"
        torch.save(_pack_pt_bundle(all_macros, is_combat=False), macro_pt_path)
        macro_pt_sha = sha256_file(macro_pt_path)

        # Write 3: Combat sampled float32 activations (.pt) + fork candidates (.bin.zst)
        combat_pt_path = stage_dir / f"combat_acts_{role}.pt"
        torch.save(_pack_pt_bundle(all_combats, is_combat=True), combat_pt_path)
        combat_pt_sha = sha256_file(combat_pt_path)

        fork_meta = write_raw_frames_archive(stage_dir / f"combat_fork_candidates_{role}.bin.zst", all_forks)

        # Write 4: Split-isolated Layer Brain-CT covariance (.npz)
        ct_path = stage_dir / f"layer_ct_cov_{role}.npz"
        ct_sha, r2_curves = _pack_split_ct_npz_and_preview(ct_path, merged_ct, site_names)

        # Aggregate precision & hook audit
        role_max_fp32 = max((wo["audit"]["max_fp32_logit_err"] for wo in w_outs), default=0.0)
        role_max_fp32_m = max((wo["audit"]["max_fp32_margin_err"] for wo in w_outs), default=0.0)
        global_max_fp32_err = max(global_max_fp32_err, role_max_fp32)

        if run_hook_audit:
            af_cnt = sum(wo["audit"]["frames"] for wo in w_outs)
            pd_all = [x for wo in w_outs for x in wo["audit"]["old_hook_post_delta_norms"]]
            ol_all = [x for wo in w_outs for x in wo["audit"]["old_hook_logit_errs"]]
            om_all = [x for wo in w_outs for x in wo["audit"]["old_hook_margin_errs"]]
            op_all = [x for wo in w_outs for x in wo["audit"]["old_hook_pwin_errs"]]
            oflips = sum(wo["audit"]["old_hook_top1_flips"] for wo in w_outs)
            f16_l = [x for wo in w_outs for x in wo["audit"]["fp16_logit_errs"]]
            f16_m = [x for wo in w_outs for x in wo["audit"]["fp16_margin_errs"]]
            f16_v = sum(wo["audit"]["fp16_violate_1e5"] for wo in w_outs)
            bf16_l = [x for wo in w_outs for x in wo["audit"]["bf16_logit_errs"]]

            hook_audit_by_role[role] = {
                "audited_macro_frames": af_cnt,
                "fixed_hook_float32": {
                    "max_logit_abs_err": round(role_max_fp32, 9),
                    "max_margin_abs_err": round(role_max_fp32_m, 9),
                    "passes_1e5_contract": role_max_fp32 <= 1e-5,
                },
                "old_out_norm_hook_omission_error": {
                    "post_delta_l2_mean": round(float(np.mean(pd_all)), 5) if pd_all else 0.0,
                    "post_delta_l2_max": round(float(np.max(pd_all)), 5) if pd_all else 0.0,
                    "logit_abs_err_median": round(float(np.median(ol_all)), 5) if ol_all else 0.0,
                    "logit_abs_err_max": round(float(np.max(ol_all)), 5) if ol_all else 0.0,
                    "pairwise_margin_err_max": round(float(np.max(om_all)), 5) if om_all else 0.0,
                    "pwin_logit_abs_err_max": round(float(np.max(op_all)), 5) if op_all else 0.0,
                    "top1_action_flip_count": oflips,
                    "top1_action_flip_rate": round(oflips / max(1, len(om_all)), 5),
                },
                "float16_storage_quantization_error": {
                    "logit_abs_err_median": round(float(np.median(f16_l)), 6) if f16_l else 0.0,
                    "logit_abs_err_p99": round(float(np.percentile(f16_l, 99)), 6) if f16_l else 0.0,
                    "logit_abs_err_max": round(float(np.max(f16_l)), 6) if f16_l else 0.0,
                    "pairwise_margin_err_max": round(float(np.max(f16_m)), 6) if f16_m else 0.0,
                    "violate_1e5_frames": f16_v,
                    "violate_1e5_rate": round(f16_v / max(1, af_cnt), 5),
                    "bfloat16_logit_abs_err_max": round(float(np.max(bf16_l)), 6) if bf16_l else 0.0,
                },
            }

        role_wall = time.perf_counter() - t_role0
        global_decs += role_decs
        global_runs += len(all_runs)
        global_macro_frames += len(all_macros)
        global_combat_frames += len(all_combats)
        elapsed_total = time.perf_counter() - t_global0
        rem_roles = len(roles) - r_i
        eta_s = (elapsed_total / r_i) * rem_roles

        kind_counts: dict[str, int] = {}
        for mr in all_macros:
            kn = mr["kind_name"]
            kind_counts[kn] = kind_counts.get(kn, 0) + 1

        per_role_manifest[role] = {
            "weight_file": w_fname,
            "weight_sha256": w_sha,
            "n_layers": n_layers_role,
            "runs_planned": len(jobs),
            "runs_completed": len(all_runs),
            "wins": role_wins,
            "win_rate": round(role_wins / max(1, len(all_runs)), 4),
            "total_decisions": role_decs,
            "decisions_per_sec": round(role_decs / max(role_wall, 1e-6), 1),
            "wall_seconds": round(role_wall, 2),
            "macro_frames": len(all_macros),
            "macro_frames_by_kind": kind_counts,
            "combat_sampled_frames": len(all_combats),
            "max_float32_logit_recompute_err": round(role_max_fp32, 9),
            "raw_archive": raw_meta,
            "macro_acts_pt": {
                "file": macro_pt_path.name,
                "bytes": macro_pt_path.stat().st_size,
                "sha256": macro_pt_sha,
            },
            "combat_acts_pt": {
                "file": combat_pt_path.name,
                "bytes": combat_pt_path.stat().st_size,
                "sha256": combat_pt_sha,
            },
            "combat_fork_candidates": fork_meta,
            "layer_ct_cov_npz": {
                "file": ct_path.name,
                "bytes": ct_path.stat().st_size,
                "sha256": ct_sha,
                "n_sites": len(site_names),
                "ridge_r2_preview": r2_curves,
            },
        }
        role_ckpt_p.write_text(json.dumps(per_role_manifest[role], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(
            f"[{mode} {r_i}/{len(roles)} {role} DONE] wins={role_wins}/{len(all_runs)} ({role_wins/len(all_runs):.1%}) | "
            f"decs={role_decs} ({role_decs/role_wall:.1f} dec/s) | macro={len(all_macros)} combat={len(all_combats)} | "
            f"fp32_err={role_max_fp32:.2e} | role_s={role_wall:.1f}s | ETA={eta_s:.1f}s",
            flush=True,
        )

    total_wall = round(time.perf_counter() - t_global0, 2)
    total_disk_bytes = sum(
        p.stat().st_size for p in stage_dir.iterdir() if p.is_file()
    )
    manifest = {
        "schema": "spirelens_whitebox_collection_v1",
        "mode": mode,
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "precision": "float32_deterministic",
        "reset_flags": 134216475,
        "rules_mode": "free",
        "ux_guard": False,
        "total_runs": global_runs,
        "total_wins": sum(per_role_manifest[r]["wins"] for r in roles),
        "overall_win_rate": round(sum(per_role_manifest[r]["wins"] for r in roles) / max(1, global_runs), 4),
        "total_decisions": global_decs,
        "overall_decisions_per_sec": round(global_decs / max(total_wall, 1e-6), 1),
        "total_macro_frames": global_macro_frames,
        "total_combat_sampled_frames": global_combat_frames,
        "max_float32_logit_recompute_err": round(global_max_fp32_err, 9),
        "total_disk_bytes": total_disk_bytes,
        "total_disk_mib": round(total_disk_bytes / (1024.0 * 1024.0), 2),
        "wall_seconds": total_wall,
        "per_role": per_role_manifest,
    }
    m_path = stage_dir / "collection_manifest.json"
    m_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    m_path.write_bytes(m_bytes)
    manifest["manifest_sha256"] = hashlib.sha256(m_bytes).hexdigest()

    if run_hook_audit:
        audit_summary = {
            "schema": "spirelens_whitebox_hook_precision_audit_v1",
            "mode": mode,
            "total_audited_macro_frames": sum(v["audited_macro_frames"] for v in hook_audit_by_role.values()),
            "global_max_fixed_hook_float32_logit_err": round(global_max_fp32_err, 9),
            "global_max_old_out_norm_hook_logit_err": round(
                max(v["old_out_norm_hook_omission_error"]["logit_abs_err_max"] for v in hook_audit_by_role.values()), 5
            ),
            "global_old_out_norm_hook_top1_flips": sum(
                v["old_out_norm_hook_omission_error"]["top1_action_flip_count"] for v in hook_audit_by_role.values()
            ),
            "global_max_float16_logit_err": round(
                max(v["float16_storage_quantization_error"]["logit_abs_err_max"] for v in hook_audit_by_role.values()), 6
            ),
            "global_float16_violate_1e5_frames": sum(
                v["float16_storage_quantization_error"]["violate_1e5_frames"] for v in hook_audit_by_role.values()
            ),
            "by_role": hook_audit_by_role,
        }
        a_path = stage_dir / "hook_precision_audit.json"
        a_bytes = (json.dumps(audit_summary, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        a_path.write_bytes(a_bytes)
        manifest["hook_audit_sha256"] = hashlib.sha256(a_bytes).hexdigest()

    return manifest


def _ct_recompute_worker(args_tuple: tuple[Any, ...]) -> dict[str, dict[str, Any]]:
    """Pure-PyTorch worker to recompute split-isolated Brain-CT covariances from existing macro_raw_frames."""
    adv_str, host_str, weight_str, chunk_records = args_tuple
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    if f"{adv_str}/server" not in sys.path:
        sys.path.insert(0, f"{adv_str}/server")
    import spire
    host_spire = f"{host_str}/py/spire"
    if host_spire not in spire.__path__:
        spire.__path__.append(host_spire)
    import infer
    from spire.proto import parse_frame
    from spire.schema import Kind, PubMapNodeOddsCol, RouteCol

    m = infer.load_model(
        weight_str,
        device=torch.device("cpu"),
        weights="ema",
        rules_mode="free",
        vocab_dir=Path(adv_str) / "vocab",
    )
    net, tok = m.net, m.tok
    net.eval()
    n_layers = int(net.config.n_layers)
    d_model = int(net.config.d_model)
    n_sites = n_layers + 3
    n_targets = len(CT_TARGET_NAMES)

    cap_box: dict[str, Any] = {
        "block_0_in": None,
        "block_outs": [None] * n_layers,
        "out_norm": None,
        "h_final": None,
    }
    net.blocks[0].register_forward_pre_hook(lambda _mod, inp: cap_box.__setitem__("block_0_in", inp[0].detach()))
    for li in range(n_layers):
        def _mk(idx: int):
            def _hk(_m: Any, _i: Any, out: torch.Tensor) -> None:
                cap_box["block_outs"][idx] = out.detach()
            return _hk
        net.blocks[li].register_forward_hook(_mk(li))
    net.out_norm.register_forward_hook(lambda _mod, _inp, out: cap_box.__setitem__("out_norm", out.detach()))
    orig_fw = net._forward

    def _wfw(batch: Any, **kwargs: Any):
        out_d, h_fin, c_vec = orig_fw(batch, **kwargs)
        cap_box["h_final"] = h_fin.detach()
        return out_d, h_fin, c_vec

    net._forward = _wfw  # type: ignore[method-assign]

    def _empty_b() -> dict[str, Any]:
        return {
            "n": 0,
            "sum_x": np.zeros((n_sites, d_model), dtype=np.float64),
            "sum_xx": np.zeros((n_sites, d_model, d_model), dtype=np.float64),
            "sum_xy": np.zeros((n_sites, d_model, n_targets), dtype=np.float64),
            "sum_y": np.zeros((n_targets,), dtype=np.float64),
            "sum_yy": np.zeros((n_targets, n_targets), dtype=np.float64),
        }

    buckets = {k: _empty_b() for k in ("train", "val", "map_unk_train", "map_unk_val")}
    BSZ = 32
    for b0 in range(0, len(chunk_records), BSZ):
        sub = chunk_records[b0 : b0 + BSZ]
        frames = [parse_frame(r["raw_frame"], verify_hashes=False) for r in sub]
        enc = tok.encode_batch(frames, sort=False)
        for bi, r in enumerate(sub):
            if r.get("history_vec"):
                enc.history[bi] = np.asarray(r["history_vec"], dtype=np.int16)
        batch = tok.collate_encoded(enc, 0, len(sub))
        with torch.inference_mode():
            out = net(batch)
        pwin_b = out["pwin_logit"].float().numpy()
        b0_in_b = cap_box["block_0_in"].float().numpy()
        blk_b = [t.float().numpy() for t in cap_box["block_outs"]]
        on_b = cap_box["out_norm"].float().numpy()
        hf_b = cap_box["h_final"].float().numpy()

        for i, (r, fr) in enumerate(zip(sub, frames)):
            lvecs = np.empty((n_sites, d_model), dtype=np.float64)
            lvecs[0] = b0_in_b[i, 0]
            for li in range(n_layers):
                lvecs[1 + li] = blk_b[li][i, 0]
            lvecs[1 + n_layers] = on_b[i, 0]
            lvecs[2 + n_layers] = hf_b[i, 0]

            pmno = fr.pub_map_node_odds
            max_pmno = float(pmno[:, int(PubMapNodeOddsCol.PROB_MONSTER)].max()) / 10000.0 if (pmno is not None and len(pmno) > 0) else 0.0
            rt = fr.route
            max_el = min(1.0, float(rt[:, int(RouteCol.ELITES_TO_BOSS)].max()) / 5.0) if (rt is not None and len(rt) > 0) else 0.0
            m_pw = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(pwin_b[i])))))

            y_vec = np.array([
                float(r["run_won"]),
                float(r["act_boss_reached"]),
                float(r["act_boss_door_hp"]) / max(float(r["max_hp"]), 1.0),
                m_pw,
                min(1.0, float(r["floor"]) / 50.0),
                max_pmno,
                max_el,
            ], dtype=np.float64)

            sp_key = "val" if r["split"] == "val" else "train"
            xx_i = lvecs[:, :, None] * lvecs[:, None, :]
            xy_i = lvecs[:, :, None] * y_vec[None, None, :]
            yy_i = np.outer(y_vec, y_vec)

            bm = buckets[sp_key]
            bm["n"] += 1
            bm["sum_x"] += lvecs
            bm["sum_xx"] += xx_i
            bm["sum_xy"] += xy_i
            bm["sum_y"] += y_vec
            bm["sum_yy"] += yy_i
            if int(r["kind"]) == int(Kind.MAP) and max_pmno > 0.0:
                bmp = buckets[f"map_unk_{sp_key}"]
                bmp["n"] += 1
                bmp["sum_x"] += lvecs
                bmp["sum_xx"] += xx_i
                bmp["sum_xy"] += xy_i
                bmp["sum_y"] += y_vec
                bmp["sum_yy"] += yy_i
    return buckets


def recompute_split_ct_only(
    base_dir: Path,
    out_dir: Path,
    mode: str = "tier2k",
    workers: int = 18,
    roles: tuple[str, ...] = CHARACTERS,
) -> dict[str, Any]:
    """Offline pure-PyTorch recomputation of split-isolated layer_ct_cov_<CHAR>.npz (zero .NET runs)."""
    os.umask(0o077)
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    from load_whitebox_data import iter_raw_frames_archive

    sub_name = {"pilot200": "pilot200", "tier2k": "tier2k", "tier10k": "tier10k"}[mode]
    stage_dir = out_dir / sub_name
    m_path = stage_dir / "collection_manifest.json"
    manifest = json.loads(m_path.read_text(encoding="utf-8"))

    adv_str = str(base_dir / "v22-eval-20261205/spire-advisor-v1.7.4")
    host_str = str(base_dir / "fixed-hosts-1204/spirenet-fool")
    weights_dir = base_dir / "v22-eval-20261205/weights"
    ctx = mp.get_context("spawn")

    for r_i, role in enumerate(roles, 1):
        t0 = time.perf_counter()
        w_fname, _ = EXPECTED_V22[role]
        w_path = weights_dir / w_fname
        raw_p = stage_dir / f"macro_raw_frames_{role}.bin.zst"
        records = list(iter_raw_frames_archive(raw_p))
        eff_w = min(workers, max(1, len(records) // 64))
        step = math.ceil(len(records) / eff_w)
        w_args = [
            (adv_str, host_str, str(w_path), records[wi * step : (wi + 1) * step])
            for wi in range(eff_w)
            if records[wi * step : (wi + 1) * step]
        ]
        print(f"[CT-RECOMPUTE {r_i}/{len(roles)} {role}] {len(records)} frames on {len(w_args)} workers...", flush=True)
        with ctx.Pool(processes=len(w_args)) as pool:
            w_outs = pool.map(_ct_recompute_worker, w_args)

        n_layers_role = 12 if role == "DEFECT" else 8
        site_names = ["block_0_in", *[f"block_{li}_out" for li in range(n_layers_role)], "out_norm_only", "h_final"]
        merged_ct: dict[str, dict[str, Any]] = {}
        for bkey in ("train", "val", "map_unk_train", "map_unk_val"):
            merged_ct[bkey] = {
                "n": sum(wo[bkey]["n"] for wo in w_outs),
                "sum_x": sum(wo[bkey]["sum_x"] for wo in w_outs),
                "sum_xx": sum(wo[bkey]["sum_xx"] for wo in w_outs),
                "sum_xy": sum(wo[bkey]["sum_xy"] for wo in w_outs),
                "sum_y": sum(wo[bkey]["sum_y"] for wo in w_outs),
                "sum_yy": sum(wo[bkey]["sum_yy"] for wo in w_outs),
            }
        ct_path = stage_dir / f"layer_ct_cov_{role}.npz"
        ct_sha, r2_preview = _pack_split_ct_npz_and_preview(ct_path, merged_ct, site_names)
        os.chmod(ct_path, 0o600)

        cinfo = manifest["per_role"][role]
        cinfo["layer_ct_cov_npz"] = {
            "file": ct_path.name,
            "bytes": ct_path.stat().st_size,
            "sha256": ct_sha,
            "n_sites": len(site_names),
            "split_isolated": True,
            "ridge_r2_preview": r2_preview,
        }
        role_ckpt_p = stage_dir / f"role_summary_{role}.json"
        if role_ckpt_p.is_file():
            role_ckpt_p.write_text(json.dumps(cinfo, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.chmod(role_ckpt_p, 0o600)

        dt = time.perf_counter() - t0
        va_door = r2_preview["alpha_1000"]["val_heldout"].get("act_boss_door_hp_ratio", {}).get("h_final", 0.0)
        va_pwin = r2_preview["alpha_1000"]["val_heldout"].get("model_pwin_prob", {}).get("h_final", 0.0)
        va_won = r2_preview["alpha_10000_run_scaled"]["val_heldout_run_won"].get("h_final", 0.0)
        print(
            f"  [CT-RECOMPUTE {role} DONE in {dt:.1f}s] train={merged_ct['train']['n']} val={merged_ct['val']['n']} "
            f"| val_R2(h_final): pwin={va_pwin:.4f}, door_hp={va_door:.4f}, run_won(a=1e4)={va_won:.4f}",
            flush=True,
        )

    total_disk_bytes = sum(p.stat().st_size for p in stage_dir.iterdir() if p.is_file())
    manifest["total_disk_bytes"] = total_disk_bytes
    manifest["total_disk_mib"] = round(total_disk_bytes / (1024.0 * 1024.0), 2)
    m_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    m_path.write_bytes(m_bytes)
    os.chmod(m_path, 0o600)
    manifest["manifest_sha256"] = hashlib.sha256(m_bytes).hexdigest()
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=("pilot200", "tier2k", "tier10k"), required=True)
    ap.add_argument("--workers", type=int, default=17)
    ap.add_argument("--envs-per-worker", type=int, default=2)
    ap.add_argument("--threads-per-worker", type=int, default=2)
    ap.add_argument("--resume", action="store_true", help="Skip roles with verified role_summary_<CHAR>.json on disk")
    ap.add_argument("--recompute-ct-only", action="store_true", help="Recompute split-isolated layer_ct_cov_<CHAR>.npz offline")
    args = ap.parse_args()
    if args.recompute_ct_only:
        res = recompute_split_ct_only(args.base, args.out_dir, mode=args.mode, workers=args.workers)
        print(json.dumps({
            "status": "OK_CT_RECOMPUTED",
            "mode": res["mode"],
            "manifest_sha256": res["manifest_sha256"],
            "disk_mib": res["total_disk_mib"],
        }, ensure_ascii=False), flush=True)
        return
    res = run_collection(
        args.base,
        args.out_dir,
        args.mode,
        workers=args.workers,
        envs_per_worker=args.envs_per_worker,
        threads_per_worker=args.threads_per_worker,
        resume=args.resume,
    )
    print(json.dumps({
        "status": "OK",
        "mode": res["mode"],
        "total_runs": res["total_runs"],
        "overall_win_rate": res["overall_win_rate"],
        "total_macro_frames": res["total_macro_frames"],
        "overall_dec_per_s": res["overall_decisions_per_sec"],
        "max_fp32_err": res["max_float32_logit_recompute_err"],
        "disk_mib": res["total_disk_mib"],
        "wall_seconds": res["wall_seconds"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
