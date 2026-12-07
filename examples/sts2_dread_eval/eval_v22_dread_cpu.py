#!/usr/bin/env python3
"""Zero-credit multi-process AMX-BF16 CPU Dread-mode evaluator for SpireNet v2.2.

Evaluates a SpireNet v2.2 checkpoint (e.g. IRONCLAD-s49r4-h18-v97070-ema.pt) on
the audited Pandora-fixed v0.114.0 original host (fixed-hosts-1204/spirenet-fool)
launched with `--serve --dread` (GameMode.Dread, Ascension 10) or `--standard`.

Directly imports `load_seed_panel` and `summarize_pairs` from `load_dread_panel.py`
so panel selection and post-hoc verification use the exact same code path.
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
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from load_dread_panel import load_seed_panel, summarize_pairs


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            blk = f.read(1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _init_imports(adv_dir: str, host_root: str):
    if f"{adv_dir}/server" not in sys.path:
        sys.path.insert(0, f"{adv_dir}/server")
    import spire

    host_spire = f"{host_root}/py/spire"
    if host_spire not in spire.__path__:
        spire.__path__.append(host_spire)
    import infer
    from spire.actor import EpisodeJob, parse_lineup
    from spire.cycle import CycleBan
    from spire.history import PublicHistory
    from spire.host import HostConfig, HostProcess
    from spire.schema import (
        ActDominion,
        ActDominionFlag,
        ActionCol,
        CardCol,
        CreatureCol,
        G,
        H,
        IntentCol,
        Kind,
        PowerCol,
        Result,
        SeatCol,
        Table,
        Verb,
    )

    return (
        infer,
        CycleBan,
        PublicHistory,
        HostConfig,
        HostProcess,
        EpisodeJob,
        parse_lineup,
        (
            ActDominion,
            ActDominionFlag,
            ActionCol,
            CardCol,
            CreatureCol,
            G,
            H,
            IntentCol,
            Kind,
            PowerCol,
            Result,
            SeatCol,
            Table,
            Verb,
        ),
    )


def _make_trackers(m, CycleBan, PublicHistory):
    tc = m.tok.config
    hist = PublicHistory(m.tok.width) if tc.public_history else None
    cyc_kw: dict[str, Any] = {}
    if getattr(tc, "mask_dominated_potion_discard", False):
        cyc_kw["mask_dominated_potion_discard"] = True
    if getattr(tc, "mask_reward_relic_before_card", False):
        cyc_kw["mask_reward_relic_before_card"] = True
    cyc = (
        CycleBan(m.vocab, commit_select=tc.commit_select, removal=m.removal, mode=tc.rules_mode, **cyc_kw)
        if tc.cycle_ban
        else None
    )
    return hist, cyc


def _dom_name(ActDominion, dom_id: int) -> str:
    try:
        return ActDominion(dom_id).name
    except ValueError:
        return f"DOM_{dom_id}"


def _eval_worker(args_tuple):
    (
        worker_id,
        base_str,
        adv_str,
        host_str,
        weights_str,
        role,
        seeds_chunk,
        envs_per_worker,
        use_bf16,
        dread_mode,
        progress_file,
    ) = args_tuple

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["DOTNET_ROOT"] = f"{base_str}/dotnet"
    os.environ["DOTNET_EnableCrashReport"] = "0"
    os.environ["DOTNET_PROCESSOR_COUNT"] = "1"
    os.environ["LD_LIBRARY_PATH"] = f"{base_str}/runtime-libs/icu73:" + os.environ.get("LD_LIBRARY_PATH", "")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    infer, CycleBan, PublicHistory, HostConfig, HostProcess, EpisodeJob, parse_lineup, S = _init_imports(
        adv_str, host_str
    )
    (
        ActDominion,
        ActDominionFlag,
        ActionCol,
        CardCol,
        CreatureCol,
        G,
        H,
        IntentCol,
        Kind,
        PowerCol,
        Result,
        SeatCol,
        Table,
        Verb,
    ) = S

    m = infer.load_model(
        weights_str,
        device=torch.device("cpu"),
        weights="ema",
        rules_mode="free",
        vocab_dir=f"{adv_str}/vocab",
    )
    net, tok = m.net, m.tok
    reset_flags = int(m.reset_flags)

    base = Path(base_str)
    host_root = Path(host_str)
    profile = base / "original/veteran-profile.json"
    if not profile.exists():
        profile = base / "fixed-hosts-1204/veteran-profile.json"

    # Build card classification sets matching eval_v22_cpu.py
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
    vuln_cids, pure_dmg_cids, self_dmg_cids = set(), set(), set()
    vuln_pid = tok.vocab.id("power", "VULNERABLE_POWER") if "VULNERABLE_POWER" in tok.vocab["power"].entries else -1
    self_dmg_names = {
        "BLOODLETTING",
        "BLOOD_WALL",
        "BREAKTHROUGH",
        "BRUTALITY",
        "COMBUST",
        "CRIMSON_MANTLE",
        "HEMOKINESIS",
        "INFERNO",
        "OFFERING",
        "RUPTURE",
    }
    for cid, cname in enumerate(tok.vocab["card"].entries):
        cu = str(cname).upper()
        if cu in self_dmg_names:
            self_dmg_cids.add(cid)
        desc = str(cards_loc.get(f"{cname}.description", "")).lower()
        if not desc:
            continue
        if "vulnerable" in desc:
            vuln_cids.add(cid)
        elif "damage" in desc and not any(
            k in desc
            for k in (
                "draw",
                "energy",
                "cost",
                "next",
                "vulnerable",
                "strength",
                "weak",
                "block",
                "exhaust",
                "discard",
                "retain",
                "fatal",
            )
        ):
            pure_dmg_cids.add(cid)

    room_entries = tok.vocab["enum:RoomType"].entries
    mode_entries = tok.vocab["enum:GameMode"].entries
    monster_entries = tok.vocab["monster"].entries
    encounter_entries = tok.vocab["encounter"].entries

    def room_cat_v(rt: int) -> str:
        name = room_entries[rt] if 0 <= rt < len(room_entries) else "Other"
        if "Boss" in name:
            return "Boss"
        if "Elite" in name:
            return "Elite"
        if "Monster" in name:
            return "Monster"
        return str(name)

    def incoming_damage(fr) -> int:
        intents = fr.table(Table.INTENTS)
        if len(intents) == 0:
            return 0
        total = 0
        for row in intents:
            dmg = int(row[IntentCol.DMG_SEAT0])
            hits = max(1, int(row[IntentCol.HITS]))
            if dmg > 0:
                total += dmg * hits
        return total

    def extract_enemies(fr, player_cr: int) -> list[str]:
        creatures = fr.table(Table.CREATURES)
        out = []
        for idx in range(len(creatures)):
            if idx == player_cr:
                continue
            mid = int(creatures[idx, CreatureCol.MODEL_ID])
            mname = monster_entries[mid] if 0 <= mid < len(monster_entries) else f"M{mid}"
            out.append(str(mname))
        return out

    env = dict(
        os.environ,
        SPIREHOST_GAME_DIR=str(host_root / "host/game"),
        DOTNET_ROOT=str(base / "dotnet"),
        STS2_NOSL_VETERAN_PROFILE=str(profile),
        LC_ALL="C.UTF-8",
        DOTNET_TC_QuickJit="0",
        DOTNET_GCConserveMemory="9",
        DOTNET_EnableDiagnostics="0",
        DOTNET_PROCESSOR_COUNT="1",
        DOTNET_EnableCrashReport="0",
    )
    env.pop("STS2_NOSL_EXPORT_PROFILE", None)

    cmd = [
        str(base / "dotnet/dotnet"),
        str(host_root / "host/out/bin/SpireHost/release/SpireHost.dll"),
        "--serve",
    ]
    if dread_mode:
        cmd.append("--dread")

    host_cfg = HostConfig(
        command=tuple(cmd),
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

    chars = parse_lineup(role, m.vocab)
    n_slots = min(envs_per_worker, len(seeds_chunk))
    hosts = [HostProcess(host_cfg) for _ in range(n_slots)]
    seed_iter = iter(seeds_chunk)
    results: list[dict[str, Any]] = []

    def open_ep(h: HostProcess, seed: str) -> dict[str, Any]:
        rc = EpisodeJob(chars, role, 10, seed).reset_cmd(reset_flags, max_decisions=20_000)
        fr = h.reset_with(rc)
        hist, cyc = _make_trackers(m, CycleBan, PublicHistory)

        gm_id = int(fr.gvals[G.GAME_MODE])
        gm_name = str(mode_entries[gm_id]) if 0 <= gm_id < len(mode_entries) else f"GM_{gm_id}"
        asc_val = int(fr.gvals[G.ASCENSION])
        dom_flags = int(fr.gvals[G.ACT_DOMINION_FLAGS])
        is_dread_flag = bool(dom_flags & int(ActDominionFlag.IS_DREAD_RUN))
        if dread_mode and (gm_name != "Dread" or not is_dread_flag):
            raise RuntimeError(
                f"Expected Dread mode on seed={seed}, got game_mode={gm_name} asc={asc_val} dom_flags={dom_flags}"
            )
        if (not dread_mode) and gm_name != "Standard":
            raise RuntimeError(
                f"Expected Standard mode on seed={seed}, got game_mode={gm_name} asc={asc_val}"
            )

        act_dominions: dict[str, str] = {}
        init_dom = int(fr.gvals[G.ACT_DOMINION])
        init_act = int(fr.gvals[G.ACT_INDEX]) + 1
        if init_dom > 0:
            act_dominions[str(init_act)] = _dom_name(ActDominion, init_dom)

        return {
            "host": h,
            "seed": seed,
            "frame": fr,
            "prev": fr,
            "hist": hist,
            "cyc": cyc,
            "start_game_mode": gm_name,
            "start_ascension": asc_val,
            "start_is_dread_flag": is_dread_flag,
            "start_pwin": None,
            "act_dominions": act_dominions,
            "decs": 0,
            "combat_decs": 0,
            "in_fight": False,
            "fight_key": (-1, -1),
            "fight_start_hp": 0,
            "fight_max_hp": 0,
            "fight_pwin": 0.0,
            "fight_room": "Monster",
            "fight_act": 1,
            "fight_floor": 0,
            "fight_dominion": "NONE",
            "fight_dominion_flags": 0,
            "fight_enemies": [],
            "fight_turns": 0,
            "fights": [],
            "pots_by_room": {"Monster": 0, "Elite": 0, "Boss": 0, "Other": 0},
            "self_dmg_plays": 0,
            "hp_vuln_opp": 0,
            "hp_vuln_err": 0,
            "hp_et_opp": 0,
            "hp_et_err": 0,
            "hp_ent_sum": 0.0,
            "hp_ent_n": 0,
            "all_vuln_opp": 0,
            "all_vuln_err": 0,
            "all_et_opp": 0,
            "all_et_err": 0,
            "all_ent_sum": 0.0,
            "all_ent_n": 0,
            "macro_trace": [],
            "t0": time.perf_counter(),
        }

    try:
        active = []
        for h in hosts:
            try:
                s = next(seed_iter)
                active.append(open_ep(h, s))
            except StopIteration:
                break

        while active:
            frames = [ep["frame"] for ep in active]
            enc = tok.encode_batch(frames, sort=False)
            samples = enc.samples()
            for i, ep in enumerate(active):
                if ep["hist"] is not None:
                    enc.history[i] = ep["hist"].observe(frames[i])
                if ep["cyc"] is not None:
                    ep["cyc"].observe(frames[i], samples[i])

            batch = tok.collate_encoded(enc, 0, len(active))
            with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
                out = net(batch)
            logits_np = out["logits"].float().numpy()
            pwin_np = torch.sigmoid(out["pwin_logit"].float()).numpy()

            next_active = []
            for i, ep in enumerate(active):
                fr = ep["frame"]
                row_l = logits_np[i, : fr.n_actions]
                act = int(np.argmax(row_l))
                pw = float(pwin_np[i])

                if ep["start_pwin"] is None:
                    ep["start_pwin"] = round(pw, 4)

                cur_act = int(fr.gvals[G.ACT_INDEX]) + 1
                cur_dom_id = int(fr.gvals[G.ACT_DOMINION])
                if cur_dom_id > 0 and str(cur_act) not in ep["act_dominions"]:
                    ep["act_dominions"][str(cur_act)] = _dom_name(ActDominion, cur_dom_id)

                in_combat_flag = int(fr.gvals[G.IN_COMBAT]) != 0
                is_combat_play = int(fr.gvals[G.KIND]) == int(Kind.COMBAT) and in_combat_flag
                fight_key = (int(fr.gvals[G.TOTAL_FLOOR]), int(fr.gvals[G.COMBATS_WON]))
                seats = fr.table(Table.SEATS)
                cur_hp = int(seats[0, SeatCol.HP]) if len(seats) else 0
                cur_max_hp = int(seats[0, SeatCol.MAX_HP]) if len(seats) else 0
                player_cr = int(seats[0, SeatCol.CREATURE_ROW]) if len(seats) else 0
                rc_str = room_cat_v(int(fr.gvals[G.ROOM_TYPE]))

                if ep["in_fight"] and ((not in_combat_flag) or (fight_key != ep["fight_key"])):
                    ep["in_fight"] = False
                    ep["fights"].append(
                        {
                            "act": ep["fight_act"],
                            "floor": ep["fight_floor"],
                            "room": ep["fight_room"],
                            "dominion": ep["fight_dominion"],
                            "dominion_flags": ep["fight_dominion_flags"],
                            "enemies": ep["fight_enemies"],
                            "start_hp": ep["fight_start_hp"],
                            "max_hp": ep["fight_max_hp"],
                            "pwin": round(ep["fight_pwin"], 4),
                            "turns": ep["fight_turns"],
                            "hp_loss": max(0, ep["fight_start_hp"] - cur_hp),
                            "hp_delta": ep["fight_start_hp"] - cur_hp,
                            "survived": True,
                        }
                    )

                if in_combat_flag and (not ep["in_fight"]):
                    ep["in_fight"] = True
                    ep["fight_key"] = fight_key
                    ep["fight_start_hp"] = cur_hp
                    ep["fight_max_hp"] = cur_max_hp
                    ep["fight_pwin"] = pw
                    ep["fight_room"] = rc_str
                    ep["fight_act"] = cur_act
                    ep["fight_floor"] = int(fr.gvals[G.TOTAL_FLOOR])
                    ep["fight_dominion"] = _dom_name(ActDominion, cur_dom_id)
                    ep["fight_dominion_flags"] = int(fr.gvals[G.ACT_DOMINION_FLAGS])
                    ep["fight_enemies"] = extract_enemies(fr, player_cr)
                    ep["fight_turns"] = int(fr.gvals[G.COMBAT_ROUND])
                elif ep["in_fight"]:
                    ep["fight_turns"] = max(ep["fight_turns"], int(fr.gvals[G.COMBAT_ROUND]))

                acts_tbl = fr.table(Table.ACTIONS)
                ar = acts_tbl[act]
                verb = int(ar[ActionCol.VERB])
                if verb == int(Verb.USE_POTION):
                    pr_key = rc_str if rc_str in ep["pots_by_room"] else "Other"
                    ep["pots_by_room"][pr_key] += 1

                if is_combat_play:
                    ep["combat_decs"] += 1
                    cards = fr.table(Table.CARDS)
                    if verb == int(Verb.PLAY_CARD) and int(ar[ActionCol.SRC_TABLE]) == int(Table.CARDS):
                        sr = int(ar[ActionCol.SRC_ROW])
                        if 0 <= sr < len(cards) and int(cards[sr, CardCol.CARD_ID]) in self_dmg_cids:
                            ep["self_dmg_plays"] += 1

                    # Entropy (all combat + high-P)
                    norm_ent = None
                    if fr.n_actions > 1:
                        finite = row_l[np.isfinite(row_l)]
                        if len(finite) > 1:
                            z = finite - np.max(finite)
                            pr = np.exp(z)
                            pr /= pr.sum()
                            ent = float(-np.sum(pr * np.log(np.clip(pr, 1e-12, 1.0))))
                            norm_ent = ent / math.log(len(finite))
                            ep["all_ent_sum"] += norm_ent
                            ep["all_ent_n"] += 1
                            if pw >= 0.90:
                                ep["hp_ent_sum"] += norm_ent
                                ep["hp_ent_n"] += 1

                    # Tactical diagnostics (all combat + high-P)
                    has_vuln_act = False
                    has_pure_dmg_act = False
                    chosen_pure_dmg = False
                    has_non_end_act = False
                    for a_i in range(fr.n_actions):
                        a_row = acts_tbl[a_i]
                        av = int(a_row[ActionCol.VERB])
                        if av == int(Verb.PLAY_CARD) and int(a_row[ActionCol.SRC_TABLE]) == int(Table.CARDS):
                            has_non_end_act = True
                            sr_i = int(a_row[ActionCol.SRC_ROW])
                            if 0 <= sr_i < len(cards):
                                cid_i = int(cards[sr_i, CardCol.CARD_ID])
                                if cid_i in vuln_cids:
                                    has_vuln_act = True
                                if cid_i in pure_dmg_cids:
                                    has_pure_dmg_act = True
                                    if a_i == act:
                                        chosen_pure_dmg = True

                    if has_vuln_act and has_pure_dmg_act:
                        creatures = fr.table(Table.CREATURES)
                        powers = fr.table(Table.POWERS)
                        vuln_owners = (
                            set(powers[powers[:, PowerCol.POWER_ID] == vuln_pid, PowerCol.OWNER_ROW].tolist())
                            if (vuln_pid >= 0 and len(powers))
                            else set()
                        )
                        enemy_rows = [
                            r_idx
                            for r_idx in range(len(creatures))
                            if r_idx != player_cr and int(creatures[r_idx, CreatureCol.HP]) > 0
                        ]
                        if any(er not in vuln_owners for er in enemy_rows):
                            ep["all_vuln_opp"] += 1
                            if pw >= 0.90:
                                ep["hp_vuln_opp"] += 1
                            if chosen_pure_dmg:
                                tgt_r = int(ar[ActionCol.TGT_ROW])
                                if tgt_r < 0 or tgt_r not in vuln_owners:
                                    ep["all_vuln_err"] += 1
                                    if pw >= 0.90:
                                        ep["hp_vuln_err"] += 1

                    creatures = fr.table(Table.CREATURES)
                    player_blk = (
                        int(creatures[player_cr, CreatureCol.BLOCK]) if 0 <= player_cr < len(creatures) else 0
                    )
                    inc_dmg = incoming_damage(fr)
                    if has_non_end_act and inc_dmg > player_blk:
                        ep["all_et_opp"] += 1
                        if pw >= 0.90:
                            ep["hp_et_opp"] += 1
                        if verb == int(Verb.END_TURN):
                            ep["all_et_err"] += 1
                            if pw >= 0.90:
                                ep["hp_et_err"] += 1
                elif not in_combat_flag:
                    if len(ep["macro_trace"]) < 25:
                        ep["macro_trace"].append(f"{int(fr.gvals[G.TOTAL_FLOOR])}:{int(fr.gvals[G.KIND])}:{act}")

                if ep["hist"] is not None:
                    ep["hist"].record(fr, samples[i], act)
                if ep["cyc"] is not None:
                    ep["cyc"].record(fr, act)
                ep["decs"] += 1
                nf = ep["host"].step(act)
                if nf.elided:
                    nf.resolve_elided(ep["prev"])
                ep["prev"] = nf
                ep["frame"] = nf

                if nf.is_terminal:
                    won = bool(nf.result == Result.WIN)
                    aborted = bool(nf.result == Result.ABORTED)
                    death_room = "None"
                    death_enemies: list[str] = []
                    death_dominion = "NONE"
                    if ep["in_fight"]:
                        seats_end = nf.table(Table.SEATS)
                        hp_end = int(seats_end[0, SeatCol.HP]) if len(seats_end) else 0
                        ep["fights"].append(
                            {
                                "act": ep["fight_act"],
                                "floor": ep["fight_floor"],
                                "room": ep["fight_room"],
                                "dominion": ep["fight_dominion"],
                                "dominion_flags": ep["fight_dominion_flags"],
                                "enemies": ep["fight_enemies"],
                                "start_hp": ep["fight_start_hp"],
                                "max_hp": ep["fight_max_hp"],
                                "pwin": round(ep["fight_pwin"], 4),
                                "turns": ep["fight_turns"],
                                "hp_loss": max(0, ep["fight_start_hp"] - hp_end),
                                "hp_delta": ep["fight_start_hp"] - hp_end,
                                "survived": won,
                            }
                        )
                        if not won:
                            death_room = ep["fight_room"]
                            death_enemies = list(ep["fight_enemies"])
                            death_dominion = ep["fight_dominion"]
                    elif not won:
                        death_room = room_cat_v(int(nf.gvals[G.ROOM_TYPE]))
                        death_dominion = ep["act_dominions"].get(
                            str(int(nf.gvals[G.ACT_INDEX]) + 1),
                            _dom_name(ActDominion, int(nf.gvals[G.ACT_DOMINION])),
                        )

                    fl = int(nf.gvals[G.TOTAL_FLOOR])
                    act_idx = int(nf.gvals[G.ACT_INDEX]) + 1
                    death_act_dominion = (
                        ep["act_dominions"].get(str(act_idx), death_dominion) if not won else "NONE"
                    )
                    boss1_id = int(nf.gvals[G.BOSS_ENCOUNTER])
                    boss2_id = int(nf.gvals[G.SECOND_BOSS_ENCOUNTER])
                    boss1_name = (
                        str(encounter_entries[boss1_id]) if 0 <= boss1_id < len(encounter_entries) else ""
                    )
                    boss2_name = (
                        str(encounter_entries[boss2_id]) if 0 <= boss2_id < len(encounter_entries) else ""
                    )

                    rec = {
                        "seed": ep["seed"],
                        "character": role,
                        "mode": "dread" if dread_mode else "standard",
                        "start_game_mode": ep["start_game_mode"],
                        "start_ascension": ep["start_ascension"],
                        "start_is_dread_flag": ep["start_is_dread_flag"],
                        "start_pwin": ep["start_pwin"],
                        "act_dominions": ep["act_dominions"],
                        "won": won,
                        "aborted": aborted,
                        "result": int(nf.result),
                        "terminal_reason": int(nf.gvals[G.TERMINAL_REASON]),
                        "abort_reason": int(nf.gvals[G.ABORT_REASON]),
                        "floor": fl,
                        "act": act_idx,
                        "act_floor": int(nf.gvals[G.ACT_FLOOR]),
                        "combats_won": int(nf.gvals[G.COMBATS_WON]),
                        "elites_won": int(nf.gvals[G.ELITES_WON]),
                        "bosses_won": int(nf.gvals[G.BOSSES_WON]),
                        "boss_encounter": boss1_name,
                        "second_boss_encounter": boss2_name,
                        "death_room": death_room,
                        "death_enemies": death_enemies,
                        "death_dominion": death_dominion,
                        "death_act_dominion": death_act_dominion,
                        "decs": ep["decs"],
                        "combat_decs": ep["combat_decs"],
                        "elapsed_s": round(time.perf_counter() - ep["t0"], 2),
                        "fights": ep["fights"],
                        "pots_by_room": ep["pots_by_room"],
                        "pots_total": sum(ep["pots_by_room"].values()),
                        "self_dmg_plays": ep["self_dmg_plays"],
                        "hp_vuln_opp": ep["hp_vuln_opp"],
                        "hp_vuln_err": ep["hp_vuln_err"],
                        "hp_et_opp": ep["hp_et_opp"],
                        "hp_et_err": ep["hp_et_err"],
                        "hp_ent_sum": ep["hp_ent_sum"],
                        "hp_ent_n": ep["hp_ent_n"],
                        "all_vuln_opp": ep["all_vuln_opp"],
                        "all_vuln_err": ep["all_vuln_err"],
                        "all_et_opp": ep["all_et_opp"],
                        "all_et_err": ep["all_et_err"],
                        "all_ent_sum": ep["all_ent_sum"],
                        "all_ent_n": ep["all_ent_n"],
                        "macro_digest": hashlib.sha256("|".join(ep["macro_trace"]).encode()).hexdigest()[:16],
                    }
                    results.append(rec)
                    if progress_file:
                        with open(progress_file, "a", encoding="utf-8") as pf:
                            pf.write(
                                json.dumps(
                                    {
                                        "w": worker_id,
                                        "seed": rec["seed"],
                                        "won": won,
                                        "aborted": aborted,
                                        "act": act_idx,
                                        "floor": fl,
                                        "decs": ep["decs"],
                                        "doms": ep["act_dominions"],
                                        "death": f"{death_room}:{death_enemies}" if not won else "WIN",
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                    try:
                        s_next = next(seed_iter)
                        next_active.append(open_ep(ep["host"], s_next))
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
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="SpireNet v2.2 Dread-mode CPU evaluator.")
    p.add_argument("--base", required=True)
    p.add_argument(
        "--advisor",
        required=True,
    )
    p.add_argument(
        "--host",
        required=True,
    )
    p.add_argument("--character", default="IRONCLAD")
    p.add_argument(
        "--weights",
        required=True,
    )
    p.add_argument(
        "--seeds-file",
        required=True,
    )
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--max-seeds", type=int, default=100)
    p.add_argument("--out-prefix", required=True)
    p.add_argument("--label", default="v22_ironclad_v97070_dread")
    p.add_argument("--standard", action="store_true", help="Run Standard A10 instead of Dread A10.")
    p.add_argument("--baseline-pairs", action="append", default=[])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--envs-per-worker", type=int, default=4)
    p.add_argument("--no-bf16", action="store_true")
    args = p.parse_args()

    dread_mode = not args.standard
    seeds, panel_meta = load_seed_panel(args.seeds_file, offset=args.offset, limit=args.max_seeds)
    weights_path = Path(args.weights).resolve()
    weight_meta = {
        "path": str(weights_path),
        "filename": weights_path.name,
        "sha256": _sha256_file(weights_path),
    }

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    prog_path = out_prefix.parent / f"{out_prefix.name}_progress.jsonl"
    if prog_path.exists():
        prog_path.unlink()

    n_workers = min(args.workers, len(seeds))
    chunks = [seeds[i::n_workers] for i in range(n_workers)]
    mode_str = "dread" if dread_mode else "standard"
    print(
        f"[START] label={args.label} role={args.character} mode={mode_str} "
        f"n_seeds={len(seeds)} workers={n_workers} envs/w={args.envs_per_worker} "
        f"bf16={not args.no_bf16} panel_sha={panel_meta['selected_sha256'][:12]} "
        f"weights_sha={weight_meta['sha256'][:12]}",
        flush=True,
    )

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    tasks = [
        (
            wi,
            args.base,
            args.advisor,
            args.host,
            str(weights_path),
            args.character,
            chunks[wi],
            args.envs_per_worker,
            not args.no_bf16,
            dread_mode,
            str(prog_path),
        )
        for wi in range(n_workers)
    ]

    all_rows: list[dict[str, Any]] = []
    with ctx.Pool(processes=n_workers) as pool:
        async_res = pool.map_async(_eval_worker, tasks)
        last_seen = 0
        while not async_res.ready():
            time.sleep(5.0)
            if prog_path.exists():
                lines = [l for l in prog_path.read_text(encoding="utf-8").splitlines() if l.strip()]
                done_n = len(lines)
                if done_n > last_seen:
                    elapsed = time.perf_counter() - t0
                    wins_so_far = sum(1 for l in lines if json.loads(l).get("won"))
                    decs_so_far = sum(int(json.loads(l).get("decs", 0)) for l in lines)
                    rate_g = done_n / max(elapsed, 1e-6)
                    eta_s = (len(seeds) - done_n) / max(rate_g, 1e-6)
                    mem_gb = 0.0
                    try:
                        cg = Path("/sys/fs/cgroup/memory.current")
                        if cg.exists():
                            mem_gb = int(cg.read_text().strip()) / (1024**3)
                    except Exception:
                        pass
                    print(
                        f"  [PROG] {done_n}/{len(seeds)} done | wins={wins_so_far} ({100.0*wins_so_far/done_n:.1f}%) "
                        f"| elapsed={elapsed:.1f}s | {decs_so_far/max(elapsed,1e-6):.1f} dec/s "
                        f"| {rate_g*60:.1f} games/min | ETA={eta_s:.0f}s | cgroup_mem={mem_gb:.1f}GiB",
                        flush=True,
                    )
                    last_seen = done_n
        worker_outputs = async_res.get()
        for part in worker_outputs:
            all_rows.extend(part)

    wall_s = time.perf_counter() - t0
    order = {s: idx for idx, s in enumerate(seeds)}
    all_rows.sort(key=lambda r: order.get(r["seed"], 10**9))

    # Atomic write JSONL and Summary JSON
    pairs_path = Path(f"{out_prefix}_pairs.jsonl")
    pairs_tmp = Path(f"{out_prefix}_pairs.jsonl.tmp")
    pairs_tmp.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n",
        encoding="utf-8",
    )
    os.replace(pairs_tmp, pairs_path)

    summary = summarize_pairs(
        all_rows,
        label=args.label,
        role=args.character,
        mode=mode_str,
        wall_s=wall_s,
        baseline_pairs=args.baseline_pairs,
        panel_meta=panel_meta,
        weight_meta=weight_meta,
    )
    summary["pairs_jsonl_sha256"] = _sha256_file(pairs_path)

    sum_path = Path(f"{out_prefix}_summary.json")
    sum_tmp = Path(f"{out_prefix}_summary.json.tmp")
    sum_tmp.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(sum_tmp, sum_path)

    print(
        f"[DONE] {summary['wins']}/{summary['n_games']} ({100.0*summary['win_rate']:.2f}%, "
        f"CI {summary['wilson_ci95']}) aborts={summary['aborts']} "
        f"wall={summary['wall_s']}s dec/s={summary['dec_per_s']} "
        f"mean_floor={summary['progression']['mean_floor']} "
        f"loss_by_act={summary['loss_by_act']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
