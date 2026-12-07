"""Zero-credit multi-process AMX-BF16 CPU paired evaluator for Route B gates (pretest200 / blind1000).

Uses 12 workers x 6 batched envs = 72 hosts on a free 20-core Xeon Max 9462 node (~4.6 min per 200 games, 0 credits).
Records:
  - Win rate + Wilson 95% CI, paired 2x2 + 95% CI vs baseline (if --baseline-pairs provided)
  - Fight-level HP loss stratified by fight-entry P(Win) (<0.75, 0.75-0.90, >=0.90)
  - Potions used per run (broken down by Monster / Elite / Boss)
  - High-P (>=0.90) verifiable tactical blunders: pure-attack-before-vulnerable & avoidable END_TURN
  - High-P (>=0.90) normalized policy entropy
  - Self-damage card usage rate per run (COMBUST / BLOODLETTING / OFFERING / HEMORRHAGE / BRUTALITY / RUPTURE)
  - Macro action prefix digest (for out-of-combat drift check against baseline)
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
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


def wilson_ci(wins: int, n: int, z: float = 1.959964) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = wins / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2.0 * n)) / den
    rad = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return [round(max(0.0, cen - rad), 4), round(min(1.0, cen + rad), 4)]


def paired_diff_ci(only_new: int, only_base: int, n: int, z: float = 1.959964) -> dict[str, Any]:
    diff = (only_new - only_base) / max(1, n)
    p10 = only_new / max(1, n)
    p01 = only_base / max(1, n)
    var = max(0.0, (p10 + p01 - (p10 - p01) ** 2) / max(1, n))
    se = math.sqrt(var)
    return {
        "diff_pp": round(100.0 * diff, 2),
        "se_pp": round(100.0 * se, 2),
        "ci95_pp": [round(100.0 * (diff - z * se), 2), round(100.0 * (diff + z * se), 2)],
    }


def _eval_worker(args_tuple):
    (worker_id, base_s, source_s, weights_s, weights_key, seeds_chunk, envs_per_worker, use_bf16, anchor_weights_s) = args_tuple
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    base, source = Path(base_s), Path(source_s)
    os.chdir(source / "py")
    if str(source / "py") not in sys.path:
        sys.path.insert(0, str(source / "py"))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    from spire.actor import EpisodeJob, parse_lineup
    from spire.cycle import CycleBan
    from spire.evalpanel import load_policy_net
    from spire.host import HostConfig, HostProcess
    from spire.removal import load_rule
    from spire.schema import (
        ActionCol, CardCol, CreatureCol, G, IntentCol, ItemZone, Kind,
        PotionCol, PowerCol, Result, SeatCol, Table, Verb, Zone,
    )

    vocab_path = source / "host/out/bin/SpireHost/release/vocab/vocab.json"
    catalog_path = source / "host/out/bin/SpireHost/release/vocab/catalog.json"
    net, tok, version, extra = load_policy_net(
        Path(weights_s), device="cpu", weights=weights_key, vocab_path=vocab_path, catalog_path=catalog_path
    )
    ratings = source / "py/configs/removal-ratings.json"
    tok.config = replace(tok.config, commit_select=True, removal_rule=True, removal_ratings=str(ratings), rules_mode="free")
    net.rules_mode = "free"
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    anchor_net = None
    if anchor_weights_s:
        anchor_net, _, _, _ = load_policy_net(
            Path(anchor_weights_s), device="cpu", weights="ema", vocab_path=vocab_path, catalog_path=catalog_path
        )
        anchor_net.rules_mode = "free"
        anchor_net.eval()
        for p in anchor_net.parameters():
            p.requires_grad_(False)
    rem_rule = load_rule(tok.vocab, ratings)
    chars = parse_lineup("IRONCLAD", tok.vocab)
    manifest = json.loads((source / "models/manifest.json").read_text(encoding="utf-8"))
    reset_flags = int(next(m for m in manifest["models"] if m["character"] == "IRONCLAD")["reset_flags"])
    profile = base / "original/veteran-profile.json"

    # Build card sets from fair-localization-eng.json for verifiable tactical diagnostics
    loc = {}
    for cand_loc in (
        source / "host/game/fair-localization-eng.json",
        base / "game/fair-localization-eng.json",
        base / "original/spirenet-2.1/host/game/fair-localization-eng.json",
    ):
        if cand_loc.exists():
            loc = json.loads(cand_loc.read_text(encoding="utf-8"))
            break
    cards_loc = loc.get("tables", {}).get("cards", {})
    vuln_cids, pure_dmg_cids, self_dmg_cids = set(), set(), set()
    vuln_pid = tok.vocab.id("power", "VULNERABLE_POWER") if "VULNERABLE_POWER" in tok.vocab["power"].entries else -1
    self_dmg_names = {
        "BLOODLETTING", "BLOOD_WALL", "BREAKTHROUGH", "BRUTALITY",
        "COMBUST", "CRIMSON_MANTLE", "HEMOKINESIS", "INFERNO", "OFFERING", "RUPTURE",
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
        if (
            "damage" in desc
            and not any(k in desc for k in ("draw", "energy", "cost", "next", "vulnerable", "strength", "weak", "block", "exhaust", "discard", "retain", "fatal"))
        ):
            pure_dmg_cids.add(cid)

    room_entries = tok.vocab["enum:RoomType"].entries

    def room_cat(rt: int) -> str:
        name = room_entries[rt] if 0 <= rt < len(room_entries) else "Other"
        if "Boss" in name:
            return "Boss"
        if "Elite" in name:
            return "Elite"
        if "Monster" in name:
            return "Monster"
        return "Other"

    def make_cycle() -> CycleBan:
        return CycleBan(
            tok.vocab,
            commit_select=True,
            removal=rem_rule,
            mode="free",
            mask_dominated_potion_discard=tok.config.mask_dominated_potion_discard,
            mask_reward_relic_before_card=tok.config.mask_reward_relic_before_card,
        )

    def incoming_damage(frame) -> int:
        intents = frame.table(Table.INTENTS)
        if len(intents) == 0:
            return 0
        dmg = 0
        for row in intents:
            d = int(row[IntentCol.DMG_SEAT0])
            h = max(1, int(row[IntentCol.HITS]))
            if d > 0:
                dmg += d * h
        return dmg

    env = dict(
        os.environ,
        SPIREHOST_GAME_DIR=str(source / "host/game"),
        DOTNET_ROOT=str(base / "dotnet"),
        STS2_NOSL_VETERAN_PROFILE=str(profile),
        LC_ALL="C.UTF-8",
        DOTNET_PROCESSOR_COUNT="1",
        DOTNET_EnableCrashReport="0",
    )
    env.pop("STS2_NOSL_EXPORT_PROFILE", None)
    host_cfg = HostConfig(
        command=(str(base / "dotnet/dotnet"), str(source / "host/out/bin/SpireHost/release/SpireHost.dll"), "--serve"),
        cwd=str(source / "py"),
        env=env,
        transport="stdio",
        log_path=os.devnull,
        expected_hashes=(tok.vocab.hash, int(extra["catalog_hash"])),
        max_restarts=1,
        start_timeout=120,
        reset_timeout=90,
        step_timeout=90,
    )

    n_slots = min(envs_per_worker, len(seeds_chunk))
    hosts = [HostProcess(host_cfg) for _ in range(n_slots)]
    seed_iter = iter(seeds_chunk)
    results: list[dict[str, Any]] = []

    def open_ep(h: HostProcess, seed: str) -> dict[str, Any]:
        rc = EpisodeJob(chars, "IRONCLAD", 10, seed).reset_cmd(reset_flags, max_decisions=20_000)
        fr = h.reset_with(rc)
        return {
            "host": h,
            "seed": seed,
            "frame": fr,
            "prev": fr,
            "cyc": make_cycle(),
            "decs": 0,
            "combat_decs": 0,
            "in_fight": False,
            "fight_key": (-1, -1),
            "fight_start_hp": 0,
            "fight_pwin": 0.0,
            "fight_anchor_pwin": 0.0,
            "fight_room": "Monster",
            "fights": [],
            "pots_by_room": {"Monster": 0, "Elite": 0, "Boss": 0, "Other": 0},
            "self_dmg_plays": 0,
            "hp_vuln_opp": 0,
            "hp_vuln_err": 0,
            "hp_et_opp": 0,
            "hp_et_err": 0,
            "hp_ent_sum": 0.0,
            "hp_ent_n": 0,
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
            samps = []
            for ep in active:
                smp = tok.encode(ep["frame"])
                ep["cyc"].observe(ep["frame"], smp)
                samps.append(smp)
            batch = tok.collate(samps)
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
                in_combat_flag = int(fr.gvals[G.IN_COMBAT]) != 0
                is_combat_play = int(fr.gvals[G.KIND]) == int(Kind.COMBAT) and in_combat_flag
                fight_key = (int(fr.gvals[G.TOTAL_FLOOR]), int(fr.gvals[G.COMBATS_WON]))
                seats = fr.table(Table.SEATS)
                cur_hp = int(seats[0, SeatCol.HP]) if len(seats) else 0
                player_cr = int(seats[0, SeatCol.CREATURE_ROW]) if len(seats) else 0
                rc = room_cat(int(fr.gvals[G.ROOM_TYPE]))

                # Track fight entry / exit using G.IN_COMBAT + (TOTAL_FLOOR, COMBATS_WON)
                # (immune to mid-fight CARD_SELECT subscreens AND separates A10 double boss cleanly)
                if ep["in_fight"] and ((not in_combat_flag) or (fight_key != ep["fight_key"])):
                    ep["in_fight"] = False
                    ep["fights"].append({
                        "pwin": round(ep["fight_pwin"], 4),
                        "anchor_pwin": round(ep["fight_anchor_pwin"], 4),
                        "hp_loss": max(0, ep["fight_start_hp"] - cur_hp),
                        "hp_delta": ep["fight_start_hp"] - cur_hp,
                        "room": ep["fight_room"],
                        "survived": True,
                    })
                if in_combat_flag and not ep["in_fight"]:
                    ep["in_fight"] = True
                    ep["fight_key"] = fight_key
                    ep["fight_start_hp"] = cur_hp
                    ep["fight_pwin"] = pw
                    if anchor_net is not None:
                        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
                            a_out = anchor_net(tok.collate([samps[i]]))
                        ep["fight_anchor_pwin"] = float(torch.sigmoid(a_out["pwin_logit"].float()).item())
                    else:
                        ep["fight_anchor_pwin"] = pw
                    ep["fight_room"] = rc

                # Record action telemetry
                ar = fr.actions[act]
                verb = int(ar[ActionCol.VERB])
                if verb == int(Verb.USE_POTION):
                    ep["pots_by_room"][rc] = ep["pots_by_room"].get(rc, 0) + 1

                if is_combat_play:
                    ep["combat_decs"] += 1
                    cards = fr.table(Table.CARDS)
                    # Self-damage card check
                    if verb == int(Verb.PLAY_CARD) and int(ar[ActionCol.SRC_TABLE]) == int(Table.CARDS):
                        sr = int(ar[ActionCol.SRC_ROW])
                        if 0 <= sr < len(cards) and int(cards[sr, CardCol.CARD_ID]) in self_dmg_cids:
                            ep["self_dmg_plays"] += 1

                    if pw >= 0.90:
                        # Normalized policy entropy
                        valid_l = row_l[np.isfinite(row_l)]
                        if len(valid_l) > 1:
                            ex = np.exp(valid_l - valid_l.max())
                            pr = ex / ex.sum()
                            ent = float(-(pr * np.log(np.clip(pr, 1e-12, 1.0))).sum() / math.log(len(valid_l)))
                            ep["hp_ent_sum"] += ent
                            ep["hp_ent_n"] += 1

                        # Check verifiable blunders at >= 0.90
                        # 1) Pure attack before vulnerable (both playable right now while an enemy lacks VULNERABLE_POWER)
                        has_vuln_act = False
                        has_pure_dmg_act = False
                        chosen_pure_dmg = False
                        has_non_end_act = False
                        for a_i in range(fr.n_actions):
                            a_row = fr.actions[a_i]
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
                                r_idx for r_idx in range(len(creatures))
                                if r_idx != player_cr and int(creatures[r_idx, CreatureCol.HP]) > 0
                            ]
                            if any(er not in vuln_owners for er in enemy_rows):
                                ep["hp_vuln_opp"] += 1
                                if chosen_pure_dmg:
                                    tgt_r = int(ar[ActionCol.TGT_ROW])
                                    if tgt_r < 0 or tgt_r not in vuln_owners:
                                        ep["hp_vuln_err"] += 1

                        # 2) Avoidable END_TURN while facing unblocked incoming damage & playable cards exist
                        creatures = fr.table(Table.CREATURES)
                        player_blk = int(creatures[player_cr, CreatureCol.BLOCK]) if 0 <= player_cr < len(creatures) else 0
                        inc_dmg = incoming_damage(fr)
                        if has_non_end_act and inc_dmg > player_blk:
                            ep["hp_et_opp"] += 1
                            if verb == int(Verb.END_TURN):
                                ep["hp_et_err"] += 1
                elif not in_combat_flag:
                    if len(ep["macro_trace"]) < 25:
                        ep["macro_trace"].append(f"{int(fr.gvals[G.TOTAL_FLOOR])}:{int(fr.gvals[G.KIND])}:{act}")

                ep["cyc"].record(fr, act)
                ep["decs"] += 1
                nf = ep["host"].step(act)
                if nf.elided:
                    nf.resolve_elided(ep["prev"])
                ep["prev"] = nf
                ep["frame"] = nf

                if nf.is_terminal:
                    won = bool(nf.result == Result.WIN)
                    if ep["in_fight"]:
                        seats_end = nf.table(Table.SEATS)
                        hp_end = int(seats_end[0, SeatCol.HP]) if len(seats_end) else 0
                        ep["fights"].append({
                            "pwin": round(ep["fight_pwin"], 4),
                            "anchor_pwin": round(ep["fight_anchor_pwin"], 4),
                            "hp_loss": max(0, ep["fight_start_hp"] - hp_end),
                            "hp_delta": ep["fight_start_hp"] - hp_end,
                            "room": ep["fight_room"],
                            "survived": won,
                        })
                    results.append({
                        "seed": ep["seed"],
                        "won": won,
                        "floor": int(nf.gvals[G.TOTAL_FLOOR]),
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
                        "macro_digest": hashlib.sha256(",".join(ep["macro_trace"]).encode()).hexdigest()[:16],
                    })
                    if worker_id == 0 and (len(results) % 5 == 0 or len(results) == len(seeds_chunk)):
                        print(f"  [worker0 progress] {len(results)}/{len(seeds_chunk)} seeds done (last={ep['seed']} won={won} fl={int(nf.gvals[G.TOTAL_FLOOR])})", flush=True)
                    try:
                        ns = next(seed_iter)
                        next_active.append(open_ep(ep["host"], ns))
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


def summarize_results(label: str, rows: list[dict[str, Any]], wall_s: float, baseline_pairs: Path | None) -> dict[str, Any]:
    n = len(rows)
    wins = sum(1 for r in rows if r["won"])
    tot_decs = sum(r["decs"] for r in rows)

    buckets = {"<0.75": [], "0.75-0.90": [], ">=0.90": [], "all": []}
    a_buckets = {"<0.75": [], "0.75-0.90": [], ">=0.90": [], "all": []}
    for r in rows:
        for f in r["fights"]:
            if not f["survived"]:
                continue
            hl = f["hp_loss"]
            buckets["all"].append(hl)
            a_buckets["all"].append(hl)
            p = f["pwin"]
            if p < 0.75:
                buckets["<0.75"].append(hl)
            elif p < 0.90:
                buckets["0.75-0.90"].append(hl)
            else:
                buckets[">=0.90"].append(hl)
            ap = f.get("anchor_pwin", p)
            if ap < 0.75:
                a_buckets["<0.75"].append(hl)
            elif ap < 0.90:
                a_buckets["0.75-0.90"].append(hl)
            else:
                a_buckets[">=0.90"].append(hl)

    fight_hp = {k: {"n": len(v), "mean_hp_loss": round(float(np.mean(v)), 3) if v else 0.0} for k, v in buckets.items()}
    anchor_fight_hp = {k: {"n": len(v), "mean_hp_loss": round(float(np.mean(v)), 3) if v else 0.0} for k, v in a_buckets.items()}
    pots_room = {rm: round(float(np.mean([r["pots_by_room"].get(rm, 0) for r in rows])), 3) for rm in ("Monster", "Elite", "Boss")}
    v_opp = sum(r["hp_vuln_opp"] for r in rows)
    v_err = sum(r["hp_vuln_err"] for r in rows)
    e_opp = sum(r["hp_et_opp"] for r in rows)
    e_err = sum(r["hp_et_err"] for r in rows)
    ent_n = sum(r["hp_ent_n"] for r in rows)
    ent_s = sum(r["hp_ent_sum"] for r in rows)

    out: dict[str, Any] = {
        "label": label,
        "n_games": n,
        "wins": wins,
        "win_rate": round(wins / max(1, n), 4),
        "wilson_ci95": wilson_ci(wins, n),
        "mean_floor": round(float(np.mean([r["floor"] for r in rows])), 2),
        "mean_decs": round(tot_decs / max(1, n), 1),
        "wall_s": round(wall_s, 1),
        "dec_per_s": round(tot_decs / max(wall_s, 1e-6), 1),
        "survived_fight_hp_loss": fight_hp,
        "survived_fight_hp_loss_anchor_pwin": anchor_fight_hp,
        "mean_pots_total": round(float(np.mean([r["pots_total"] for r in rows])), 3),
        "mean_pots_by_room": pots_room,
        "mean_self_dmg_plays": round(float(np.mean([r["self_dmg_plays"] for r in rows])), 3),
        "highp_vuln_blunder": {"err": v_err, "opp": v_opp, "rate": round(v_err / max(1, v_opp), 4)},
        "highp_avoidable_endturn": {"err": e_err, "opp": e_opp, "rate": round(e_err / max(1, e_opp), 4)},
        "highp_norm_entropy": round(ent_s / max(1, ent_n), 4),
    }

    if baseline_pairs is not None and baseline_pairs.exists():
        b_map = {}
        for line in baseline_pairs.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                b_map[rec["seed"]] = rec
        both_w = only_new = only_base = both_l = macro_same = 0
        for r in rows:
            b = b_map.get(r["seed"])
            if b is None:
                continue
            if r["won"] and b["won"]:
                both_w += 1
            elif r["won"] and not b["won"]:
                only_new += 1
            elif (not r["won"]) and b["won"]:
                only_base += 1
            else:
                both_l += 1
            if r["macro_digest"] == b["macro_digest"]:
                macro_same += 1
        n_pair = both_w + only_new + only_base + both_l
        out["paired_vs_baseline"] = {
            "n_pairs": n_pair,
            "both_win": both_w,
            "only_new": only_new,
            "only_base": only_base,
            "both_loss": both_l,
            **paired_diff_ci(only_new, only_base, n_pair),
            "macro_prefix_exact_rate": round(macro_same / max(1, n_pair), 4),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--weights-key", choices=("ema", "online"), default="ema")
    ap.add_argument("--seeds-file", type=Path, required=True)
    ap.add_argument("--out-prefix", type=Path, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--envs-per-worker", type=int, default=6)
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--baseline-pairs", type=Path, default=None)
    ap.add_argument("--anchor-weights", type=Path, default=None)
    args = ap.parse_args()

    seeds = [l.strip() for l in args.seeds_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    source = args.base / "fixed-hosts-1204/spirenet-five"
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)

    # Split seeds evenly across workers
    n_w = min(args.workers, len(seeds))
    chunks = [seeds[i::n_w] for i in range(n_w)]
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    tasks = [
        (i, str(args.base), str(source), str(args.weights), args.weights_key, chunks[i], args.envs_per_worker, not args.no_bf16, str(args.anchor_weights) if args.anchor_weights else "")
        for i in range(n_w)
    ]
    with ctx.Pool(n_w) as pool:
        parts = pool.map(_eval_worker, tasks)
    wall = time.perf_counter() - t0
    rows = [r for part in parts for r in part]
    # Restore canonical seed order
    order = {s: idx for idx, s in enumerate(seeds)}
    rows.sort(key=lambda r: order[r["seed"]])

    pairs_path = Path(str(args.out_prefix) + "_pairs.jsonl")
    summary_path = Path(str(args.out_prefix) + "_summary.json")
    with pairs_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summ = summarize_results(args.label, rows, wall, args.baseline_pairs)
    summary_path.write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print("EVAL SUMMARY:", json.dumps(summ, indent=2), flush=True)


if __name__ == "__main__":
    main()
