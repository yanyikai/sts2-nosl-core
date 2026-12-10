#!/usr/bin/env python3
"""P03 & P04: Dual-layer non-combat raw 32-table frame + float32 final activation collector,
dynamic 8L/12L streaming cross-layer covariance accumulator, and hook/precision empirical auditor.

Supports:
  --mode pilot200 : 34 seeds/char x 6 chars = 204 runs (from wb_train tail [1666:1700], disjoint from tier2k!)
                    + full empirical audit of old out_norm hook error & float16 vs float32 act_score error.
  --mode tier2k   : 300 wb_train_tier2k + 60 wb_val_tier2k = 360 runs/char x 6 chars = 2,160 runs.
  --mode tier10k  : 1,700 wb_train + 300 wb_val = 2,000 runs/char x 6 chars = 12,000 runs.
  --mode tier12k  : 1,700 wb_train + 300 wb_val = 2,000 runs/char x 6 chars = 12,000 runs
                    (supports --macro-and-floor-h0-only and multi-node --distributed-shards).

Zero intrusion on SpireLens mod/server files; runs strictly in float32 deterministic eval mode.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from collections import defaultdict
from pathlib import Path
import resource
import socket
import stat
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
    if len(args_tuple) >= 12:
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
            macro_and_floor_h0_only,
        ) = args_tuple[:12]
    else:
        (
            worker_id,
            base_str,
            adv_str,
            host_str,
            weights_str,
            role,
            job_items,
            envs_per_worker,
            threads_per_worker,
            run_hook_audit,
            max_fork_cands_per_worker,
        ) = args_tuple
        macro_and_floor_h0_only = False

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
    v22_spire = f"{base_str}/v22-eval-20261205/spirenet-v2.2/py/spire"
    if os.path.isdir(v22_spire) and v22_spire not in spire.__path__:
        spire.__path__.append(v22_spire)

    import infer
    from spire.actor import EpisodeJob, parse_lineup
    from spire.cycle import CycleBan
    from spire.history import PublicHistory
    from spire.host import HostConfig, HostProcess
    from spire.proto import fnv1a32, parse_frame
    import spire.schema as _sp_schema
    from spire.schema import (
        DATA_OFFSET,
        DIR_STRIDE,
        ActionCol,
        CardCol,
        CreatureCol,
        G,
        H,
        IntentCol,
        ItemZone,
        Kind,
        MapEdgeCol,
        MapNodeCol,
        MapNodeFlag,
        N_COLS,
        N_TABLES,
        PotionCol,
        PowerCol,
        PubMapNodeOddsCol,
        RelicCol,
        Result,
        RouteCol,
        SeatCol,
        Table,
        Verb,
        WORD,
        Zone,
    )
    PubRunCol = getattr(_sp_schema, "PubRunCol", None)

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

    macro_arrival_kinds = {
        int(Kind.MAP),
        int(Kind.CARD_REWARD),
        int(Kind.SHOP),
        int(Kind.REST),
        int(Kind.EVENT),
    }
    has_map_pt_vocab = "enum:MapPointType" in m.vocab
    last_elite_col = int(PubRunCol.LAST_ELITE_ENCOUNTER) if (PubRunCol is not None and hasattr(PubRunCol, "LAST_ELITE_ENCOUNTER")) else 11

    def compute_map_dag_8(fr: Any) -> dict[str, Any]:
        mnodes = fr.table(Table.MAP_NODES)
        medges = fr.table(Table.MAP_EDGES)
        n_nodes = len(mnodes)
        if n_nodes == 0:
            rem = max(0, 15 - int(fr.gvals[G.ACT_FLOOR]))
            return {
                "e_elites": round(rem * 0.16, 2),
                "e_rests": round(rem * 0.16, 2),
                "e_shops": round(rem * 0.10, 2),
                "e_combats": round(rem * 0.48, 2),
                "forced_elites": 0,
                "dist_rest": 4,
                "dist_shop": 4,
                "unk_monster": 0.25,
            }
        adj: list[list[int]] = [[] for _ in range(n_nodes)]
        for row in medges:
            u, v = int(row[MapEdgeCol.FROM_NODE_ROW]), int(row[MapEdgeCol.TO_NODE_ROW])
            if 0 <= u < n_nodes and 0 <= v < n_nodes:
                adj[u].append(v)
        nt = [
            m.vocab.name("enum:MapPointType", int(mnodes[idx_n, MapNodeCol.POINT_TYPE])).upper() if has_map_pt_vocab else ""
            for idx_n in range(n_nodes)
        ]
        nr = [int(mnodes[idx_n, MapNodeCol.ROW]) for idx_n in range(n_nodes)]
        nc = [int(mnodes[idx_n, MapNodeCol.COL]) for idx_n in range(n_nodes)]
        nf_flags = [int(mnodes[idx_n, MapNodeCol.FLAGS]) for idx_n in range(n_nodes)]
        unk_mon, unk_shop = 0.25, 0.08
        try:
            pr = fr.pub_run
            if pr is not None and len(pr) > 0 and pr.shape[1] >= 12:
                unk_mon = max(0.0, min(1.0, int(pr[0, 7]) / 10000.0))
                unk_shop = max(0.0, min(1.0, int(pr[0, 10]) / 10000.0))
        except Exception:
            pass

        def _cat_pt(pt: str) -> str:
            if "ELITE" in pt:
                return "ELITE"
            if "REST" in pt:
                return "REST"
            if "SHOP" in pt or "MERCHANT" in pt:
                return "SHOP"
            if "UNKNOWN" in pt or "EVENT" in pt:
                return "UNKNOWN"
            if "MONSTER" in pt:
                return "MONSTER"
            return ""

        order = sorted(range(n_nodes), key=lambda idx_n: (nr[idx_n], nc[idx_n]), reverse=True)
        keys = ("ELITE", "REST", "SHOP", "MONSTER", "UNKNOWN")
        avg_c = [{k: 0.0 for k in keys} for _ in range(n_nodes)]
        min_el = [0] * n_nodes
        d_rest = [99] * n_nodes
        d_shop = [99] * n_nodes
        bmask = int(MapNodeFlag.BOSS) | int(MapNodeFlag.SECOND_BOSS)
        sbmask = int(MapNodeFlag.SECOND_BOSS)
        for u in order:
            is_b = bool(nf_flags[u] & bmask) or ("BOSS" in nt[u])
            kids = [v for v in adj[u] if not (nf_flags[v] & sbmask)]
            cs = "" if is_b else _cat_pt(nt[u])
            if is_b or not kids:
                for k in keys:
                    avg_c[u][k] = 1.0 if cs == k else 0.0
                min_el[u] = 1 if cs == "ELITE" else 0
                d_rest[u] = 0 if cs == "REST" else 99
                d_shop[u] = 0 if cs == "SHOP" else 99
            else:
                for k in keys:
                    avg_c[u][k] = (1.0 if cs == k else 0.0) + float(np.mean([avg_c[v][k] for v in kids]))
                min_el[u] = (1 if cs == "ELITE" else 0) + min(min_el[v] for v in kids)
                d_rest[u] = 0 if cs == "REST" else min(99, 1 + min(d_rest[v] for v in kids))
                d_shop[u] = 0 if cs == "SHOP" else min(99, 1 + min(d_shop[v] for v in kids))
        cur_r, cur_c = int(fr.gvals[G.CUR_ROW]), int(fr.gvals[G.CUR_COL])
        cur_u = next((idx_n for idx_n in range(n_nodes) if nr[idx_n] == cur_r and nc[idx_n] == cur_c), -1)
        starts = adj[cur_u] if (cur_u >= 0 and adj[cur_u]) else [idx_n for idx_n in range(n_nodes) if nr[idx_n] == 0]
        if not starts:
            starts = [0]
        return {
            "e_elites": round(float(np.mean([avg_c[s]["ELITE"] for s in starts])), 2),
            "e_rests": round(float(np.mean([avg_c[s]["REST"] for s in starts])), 2),
            "e_shops": round(float(np.mean([avg_c[s]["SHOP"] + avg_c[s]["UNKNOWN"] * unk_shop for s in starts])), 2),
            "e_combats": round(float(np.mean([avg_c[s]["MONSTER"] + avg_c[s]["UNKNOWN"] * unk_mon for s in starts])), 2),
            "forced_elites": int(min(min_el[s] for s in starts)),
            "dist_rest": int(min(15, min(d_rest[s] for s in starts))),
            "dist_shop": int(min(15, min(d_shop[s] for s in starts))),
            "unk_monster": round(unk_mon, 3),
        }

    def extract_public_snapshot(
        fr: Any,
        deck_cache: list[list[Any]],
        compact_cache: list[list[int]],
    ) -> tuple[dict[str, Any], list[list[Any]], list[list[int]], list[int]]:
        gv = fr.gvals
        seat = fr.table(Table.SEATS)
        hp_v = int(seat[0, SeatCol.HP]) if len(seat) else 80
        max_hp_v = int(seat[0, SeatCol.MAX_HP]) if len(seat) else 80
        gold_v = int(seat[0, SeatCol.GOLD]) if len(seat) else 0
        pot_slots_v = int(seat[0, SeatCol.POTION_SLOTS]) if len(seat) else 2
        max_energy_v = max(1, int(seat[0, SeatCol.MAX_ENERGY])) if len(seat) else 3
        act_nm = m.vocab.name("act", int(gv[G.ACT_ID]))
        boss_nm = m.vocab.name("encounter", int(gv[G.BOSS_ENCOUNTER])) if int(gv[G.BOSS_ENCOUNTER]) > 1 else ""
        boss2_nm = m.vocab.name("encounter", int(gv[G.SECOND_BOSS_ENCOUNTER])) if int(gv[G.SECOND_BOSS_ENCOUNTER]) > 1 else ""

        last_elite = ""
        pr = fr.pub_run
        if pr is not None and len(pr) > 0 and pr.shape[1] > last_elite_col:
            el_id = int(pr[0, last_elite_col])
            if el_id > 1:
                last_elite = m.vocab.name("encounter", el_id)

        z_deck = int(Zone.DECK)
        agg: dict[tuple[str, int, str], int] = defaultdict(int)
        c_agg: dict[tuple[int, int], int] = defaultdict(int)
        for row in fr.table(Table.CARDS):
            if int(row[CardCol.ZONE]) == z_deck and int(row[CardCol.SEAT]) == 0 and int(row[CardCol.COUNT]) > 0:
                cid = int(row[CardCol.CARD_ID])
                cname = m.vocab.name("card", cid)
                upg = int(row[CardCol.UPGRADE_LEVEL])
                eid = int(row[CardCol.ENCHANT_ID])
                ename = m.vocab.name("enchantment", eid) if eid > 1 else ""
                cnt = int(row[CardCol.COUNT])
                agg[(cname, upg, ename)] += cnt
                c_agg[(cid, upg)] += cnt
        deck = [[c, u, e, n] for (c, u, e), n in sorted(agg.items())]
        compact_deck = [[cid, upg, n] for (cid, upg), n in sorted(c_agg.items())]
        if not deck and deck_cache:
            deck = [list(x) for x in deck_cache]
            compact_deck = [list(x) for x in compact_cache]

        relics_pairs: list[list[Any]] = []
        relic_ids_out: list[int] = []
        for r in fr.table(Table.RELICS):
            if int(r[RelicCol.ZONE]) == int(ItemZone.OWNED) and int(r[RelicCol.SEAT]) == 0:
                rid = int(r[RelicCol.RELIC_ID])
                relic_ids_out.append(rid)
                relics_pairs.append([m.vocab.name("relic", rid), int(r[RelicCol.COUNTER])])
        relics_pairs.sort(key=lambda x: x[0])
        relic_ids_out.sort()

        potions_out = sorted(
            m.vocab.name("potion", int(r[PotionCol.POTION_ID]))
            for r in fr.table(Table.POTIONS)
            if int(r[PotionCol.ZONE]) == int(ItemZone.OWNED) and int(r[PotionCol.SEAT]) == 0
        )
        snap = {
            "character": role,
            "ascension": int(gv[G.ASCENSION]),
            "act_name": act_nm,
            "act_index": int(gv[G.ACT_INDEX]),
            "act_floor": int(gv[G.ACT_FLOOR]),
            "total_floor": int(gv[G.TOTAL_FLOOR]),
            "boss_encounter": boss_nm,
            "second_boss_encounter": boss2_nm,
            "last_elite_encounter": last_elite,
            "hp": hp_v,
            "max_hp": max_hp_v,
            "gold": gold_v,
            "potion_slots": pot_slots_v,
            "max_energy": max_energy_v,
            "combats_won": int(gv[G.COMBATS_WON]),
            "elites_won": int(gv[G.ELITES_WON]),
            "bosses_won": int(gv[G.BOSSES_WON]),
            "deck": deck,
            "relics": relics_pairs,
            "potions": potions_out,
        }
        return snap, deck, compact_deck, relic_ids_out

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
    floor_h0_records: list[dict[str, Any]] = []
    arrival_records: list[dict[str, Any]] = []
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
            "boss_door_hp_by_act": {},  # act(1..3) -> unclipped hp at first Boss combat frame
            "act_won_map": {},          # act_index(0..2) -> 1 if act boss cleared
            "seen_floors": set(),       # total_floor ints already captured in floor_h0
            "deck_cache": [],
            "compact_deck_cache": [],
            "ep_macros": [],      # buffered macro frames for end-of-episode label backfill
            "ep_combats": [],     # buffered sampled combat frames for backfill
            "ep_floor_h0": [],    # buffered first frame of every floor 1..50+
            "ep_arrival_by_act": defaultdict(list),  # act_index(0..2) -> pre-boss arrival snapshots + h_final_0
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
                act_idx_0 = act_num - 1
                act_fl_num = int(fr.gvals[G.ACT_FLOOR])
                if act_idx_0 > 0:
                    for pk in range(act_idx_0):
                        ep["act_won_map"][pk] = 1

                st_pub: dict[str, Any] | None = None
                relic_ids_cur: list[int] = []
                need_floor_h0 = fl_num not in ep["seen_floors"]
                need_arrival_check = (
                    (not in_combat_flag)
                    and (kind_int in macro_arrival_kinds)
                    and (act_num not in ep["boss_door_hp_by_act"])
                    and (act_fl_num <= 15)
                )
                if need_floor_h0 or (not in_combat_flag):
                    st_pub, ep["deck_cache"], ep["compact_deck_cache"], relic_ids_cur = extract_public_snapshot(
                        fr, ep["deck_cache"], ep["compact_deck_cache"]
                    )
                if need_floor_h0:
                    ep["seen_floors"].add(fl_num)
                    ep["ep_floor_h0"].append({
                        "run_idx": ep["run_idx"],
                        "seed_fp": ep["seed_fp"],
                        "split": ep["split"],
                        "seq": ep["seq"],
                        "act": act_num,
                        "act_floor": act_fl_num,
                        "floor": fl_num,
                        "kind": kind_int,
                        "in_combat": 1 if in_combat_flag else 0,
                        "hp": cur_hp,
                        "max_hp": max_hp,
                        "gold": cur_gold,
                        "h_final_0": h_fin_g.numpy(),
                        "model_value": float(val_b[i]),
                        "model_pwin_logit": pwin_logit_val,
                        "model_floors_pred": float(floors_b[i]),
                        "model_hp_pred": float(hp_pred_b[i]),
                        "deck_tuples": [list(x) for x in ep["compact_deck_cache"]],
                        "relic_ids": list(relic_ids_cur),
                    })
                if need_arrival_check and st_pub is not None:
                    act_arr_list = ep["ep_arrival_by_act"][act_idx_0]
                    if kind_int in (int(Kind.MAP), int(Kind.REST), int(Kind.SHOP)) or (len(act_arr_list) % 2 == 0):
                        dag_8 = compute_map_dag_8(fr)
                        rel_names_set = {r_it[0] for r_it in st_pub["relics"]}
                        snap_idx = len(act_arr_list)
                        act_arr_list.append({
                            "row": {
                                "state_id": f"arr12k_{role}_{ep['run_idx']}_{act_idx_0}_{snap_idx}",
                                "split": ep["split"],
                                "seed_fp": ep["seed_fp"],
                                "run_idx": ep["run_idx"],
                                "character": role,
                                "ascension": st_pub["ascension"],
                                "act_index": act_idx_0,
                                "act_name": st_pub["act_name"],
                                "act_floor": act_fl_num,
                                "total_floor": fl_num,
                                "hp": st_pub["hp"],
                                "max_hp": st_pub["max_hp"],
                                "gold": st_pub["gold"],
                                "n_potions": len(st_pub["potions"]),
                                "potion_slots": st_pub["potion_slots"],
                                "max_energy": st_pub["max_energy"],
                                "combats_won": st_pub["combats_won"],
                                "elites_won": st_pub["elites_won"],
                                "bosses_won": st_pub["bosses_won"],
                                "deck_size": sum(int(c[3]) for c in st_pub["deck"]),
                                "n_relics": len(st_pub["relics"]),
                                "has_burning_blood": int("BURNING_BLOOD" in rel_names_set),
                                "has_meal_ticket": int("MEAL_TICKET" in rel_names_set),
                                "has_regal_pillow": int("REGAL_PILLOW" in rel_names_set),
                                "boss_encounter": st_pub["boss_encounter"],
                                "second_boss_encounter": st_pub["second_boss_encounter"],
                                "last_elite_encounter": st_pub["last_elite_encounter"],
                                **dag_8,
                                "deck": st_pub["deck"],
                                "relics": st_pub["relics"],
                                "potions": st_pub["potions"],
                            },
                            "h_final_0": h_fin_g.numpy(),
                            "model_pwin_logit": pwin_logit_val,
                        })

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
                if in_combat_flag and kind_int == int(Kind.COMBAT) and (not macro_and_floor_h0_only):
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

                    if won:
                        for pk in range(3):
                            ep["act_won_map"][pk] = 1
                    elif term_act > 1:
                        for pk in range(term_act - 1):
                            ep["act_won_map"][pk] = 1

                    for fh_rec in ep["ep_floor_h0"]:
                        f_act = int(fh_rec["act"])
                        fh_rec["run_won"] = 1 if won else 0
                        fh_rec["act_boss_reached"] = 1 if f_act in ep["boss_door_hp_by_act"] else 0
                        fh_rec["act_boss_door_hp"] = int(ep["boss_door_hp_by_act"].get(f_act, 0))
                        floor_h0_records.append(fh_rec)

                    for ai_0, arr_snaps in sorted(ep["ep_arrival_by_act"].items()):
                        act_1 = ai_0 + 1
                        door_hp_raw = int(ep["boss_door_hp_by_act"].get(act_1, 0))
                        reached_b = 1 if (act_1 in ep["boss_door_hp_by_act"] and door_hp_raw > 0) else 0
                        if not reached_b:
                            door_hp_raw = 0
                        awon_b = int(ep["act_won_map"].get(ai_0, 0)) if reached_b else 0
                        for sn_item in arr_snaps:
                            sn_item["row"]["reached_boss"] = reached_b
                            sn_item["row"]["boss_door_hp"] = door_hp_raw
                            sn_item["row"]["act_won"] = awon_b
                            sn_item["row"]["run_won"] = 1 if won else 0
                            arrival_records.append(sn_item)

                    if not macro_and_floor_h0_only:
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
        "floor_h0_records": floor_h0_records,
        "arrival_records": arrival_records,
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
        bundle["kind_names"] = [r["kind_name"] for r in records]
        bundle["gold"] = torch.tensor([r["gold"] for r in records], dtype=torch.int32)
        bundle["model_floors_pred"] = torch.tensor([r["model_floors_pred"] for r in records], dtype=torch.float32)
        bundle["act_boss_reached"] = torch.tensor([r["act_boss_reached"] for r in records], dtype=torch.int8)
        bundle["act_boss_door_hp"] = torch.tensor([r["act_boss_door_hp"] for r in records], dtype=torch.int32)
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


def _pack_floor_h0_bundle(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"h_final_0": torch.zeros((0, 384), dtype=torch.float32)}
    return {
        "h_final_0": torch.from_numpy(np.stack([r["h_final_0"] for r in records]).astype(np.float32)),
        "run_idx": torch.tensor([r["run_idx"] for r in records], dtype=torch.int32),
        "seq": torch.tensor([r["seq"] for r in records], dtype=torch.int32),
        "act": torch.tensor([r["act"] for r in records], dtype=torch.int16),
        "act_floor": torch.tensor([r["act_floor"] for r in records], dtype=torch.int16),
        "floor": torch.tensor([r["floor"] for r in records], dtype=torch.int16),
        "kind": torch.tensor([r["kind"] for r in records], dtype=torch.int16),
        "in_combat": torch.tensor([r["in_combat"] for r in records], dtype=torch.int8),
        "hp": torch.tensor([r["hp"] for r in records], dtype=torch.int16),
        "max_hp": torch.tensor([r["max_hp"] for r in records], dtype=torch.int16),
        "gold": torch.tensor([r["gold"] for r in records], dtype=torch.int32),
        "run_won": torch.tensor([r["run_won"] for r in records], dtype=torch.int8),
        "act_boss_reached": torch.tensor([r["act_boss_reached"] for r in records], dtype=torch.int8),
        "act_boss_door_hp": torch.tensor([r["act_boss_door_hp"] for r in records], dtype=torch.int32),
        "model_value": torch.tensor([r["model_value"] for r in records], dtype=torch.float32),
        "model_pwin_logit": torch.tensor([r["model_pwin_logit"] for r in records], dtype=torch.float32),
        "model_floors_pred": torch.tensor([r["model_floors_pred"] for r in records], dtype=torch.float32),
        "model_hp_pred": torch.tensor([r["model_hp_pred"] for r in records], dtype=torch.float32),
        "splits": [r["split"] for r in records],
        "seed_fps": [r["seed_fp"] for r in records],
        "deck_tuples": [r["deck_tuples"] for r in records],
        "relic_ids": [r["relic_ids"] for r in records],
    }


def _pack_arrival_bundle(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {
            "rows": [],
            "h_final_0": torch.zeros((0, 384), dtype=torch.float32),
            "model_pwin_logit": torch.zeros((0,), dtype=torch.float32),
            "splits": [],
        }
    return {
        "rows": [r["row"] for r in records],
        "h_final_0": torch.from_numpy(np.stack([r["h_final_0"] for r in records]).astype(np.float32)),
        "model_pwin_logit": torch.tensor([r["model_pwin_logit"] for r in records], dtype=torch.float32),
        "splits": [r["row"]["split"] for r in records],
    }


def _atomic_torch_save(obj: Any, path: Path) -> str:
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    torch.save(obj, tmp)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    return sha256_file(path)


def _atomic_write_bytes(path: Path, data: bytes) -> str:
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_bytes(data)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def _build_jobs_for_role(
    seeds_root: Path,
    role: str,
    mode: str,
    hasher: Any,
    load_seed_split_fn: Any,
) -> list[tuple[int, str, str, str]]:
    jobs: list[tuple[int, str, str, str]] = []
    if mode == "pilot200":
        full_tr = load_seed_split_fn(seeds_root, f"wb_train_{role}", slice_tier2k=False)
        pilot_seeds = full_tr[-34:]
        for idx, s in enumerate(pilot_seeds):
            jobs.append((idx, "pilot", s, hasher.fingerprint(s)))
    elif mode == "tier2k":
        tr_s = load_seed_split_fn(seeds_root, f"wb_train_{role}", slice_tier2k=True)
        va_s = load_seed_split_fn(seeds_root, f"wb_val_{role}", slice_tier2k=True)
        for idx, s in enumerate(tr_s):
            jobs.append((idx, "train", s, hasher.fingerprint(s)))
        for idx, s in enumerate(va_s, start=len(tr_s)):
            jobs.append((idx, "val", s, hasher.fingerprint(s)))
    else:
        tr_s = load_seed_split_fn(seeds_root, f"wb_train_{role}", slice_tier2k=False)
        va_s = load_seed_split_fn(seeds_root, f"wb_val_{role}", slice_tier2k=False)
        for idx, s in enumerate(tr_s):
            jobs.append((idx, "train", s, hasher.fingerprint(s)))
        for idx, s in enumerate(va_s, start=len(tr_s)):
            jobs.append((idx, "val", s, hasher.fingerprint(s)))
    return jobs


def _audit_zero_leakage_active_jobs(
    base_dir: Path,
    seeds_root: Path,
    jobs_by_role: dict[str, list[tuple[int, str, str, str]]],
    hasher: Any,
) -> dict[str, Any]:
    from p01_seed_manifest import collect_historical_sources

    banned_hist_fps, hist_records = collect_historical_sources(base_dir, hasher)
    eval_fast_fp_p = seeds_root / "seeds/wb_eval_fast.fingerprints"
    eval_final_fp_p = seeds_root / "seeds/wb_eval_final.fingerprints"
    eval_final_txt_p = seeds_root / "seeds/wb_eval_final.txt"
    if not eval_final_txt_p.exists():
        raise FileNotFoundError(f"Missing sealed wb_eval_final.txt at {eval_final_txt_p}")
    ef_mode = stat.S_IMODE(eval_final_txt_p.stat().st_mode)
    if ef_mode not in (0o400, 0o444):
        raise PermissionError(f"wb_eval_final.txt must stay read-only (0400/0444), got {oct(ef_mode)}")

    efast_fps = {ln.strip().upper() for ln in eval_fast_fp_p.read_text(encoding="ascii").splitlines() if ln.strip()}
    efinal_fps = {ln.strip().upper() for ln in eval_final_fp_p.read_text(encoding="ascii").splitlines() if ln.strip()}

    active_fps: set[str] = set()
    for r_jobs in jobs_by_role.values():
        for _idx, _sp, _s, fp in r_jobs:
            if fp in active_fps:
                raise AssertionError("Duplicate seed fingerprint across active whitebox jobs!")
            active_fps.add(fp)

    ov_hist = len(active_fps & banned_hist_fps)
    ov_fast = len(active_fps & efast_fps)
    ov_final = len(active_fps & efinal_fps)
    if ov_hist != 0 or ov_fast != 0 or ov_final != 0:
        raise AssertionError(
            f"ZERO-LEAKAGE GATE VIOLATION: hist={ov_hist}, eval_fast={ov_fast}, eval_final={ov_final}"
        )
    return {
        "active_unique_seeds": len(active_fps),
        "historical_sources_checked": len(hist_records),
        "historical_identities_checked": len(banned_hist_fps),
        "overlap_with_historical_and_blind1000": ov_hist,
        "overlap_with_wb_eval_fast": ov_fast,
        "overlap_with_wb_eval_final": ov_final,
        "wb_eval_final_mode_octal": oct(ef_mode),
    }


def run_collection(
    base_dir: Path,
    out_dir: Path,
    mode: str,
    workers: int = 24,
    envs_per_worker: int = 2,
    threads_per_worker: int = 2,
    resume: bool = False,
    roles: tuple[str, ...] = CHARACTERS,
    seeds_root: Path | None = None,
    macro_and_floor_h0_only: bool = False,
) -> dict[str, Any]:
    os.umask(0o077)
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    from load_whitebox_data import load_seed_split, write_raw_frames_archive
    from p01_seed_manifest import XXH64Hasher

    eff_seeds_root = seeds_root if seeds_root is not None else out_dir
    hasher = XXH64Hasher()
    sub_name = {"pilot200": "pilot200", "tier2k": "tier2k", "tier10k": "tier10k", "tier12k": "tier12k"}[mode]
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)
    stage_dir = out_dir / sub_name
    stage_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(stage_dir, 0o700)
    run_hook_audit = (mode == "pilot200")

    jobs_by_role_all = {
        role: _build_jobs_for_role(eff_seeds_root, role, mode, hasher, load_seed_split)
        for role in roles
    }
    zero_leak_info = _audit_zero_leakage_active_jobs(base_dir, eff_seeds_root, jobs_by_role_all, hasher)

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
    global_floor_h0_frames = 0
    global_arrival_rows = 0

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
                global_combat_frames += int(cached.get("combat_sampled_frames", 0))
                global_floor_h0_frames += int(cached.get("floor_h0_frames", 0))
                global_arrival_rows += int(cached.get("arrival_tier12k_rows", 0))
                global_max_fp32_err = max(global_max_fp32_err, float(cached["max_float32_logit_recompute_err"]))
                print(f"[{mode} {r_i}/{len(roles)} {role} RESUMED] {cached['runs_completed']} runs already verified on disk.", flush=True)
                continue

        t_role0 = time.perf_counter()
        w_fname, w_sha = EXPECTED_V22[role]
        w_path = weights_dir / w_fname
        if sha256_file(w_path) != w_sha:
            raise ValueError(f"Weight SHA-256 mismatch on {w_path}")

        jobs = jobs_by_role_all[role]

        eff_workers = min(workers, len(jobs))
        chunks: list[list[tuple[int, str, str, str]]] = [[] for _ in range(eff_workers)]
        for j_i, item in enumerate(jobs):
            chunks[j_i % eff_workers].append(item)

        max_fork_per_w = 0 if macro_and_floor_h0_only else max(4, 140 // max(1, eff_workers))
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
                macro_and_floor_h0_only,
            )
            for wi in range(eff_workers)
            if chunks[wi]
        ]

        print(
            f"[{mode} {r_i}/{len(roles)} {role}] launching {len(worker_args)} workers x {envs_per_worker} envs "
            f"for {len(jobs)} runs (macro_and_floor_h0_only={macro_and_floor_h0_only})...",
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
        all_floor_h0 = [r for wo in w_outs for r in wo["floor_h0_records"]]
        all_floor_h0.sort(key=lambda r: (r["run_idx"], r["seq"]))
        all_arrival = [r for wo in w_outs for r in wo["arrival_records"]]
        all_arrival.sort(key=lambda r: (r["row"]["run_idx"], r["row"]["act_index"], r["row"]["state_id"]))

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
        macro_pt_sha = _atomic_torch_save(_pack_pt_bundle(all_macros, is_combat=False), macro_pt_path)

        # Write 2b: Floor-first h_final[:, 0] timeline (.pt) + unclipped Arrival trajectory (.pt)
        floor_h0_path = stage_dir / f"floor_h0_{role}.pt"
        floor_h0_sha = _atomic_torch_save(_pack_floor_h0_bundle(all_floor_h0), floor_h0_path)

        arr_12k_path = stage_dir / f"arrival_tier12k_{role}.pt"
        arr_12k_sha = _atomic_torch_save(_pack_arrival_bundle(all_arrival), arr_12k_path)

        # Write 3: Combat sampled float32 activations (.pt) + fork candidates (.bin.zst) (unless --macro-and-floor-h0-only)
        combat_pt_info: dict[str, Any] = {"skipped": True}
        fork_meta: dict[str, Any] = {"skipped": True}
        if not macro_and_floor_h0_only:
            combat_pt_path = stage_dir / f"combat_acts_{role}.pt"
            combat_pt_sha = _atomic_torch_save(_pack_pt_bundle(all_combats, is_combat=True), combat_pt_path)
            combat_pt_info = {
                "file": combat_pt_path.name,
                "bytes": combat_pt_path.stat().st_size,
                "sha256": combat_pt_sha,
            }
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
        global_floor_h0_frames += len(all_floor_h0)
        global_arrival_rows += len(all_arrival)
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
            "floor_h0_frames": len(all_floor_h0),
            "arrival_tier12k_rows": len(all_arrival),
            "combat_sampled_frames": len(all_combats),
            "macro_and_floor_h0_only": macro_and_floor_h0_only,
            "max_float32_logit_recompute_err": round(role_max_fp32, 9),
            "raw_archive": raw_meta,
            "macro_acts_pt": {
                "file": macro_pt_path.name,
                "bytes": macro_pt_path.stat().st_size,
                "sha256": macro_pt_sha,
            },
            "floor_h0_pt": {
                "file": floor_h0_path.name,
                "records": len(all_floor_h0),
                "bytes": floor_h0_path.stat().st_size,
                "sha256": floor_h0_sha,
            },
            "arrival_tier12k_pt": {
                "file": arr_12k_path.name,
                "records": len(all_arrival),
                "bytes": arr_12k_path.stat().st_size,
                "sha256": arr_12k_sha,
            },
            "combat_acts_pt": combat_pt_info,
            "combat_fork_candidates": fork_meta,
            "layer_ct_cov_npz": {
                "file": ct_path.name,
                "bytes": ct_path.stat().st_size,
                "sha256": ct_sha,
                "n_sites": len(site_names),
                "split_isolated": True,
                "ridge_r2_preview": r2_curves,
            },
        }
        _atomic_write_bytes(role_ckpt_p, (json.dumps(per_role_manifest[role], indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
        print(
            f"[{mode} {r_i}/{len(roles)} {role} DONE] wins={role_wins}/{len(all_runs)} ({role_wins/len(all_runs):.1%}) | "
            f"decs={role_decs} ({role_decs/role_wall:.1f} dec/s) | macro={len(all_macros)} floor_h0={len(all_floor_h0)} arr={len(all_arrival)} | "
            f"fp32_err={role_max_fp32:.2e} | role_s={role_wall:.1f}s | ETA={eta_s:.1f}s",
            flush=True,
        )

    total_wall = round(time.perf_counter() - t_global0, 2)
    total_disk_bytes = sum(
        p.stat().st_size for p in stage_dir.iterdir() if p.is_file()
    )
    manifest = {
        "schema": "spirelens_whitebox_collection_v2",
        "mode": mode,
        "macro_and_floor_h0_only": macro_and_floor_h0_only,
        "seeds_root": str(eff_seeds_root),
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "precision": "float32_deterministic",
        "reset_flags": 134216475,
        "rules_mode": "free",
        "ux_guard": False,
        "zero_leakage_audit": zero_leak_info,
        "total_runs": global_runs,
        "total_wins": sum(per_role_manifest[r]["wins"] for r in roles),
        "overall_win_rate": round(sum(per_role_manifest[r]["wins"] for r in roles) / max(1, global_runs), 4),
        "total_decisions": global_decs,
        "overall_decisions_per_sec": round(global_decs / max(total_wall, 1e-6), 1),
        "total_macro_frames": global_macro_frames,
        "total_floor_h0_frames": global_floor_h0_frames,
        "total_arrival_rows": global_arrival_rows,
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

    sub_name = {"pilot200": "pilot200", "tier2k": "tier2k", "tier10k": "tier10k", "tier12k": "tier12k"}[mode]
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


def _try_acquire_lock(lock_path: Path, stale_sec: float = 2700.0) -> bool:
    for _attempt in range(2):
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            payload = json.dumps({
                "host": socket.gethostname(),
                "pid": os.getpid(),
                "ts": time.time(),
            }).encode("utf-8")
            os.write(fd, payload)
            os.close(fd)
            return True
        except FileExistsError:
            try:
                age = time.time() - lock_path.stat().st_mtime
                if age > stale_sec:
                    lock_path.unlink()
                    continue
            except OSError:
                pass
            return False
    return False


def _try_finalize_role_from_shards(
    stage_dir: Path,
    role: str,
    n_shards: int,
    planned_runs: int,
    macro_and_floor_h0_only: bool,
) -> dict[str, Any] | None:
    from load_whitebox_data import iter_raw_frames_archive, write_raw_frames_archive

    role_ckpt_p = stage_dir / f"role_summary_{role}.json"
    if role_ckpt_p.is_file():
        return json.loads(role_ckpt_p.read_text(encoding="utf-8"))

    r_shard_dir = stage_dir / "_shards" / role
    done_files = [r_shard_dir / f"shard_{sid:03d}.done.json" for sid in range(n_shards)]
    if not all(p.is_file() for p in done_files):
        return None

    merge_lock = stage_dir / f".merge_{role}.lock"
    if not _try_acquire_lock(merge_lock, stale_sec=1800.0):
        return None

    try:
        if role_ckpt_p.is_file():
            return json.loads(role_ckpt_p.read_text(encoding="utf-8"))

        print(f"[MERGE-ROLE {role}] All {n_shards} shards complete; merging {planned_runs} runs...", flush=True)
        t_m0 = time.perf_counter()
        all_runs: list[dict[str, Any]] = []
        all_macros_no_raw: list[dict[str, Any]] = []
        all_floor_h0: list[dict[str, Any]] = []
        all_arrival: list[dict[str, Any]] = []
        raw_archive_entries: list[dict[str, Any]] = []
        merged_ct: dict[str, dict[str, Any]] | None = None
        role_decs = 0
        role_wall_sum = 0.0
        role_max_fp32 = 0.0

        shard_pts: list[Path] = []
        shard_raws: list[Path] = []
        for sid in range(n_shards):
            pt_p = r_shard_dir / f"shard_{sid:03d}.pt"
            rw_p = r_shard_dir / f"shard_{sid:03d}_raw.bin.zst"
            shard_pts.append(pt_p)
            shard_raws.append(rw_p)
            sd = torch.load(pt_p, map_location="cpu", weights_only=False)
            all_runs.extend(sd["run_summaries"])
            all_macros_no_raw.extend(sd["macros_no_raw"])
            all_floor_h0.extend(sd["floor_h0_records"])
            all_arrival.extend(sd["arrival_records"])
            role_decs += int(sd["total_decs"])
            role_wall_sum += float(sd["wall_seconds"])
            role_max_fp32 = max(role_max_fp32, float(sd["max_fp32_logit_err"]))
            ct_b = sd["ct_buckets"]
            if merged_ct is None:
                merged_ct = {k: {kk: (vv.copy() if isinstance(vv, np.ndarray) else int(vv)) for kk, vv in v.items()} for k, v in ct_b.items()}
            else:
                for bkey in ("train", "val", "map_unk_train", "map_unk_val"):
                    merged_ct[bkey]["n"] += int(ct_b[bkey]["n"])
                    for skey in ("sum_x", "sum_xx", "sum_xy", "sum_y", "sum_yy"):
                        merged_ct[bkey][skey] += ct_b[bkey][skey]
            raw_archive_entries.extend(iter_raw_frames_archive(rw_p))

        all_runs.sort(key=lambda r: r["run_idx"])
        run_ids = [int(r["run_idx"]) for r in all_runs]
        if len(all_runs) != planned_runs or run_ids != list(range(planned_runs)):
            raise ValueError(f"{role}: merged runs mismatch ({len(all_runs)} vs {planned_runs})")

        all_macros_no_raw.sort(key=lambda r: (r["run_idx"], r["seq"]))
        raw_archive_entries.sort(key=lambda r: (r["run_idx"], r["seq"]))
        if len(all_macros_no_raw) != len(raw_archive_entries):
            raise ValueError(f"{role}: macro_acts vs raw_frames count mismatch ({len(all_macros_no_raw)} vs {len(raw_archive_entries)})")
        all_floor_h0.sort(key=lambda r: (r["run_idx"], r["seq"]))
        all_arrival.sort(key=lambda r: (r["row"]["run_idx"], r["row"]["act_index"], r["row"]["state_id"]))

        raw_out_p = stage_dir / f"macro_raw_frames_{role}.bin.zst"
        raw_tmp_p = stage_dir / f".macro_raw_frames_{role}.{os.getpid()}.tmp.zst"
        raw_meta = write_raw_frames_archive(raw_tmp_p, raw_archive_entries)
        os.chmod(raw_tmp_p, 0o600)
        os.replace(raw_tmp_p, raw_out_p)
        raw_meta["file"] = raw_out_p.name

        macro_pt_path = stage_dir / f"macro_acts_{role}.pt"
        macro_pt_sha = _atomic_torch_save(_pack_pt_bundle(all_macros_no_raw, is_combat=False), macro_pt_path)

        floor_h0_path = stage_dir / f"floor_h0_{role}.pt"
        floor_h0_sha = _atomic_torch_save(_pack_floor_h0_bundle(all_floor_h0), floor_h0_path)

        arr_12k_path = stage_dir / f"arrival_tier12k_{role}.pt"
        arr_12k_sha = _atomic_torch_save(_pack_arrival_bundle(all_arrival), arr_12k_path)

        n_layers_role = 12 if role == "DEFECT" else 8
        site_names = ["block_0_in", *[f"block_{li}_out" for li in range(n_layers_role)], "out_norm_only", "h_final"]
        assert merged_ct is not None
        ct_path = stage_dir / f"layer_ct_cov_{role}.npz"
        ct_tmp = stage_dir / f".layer_ct_cov_{role}.{os.getpid()}.tmp.npz"
        ct_sha, r2_curves = _pack_split_ct_npz_and_preview(ct_tmp, merged_ct, site_names)
        os.chmod(ct_tmp, 0o600)
        os.replace(ct_tmp, ct_path)

        w_fname, w_sha = EXPECTED_V22[role]
        role_wins = sum(1 for r in all_runs if r["won"])
        kind_counts: dict[str, int] = {}
        for mr in all_macros_no_raw:
            kn = mr["kind_name"]
            kind_counts[kn] = kind_counts.get(kn, 0) + 1

        role_info = {
            "weight_file": w_fname,
            "weight_sha256": w_sha,
            "n_layers": n_layers_role,
            "runs_planned": planned_runs,
            "runs_completed": len(all_runs),
            "wins": role_wins,
            "win_rate": round(role_wins / max(1, len(all_runs)), 4),
            "total_decisions": role_decs,
            "decisions_per_sec": round(role_decs / max(role_wall_sum, 1e-6), 1),
            "shard_sum_wall_seconds": round(role_wall_sum, 2),
            "merge_wall_seconds": round(time.perf_counter() - t_m0, 2),
            "macro_frames": len(all_macros_no_raw),
            "macro_frames_by_kind": kind_counts,
            "floor_h0_frames": len(all_floor_h0),
            "arrival_tier12k_rows": len(all_arrival),
            "combat_sampled_frames": 0,
            "macro_and_floor_h0_only": macro_and_floor_h0_only,
            "max_float32_logit_recompute_err": round(role_max_fp32, 9),
            "raw_archive": raw_meta,
            "macro_acts_pt": {
                "file": macro_pt_path.name,
                "bytes": macro_pt_path.stat().st_size,
                "sha256": macro_pt_sha,
            },
            "floor_h0_pt": {
                "file": floor_h0_path.name,
                "records": len(all_floor_h0),
                "bytes": floor_h0_path.stat().st_size,
                "sha256": floor_h0_sha,
            },
            "arrival_tier12k_pt": {
                "file": arr_12k_path.name,
                "records": len(all_arrival),
                "bytes": arr_12k_path.stat().st_size,
                "sha256": arr_12k_sha,
            },
            "combat_acts_pt": {"skipped": True},
            "combat_fork_candidates": {"skipped": True},
            "layer_ct_cov_npz": {
                "file": ct_path.name,
                "bytes": ct_path.stat().st_size,
                "sha256": ct_sha,
                "n_sites": len(site_names),
                "split_isolated": True,
                "ridge_r2_preview": r2_curves,
            },
        }
        if sha256_file(raw_out_p) != raw_meta["sha256"] or sha256_file(macro_pt_path) != macro_pt_sha:
            raise RuntimeError(f"{role}: post-merge SHA-256 verification failed!")
        _atomic_write_bytes(role_ckpt_p, (json.dumps(role_info, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))

        # Remove duplicate temporary shard payloads now that canonical role artifacts are verified
        for p_tmp in (*shard_pts, *shard_raws):
            try:
                p_tmp.unlink()
            except OSError:
                pass
        print(
            f"[MERGE-ROLE {role} DONE] runs={len(all_runs)} wins={role_wins} ({role_wins/len(all_runs):.1%}) "
            f"| macro={len(all_macros_no_raw)} floor_h0={len(all_floor_h0)} arr={len(all_arrival)} | fp32_err={role_max_fp32:.2e}",
            flush=True,
        )
        return role_info
    finally:
        try:
            merge_lock.unlink()
        except OSError:
            pass


def run_distributed_shards(
    base_dir: Path,
    out_dir: Path,
    mode: str,
    workers: int = 16,
    envs_per_worker: int = 2,
    threads_per_worker: int = 1,
    roles: tuple[str, ...] = CHARACTERS,
    seeds_root: Path | None = None,
    macro_and_floor_h0_only: bool = True,
    shard_runs: int = 100,
    finalize_only: bool = False,
) -> dict[str, Any]:
    """Multi-node atomic shard queue for tier12k across arbitrary concurrent Inspire CPU nodes."""
    os.umask(0o077)
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    from load_whitebox_data import load_seed_split, write_raw_frames_archive
    from p01_seed_manifest import XXH64Hasher

    eff_seeds_root = seeds_root if seeds_root is not None else out_dir
    hasher = XXH64Hasher()
    sub_name = {"pilot200": "pilot200", "tier2k": "tier2k", "tier10k": "tier10k", "tier12k": "tier12k"}[mode]
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)
    stage_dir = out_dir / sub_name
    stage_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(stage_dir, 0o700)

    adv_str = str(base_dir / "v22-eval-20261205/spire-advisor-v1.7.4")
    host_str = str(base_dir / "fixed-hosts-1204/spirenet-fool")
    weights_dir = base_dir / "v22-eval-20261205/weights"

    jobs_by_role: dict[str, list[tuple[int, str, str, str]]] = {}
    shards_by_role: dict[str, list[list[tuple[int, str, str, str]]]] = {}
    for role in roles:
        w_fname, w_sha = EXPECTED_V22[role]
        w_path = weights_dir / w_fname
        if sha256_file(w_path) != w_sha:
            raise ValueError(f"Weight SHA-256 mismatch on {w_path}")
        r_jobs = _build_jobs_for_role(eff_seeds_root, role, mode, hasher, load_seed_split)
        jobs_by_role[role] = r_jobs
        n_sh = math.ceil(len(r_jobs) / shard_runs)
        shards_by_role[role] = [r_jobs[s * shard_runs : (s + 1) * shard_runs] for s in range(n_sh)]
        (stage_dir / "_shards" / role).mkdir(parents=True, exist_ok=True)

    zero_leak_info = _audit_zero_leakage_active_jobs(base_dir, eff_seeds_root, jobs_by_role, hasher)
    host_tag = socket.gethostname()
    print(
        f"[DIST-{mode} {host_tag}] zero-leakage verified ({zero_leak_info['active_unique_seeds']} seeds, 0 overlap) | "
        f"roles={roles} | shard_runs={shard_runs} | workers={workers}x{envs_per_worker}",
        flush=True,
    )

    ordered_roles = tuple(sorted(roles, key=lambda r: (0 if r == "DEFECT" else 1, CHARACTERS.index(r))))
    max_sh = max(len(v) for v in shards_by_role.values())
    all_shard_keys: list[tuple[str, int]] = []
    for sid in range(max_sh):
        for role in ordered_roles:
            if sid < len(shards_by_role[role]):
                all_shard_keys.append((role, sid))

    ctx = mp.get_context("spawn")
    t_node0 = time.perf_counter()
    claimed_done = 0

    if not finalize_only:
        for role, sid in all_shard_keys:
            if (stage_dir / f"role_summary_{role}.json").is_file():
                continue
            r_shard_dir = stage_dir / "_shards" / role
            done_p = r_shard_dir / f"shard_{sid:03d}.done.json"
            if done_p.is_file():
                continue
            claim_p = r_shard_dir / f"shard_{sid:03d}.claim"
            if not _try_acquire_lock(claim_p, stale_sec=2700.0):
                continue
            try:
                if done_p.is_file() or (stage_dir / f"role_summary_{role}.json").is_file():
                    continue
                sh_jobs = shards_by_role[role][sid]
                t_sh0 = time.perf_counter()
                w_fname, _ = EXPECTED_V22[role]
                w_path = weights_dir / w_fname
                eff_w = min(workers, len(sh_jobs))
                chunks: list[list[tuple[int, str, str, str]]] = [[] for _ in range(eff_w)]
                for j_i, item in enumerate(sh_jobs):
                    chunks[j_i % eff_w].append(item)
                w_args = [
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
                        False,
                        0,
                        macro_and_floor_h0_only,
                    )
                    for wi in range(eff_w)
                    if chunks[wi]
                ]
                print(
                    f"[SHARD-START {host_tag}] {role} shard {sid:03d}/{len(shards_by_role[role])} "
                    f"({len(sh_jobs)} runs on {len(w_args)}w x {envs_per_worker}e)...",
                    flush=True,
                )
                with ctx.Pool(processes=len(w_args)) as pool:
                    w_outs = pool.map(_worker_run, w_args)

                w_outs.sort(key=lambda x: x["worker_id"])
                sh_runs = sorted([r for wo in w_outs for r in wo["run_summaries"]], key=lambda r: r["run_idx"])
                sh_macros = sorted([r for wo in w_outs for r in wo["macro_records"]], key=lambda r: (r["run_idx"], r["seq"]))
                sh_floor_h0 = sorted([r for wo in w_outs for r in wo["floor_h0_records"]], key=lambda r: (r["run_idx"], r["seq"]))
                sh_arrival = sorted([r for wo in w_outs for r in wo["arrival_records"]], key=lambda r: (r["row"]["run_idx"], r["row"]["act_index"], r["row"]["state_id"]))
                sh_decs = sum(wo["total_decs"] for wo in w_outs)
                sh_max_fp32 = max((wo["audit"]["max_fp32_logit_err"] for wo in w_outs), default=0.0)

                sh_ct: dict[str, dict[str, Any]] = {}
                for bkey in ("train", "val", "map_unk_train", "map_unk_val"):
                    sh_ct[bkey] = {
                        "n": sum(wo["ct_buckets"][bkey]["n"] for wo in w_outs),
                        "sum_x": sum(wo["ct_buckets"][bkey]["sum_x"] for wo in w_outs),
                        "sum_xx": sum(wo["ct_buckets"][bkey]["sum_xx"] for wo in w_outs),
                        "sum_xy": sum(wo["ct_buckets"][bkey]["sum_xy"] for wo in w_outs),
                        "sum_y": sum(wo["ct_buckets"][bkey]["sum_y"] for wo in w_outs),
                        "sum_yy": sum(wo["ct_buckets"][bkey]["sum_yy"] for wo in w_outs),
                    }

                raw_entries = [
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
                    for r in sh_macros
                ]
                macros_no_raw = [{k: v for k, v in r.items() if k != "raw_frame"} for r in sh_macros]

                rw_p = r_shard_dir / f"shard_{sid:03d}_raw.bin.zst"
                rw_tmp = r_shard_dir / f".shard_{sid:03d}_raw.{os.getpid()}.tmp.zst"
                rw_meta = write_raw_frames_archive(rw_tmp, raw_entries)
                os.chmod(rw_tmp, 0o600)
                os.replace(rw_tmp, rw_p)

                sh_wall = time.perf_counter() - t_sh0
                pt_p = r_shard_dir / f"shard_{sid:03d}.pt"
                pt_sha = _atomic_torch_save({
                    "role": role,
                    "shard_id": sid,
                    "run_summaries": sh_runs,
                    "macros_no_raw": macros_no_raw,
                    "floor_h0_records": sh_floor_h0,
                    "arrival_records": sh_arrival,
                    "ct_buckets": sh_ct,
                    "total_decs": sh_decs,
                    "max_fp32_logit_err": sh_max_fp32,
                    "wall_seconds": sh_wall,
                }, pt_p)

                done_meta = {
                    "role": role,
                    "shard_id": sid,
                    "host": host_tag,
                    "runs": len(sh_runs),
                    "wins": sum(1 for r in sh_runs if r["won"]),
                    "total_decs": sh_decs,
                    "dec_per_s": round(sh_decs / max(sh_wall, 1e-6), 1),
                    "macro_frames": len(macros_no_raw),
                    "floor_h0_frames": len(sh_floor_h0),
                    "arrival_rows": len(sh_arrival),
                    "max_fp32_logit_err": round(sh_max_fp32, 9),
                    "wall_seconds": round(sh_wall, 2),
                    "pt_sha256": pt_sha,
                    "raw_sha256": rw_meta["sha256"],
                }
                _atomic_write_bytes(done_p, (json.dumps(done_meta, indent=2) + "\n").encode("utf-8"))
                claimed_done += 1
                print(
                    f"[SHARD-DONE {host_tag}] {role} s{sid:03d} | decs={sh_decs} ({sh_decs/sh_wall:.1f} dec/s) | "
                    f"macro={len(macros_no_raw)} arr={len(sh_arrival)} | fp32_err={sh_max_fp32:.2e} | {sh_wall:.1f}s",
                    flush=True,
                )
                _try_finalize_role_from_shards(
                    stage_dir, role, len(shards_by_role[role]), len(jobs_by_role[role]), macro_and_floor_h0_only
                )
            finally:
                try:
                    claim_p.unlink()
                except OSError:
                    pass

    for role in roles:
        _try_finalize_role_from_shards(
            stage_dir, role, len(shards_by_role[role]), len(jobs_by_role[role]), macro_and_floor_h0_only
        )

    m_path = stage_dir / "collection_manifest.json"
    all_roles_done = all((stage_dir / f"role_summary_{r}.json").is_file() for r in CHARACTERS)
    if all_roles_done:
        man_lock = stage_dir / ".merge_manifest.lock"
        if _try_acquire_lock(man_lock, stale_sec=600.0):
            try:
                per_role_manifest = {
                    r: json.loads((stage_dir / f"role_summary_{r}.json").read_text(encoding="utf-8"))
                    for r in CHARACTERS
                }
                total_runs = sum(int(v["runs_completed"]) for v in per_role_manifest.values())
                total_wins = sum(int(v["wins"]) for v in per_role_manifest.values())
                total_decs = sum(int(v["total_decisions"]) for v in per_role_manifest.values())
                total_macro = sum(int(v["macro_frames"]) for v in per_role_manifest.values())
                total_fh0 = sum(int(v.get("floor_h0_frames", 0)) for v in per_role_manifest.values())
                total_arr = sum(int(v.get("arrival_tier12k_rows", 0)) for v in per_role_manifest.values())
                max_err = max(float(v["max_float32_logit_recompute_err"]) for v in per_role_manifest.values())
                sum_wall = sum(float(v.get("shard_sum_wall_seconds", v.get("wall_seconds", 0.0))) for v in per_role_manifest.values())
                total_disk_bytes = sum(p.stat().st_size for p in stage_dir.iterdir() if p.is_file())
                manifest = {
                    "schema": "spirelens_whitebox_collection_v2",
                    "mode": mode,
                    "macro_and_floor_h0_only": macro_and_floor_h0_only,
                    "seeds_root": str(eff_seeds_root),
                    "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "precision": "float32_deterministic",
                    "reset_flags": 134216475,
                    "rules_mode": "free",
                    "ux_guard": False,
                    "zero_leakage_audit": zero_leak_info,
                    "total_runs": total_runs,
                    "total_wins": total_wins,
                    "overall_win_rate": round(total_wins / max(1, total_runs), 4),
                    "total_decisions": total_decs,
                    "overall_decisions_per_sec": round(total_decs / max(sum_wall, 1e-6), 1),
                    "total_macro_frames": total_macro,
                    "total_floor_h0_frames": total_fh0,
                    "total_arrival_rows": total_arr,
                    "total_combat_sampled_frames": 0,
                    "max_float32_logit_recompute_err": round(max_err, 9),
                    "total_disk_bytes": total_disk_bytes,
                    "total_disk_mib": round(total_disk_bytes / (1024.0 * 1024.0), 2),
                    "node_sum_wall_seconds": round(sum_wall, 2),
                    "per_role": per_role_manifest,
                }
                m_sha = _atomic_write_bytes(m_path, (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
                manifest["manifest_sha256"] = m_sha
                print(
                    f"[MANIFEST-FINALIZED] {m_path} | runs={total_runs} | macro={total_macro} | "
                    f"floor_h0={total_fh0} | arrival={total_arr} | disk={manifest['total_disk_mib']} MiB | max_err={max_err:.2e}",
                    flush=True,
                )
                return manifest
            finally:
                try:
                    man_lock.unlink()
                except OSError:
                    pass
    if m_path.is_file():
        return json.loads(m_path.read_text(encoding="utf-8"))
    return {
        "mode": mode,
        "status": "PARTIAL_NODE_EXIT",
        "host": host_tag,
        "shards_completed_by_node": claimed_done,
        "node_wall_seconds": round(time.perf_counter() - t_node0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seeds-root", type=Path, default=None, help="Root directory containing P01 seeds/ (defaults to --out-dir)")
    ap.add_argument("--mode", choices=("pilot200", "tier2k", "tier10k", "tier12k"), required=True)
    ap.add_argument("--roles", type=str, default=",".join(CHARACTERS), help="Comma-separated character roles")
    ap.add_argument("--workers", type=int, default=17)
    ap.add_argument("--envs-per-worker", type=int, default=2)
    ap.add_argument("--threads-per-worker", type=int, default=2)
    ap.add_argument("--macro-and-floor-h0-only", action="store_true", help="Skip combat_acts & combat_fork_candidates to keep tier12k ~20 GiB")
    ap.add_argument("--distributed-shards", action="store_true", help="Run multi-node atomic shard queue across concurrent CPU hosts")
    ap.add_argument("--shard-runs", type=int, default=100, help="Runs per atomic shard in --distributed-shards mode")
    ap.add_argument("--finalize-only", action="store_true", help="Merge completed distributed shards without claiming new shards")
    ap.add_argument("--resume", action="store_true", help="Skip roles with verified role_summary_<CHAR>.json on disk")
    ap.add_argument("--recompute-ct-only", action="store_true", help="Recompute split-isolated layer_ct_cov_<CHAR>.npz offline")
    args = ap.parse_args()
    role_tuple = tuple(c.strip().upper() for c in args.roles.split(",") if c.strip())
    for r in role_tuple:
        if r not in CHARACTERS:
            ap.error(f"Unsupported role: {r}")

    if args.recompute_ct_only:
        res = recompute_split_ct_only(args.base, args.out_dir, mode=args.mode, workers=args.workers, roles=role_tuple)
        print(json.dumps({
            "status": "OK_CT_RECOMPUTED",
            "mode": res["mode"],
            "manifest_sha256": res["manifest_sha256"],
            "disk_mib": res["total_disk_mib"],
        }, ensure_ascii=False), flush=True)
        return

    if args.distributed_shards:
        res = run_distributed_shards(
            args.base,
            args.out_dir,
            args.mode,
            workers=args.workers,
            envs_per_worker=args.envs_per_worker,
            threads_per_worker=args.threads_per_worker,
            roles=role_tuple,
            seeds_root=args.seeds_root,
            macro_and_floor_h0_only=args.macro_and_floor_h0_only,
            shard_runs=args.shard_runs,
            finalize_only=args.finalize_only,
        )
        print(json.dumps({"status": res.get("status", "OK"), "summary": {k: v for k, v in res.items() if k != "per_role"}}, ensure_ascii=False), flush=True)
        return

    res = run_collection(
        args.base,
        args.out_dir,
        args.mode,
        workers=args.workers,
        envs_per_worker=args.envs_per_worker,
        threads_per_worker=args.threads_per_worker,
        resume=args.resume,
        roles=role_tuple,
        seeds_root=args.seeds_root,
        macro_and_floor_h0_only=args.macro_and_floor_h0_only,
    )
    print(json.dumps({
        "status": "OK",
        "mode": res["mode"],
        "total_runs": res["total_runs"],
        "overall_win_rate": res["overall_win_rate"],
        "total_macro_frames": res["total_macro_frames"],
        "total_floor_h0_frames": res.get("total_floor_h0_frames", 0),
        "total_arrival_rows": res.get("total_arrival_rows", 0),
        "overall_dec_per_s": res["overall_decisions_per_sec"],
        "max_fp32_err": res["max_float32_logit_recompute_err"],
        "disk_mib": res["total_disk_mib"],
        "wall_seconds": res["wall_seconds"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
