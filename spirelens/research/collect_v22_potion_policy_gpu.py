#!/usr/bin/env python3
"""RadarNet v2.2 Paired 3-Arm Potion-Policy CRN Truth Collector (Single-CUDA-Context GPU Server).

Collects CRN-paired 3-way combat rollouts across all 6 characters without leaking any
v2.1 val/test/blind1000 seeds:
  - Arm 0 (potion_policy=0, nopot):   potions=[] played under SpireNet v2.2
  - Arm 1 (potion_policy=1, natural): potions=P  played under standard SpireNet v2.2
  - Arm 2 (potion_policy=2, all_in):  potions=P  played under SpireNet v2.2 with
      aggressive combat potion commitment (+allin_boost logit on legal combat USE_POTION
      actions, gating pure-block potions on incoming enemy attack and BLOOD_POTION on HP<85%).

Architecture reuses the zero-context-switch central-GPU server + pure-CPU SpireHost
workers from collect_v21_truth_gpu.py.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("KMP_BLOCKTIME", "0")

import argparse
import gc
import gzip
import json
import math
import multiprocessing as mp
from multiprocessing.connection import wait as mp_wait
import queue
import random
import socket
import struct
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

BASE = Path(os.environ.get("STS2_RUNTIME", "runtime")).resolve()
WORK = BASE / "interp-advisor-20261205"
V21 = WORK / "v21"
ADV = BASE / "v22-eval-20261205/spire-advisor-v1.7.4"
FOOL_PY = BASE / "fixed-hosts-1204/spirenet-fool/py/spire"
V22_PY = BASE / "v22-eval-20261205/spirenet-v2.2/py/spire"
if f"{ADV}/server" not in sys.path:
    sys.path.insert(0, f"{ADV}/server")
import spire as _spire_pkg
for _sp in (V22_PY, FOOL_PY):
    if _sp.is_dir() and str(_sp) not in _spire_pkg.__path__:
        _spire_pkg.__path__.append(str(_sp))

HOST_EXE = V21 / "host-bin/v21/SpireHost"
PROFILE = BASE / "original/veteran-profile.json"

CHAR_WEIGHTS: dict[str, Path] = {
    "IRONCLAD": BASE / "v22-eval-20261205/weights/IRONCLAD-s49r4-h18-v97070-ema.pt",
    "SILENT": BASE / "v22-eval-20261205/weights/SILENT-s59r4-h18-v244774-ema.pt",
    "DEFECT": BASE / "v22-eval-20261205/weights/DEFECT-s48d12-h15-v104813-ema.pt",
    "REGENT": BASE / "v22-eval-20261205/weights/REGENT-s58r4-h15-v64618-ema.pt",
    "NECROBINDER": BASE / "v22-eval-20261205/weights/NECROBINDER-s50r4-h12-v107696-ema.pt",
    "FOOL": BASE / "v22-eval-20261205/weights/FOOL-s44fr4-h15-v255133-ema.pt",
}

ACT_ENCOUNTERS: dict[str, dict[str, list[str]]] = {
    "OVERGROWTH": {
        "elites": ["BYGONE_EFFIGY_ELITE", "BYRDONIS_ELITE", "PHROG_PARASITE_ELITE"],
        "bosses": ["CEREMONIAL_BEAST_BOSS", "THE_KIN_BOSS", "VANTOM_BOSS"],
    },
    "UNDERDOCKS": {
        "elites": ["PHANTASMAL_GARDENERS_ELITE", "SKULKING_COLONY_ELITE", "TERROR_EEL_ELITE"],
        "bosses": ["LAGAVULIN_MATRIARCH_BOSS", "SOUL_FYSH_BOSS", "WATERFALL_GIANT_BOSS"],
    },
    "HIVE": {
        "elites": ["DECIMILLIPEDE_ELITE", "ENTOMANCER_ELITE", "INFESTED_PRISMS_ELITE"],
        "bosses": ["KAISER_CRAB_BOSS", "KNOWLEDGE_DEMON_BOSS", "THE_INSATIABLE_BOSS"],
    },
    "GLORY": {
        "elites": ["KNIGHTS_ELITE", "MECHA_KNIGHT_ELITE", "SOUL_NEXUS_ELITE"],
        "bosses": ["AEONGLASS_BOSS", "QUEEN_BOSS", "TEST_SUBJECT_BOSS"],
    },
}
ACT3_BOSSES = ["AEONGLASS_BOSS", "QUEEN_BOSS", "TEST_SUBJECT_BOSS"]

# Verified against STS2 v0.114.0 vocab.json + catalog.json (CombatOnly potions)
SHARED_COMBAT_POTIONS: list[str] = [
    "FIRE_POTION", "BLOCK_POTION", "STRENGTH_POTION", "DEXTERITY_POTION",
    "FLEX_POTION", "SPEED_POTION", "ENERGY_POTION", "SWIFT_POTION",
    "EXPLOSIVE_AMPOULE", "VULNERABLE_POTION", "WEAK_POTION",
    "ATTACK_POTION", "SKILL_POTION", "POWER_POTION",
    "HEART_OF_IRON", "LIQUID_BRONZE", "REGEN_POTION", "POTION_OF_BINDING",
    "DUPLICATOR", "BLESSING_OF_THE_FORGE", "FORTIFIER", "FYSH_OIL",
    "CURE_ALL", "CLARITY", "RADIANT_TINCTURE", "POWDERED_DEMISE",
]

CLASS_COMBAT_POTIONS: dict[str, list[str]] = {
    "IRONCLAD": ["ASHWATER", "SOLDIERS_STEW"],
    "SILENT": ["POISON_POTION", "CUNNING_POTION", "GHOST_IN_A_JAR"],
    "DEFECT": ["FOCUS_POTION", "POTION_OF_CAPACITY", "ESSENCE_OF_DARKNESS"],
    "REGENT": ["STAR_POTION", "KINGS_COURAGE", "COSMIC_CONCOCTION"],
    "NECROBINDER": ["POTION_OF_DOOM", "BONE_BREW", "POT_OF_GHOULS"],
    "FOOL": ["PRECISION_POTION", "BOTTLED_SONG", "CRYSTALLINE_EUPHORIA"],
}

PURE_DEFENSE_POTIONS: frozenset[str] = frozenset({
    "BLOCK_POTION", "FORTIFIER", "SHIP_IN_A_BOTTLE", "GHOST_IN_A_JAR", "LUCKY_TONIC",
})
SKIP_BOOST_POTIONS: frozenset[str] = frozenset({
    "FOUL_POTION", "AMBERGRIS", "DEPRECATED_POTION", "FAIRY_IN_A_BOTTLE", "FRUIT_JUICE",
})

_LEN = struct.Struct("<I")


def init_spire():
    import infer
    from spire.actor import parse_lineup
    from spire.cycle import CycleBan
    from spire.gym import (
        FLAG_DIE_WITH_PARENT,
        MSG_FIGHT_END,
        MSG_FORKED,
        encode_fork_deck,
        msg_type,
        parse_fight_end,
        parse_forked,
        parse_hello,
    )
    from spire.history import PublicHistory
    from spire.proto import ResetCmd, encode_reset, encode_step, parse_frame
    from spire.schema import (
        ActionCol,
        CardCol,
        CreatureCol,
        CreatureKind,
        G,
        IntentCol,
        ItemZone,
        Kind,
        MsgType,
        PotionCol,
        RelicCol,
        Result,
        SeatCol,
        Table,
        Verb,
        Zone,
    )
    from spire.tokenize import Sample, batch_to
    return locals()


def recv_exact_fd(stream, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        chunk = stream.read(n - got)
        if not chunk:
            raise EOFError(f"pipe EOF {got}/{n}")
        mv[got : got + len(chunk)] = chunk
        got += len(chunk)
    return bytes(buf)


def read_pipe_msg(stdout) -> bytes:
    (n,) = _LEN.unpack(recv_exact_fd(stdout, 4))
    return recv_exact_fd(stdout, n)


def recv_exact_sock(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(mv[got:])
        if k == 0:
            raise EOFError(f"sock EOF {got}/{n}")
        got += k
    return bytes(buf)


def read_sock_msg(sock: socket.socket) -> bytes:
    (n,) = _LEN.unpack(recv_exact_sock(sock, 4))
    return recv_exact_sock(sock, n)


def spawn_host_search() -> subprocess.Popen:
    env = os.environ.copy()
    env["DOTNET_ROOT"] = f"{BASE}/dotnet"
    env["SPIREHOST_GAME_DIR"] = str(BASE / "game")
    env["STS2_NOSL_VETERAN_PROFILE"] = str(PROFILE)
    env["LC_ALL"] = "C.UTF-8"
    env["DOTNET_EnableCrashReport"] = "0"
    env["DOTNET_GCConserveMemory"] = "9"
    env["DOTNET_PROCESSOR_COUNT"] = "1"
    env["DOTNET_gcServer"] = "0"
    env["DOTNET_TieredCompilation"] = "0"
    env["DOTNET_TC_QuickJit"] = "0"
    env["DOTNET_EnableWriteXorExecute"] = "0"
    env["LD_LIBRARY_PATH"] = f"{BASE}/runtime-libs/icu73:" + env.get("LD_LIBRARY_PATH", "")
    env.pop("STS2_NOSL_EXPORT_PROFILE", None)
    return subprocess.Popen(
        [str(HOST_EXE), "--serve", "--search", "--game-dir", str(BASE / "game"), "--game-log", "off"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=env,
        bufsize=0,
    )


def make_trackers(m, S):
    tc = m.tok.config
    hist = S["PublicHistory"](m.tok.width) if tc.public_history else None
    cyc_kw: dict[str, Any] = {}
    if getattr(tc, "mask_dominated_potion_discard", False):
        cyc_kw["mask_dominated_potion_discard"] = True
    if getattr(tc, "mask_reward_relic_before_card", False):
        cyc_kw["mask_reward_relic_before_card"] = True
    cyc = S["CycleBan"](m.vocab, commit_select=tc.commit_select, removal=m.removal, mode=tc.rules_mode, **cyc_kw) if tc.cycle_ban else None
    return hist, cyc


def find_allin_potion_boost_rows(frame, vocab, S) -> list[int]:
    """Identify legal combat USE_POTION action rows to boost under all_in (potion_policy=2)."""
    Table, ActionCol, Verb = S["Table"], S["ActionCol"], S["Verb"]
    PotionCol, SeatCol, IntentCol = S["PotionCol"], S["SeatCol"], S["IntentCol"]
    CreatureCol, CreatureKind = S["CreatureCol"], S["CreatureKind"]

    acts = frame.table(Table.ACTIONS)
    if len(acts) == 0:
        return []
    use_verb = int(Verb.USE_POTION)
    pot_action_rows = [i for i in range(len(acts)) if int(acts[i, ActionCol.VERB]) == use_verb]
    if not pot_action_rows:
        return []

    # Check incoming enemy attack damage (to avoid wasting pure-block potions on non-attack turns)
    alive_enemies: set[int] = set()
    creatures = frame.table(Table.CREATURES)
    for r_idx in range(len(creatures)):
        if int(creatures[r_idx, CreatureCol.KIND]) == int(CreatureKind.ENEMY) and int(creatures[r_idx, CreatureCol.HP]) > 0:
            alive_enemies.add(r_idx)
    incoming_attack = 0
    for irow in frame.table(Table.INTENTS):
        owner = int(irow[IntentCol.OWNER_ROW])
        if owner in alive_enemies:
            hits = int(irow[IntentCol.HITS])
            dmg = int(irow[IntentCol.DMG_SEAT0])
            if hits > 0 and dmg > 0:
                incoming_attack += hits * dmg

    seats = frame.table(Table.SEATS)
    hp = int(seats[0, SeatCol.HP]) if len(seats) else 80
    max_hp = max(1, int(seats[0, SeatCol.MAX_HP]) if len(seats) else 80)
    hp_frac = hp / float(max_hp)

    pots = frame.table(Table.POTIONS)
    boost: list[int] = []
    for a_idx in pot_action_rows:
        src_r = int(acts[a_idx, ActionCol.SRC_ROW])
        pname = ""
        if 0 <= src_r < len(pots):
            pid = int(pots[src_r, PotionCol.POTION_ID])
            if pid > 1:
                pname = vocab.name("potion", pid)
        if pname in SKIP_BOOST_POTIONS:
            continue
        if pname in PURE_DEFENSE_POTIONS and incoming_attack <= 0:
            continue
        if pname == "BLOOD_POTION" and hp_frac >= 0.85:
            continue
        boost.append(a_idx)
    return boost


def choose_actions_rpc(
    m,
    frames,
    hists,
    cycs,
    gpu_conn,
    timers: dict[str, float],
    S=None,
    policies: list[int] | None = None,
) -> list[int]:
    t0 = time.perf_counter()
    enc = m.tok.encode_batch(frames, sort=False)
    samples = enc.samples(copy=False)
    boost_rows: list[list[int]] = []
    for i, f in enumerate(frames):
        if hists[i] is not None:
            enc.history[i] = hists[i].observe(f)
        if cycs[i] is not None:
            cycs[i].observe(f, samples[i])
        if policies is not None and policies[i] == 2 and S is not None:
            boost_rows.append(find_allin_potion_boost_rows(f, m.vocab, S))
        else:
            boost_rows.append([])
    n_acts = [int(f.n_actions) for f in frames]
    bcs = [s.ban_cards for s in samples]
    payload = (
        enc.types, enc.raw, enc.rel, enc.edges, enc.cond,
        enc.counts, enc.row0, enc.edge0, enc.history, bcs, n_acts, boost_rows,
    )
    t1 = time.perf_counter()
    timers["tok"] += t1 - t0

    gpu_conn.send(payload)
    acts = gpu_conn.recv()
    t2 = time.perf_counter()
    timers["gpu"] += t2 - t1

    for i, f in enumerate(frames):
        act = acts[i]
        if hists[i] is not None:
            hists[i].record(f, samples[i], act)
        if cycs[i] is not None:
            cycs[i].record(f, act)
    timers["tok"] += time.perf_counter() - t2
    return acts


def extract_state_dict(frame, deck_cache, vocab, S, char_name: str):
    gv = frame.gvals
    G, Table, SeatCol = S["G"], S["Table"], S["SeatCol"]
    CardCol, RelicCol, PotionCol = S["CardCol"], S["RelicCol"], S["PotionCol"]
    Zone, ItemZone = S["Zone"], S["ItemZone"]
    seat = frame.table(Table.SEATS)
    hp = int(seat[0, SeatCol.HP]) if len(seat) else 80
    max_hp = int(seat[0, SeatCol.MAX_HP]) if len(seat) else 80
    gold = int(seat[0, SeatCol.GOLD]) if len(seat) else 0
    pot_slots = int(seat[0, SeatCol.POTION_SLOTS]) if len(seat) else 2
    max_energy = int(seat[0, SeatCol.MAX_ENERGY]) if len(seat) else 3
    act_nm = vocab.name("act", int(gv[G.ACT_ID]))
    boss_nm = vocab.name("encounter", int(gv[G.BOSS_ENCOUNTER])) if int(gv[G.BOSS_ENCOUNTER]) > 1 else ""
    boss2_nm = vocab.name("encounter", int(gv[G.SECOND_BOSS_ENCOUNTER])) if int(gv[G.SECOND_BOSS_ENCOUNTER]) > 1 else ""

    z_deck = int(Zone.DECK)
    agg: dict[tuple[str, int, str], int] = defaultdict(int)
    for row in frame.table(Table.CARDS):
        if int(row[CardCol.ZONE]) == z_deck and int(row[CardCol.SEAT]) == 0 and int(row[CardCol.COUNT]) > 0:
            cname = vocab.name("card", int(row[CardCol.CARD_ID]))
            upg = int(row[CardCol.UPGRADE_LEVEL])
            eid = int(row[CardCol.ENCHANT_ID])
            ename = vocab.name("enchantment", eid) if eid > 1 else ""
            agg[(cname, upg, ename)] += int(row[CardCol.COUNT])
    deck = [[c, u, e, n] for (c, u, e), n in sorted(agg.items())]
    if not deck and deck_cache:
        deck = [list(x) for x in deck_cache]

    relics = sorted(
        [vocab.name("relic", int(r[RelicCol.RELIC_ID])), int(r[RelicCol.COUNTER])]
        for r in frame.table(Table.RELICS)
        if int(r[RelicCol.ZONE]) == int(ItemZone.OWNED) and int(r[RelicCol.SEAT]) == 0
    )
    potions = sorted(
        vocab.name("potion", int(r[PotionCol.POTION_ID]))
        for r in frame.table(Table.POTIONS)
        if int(r[PotionCol.ZONE]) == int(ItemZone.OWNED) and int(r[PotionCol.SEAT]) == 0
    )
    return {
        "character": char_name,
        "ascension": int(gv[G.ASCENSION]),
        "act_name": act_nm,
        "act_index": int(gv[G.ACT_INDEX]),
        "act_floor": int(gv[G.ACT_FLOOR]),
        "total_floor": int(gv[G.TOTAL_FLOOR]),
        "boss_encounter": boss_nm,
        "second_boss_encounter": boss2_nm,
        "hp": hp,
        "max_hp": max_hp,
        "gold": gold,
        "potion_slots": pot_slots,
        "max_energy": max(1, max_energy),
        "combats_won": int(gv[G.COMBATS_WON]),
        "elites_won": int(gv[G.ELITES_WON]),
        "bosses_won": int(gv[G.BOSSES_WON]),
        "deck": deck,
        "relics": relics,
        "potions": potions,
    }, deck


def run_fork_deck_batch(
    proc,
    step_id: int,
    jobs: list[tuple[dict[str, Any], tuple[int, ...], int]],
    m,
    S,
    sock_path: str,
    gpu_conn,
    timers: dict[str, float],
    chunk_max_children: int = 64,
    max_decisions: int = 240,
) -> list[dict[str, Any]]:
    out_all: list[dict[str, Any]] = []
    idx = 0
    while idx < len(jobs):
        sub_jobs = []
        n_ch = 0
        while idx < len(jobs):
            k_i = len(jobs[idx][1])
            if sub_jobs and n_ch + k_i > chunk_max_children:
                break
            sub_jobs.append(jobs[idx])
            n_ch += k_i
            idx += 1

        t_f0 = time.perf_counter()
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if os.path.exists(sock_path):
            os.unlink(sock_path)
        srv.bind(sock_path)
        srv.listen(256)
        srv.settimeout(120.0)

        total_ch = 0
        for tag, (spec, seeds, _pol) in enumerate(sub_jobs):
            msg = S["encode_fork_deck"](step_id, seeds, tag, sock_path, spec, flags=S["FLAG_DIE_WITH_PARENT"])
            proc.stdin.write(msg)
            proc.stdin.flush()
            ack = read_pipe_msg(proc.stdout)
            if S["msg_type"](ack) != S["MSG_FORKED"]:
                srv.close()
                raise RuntimeError(f"FORK_DECK failed tag={tag} mt={S['msg_type'](ack)} spec={spec}")
            fk = S["parse_forked"](ack)
            total_ch += len(fk.pids)

        children = []
        for _ in range(total_ch):
            conn, _ = srv.accept()
            conn.settimeout(120.0)
            h = S["parse_hello"](read_sock_msg(conn))
            r0 = read_sock_msg(conn)
            hist, cyc = make_trackers(m, S)
            children.append({
                "conn": conn, "tag": h.tag, "pos": h.index,
                "policy": sub_jobs[h.tag][2],
                "hist": hist, "cyc": cyc, "prev": None,
                "raw": r0, "mt": S["msg_type"](r0), "done": False, "steps": 0, "res": None,
            })
        srv.close()
        if os.path.exists(sock_path):
            os.unlink(sock_path)
        timers["host"] += time.perf_counter() - t_f0

        while True:
            t_p0 = time.perf_counter()
            active = []
            for ch in children:
                if ch["done"]:
                    continue
                if ch["mt"] == S["MSG_FIGHT_END"]:
                    fe = S["parse_fight_end"](ch["raw"])
                    s0 = fe.seats[0]
                    ch["res"] = (int(fe.outcome), int(s0.hp_fork), int(s0.hp_end), int(s0.potions_used))
                    ch["done"] = True
                    try: ch["conn"].close()
                    except OSError: pass
                elif ch["mt"] == int(S["MsgType"].OBS):
                    f = S["parse_frame"](ch["raw"])
                    if f.elided and ch["prev"] is not None:
                        f.resolve_elided(ch["prev"])
                    ch["prev"] = f
                    if ch["steps"] >= max_decisions:
                        ch["res"] = (3, 80, 0, 0)
                        ch["done"] = True
                        try: ch["conn"].close()
                        except OSError: pass
                    else:
                        active.append((ch, f))
                else:
                    ch["res"] = (4, 80, 0, 0)
                    ch["done"] = True
                    try: ch["conn"].close()
                    except OSError: pass
            timers["tok"] += time.perf_counter() - t_p0

            if not active:
                break
            frames = [f for _, f in active]
            hists = [ch["hist"] for ch, _ in active]
            cycs = [ch["cyc"] for ch, _ in active]
            pols = [ch["policy"] for ch, _ in active]
            acts = choose_actions_rpc(m, frames, hists, cycs, gpu_conn, timers, S=S, policies=pols)

            t_h0 = time.perf_counter()
            for (ch, f), act in zip(active, acts):
                ch["steps"] += 1
                ch["conn"].sendall(S["encode_step"](f.step_id, act))
            for ch, _f in active:
                r_next = read_sock_msg(ch["conn"])
                ch["raw"] = r_next
                ch["mt"] = S["msg_type"](r_next)
            timers["host"] += time.perf_counter() - t_h0

        by_tag: list[list[tuple[int, tuple[int, int, int, int]]]] = [[] for _ in sub_jobs]
        for ch in children:
            by_tag[ch["tag"]].append((ch["pos"], ch["res"]))
        for lst in by_tag:
            lst.sort(key=lambda x: x[0])
            outs = [r[0] for _, r in lst]
            hp_fork = lst[0][1][1] if lst else 80
            hp_ends = [r[2] for _, r in lst]
            pots = [r[3] for _, r in lst]
            out_all.append({"hp_fork": hp_fork, "outcome_k": outs, "hp_end_k": hp_ends, "pots_used_k": pots})

    return out_all


def _collect_one_shard(task, m, S, valid_pot_pool: list[str], chars, gpu_conn):
    shard_id, seed_items, char_name, out_shard_path_str, chunk_max_children, k_crn = task
    out_path = Path(out_shard_path_str)
    if out_path.is_file():
        return {"shard_id": shard_id, "skipped": True, "n_seeds": len(seed_items), "n_records": 0, "n_fights": 0, "wall_s": 0.0}

    rflags = int(m.reset_flags)
    vocab = m.vocab
    G, Kind = S["G"], S["Kind"]
    macro_kinds = {int(Kind.MAP), int(Kind.CARD_REWARD), int(Kind.SHOP), int(Kind.REST), int(Kind.EVENT)}

    proc = spawn_host_search()
    tmpdir = tempfile.mkdtemp(prefix=f"v22p_{char_name.lower()}_s{shard_id}_")
    sock_path = os.path.join(tmpdir, "fk.sock")

    records: list[dict[str, Any]] = []
    n_fights = 0
    timers = {"host": 0.0, "tok": 0.0, "gpu": 0.0}
    t0 = time.perf_counter()

    try:
        for item in seed_items:
            seed_int = int(item["reset_int"])
            split = str(item["split"])
            rng = random.Random(seed_int ^ 0x517CC1B7)

            rcmd = S["ResetCmd"](characters=chars, ascension=10, seed=seed_int, flags=rflags, max_decisions=20_000)
            proc.stdin.write(S["encode_reset"](rcmd))
            proc.stdin.flush()

            hist, cyc = make_trackers(m, S)
            prev = None
            deck_cache: list[list[Any]] = []
            probed_slots: set[tuple[int, int]] = set()
            steps = 0

            while steps < 2400:
                th = time.perf_counter()
                raw = read_pipe_msg(proc.stdout)
                timers["host"] += time.perf_counter() - th
                mt = S["msg_type"](raw)
                if mt != int(S["MsgType"].OBS):
                    break

                f = S["parse_frame"](raw)
                if f.elided and prev is not None:
                    f.resolve_elided(prev)
                prev = f

                gv = f.gvals
                kind_v = int(f.kind)
                act_idx = int(gv[G.ACT_INDEX])
                act_nm = vocab.name("act", int(gv[G.ACT_ID]))
                act_fl = int(gv[G.ACT_FLOOR])

                if kind_v in macro_kinds:
                    _, deck_cache = extract_state_dict(f, deck_cache, vocab, S, char_name)

                if kind_v == int(Kind.COMBAT) and act_nm in ACT_ENCOUNTERS and (act_idx, 0) not in probed_slots:
                    target_fl = (3, 6, 9)[(seed_int + act_idx) % 3] if act_idx == 2 else (4, 7, 10)[(seed_int + act_idx) % 3]
                    if act_fl >= target_fl:
                        probed_slots.add((act_idx, 0))
                        base_st, deck_cache = extract_state_dict(f, deck_cache, vocab, S, char_name)
                        base_sid = f"v22p_{char_name[:2]}_{seed_int}_a{act_idx}_f{act_fl}"
                        cur_elites = ACT_ENCOUNTERS[act_nm]["elites"]
                        cur_bosses = ACT_ENCOUNTERS[act_nm]["bosses"]
                        e0_i = (seed_int + act_idx) % len(cur_elites)
                        el_pick1 = cur_elites[e0_i]
                        el_pick2 = cur_elites[(e0_i + 1) % len(cur_elites)]
                        bo_pick = base_st["boss_encounter"] if base_st["boss_encounter"] in cur_bosses else cur_bosses[(seed_int + act_idx) % len(cur_bosses)]
                        a3_pick = ACT3_BOSSES[(seed_int + act_idx) % len(ACT3_BOSSES)]
                        third_enc = bo_pick if (act_idx != 1 or rng.random() < 0.70) else a3_pick
                        pair_encs = [el_pick1, el_pick2, third_enc]

                        # Choose realistic combat potion belt (natural if >=1 usable combat potion, else injected 1-2)
                        nat_usable = [p for p in base_st["potions"] if p not in SKIP_BOOST_POTIONS]
                        max_slots = max(1, min(3, int(base_st.get("potion_slots", 2))))
                        if nat_usable:
                            belt = sorted(nat_usable[:max_slots])
                            belt_source = "natural"
                        else:
                            n_inj = 2 if (max_slots >= 2 and rng.random() < 0.65) else 1
                            belt = sorted(rng.choices(valid_pot_pool, k=n_inj))
                            belt_source = "injected"

                        # 50% natural HP, 50% bruised mid-act HP so lethal-save and HP-save contrasts are both rich
                        max_hp = max(10, int(base_st["max_hp"]))
                        nat_hp = max(1, int(base_st["hp"]))
                        if rng.random() < 0.50:
                            hp_use = max(12, min(nat_hp, int(round(max_hp * rng.uniform(0.42, 0.72)))))
                        else:
                            hp_use = nat_hp

                        crn_base = (seed_int ^ (act_idx * 0x9E3779B9) ^ (act_fl * 0x85EBCA6B) ^ 0x22222222) & 0x7FFFFFFF
                        pgid = f"{base_sid}_ppg"
                        nat_sid = f"{pgid}_nat"

                        batch_jobs: list[tuple[dict[str, Any], tuple[int, ...], int]] = []
                        rec_templates: list[dict[str, Any]] = []
                        job_targets: list[tuple[int, str]] = []

                        arm_defs = [
                            (0, f"{pgid}_nopot", "v22_pot_nopot", [], nat_sid),
                            (1, nat_sid, "v22_pot_natural", belt, None),
                            (2, f"{pgid}_allin", "v22_pot_allin", belt, nat_sid),
                        ]
                        for pol_id, sid, cf_t, arm_pots, bid in arm_defs:
                            st_c = dict(base_st)
                            st_c["hp"] = hp_use
                            st_c["potions"] = list(arm_pots)
                            st_c["state_id"] = sid
                            st_c["split"] = split
                            st_c["seed_int"] = seed_int
                            st_c["cf_type"] = cf_t
                            st_c["potion_policy"] = pol_id
                            st_c["potion_policy_group_id"] = pgid
                            st_c["belt_source"] = belt_source
                            if bid is not None:
                                st_c["base_state_id"] = bid
                            st_c["targets"] = {}
                            rec_i = len(rec_templates)
                            rec_templates.append(st_c)

                            for ei_off, enc_nm in enumerate(pair_encs):
                                spec = {
                                    "encounter": enc_nm,
                                    "hp": hp_use,
                                    "potions": list(arm_pots),
                                }
                                seeds_k = tuple(crn_base + 5000 + ei_off * 32 + j for j in range(k_crn))
                                batch_jobs.append((spec, seeds_k, pol_id))
                                job_targets.append((rec_i, enc_nm))

                        results = run_fork_deck_batch(
                            proc, f.step_id, batch_jobs, m, S, sock_path,
                            gpu_conn, timers, chunk_max_children=chunk_max_children,
                        )
                        for (rec_i, enc_nm), res_d in zip(job_targets, results):
                            rec_templates[rec_i]["targets"][enc_nm] = res_d
                            n_fights += len(res_d["outcome_k"])
                        records.extend(rec_templates)
                        if (2, 0) in probed_slots:
                            break

                act = choose_actions_rpc(m, [f], [hist], [cyc], gpu_conn, timers)[0]
                th = time.perf_counter()
                proc.stdin.write(S["encode_step"](f.step_id, act))
                proc.stdin.flush()
                timers["host"] += time.perf_counter() - th
                steps += 1
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            try: proc.kill()
            except Exception: pass
        try:
            if os.path.exists(sock_path): os.unlink(sock_path)
            os.rmdir(tmpdir)
        except Exception:
            pass

    tmp = out_path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as gz:
        for r in records:
            gz.write(json.dumps(r, separators=(",", ":")) + "\n")
    os.replace(tmp, out_path)

    # Compute local contrast summary for immediate telemetry
    groups: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for r in records:
        groups[r["potion_policy_group_id"]][int(r["potion_policy"])] = r
    arm_stats = {0: [0.0, 0.0, 0.0, 0], 1: [0.0, 0.0, 0.0, 0], 2: [0.0, 0.0, 0.0, 0]}  # pd, surv_hp, pots, n
    for g in groups.values():
        if not all(k in g for k in (0, 1, 2)):
            continue
        for enc_nm in g[1]["targets"]:
            if enc_nm not in g[0]["targets"] or enc_nm not in g[2]["targets"]:
                continue
            for pol in (0, 1, 2):
                t = g[pol]["targets"][enc_nm]
                outs = t["outcome_k"]
                valid = [j for j, o in enumerate(outs) if o in (1, 2)]
                if not valid:
                    continue
                pd = sum(1 for j in valid if outs[j] == 2) / len(valid)
                pots_m = sum(t["pots_used_k"][j] for j in valid) / len(valid)
                surv = [max(0, int(t["hp_fork"]) - int(t["hp_end_k"][j])) for j in valid if outs[j] == 1]
                sh = (sum(surv) / len(surv)) if surv else float(t["hp_fork"])
                arm_stats[pol][0] += pd
                arm_stats[pol][1] += sh
                arm_stats[pol][2] += pots_m
                arm_stats[pol][3] += 1

    wall = time.perf_counter() - t0
    return {
        "shard_id": shard_id,
        "skipped": False,
        "n_seeds": len(seed_items),
        "n_records": len(records),
        "n_fights": n_fights,
        "wall_s": round(wall, 1),
        "arm_stats": arm_stats,
    }


def _cpu_worker_loop(worker_id: int, char_name: str, weights_path: str, task_q, result_q, gpu_conn):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    S = init_spire()
    m = S["infer"].load_model(weights_path, device=torch.device("cpu"), weights="ema", rules_mode="free", vocab_dir=str(ADV / "vocab"))
    try:
        m.net = None  # type: ignore[assignment]
        gc.collect()
    except Exception:
        pass

    pot_idx = m.vocab["potion"].index
    raw_pool = list(SHARED_COMBAT_POTIONS) + list(CLASS_COMBAT_POTIONS.get(char_name.upper(), []))
    valid_pot_pool = [p for p in raw_pool if p in pot_idx]
    chars = S["parse_lineup"](char_name, m.vocab)

    while True:
        task = task_q.get()
        if task is None:
            break
        try:
            res = _collect_one_shard(task, m, S, valid_pot_pool, chars, gpu_conn)
            result_q.put(res)
        except Exception as e:
            result_q.put({
                "shard_id": task[0], "skipped": False, "error": repr(e),
                "n_seeds": len(task[1]), "n_records": 0, "n_fights": 0, "wall_s": 0.0,
            })

    try:
        gpu_conn.send(None)
        gpu_conn.close()
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--char", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-test", type=int, default=25)
    ap.add_argument("--n-val", type=int, default=20)
    ap.add_argument("--n-train", type=int, default=55)
    ap.add_argument("--k-crn", type=int, default=8)
    ap.add_argument("--allin-boost", type=float, default=5.0)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--shard-size", type=int, default=2)
    ap.add_argument("--chunk-max-children", type=int, default=72)
    ap.add_argument("--max-gpu-batch", type=int, default=512)
    ap.add_argument("--coalesce-ms", type=float, default=2.0)
    ap.add_argument("--shard-prefix", default="v22p")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    char_u = args.char.upper()
    weights_path = str(CHAR_WEIGHTS[char_u])

    mf = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in mf["seeds"]:
        by_split[str(s["split"])].append(s)
    seeds = (
        by_split["test"][: max(0, args.n_test)]
        + by_split["val"][: max(0, args.n_val)]
        + by_split["train"][: max(0, args.n_train)]
    )

    out_dir = Path(args.out_dir)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    n_shards = math.ceil(len(seeds) / args.shard_size)
    tasks = []
    skipped_pre = 0
    for sid in range(n_shards):
        chunk = seeds[sid * args.shard_size : (sid + 1) * args.shard_size]
        out_p = shards_dir / f"{args.shard_prefix}_{sid:04d}.jsonl.gz"
        if out_p.is_file():
            skipped_pre += 1
            continue
        tasks.append((sid, chunk, char_u, str(out_p), int(args.chunk_max_children), int(args.k_crn)))

    dev = torch.device(args.device)
    S = init_spire()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    m_gpu = S["infer"].load_model(weights_path, device=dev, weights="ema", rules_mode="free", vocab_dir=str(ADV / "vocab"))
    net = m_gpu.net
    batch_to = S["batch_to"]
    SampleCls = S["Sample"]
    tok_gpu = m_gpu.tok
    max_gpu_batch = int(args.max_gpu_batch)
    coalesce_s = float(args.coalesce_ms) / 1000.0
    use_amp = dev.type == "cuda"
    allin_boost = float(args.allin_boost)

    n_workers = min(int(args.workers), max(1, len(tasks))) if tasks else 0
    print(
        f"[V2.2 POT-POLICY GPU] char={char_u} | seeds={len(seeds)} (te={args.n_test}/va={args.n_val}/tr={args.n_train}) | "
        f"k_crn={args.k_crn} boost=+{allin_boost} | todo={len(tasks)}/{n_shards} workers={n_workers} dev={dev}",
        flush=True,
    )

    t_start = time.perf_counter()
    done_shards = skipped_pre
    done_seeds = skipped_pre * args.shard_size
    active_seeds = 0
    tot_recs = 0
    tot_fights = 0
    n_errors = 0
    gpu_calls = 0
    gpu_frames = 0
    gpu_fwd_s = 0.0
    agg_arms = {0: [0.0, 0.0, 0.0, 0], 1: [0.0, 0.0, 0.0, 0], 2: [0.0, 0.0, 0.0, 0]}
    last_hb = t_start

    if tasks:
        ctx = mp.get_context("spawn")
        task_q = ctx.Queue()
        result_q = ctx.Queue()
        for tk in tasks:
            task_q.put(tk)
        for _ in range(n_workers):
            task_q.put(None)

        srv_conns = []
        procs = []
        for wid in range(n_workers):
            parent_conn, child_conn = ctx.Pipe(duplex=True)
            p = ctx.Process(
                target=_cpu_worker_loop,
                args=(wid, char_u, weights_path, task_q, result_q, child_conn),
            )
            p.start()
            child_conn.close()
            srv_conns.append(parent_conn)
            procs.append(p)

        def drain_results():
            nonlocal done_shards, done_seeds, active_seeds, tot_recs, tot_fights, n_errors
            while True:
                try:
                    res = result_q.get_nowait()
                except queue.Empty:
                    break
                done_shards += 1
                done_seeds += res["n_seeds"]
                if res.get("error"):
                    n_errors += 1
                elif not res["skipped"]:
                    active_seeds += res["n_seeds"]
                    tot_recs += res["n_records"]
                    tot_fights += res["n_fights"]
                    if "arm_stats" in res:
                        for pol in (0, 1, 2):
                            for k_i in range(4):
                                agg_arms[pol][k_i] += res["arm_stats"][pol][k_i]
                el = time.perf_counter() - t_start
                f_rate = tot_fights / max(1e-6, el)
                s_rate = active_seeds / max(1e-6, el)
                rem_seeds = max(0, len(seeds) - done_seeds)
                eta_m = (rem_seeds / max(1e-6, s_rate)) / 60.0 if s_rate > 0 else 0.0
                if done_shards == skipped_pre + 1 or done_shards % 4 == 0 or done_shards == n_shards or res.get("error"):
                    print(
                        f"[PROGRESS] {char_u} {done_shards}/{n_shards} shards | seeds={done_seeds}/{len(seeds)} | "
                        f"recs={tot_recs} fights={tot_fights} ({f_rate:.1f} f/s) err={n_errors} | "
                        f"el={el/60:.1f}m ETA={eta_m:.1f}m",
                        flush=True,
                    )

        def unpack_samples(payload):
            ty, raw, rel, ed, cond, counts, row0, edge0, hist, bcs, n_acts, boosts = payload
            r = row0.tolist()
            e = edge0.tolist()
            cl = counts.tolist()
            samps = [
                SampleCls(
                    ty[r[i]:r[i + 1]], raw[r[i]:r[i + 1]], rel[r[i]:r[i + 1]],
                    ed[e[i]:e[i + 1]], cond[i], (c[0], c[1], c[2], c[3]), hist[i],
                    bcs[i],
                )
                for i, c in enumerate(cl)
            ]
            return samps, n_acts, boosts

        active_conns = list(srv_conns)
        with torch.inference_mode():
            while active_conns:
                ready = mp_wait(active_conns, timeout=0.05)
                if not ready:
                    drain_results()
                    now = time.perf_counter()
                    if now - last_hb >= 15.0:
                        el = now - t_start
                        print(f"[HEARTBEAT] {char_u} el={el:.0f}s | workers={len(active_conns)} frames={gpu_frames} done={done_shards}/{n_shards} fights={tot_fights}", flush=True)
                        last_hb = now
                    continue

                pending_conns = []
                flat_samples = []
                flat_n_acts = []
                flat_boosts = []
                slices = []

                def accept_ready(rlist):
                    for conn in rlist:
                        try:
                            req = conn.recv()
                        except EOFError:
                            if conn in active_conns:
                                active_conns.remove(conn)
                            conn.close()
                            continue
                        if req is None:
                            if conn in active_conns:
                                active_conns.remove(conn)
                            conn.close()
                            continue
                        samps, n_acts, boosts = unpack_samples(req)
                        lo = len(flat_samples)
                        flat_samples.extend(samps)
                        flat_n_acts.extend(n_acts)
                        flat_boosts.extend(boosts)
                        pending_conns.append(conn)
                        slices.append((lo, len(flat_samples)))

                accept_ready(ready)

                if flat_samples and len(flat_samples) < max_gpu_batch and len(pending_conns) < len(active_conns):
                    t_dead = time.perf_counter() + coalesce_s
                    while len(flat_samples) < max_gpu_batch and len(pending_conns) < len(active_conns):
                        rem_t = t_dead - time.perf_counter()
                        if rem_t <= 0:
                            break
                        rem_conns = [c for c in active_conns if c not in pending_conns]
                        if not rem_conns:
                            break
                        more = mp_wait(rem_conns, timeout=rem_t)
                        if not more:
                            break
                        accept_ready(more)

                if flat_samples:
                    batch = tok_gpu.collate(flat_samples, pin_memory=use_amp)
                    tf0 = time.perf_counter()
                    batch_t = batch_to(batch, dev, non_blocking=use_amp)
                    if use_amp:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            out = net(batch_t)
                    else:
                        out = net(batch_t)
                    logits_np = out["logits"].float().cpu().numpy()
                    gpu_fwd_s += time.perf_counter() - tf0
                    gpu_calls += 1
                    gpu_frames += len(flat_samples)

                    # Apply all_in combat potion logit boost before argmax
                    for i, b_rows in enumerate(flat_boosts):
                        if b_rows:
                            na = flat_n_acts[i]
                            for r_idx in b_rows:
                                if 0 <= r_idx < na:
                                    logits_np[i, r_idx] += allin_boost

                    all_acts = [int(np.argmax(logits_np[i, :na])) for i, na in enumerate(flat_n_acts)]
                    for conn, (lo, hi) in zip(pending_conns, slices):
                        try:
                            conn.send(all_acts[lo:hi])
                        except BrokenPipeError:
                            if conn in active_conns:
                                active_conns.remove(conn)
                            conn.close()

                drain_results()
                now = time.perf_counter()
                if now - last_hb >= 15.0:
                    el = now - t_start
                    print(
                        f"[HEARTBEAT] {char_u} el={el:.0f}s | frames={gpu_frames} ({gpu_frames/max(1e-6,el):.0f} fr/s) "
                        f"done={done_shards}/{n_shards} fights={tot_fights} ({tot_fights/max(1e-6,el):.1f} f/s)",
                        flush=True,
                    )
                    last_hb = now

        for p in procs:
            p.join(timeout=30)
        drain_results()

    arm_summary = {}
    for pol, name in ((0, "nopot"), (1, "natural"), (2, "all_in")):
        n_e = max(1, int(agg_arms[pol][3]))
        arm_summary[name] = {
            "n_triples": int(agg_arms[pol][3]),
            "mean_p_death": round(agg_arms[pol][0] / n_e, 4),
            "mean_surv_hp_loss": round(agg_arms[pol][1] / n_e, 2),
            "mean_pots_used": round(agg_arms[pol][2] / n_e, 4),
        }

    wall_all = time.perf_counter() - t_start
    summary = {
        "version": "v2.2-potion-policy-gpu",
        "character": char_u,
        "n_seeds": len(seeds),
        "k_crn": args.k_crn,
        "allin_boost": allin_boost,
        "new_records": tot_recs,
        "new_fights": tot_fights,
        "n_errors": n_errors,
        "wall_seconds": round(wall_all, 1),
        "fights_per_sec": round(tot_fights / max(1e-6, wall_all), 2),
        "arm_contrast": arm_summary,
    }
    (out_dir / "collection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
