#!/usr/bin/env python3
"""RadarNet v2.1 + ArrivalHPHead v2.1 Unified Strict-CRN Truth Collector (Inspire Free CPU).

Paired sampling and target definitions:
  - M1 (hp_ladder_crn): 5-rung HP ladder {25%, 45%, 65%, 85%, 100%} on same state with identical
    CRN seeds across current-act elites/hard-normals/bosses (K=8) + Act-3 bosses (K=16).
  - M2 (upgrade_crn): Paired (base, upgrade_card) with identical CRN seeds (K=10) via isolated
    DeckFork v2.1 'upgrade_cards' (preserving Enchantments), targeting cost-drop + non-Damage/Block
    var cards + core + basic/multi-copy cards across ALL 6 characters.
  - M3 (relic_crn + synergy_quartet + arrival_shards): True paired CRN relic deltas (K=10),
    curated 6-char singleplayer 2-card synergy quartets (K=12), and full 8-feature DAG arrival
    trajectories for ArrivalHPHead (30k+ rows per non-Ironclad character).
  - Zero-cost D5: Every target saves full outcome_k, hp_fork, hp_end_k, pots_used_k so training
    directly derives the 7th head exp_rem_hp_frac = E[1[win] * hp_end / max_hp].
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("KMP_BLOCKTIME", "0")

import argparse
import gzip
import json
import math
import multiprocessing as mp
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

BASE = Path(os.environ["STS2_RUNTIME"]).resolve()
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
HARD_NORMALS_PATH = WORK / "data/m2_scan/hard_normals_12.json"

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

COMBAT_RELIC_CANDIDATES = [
    "ANCHOR", "VAJRA", "BAG_OF_PREPARATION", "SWORD_OF_JADE", "HISTORY_COURSE",
    "POLLINOUS_CORE", "BYRDINE", "PAPER_PHROG", "ORICHALCUM", "LANTERN",
    "PEN_NIB", "CAPTAINS_WHEEL", "HORN_CLEAT", "AKABEKO", "ODDLY_SMOOTH_STONE",
    "SHURIKEN", "KUNAI", "CALIPERS", "INCENSE_BURNER", "TUNGSTEN_ROD",
    "TORII", "BAG_OF_MARBLES", "CENTENNIAL_PUZZLE", "ORNAMENTAL_FAN",
    "RED_SKULL", "MEAT_ON_THE_BONE", "SELF_FORMING_CLAY", "CHARONS_ASHES",
    "MUMMIFIED_HAND", "PAPER_KRANE", "POCKETWATCH", "GAMBLING_CHIP",
    "BLOOD_VIAL", "MERCURY_HOURGLASS", "PANTOGRAPH", "RAZOR_TOOTH",
    "KUSARIGAMA", "TUNING_FORK", "INTIMIDATING_HELMET", "DAUGHTER_OF_THE_WIND",
]

# Verified singleplayer STS2 synergy pairs across ALL 6 characters (filtered against pool_cards at runtime)
CURATED_SYNERGY_BY_CHAR: dict[str, list[tuple[str, str]]] = {
    "IRONCLAD": [
        ("BARRICADE", "IMPERVIOUS"), ("BARRICADE", "BODY_SLAM"), ("BARRICADE", "UNMOVABLE"),
        ("DARK_EMBRACE", "FEEL_NO_PAIN"), ("DARK_EMBRACE", "SECOND_WIND"), ("DARK_EMBRACE", "FIEND_FIRE"),
        ("FEEL_NO_PAIN", "SECOND_WIND"), ("FEEL_NO_PAIN", "JUGGERNAUT"), ("DEMON_FORM", "SWORD_BOOMERANG"),
        ("DEMON_FORM", "WHIRLWIND"), ("INFLAME", "TWIN_STRIKE"), ("RUPTURE", "BLOODLETTING"),
        ("RUPTURE", "HEMOKINESIS"), ("OFFERING", "WHIRLWIND"), ("CRUELTY", "UPPERCUT"),
        ("ONE_TWO_PUNCH", "BLUDGEON"), ("BURNING_PACT", "DARK_EMBRACE"), ("PACTS_END", "FIEND_FIRE"),
    ],
    "SILENT": [
        ("ACCURACY", "BLADE_DANCE"), ("ACCURACY", "CLOAK_AND_DAGGER"), ("NOXIOUS_FUMES", "CATALYST"),
        ("DEADLY_POISON", "CATALYST"), ("AFTER_IMAGE", "BLADE_DANCE"), ("FOOTWORK", "BACKFLIP"),
        ("WELL_LAID_PLANS", "WRAITH_FORM"), ("ACROBATICS", "TACTICIAN"), ("CALCULATED_GAMBLE", "REFLEX"),
        ("BURST", "CATALYST"), ("ENVENOM", "BLADE_DANCE"), ("ADDER", "CATALYST"),
        ("BUBBLE_BUBBLE", "NOXIOUS_FUMES"), ("INFINITE_BLADES", "ACCURACY"), ("PHANTOM_BLADES", "BLADE_DANCE"),
    ],
    "DEFECT": [
        ("DEFRAGMENT", "GLACIER"), ("DEFRAGMENT", "BALL_LIGHTNING"), ("CAPACITOR", "CONSUME"),
        ("ELECTRODYNAMICS", "TEMPEST"), ("LOOP", "DARKNESS"), ("ECHO_FORM", "GLACIER"),
        ("CREATIVE_AI", "HEATSINKS"), ("ALL_FOR_ONE", "CLAW"), ("SKIM", "TURBO"),
        ("BARRAGE", "CAPACITOR"), ("COOLHEADED", "DEFRAGMENT"), ("CHILL", "BLIZZARD"),
        ("COMPILE_DRIVER", "BALL_LIGHTNING"), ("BEAM_CELL", "CLAW"), ("MULTI_CAST", "DARKNESS"),
    ],
    "REGENT": [
        ("ROYAL_RESONANCE", "GLOW"), ("SOVEREIGN_BLADE", "FORGE_AHEAD"), ("BEATING_REMORSE", "COSMIC_INDIFFERENCE"),
        ("SHINING_STRIKE", "SOLAR_STRIKE"), ("GATHER_LIGHT", "GUIDING_STAR"), ("ORBIT", "GLOW"),
        ("GENESIS", "SOLAR_STRIKE"), ("MONARCHS_GAZE", "SOVEREIGN_BLADE"), ("THE_SMITH", "SOVEREIGN_BLADE"),
        ("CONQUEROR", "SOVEREIGN_BLADE"), ("ALIGNMENT", "GLOW"), ("PHOTON_CUT", "GUIDING_STAR"),
    ],
    "NECROBINDER": [
        ("DEATHS_DOOR", "REAP"), ("BONE_SHARDS", "DIRGE"), ("SOUL_STORM", "REAP"),
        ("DOOM_AND_GLOOM", "SOUL_STORM"), ("UNLEASH", "DIRGE"), ("PULL_AGG", "BONE_SHARDS"),
        ("DEMESNE", "DIRGE"), ("REANIMATE", "DIRGE"), ("NECRO_MASTERY", "REAP"),
        ("GRAVE_WARDEN", "DIRGE"), ("BANSHEES_CRY", "REAP"), ("SCOURGE", "REAP"),
    ],
    "FOOL": [
        ("JEST", "SORROWFUL_STRIKE"), ("QUIVER", "TWIN_SHOT"), ("OPTIMISM", "JEST"),
        ("SADNESS", "SORROWFUL_STRIKE"), ("PRIDE", "TWIN_SHOT"), ("JOY", "JEST"),
        ("CONCOCT", "QUIVER"), ("VOLLEY", "QUIVER"), ("GLEE", "JEST"),
    ],
}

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
        G,
        ItemZone,
        Kind,
        MapEdgeCol,
        MapNodeCol,
        MapNodeFlag,
        MsgType,
        PotionCol,
        RelicCol,
        Result,
        SeatCol,
        Table,
        Verb,
        Zone,
    )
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


def choose_actions(m, frames, hists, cycs) -> list[int]:
    enc = m.tok.encode_batch(frames, sort=False)
    samples = enc.samples()
    for i, f in enumerate(frames):
        if hists[i] is not None:
            enc.history[i] = hists[i].observe(f)
        if cycs[i] is not None:
            cycs[i].observe(f, samples[i])
    batch = m.tok.collate_encoded(enc, 0, len(frames))
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        out = m.net(batch)
    logits_np = out["logits"].float().numpy()
    acts = []
    for i, f in enumerate(frames):
        act = int(np.argmax(logits_np[i, : f.n_actions]))
        if hists[i] is not None:
            hists[i].record(f, samples[i], act)
        if cycs[i] is not None:
            cycs[i].record(f, act)
        acts.append(act)
    return acts


def load_char_pools_and_upgrade_meta(vocab, char_name: str):
    cat = json.loads((ADV / "vocab/catalog.json").read_text(encoding="utf-8"))["categories"]
    cards_cat = cat["card"]
    pool_key = f"{char_name.upper()}_CARD_POOL"
    collectible: list[str] = []
    upgradable: set[str] = set()
    cost_or_nondb_upg: set[str] = set()
    strict_dom_upg: set[str] = set()
    basic_set: set[str] = set()
    risky_kws = {"Innate", "Exhaust", "Ethereal", "Unplayable", "Eternal"}

    for cid_str, levels in cards_cat.items():
        if not levels:
            continue
        lv0 = levels[0]
        nm = vocab.name("card", int(cid_str))
        if lv0.get("is_basic_strike_or_defend", False) or lv0.get("rarity") == "Basic":
            basic_set.add(nm)
        if lv0.get("max_upgrade_level", 0) >= 1 and len(levels) >= 2:
            upgradable.add(nm)
            lv1 = levels[1]
            c0, c1 = int(lv0.get("energy_cost", 0)), int(lv1.get("energy_cost", 0))
            v0 = lv0.get("vars", {}) or {}
            v1 = lv1.get("vars", {}) or {}
            kw0 = set(lv0.get("keywords", ()))
            kw1 = set(lv1.get("keywords", ()))
            if c1 <= c0 and not ((kw1 - kw0) & risky_kws):
                strict_dom_upg.add(nm)
            non_db_changed = any(
                ((v1.get(k) or {}).get("base", 0) or 0) != ((v0.get(k) or {}).get("base", 0) or 0)
                for k in (set(v0) | set(v1)) if k not in ("Damage", "Block")
            )
            if c1 < c0 or non_db_changed or lv0.get("type") == "Power":
                cost_or_nondb_upg.add(nm)
        if (
            lv0.get("pool") == pool_key
            and lv0.get("multiplayer_constraint", "None") in ("None", "SingleplayerOnly")
            and lv0.get("rarity") in ("Common", "Uncommon", "Rare")
        ):
            collectible.append(nm)
    collectible.sort()
    valid_rels = [r for r in COMBAT_RELIC_CANDIDATES if r in vocab["relic"].index]
    return collectible, upgradable, cost_or_nondb_upg, strict_dom_upg, basic_set, valid_rels


def edit_deck_multiset(
    deck: list[list[Any]],
    add_cards: list[str] | None = None,
    upgrade_cards: list[str] | None = None,
) -> list[list[Any]]:
    agg: dict[tuple[str, int, str], int] = defaultdict(int)
    for c, u, e, n in deck:
        agg[(str(c), int(u), str(e or ""))] += int(n)
    for c in (upgrade_cards or []):
        for k in sorted(agg.keys()):
            if k[0] == c and k[1] == 0 and agg[k] > 0:
                agg[k] -= 1
                agg[(k[0], 1, k[2])] += 1
                break
        agg = defaultdict(int, {k: v for k, v in agg.items() if v > 0})
    for c in (add_cards or []):
        agg[(str(c), 0, "")] += 1
    return [[c, u, e, n] for (c, u, e), n in sorted(agg.items()) if n > 0]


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


def compute_map_dag_features(frame, vocab, S) -> dict[str, float]:
    Table, MapNodeCol, MapEdgeCol, MapNodeFlag, G = S["Table"], S["MapNodeCol"], S["MapEdgeCol"], S["MapNodeFlag"], S["G"]
    mnodes = frame.table(Table.MAP_NODES)
    medges = frame.table(Table.MAP_EDGES)
    n_nodes = len(mnodes)
    if n_nodes == 0:
        rem = max(0, 15 - int(frame.gvals[G.ACT_FLOOR]))
        return {
            "e_elites": round(rem * 0.16, 2), "e_rests": round(rem * 0.16, 2),
            "e_shops": round(rem * 0.10, 2), "e_combats": round(rem * 0.48, 2),
            "forced_elites": 0, "dist_rest": 4, "dist_shop": 4, "unk_monster": 0.25,
        }
    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for row in medges:
        u, v = int(row[MapEdgeCol.FROM_NODE_ROW]), int(row[MapEdgeCol.TO_NODE_ROW])
        if 0 <= u < n_nodes and 0 <= v < n_nodes:
            adj[u].append(v)
    has_mp = "enum:MapPointType" in vocab
    nt = [vocab.name("enum:MapPointType", int(mnodes[i, MapNodeCol.POINT_TYPE])).upper() if has_mp else "" for i in range(n_nodes)]
    nr = [int(mnodes[i, MapNodeCol.ROW]) for i in range(n_nodes)]
    nc = [int(mnodes[i, MapNodeCol.COL]) for i in range(n_nodes)]
    nf = [int(mnodes[i, MapNodeCol.FLAGS]) for i in range(n_nodes)]
    unk_mon, unk_shop = 0.25, 0.08
    try:
        pr = frame.pub_run
        if pr is not None and len(pr) > 0 and pr.shape[1] >= 12:
            unk_mon = max(0.0, min(1.0, int(pr[0, 7]) / 10000.0))
            unk_shop = max(0.0, min(1.0, int(pr[0, 10]) / 10000.0))
    except Exception:
        pass

    def _cat(pt: str) -> str:
        if "ELITE" in pt: return "ELITE"
        if "REST" in pt: return "REST"
        if "SHOP" in pt or "MERCHANT" in pt: return "SHOP"
        if "UNKNOWN" in pt or "EVENT" in pt: return "UNKNOWN"
        if "MONSTER" in pt: return "MONSTER"
        return ""

    order = sorted(range(n_nodes), key=lambda i: (nr[i], nc[i]), reverse=True)
    keys = ("ELITE", "REST", "SHOP", "MONSTER", "UNKNOWN")
    avg_c = [{k: 0.0 for k in keys} for _ in range(n_nodes)]
    min_el = [0] * n_nodes
    d_rest = [99] * n_nodes
    d_shop = [99] * n_nodes
    bmask = int(MapNodeFlag.BOSS) | int(MapNodeFlag.SECOND_BOSS)
    sbmask = int(MapNodeFlag.SECOND_BOSS)
    for u in order:
        is_b = bool(nf[u] & bmask) or ("BOSS" in nt[u])
        kids = [v for v in adj[u] if not (nf[v] & sbmask)]
        cs = "" if is_b else _cat(nt[u])
        if is_b or not kids:
            for k in keys: avg_c[u][k] = 1.0 if cs == k else 0.0
            min_el[u] = 1 if cs == "ELITE" else 0
            d_rest[u] = 0 if cs == "REST" else 99
            d_shop[u] = 0 if cs == "SHOP" else 99
        else:
            for k in keys: avg_c[u][k] = (1.0 if cs == k else 0.0) + float(np.mean([avg_c[v][k] for v in kids]))
            min_el[u] = (1 if cs == "ELITE" else 0) + min(min_el[v] for v in kids)
            d_rest[u] = 0 if cs == "REST" else min(99, 1 + min(d_rest[v] for v in kids))
            d_shop[u] = 0 if cs == "SHOP" else min(99, 1 + min(d_shop[v] for v in kids))
    cur_r, cur_c = int(frame.gvals[G.CUR_ROW]), int(frame.gvals[G.CUR_COL])
    cur_u = next((i for i in range(n_nodes) if nr[i] == cur_r and nc[i] == cur_c), -1)
    starts = adj[cur_u] if (cur_u >= 0 and adj[cur_u]) else [i for i in range(n_nodes) if nr[i] == 0]
    if not starts: starts = [0]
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


def run_fork_deck_batch(
    proc,
    step_id: int,
    jobs: list[tuple[dict[str, Any], tuple[int, ...]]],
    m,
    S,
    sock_path: str,
    chunk_max_children: int = 64,
    max_decisions: int = 180,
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

        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if os.path.exists(sock_path):
            os.unlink(sock_path)
        srv.bind(sock_path)
        srv.listen(256)
        srv.settimeout(120.0)

        total_ch = 0
        for tag, (spec, seeds) in enumerate(sub_jobs):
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
                "hist": hist, "cyc": cyc, "prev": None,
                "raw": r0, "mt": S["msg_type"](r0), "done": False, "steps": 0, "res": None,
            })
        srv.close()
        if os.path.exists(sock_path):
            os.unlink(sock_path)

        while True:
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

            if not active:
                break
            frames = [f for _, f in active]
            hists = [ch["hist"] for ch, _ in active]
            cycs = [ch["cyc"] for ch, _ in active]
            acts = choose_actions(m, frames, hists, cycs)
            for (ch, f), act in zip(active, acts):
                ch["steps"] += 1
                ch["conn"].sendall(S["encode_step"](f.step_id, act))
                r_next = read_sock_msg(ch["conn"])
                ch["raw"] = r_next
                ch["mt"] = S["msg_type"](r_next)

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


_MODEL_CACHE: dict[str, tuple[Any, Any]] = {}


def pick_diverse_upgrade_cards(deck, upgradable, cost_or_nondb_upg, basic_set, rng, max_n: int = 3) -> list[str]:
    unupg_cnt: dict[str, int] = defaultdict(int)
    for c, u, _e, n in deck:
        if int(u) == 0 and int(n) > 0 and str(c) in upgradable:
            unupg_cnt[str(c)] += int(n)
    cands = sorted(unupg_cnt.keys())
    if not cands:
        return []
    chosen: list[str] = []
    s1 = [c for c in cands if c in cost_or_nondb_upg]
    if s1:
        chosen.append(rng.choice(s1))
    s2 = [c for c in cands if c not in basic_set and c not in chosen]
    if s2 and len(chosen) < max_n:
        chosen.append(rng.choice(s2))
    s3 = [c for c in cands if (unupg_cnt[c] >= 2 or c in basic_set) and c not in chosen]
    if s3 and len(chosen) < max_n:
        chosen.append(rng.choice(s3))
    rem = [c for c in cands if c not in chosen]
    rng.shuffle(rem)
    for c in rem:
        if len(chosen) >= max_n:
            break
        chosen.append(c)
    return chosen


def _worker_collect_shard(args):
    (
        shard_id, seed_items, mode, char_name, weights_path,
        hard_normals_by_act, out_shard_path_str, arrival_shard_path_str, chunk_max_children
    ) = args
    out_path = Path(out_shard_path_str)
    if out_path.is_file():
        return {"shard_id": shard_id, "skipped": True, "n_seeds": len(seed_items), "n_records": 0, "n_fights": 0, "n_arrival": 0, "wall_s": 0.0}

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    if weights_path in _MODEL_CACHE:
        S, m = _MODEL_CACHE[weights_path]
    else:
        S = init_spire()
        m = S["infer"].load_model(weights_path, device=torch.device("cpu"), weights="ema", rules_mode="free", vocab_dir=str(ADV / "vocab"))
        _MODEL_CACHE[weights_path] = (S, m)

    rflags = int(m.reset_flags)
    vocab = m.vocab
    G, Kind, Table, SeatCol, Result = S["G"], S["Kind"], S["Table"], S["SeatCol"], S["Result"]
    rt_boss = vocab["enum:RoomType"].index.get("Boss", -1) if "enum:RoomType" in vocab else -1
    macro_kinds = {int(Kind.MAP), int(Kind.CARD_REWARD), int(Kind.SHOP), int(Kind.REST), int(Kind.EVENT)}

    pool_cards, upgradable, cost_or_nondb_upg, strict_dom_upg, basic_set, valid_rels = load_char_pools_and_upgrade_meta(vocab, char_name)
    pool_set = set(pool_cards)
    curated_pairs = [
        (a, b) for (a, b) in CURATED_SYNERGY_BY_CHAR.get(char_name.upper(), [])
        if a in pool_set and b in pool_set
    ]
    chars = S["parse_lineup"](char_name, vocab)

    proc = spawn_host_search()
    tmpdir = tempfile.mkdtemp(prefix=f"v21c_{char_name.lower()}_s{shard_id}_")
    sock_path = os.path.join(tmpdir, "fk.sock")

    records: list[dict[str, Any]] = []
    arrival_rows: list[dict[str, Any]] = []
    n_fights = 0
    t0 = time.perf_counter()

    try:
        for item in seed_items:
            seed_int = int(item["reset_int"])
            split = str(item["split"])
            rng = random.Random(seed_int ^ 0x7F4A7C15)

            rcmd = S["ResetCmd"](characters=chars, ascension=10, seed=seed_int, flags=rflags, max_decisions=20_000)
            proc.stdin.write(S["encode_reset"](rcmd))
            proc.stdin.flush()

            hist, cyc = make_trackers(m, S)
            prev = None
            deck_cache: list[list[Any]] = []
            probed_slots: set[tuple[int, int]] = set()
            act_snaps: dict[int, list[dict[str, Any]]] = defaultdict(list)
            act_boss_door_hp: dict[int, int] = {}
            act_won_map: dict[int, int] = {}
            run_won = 0
            steps = 0

            while steps < 2400:
                raw = read_pipe_msg(proc.stdout)
                mt = S["msg_type"](raw)
                if mt == int(S["MsgType"].TERMINAL):
                    tf = S["parse_frame"](raw)
                    if tf.elided and prev is not None:
                        tf.resolve_elided(prev)
                    run_won = 1 if int(tf.result) == int(Result.WIN) else 0
                    if run_won == 1:
                        for pk in range(3): act_won_map[pk] = 1
                    break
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
                room_t = int(gv[G.ROOM_TYPE])
                act_fl = int(gv[G.ACT_FLOOR])

                if kind_v == int(Kind.COMBAT) and room_t == rt_boss and act_idx not in act_boss_door_hp:
                    seat = f.table(Table.SEATS)
                    act_boss_door_hp[act_idx] = int(seat[0, SeatCol.HP]) if len(seat) else 0
                    for pk in range(act_idx): act_won_map[pk] = 1
                elif act_idx > 0:
                    for pk in range(act_idx): act_won_map[pk] = 1

                if arrival_shard_path_str and kind_v in macro_kinds and act_idx not in act_boss_door_hp and act_fl <= 15:
                    st_m, deck_cache = extract_state_dict(f, deck_cache, vocab, S, char_name)
                    if kind_v in (int(Kind.MAP), int(Kind.REST), int(Kind.SHOP)) or (len(act_snaps[act_idx]) % 2 == 0):
                        dag = compute_map_dag_features(f, vocab, S)
                        rel_set = {r[0] for r in st_m["relics"]}
                        act_snaps[act_idx].append({
                            "split": split, "seed_int": seed_int, "character": char_name,
                            "act_index": act_idx, "act_name": act_nm, "act_floor": act_fl,
                            "hp": st_m["hp"], "max_hp": st_m["max_hp"], "gold": st_m["gold"],
                            "n_potions": len(st_m["potions"]), "potion_slots": st_m["potion_slots"],
                            "deck_size": sum(int(c[3]) for c in st_m["deck"]),
                            "n_relics": len(st_m["relics"]),
                            "has_burning_blood": int("BURNING_BLOOD" in rel_set),
                            "has_meal_ticket": int("MEAL_TICKET" in rel_set),
                            "has_regal_pillow": int("REGAL_PILLOW" in rel_set),
                            **dag,
                            "deck": st_m["deck"], "relics": st_m["relics"], "potions": st_m["potions"],
                            "boss_encounter": st_m["boss_encounter"],
                        })
                elif kind_v in macro_kinds:
                    _, deck_cache = extract_state_dict(f, deck_cache, vocab, S, char_name)

                # 1 diverse-floor anchor per Act (randomized early/mid/late floor across seeds -> ~2.7 anchors/run)
                # Keeps fight budget ~450 fights/seed (~4.1x faster!) while covering every act & floor band.
                anchor_slot = -1
                if kind_v == int(Kind.COMBAT) and act_nm in ACT_ENCOUNTERS and (act_idx, 0) not in probed_slots:
                    target_fl = (3, 6, 9)[(seed_int + act_idx) % 3] if act_idx == 2 else (4, 7, 10)[(seed_int + act_idx) % 3]
                    if act_fl >= target_fl:
                        anchor_slot = 0

                if anchor_slot >= 0:
                    probed_slots.add((act_idx, 0))
                    base_st, deck_cache = extract_state_dict(f, deck_cache, vocab, S, char_name)
                    base_sid = f"v21_{char_name[:2]}_{seed_int}_a{act_idx}_f{act_fl}"
                    cur_elites = ACT_ENCOUNTERS[act_nm]["elites"]
                    cur_bosses = ACT_ENCOUNTERS[act_nm]["bosses"]
                    cur_hnorms = hard_normals_by_act.get(act_nm, [])
                    owned_rels = {r[0] for r in base_st["relics"]}

                    el_pick = cur_elites[(seed_int + act_idx) % len(cur_elites)]
                    bo_pick = base_st["boss_encounter"] if base_st["boss_encounter"] in cur_bosses else cur_bosses[(seed_int + act_idx) % len(cur_bosses)]
                    hn_pick = cur_hnorms[(seed_int + act_idx) % len(cur_hnorms)] if cur_hnorms else bo_pick
                    a3_pick = ACT3_BOSSES[(seed_int + act_idx) % len(ACT3_BOSSES)]
                    cur_hp_enc = el_pick if ((seed_int + act_idx) % 2 == 0) else (bo_pick if act_fl >= 7 else hn_pick)

                    crn_base = (seed_int ^ (act_idx * 0x9E3779B9) ^ (act_fl * 0x85EBCA6B)) & 0x7FFFFFFF

                    batch_jobs: list[tuple[dict[str, Any], tuple[int, ...]]] = []
                    rec_templates: list[dict[str, Any]] = []
                    job_targets: list[tuple[int, str]] = []

                    def add_rec(
                        st_copy: dict[str, Any], sid: str, cf_type: str,
                        base_id: str | None = None,
                        syn_gid: str | None = None, syn_role: str | None = None,
                        hp_gid: str | None = None, hp_pct: int | None = None,
                        extra_meta: dict[str, Any] | None = None,
                    ) -> int:
                        rec_d = dict(st_copy)
                        rec_d["state_id"] = sid
                        rec_d["split"] = split
                        rec_d["seed_int"] = seed_int
                        rec_d["cf_type"] = cf_type
                        if base_id is not None:
                            rec_d["base_state_id"] = base_id
                        if syn_gid is not None:
                            rec_d["synergy_group_id"] = syn_gid
                            rec_d["synergy_role"] = syn_role
                        if hp_gid is not None:
                            rec_d["hp_ladder_group_id"] = hp_gid
                            rec_d["hp_rung_pct"] = hp_pct
                        if extra_meta:
                            rec_d.update(extra_meta)
                        rec_d["targets"] = {}
                        rec_templates.append(rec_d)
                        return len(rec_templates) - 1

                    def queue_enc(rec_i: int, enc_nm: str, spec_overrides: dict[str, Any], k_val: int, crn_offset: int):
                        spec = dict(spec_overrides)
                        spec["encounter"] = enc_nm
                        seeds_k = tuple(crn_base + crn_offset + j for j in range(k_val))
                        batch_jobs.append((spec, seeds_k))
                        job_targets.append((rec_i, enc_nm))

                    max_hp = max(10, int(base_st["max_hp"]))

                    # 1. M1: STRICT CRN 4-Rung HP Ladder {25%, 50%, 75%, 100%} (6 monotone pairs/enc!)
                    #    Fixes D1 HP inversion/flatline + D4 cross-act Act-3 surv_hp_r (K=12 on Act-3 Boss)
                    hp_gid = f"{base_sid}_hplad"
                    rungs = [25, 50, 75, 100]
                    top_sid = f"{hp_gid}_p100"
                    for pct in rungs:
                        hp_v = max(1, min(max_hp, int(round(max_hp * pct / 100.0))))
                        st_h = dict(base_st)
                        st_h["hp"] = hp_v
                        ri_h = add_rec(
                            st_h, f"{hp_gid}_p{pct}", "hp_ladder_rung",
                            base_id=(None if pct == 100 else top_sid),
                            hp_gid=hp_gid, hp_pct=pct,
                        )
                        queue_enc(ri_h, cur_hp_enc, {"hp": hp_v}, 8, 1000)
                        if mode == "v21_full":
                            queue_enc(ri_h, a3_pick, {"hp": hp_v}, 12, 1200)

                    # 2. M2 + M3a: Shared STRICT CRN Base + Upgrade CRN + Relic CRN (EXACT SAME K=8 & crn_offset!)
                    shared_base_sid = f"{base_sid}_crnbase"
                    ri_cb = add_rec(base_st, shared_base_sid, "v21_crn_base")
                    pair_encs = [el_pick, a3_pick] if (act_idx >= 1 or (seed_int % 2 == 1)) else [el_pick, bo_pick]
                    for ei_off, en in enumerate(pair_encs):
                        queue_enc(ri_cb, en, {}, 8, 2000 + ei_off * 16)

                    # Up to 2 (v21_full) or 3 (v21_ironclad) diverse single-card in-place upgrades via DeckFork v2.1!
                    n_upg_cards = 3 if mode == "v21_ironclad" else 2
                    upg_cards = pick_diverse_upgrade_cards(base_st["deck"], upgradable, cost_or_nondb_upg, basic_set, rng, max_n=n_upg_cards)
                    for ui, uc in enumerate(upg_cards):
                        st_u = dict(base_st)
                        st_u["deck"] = edit_deck_multiset(base_st["deck"], upgrade_cards=[uc])
                        ri_u = add_rec(
                            st_u, f"{base_sid}_upg{ui}_{uc}", "upgrade_crn",
                            base_id=shared_base_sid,
                            extra_meta={"upgraded_card": uc, "strict_dom_upgrade": int(uc in strict_dom_upg)},
                        )
                        spec_u = {"upgrade_cards": [{"card": uc, "upgrade": 0, "count": 1}]}
                        for ei_off, en in enumerate(pair_encs):
                            queue_enc(ri_u, en, spec_u, 8, 2000 + ei_off * 16)

                    # Strict CRN Relic Add (same shared_base_sid, same K=8, same crn_offset=2000+!)
                    avail_rels = [r for r in valid_rels if r not in owned_rels]
                    if avail_rels and (mode == "v21_full" or act_idx >= 1):
                        rel_pick = rng.choice(avail_rels)
                        st_r = dict(base_st)
                        st_r["relics"] = sorted(base_st["relics"] + [[rel_pick, -1]])
                        ri_r = add_rec(
                            st_r, f"{base_sid}_rel_{rel_pick}", "relic_add",
                            base_id=shared_base_sid,
                            extra_meta={"added_relic": rel_pick},
                        )
                        for ei_off, en in enumerate(pair_encs):
                            queue_enc(ri_r, en, {"add_relics": [rel_pick]}, 8, 2000 + ei_off * 16)

                    # 3. M3b: Strict CRN 2-Card Synergy Quartet (base, +A, +B, +A+B, K=10) on Act 2 & Act 3
                    if act_idx >= 1 and len(pool_cards) >= 2:
                        if curated_pairs and rng.random() < 0.72:
                            cA, cB = rng.choice(curated_pairs)
                        else:
                            cA, cB = rng.sample(pool_cards, 2)
                        syn_gid = f"{base_sid}_syn_{cA}_{cB}"
                        syn_enc = a3_pick if (act_idx == 2 or (seed_int % 2 == 0)) else bo_pick
                        for role, add_c in (("base", []), ("a", [cA]), ("b", [cB]), ("ab", [cA, cB])):
                            st_s = dict(base_st)
                            st_s["deck"] = edit_deck_multiset(base_st["deck"], add_cards=add_c)
                            ri_s = add_rec(
                                st_s, f"{syn_gid}_{role}", f"synergy_{role}",
                                base_id=(None if role == "base" else f"{syn_gid}_base"),
                                syn_gid=syn_gid, syn_role=role,
                                extra_meta={"syn_cards": [cA, cB]},
                            )
                            spec_s = {"add_cards": [{"card": c, "upgrade": 0, "count": 1} for c in add_c]} if add_c else {}
                            queue_enc(ri_s, syn_enc, spec_s, 10, 4000)

                    if batch_jobs:
                        results = run_fork_deck_batch(
                            proc, f.step_id, batch_jobs, m, S, sock_path,
                            chunk_max_children=chunk_max_children,
                        )
                        for (rec_i, enc_nm), res_d in zip(job_targets, results):
                            rec_templates[rec_i]["targets"][enc_nm] = res_d
                            n_fights += len(res_d["outcome_k"])
                        records.extend(rec_templates)

                act = choose_actions(m, [f], [hist], [cyc])[0]
                proc.stdin.write(S["encode_step"](f.step_id, act))
                proc.stdin.flush()
                steps += 1

            if arrival_shard_path_str:
                for ai_k, snaps in act_snaps.items():
                    reached = 1 if ai_k in act_boss_door_hp else 0
                    door_hp = int(act_boss_door_hp.get(ai_k, 0))
                    awon = int(act_won_map.get(ai_k, 0))
                    for sn in snaps:
                        sn["reached_boss"] = reached
                        sn["boss_door_hp"] = door_hp
                        sn["act_won"] = awon
                        sn["run_won"] = run_won
                        arrival_rows.append(sn)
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

    if arrival_shard_path_str and arrival_rows:
        ap = Path(arrival_shard_path_str)
        atmp = ap.with_suffix(".tmp")
        with atmp.open("w", encoding="utf-8") as fh:
            for row in arrival_rows:
                fh.write(json.dumps(row, separators=(",", ":")) + "\n")
        os.replace(atmp, ap)

    return {
        "shard_id": shard_id,
        "skipped": False,
        "n_seeds": len(seed_items),
        "n_records": len(records),
        "n_fights": n_fights,
        "n_arrival": len(arrival_rows),
        "wall_s": round(time.perf_counter() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--char", required=True)
    ap.add_argument("--mode", choices=["v21_full", "v21_ironclad"], default="v21_full")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--shard-size", type=int, default=1)
    ap.add_argument("--chunk-max-children", type=int, default=64)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--seed-end", type=int, default=-1)
    ap.add_argument("--shard-prefix", default="v21")
    ap.add_argument("--hard-normals-json", default=str(HARD_NORMALS_PATH))
    args = ap.parse_args()

    char_u = args.char.upper()
    weights_path = str(CHAR_WEIGHTS[char_u])
    hn_raw = json.loads(Path(args.hard_normals_json).read_text(encoding="utf-8"))
    hard_normals_by_act = {
        act: [r["encounter_id"] for r in rows[:3]]
        for act, rows in hn_raw["hard_normals_top3_by_act"].items()
    }

    mf = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    all_seeds = mf["seeds"]
    s_lo = max(0, int(args.seed_start))
    s_hi = len(all_seeds) if args.seed_end < 0 else min(len(all_seeds), int(args.seed_end))
    seeds = all_seeds[s_lo:s_hi]

    out_dir = Path(args.out_dir)
    shards_dir = out_dir / "shards"
    arr_dir = out_dir / "arrival_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    arr_dir.mkdir(parents=True, exist_ok=True)

    n_shards = math.ceil(len(seeds) / args.shard_size)
    tasks = []
    for sid in range(n_shards):
        chunk = seeds[sid * args.shard_size : (sid + 1) * args.shard_size]
        tasks.append((
            sid, chunk, args.mode, char_u, weights_path, hard_normals_by_act,
            str(shards_dir / f"{args.shard_prefix}_{sid:04d}.jsonl.gz"),
            str(arr_dir / f"{args.shard_prefix}_arr_{sid:04d}.jsonl"),
            int(args.chunk_max_children),
        ))

    print(
        f"[V2.1 COLLECT] char={char_u} mode={args.mode} | seeds={len(seeds)} ({s_lo}:{s_hi}) | "
        f"shards={n_shards} x {args.shard_size} | workers={args.workers} | chunk={args.chunk_max_children}",
        flush=True,
    )
    t_start = time.perf_counter()
    done_shards = 0
    done_seeds = 0
    active_seeds = 0
    tot_recs = 0
    tot_fights = 0
    tot_arr = 0

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(args.workers, max(1, n_shards))) as pool:
        for res in pool.imap_unordered(_worker_collect_shard, tasks):
            done_shards += 1
            done_seeds += res["n_seeds"]
            if not res["skipped"]:
                active_seeds += res["n_seeds"]
                tot_recs += res["n_records"]
                tot_fights += res["n_fights"]
                tot_arr += res["n_arrival"]
            el = time.perf_counter() - t_start
            f_rate = tot_fights / max(1e-6, el)
            s_rate = active_seeds / max(1e-6, el)
            rem_seeds = len(seeds) - done_seeds
            eta_m = (rem_seeds / max(1e-6, s_rate)) / 60.0 if s_rate > 0 else 0.0
            if done_shards == 1 or done_shards % 4 == 0 or done_shards == n_shards:
                print(
                    f"[PROGRESS] {char_u} {done_shards}/{n_shards} shards | seeds={done_seeds}/{len(seeds)} | "
                    f"recs={tot_recs} fights={tot_fights} ({f_rate:.1f} f/s) arr={tot_arr} | "
                    f"el={el/60:.1f}m ETA={eta_m:.1f}m | last={res}",
                    flush=True,
                )

    arr_out = out_dir / "arrival_hp_dataset.jsonl"
    arr_tmp = out_dir / f".arrival_{args.shard_prefix}_{os.getpid()}.tmp"
    n_arr_all = 0
    with arr_tmp.open("w", encoding="utf-8") as fout:
        for p in sorted(arr_dir.glob("*.jsonl")):
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    fout.write(line + "\n")
                    n_arr_all += 1
    os.replace(arr_tmp, arr_out)

    summary = {
        "version": "v2.1",
        "mode": args.mode,
        "character": char_u,
        "n_seeds": len(seeds),
        "new_records": tot_recs,
        "new_fights": tot_fights,
        "total_arrival_rows": n_arr_all,
        "wall_seconds": round(time.perf_counter() - t_start, 1),
        "fights_per_sec": round(tot_fights / max(1e-6, time.perf_counter() - t_start), 2),
    }
    (out_dir / "collection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
