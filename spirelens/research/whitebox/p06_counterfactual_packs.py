#!/usr/bin/env python3
"""P06: Build three zero-intrusion counterfactual ground-truth packs across all 6 characters:
  1. ``counterfactuals/synergy_causal_<CHAR>.npz``:
       - Real-frame ``ids.weight[c] = 0`` causal prior-only shift ``id_zero_delta_skip`` (T02 / T10).
       - Dense all-pairs collectible class card conditional marginal logit synergy matrix
         ``synergy_matrix`` (subtracting neutral basic-card addition dilution control; T02 / T15).
  2. ``counterfactuals/map_pmno_5state_<CHAR>.pt``:
       - Protocol-consistent 5-state (Monster / Elite / Treasure / Shop / Event) expansion of
         reachable ``Unknown`` map nodes (synchronizing Table 10 MAP_NODES, 1:1 C#-verified
         Table 19 ROUTE, and Table 25 PUB_MAP_NODE_ODDS, passing ``check_frame(verify_hashes=True)``).
       - State-centered expected pairwise margins vs naive ``Unknown`` ("blindspot tax")
         AND zero-parameter ``m_fight`` DAG DP softening comparison (T11 / T18).
  3. ``counterfactuals/combat_paired_micro_<CHAR>.jsonl.gz``:
       - Common-Random-Numbers (CRN) single-combat paired rollouts on ``P(Win) >= 0.85`` combat
         divergence states from P04 ``combat_fork_candidates_<CHAR>.bin.zst`` using the deterministic
         Pandora-fixed host ``fixed-hosts-1204/spirenet-fool``, paired with Layer-0 dominance flags (T08).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import struct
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

BASIC_NEUTRALS_BY_CHAR = {
    "IRONCLAD": ("STRIKE_IRONCLAD", "DEFEND_IRONCLAD"),
    "SILENT": ("STRIKE_SILENT", "DEFEND_SILENT"),
    "DEFECT": ("STRIKE_DEFECT", "DEFEND_DEFECT"),
    "REGENT": ("STRIKE_REGENT", "DEFEND_REGENT"),
    "NECROBINDER": ("STRIKE_NECROBINDER", "DEFEND_NECROBINDER"),
    "FOOL": ("STRIKE_FOOL", "DEFEND_FOOL"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _i32_fnv(raw_b: bytes, fnv1a32: Any) -> int:
    h32 = fnv1a32(raw_b)
    return h32 - (1 << 32) if h32 >= (1 << 31) else h32


# ==============================================================================
# 1:1 Python port of SpireHost ObsEncoder.Calc.cs::CalcRoute() (lines 6680-6919)
# ==============================================================================
def recompute_route_table(mnodes: np.ndarray, medges: np.ndarray, vocab: Any, schema_mod: Any) -> np.ndarray:
    """Bit-exact Python port of SpireHost.Obs.Encoding.ObsEncoder.CalcRoute()."""
    MapNodeCol = schema_mod.MapNodeCol
    MapEdgeCol = schema_mod.MapEdgeCol
    MapNodeFlag = schema_mod.MapNodeFlag
    MapNodeState = schema_mod.MapNodeState
    ROUTE_N_COLS = schema_mod.ROUTE_N_COLS

    n = int(mnodes.shape[0])
    if n == 0:
        return np.zeros((0, ROUTE_N_COLS), dtype="<i4")

    c_rest = vocab.id("enum:MapPointType", "RestSite")
    c_shop = vocab.id("enum:MapPointType", "Shop")
    c_elite = vocab.id("enum:MapPointType", "Elite")
    c_monster = vocab.id("enum:MapPointType", "Monster")
    c_unk = vocab.id("enum:MapPointType", "Unknown")

    boss = -1
    second = -1
    r_type = [0] * n
    out_deg = [0] * n
    for i in range(n):
        fl = int(mnodes[i, MapNodeCol.FLAGS])
        if fl & int(MapNodeFlag.BOSS):
            if boss >= 0:
                raise ValueError("calc: two BOSS map nodes")
            boss = i
        if fl & int(MapNodeFlag.SECOND_BOSS):
            if second >= 0:
                raise ValueError("calc: two SECOND_BOSS map nodes")
            second = i
        r_type[i] = int(mnodes[i, MapNodeCol.POINT_TYPE])
    if boss < 0:
        raise ValueError("calc: no BOSS map node")

    children: list[list[int]] = [[] for _ in range(n)]
    boss_to_second = False
    for k in range(int(medges.shape[0])):
        u = int(medges[k, MapEdgeCol.FROM_NODE_ROW])
        v = int(medges[k, MapEdgeCol.TO_NODE_ROW])
        if not (0 <= u < n and 0 <= v < n):
            raise ValueError(f"calc: MAP_EDGES ({u}->{v}) outside {n} nodes")
        out_deg[u] += 1
        children[u].append(v)
        if u == boss and v == second:
            boss_to_second = True

    for i in range(n):
        if out_deg[i] == 0 and i != boss and i != second:
            children[i].append(boss)
        if i == boss and second >= 0 and not boss_to_second:
            children[i].append(second)

    # Iterative post-order DFS matching ObsEncoder.Calc.cs lines 6779-6815
    color = [0] * n
    order: list[int] = []
    for root in range(n):
        if color[root] != 0:
            continue
        stack = [[root, 0]]
        color[root] = 1
        while stack:
            v, it_idx = stack[-1]
            if it_idx < len(children[v]):
                c = children[v][it_idx]
                stack[-1][1] += 1
                if color[c] == 1:
                    raise ValueError(f"calc: map graph cycle through {c}")
                if color[c] == 0:
                    color[c] = 1
                    stack.append([c, 0])
                continue
            color[v] = 2
            order.append(v)
            stack.pop()

    ROUTE_INF = 1_000_000_000
    r_boss = [ROUTE_INF] * n
    r_rest = [ROUTE_INF] * n
    r_shop = [ROUTE_INF] * n
    r_erest = [ROUTE_INF] * n
    r_frest = [ROUTE_INF] * n
    r_eboss = [ROUTE_INF] * n
    r_fboss = [ROUTE_INF] * n
    r_reach = [0] * n

    def _rplus(m_val: int, add: int) -> int:
        return ROUTE_INF if m_val >= ROUTE_INF else (m_val + add)

    def _rout(m_val: int) -> int:
        return -1 if m_val >= ROUTE_INF else m_val

    for v in order:
        tp = r_type[v]
        is_rest = (tp == c_rest)
        is_shop = (tp == c_shop)
        is_elite = (tp == c_elite)
        is_fight = is_elite or (tp == c_monster)
        mb = mr = ms = mer = mfr = meb = mfb = ROUTE_INF
        mask = 0
        for c in children[v]:
            if r_boss[c] < mb:
                mb = r_boss[c]
            if r_rest[c] < mr:
                mr = r_rest[c]
            if r_shop[c] < ms:
                ms = r_shop[c]
            if r_erest[c] < mer:
                mer = r_erest[c]
            if r_frest[c] < mfr:
                mfr = r_frest[c]
            if r_eboss[c] < meb:
                meb = r_eboss[c]
            if r_fboss[c] < mfb:
                mfb = r_fboss[c]
            mask |= r_reach[c]
        ev = 1 if is_elite else 0
        fv = 1 if is_fight else 0
        target = (v == boss) or (v == second)
        r_boss[v] = 0 if target else _rplus(mb, 1)
        r_eboss[v] = 0 if target else _rplus(meb, ev)
        r_fboss[v] = 0 if target else _rplus(mfb, fv)
        r_rest[v] = 0 if is_rest else _rplus(mr, 1)
        r_shop[v] = 0 if is_shop else _rplus(ms, 1)
        r_erest[v] = 0 if is_rest else _rplus(mer, ev)
        r_frest[v] = 0 if is_rest else _rplus(mfr, fv)
        r_reach[v] = mask | (1 << v)

    rest_mask = shop_mask = elite_mask = unk_mask = 0
    for i in range(n):
        if i == boss or i == second:
            continue
        bit = 1 << i
        tp = r_type[i]
        if tp == c_rest:
            rest_mask |= bit
        elif tp == c_shop:
            shop_mask |= bit
        elif tp == c_elite:
            elite_mask |= bit
        elif tp == c_unk:
            unk_mask |= bit

    rows_out: list[list[int]] = []
    for i in range(n):
        if int(mnodes[i, MapNodeCol.STATE]) != int(MapNodeState.REACHABLE):
            continue
        if r_boss[i] >= ROUTE_INF:
            raise ValueError(f"calc: BOSS unreachable from REACHABLE map node {i}")
        rm = r_reach[i]
        rows_out.append([
            i,
            r_boss[i],
            _rout(r_rest[i]),
            _rout(r_shop[i]),
            _rout(r_erest[i]),
            _rout(r_frest[i]),
            r_eboss[i],
            r_fboss[i],
            (rm & rest_mask).bit_count(),
            (rm & shop_mask).bit_count(),
            (rm & elite_mask).bit_count(),
            (rm & unk_mask).bit_count(),
        ])

    if not rows_out:
        return np.zeros((0, ROUTE_N_COLS), dtype="<i4")
    return np.asarray(rows_out, dtype="<i4")


def _pack_map_5state_frame(
    orig_frame: Any,
    new_mnodes: np.ndarray,
    new_route: np.ndarray,
    new_pmno: np.ndarray,
    proto_mod: Any,
    schema_mod: Any,
) -> bytes:
    """Repack v1 tables + updated ROUTE (Table 19) & PUB_MAP_NODE_ODDS (Table 25) and check_frame(verify_hashes=True)."""
    N_TABLES = schema_mod.N_TABLES
    N_COLS = schema_mod.N_COLS
    DIR_STRIDE = schema_mod.DIR_STRIDE
    DATA_OFFSET = schema_mod.DATA_OFFSET
    WORD = schema_mod.WORD
    H = schema_mod.H
    Table = schema_mod.Table
    ROUTE_TABLE = schema_mod.ROUTE_TABLE
    PUB_MAP_NODE_ODDS_TABLE = schema_mod.PUB_MAP_NODE_ODDS_TABLE
    fnv1a32 = proto_mod.fnv1a32

    tables = [orig_frame.table(t).copy() for t in range(N_TABLES)]
    tables[int(Table.MAP_NODES)] = np.ascontiguousarray(new_mnodes, dtype="<i4")
    gvals = np.array(orig_frame.gvals, dtype="<i4", copy=True)

    v1_bytes: list[bytes] = []
    dir_arr = np.zeros((N_TABLES, DIR_STRIDE), dtype="<i4")
    cur_off = DATA_OFFSET
    for tid in range(N_TABLES):
        arr = np.ascontiguousarray(tables[tid], dtype="<i4")
        raw_b = arr.tobytes()
        dir_arr[tid, 0] = tid
        dir_arr[tid, 1] = arr.shape[0]
        dir_arr[tid, 2] = int(N_COLS[tid])
        dir_arr[tid, 3] = cur_off
        dir_arr[tid, 4] = _i32_fnv(raw_b, fnv1a32)
        v1_bytes.append(raw_b)
        cur_off += len(raw_b)

    new_x0 = cur_off
    orig_hdr = np.array(orig_frame.header, dtype="<i4", copy=True)
    n_tab_total = int(orig_hdr[int(H.N_TABLES)])
    trailer_bytes = bytearray()

    if n_tab_total > N_TABLES:
        old_x0 = DATA_OFFSET + sum(
            int(r) * int(c) * WORD for r, c in zip(orig_frame.rows, N_COLS) if int(r) > 0
        )
        raw_payload = bytes(orig_frame.payload)
        pos = old_x0
        dir_sz = DIR_STRIDE * WORD
        while pos < len(raw_payload):
            tid, nr, nc, _off, _h = struct.unpack_from("<5i", raw_payload, pos)
            data_len = nr * nc * WORD
            new_off = new_x0 + len(trailer_bytes) + dir_sz
            if tid == ROUTE_TABLE:
                arr = np.ascontiguousarray(new_route, dtype="<i4")
            elif tid == PUB_MAP_NODE_ODDS_TABLE:
                arr = np.ascontiguousarray(new_pmno, dtype="<i4")
            else:
                chunk = raw_payload[pos + dir_sz : pos + dir_sz + data_len]
                arr = (
                    np.frombuffer(chunk, dtype="<i4").reshape(nr, nc).copy()
                    if nr > 0
                    else np.zeros((0, nc), dtype="<i4")
                )
            raw_t = np.ascontiguousarray(arr, dtype="<i4").tobytes()
            trailer_bytes.extend(struct.pack("<5i", tid, arr.shape[0], nc, new_off, _i32_fnv(raw_t, fnv1a32)))
            trailer_bytes.extend(raw_t)
            pos += dir_sz + data_len

    total_bytes = DATA_OFFSET + sum(len(b) for b in v1_bytes) + len(trailer_bytes)
    orig_hdr[int(H.FRAME_BYTES)] = total_bytes
    orig_hdr[int(H.N_ACTIONS)] = int(tables[int(Table.ACTIONS)].shape[0])

    out = bytearray()
    out.extend(orig_hdr.tobytes())
    out.extend(gvals.tobytes())
    out.extend(dir_arr.tobytes())
    for b in v1_bytes:
        out.extend(b)
    out.extend(trailer_bytes)
    raw = bytes(out)
    parsed = proto_mod.parse_frame(raw, verify_hashes=True)
    proto_mod.check_frame(parsed)
    return raw


# ==============================================================================
# Pack 1 + Pack 2 worker (runs per-character on 1 worker each -> 6 roles in parallel!)
# ==============================================================================
def _synergy_and_map_role_worker(args_tuple: tuple[Any, ...]) -> dict[str, Any]:
    (
        role,
        base_str,
        out_str,
        lens_ro_str,
        tier_subdir,
        threads_per_role,
        max_map_forks,
    ) = args_tuple

    tpw = str(max(1, int(threads_per_role)))
    import torch

    os.environ["OMP_NUM_THREADS"] = tpw
    os.environ["MKL_NUM_THREADS"] = tpw
    os.environ["OPENBLAS_NUM_THREADS"] = tpw
    torch.set_num_threads(max(1, int(threads_per_role)))
    torch.set_num_interop_threads(1)

    base_dir = Path(base_str)
    out_dir = Path(out_str)
    cf_dir = out_dir / "counterfactuals"
    adv_str = str(base_dir / "v22-eval-20261205/spire-advisor-v1.7.4")
    host_str = str(base_dir / "fixed-hosts-1204/spirenet-fool")
    w_fname, _ = EXPECTED_V22[role]
    w_path = base_dir / "v22-eval-20261205/weights" / w_fname

    here = Path(__file__).resolve().parent
    for p in (str(here), lens_ro_str, f"{adv_str}/server"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import spire

    host_spire = f"{host_str}/py/spire"
    if host_spire not in spire.__path__:
        spire.__path__.append(host_spire)

    import infer
    import frame_mutator as fm
    from load_whitebox_data import iter_raw_frames_archive
    import spire.proto as proto_mod
    import spire.schema as schema_mod

    t0 = time.perf_counter()
    vocab_dir = Path(adv_str) / "vocab"
    m = infer.load_model(
        str(w_path),
        device=torch.device("cpu"),
        weights="ema",
        rules_mode="free",
        vocab_dir=vocab_dir,
    )
    net, tok, vocab = m.net, m.tok, m.vocab
    net.eval()

    # Hook raw act_score output so we get exact float32 pre-mask raw logits
    raw_box: dict[str, Any] = {"raw": None}
    net.act_score.register_forward_hook(lambda _mod, _inp, out: raw_box.__setitem__("raw", out.detach().float()))

    def _score_frames(frames_list: list[Any], histories_list: list[np.ndarray]) -> list[np.ndarray]:
        out_logits: list[np.ndarray] = []
        BS = 64
        for b0 in range(0, len(frames_list), BS):
            sub_f = frames_list[b0 : b0 + BS]
            sub_h = histories_list[b0 : b0 + BS]
            enc = tok.encode_batch(sub_f, sort=False)
            for bi, hv in enumerate(sub_h):
                if hv is not None and len(hv) > 0:
                    enc.history[bi] = hv
            batch = tok.collate_encoded(enc, 0, len(sub_f))
            with torch.inference_mode():
                _ = net(batch)
            A_pad = int(batch["act_mask"].shape[1])
            rs = raw_box["raw"].view(len(sub_f), A_pad).cpu().numpy()
            for bi, fr in enumerate(sub_f):
                out_logits.append(rs[bi, : int(fr.n_actions)].copy())
        return out_logits

    # Scan raw archive for clean CARD_REWARD frames and multi-branch Kind.MAP Unknown frames
    raw_archive_p = out_dir / tier_subdir / f"macro_raw_frames_{role}.bin.zst"
    anchors_by_act: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 3: []}
    anchor_runs_seen: set[int] = set()
    natural_offer_frames: dict[str, list[tuple[Any, np.ndarray, int, int]]] = defaultdict(list)
    natural_offer_raw_frames: dict[str, list[tuple[bytes, np.ndarray, int]]] = defaultdict(list)
    natural_offer_runs: dict[str, set[int]] = defaultdict(set)
    xcost_deck_templates: dict[str, tuple[np.ndarray, list[np.ndarray]]] = {}
    map_unk_candidates: list[dict[str, Any]] = []

    Table = schema_mod.Table
    CardCol = schema_mod.CardCol
    VarCol = schema_mod.VarCol
    ActionCol = schema_mod.ActionCol
    OptionCol = schema_mod.OptionCol
    OptionKind = schema_mod.OptionKind
    MapNodeCol = schema_mod.MapNodeCol
    PubMapNodeOddsCol = schema_mod.PubMapNodeOddsCol
    Verb = schema_mod.Verb
    Zone = schema_mod.Zone
    Kind = schema_mod.Kind

    unk_pt_id = vocab.id("enum:MapPointType", "Unknown")

    for f_idx, rrec in enumerate(iter_raw_frames_archive(raw_archive_p)):
        k_int = int(rrec["kind"])
        raw_b = rrec["raw_frame"]
        h_vec = np.asarray(rrec.get("history_vec", []), dtype=np.int16)

        if k_int == int(Kind.CARD_REWARD):
            fr = proto_mod.parse_frame(raw_b, verify_hashes=False)
            cards = fr.table(Table.CARDS)
            vars_tbl = fr.table(Table.VARS)
            acts = fr.table(Table.ACTIONS)
            opts = fr.table(Table.OPTIONS)

            # Capture clean C#-emitted unupgraded card + VARS templates (for X-cost / Star-cost deck additions)
            for cr_i in range(len(cards)):
                cz = int(cards[cr_i, CardCol.ZONE])
                if cz in (int(Zone.DECK), int(Zone.OFFER)) and int(cards[cr_i, CardCol.SEAT]) == 0:
                    if int(cards[cr_i, CardCol.UPGRADE_LEVEL]) == 0 and (not fm._card_has_unsafe_metadata(fr, cr_i)):
                        cn_i = vocab.name("card", int(cards[cr_i, CardCol.CARD_ID]))
                        if cn_i and (cn_i not in xcost_deck_templates or cz == int(Zone.DECK)):
                            rtpl = cards[cr_i].copy()
                            rtpl[CardCol.ZONE] = int(Zone.DECK)
                            rtpl[CardCol.POS] = -1
                            rtpl[CardCol.COUNT] = 1
                            rtpl[CardCol.HAND_FLAGS] = 0
                            rtpl[CardCol.UNPLAYABLE_REASON] = 0
                            rtpl[CardCol.SEL_COUNT] = 0
                            vo = int(cards[cr_i, CardCol.VAR_OFF])
                            vc = int(cards[cr_i, CardCol.VAR_CNT])
                            vtpls: list[np.ndarray] = []
                            if vc > 0 and vo >= 0:
                                for vk in range(vc):
                                    vr = vars_tbl[vo + vk].copy()
                                    vr[VarCol.SHOWN] = int(vr[VarCol.BASE])
                                    vr[VarCol.ENCHANTED] = int(vr[VarCol.BASE])
                                    vr[VarCol.FLAGS] = 0
                                    vtpls.append(vr)
                            xcost_deck_templates[cn_i] = (rtpl, vtpls)

            # Identify offer card rows -> action index, and SKIP action index
            offer_slots: list[tuple[int, int, str]] = []  # (card_row, act_idx, card_name)
            skip_act = -1
            for ai in range(len(acts)):
                vb = int(acts[ai, ActionCol.VERB])
                st = int(acts[ai, ActionCol.SRC_TABLE])
                sr = int(acts[ai, ActionCol.SRC_ROW])
                if vb == int(Verb.PICK_OFFER_CARD) and st == int(Table.CARDS) and 0 <= sr < len(cards):
                    if int(cards[sr, CardCol.ZONE]) == int(Zone.OFFER) and not fm._card_has_unsafe_metadata(fr, sr):
                        cn = vocab.name("card", int(cards[sr, CardCol.CARD_ID]))
                        offer_slots.append((sr, ai, cn))
                elif vb == int(Verb.SKIP):
                    skip_act = ai
                elif vb == int(Verb.CHOOSE_OPTION) and st == int(Table.OPTIONS) and 0 <= sr < len(opts):
                    if int(opts[sr, OptionCol.KIND]) == int(OptionKind.CARD_REWARD_ALT):
                        alt_nm = vocab.name("card_reward_alt", int(opts[sr, OptionCol.KEY_ID]))
                        if alt_nm == "SKIP":
                            skip_act = ai

            if skip_act >= 0 and offer_slots:
                r_idx_cur = int(rrec["run_idx"])
                act_cur = max(1, min(3, int(rrec["act"])))
                for cr_s, ai_c, cn in offer_slots:
                    if len(natural_offer_frames[cn]) < 24 and (r_idx_cur not in natural_offer_runs[cn] or len(natural_offer_frames[cn]) < 6):
                        natural_offer_frames[cn].append((fr, h_vec, ai_c, skip_act))
                        if len(natural_offer_raw_frames[cn]) < 12 and r_idx_cur not in natural_offer_runs[cn]:
                            natural_offer_raw_frames[cn].append((raw_b, h_vec, int(cards[cr_s, CardCol.CARD_ID])))
                        natural_offer_runs[cn].add(r_idx_cur)

                # Strictly stratified multi-run, multi-act anchors: <= 1 anchor per run_idx, balanced across Act 1/2/3!
                if len(offer_slots) == 3 and (r_idx_cur not in anchor_runs_seen) and len(anchors_by_act[act_cur]) < 8:
                    anchor_runs_seen.add(r_idx_cur)
                    anchors_by_act[act_cur].append({
                        "frame_idx": f_idx,
                        "run_idx": r_idx_cur,
                        "act": act_cur,
                        "floor": int(rrec["floor"]),
                        "raw_frame": raw_b,
                        "history_vec": h_vec,
                        "offer_card_rows": [x[0] for x in offer_slots],
                        "skip_act": skip_act,
                    })

        elif k_int == int(Kind.MAP):
            fr = proto_mod.parse_frame(raw_b, verify_hashes=False)
            acts = fr.table(Table.ACTIONS)
            mnodes = fr.table(Table.MAP_NODES)
            banned_set = set(rrec.get("banned_rows", []))
            travel_acts: list[tuple[int, int]] = []
            for ai in range(len(acts)):
                if ai in banned_set:
                    continue
                if int(acts[ai, ActionCol.VERB]) == int(Verb.TRAVEL) and int(acts[ai, ActionCol.SRC_TABLE]) == int(Table.MAP_NODES):
                    mr = int(acts[ai, ActionCol.SRC_ROW])
                    if 0 <= mr < len(mnodes):
                        travel_acts.append((ai, mr))
            if len(travel_acts) >= 2:
                unk_targets = [(ai, mr) for ai, mr in travel_acts if int(mnodes[mr, MapNodeCol.POINT_TYPE]) == unk_pt_id]
                if unk_targets:
                    pmno = fr.pub_map_node_odds
                    max_p_fight = 0
                    if pmno is not None and len(pmno) > 0:
                        unk_rows_set = {mr for _, mr in unk_targets}
                        for prow in pmno:
                            if int(prow[PubMapNodeOddsCol.OWNER_MAP_NODE_ROW]) in unk_rows_set:
                                pf = int(prow[PubMapNodeOddsCol.PROB_MONSTER]) + int(prow[PubMapNodeOddsCol.PROB_ELITE])
                                max_p_fight = max(max_p_fight, pf)
                    map_unk_candidates.append({
                        "frame_idx": f_idx,
                        "run_idx": int(rrec["run_idx"]),
                        "split": str(rrec["split"]),
                        "act": int(rrec["act"]),
                        "floor": int(rrec["floor"]),
                        "hp": int(rrec["hp"]),
                        "max_hp": int(rrec["max_hp"]),
                        "chosen_row": int(rrec["chosen_row"]),
                        "raw_frame": raw_b,
                        "history_vec": h_vec,
                        "travel_acts": travel_acts,
                        "unk_targets": unk_targets,
                        "max_p_fight_bp": max_p_fight,
                    })

    # ------------------------------------------------------------------
    # PACK 1: synergy_causal_<CHAR>.npz
    # ------------------------------------------------------------------
    cat_cards = fm.load_card_catalog(vocab_dir)
    card_off, card_rows = tok.layout.regions["card"]
    collectible_cards: list[str] = []
    swappable_cards: list[str] = []
    for vid in range(1, card_rows):
        levels = cat_cards.get(str(vid))
        if not levels:
            continue
        lv0 = levels[0]
        cname = vocab.name("card", vid)
        if not cname or cname.startswith("<"):
            continue
        pool = str(lv0.get("pool", "")).upper()
        rar = str(lv0.get("rarity", ""))
        mp_c = str(lv0.get("multiplayer_constraint", "None"))
        if pool == f"{role}_CARD_POOL" and rar in ("Common", "Uncommon", "Rare") and mp_c in ("None", "SingleplayerOnly"):
            collectible_cards.append(cname)
            try:
                fm._lookup_card_level(cat_cards, vocab, cname, 0)
                swappable_cards.append(cname)
            except ValueError:
                pass
    collectible_cards.sort()
    swappable_set = set(swappable_cards)
    n_pool = len(collectible_cards)
    card_to_pidx = {c: i for i, c in enumerate(collectible_cards)}

    # Interleave anchors across Act 1 / Act 2 / Act 3 so every slice spans distinct runs & all 3 acts!
    card_reward_anchors: list[dict[str, Any]] = []
    for k_i in range(8):
        for act_k in (1, 2, 3):
            if k_i < len(anchors_by_act[act_k]):
                card_reward_anchors.append(anchors_by_act[act_k][k_i])

    # 1a. Real-frame ids.weight[c] = 0 causal shift across up to 18 stratified anchor frames (6 Act1 + 6 Act2 + 6 Act3)
    anchors_id0 = card_reward_anchors[:18]
    orig_margins = np.zeros((n_pool,), dtype=np.float32)
    prior_margins = np.zeros((n_pool,), dtype=np.float32)
    id_zero_delta = np.zeros((n_pool,), dtype=np.float32)
    orig_pick_rate = np.zeros((n_pool,), dtype=np.float32)
    prior_pick_rate = np.zeros((n_pool,), dtype=np.float32)
    eval_frame_counts = np.zeros((n_pool,), dtype=np.int32)

    for ci, cname in enumerate(collectible_cards):
        vid = vocab.id("card", cname)
        test_frames: list[Any] = []
        test_hists: list[np.ndarray] = []
        offer_act_idxs: list[int] = []
        skip_act_idxs: list[int] = []

        if cname in swappable_set and anchors_id0:
            for anc in anchors_id0:
                try:
                    mut_b = fm.swap_offer_card(anc["raw_frame"], vocab, cat_cards, anc["offer_card_rows"][0], cname, new_upgrade=0)
                    pf = proto_mod.parse_frame(mut_b, verify_hashes=True)
                    # Find PICK_OFFER_CARD action pointing to the swapped card_id
                    acts_pf = pf.table(Table.ACTIONS)
                    cards_pf = pf.table(Table.CARDS)
                    c_act = -1
                    s_act = -1
                    opts_pf = pf.table(Table.OPTIONS)
                    for ai in range(len(acts_pf)):
                        vb = int(acts_pf[ai, ActionCol.VERB])
                        st = int(acts_pf[ai, ActionCol.SRC_TABLE])
                        sr = int(acts_pf[ai, ActionCol.SRC_ROW])
                        if vb == int(Verb.PICK_OFFER_CARD) and st == int(Table.CARDS) and int(cards_pf[sr, CardCol.CARD_ID]) == vid:
                            c_act = ai
                        elif vb == int(Verb.SKIP):
                            s_act = ai
                        elif vb == int(Verb.CHOOSE_OPTION) and st == int(Table.OPTIONS) and 0 <= sr < len(opts_pf):
                            if int(opts_pf[sr, OptionCol.KIND]) == int(OptionKind.CARD_REWARD_ALT):
                                if vocab.name("card_reward_alt", int(opts_pf[sr, OptionCol.KEY_ID])) == "SKIP":
                                    s_act = ai
                    if c_act >= 0 and s_act >= 0:
                        test_frames.append(pf)
                        test_hists.append(anc["history_vec"])
                        offer_act_idxs.append(c_act)
                        skip_act_idxs.append(s_act)
                except ValueError:
                    continue

        if not test_frames and natural_offer_frames.get(cname):
            for pf, hv, c_act, s_act in natural_offer_frames[cname]:
                test_frames.append(pf)
                test_hists.append(hv)
                offer_act_idxs.append(c_act)
                skip_act_idxs.append(s_act)

        if not test_frames:
            continue

        z_orig_list = _score_frames(test_frames, test_hists)
        learned_row = card_off + vid
        saved_vec = net.ids.weight.data[learned_row].clone()
        try:
            net.ids.weight.data[learned_row].zero_()
            z_zero_list = _score_frames(test_frames, test_hists)
        finally:
            net.ids.weight.data[learned_row].copy_(saved_vec)

        d_orig = np.array([float(z[ca] - z[sa]) for z, ca, sa in zip(z_orig_list, offer_act_idxs, skip_act_idxs)], dtype=np.float32)
        d_zero = np.array([float(z[ca] - z[sa]) for z, ca, sa in zip(z_zero_list, offer_act_idxs, skip_act_idxs)], dtype=np.float32)
        orig_margins[ci] = float(d_orig.mean())
        prior_margins[ci] = float(d_zero.mean())
        id_zero_delta[ci] = float((d_zero - d_orig).mean())
        orig_pick_rate[ci] = float((d_orig > 0.0).mean())
        prior_pick_rate[ci] = float((d_zero > 0.0).mean())
        eval_frame_counts[ci] = len(test_frames)

    # 1b. Dense all-pairs conditional marginal logit synergy matrix S(x | y) (subtracting neutral basic addition control)
    # Stratified across M_syn = 6 distinct-run anchors (2 Act1 + 2 Act2 + 2 Act3), plus real natural offer templates for X-cost/Star-cost cards!
    anchors_syn = card_reward_anchors[:6]
    swappable_sorted = [c for c in collectible_cards if c in swappable_set]
    nonswappable_sorted = [c for c in collectible_cards if c not in swappable_set]
    triplets: list[list[str]] = [swappable_sorted[i : i + 3] for i in range(0, len(swappable_sorted), 3)]
    syn_mat = np.zeros((n_pool, n_pool), dtype=np.float32)

    def _add_any_card_to_deck(base_raw: bytes, card_nm: str) -> bytes:
        if card_nm in swappable_set:
            return fm.add_deck_cards(base_raw, vocab, cat_cards, [(card_nm, 0, 1)])
        if card_nm not in xcost_deck_templates:
            raise ValueError(f"Missing natural X-cost/Star-cost template for {card_nm}")
        rtpl, vtpls = xcost_deck_templates[card_nm]
        fr_in = proto_mod.parse_frame(base_raw, verify_hashes=True)
        entries = fm._extract_card_entries(fr_in)
        entries.append((None, rtpl.copy(), [v.copy() for v in vtpls]))
        mut_out = fm._rewrite_cards_and_vars(fr_in, entries, deck_count_delta=1)
        proto_mod.check_frame(proto_mod.parse_frame(mut_out, verify_hashes=True))
        return mut_out

    if anchors_syn and triplets:
        # Pre-build base offer-swapped raw frames: list of (raw_bytes, history_vec, [(card_name, vid), ...])
        offer_templates: list[tuple[bytes, np.ndarray, list[tuple[str, int]]]] = []
        for anc in anchors_syn:
            for trip in triplets:
                cur_b = anc["raw_frame"]
                placed: list[tuple[str, int]] = []
                ok_t = True
                for slot_i, cn in enumerate(trip):
                    try:
                        fr_tmp = proto_mod.parse_frame(cur_b, verify_hashes=False)
                        c_tbl = fr_tmp.table(Table.CARDS)
                        off_rows_now = [
                            ri for ri in range(len(c_tbl))
                            if int(c_tbl[ri, CardCol.ZONE]) == int(Zone.OFFER) and int(c_tbl[ri, CardCol.SEAT]) == 0
                        ]
                        cur_b = fm.swap_offer_card(cur_b, vocab, cat_cards, off_rows_now[slot_i], cn, new_upgrade=0)
                        placed.append((cn, vocab.id("card", cn)))
                    except ValueError:
                        ok_t = False
                        break
                if ok_t and placed:
                    offer_templates.append((cur_b, anc["history_vec"], placed))

        # Include real multi-run C#-emitted offer frames for X-cost / Star-cost cards so their rows are measured!
        for ns_cn in nonswappable_sorted:
            for nat_b, nat_hv, nat_vid in natural_offer_raw_frames.get(ns_cn, [])[:6]:
                offer_templates.append((nat_b, nat_hv, [(ns_cn, nat_vid)]))

        def _eval_margin_vector_given_deck_add(add_card_nm: str | None) -> tuple[np.ndarray, np.ndarray]:
            sums = np.zeros((n_pool,), dtype=np.float64)
            cnts = np.zeros((n_pool,), dtype=np.int32)
            batch_f: list[Any] = []
            batch_h: list[np.ndarray] = []
            batch_meta: list[tuple[list[tuple[int, int]], int]] = []

            for tpl_b, hv, placed in offer_templates:
                try:
                    use_b = _add_any_card_to_deck(tpl_b, add_card_nm) if add_card_nm else tpl_b
                    pf = proto_mod.parse_frame(use_b, verify_hashes=True)
                except ValueError:
                    continue
                acts_pf = pf.table(Table.ACTIONS)
                cards_pf = pf.table(Table.CARDS)
                opts_pf = pf.table(Table.OPTIONS)
                s_act = -1
                vid_to_act: dict[int, int] = {}
                for ai in range(len(acts_pf)):
                    vb = int(acts_pf[ai, ActionCol.VERB])
                    st = int(acts_pf[ai, ActionCol.SRC_TABLE])
                    sr = int(acts_pf[ai, ActionCol.SRC_ROW])
                    if vb == int(Verb.PICK_OFFER_CARD) and st == int(Table.CARDS):
                        vid_to_act[int(cards_pf[sr, CardCol.CARD_ID])] = ai
                    elif vb == int(Verb.SKIP):
                        s_act = ai
                    elif vb == int(Verb.CHOOSE_OPTION) and st == int(Table.OPTIONS) and 0 <= sr < len(opts_pf):
                        if int(opts_pf[sr, OptionCol.KIND]) == int(OptionKind.CARD_REWARD_ALT):
                            if vocab.name("card_reward_alt", int(opts_pf[sr, OptionCol.KEY_ID])) == "SKIP":
                                s_act = ai
                if s_act < 0:
                    continue
                pairs_here = [(card_to_pidx[cn], vid_to_act[v]) for cn, v in placed if v in vid_to_act]
                if not pairs_here:
                    continue
                batch_f.append(pf)
                batch_h.append(hv)
                batch_meta.append((pairs_here, s_act))

            z_all = _score_frames(batch_f, batch_h)
            for z_vec, (pairs_here, s_act) in zip(z_all, batch_meta):
                z_skip = float(z_vec[s_act])
                for pidx, c_act in pairs_here:
                    sums[pidx] += float(z_vec[c_act]) - z_skip
                    cnts[pidx] += 1
            means = np.divide(sums, np.maximum(1, cnts), dtype=np.float64)
            return means, cnts

        strike_nm, defend_nm = BASIC_NEUTRALS_BY_CHAR[role]
        m_strike, cnt_neut = _eval_margin_vector_given_deck_add(strike_nm)
        m_defend, _ = _eval_margin_vector_given_deck_add(defend_nm)
        m_neutral = 0.5 * (m_strike + m_defend)

        for cond_y in collectible_cards:
            yi = card_to_pidx[cond_y]
            if (cond_y not in swappable_set) and (cond_y not in xcost_deck_templates):
                continue
            m_y, cnt_y = _eval_margin_vector_given_deck_add(cond_y)
            valid = (cnt_y > 0) & (cnt_neut > 0)
            syn_mat[valid, yi] = (m_y[valid] - m_neutral[valid]).astype(np.float32)
            # Zero self-duplicate diagonal (separate duplicate-copy effect captured by MacroObsV1 copies_owned)
            syn_mat[yi, yi] = 0.0

    nonzero_syn_row_mask = np.linalg.norm(syn_mat, axis=1) > 1e-8
    nonzero_syn_col_mask = np.linalg.norm(syn_mat, axis=0) > 1e-8
    syn_path = cf_dir / f"synergy_causal_{role}.npz"
    np.savez_compressed(
        syn_path,
        role=np.array(role),
        card_names=np.array(collectible_cards),
        swappable_mask=np.array([c in swappable_set for c in collectible_cards], dtype=np.bool_),
        synergy_covered_row_mask=nonzero_syn_row_mask.astype(np.bool_),
        synergy_covered_col_mask=nonzero_syn_col_mask.astype(np.bool_),
        eval_frame_counts=eval_frame_counts,
        orig_margin_vs_skip=orig_margins,
        prior_only_margin_vs_skip=prior_margins,
        id_zero_delta_skip=id_zero_delta,
        learned_id_premium=(-id_zero_delta).astype(np.float32),
        orig_pick_rate=orig_pick_rate,
        prior_only_pick_rate=prior_pick_rate,
        synergy_matrix=syn_mat,  # shape (N_cards, N_cards): entry [x, y] = ΔD(offer x vs skip | +1 deck y vs +1 basic)
    )
    os.chmod(syn_path, 0o600)
    syn_sha = sha256_file(syn_path)

    # Top stereotype bias & synergy pairs summary
    valid_idxs = [i for i in range(n_pool) if eval_frame_counts[i] > 0]
    most_penalized_by_id = sorted(valid_idxs, key=lambda i: -float(id_zero_delta[i]))[:5]
    most_boosted_by_id = sorted(valid_idxs, key=lambda i: float(id_zero_delta[i]))[:5]
    flat_syn_pairs: list[tuple[float, str, str]] = []
    for xi in range(n_pool):
        for yi in range(n_pool):
            if xi != yi and abs(float(syn_mat[xi, yi])) > 0:
                flat_syn_pairs.append((float(syn_mat[xi, yi]), collectible_cards[xi], collectible_cards[yi]))
    flat_syn_pairs.sort(key=lambda t: -t[0])

    # ------------------------------------------------------------------
    # PACK 2: map_pmno_5state_<CHAR>.pt
    # ------------------------------------------------------------------
    # Prioritize multi-branch Unknown frames with highest PMNO fight probability (up to max_map_forks frames/char)
    map_unk_candidates.sort(key=lambda c: (-c["max_p_fight_bp"], c["hp"] / max(1, c["max_hp"])))
    selected_map_cands = map_unk_candidates[: int(max_map_forks)]

    route_parity_checked = 0
    route_parity_exact = 0
    five_states = ("Monster", "Elite", "Treasure", "Shop", "Event")
    pt_ids_5 = {
        "Monster": vocab.id("enum:MapPointType", "Monster"),
        "Elite": vocab.id("enum:MapPointType", "Elite"),
        "Treasure": vocab.id("enum:MapPointType", "Treasure"),
        "Shop": vocab.id("enum:MapPointType", "Shop"),
        "Event": unk_pt_id,
    }

    map_records: list[dict[str, Any]] = []
    flips_5state = 0
    flips_pmno35_hp60 = 0
    denom_pmno35_hp60 = 0
    flips_pmno40_hp50 = 0
    denom_pmno40_hp50 = 0
    flips_soft_mfight = 0
    validated_5state_frames = 0

    for mc in selected_map_cands:
        fr0 = proto_mod.parse_frame(mc["raw_frame"], verify_hashes=True)
        mnodes0 = fr0.table(Table.MAP_NODES)
        medges0 = fr0.table(schema_mod.Table.MAP_EDGES)
        route0 = fr0.route
        pmno0 = fr0.pub_map_node_odds
        if route0 is None or pmno0 is None:
            continue

        re_rt0 = recompute_route_table(mnodes0, medges0, vocab, schema_mod)
        route_parity_checked += 1
        if np.array_equal(re_rt0, route0):
            route_parity_exact += 1
        else:
            continue

        # Pick primary reachable Unknown target node (prefer chosen_row if Unknown, else highest-PMNO reachable Unknown)
        unk_Map = dict(mc["unk_targets"])  # act_idx -> node_row
        all_unk_nodes = sorted({mr for _, mr in mc["unk_targets"]})
        all_unk_set = set(all_unk_nodes)
        n_unk_branches = len(all_unk_nodes)
        if mc["chosen_row"] in unk_Map:
            tgt_act, tgt_node = mc["chosen_row"], unk_Map[mc["chosen_row"]]
        else:
            tgt_act, tgt_node = mc["unk_targets"][0]

        # Extract exact 5-state probabilities for tgt_node from Table 25 PUB_MAP_NODE_ODDS
        pmno_match = [r for r in pmno0 if int(r[PubMapNodeOddsCol.OWNER_MAP_NODE_ROW]) == tgt_node]
        if not pmno_match:
            continue
        prow = pmno_match[0]
        probs_5 = np.array([
            float(prow[PubMapNodeOddsCol.PROB_MONSTER]),
            float(prow[PubMapNodeOddsCol.PROB_ELITE]),
            float(prow[PubMapNodeOddsCol.PROB_TREASURE]),
            float(prow[PubMapNodeOddsCol.PROB_SHOP]),
            float(prow[PubMapNodeOddsCol.PROB_EVENT]),
        ], dtype=np.float32) / 10000.0
        p_sum = float(probs_5.sum())
        if p_sum <= 0.0:
            continue
        probs_5 = probs_5 / p_sum
        p_fight_val = float(probs_5[0] + probs_5[1])

        # Build 5 protocol-consistent expanded frames (symmetrically mutating all reachable choice-floor Unknown nodes
        # so multi-? forks never leave an unexpanded sibling ? with an artificial m_fight=0 blindspot bonus!)
        exp_frames: list[Any] = [fr0]
        exp_hists: list[np.ndarray] = [mc["history_vec"]]
        ok_all5 = True
        for st_name in five_states:
            new_mn = mnodes0.copy()
            for u_node in all_unk_nodes:
                new_mn[u_node, MapNodeCol.POINT_TYPE] = int(pt_ids_5[st_name])
            new_rt = recompute_route_table(new_mn, medges0, vocab, schema_mod)
            if st_name == "Event":
                new_pm = pmno0.copy()
                for ri in range(len(new_pm)):
                    if int(new_pm[ri, PubMapNodeOddsCol.OWNER_MAP_NODE_ROW]) in all_unk_set:
                        new_pm[ri, PubMapNodeOddsCol.PROB_MONSTER : PubMapNodeOddsCol.PROB_EVENT + 1] = [0, 0, 0, 0, 10000]
            else:
                keep_mask = np.array(
                    [int(pmno0[ri, PubMapNodeOddsCol.OWNER_MAP_NODE_ROW]) not in all_unk_set for ri in range(len(pmno0))],
                    dtype=np.bool_,
                )
                new_pm = pmno0[keep_mask].copy()
            try:
                mut_raw = _pack_map_5state_frame(fr0, new_mn, new_rt, new_pm, proto_mod, schema_mod)
                parsed_5 = proto_mod.parse_frame(mut_raw, verify_hashes=True)
                proto_mod.check_frame(parsed_5)
                exp_frames.append(parsed_5)
                exp_hists.append(mc["history_vec"])
                validated_5state_frames += 1
            except Exception:
                ok_all5 = False
                break
        if not ok_all5:
            continue

        # Score [orig, Monster, Elite, Treasure, Shop, Event] in one batch
        z_6 = _score_frames(exp_frames, exp_hists)
        t_acts = [ai for ai, _ in mc["travel_acts"]]
        z_orig_tr = np.array([float(z_6[0][ai]) for ai in t_acts], dtype=np.float32)
        z_orig_centered = z_orig_tr - float(z_orig_tr.mean())

        z_states_centered = np.zeros((5, len(t_acts)), dtype=np.float32)
        for ki in range(5):
            zk = np.array([float(z_6[1 + ki][ai]) for ai in t_acts], dtype=np.float32)
            z_states_centered[ki] = zk - float(zk.mean())
        z_exp_centered = (probs_5[:, None] * z_states_centered).sum(axis=0).astype(np.float32)

        # Zero-parameter m_fight softening control on fr0!
        saved_tm = None
        saved_mo = None
        try:
            if net.tactical_mech is not None:
                saved_tm = float(net.tactical_mech._mp_type_tbl[unk_pt_id, 4].item())
                net.tactical_mech._mp_type_tbl[unk_pt_id, 4] = p_fight_val
            if net.macro_obs_v1 is not None:
                saved_mo = float(net.macro_obs_v1._mp_type_tbl[unk_pt_id, 4].item())
                net.macro_obs_v1._mp_type_tbl[unk_pt_id, 4] = p_fight_val
            z_soft_all = _score_frames([fr0], [mc["history_vec"]])[0]
        finally:
            if net.tactical_mech is not None and saved_tm is not None:
                net.tactical_mech._mp_type_tbl[unk_pt_id, 4] = saved_tm
            if net.macro_obs_v1 is not None and saved_mo is not None:
                net.macro_obs_v1._mp_type_tbl[unk_pt_id, 4] = saved_mo

        z_soft_tr = np.array([float(z_soft_all[ai]) for ai in t_acts], dtype=np.float32)
        z_soft_centered = z_soft_tr - float(z_soft_tr.mean())

        top_orig = int(np.argmax(z_orig_centered))
        top_5st = int(np.argmax(z_exp_centered))
        top_soft = int(np.argmax(z_soft_centered))
        flipped_5st = (top_5st != top_orig)
        if flipped_5st:
            flips_5state += 1
        if top_soft != top_orig:
            flips_soft_mfight += 1

        hp_frac = float(mc["hp"]) / max(1.0, float(mc["max_hp"]))
        if p_fight_val >= 0.35 and hp_frac < 0.60:
            denom_pmno35_hp60 += 1
            if flipped_5st:
                flips_pmno35_hp60 += 1
        if p_fight_val >= 0.40 and hp_frac <= 0.50:
            denom_pmno40_hp50 += 1
            if flipped_5st:
                flips_pmno40_hp50 += 1

        # Blindspot tax on target Unknown branch vs best deterministic non-Unknown alternative (fallback to best alt if all branches Unknown)
        tgt_pos = t_acts.index(tgt_act) if tgt_act in t_acts else top_orig
        non_unk_alt_pos = [pi for pi in range(len(t_acts)) if pi != tgt_pos and t_acts[pi] not in unk_Map]
        alt_positions = non_unk_alt_pos if non_unk_alt_pos else [pi for pi in range(len(t_acts)) if pi != tgt_pos]
        best_alt_pos = max(alt_positions, key=lambda pi: float(z_orig_centered[pi]))
        d_orig_ab = float(z_orig_centered[tgt_pos] - z_orig_centered[best_alt_pos])
        d_exp_ab = float(z_exp_centered[tgt_pos] - z_exp_centered[best_alt_pos])
        d_mon_ab = float(z_states_centered[0, tgt_pos] - z_states_centered[0, best_alt_pos])
        d_soft_ab = float(z_soft_centered[tgt_pos] - z_soft_centered[best_alt_pos])

        map_records.append({
            "frame_idx": mc["frame_idx"],
            "run_idx": mc["run_idx"],
            "split": mc["split"],
            "act": mc["act"],
            "floor": mc["floor"],
            "hp_frac": round(hp_frac, 4),
            "target_node_row": tgt_node,
            "n_unk_branches": n_unk_branches,
            "has_non_unk_alternative": bool(len(non_unk_alt_pos) > 0),
            "travel_action_rows": t_acts,
            "pmno_probs_5": probs_5,
            "p_fight": round(p_fight_val, 4),
            "z_orig_centered": z_orig_centered,
            "z_states_5_centered": z_states_centered,
            "z_expected_pmno_centered": z_exp_centered,
            "z_soft_mfight_centered": z_soft_centered,
            "margin_unk_vs_alt_orig": round(d_orig_ab, 5),
            "margin_unk_vs_alt_expected_5state": round(d_exp_ab, 5),
            "margin_unk_vs_alt_if_monster": round(d_mon_ab, 5),
            "margin_unk_vs_alt_soft_mfight": round(d_soft_ab, 5),
            "blindspot_margin_overestimate": round(d_orig_ab - d_exp_ab, 5),
            "top1_flipped_under_5state": flipped_5st,
            "top1_matches_5state_under_soft_mfight": bool(top_soft == top_5st),
        })

    n_single_unk = sum(1 for r in map_records if r["n_unk_branches"] == 1)
    n_multi_unk = sum(1 for r in map_records if r["n_unk_branches"] >= 2)
    map_pt_path = cf_dir / f"map_pmno_5state_{role}.pt"
    map_bundle = {
        "role": role,
        "state_order": five_states,
        "symmetric_multi_unk_expansion": True,
        "n_evaluated_forks": len(map_records),
        "n_single_unk_forks": n_single_unk,
        "n_multi_unk_forks": n_multi_unk,
        "route_table_bit_exact_checked": route_parity_checked,
        "route_table_bit_exact_matched": route_parity_exact,
        "validated_5state_frames": validated_5state_frames,
        "top1_flip_count_5state": flips_5state,
        "top1_flip_rate_5state": round(flips_5state / max(1, len(map_records)), 4),
        "crisis_pmno35_hp60_denom": denom_pmno35_hp60,
        "crisis_pmno35_hp60_flip_count": flips_pmno35_hp60,
        "crisis_pmno35_hp60_flip_rate": round(flips_pmno35_hp60 / max(1, denom_pmno35_hp60), 4),
        "crisis_pmno40_hp50_denom": denom_pmno40_hp50,
        "crisis_pmno40_hp50_flip_count": flips_pmno40_hp50,
        "crisis_pmno40_hp50_flip_rate": round(flips_pmno40_hp50 / max(1, denom_pmno40_hp50), 4),
        "soft_mfight_flip_count": flips_soft_mfight,
        "soft_mfight_5state_top1_agreement": round(
            sum(1 for r in map_records if r["top1_matches_5state_under_soft_mfight"]) / max(1, len(map_records)), 4
        ),
        "mean_blindspot_margin_overestimate": round(
            float(np.mean([r["blindspot_margin_overestimate"] for r in map_records])) if map_records else 0.0, 5
        ),
        "records": map_records,
    }
    torch.save(map_bundle, map_pt_path)
    os.chmod(map_pt_path, 0o600)
    map_sha = sha256_file(map_pt_path)

    dt = round(time.perf_counter() - t0, 2)
    return {
        "role": role,
        "wall_seconds": dt,
        "synergy_meta": {
            "file": syn_path.name,
            "bytes": syn_path.stat().st_size,
            "sha256": syn_sha,
            "n_collectible_cards": n_pool,
            "n_swappable_cards": len(swappable_sorted),
            "n_synergy_covered_rows": int(nonzero_syn_row_mask.sum()),
            "n_synergy_covered_cols": int(nonzero_syn_col_mask.sum()),
            "anchors_id0_distinct_runs": len({a["run_idx"] for a in anchors_id0}),
            "anchors_id0_acts_distribution": {
                f"act_{ak}": sum(1 for a in anchors_id0 if a["act"] == ak) for ak in (1, 2, 3)
            },
            "anchors_syn_distinct_runs": len({a["run_idx"] for a in anchors_syn}),
            "anchors_syn_run_act_pairs": [[a["run_idx"], a["act"], a["floor"]] for a in anchors_syn],
            "top_negative_learned_id_bias": [
                {
                    "card_id": collectible_cards[i],
                    "orig_margin_vs_skip": round(float(orig_margins[i]), 4),
                    "prior_only_margin_vs_skip": round(float(prior_margins[i]), 4),
                    "id_zero_delta_skip": round(float(id_zero_delta[i]), 4),
                }
                for i in most_penalized_by_id
            ],
            "top_positive_learned_id_premium": [
                {
                    "card_id": collectible_cards[i],
                    "orig_margin_vs_skip": round(float(orig_margins[i]), 4),
                    "prior_only_margin_vs_skip": round(float(prior_margins[i]), 4),
                    "id_zero_delta_skip": round(float(id_zero_delta[i]), 4),
                }
                for i in most_boosted_by_id
            ],
            "top_causal_synergy_pairs": [
                {"offer_card": x, "given_deck_card": y, "delta_margin_vs_neutral": round(v, 4)}
                for v, x, y in flat_syn_pairs[:10]
            ],
        },
        "map_meta": {
            "file": map_pt_path.name,
            "bytes": map_pt_path.stat().st_size,
            "sha256": map_sha,
            "symmetric_multi_unk_expansion": True,
            "n_evaluated_forks": len(map_records),
            "n_single_unk_forks": n_single_unk,
            "n_multi_unk_forks": n_multi_unk,
            "route_table_bit_exact": f"{route_parity_exact}/{route_parity_checked}",
            "validated_5state_frames": validated_5state_frames,
            "top1_flip_count_5state": flips_5state,
            "top1_flip_rate_5state": map_bundle["top1_flip_rate_5state"],
            "crisis_pmno35_hp60_flips": f"{flips_pmno35_hp60}/{denom_pmno35_hp60}",
            "crisis_pmno40_hp50_flips": f"{flips_pmno40_hp50}/{denom_pmno40_hp50}",
            "soft_mfight_5state_top1_agreement": map_bundle["soft_mfight_5state_top1_agreement"],
            "mean_blindspot_margin_overestimate": map_bundle["mean_blindspot_margin_overestimate"],
        },
    }


# ==============================================================================
# Pack 3 worker: CRN Single-Combat Paired Rollouts (CombatFork via exact prefix replay)
# ==============================================================================
def _combat_paired_worker(args_tuple: tuple[Any, ...]) -> list[dict[str, Any]]:
    (
        worker_id,
        base_str,
        adv_str,
        host_str,
        lens_ro_str,
        spirenet_w_str,
        role,
        cand_chunk,
    ) = args_tuple

    os.environ["OMP_NUM_THREADS"] = "2"
    import torch

    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["DOTNET_ROOT"] = f"{base_str}/dotnet"
    os.environ["DOTNET_EnableCrashReport"] = "0"
    os.environ["DOTNET_GCConserveMemory"] = "9"
    os.environ["DOTNET_PROCESSOR_COUNT"] = "1"
    os.environ["LD_LIBRARY_PATH"] = f"{base_str}/runtime-libs/icu73:" + os.environ.get("LD_LIBRARY_PATH", "")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)

    for p in (lens_ro_str, f"{adv_str}/server"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import spire

    host_spire = f"{host_str}/py/spire"
    if host_spire not in spire.__path__:
        spire.__path__.append(host_spire)

    import infer
    from exact_mechanics import check_combat_dominance
    from frame_extractor import extract_combat_dominance_snapshot
    from radar_dataset import RadarFeatureBuilder
    from spire.actor import EpisodeJob, parse_lineup
    from spire.cycle import CycleBan
    from spire.history import PublicHistory
    from spire.host import HostConfig, HostProcess
    from spire.proto import parse_frame
    from spire.schema import ActionCol, G, Result, SeatCol, Table, Verb

    base = Path(base_str)
    host_root = Path(host_str)
    vocab_dir = Path(adv_str) / "vocab"
    m = infer.load_model(
        spirenet_w_str,
        device=torch.device("cpu"),
        weights="ema",
        rules_mode="free",
        vocab_dir=vocab_dir,
    )
    net, tok, vocab = m.net, m.tok, m.vocab
    net.eval()
    d_model = int(net.config.d_model)
    reset_flags = int(m.reset_flags)
    chars = parse_lineup(role, vocab)

    cap_box: dict[str, Any] = {"a_final": None, "raw_score": None}
    net.act_score.register_forward_pre_hook(lambda _mod, inp: cap_box.__setitem__("a_final", inp[0].detach().float()))
    net.act_score.register_forward_hook(lambda _mod, _inp, out: cap_box.__setitem__("raw_score", out.detach().float()))

    builder = RadarFeatureBuilder(vocab_dir / "vocab.json", vocab_dir / "catalog.json")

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

    def _make_trackers():
        tc = tok.config
        hist = PublicHistory(tok.width) if tc.public_history else None
        cyc_kw: dict[str, Any] = {}
        if getattr(tc, "mask_dominated_potion_discard", False):
            cyc_kw["mask_dominated_potion_discard"] = True
        if getattr(tc, "mask_reward_relic_before_card", False):
            cyc_kw["mask_reward_relic_before_card"] = True
        cyc = CycleBan(vocab, commit_select=tc.commit_select, removal=m.removal, mode=tc.rules_mode, **cyc_kw) if tc.cycle_ban else None
        return hist, cyc

    host = HostProcess(host_cfg)
    results: list[dict[str, Any]] = []
    try:
        for cand in cand_chunk:
            top_actions: list[int] = [int(x) for x in cand["top_legal_actions"]]
            if len(top_actions) < 2:
                continue
            prefix: list[int] = [int(x) for x in cand["action_prefix"]]
            seed_str = str(cand["seed"])
            orig_fr_archived = parse_frame(cand["raw_frame"], verify_hashes=False)

            branch_outcomes: list[dict[str, Any]] = []
            fork_a_final_by_act: dict[int, list[float]] = {}
            fork_logit_by_act: dict[int, float] = {}
            crn_parity_ok = True

            for b_idx, forced_act in enumerate(top_actions):
                rc = EpisodeJob(chars, role, 10, seed_str).reset_cmd(reset_flags, max_decisions=20_000)
                fr = host.reset_with(rc)
                prev = fr
                hist, cyc = _make_trackers()

                # Fast deterministic prefix replay (zero PyTorch forward pass during prefix!)
                for p_act in prefix:
                    if hist is not None or cyc is not None:
                        enc_p = tok.encode_batch([fr], sort=False)
                        samp_p = enc_p.samples()[0]
                        if hist is not None:
                            _ = hist.observe(fr)
                            hist.record(fr, samp_p, p_act)
                        if cyc is not None:
                            cyc.observe(fr, samp_p)
                            cyc.record(fr, p_act)
                    nf = host.step(p_act)
                    if nf.elided:
                        nf.resolve_elided(prev)
                    prev = nf
                    fr = nf

                if fr.is_terminal or int(fr.n_actions) != int(orig_fr_archived.n_actions):
                    crn_parity_ok = False
                    break

                seats_fk = fr.table(Table.SEATS)
                hp_fork = int(seats_fk[0, SeatCol.HP]) if len(seats_fk) else int(cand["hp"])
                fight_key_0 = (int(fr.gvals[G.TOTAL_FLOOR]), int(fr.gvals[G.COMBATS_WON]))

                # Evaluate fork state once on branch 0 to capture exact float32 a_final & logits + Layer-0 dominance
                enc_fk = tok.encode_batch([fr], sort=False)
                samp_fk = enc_fk.samples()[0]
                if hist is not None:
                    enc_fk.history[0] = hist.observe(fr)
                if cyc is not None:
                    cyc.observe(fr, samp_fk)

                if b_idx == 0:
                    batch_fk = tok.collate_encoded(enc_fk, 0, 1)
                    with torch.inference_mode():
                        _ = net(batch_fk)
                    A_pad = int(batch_fk["act_mask"].shape[1])
                    af_np = cap_box["a_final"].view(A_pad, d_model).cpu().numpy()
                    rs_np = cap_box["raw_score"].view(A_pad).cpu().numpy()
                    for ta in top_actions:
                        fork_a_final_by_act[ta] = [round(float(x), 6) for x in af_np[ta]]
                        fork_logit_by_act[ta] = round(float(rs_np[ta]), 6)

                dom_snap = extract_combat_dominance_snapshot(fr, vocab, builder, top_action_idx=forced_act)
                dom_alerts = check_combat_dominance(dom_snap, lang="en")
                dom_rules = [str(a.get("rule_id", "")) for a in dom_alerts]

                # Step forced branch action
                acts_fk = fr.table(Table.ACTIONS)
                pots_used = 1 if int(acts_fk[forced_act, ActionCol.VERB]) == int(Verb.USE_POTION) else 0
                steps_in_fight = 1
                if hist is not None:
                    hist.record(fr, samp_fk, forced_act)
                if cyc is not None:
                    cyc.record(fr, forced_act)

                nf = host.step(forced_act)
                if nf.elided:
                    nf.resolve_elided(prev)
                prev = nf
                fr = nf

                # Roll out ONLY the remainder of this single combat with deterministic greedy SpireNet v2.2
                while (not fr.is_terminal) and (int(fr.gvals[G.IN_COMBAT]) != 0):
                    fk_now = (int(fr.gvals[G.TOTAL_FLOOR]), int(fr.gvals[G.COMBATS_WON]))
                    if fk_now != fight_key_0 or steps_in_fight >= 250:
                        break
                    enc_s = tok.encode_batch([fr], sort=False)
                    samp_s = enc_s.samples()[0]
                    if hist is not None:
                        enc_s.history[0] = hist.observe(fr)
                    if cyc is not None:
                        cyc.observe(fr, samp_s)
                    batch_s = tok.collate_encoded(enc_s, 0, 1)
                    with torch.inference_mode():
                        out_s = net(batch_s)
                    ml_s = out_s["logits"][0, : int(fr.n_actions)].float().cpu().numpy()
                    leg_s = np.isfinite(ml_s)
                    a_next = int(np.argmax(np.where(leg_s, ml_s, -np.inf)))
                    if int(fr.table(Table.ACTIONS)[a_next, ActionCol.VERB]) == int(Verb.USE_POTION):
                        pots_used += 1
                    if hist is not None:
                        hist.record(fr, samp_s, a_next)
                    if cyc is not None:
                        cyc.record(fr, a_next)
                    steps_in_fight += 1
                    nf = host.step(a_next)
                    if nf.elided:
                        nf.resolve_elided(prev)
                    prev = nf
                    fr = nf

                survived = True
                if fr.is_terminal and fr.result != Result.WIN:
                    survived = False
                    hp_end = 0
                    net_hp_loss = hp_fork + 100  # heavy death penalty in single-fight loss metric
                else:
                    seats_end = fr.table(Table.SEATS)
                    hp_end = int(seats_end[0, SeatCol.HP]) if len(seats_end) else hp_fork
                    # Note: net_hp_loss can be negative if Burning Blood / Meat on the Bone healed more than damage taken!
                    net_hp_loss = hp_fork - hp_end

                branch_outcomes.append({
                    "action_row": forced_act,
                    "is_model_top1": bool(b_idx == 0),
                    "raw_logit": fork_logit_by_act.get(forced_act, 0.0),
                    "survived_fight": survived,
                    "hp_at_fork": hp_fork,
                    "hp_after_fight": hp_end,
                    "single_fight_net_hp_loss": int(net_hp_loss),
                    "potions_used_from_fork": int(pots_used),
                    "remaining_fight_steps": int(steps_in_fight),
                    "layer0_dominance_alerts": dom_rules,
                    "a_final_float32": fork_a_final_by_act.get(forced_act, []),
                })

            if not crn_parity_ok or len(branch_outcomes) < 2:
                continue

            top1_out = branch_outcomes[0]
            best_hp_out = min(
                branch_outcomes,
                key=lambda b: (b["single_fight_net_hp_loss"] + 12 * b["potions_used_from_fork"], -b["raw_logit"]),
            )
            hp_regret_top1 = int(top1_out["single_fight_net_hp_loss"] - best_hp_out["single_fight_net_hp_loss"])
            pot_regret_top1 = int(top1_out["potions_used_from_fork"] - best_hp_out["potions_used_from_fork"])

            results.append({
                "character": role,
                "run_idx": int(cand["run_idx"]),
                "seed_fp": str(cand["seed_fp"]),
                "split": str(cand["split"]),
                "seq": int(cand["seq"]),
                "act": int(cand["act"]),
                "floor": int(cand["floor"]),
                "pwin_at_fork": float(cand["pwin"]),
                "entropy_norm": float(cand["entropy_norm"]),
                "has_vuln_opp": bool(cand["has_vuln_opp"]),
                "has_avoid_et_opp": bool(cand["has_avoid_et_opp"]),
                "top1_hp_regret_vs_best_branch": hp_regret_top1,
                "top1_potion_regret_vs_best_branch": pot_regret_top1,
                "top1_strictly_suboptimal_crn": bool(
                    (hp_regret_top1 > 0 and pot_regret_top1 >= 0) or (pot_regret_top1 > 0 and hp_regret_top1 >= 0)
                ),
                "branches": branch_outcomes,
            })
    finally:
        try:
            host.close()
        except Exception:
            pass
    return results


def run_p06(
    base_dir: Path,
    out_dir: Path,
    lens_ro_dir: Path,
    tier_subdir: str = "tier2k",
    max_map_forks_per_role: int = 240,
    max_combat_states_per_role: int = 72,
    combat_workers: int = 18,
    skip_combat_paired: bool = False,
    threads_per_role: int = 0,
) -> dict[str, Any]:
    os.umask(0o077)
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    from load_whitebox_data import iter_raw_frames_archive

    cf_dir = out_dir / "counterfactuals"
    cf_dir.mkdir(parents=True, exist_ok=True)
    t_global0 = time.perf_counter()
    ctx = mp.get_context("spawn")

    # Stage A: Run Pack 1 (synergy_causal) + Pack 2 (map_pmno_5state) across all 6 characters in parallel
    avail_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 18)
    thr_per_role = threads_per_role if threads_per_role > 0 else max(1, min(8, avail_cpus // 6))
    print(
        f"[P06 Stage A] building synergy_causal_<CHAR>.npz + map_pmno_5state_<CHAR>.pt across 6 characters "
        f"(threads_per_role={thr_per_role}, max_map_forks={max_map_forks_per_role})...",
        flush=True,
    )
    t_a0 = time.perf_counter()
    stage_a_args = [
        (role, str(base_dir), str(out_dir), str(lens_ro_dir), tier_subdir, thr_per_role, max_map_forks_per_role)
        for role in CHARACTERS
    ]
    with ctx.Pool(processes=len(CHARACTERS)) as pool:
        stage_a_outs = pool.map(_synergy_and_map_role_worker, stage_a_args)

    synergy_manifest: dict[str, Any] = {}
    map_manifest: dict[str, Any] = {}
    for res_a in stage_a_outs:
        r = res_a["role"]
        synergy_manifest[r] = res_a["synergy_meta"]
        map_manifest[r] = res_a["map_meta"]
        print(
            f"  [P06-A {r} DONE in {res_a['wall_seconds']:.1f}s] cards={res_a['synergy_meta']['n_collectible_cards']} | "
            f"map_forks={res_a['map_meta']['n_evaluated_forks']} (ROUTE exact={res_a['map_meta']['route_table_bit_exact']}, "
            f"5state_flips={res_a['map_meta']['top1_flip_count_5state']})",
            flush=True,
        )
    print(f"[P06 Stage A DONE] elapsed={time.perf_counter() - t_a0:.1f}s", flush=True)

    # Stage B: Run Pack 3 (combat_paired_micro_<CHAR>.jsonl.gz) via CRN HostProcess single-combat rollouts
    adv_str = str(base_dir / "v22-eval-20261205/spire-advisor-v1.7.4")
    host_str = str(base_dir / "fixed-hosts-1204/spirenet-fool")
    weights_dir = base_dir / "v22-eval-20261205/weights"
    combat_manifest: dict[str, Any] = {}

    for r_i, role in enumerate(CHARACTERS, 1):
        cp_path = cf_dir / f"combat_paired_micro_{role}.jsonl.gz"
        fk_path = out_dir / tier_subdir / f"combat_fork_candidates_{role}.bin.zst"
        if skip_combat_paired and cp_path.is_file():
            all_cands_cnt = sum(1 for _ in iter_raw_frames_archive(fk_path))
            with gzip.open(cp_path, "rt", encoding="utf-8") as f:
                paired_rows = [json.loads(ln) for ln in f if ln.strip()]
            cp_sha = sha256_file(cp_path)
            subopt_cnt = sum(1 for r in paired_rows if r["top1_strictly_suboptimal_crn"])
            mean_regret = float(np.mean([max(0, r["top1_hp_regret_vs_best_branch"]) for r in paired_rows])) if paired_rows else 0.0
            layer0_flagged = sum(
                1 for r in paired_rows if any(b["layer0_dominance_alerts"] for b in r["branches"] if b["is_model_top1"])
            )
            combat_manifest[role] = {
                "file": cp_path.name,
                "bytes": cp_path.stat().st_size,
                "sha256": cp_sha,
                "candidates_available": all_cands_cnt,
                "paired_states": len(paired_rows),
                "total_crn_branch_rollouts": sum(len(r["branches"]) for r in paired_rows),
                "top1_strictly_suboptimal_count": subopt_cnt,
                "top1_strictly_suboptimal_rate": round(subopt_cnt / max(1, len(paired_rows)), 4),
                "mean_top1_positive_hp_regret": round(mean_regret, 3),
                "top1_layer0_dominance_alert_count": layer0_flagged,
                "reused_verified_pack": True,
            }
            print(f"  [P06-B {role} REUSED VERIFIED] paired={len(paired_rows)} sha={cp_sha[:12]}", flush=True)
            continue

        t_c0 = time.perf_counter()
        all_cands = list(iter_raw_frames_archive(fk_path))
        # Prioritize states with vulnerable ordering or avoidable end-turn opportunities, then high entropy
        all_cands.sort(
            key=lambda c: (
                -(1 if c.get("has_vuln_opp") else 0),
                -(1 if c.get("has_avoid_et_opp") else 0),
                -float(c.get("entropy_norm", 0.0)),
            )
        )
        sel_cands = all_cands[:max_combat_states_per_role]
        w_fname, _ = EXPECTED_V22[role]
        w_path = weights_dir / w_fname

        eff_w = min(combat_workers, max(1, len(sel_cands) // 2))
        chunks: list[list[dict[str, Any]]] = [[] for _ in range(eff_w)]
        for ci, item in enumerate(sel_cands):
            chunks[ci % eff_w].append(item)

        c_args = [
            (
                wi,
                str(base_dir),
                adv_str,
                host_str,
                str(lens_ro_dir),
                str(w_path),
                role,
                chunks[wi],
            )
            for wi in range(eff_w)
            if chunks[wi]
        ]
        print(f"[P06 Stage B {r_i}/6 {role}] CRN single-fight rollouts for {len(sel_cands)} divergence states on {len(c_args)} workers...", flush=True)
        if c_args:
            with ctx.Pool(processes=len(c_args)) as pool:
                w_res = pool.map(_combat_paired_worker, c_args)
            paired_rows = [row for sub in w_res for row in sub]
        else:
            paired_rows = []
        paired_rows.sort(key=lambda r: (r["run_idx"], r["seq"]))

        cp_path = cf_dir / f"combat_paired_micro_{role}.jsonl.gz"
        with gzip.open(cp_path, "wt", encoding="utf-8", compresslevel=6) as f:
            for row in paired_rows:
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        cp_sha = sha256_file(cp_path)

        subopt_cnt = sum(1 for r in paired_rows if r["top1_strictly_suboptimal_crn"])
        mean_regret = float(np.mean([max(0, r["top1_hp_regret_vs_best_branch"]) for r in paired_rows])) if paired_rows else 0.0
        layer0_flagged = sum(
            1 for r in paired_rows if any(b["layer0_dominance_alerts"] for b in r["branches"] if b["is_model_top1"])
        )
        dt_c = round(time.perf_counter() - t_c0, 2)
        combat_manifest[role] = {
            "file": cp_path.name,
            "bytes": cp_path.stat().st_size,
            "sha256": cp_sha,
            "candidates_available": len(all_cands),
            "paired_states": len(paired_rows),
            "total_crn_branch_rollouts": sum(len(r["branches"]) for r in paired_rows),
            "top1_strictly_suboptimal_count": subopt_cnt,
            "top1_strictly_suboptimal_rate": round(subopt_cnt / max(1, len(paired_rows)), 4),
            "mean_top1_positive_hp_regret": round(mean_regret, 3),
            "top1_layer0_dominance_alert_count": layer0_flagged,
            "wall_seconds": dt_c,
        }
        print(
            f"  [P06-B {role} DONE in {dt_c:.1f}s] paired={len(paired_rows)} | "
            f"top1_subopt={subopt_cnt}/{len(paired_rows)} ({combat_manifest[role]['top1_strictly_suboptimal_rate']:.1%}) | "
            f"mean_hp_regret={mean_regret:.2f} HP | layer0_alerts={layer0_flagged}",
            flush=True,
        )

    total_wall = round(time.perf_counter() - t_global0, 2)
    manifest = {
        "schema": "spirelens_whitebox_counterfactuals_v1",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_tier": tier_subdir,
        "wall_seconds": total_wall,
        "synergy_causal": synergy_manifest,
        "map_pmno_5state": map_manifest,
        "combat_paired_micro": combat_manifest,
    }
    m_path = cf_dir / "counterfactuals_manifest.json"
    m_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    m_path.write_bytes(m_bytes)
    manifest["manifest_sha256"] = hashlib.sha256(m_bytes).hexdigest()
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--lens-ro-dir", type=Path, required=True)
    ap.add_argument("--tier-subdir", type=str, default="tier2k")
    ap.add_argument("--map-limit", "--max-map-forks-per-role", dest="max_map_forks_per_role", type=int, default=240)
    ap.add_argument("--combat-limit", "--max-combat-states-per-role", dest="max_combat_states_per_role", type=int, default=72)
    ap.add_argument("--combat-workers", type=int, default=18)
    ap.add_argument("--threads-per-role", type=int, default=0, help="Cgroup-aware OpenMP threads per character worker")
    ap.add_argument("--skip-combat-paired", action="store_true", help="Reuse verified combat_paired_micro_<CHAR>.jsonl.gz")
    args = ap.parse_args()
    res = run_p06(
        args.base,
        args.out_dir,
        args.lens_ro_dir,
        tier_subdir=args.tier_subdir,
        max_map_forks_per_role=args.max_map_forks_per_role,
        max_combat_states_per_role=args.max_combat_states_per_role,
        combat_workers=args.combat_workers,
        skip_combat_paired=args.skip_combat_paired,
        threads_per_role=args.threads_per_role,
    )
    print(json.dumps({
        "status": "OK",
        "source_tier": res["source_tier"],
        "total_map_forks": sum(v["n_evaluated_forks"] for v in res["map_pmno_5state"].values()),
        "total_combat_paired_states": sum(v["paired_states"] for v in res["combat_paired_micro"].values()),
        "wall_seconds": res["wall_seconds"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
