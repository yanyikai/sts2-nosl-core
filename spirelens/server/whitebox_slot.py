"""Slot 3 White-Box Interpretability Runtime Manager for SpireLens v4.x (T14 Base Shell & SHA-256 Gate).

Design invariants:
  1. Zero third-party SpireNet weights redistributed (``contains_third_party_spirenet_weights == False``).
  2. Pure read-only teaching advisor (``affects_gameplay == False``).
  3. Zero extra Transformer trunk forward passes: hooks ``h_final[:, 0]`` (input to ``net.act_ctx``,
     after ``out_norm``, ``mech_post_delta``, ``plan_post_emb``, and ``fc1_post_tok``), ``refs_3d`` /
     ``act_refs_out`` (around ``net.act_refs``), and ``a_final`` (input to ``net.act_score``) during
     Slot 1's single primary forward pass (< 1 ms overhead), ignoring any secondary UXGuard pre-inferences.
  4. Strict SHA-256 gate: activates ONLY when Slot 1 is mounted AND ``slot1_sha256`` matches the active
     character's ``target_slot1_sha256`` in ``models/whitebox/manifest_sha256.json`` AND all 7 on-disk
     Slot-3 accessory files for that character pass SHA-256 verification.
  5. 100% silent fallback: when Slot 1 is unmounted (Pure-Coach Mode), mismatched/updated, or Slot-3
     files are absent/corrupt, returns a clean dormant status dict with zero exceptions.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import hashlib
import json
import math
from pathlib import Path
import struct
import time
from typing import Any, Callable, Iterator

import numpy as np
import torch

from spire.proto import check_frame, fnv1a32, parse_frame
from spire.schema import (
    ActionCol,
    DATA_OFFSET,
    DIR_STRIDE,
    H,
    MapEdgeCol,
    MapNodeCol,
    MapNodeFlag,
    MapNodeState,
    N_COLS,
    N_TABLES,
    PUB_MAP_NODE_ODDS_TABLE,
    PubMapNodeOddsCol,
    ROUTE_N_COLS,
    ROUTE_TABLE,
    Table,
    Verb,
    WORD,
)


_T_ACTIONS = int(Table.ACTIONS)
_T_MAP_NODES = int(Table.MAP_NODES)
_AC_VERB = int(ActionCol.VERB)
_AC_SRC_TABLE = int(ActionCol.SRC_TABLE)
_AC_SRC_ROW = int(ActionCol.SRC_ROW)
_V_TRAVEL = int(Verb.TRAVEL)
_MN_POINT_TYPE = int(MapNodeCol.POINT_TYPE)
_MN_STATE = int(MapNodeCol.STATE)
_MNS_REACHABLE = int(MapNodeState.REACHABLE)
_PMNO_OWNER = int(PubMapNodeOddsCol.OWNER_MAP_NODE_ROW)
_PMNO_MON = int(PubMapNodeOddsCol.PROB_MONSTER)
_PMNO_ELI = int(PubMapNodeOddsCol.PROB_ELITE)
_PMNO_TRE = int(PubMapNodeOddsCol.PROB_TREASURE)
_PMNO_SHP = int(PubMapNodeOddsCol.PROB_SHOP)
_PMNO_EVT = int(PubMapNodeOddsCol.PROB_EVENT)


# Verified STS2 v0.114.0 non-starter archetype relics mapped to canonical collectible anchor cards in
# ``synergy_causal_<CHAR>.npz`` (Starter relics are intentionally excluded so Floor-1 starter decks stay neutral).
RELIC_SYNERGY_ANCHORS_BY_CHAR: dict[str, dict[str, tuple[str, ...]]] = {
    "IRONCLAD": {
        "CHARONS_ASHES": ("BURNING_PACT", "TRUE_GRIT"),
        "PAPER_PHROG": ("UPPERCUT", "THUNDERCLAP"),
        "BRIMSTONE": ("INFLAME", "DEMON_FORM"),
        "RED_SKULL": ("INFLAME", "RUPTURE"),
        "SELF_FORMING_CLAY": ("BLOODLETTING", "HEMOKINESIS"),
        "KUNAI": ("ANGER", "TWIN_STRIKE"),
        "SHURIKEN": ("ANGER", "TWIN_STRIKE"),
        "ORNAMENTAL_FAN": ("ANGER", "TWIN_STRIKE"),
    },
    "SILENT": {
        "NINJA_SCROLL": ("CLOAK_AND_DAGGER", "BLADE_DANCE"),
        "HELICAL_DART": ("CLOAK_AND_DAGGER", "SLICE"),
        "SNECKO_SKULL": ("DEADLY_POISON", "NOXIOUS_FUMES"),
        "TWISTED_FUNNEL": ("NOXIOUS_FUMES", "POISONED_STAB"),
        "TINGSHA": ("DAGGER_THROW", "ACROBATICS"),
        "TOUGH_BANDAGES": ("ACROBATICS", "PREPARED"),
        "KUNAI": ("CLOAK_AND_DAGGER", "SLICE"),
        "SHURIKEN": ("CLOAK_AND_DAGGER", "SLICE"),
        "ORNAMENTAL_FAN": ("CLOAK_AND_DAGGER", "SLICE"),
    },
    "DEFECT": {
        "DATA_DISK": ("DEFRAGMENT", "COOLHEADED"),
        "GOLD_PLATED_CABLES": ("LOOP", "COOLHEADED"),
        "RUNIC_CAPACITOR": ("CAPACITOR", "COOLHEADED"),
        "SYMBIOTIC_VIRUS": ("DARKNESS", "COOLHEADED"),
        "METRONOME": ("BALL_LIGHTNING", "COLD_SNAP"),
        "KUNAI": ("CLAW", "FTL"),
        "SHURIKEN": ("CLAW", "FTL"),
        "ORNAMENTAL_FAN": ("CLAW", "FTL"),
    },
    "REGENT": {
        "GALACTIC_DUST": ("GENESIS", "ALIGNMENT"),
        "LUNAR_PASTRY": ("GENESIS", "GATHER_LIGHT"),
        "FENCING_MANUAL": ("REFINE_BLADE", "SUMMON_FORTH"),
    },
    "NECROBINDER": {
        "BONE_FLUTE": ("DEFY", "BONE_SHARDS"),
        "UNDYING_SIGIL": ("DEFY", "HIGH_FIVE"),
        "FUNERARY_MASK": ("CAPTURE_SPIRIT", "WISP"),
    },
    "FOOL": {
        "EXERCISE_MAT": ("DEEP_STRETCH", "GROWTH"),
        "WHITTLING_KNIFE": ("ARCHERY", "NOCK"),
        "KUNAI": ("QUICK_SHOT", "ARROW_STAB"),
        "SHURIKEN": ("QUICK_SHOT", "ARROW_STAB"),
        "ORNAMENTAL_FAN": ("QUICK_SHOT", "ARROW_STAB"),
    },
}
_RELIC_PROXY_WEIGHT = 0.55
_MIN_PUZZLE_SYNERGY_LIFT = 0.30
_COLD_ID_PREMIUM_THRESHOLD = -1.00
_COLD_SYNERGY_UNLOCK_THRESHOLD = 0.45

# Exact 8-point Gauss-Legendre quadrature nodes and weights on [0, 1] (symmetric: n[i] + n[7-i] == 1.0)
_GL8_NODES_01 = np.array(
    [
        0.019855071751231884,
        0.10166676129318663,
        0.2372337950418355,
        0.4082826787521751,
        0.5917173212478249,
        0.7627662049581645,
        0.8983332387068134,
        0.9801449282487681,
    ],
    dtype=np.float64,
)
_GL8_WEIGHTS_01 = np.array(
    [
        0.05061426814518813,
        0.11119051722668723,
        0.15685332293894364,
        0.181341891689181,
        0.181341891689181,
        0.15685332293894364,
        0.11119051722668723,
        0.05061426814518813,
    ],
    dtype=np.float64,
)
_PERSONA_CANONICAL_ORDER: tuple[str, ...] = (
    "balanced_v22",
    "cautious_survival",
    "archetype_specialist",
    "blindspot_guarded",
)


def _exact_gelu_np(x: np.ndarray) -> np.ndarray:
    """Fast tanh-accurate float32 GELU in pure NumPy (zero PyTorch tensor conversion overhead)."""
    xf = x.astype(np.float32, copy=False)
    q = np.float32(0.79788456) * (xf + np.float32(0.044715) * xf * xf * xf)
    return np.float32(0.5) * xf * (np.float32(1.0) + np.tanh(np.clip(q, np.float32(-15.0), np.float32(15.0))))


def _erf_gelu_f32_np(x: np.ndarray) -> np.ndarray:
    """Exact erf-based float32 GELU in pure NumPy (Abramowitz & Stegun 7.1.26, max err < 5e-7 vs torch.nn.functional.gelu)."""
    xf = x.astype(np.float32, copy=False)
    z = xf * np.float32(0.70710678)
    az = np.abs(z)
    t = np.float32(1.0) / (np.float32(1.0) + np.float32(0.3275911) * az)
    poly = (
        (
            (
                ((np.float32(1.061405429) * t - np.float32(1.453152027)) * t) + np.float32(1.421413741)
            )
            * t
            - np.float32(0.284496736)
        )
        * t
        + np.float32(0.254829592)
    ) * t
    erf_z = np.sign(z) * (np.float32(1.0) - poly * np.exp(-az * az))
    return np.float32(0.5) * xf * (np.float32(1.0) + erf_z)


def _i32_fnv(raw_b: bytes) -> int:
    h32 = fnv1a32(raw_b)
    return h32 - (1 << 32) if h32 >= (1 << 31) else h32


def recompute_map_route_table(mnodes: np.ndarray, medges: np.ndarray, vocab: Any) -> np.ndarray:
    """Bit-exact Python port of SpireHost ObsEncoder.Calc.cs::CalcRoute() (12-col Table 19 ROUTE)."""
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

    route_inf = 1_000_000_000
    r_boss = [route_inf] * n
    r_rest = [route_inf] * n
    r_shop = [route_inf] * n
    r_erest = [route_inf] * n
    r_frest = [route_inf] * n
    r_eboss = [route_inf] * n
    r_fboss = [route_inf] * n
    r_reach = [0] * n

    def _rplus(m_val: int, add: int) -> int:
        return route_inf if m_val >= route_inf else (m_val + add)

    def _rout(m_val: int) -> int:
        return -1 if m_val >= route_inf else m_val

    for v in order:
        tp = r_type[v]
        is_rest = tp == c_rest
        is_shop = tp == c_shop
        is_elite = tp == c_elite
        is_fight = is_elite or (tp == c_monster)
        mb = mr = ms = mer = mfr = meb = mfb = route_inf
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
        if r_boss[i] >= route_inf:
            raise ValueError(f"calc: BOSS unreachable from REACHABLE map node {i}")
        rm = r_reach[i]
        rows_out.append(
            [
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
            ]
        )

    if not rows_out:
        return np.zeros((0, ROUTE_N_COLS), dtype="<i4")
    return np.asarray(rows_out, dtype="<i4")


def _pack_map_state_frame(
    orig_frame: Any,
    new_mnodes: np.ndarray,
    new_route: np.ndarray,
    new_pmno: np.ndarray,
) -> bytes:
    """Repack v1 tables + updated ROUTE (Table 19) & PUB_MAP_NODE_ODDS (Table 25) with full hash verification."""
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
        dir_arr[tid, 4] = _i32_fnv(raw_b)
        v1_bytes.append(raw_b)
        cur_off += len(raw_b)

    new_x0 = cur_off
    orig_hdr = np.array(orig_frame.header, dtype="<i4", copy=True)
    orig_hdr[int(H.FLAGS)] = int(orig_hdr[int(H.FLAGS)]) & ~4  # Clear FrameFlag.ELIDED on full repacked frame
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
                arr = (
                    np.zeros((0, nc), dtype="<i4")
                    if int(new_route.shape[0]) == 0
                    else np.ascontiguousarray(new_route, dtype="<i4")
                )
            elif tid == PUB_MAP_NODE_ODDS_TABLE:
                if int(new_pmno.shape[0]) == 0:
                    arr = np.zeros((0, nc), dtype="<i4")
                else:
                    arr = np.ascontiguousarray(new_pmno, dtype="<i4")
                    if arr.ndim == 2 and arr.shape[1] < nc:
                        pad = np.zeros((arr.shape[0], nc), dtype="<i4")
                        pad[:, : arr.shape[1]] = arr
                        arr = pad
            else:
                chunk = raw_payload[pos + dir_sz : pos + dir_sz + data_len]
                arr = (
                    np.frombuffer(chunk, dtype="<i4").reshape(nr, nc).copy()
                    if nr > 0
                    else np.zeros((0, nc), dtype="<i4")
                )
            raw_t = np.ascontiguousarray(arr, dtype="<i4").tobytes()
            trailer_bytes.extend(struct.pack("<5i", tid, arr.shape[0], nc, new_off, _i32_fnv(raw_t)))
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
    parsed = parse_frame(raw, verify_hashes=True)
    check_frame(parsed)
    return raw


def build_map_2state_expansion_frames(
    orig_frame: Any,
    all_unk_nodes: list[int],
    vocab: Any,
) -> tuple[bytes, bytes] | None:
    """Construct protocol-consistent (Monster, Event) expanded binary frames across all reachable Unknown nodes."""
    if not all_unk_nodes:
        return None
    mnodes0 = orig_frame.table(Table.MAP_NODES)
    medges0 = orig_frame.table(Table.MAP_EDGES)
    route0 = orig_frame.route
    pmno0 = orig_frame.pub_map_node_odds
    if route0 is None or pmno0 is None or len(mnodes0) == 0:
        return None
    try:
        re_rt0 = recompute_map_route_table(mnodes0, medges0, vocab)
        if not np.array_equal(re_rt0, route0):
            return None
        monster_pt_id = vocab.id("enum:MapPointType", "Monster")
        all_unk_set = set(all_unk_nodes)

        # Frame 1: Monster (symmetrically resolve all choice-floor Unknown nodes to Monster)
        mn_m = mnodes0.copy()
        for u_node in all_unk_nodes:
            mn_m[u_node, MapNodeCol.POINT_TYPE] = int(monster_pt_id)
        rt_m = recompute_map_route_table(mn_m, medges0, vocab)
        keep_mask = np.array(
            [int(pmno0[ri, PubMapNodeOddsCol.OWNER_MAP_NODE_ROW]) not in all_unk_set for ri in range(len(pmno0))],
            dtype=np.bool_,
        )
        pm_m = pmno0[keep_mask].copy()
        raw_monster = _pack_map_state_frame(orig_frame, mn_m, rt_m, pm_m)

        # Frame 2: Event (keep Unknown point type with PMNO = [0, 0, 0, 0, 10000] = 100% pure Event)
        mn_e = mnodes0.copy()
        rt_e = recompute_map_route_table(mn_e, medges0, vocab)
        pm_e = pmno0.copy()
        for ri in range(len(pm_e)):
            if int(pm_e[ri, PubMapNodeOddsCol.OWNER_MAP_NODE_ROW]) in all_unk_set:
                pm_e[ri, PubMapNodeOddsCol.PROB_MONSTER : PubMapNodeOddsCol.PROB_EVENT + 1] = [0, 0, 0, 0, 10000]
        raw_event = _pack_map_state_frame(orig_frame, mn_e, rt_e, pm_e)
        return raw_monster, raw_event
    except Exception:
        return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


@contextmanager
def capture_single_forward(net: Any, *, n_actions: int) -> Iterator[dict[str, Any]]:
    """Temporarily hook ``net`` during one ``OptionalPolicySlot.infer_single`` call.

    Captures ONLY the first completed forward pass (the primary frame's forward, never overwritten by
    ``UXGuard._preinfer_card_reward`` hypothetical follow-up forwards) and removes all hooks on exit.
    """
    box: dict[str, Any] = {
        "captured": False,
        "h_final_0": None,
        "act_ctx_out": None,
        "refs_3d": None,
        "act_refs_out": None,
        "a_final": None,
    }
    cur: dict[str, Any] = {}
    handles: list[Any] = []

    def _on_act_ctx(_mod: Any, inp: tuple[Any, ...], out: Any) -> None:
        if box["captured"] or not inp or not torch.is_tensor(inp[0]):
            return
        # Note: in SpireNet._forward, ``self.act_refs(refs)`` runs BEFORE ``self.act_ctx(h[:, 0])`` inside
        # ``P_act + self.act_refs(refs) + self.act_ctx(h[:, 0])``, so do NOT clear ``cur`` here!
        cur["h_final_0"] = inp[0][0].detach().float().cpu().numpy().copy()
        if torch.is_tensor(out):
            cur["act_ctx_out"] = out[0].detach().float().cpu().numpy().copy()

    def _on_act_refs(_mod: Any, inp: tuple[Any, ...], out: Any) -> None:
        if box["captured"] or not inp or not torch.is_tensor(inp[0]):
            return
        n_keep = max(1, int(n_actions))
        cur["refs_3d"] = inp[0][:n_keep].detach().float().cpu().numpy().copy()
        if torch.is_tensor(out):
            cur["act_refs_out"] = out[:n_keep].detach().float().cpu().numpy().copy()

    def _on_act_score_pre(_mod: Any, inp: tuple[Any, ...]) -> None:
        if box["captured"] or not inp or not torch.is_tensor(inp[0]):
            return
        n_keep = max(1, int(n_actions))
        af = inp[0][:n_keep].detach().float().cpu().numpy().copy()
        if "h_final_0" in cur and "act_refs_out" in cur:
            box["h_final_0"] = cur["h_final_0"]
            box["act_ctx_out"] = cur.get("act_ctx_out")
            box["refs_3d"] = cur.get("refs_3d")
            box["act_refs_out"] = cur["act_refs_out"]
            box["a_final"] = af
            box["captured"] = True
            cur.clear()

    try:
        if (
            net is not None
            and hasattr(net, "act_ctx")
            and hasattr(net, "act_refs")
            and hasattr(net, "act_score")
        ):
            handles.append(net.act_ctx.register_forward_hook(_on_act_ctx))
            handles.append(net.act_refs.register_forward_hook(_on_act_refs))
            handles.append(net.act_score.register_forward_pre_hook(_on_act_score_pre))
        yield box
    finally:
        for h in handles:
            try:
                h.remove()
            except Exception:
                pass


class WhiteboxSlot3Manager:
    """Thread-safe (caller-locked under SpireLensRuntime.lock) Slot-3 white-box accessory manager."""

    def __init__(self, whitebox_dir: str | Path | None) -> None:
        self.whitebox_dir: Path | None = Path(whitebox_dir).resolve() if whitebox_dir is not None else None
        self.manifest_path: Path | None = (
            self.whitebox_dir / "manifest_sha256.json" if self.whitebox_dir is not None else None
        )
        self.available: bool = False
        self.unavailable_reason: str = "manifest_missing"
        self.manifest: dict[str, Any] = {}
        self.manifest_sha256: str = ""
        self._role_bundles: dict[str, dict[str, Any]] = {}
        self._role_errors: dict[str, str] = {}
        self._net_head_cache: dict[str, dict[str, Any]] = {}
        self._loc_title_cache: dict[tuple[Any, ...], tuple[dict[str, str], dict[str, str]]] = {}
        self._unk_pt_id_cache: dict[int, int] = {}
        self._fast_loc_re: Any = None
        self._fast_loc_nl: Any = None
        self._fast_loc_cards: Any = None
        self._fast_loc_relics: Any = None
        self._fast_loc_glang: str = ""
        self._fast_loc_en: bool = False
        self._fast_loc_pair: tuple[dict[str, str], dict[str, str]] | None = None
        self._load_manifest()

    def _load_manifest(self) -> None:
        if self.manifest_path is None or not self.manifest_path.is_file():
            self.available = False
            self.unavailable_reason = "manifest_missing"
            return
        try:
            raw_bytes = self.manifest_path.read_bytes()
            mf = json.loads(raw_bytes.decode("utf-8"))
            if (
                not isinstance(mf, dict)
                or mf.get("schema") != "spirelens_slot3_manifest_v1"
                or mf.get("contains_third_party_spirenet_weights") is not False
                or mf.get("affects_gameplay") is not False
                or not isinstance(mf.get("by_role"), dict)
                or not isinstance(mf.get("files"), dict)
            ):
                self.available = False
                self.unavailable_reason = "invalid_manifest_contract"
                return
            self.manifest = mf
            self.manifest_sha256 = hashlib.sha256(raw_bytes).hexdigest().lower()
            self.available = True
            self.unavailable_reason = ""
        except Exception:
            self.available = False
            self.unavailable_reason = "manifest_parse_error"

    def supported_characters(self) -> list[str]:
        if not self.available:
            return []
        return sorted(str(k).upper() for k in self.manifest.get("by_role", {}).keys())

    def target_sha256_for_role(self, role: str) -> str:
        if not self.available:
            return ""
        info = (self.manifest.get("by_role") or {}).get(role.upper())
        if not isinstance(info, dict):
            return ""
        return str(info.get("target_slot1_sha256", "")).strip().lower()

    def _get_role_bundle(self, role: str) -> tuple[dict[str, Any] | None, str]:
        ch = role.upper()
        if ch in self._role_bundles:
            return self._role_bundles[ch], ""
        if ch in self._role_errors:
            return None, self._role_errors[ch]
        if not self.available or self.whitebox_dir is None:
            return None, self.unavailable_reason or "manifest_missing"

        role_meta = (self.manifest.get("by_role") or {}).get(ch)
        files_meta = self.manifest.get("files") or {}
        if not isinstance(role_meta, dict) or not isinstance(role_meta.get("assets"), dict):
            self._role_errors[ch] = "unsupported_character"
            return None, self._role_errors[ch]

        assets_cfg: dict[str, str] = role_meta["assets"]
        verified_paths: dict[str, Path] = {}
        for comp_key, fname in assets_cfg.items():
            f_entry = files_meta.get(fname)
            fpath = self.whitebox_dir / str(fname)
            if not isinstance(f_entry, dict) or not fpath.is_file():
                self._role_errors[ch] = f"missing_slot3_asset:{fname}"
                return None, self._role_errors[ch]
            expected_sha = str(f_entry.get("sha256", "")).strip().lower()
            expected_bytes = int(f_entry.get("bytes", -1))
            if fpath.stat().st_size != expected_bytes or _sha256_file(fpath) != expected_sha:
                self._role_errors[ch] = f"slot3_asset_sha256_mismatch:{fname}"
                return None, self._role_errors[ch]
            verified_paths[comp_key] = fpath

        try:
            with np.load(verified_paths["synergy_causal"], allow_pickle=False) as syn_z:
                synergy_data = {k: syn_z[k].copy() for k in syn_z.files}
            pc_head = torch.load(verified_paths["pc_head"], map_location="cpu", weights_only=True)
            sae_mod_dict = torch.load(verified_paths["sae_mod_dict"], map_location="cpu", weights_only=True)
            sae_named = json.loads(verified_paths["sae_named"].read_text(encoding="utf-8"))
            map_lora = torch.load(verified_paths["map_pmno_lora"], map_location="cpu", weights_only=True)
            combat_micro = torch.load(verified_paths["combat_micro"], map_location="cpu", weights_only=True)
            persona_presets = json.loads(verified_paths["persona_presets"].read_text(encoding="utf-8"))
        except Exception:
            self._role_errors[ch] = "slot3_asset_load_error"
            return None, self._role_errors[ch]

        cat_card_meta: dict[str, dict[str, Any]] = {}
        if self.whitebox_dir is not None:
            for cand_root in (self.whitebox_dir.parent, self.whitebox_dir.parent.parent):
                cat_p = cand_root / "vocab" / "catalog.json"
                vocab_p = cand_root / "vocab" / "vocab.json"
                if cat_p.is_file() and vocab_p.is_file():
                    try:
                        v_raw = json.loads(vocab_p.read_text(encoding="utf-8"))["categories"]["card"]
                        if isinstance(v_raw, list):
                            id2c = {i: str(nm) for i, nm in enumerate(v_raw) if nm is not None}
                        elif isinstance(v_raw, dict) and "names" in v_raw:
                            id2c = {i: str(nm) for i, nm in enumerate(v_raw["names"]) if nm is not None}
                        elif isinstance(v_raw, dict) and "entries" in v_raw and isinstance(v_raw["entries"], list):
                            id2c = {i: str(nm) for i, nm in enumerate(v_raw["entries"]) if nm is not None}
                        elif isinstance(v_raw, dict) and "id_to_name" in v_raw:
                            id2n = v_raw["id_to_name"]
                            id2c = (
                                {i: str(nm) for i, nm in enumerate(id2n) if nm is not None}
                                if isinstance(id2n, list)
                                else {int(i): str(nm) for i, nm in id2n.items()}
                            )
                        elif isinstance(v_raw, dict) and "name_to_id" in v_raw:
                            id2c = {int(v): str(k) for k, v in v_raw["name_to_id"].items()}
                        elif isinstance(v_raw, dict) and v_raw:
                            fk, fv = next(iter(v_raw.items()))
                            id2c = (
                                {int(v): str(k) for k, v in v_raw.items()}
                                if isinstance(fv, int)
                                else {int(k): str(v) for k, v in v_raw.items()}
                            )
                        else:
                            id2c = {}
                        c_raw = json.loads(cat_p.read_text(encoding="utf-8"))["categories"]["card"]
                        for cid_s, levels in c_raw.items():
                            cn = id2c.get(int(cid_s), "")
                            if cn and levels:
                                cat_card_meta[cn] = levels[0]
                        break
                    except Exception:
                        cat_card_meta = {}

        syn_names = [str(x) for x in synergy_data["card_names"]]
        syn_card_to_idx = {nm: idx for idx, nm in enumerate(syn_names)}
        syn_mat = synergy_data["synergy_matrix"].astype(np.float32, copy=False)
        syn_mat_T = np.ascontiguousarray(syn_mat.T)
        syn_160 = np.ascontiguousarray(np.vstack([syn_mat, syn_mat_T]), dtype=np.float32)
        syn_pair_gain = np.ascontiguousarray(np.maximum(0.0, syn_mat) + 0.5 * np.maximum(0.0, syn_mat_T))
        syn_signed_pair = np.ascontiguousarray(syn_mat + 0.5 * syn_mat_T)
        syn_partner_eff_rows: list[list[float]] = np.where(syn_mat >= -0.05, syn_signed_pair, 0.0).tolist()
        syn_eval_valid = np.asarray(synergy_data["eval_frame_counts"] > 0, dtype=np.bool_)
        orig_m = synergy_data["orig_margin_vs_skip"]
        pre_relic_vecs: dict[str, np.ndarray] = {}
        pre_relic_rows: dict[str, list[float]] = {}
        for rid, anchors in RELIC_SYNERGY_ANCHORS_BY_CHAR.get(ch, {}).items():
            a_idxs = [syn_card_to_idx[a] for a in anchors if a in syn_card_to_idx]
            if a_idxs:
                rv = (_RELIC_PROXY_WEIGHT * syn_pair_gain[:, a_idxs].mean(axis=1)).astype(np.float32)
                pre_relic_vecs[rid] = rv
                pre_relic_rows[rid] = rv.tolist()
        if cat_card_meta:
            chemx_v = np.asarray(
                [
                    0.85
                    if bool((cat_card_meta.get(cn) or {}).get("costs_x") or (cat_card_meta.get(cn) or {}).get("star_x"))
                    else 0.0
                    for cn in syn_names
                ],
                dtype=np.float32,
            )
            if float(chemx_v.max(initial=0.0)) > 0.0:
                pre_relic_vecs["CHEMICAL_X"] = chemx_v
                pre_relic_rows["CHEMICAL_X"] = chemx_v.tolist()
            mummy_v = np.asarray(
                [
                    0.45
                    if str((cat_card_meta.get(cn) or {}).get("type", "")) == "Power" and float(orig_m[i]) > -3.5
                    else 0.0
                    for i, cn in enumerate(syn_names)
                ],
                dtype=np.float32,
            )
            if float(mummy_v.max(initial=0.0)) > 0.0:
                pre_relic_vecs["MUMMIFIED_HAND"] = mummy_v
                pre_relic_rows["MUMMIFIED_HAND"] = mummy_v.tolist()

        # Precompile T06 PCBM-h 3-bar linear CAV matrices (384, 3) + OrthogonalResidualMLP weights for < 0.2 ms T16
        strategic_kinds = [str(k) for k in pc_head.get("strategic_kinds", ())]
        kind_to_idx = {kn: idx for idx, kn in enumerate(strategic_kinds)}
        gs_base = pc_head.get("group_slices_base") or {}
        sl_syn = gs_base.get("synergy_mech", [0, 14])
        sl_short = gs_base.get("short_term_risk", [14, 33])
        sl_long = gs_base.get("long_term_boss", [33, 44])
        v_3bars_by_kind: dict[str, torch.Tensor] = {}
        wc_map = pc_head.get("W_C_by_kind") or {}
        wh_map = pc_head.get("W_head_by_kind") or {}
        for kn in strategic_kinds:
            if kn in wc_map and kn in wh_map:
                wc_t = wc_map[kn].detach().float().cpu()
                wh_t = wh_map[kn].detach().float().cpu()
                v_syn = wc_t[int(sl_syn[0]) : int(sl_syn[1])].t() @ wh_t[int(sl_syn[0]) : int(sl_syn[1])]
                v_sh = wc_t[int(sl_short[0]) : int(sl_short[1])].t() @ wh_t[int(sl_short[0]) : int(sl_short[1])]
                v_lg = wc_t[int(sl_long[0]) : int(sl_long[1])].t() @ wh_t[int(sl_long[0]) : int(sl_long[1])]
                v_3bars_by_kind[kn] = torch.stack([v_syn, v_sh, v_lg], dim=1).contiguous()

        res_sd = pc_head.get("residual_mlp_cav_state_dict") or {}
        res_mlp_compiled: dict[str, torch.Tensor] | None = None
        if all(k in res_sd for k in ("kind_emb.weight", "fc1.weight", "fc1.bias", "fc2.weight")):
            fc1_w_T_full = res_sd["fc1.weight"].detach().float().cpu().t().contiguous()
            fc1_b_t = res_sd["fc1.bias"].detach().float().cpu().contiguous()
            ke_w_t = res_sd["kind_emb.weight"].detach().float().cpu().contiguous()
            d_m = int(pc_head.get("d_model", 384))
            if int(fc1_w_T_full.shape[0]) == 2 * d_m + int(ke_w_t.shape[1]):
                w_a_T = fc1_w_T_full[:d_m].contiguous()
                w_h_T = fc1_w_T_full[d_m : 2 * d_m].contiguous()
                w_k_T = fc1_w_T_full[2 * d_m :].contiguous()
                ke_plus_b = (ke_w_t @ w_k_T + fc1_b_t.unsqueeze(0)).contiguous()
                res_mlp_compiled = {
                    "fc1_w_a_T": w_a_T,
                    "fc1_w_h_T": w_h_T,
                    "fc1_ke_b": ke_plus_b,
                    "fc2_w": res_sd["fc2.weight"].detach().float().cpu().reshape(-1).contiguous(),
                }
            else:
                res_mlp_compiled = {
                    "kind_emb": ke_w_t,
                    "fc1_w_T": fc1_w_T_full,
                    "fc1_b": fc1_b_t,
                    "fc2_w": res_sd["fc2.weight"].detach().float().cpu().reshape(-1).contiguous(),
                }

        # Prewarm oneDNN micro-kernels once at bundle load so first live frame has zero cold JIT stall
        if res_mlp_compiled is not None:
            with torch.no_grad():
                if "fc1_w_a_T" in res_mlp_compiled:
                    _wa = torch.zeros((4, int(res_mlp_compiled["fc1_w_a_T"].shape[0])), dtype=torch.float32)
                    _wh = torch.zeros((int(res_mlp_compiled["fc1_w_h_T"].shape[0]),), dtype=torch.float32)
                    _ = (
                        torch.nn.functional.gelu(
                            _wa @ res_mlp_compiled["fc1_w_a_T"]
                            + (_wh @ res_mlp_compiled["fc1_w_h_T"] + res_mlp_compiled["fc1_ke_b"][0])
                        )
                        @ res_mlp_compiled["fc2_w"]
                    )
                else:
                    _wx = torch.zeros((4, int(res_mlp_compiled["fc1_w_T"].shape[0])), dtype=torch.float32)
                    _ = torch.nn.functional.gelu(_wx @ res_mlp_compiled["fc1_w_T"] + res_mlp_compiled["fc1_b"]) @ res_mlp_compiled["fc2_w"]
                _wa3 = torch.zeros((4, 384), dtype=torch.float32)
                _ = _wa3 @ torch.zeros((384, 3), dtype=torch.float32)
                _ = _wa3 @ torch.zeros((384, 4), dtype=torch.float32)
        # Precompile T12 read-only coach persona presets
        d_model_pc = int(pc_head.get("d_model", 384))
        raw_personas = (persona_presets.get("personas") or {}) if isinstance(persona_presets, dict) else {}
        compiled_personas: list[dict[str, Any]] = []
        ordered_pkeys = [pk for pk in _PERSONA_CANONICAL_ORDER if pk in raw_personas] + [
            pk for pk in raw_personas.keys() if pk not in _PERSONA_CANONICAL_ORDER
        ]
        for pk in ordered_pkeys:
            pcfg = raw_personas.get(pk)
            if not isinstance(pcfg, dict):
                continue
            raw_w = pcfg.get("action_linear_w") or []
            w_arr = (
                torch.tensor(raw_w, dtype=torch.float32)
                if isinstance(raw_w, list) and len(raw_w) == d_model_pc
                else None
            )
            bm = pcfg.get("bar_multipliers") or {}
            compiled_personas.append(
                {
                    "key": str(pk),
                    "label_zh": str(pcfg.get("label_zh", pk)),
                    "label_en": str(pcfg.get("label_en", pk)),
                    "action_alpha": float(pcfg.get("action_alpha", 0.0)),
                    "w_vec": w_arr,
                    "apply_kinds": frozenset(str(x) for x in (pcfg.get("apply_kinds") or ())),
                    "require_out_of_combat": bool(pcfg.get("require_out_of_combat", False)),
                    "enable_map_guardrail": bool(pcfg.get("enable_map_guardrail", False)),
                    "enable_combat_micro": bool(pcfg.get("enable_combat_micro", False)),
                    "bar_multipliers": {
                        "synergy_mech": float(bm.get("synergy_mech", 1.0)),
                        "short_term_risk": float(bm.get("short_term_risk", 1.0)),
                        "long_term_boss": float(bm.get("long_term_boss", 1.0)),
                        "residual": float(bm.get("residual", 1.0)),
                    },
                }
            )

        persona_cols: list[torch.Tensor] = []
        for p_entry in compiled_personas:
            wv = p_entry["w_vec"]
            alp = float(p_entry["action_alpha"])
            if isinstance(wv, torch.Tensor) and wv.shape == (d_model_pc,) and alp != 0.0:
                persona_cols.append((wv * alp).contiguous())
            else:
                persona_cols.append(torch.zeros(d_model_pc, dtype=torch.float32))
        persona_w_mat = (
            torch.stack(persona_cols, dim=1).contiguous()
            if persona_cols
            else torch.zeros((d_model_pc, 0), dtype=torch.float32)
        )
        v_combined_by_kind: dict[str, torch.Tensor] = {
            kn: torch.cat([v3, persona_w_mat], dim=1).contiguous()
            for kn, v3 in v_3bars_by_kind.items()
        }
        with torch.no_grad():
            if v_combined_by_kind:
                _ = torch.zeros((4, d_model_pc), dtype=torch.float32) @ next(iter(v_combined_by_kind.values()))

        # Precompile T07/T09 compact TopK SAE indicator sub-dictionary for < 0.02 ms single-thread NumPy evaluation (T17)
        sae_b_pre: np.ndarray | None = None
        sae_w_enc_T: np.ndarray | None = None
        sae_b_enc: np.ndarray | None = None
        compiled_sae_indicators: list[dict[str, Any]] = []
        sae_f1_gate = max(0.80, float((sae_named or {}).get("f1_admission_gate", 0.80))) if isinstance(sae_named, dict) else 0.80
        if isinstance(sae_mod_dict, dict) and all(
            k in sae_mod_dict for k in ("selected_latent_indices", "b_pre", "W_enc_sub", "b_enc_sub")
        ):
            sel_latents = [int(x) for x in (sae_mod_dict.get("selected_latent_indices") or ())]
            lat_to_pos = {lat: pos for pos, lat in enumerate(sel_latents)}
            sae_b_pre = np.ascontiguousarray(sae_mod_dict["b_pre"].detach().float().cpu().numpy(), dtype=np.float32)
            w_sub_np = sae_mod_dict["W_enc_sub"].detach().float().cpu().numpy()
            sae_w_enc_T = np.ascontiguousarray(w_sub_np.T, dtype=np.float32)
            sae_b_enc = np.ascontiguousarray(sae_mod_dict["b_enc_sub"].detach().float().cpu().numpy(), dtype=np.float32)
            if (
                sae_b_pre.ndim == 1
                and sae_w_enc_T.shape == (sae_b_pre.shape[0], len(sel_latents))
                and sae_b_enc.shape == (len(sel_latents),)
                and isinstance(sae_named, dict)
            ):
                seen_latents: set[int] = set()
                for raw_ind in sae_named.get("admitted_indicators") or ():
                    if not isinstance(raw_ind, dict):
                        continue
                    if raw_ind.get("mod_eligible_f1_ge_080") is not True:
                        continue
                    if raw_ind.get("dedup_suppressed_by") is not None:
                        continue
                    f1_single = float(raw_ind.get("sae_single_latent_wb_val_f1", 0.0))
                    f1_topk32 = float(raw_ind.get("sae_full_topk32_wb_val_f1", 0.0))
                    if f1_single < sae_f1_gate or f1_topk32 < sae_f1_gate:
                        continue
                    lat_idx = int(raw_ind.get("best_latent_idx", -1))
                    if lat_idx not in lat_to_pos or lat_idx in seen_latents:
                        continue
                    tau_val = float(raw_ind.get("activation_threshold", 0.0))
                    if not math.isfinite(tau_val) or tau_val <= 0.0:
                        continue
                    seen_latents.add(lat_idx)
                    compiled_sae_indicators.append(
                        {
                            "concept_id": str(raw_ind.get("concept_id", f"latent_{lat_idx}")),
                            "name_zh": str(raw_ind.get("name_zh") or raw_ind.get("concept_id") or f"潜变量#{lat_idx}"),
                            "name_en": str(raw_ind.get("name_en") or raw_ind.get("concept_id") or f"Latent#{lat_idx}"),
                            "target_source": str(raw_ind.get("target_source", "external_game_state")),
                            "strip_badge_candidate": bool(raw_ind.get("strip_badge_candidate", False)),
                            "latent_idx": lat_idx,
                            "sub_pos": int(lat_to_pos[lat_idx]),
                            "threshold": tau_val,
                            "wb_val_f1": f1_single,
                            "topk32_wb_val_f1": f1_topk32,
                            "probe_wb_val_f1": float(raw_ind.get("supervised_probe_wb_val_f1_upper_bound", 0.0)),
                        }
                    )

        # Precompile T11 Map PMNO LoRA (< 0.05 ms) and T08 Combat Micro HP-Saving Head (< 0.05 ms) for T18
        lora_compiled: dict[str, Any] | None = None
        if isinstance(map_lora, dict) and all(k in map_lora for k in ("W_A", "W_B", "w_pmno")):
            sc = float(map_lora.get("scale", 1.0))
            w_a_np = np.ascontiguousarray(map_lora["W_A"].detach().float().cpu().numpy().T, dtype=np.float32)
            w_b_np = np.ascontiguousarray(map_lora["W_B"].detach().float().cpu().numpy().reshape(-1) * sc, dtype=np.float32)
            w_p_np = np.ascontiguousarray(map_lora["w_pmno"].detach().float().cpu().numpy().reshape(-1) * sc, dtype=np.float32)
            d_in_lora = int(map_lora.get("d_in", 390))
            d_act_lora = max(0, d_in_lora - 6)
            lora_compiled = {
                "d_in": d_in_lora,
                "d_act": d_act_lora,
                "gate_pmno_min": max(0.35, float(map_lora.get("gate_pmno_min", 0.35))),
                "w_a_T": w_a_np,
                "w_a_act_T": np.ascontiguousarray(w_a_np[:d_act_lora], dtype=np.float32) if w_a_np.shape[0] == d_in_lora else None,
                "w_a_pmno_T_list": w_a_np[d_act_lora:].tolist() if w_a_np.shape[0] == d_in_lora else [],
                "w_b": w_b_np,
                "w_b_list": w_b_np.tolist(),
                "w_pmno": w_p_np,
                "w_pmno_list": w_p_np.tolist(),
            }

        cm_compiled: dict[str, Any] | None = None
        if isinstance(combat_micro, dict) and all(k in combat_micro for k in ("W1", "b1", "W2")):
            cm_alpha = float(combat_micro.get("alpha", 0.0))
            cm_en = bool(combat_micro.get("mod_tip_enabled") is True and cm_alpha > 0.0)
            cm_w1_T_np = np.ascontiguousarray(combat_micro["W1"].detach().float().cpu().numpy().T, dtype=np.float32)
            cm_b1_np = np.ascontiguousarray(combat_micro["b1"].detach().float().cpu().numpy(), dtype=np.float32)
            cm_w2_np = np.ascontiguousarray(combat_micro["W2"].detach().float().cpu().numpy().reshape(-1), dtype=np.float32)
            cm_compiled = {
                "enabled": cm_en,
                "alpha": cm_alpha,
                "min_pwin": max(0.85, float(combat_micro.get("min_pwin", 0.85))),
                "deadband": max(0.0, float(combat_micro.get("deadband", 0.55))),
                "tip_delta_threshold": max(0.0, float(combat_micro.get("tip_delta_threshold", 0.55))),
                "w1_T": cm_w1_T_np,
                "b1": cm_b1_np,
                "b1_list": cm_b1_np.tolist(),
                "w2": cm_w2_np,
                "w2_list": cm_w2_np.tolist(),
            }

        ev_list_py = syn_eval_valid.tolist()
        prem_list_py = [round(float(x), 3) for x in synergy_data["learned_id_premium"].tolist()]
        orig_list_py = [round(float(x), 3) for x in orig_m.tolist()]
        syn_160_T = np.ascontiguousarray(syn_160.T, dtype=np.float32)
        bundle = {
            "role": ch,
            "target_slot1_sha256": str(role_meta.get("target_slot1_sha256", "")).lower(),
            "synergy_causal": synergy_data,
            "synergy_card_names": syn_names,
            "synergy_card_to_idx": syn_card_to_idx,
            "synergy_160": syn_160,
            "synergy_160_T": syn_160_T,
            "synergy_partner_eff_rows": syn_partner_eff_rows,
            "synergy_eval_valid": syn_eval_valid,
            "synergy_eval_valid_list": ev_list_py,
            "synergy_relic_vecs": pre_relic_vecs,
            "synergy_relic_rows": pre_relic_rows,
            "synergy_prem_list": prem_list_py,
            "synergy_orig_list": orig_list_py,
            "synergy_fast_tuple": (
                syn_names,
                syn_card_to_idx,
                syn_160_T,
                syn_partner_eff_rows,
                ev_list_py,
                pre_relic_rows,
                prem_list_py,
                orig_list_py,
            ),
            "pc_head": pc_head,
            "pc_kind_to_idx": kind_to_idx,
            "pc_v_3bars_by_kind": v_3bars_by_kind,
            "pc_v_combined_by_kind": v_combined_by_kind,
            "pc_persona_w_mat": persona_w_mat,
            "pc_res_mlp": res_mlp_compiled,
            "compiled_personas": compiled_personas,
            "sae_mod_dict": sae_mod_dict,
            "sae_named": sae_named,
            "sae_b_pre": sae_b_pre,
            "sae_w_enc_T": sae_w_enc_T,
            "sae_b_enc": sae_b_enc,
            "sae_f1_gate": sae_f1_gate,
            "compiled_sae_indicators": compiled_sae_indicators,
            "map_pmno_lora": map_lora,
            "lora_compiled": lora_compiled,
            "combat_micro": combat_micro,
            "cm_compiled": cm_compiled,
            "persona_presets": persona_presets,
        }
        self._role_bundles[ch] = bundle
        return bundle, ""

    def slot_status(self, policy_slot: Any | None) -> dict[str, Any]:
        """Public metadata summary for ``hello`` / ``slot_info()`` (no ``_``-prefixed keys)."""
        active_sha = ""
        active_role = ""
        matched = False
        if policy_slot is not None:
            try:
                active_sha = str(policy_slot.ckpt_sha256() or "").lower()
                if policy_slot.engine is not None:
                    active_role = str(policy_slot.engine.model.effective_character or "").upper()
            except Exception:
                active_sha = ""
        if self.available and active_sha:
            mapped_role = str((self.manifest.get("sha256_to_role") or {}).get(active_sha, "")).upper()
            if mapped_role and (not active_role or mapped_role == active_role):
                _, err = self._get_role_bundle(mapped_role)
                matched = (err == "")
                active_role = mapped_role
                if matched and policy_slot is not None and getattr(policy_slot, "engine", None) is not None:
                    try:
                        p_net = getattr(getattr(policy_slot.engine, "model", None), "net", None)
                        self._extract_net_head_params(p_net, f"{mapped_role}:{active_sha}")
                    except Exception:
                        pass
        return {
            "available": bool(self.available),
            "status": "mounted" if matched else ("standby" if self.available else "unavailable"),
            "active_character": active_role or None,
            "slot1_sha256_matched": bool(matched),
            "manifest_sha256_prefix": self.manifest_sha256[:12] if self.manifest_sha256 else "",
            "supported_characters": self.supported_characters(),
            "total_asset_files": int(self.manifest.get("total_asset_files", 0)) if self.available else 0,
            "affects_gameplay": False,
            "contains_third_party_spirenet_weights": False,
        }

    def evaluate_frame(
        self,
        *,
        char_name: str,
        kind_name: str,
        frame: Any,
        state: dict[str, Any],
        pol_res: dict[str, Any] | None,
        policy_out: dict[str, Any],
        radar_out: dict[str, Any],
        radar_eng: Any,
        lang: str = "zh",
    ) -> dict[str, Any]:
        """Evaluate Slot-3 white-box state for the current frame with 100% silent fallback."""
        t0 = time.perf_counter()
        ch = (char_name or "IRONCLAD").upper()
        if not self.available:
            return {
                "active": False,
                "status": "dormant",
                "reason": self.unavailable_reason or "manifest_missing",
                "character": ch,
                "affects_gameplay": False,
            }

        if not policy_out.get("mounted") or not isinstance(pol_res, dict) or not pol_res.get("ok"):
            return {
                "active": False,
                "status": "dormant",
                "reason": "slot1_unmounted",
                "character": ch,
                "affects_gameplay": False,
            }

        if bool((policy_out.get("audit") or {}).get("external_conflict", False)):
            return {
                "active": False,
                "status": "dormant",
                "reason": "external_policy_conflict",
                "character": ch,
                "affects_gameplay": False,
            }

        slot1_sha = str(pol_res.get("model_sha256") or "").strip().lower()
        expected_sha = self.target_sha256_for_role(ch)
        if not slot1_sha or not expected_sha or slot1_sha != expected_sha:
            return {
                "active": False,
                "status": "dormant",
                "reason": "slot1_sha256_mismatch",
                "character": ch,
                "slot1_sha256_prefix": slot1_sha[:12],
                "expected_sha256_prefix": expected_sha[:12],
                "affects_gameplay": False,
            }

        bundle, err = self._get_role_bundle(ch)
        if bundle is None:
            return {
                "active": False,
                "status": "dormant",
                "reason": err or "slot3_bundle_unavailable",
                "character": ch,
                "affects_gameplay": False,
            }

        wb_cap = pol_res.get("_wb_capture")
        if not isinstance(wb_cap, dict) or not wb_cap.get("captured"):
            return {
                "active": False,
                "status": "dormant",
                "reason": "activation_hook_unavailable",
                "character": ch,
                "affects_gameplay": False,
            }

        h_final_0 = wb_cap.get("h_final_0")
        a_final = wb_cap.get("a_final")
        if (
            not isinstance(h_final_0, np.ndarray)
            or not isinstance(a_final, np.ndarray)
            or h_final_0.ndim != 1
            or a_final.ndim != 2
            or not np.all(np.isfinite(h_final_0))
            or not np.all(np.isfinite(a_final))
        ):
            return {
                "active": False,
                "status": "dormant",
                "reason": "nonfinite_or_invalid_activations",
                "character": ch,
                "affects_gameplay": False,
            }

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "active": True,
            "status": "mounted",
            "reason": "sha256_matched",
            "character": ch,
            "screen_kind": str(kind_name),
            "slot1_sha256_prefix": slot1_sha[:12],
            "manifest_sha256_prefix": self.manifest_sha256[:12],
            "affects_gameplay": False,
            "hooks": {
                "d_model": int(h_final_0.shape[0]),
                "n_actions": int(a_final.shape[0]),
                "h_final_l2": round(float(np.linalg.norm(h_final_0)), 4),
                "a_final_mean_l2": round(float(np.linalg.norm(a_final, axis=1).mean()), 4),
            },
            "components_ready": sorted(
                k for k in ("synergy_causal", "pc_head", "sae_mod_dict", "sae_named", "map_pmno_lora", "combat_micro", "persona_presets")
                if k in bundle
            ),
            "latency_ms": elapsed_ms,
        }

    def compute_wishlist_synergy_puzzle(
        self,
        *,
        char_name: str,
        state: dict[str, Any],
        whitebox_out: dict[str, Any] | None,
        radar_eng: Any,
        lang: str = "zh",
        top_k: int = 3,
    ) -> dict[str, Any] | None:
        """Compute < 0.05 ms weight-intrinsic causal synergy puzzle recommendations (T15).

        Strictly gated on ``whitebox_out["active"] is True`` (Slot 1 mounted + SHA-256 matched).
        Uses ``synergy_causal_<CHAR>.npz`` where ``S[x, y] = ΔD(offer x vs skip | +1 deck y vs +1 basic)``
        and ``learned_id_premium[x] = -id_zero_delta_skip[x]``.
        """
        if not isinstance(whitebox_out, dict) or not whitebox_out.get("active"):
            return None
        t0 = time.perf_counter()
        ch = (char_name or str(state.get("character", "IRONCLAD"))).upper()
        bundle = self._role_bundles.get(ch)
        if bundle is None:
            bundle, _ = self._get_role_bundle(ch)
            if bundle is None:
                return None

        (
            card_names,
            card_to_idx,
            syn_160_T,
            partner_eff_rows,
            ev_py,
            pre_relic_rows,
            prem_list,
            orig_list,
        ) = bundle["synergy_fast_tuple"]
        n_pool = len(card_names)
        is_en = (lang[0] in ("e", "E")) if isinstance(lang, str) and lang else False

        cnt_arr = [0] * n_pool
        owned_idxs: list[int] = []
        all_wt_one = True
        deck_in = state.get("deck")
        if deck_in:
            _c2i_get = card_to_idx.get
            _oi_append = owned_idxs.append
            for entry in deck_in:
                if entry:
                    ci = _c2i_get(entry[0])
                    if ci is not None:
                        cnt = entry[3]
                        if cnt > 0:
                            prev_c = cnt_arr[ci]
                            new_c = prev_c + cnt
                            cnt_arr[ci] = new_c
                            if prev_c == 0:
                                _oi_append(ci)
                            if new_c > 1:
                                all_wt_one = False

        relic_contribs: list[tuple[str, list[float]]] = []
        relic_rows_only: list[list[float]] = []
        relics_in = state.get("relics")
        if relics_in:
            seen_rel: set[str] = set()
            _pr_get = pre_relic_rows.get
            for r_entry in relics_in:
                if r_entry:
                    rid = r_entry[0]
                    if rid and rid not in seen_rel:
                        seen_rel.add(rid)
                        r_row = _pr_get(rid)
                        if r_row is not None:
                            relic_contribs.append((rid, r_row))
                            relic_rows_only.append(r_row)

        n_owned = len(owned_idxs)
        n_rel = len(relic_rows_only)
        if n_owned == 0 and n_rel == 0:
            return {
                "available": True,
                "character": ch,
                "held_nonbasic_cards": 0,
                "matched_archetype_relics": 0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
                "affects_gameplay": False,
                "items": [],
                "note": (
                    "Starter deck neutral; unlocks after drafting non-basic cards or build relics."
                    if is_en
                    else "起手基础牌暂无流派偏向，抓入核心牌或流派遗物后自动点亮。"
                ),
            }

        has_owned = n_owned > 0
        if has_owned:
            if all_wt_one:
                both_py: list[float] | None = (
                    syn_160_T[owned_idxs[0]].tolist()
                    if n_owned == 1
                    else syn_160_T[owned_idxs].sum(axis=0).tolist()
                )
            else:
                owned_wts = [1.0 if cnt_arr[i_o] <= 1 else (1.5 if cnt_arr[i_o] == 2 else 2.0) for i_o in owned_idxs]
                both_py = (np.asarray(owned_wts, dtype=np.float32) @ syn_160_T[owned_idxs]).tolist()
        else:
            both_py = None

        # Single-pass CPython scan with inline Top-3 selection (zero dict/slice/list-sort overhead!)
        k_req = 3 if top_k == 3 else max(1, int(top_k))
        r0 = relic_rows_only[0] if n_rel >= 1 else None
        r1 = relic_rows_only[1] if n_rel >= 2 else None
        r2 = relic_rows_only[2] if n_rel >= 3 else None
        if k_req == 3:
            t1_tot, t1_i, t1_dk, t1_rl = -1e300, -1, 0.0, 0.0
            t2_tot, t2_i, t2_dk, t2_rl = -1e300, -1, 0.0, 0.0
            t3_tot, t3_i, t3_dk, t3_rl = -1e300, -1, 0.0, 0.0
            for i in range(n_pool):
                if not ev_py[i] or (has_owned and cnt_arr[i] != 0):
                    continue
                if both_py is not None:
                    fw_i = both_py[i]
                    if fw_i < -0.15:
                        continue
                    rv_i = both_py[i + n_pool]
                    dk_i = ((fw_i if fw_i > 0.0 else 0.0) + 0.5 * (rv_i if rv_i > 0.0 else 0.0)) if fw_i >= -0.05 else 0.0
                else:
                    dk_i = 0.0
                if n_rel == 0:
                    rl_i = 0.0
                elif n_rel == 1:
                    rl_i = r0[i]  # type: ignore[index]
                elif n_rel == 2:
                    rl_i = r0[i] + r1[i]  # type: ignore[index]
                elif n_rel == 3:
                    rl_i = r0[i] + r1[i] + r2[i]  # type: ignore[index]
                else:
                    rl_i = 0.0
                    for r_row in relic_rows_only:
                        rl_i += r_row[i]
                tot_i = dk_i + rl_i
                if tot_i >= _MIN_PUZZLE_SYNERGY_LIFT and tot_i > t3_tot:
                    if tot_i > t1_tot:
                        t3_tot, t3_i, t3_dk, t3_rl = t2_tot, t2_i, t2_dk, t2_rl
                        t2_tot, t2_i, t2_dk, t2_rl = t1_tot, t1_i, t1_dk, t1_rl
                        t1_tot, t1_i, t1_dk, t1_rl = tot_i, i, dk_i, rl_i
                    elif tot_i > t2_tot:
                        t3_tot, t3_i, t3_dk, t3_rl = t2_tot, t2_i, t2_dk, t2_rl
                        t2_tot, t2_i, t2_dk, t2_rl = tot_i, i, dk_i, rl_i
                    else:
                        t3_tot, t3_i, t3_dk, t3_rl = tot_i, i, dk_i, rl_i
            top_cands: list[tuple[float, int, float, float]] = []
            if t1_i >= 0:
                top_cands.append((t1_tot, t1_i, t1_dk, t1_rl))
                if t2_i >= 0:
                    top_cands.append((t2_tot, t2_i, t2_dk, t2_rl))
                    if t3_i >= 0:
                        top_cands.append((t3_tot, t3_i, t3_dk, t3_rl))
        else:
            cands_scored: list[tuple[float, int, float, float]] = []
            for i in range(n_pool):
                if not ev_py[i] or (has_owned and cnt_arr[i] != 0):
                    continue
                if both_py is not None:
                    fw_i = both_py[i]
                    if fw_i < -0.15:
                        continue
                    rv_i = both_py[i + n_pool]
                    dk_i = ((fw_i if fw_i > 0.0 else 0.0) + 0.5 * (rv_i if rv_i > 0.0 else 0.0)) if fw_i >= -0.05 else 0.0
                else:
                    dk_i = 0.0
                rl_i = sum(r_row[i] for r_row in relic_rows_only) if n_rel else 0.0
                tot_i = dk_i + rl_i
                if tot_i >= _MIN_PUZZLE_SYNERGY_LIFT:
                    cands_scored.append((tot_i, i, dk_i, rl_i))
            cands_scored.sort(reverse=True)
            top_cands = cands_scored[:k_req]

        items: list[dict[str, Any]] = []
        card_lbl_cache: dict[str, str] | None = None
        relic_lbl_cache: dict[str, str] | None = None
        if top_cands and radar_eng is not None:
            nl_raw = getattr(radar_eng, "native_loc", None)
            nl_cards = nl_raw.get("cards") if isinstance(nl_raw, dict) else None
            nl_relics = nl_raw.get("relics") if isinstance(nl_raw, dict) else None
            glang = getattr(radar_eng, "native_game_lang", "")
            if (
                self._fast_loc_pair is not None
                and radar_eng is self._fast_loc_re
                and nl_cards is self._fast_loc_cards
                and nl_relics is self._fast_loc_relics
                and is_en == self._fast_loc_en
                and glang == self._fast_loc_glang
            ):
                card_lbl_cache, relic_lbl_cache = self._fast_loc_pair
            else:
                loc_key = (id(radar_eng), glang, id(nl_cards), id(nl_relics), is_en)
                cached_pair = self._loc_title_cache.get(loc_key)
                if cached_pair is None:
                    if len(self._loc_title_cache) >= 8:
                        self._loc_title_cache.pop(next(iter(self._loc_title_cache)), None)
                    cached_pair = ({}, {})
                    self._loc_title_cache[loc_key] = cached_pair
                self._fast_loc_re = radar_eng
                self._fast_loc_cards = nl_cards
                self._fast_loc_relics = nl_relics
                self._fast_loc_glang = glang
                self._fast_loc_en = is_en
                self._fast_loc_pair = cached_pair
                card_lbl_cache, relic_lbl_cache = cached_pair

        for tot_v, xi, dk_v, rl_v in top_cands:
            cid = card_names[xi]
            if card_lbl_cache is not None:
                disp = card_lbl_cache.get(cid)
                if disp is None:
                    disp = radar_eng.card_label(cid, 0, lang=lang)
                    card_lbl_cache[cid] = disp
            else:
                disp = cid
            fw_v = both_py[xi] if both_py is not None else 0.0
            rv_v = both_py[xi + n_pool] if both_py is not None else 0.0
            pr_v = prem_list[xi]
            or_v = orig_list[xi]
            cold_unlock = pr_v <= _COLD_ID_PREMIUM_THRESHOLD and tot_v >= _COLD_SYNERGY_UNLOCK_THRESHOLD

            # Track Top-2 signed net marginal partners without temporary list allocation or lambda sorting (< 0.02 ms!)
            b1_val = 0.0
            b1_k = ""
            b1_id = ""
            b2_val = 0.0
            b2_k = ""
            b2_id = ""
            if has_owned:
                p_row = partner_eff_rows[xi]
                if all_wt_one:
                    for yi in owned_idxs:
                        c_val = p_row[yi]
                        if c_val >= 0.08 and c_val > b2_val:
                            if c_val > b1_val:
                                b2_val, b2_k, b2_id = b1_val, b1_k, b1_id
                                b1_val, b1_k, b1_id = c_val, "card", card_names[yi]
                            else:
                                b2_val, b2_k, b2_id = c_val, "card", card_names[yi]
                else:
                    for yi in owned_idxs:
                        cnt_y = cnt_arr[yi]
                        wy = 1.0 if cnt_y <= 1 else (1.5 if cnt_y == 2 else 2.0)
                        c_val = wy * p_row[yi]
                        if c_val >= 0.08 and c_val > b2_val:
                            if c_val > b1_val:
                                b2_val, b2_k, b2_id = b1_val, b1_k, b1_id
                                b1_val, b1_k, b1_id = c_val, "card", card_names[yi]
                            else:
                                b2_val, b2_k, b2_id = c_val, "card", card_names[yi]
            for rid, r_row in relic_contribs:
                c_val = r_row[xi]
                if c_val >= 0.08:
                    if c_val > b1_val:
                        b2_val, b2_k, b2_id = b1_val, b1_k, b1_id
                        b1_val, b1_k, b1_id = c_val, "relic", rid
                    elif c_val > b2_val:
                        b2_val, b2_k, b2_id = c_val, "relic", rid

            top_partners: list[dict[str, Any]] = []
            for pval, pk, pid in ((b1_val, b1_k, b1_id), (b2_val, b2_k, b2_id)):
                if pval < 0.08:
                    break
                if pk == "card":
                    if card_lbl_cache is not None:
                        plbl = card_lbl_cache.get(pid)
                        if plbl is None:
                            plbl = radar_eng.card_label(pid, 0, lang=lang)
                            card_lbl_cache[pid] = plbl
                    else:
                        plbl = pid
                else:
                    if relic_lbl_cache is not None:
                        plbl = relic_lbl_cache.get(pid)
                        if plbl is None:
                            r_lbl = radar_eng.relic_label(pid, lang=lang)
                            plbl = f"[Relic] {r_lbl}" if is_en else f"[遗物] {r_lbl}"
                            relic_lbl_cache[pid] = plbl
                    else:
                        plbl = f"[Relic] {pid}" if is_en else f"[遗物] {pid}"
                top_partners.append(
                    {
                        "kind": pk,
                        "id": pid,
                        "display_name": plbl,
                        "lift": round(pval, 3),
                    }
                )
            if top_partners:
                if len(top_partners) == 1:
                    joined = top_partners[0]["display_name"]
                else:
                    sep = ", " if is_en else "、"
                    joined = f"{top_partners[0]['display_name']}{sep}{top_partners[1]['display_name']}"
                p_summary = f"Synergy w/: {joined}" if is_en else f"联动已持：{joined}"
            else:
                p_summary = ""

            items.append(
                {
                    "card_id": cid,
                    "display_name": disp,
                    "total_synergy_lift": round(tot_v, 3),
                    "deck_synergy_lift": round(dk_v, 3),
                    "relic_synergy_lift": round(rl_v, 3),
                    "forward_pick_lift": round(fw_v, 3),
                    "unlock_owned_lift": round(rv_v, 3),
                    "learned_id_premium": pr_v,
                    "orig_margin_vs_skip": or_v,
                    "is_cold_archetype_unlock": cold_unlock,
                    "partners": top_partners,
                    "partners_summary": p_summary,
                }
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        note = ""
        if not items:
            if n_owned or n_rel:
                note = (
                    "Held cards show no strong unowned synergy unlock yet (threshold >= +0.30)."
                    if is_en
                    else "当前已持卡牌尚未触发明显未持拼图增益（阈值 >= +0.30）。"
                )
            else:
                note = (
                    "Starter deck neutral; unlocks after drafting non-basic cards or build relics."
                    if is_en
                    else "起手基础牌暂无流派偏向，抓入核心牌或流派遗物后自动点亮。"
                )
        return {
            "available": True,
            "character": ch,
            "held_nonbasic_cards": n_owned,
            "matched_archetype_relics": n_rel,
            "latency_ms": elapsed_ms,
            "affects_gameplay": False,
            "note": note,
            "items": items,
        }

    def _extract_net_head_params(self, policy_net: Any, cache_key: str) -> dict[str, Any] | None:
        """Cache native-float32 PyTorch CPU analytical weights (avoiding OpenBLAS vs MKL thread contention)."""
        if cache_key and cache_key in self._net_head_cache:
            return self._net_head_cache[cache_key]
        if policy_net is None or not hasattr(policy_net, "act_score") or not hasattr(policy_net, "act_refs"):
            return None
        try:
            w_ref_t = policy_net.act_refs.weight.detach().float().cpu().contiguous()
            if w_ref_t.ndim != 2 or w_ref_t.shape[1] != 3 * w_ref_t.shape[0]:
                return None
            d = int(w_ref_t.shape[0])
            act_sc = policy_net.act_score
            fast_v22: dict[str, Any] | None = None
            if (
                isinstance(act_sc, torch.nn.Sequential)
                and len(act_sc) == 4
                and isinstance(act_sc[0], torch.nn.LayerNorm)
                and isinstance(act_sc[1], torch.nn.Linear)
                and isinstance(act_sc[2], torch.nn.GELU)
                and str(getattr(act_sc[2], "approximate", "none")) == "tanh"
                and isinstance(act_sc[3], torch.nn.Linear)
            ):
                ln0, fc1, gelu2, fc2 = act_sc[0], act_sc[1], act_sc[2], act_sc[3]
                w1 = fc1.weight.detach().float().cpu().contiguous()
                b1 = (
                    fc1.bias.detach().float().cpu().contiguous()
                    if fc1.bias is not None
                    else torch.zeros(w1.shape[0], dtype=torch.float32)
                )
                w2 = fc2.weight.detach().float().cpu().reshape(-1).contiguous()
                b2 = float(fc2.bias.detach().float().cpu().item()) if fc2.bias is not None else 0.0
                ln_w_t = ln0.weight.detach().float().cpu().contiguous() if ln0.weight is not None else None
                ln_b_t = ln0.bias.detach().float().cpu().contiguous() if ln0.bias is not None else None
                w1_gamma_mean = (
                    ((w1 * ln_w_t.unsqueeze(0)).mean(dim=1).contiguous())
                    if ln_w_t is not None
                    else w1.mean(dim=1).contiguous()
                )
                beta_w1_T = (ln_b_t @ w1.t()).contiguous() if ln_b_t is not None else None
                fast_v22 = {
                    "ln_eps": float(ln0.eps),
                    "ln_w": ln_w_t,
                    "ln_b": ln_b_t,
                    "w1_T": w1.t().contiguous(),
                    "w1_gamma_mean": w1_gamma_mean,
                    "beta_w1_T": beta_w1_T,
                    "b1": b1,
                    "gelu_approx": str(getattr(gelu2, "approximate", "none")),
                    "w2": w2,
                    "b2": b2,
                }

            head_copy = None
            if fast_v22 is None:
                with torch.inference_mode(False):
                    head_copy = copy.deepcopy(act_sc).cpu()
                    for p in head_copy.parameters():
                        p.requires_grad_(False)
                        p.data = torch.tensor(p.detach().cpu().numpy(), dtype=torch.float32, requires_grad=False)
                    head_copy.eval()

            info = {
                "d_model": d,
                "fast_v22": fast_v22,
                "act_score_f32": head_copy,
                "w_ref": w_ref_t,
                "w_ref_ts": w_ref_t[:, d:].contiguous(),
                "gl8_nodes": torch.tensor(_GL8_NODES_01, dtype=torch.float32),
                "gl8_weights": torch.tensor(_GL8_WEIGHTS_01, dtype=torch.float32),
            }
            if fast_v22 is not None:
                with torch.no_grad():
                    _wp = torch.zeros((8, d), dtype=torch.float32)
                    _ = torch.mv(fast_v22["w1_T"], (info["gl8_weights"] @ (_wp @ fast_v22["w1_T"])))
                    _ = _wp[0] @ info["w_ref_ts"]
            if cache_key:
                if len(self._net_head_cache) >= 16:
                    self._net_head_cache.pop(next(iter(self._net_head_cache)), None)
                self._net_head_cache[cache_key] = info
            return info
        except Exception:
            return None

    @staticmethod
    def _eval_act_score_np(a_mat: np.ndarray, head_info: dict[str, Any]) -> np.ndarray:
        """Native float32 forward evaluation of ``policy_net.act_score``."""
        fv = head_info.get("fast_v22")
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(a_mat, dtype=np.float32))
            if fv is not None:
                x_ln = torch.nn.functional.layer_norm(x, (head_info["d_model"],), fv["ln_w"], fv["ln_b"], fv["ln_eps"])
                h1 = x_ln @ fv["w1_T"] + fv["b1"]
                act = torch.nn.functional.gelu(h1, approximate=fv["gelu_approx"])
                return (act @ fv["w2"] + fv["b2"]).numpy().astype(np.float64)
        with torch.inference_mode(False), torch.no_grad():
            a_t = torch.tensor(np.ascontiguousarray(a_mat, dtype=np.float32), dtype=torch.float32)
            return head_info["act_score_f32"](a_t).reshape(-1).detach().numpy().astype(np.float64)

    def _compute_gl8_pathway_pair(
        self,
        *,
        head_info: dict[str, Any] | None,
        a_final: np.ndarray,
        refs_3d: np.ndarray | None,
        act_refs_out: np.ndarray | None = None,
        idx_a: int,
        idx_b: int,
        true_margin_known: float | None = None,
    ) -> dict[str, Any] | None:
        """Exact 8-point Gauss-Legendre physical pathway integral along ``a_B -> a_A`` on PyTorch MKL."""
        if (
            head_info is None
            or not isinstance(refs_3d, np.ndarray)
            or refs_3d.ndim != 2
            or idx_a == idx_b
            or not (0 <= idx_a < a_final.shape[0] and 0 <= idx_b < a_final.shape[0])
            or refs_3d.shape[0] <= max(idx_a, idx_b)
        ):
            return None
        d = int(head_info["d_model"])
        if a_final.shape[1] != d or refs_3d.shape[1] != 3 * d:
            return None

        # Exact Fundamental Theorem of Calculus shortcut: when target/seat refs match and P_act delta is zero,
        # 100% of da_tot lies in da_src, so line integral int_0^1 grad f . da_src dt == f(a_A) - f(a_B) identically!
        if (
            true_margin_known is not None
            and isinstance(act_refs_out, np.ndarray)
            and act_refs_out.shape == a_final.shape
            and np.array_equal(refs_3d[idx_a, d:], refs_3d[idx_b, d:])
        ):
            da_np = a_final[idx_a] - a_final[idx_b]
            da_src_np = act_refs_out[idx_a] - act_refs_out[idx_b]
            if float(np.max(np.abs(da_np - da_src_np))) <= 1e-6:
                tm = float(true_margin_known)
                sh_s = 1.0 if abs(tm) > 1e-12 else 0.0
                return {
                    "available": True,
                    "action_a_idx": int(idx_a),
                    "action_b_idx": int(idx_b),
                    "source_entity_ref": round(tm, 5),
                    "direct_action_pact": 0.0,
                    "target_entity_ref": 0.0,
                    "acting_seat_ref": 0.0,
                    "source_share": sh_s,
                    "direct_action_share": 0.0,
                    "target_share": 0.0,
                    "seat_share": 0.0,
                    "gl8_sum": round(tm, 5),
                    "true_margin": round(tm, 5),
                    "identity_abs_err": 0.0,
                }

        fv = head_info.get("fast_v22")
        with torch.no_grad():
            a_a = torch.from_numpy(np.ascontiguousarray(a_final[idx_a], dtype=np.float32))
            a_b = torch.from_numpy(np.ascontiguousarray(a_final[idx_b], dtype=np.float32))
            da_tot = a_a - a_b
            pts = a_b.unsqueeze(0) + head_info["gl8_nodes"].unsqueeze(1) * da_tot.unsqueeze(0)  # (8, d)

            if fv is not None:
                mu = pts.mean(dim=1, keepdim=True)
                u = pts - mu
                inv_std = torch.rsqrt((u * u).mean(dim=1, keepdim=True) + fv["ln_eps"])  # (8, 1)
                x_hat = u * inv_std
                x_ln = x_hat if fv["ln_w"] is None else (x_hat * fv["ln_w"])
                if fv["ln_b"] is not None:
                    x_ln = x_ln + fv["ln_b"]
                x_w1 = x_ln @ fv["w1_T"]  # (8, d)
                h1 = x_w1 + fv["b1"]
                h1_sq = h1 * h1
                t = torch.tanh(0.79788456 * (h1 + 0.044715 * h1 * h1_sq))
                gelu_grad = 0.5 * (1.0 + t) + 0.39894228 * h1 * (1.0 - t * t) * (1.0 + 0.134145 * h1_sq)
                g_h1 = gelu_grad * fv["w2"]  # (8, d)
                # Exact algebraic reduction across 8 GL quadrature weights (reuses L2-resident w1_T -> 0 cache thrash!):
                w_over_std = head_info["gl8_weights"] * inv_std.squeeze(1)  # (8,)
                term1 = torch.mv(fv["w1_T"], w_over_std @ g_h1)  # (d,) == (w_over_std @ g_h1) @ w1
                if fv["ln_w"] is not None:
                    term1 = term1 * fv["ln_w"]
                m1 = g_h1 @ fv["w1_gamma_mean"]  # (8,) == mean(g_xhat, dim=1)
                x_gamma_w1 = x_w1 if fv["beta_w1_T"] is None else (x_w1 - fv["beta_w1_T"])
                m2 = (g_h1 * x_gamma_w1).sum(dim=1) * (1.0 / float(d))  # (8,) == mean(g_xhat * x_hat, dim=1)
                avg_grad = term1 - torch.dot(w_over_std, m1) - ((w_over_std * m2) @ x_hat)
                if true_margin_known is not None:
                    true_margin = float(true_margin_known)
                else:
                    z_pair = self._eval_act_score_np(np.stack([a_final[idx_a], a_final[idx_b]], axis=0), head_info)
                    true_margin = float(z_pair[0] - z_pair[1])
            else:
                head_f32 = head_info["act_score_f32"]
                with torch.inference_mode(False), torch.enable_grad():
                    pts_g = pts.detach().clone().requires_grad_(True)
                    s_tot = head_f32(pts_g).sum()
                    grad_pts = torch.autograd.grad(s_tot, pts_g)[0].detach()
                    pair_t = torch.stack([a_a.detach().clone(), a_b.detach().clone()], dim=0)
                    z_pair_t = head_f32(pair_t).reshape(-1).detach()
                true_margin = float((z_pair_t[0] - z_pair_t[1]).item())
                avg_grad = head_info["gl8_weights"] @ grad_pts  # (d,)

            ig_sum_t = torch.dot(avg_grad, da_tot)
            has_refs_out = isinstance(act_refs_out, np.ndarray) and act_refs_out.shape == a_final.shape
            if has_refs_out and np.array_equal(refs_3d[idx_a, d:], refs_3d[idx_b, d:]):
                da_src_t = torch.from_numpy(
                    np.ascontiguousarray(act_refs_out[idx_a] - act_refs_out[idx_b], dtype=np.float32)
                )
                ig_sum, c_src = torch.stack([ig_sum_t, torch.dot(avg_grad, da_src_t)]).tolist()
                c_tgt = 0.0
                c_seat = 0.0
            elif has_refs_out:
                da_refs_t = torch.from_numpy(
                    np.ascontiguousarray(act_refs_out[idx_a] - act_refs_out[idx_b], dtype=np.float32)
                )
                r_ts = torch.from_numpy(
                    np.ascontiguousarray(refs_3d[idx_a, d:] - refs_3d[idx_b, d:], dtype=np.float32)
                )
                g_ts = avg_grad @ head_info["w_ref_ts"]  # (2*d,) 33% smaller L2 footprint
                ts_blocks = (g_ts * r_ts).view(2, d).sum(dim=1)
                ig_sum, c_refs_tot, c_tgt, c_seat = torch.cat(
                    [torch.stack([ig_sum_t, torch.dot(avg_grad, da_refs_t)]), ts_blocks]
                ).tolist()
                c_src = c_refs_tot - c_tgt - c_seat
            else:
                r_diff = torch.from_numpy(
                    np.ascontiguousarray(refs_3d[idx_a] - refs_3d[idx_b], dtype=np.float32)
                )
                g_ref = avg_grad @ head_info["w_ref"]  # (3*d,) row-major contiguous SGEMV
                c_blocks = (g_ref * r_diff).view(3, d).sum(dim=1)
                ig_sum = float(ig_sum_t.item())
                c_src, c_tgt, c_seat = c_blocks.tolist()
            c_pact = ig_sum - (c_src + c_tgt + c_seat)
        denom = abs(c_src) + abs(c_pact) + abs(c_tgt) + abs(c_seat)
        if denom > 1e-12:
            sh_src = abs(c_src) / denom
            sh_pact = abs(c_pact) / denom
            sh_tgt = abs(c_tgt) / denom
            sh_seat = abs(c_seat) / denom
        else:
            sh_src = sh_pact = sh_tgt = sh_seat = 0.0

        return {
            "available": True,
            "action_a_idx": int(idx_a),
            "action_b_idx": int(idx_b),
            "source_entity_ref": round(c_src, 5),
            "direct_action_pact": round(c_pact, 5),
            "target_entity_ref": round(c_tgt, 5),
            "acting_seat_ref": round(c_seat, 5),
            "source_share": round(sh_src, 4),
            "direct_action_share": round(sh_pact, 4),
            "target_share": round(sh_tgt, 4),
            "seat_share": round(sh_seat, 4),
            "gl8_sum": round(ig_sum, 5),
            "true_margin": round(true_margin, 5),
            "identity_abs_err": round(abs(ig_sum - true_margin), 7),
        }

    @staticmethod
    def _eval_res_mlp_potentials(
        res_mlp: dict[str, torch.Tensor] | None,
        a_final: np.ndarray,
        h_final_0: np.ndarray,
        kind_idx: int,
        af_t_pre: torch.Tensor | None = None,
    ) -> np.ndarray:
        """Evaluate ``OrthogonalResidualMLP.score_single`` on PyTorch MKL (pre-split, zero torch.cat/expand)."""
        n_act = int(a_final.shape[0])
        if res_mlp is None or n_act == 0:
            return np.zeros(n_act, dtype=np.float64)
        with torch.no_grad():
            af_t = af_t_pre if af_t_pre is not None else torch.from_numpy(np.ascontiguousarray(a_final, dtype=np.float32))
            h0_t = torch.from_numpy(np.ascontiguousarray(h_final_0, dtype=np.float32))
            if "fc1_w_a_T" in res_mlp:
                ctx_bias = h0_t @ res_mlp["fc1_w_h_T"] + res_mlp["fc1_ke_b"][int(kind_idx)]
                hidden = torch.nn.functional.gelu(af_t @ res_mlp["fc1_w_a_T"] + ctx_bias.unsqueeze(0))
            else:
                ke_t = res_mlp["kind_emb"][int(kind_idx)].unsqueeze(0).expand(n_act, -1)
                x = torch.cat([af_t, h0_t.unsqueeze(0).expand(n_act, -1), ke_t], dim=1)
                hidden = torch.nn.functional.gelu(x @ res_mlp["fc1_w_T"] + res_mlp["fc1_b"])
            return (hidden @ res_mlp["fc2_w"]).numpy().astype(np.float64)

    def compute_decision_ledger_and_personas(
        self,
        *,
        char_name: str,
        kind_name: str,
        in_combat: bool,
        whitebox_out: dict[str, Any] | None,
        pol_res: dict[str, Any] | None,
        policy_out: dict[str, Any] | None,
        action_labels: list[str] | None,
        policy_net: Any = None,
        lang: str = "zh",
        focus_action_idx: int | None = None,
        guardrail_logit_deltas: dict[int, float] | None = None,
    ) -> dict[str, Any] | None:
        """Compute < 1 ms T16 antisymmetric 3-bar decision ledger, 8-pt GL pathway, and read-only coach personas.

        Strictly gated on ``whitebox_out["active"] is True`` and ``affects_gameplay == False``.
        Macro 3-bar CAV weights (trained on ``G.IN_COMBAT == 0``) are strictly gated off during combat
        (including mid-combat ``CARD_SELECT`` hand discard/exhaust screens).
        """
        if (
            not isinstance(whitebox_out, dict)
            or not whitebox_out.get("active")
            or not isinstance(pol_res, dict)
            or not pol_res.get("ok")
            or not isinstance(policy_out, dict)
            or not policy_out.get("mounted")
        ):
            return None

        ch = (char_name or "IRONCLAD").upper()
        bundle, _ = self._get_role_bundle(ch)
        if bundle is None:
            return None

        wb_cap = pol_res.get("_wb_capture") or {}
        a_final = wb_cap.get("a_final")
        h_final_0 = wb_cap.get("h_final_0")
        refs_3d = wb_cap.get("refs_3d")
        act_refs_out = wb_cap.get("act_refs_out")
        if not isinstance(a_final, np.ndarray) or not isinstance(h_final_0, np.ndarray) or a_final.ndim != 2:
            return None

        slot1_sha = str(pol_res.get("model_sha256") or "")
        head_info = self._extract_net_head_params(policy_net, f"{ch}:{slot1_sha}")
        return self._compute_decision_ledger_and_personas_inner(
            ch=ch,
            kind_name=kind_name,
            in_combat=in_combat,
            bundle=bundle,
            head_info=head_info,
            pol_res=pol_res,
            policy_out=policy_out,
            a_final=a_final,
            h_final_0=h_final_0,
            refs_3d=refs_3d,
            act_refs_out=act_refs_out,
            action_labels=action_labels,
            lang=lang,
            focus_action_idx=focus_action_idx,
            guardrail_logit_deltas=guardrail_logit_deltas,
        )

    def _compute_decision_ledger_and_personas_inner(
        self,
        *,
        ch: str,
        kind_name: str,
        in_combat: bool,
        bundle: dict[str, Any],
        head_info: dict[str, Any] | None,
        pol_res: dict[str, Any],
        policy_out: dict[str, Any],
        a_final: np.ndarray,
        h_final_0: np.ndarray,
        refs_3d: np.ndarray | None,
        act_refs_out: np.ndarray | None,
        action_labels: list[str] | None,
        lang: str,
        focus_action_idx: int | None,
        guardrail_logit_deltas: dict[int, float] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()

        n_act = int(a_final.shape[0])
        is_en = str(lang or "zh").lower().startswith("en")
        labels = list(action_labels or ())

        def _lbl(ai: int) -> str:
            if 0 <= ai < len(labels) and labels[ai]:
                return str(labels[ai])
            return f"Action#{ai}" if is_en else f"动作#{ai}"

        rl_in = pol_res.get("raw_logits")
        if isinstance(rl_in, np.ndarray) and rl_in.shape[0] >= n_act and np.any(np.isfinite(rl_in[:n_act])):
            z_raw = rl_in[:n_act].astype(np.float64)
        elif head_info is not None and a_final.shape[1] == head_info["d_model"]:
            z_raw = self._eval_act_score_np(a_final, head_info)
        else:
            z_raw = np.full(n_act, np.nan, dtype=np.float64)
            for a_row in pol_res.get("actions") or ():
                ri = int(a_row.get("row", -1))
                if 0 <= ri < n_act:
                    z_raw[ri] = float(a_row.get("logit", np.nan))

        banned_set: set[int] = set()
        for a_row in pol_res.get("actions") or ():
            if a_row.get("banned"):
                banned_set.add(int(a_row.get("row", -1)))

        legal_unbanned = [i for i in range(n_act) if i not in banned_set and math.isfinite(float(z_raw[i]))]
        if not legal_unbanned:
            return {
                "available": False,
                "reason": "no_legal_actions",
                "affects_gameplay": False,
            }

        # Preserve policy_out candidate ordering for top-1 & runner-up selection
        ordered_cands: list[int] = []
        seen_c: set[int] = set()
        for c_obj in policy_out.get("candidates") or ():
            ai = int(c_obj.get("action_idx", -1))
            if ai in legal_unbanned and ai not in seen_c:
                seen_c.add(ai)
                ordered_cands.append(ai)
        for ai in sorted(legal_unbanned, key=lambda idx: -float(z_raw[idx])):
            if ai not in seen_c:
                seen_c.add(ai)
                ordered_cands.append(ai)

        top_idx = int(policy_out.get("top_action_idx", ordered_cands[0]))
        if top_idx not in legal_unbanned:
            top_idx = ordered_cands[0]

        runner_up_idx = next((ai for ai in ordered_cands if ai != top_idx), -1)
        comp_idx = (
            int(focus_action_idx)
            if (focus_action_idx is not None and int(focus_action_idx) in legal_unbanned and int(focus_action_idx) != top_idx)
            else runner_up_idx
        )

        # 1) 3-Bar Additive Concept Ledger + 8-pt GL Physical Pathway (out-of-combat strategic kinds with >= 2 choices)
        v_3bars_map: dict[str, torch.Tensor] = bundle["pc_v_3bars_by_kind"]
        v_comb_map: dict[str, torch.Tensor] = bundle["pc_v_combined_by_kind"]
        persona_w_mat: torch.Tensor = bundle["pc_persona_w_mat"]
        kind_to_idx: dict[str, int] = bundle["pc_kind_to_idx"]
        k_str = str(kind_name)
        af_t_all = torch.from_numpy(np.ascontiguousarray(a_final, dtype=np.float32))
        persona_dz_mat: np.ndarray | None = None
        ledger_out: dict[str, Any]
        if in_combat:
            ledger_out = {"available": False, "reason": "combat_frame"}
        elif k_str not in v_3bars_map:
            ledger_out = {"available": False, "reason": "unsupported_screen_kind"}
        elif len(legal_unbanned) < 2 or comp_idx < 0:
            ledger_out = {"available": False, "reason": "single_legal_action"}
        else:
            with torch.no_grad():
                if k_str in v_comb_map and a_final.shape[1] == int(v_comb_map[k_str].shape[0]):
                    comb_np = (af_t_all @ v_comb_map[k_str]).numpy()
                    bars_all = comb_np[:, :3].astype(np.float64)
                    persona_dz_mat = comb_np[:, 3:]
                else:
                    bars_all = (af_t_all @ v_3bars_map[k_str]).numpy().astype(np.float64)
            mlp_res_all = self._eval_res_mlp_potentials(
                bundle["pc_res_mlp"], a_final, h_final_0, kind_to_idx[k_str], af_t_pre=af_t_all
            )
            exact_res_all = z_raw - np.sum(bars_all, axis=1)

            def _pair_dict(ia: int, ib: int) -> dict[str, Any]:
                d_syn = float(bars_all[ia, 0] - bars_all[ib, 0])
                d_sh = float(bars_all[ia, 1] - bars_all[ib, 1])
                d_lg = float(bars_all[ia, 2] - bars_all[ib, 2])
                d_res = float(exact_res_all[ia] - exact_res_all[ib])
                d_mlp = float(mlp_res_all[ia] - mlp_res_all[ib])
                d_tot = float(z_raw[ia] - z_raw[ib])
                bar_entries = [
                    ("synergy_mech", "配合与机制", "Synergy & Mech", d_syn),
                    ("short_term_risk", "短期风险", "Short-Term Risk", d_sh),
                    ("long_term_boss", "长期Boss", "Endgame Boss", d_lg),
                    ("residual", "直觉残差", "Intuition Residual", d_res),
                ]
                dom_key, dom_zh, dom_en, dom_val = max(bar_entries, key=lambda t: abs(t[3]))
                return {
                    "action_a_idx": int(ia),
                    "action_a_label": _lbl(ia),
                    "action_b_idx": int(ib),
                    "action_b_label": _lbl(ib),
                    "delta_logit": round(d_tot, 5),
                    "bars": {
                        "synergy_mech": round(d_syn, 5),
                        "short_term_risk": round(d_sh, 5),
                        "long_term_boss": round(d_lg, 5),
                        "residual": round(d_res, 5),
                    },
                    "pcbm_mlp_residual": round(d_mlp, 5),
                    "pcbm_pred_margin": round(d_syn + d_sh + d_lg + d_mlp, 5),
                    "dominant_bar_key": dom_key,
                    "dominant_bar_label": dom_en if is_en else dom_zh,
                    "dominant_bar_delta": round(dom_val, 4),
                }

            pair_obj = _pair_dict(top_idx, comp_idx)
            pathway_obj = self._compute_gl8_pathway_pair(
                head_info=head_info,
                a_final=a_final,
                refs_3d=refs_3d,
                act_refs_out=act_refs_out,
                idx_a=top_idx,
                idx_b=comp_idx,
                true_margin_known=float(z_raw[top_idx] - z_raw[comp_idx]),
            )
            action_pots: list[dict[str, Any]] = []
            for ai in ordered_cands[:40]:
                action_pots.append(
                    {
                        "action_idx": int(ai),
                        "label": _lbl(ai),
                        "logit": round(float(z_raw[ai]), 5),
                        "synergy_mech": round(float(bars_all[ai, 0]), 5),
                        "short_term_risk": round(float(bars_all[ai, 1]), 5),
                        "long_term_boss": round(float(bars_all[ai, 2]), 5),
                        "residual": round(float(exact_res_all[ai]), 5),
                        "pcbm_mlp_residual": round(float(mlp_res_all[ai]), 5),
                    }
                )
            ledger_out = {
                "available": True,
                "screen_kind": k_str,
                "top_action_idx": int(top_idx),
                "runner_up_action_idx": int(runner_up_idx),
                "compare_action_idx": int(comp_idx),
                "pair": pair_obj,
                "pathway": pathway_obj,
                "action_potentials": action_pots,
            }

        # 2) Read-Only 4-Persona Comparison (T12 persona_presets_<CHAR>.json, affects_gameplay == False)
        z_leg_base = np.asarray([float(z_raw[ai]) for ai in legal_unbanned], dtype=np.float64)
        z_max_b = float(np.max(z_leg_base))
        exp_b = np.exp(np.clip(z_leg_base - z_max_b, -60.0, 0.0))
        probs_base = exp_b / max(1e-12, float(np.sum(exp_b)))
        rank_order_base = np.argsort(-z_leg_base)
        base_prob_by_act = {ai: float(probs_base[pos]) for pos, ai in enumerate(legal_unbanned)}
        raw_bal_top_idx = int(legal_unbanned[int(rank_order_base[0])])
        bal_eff_top_idx = int(top_idx) if (top_idx != raw_bal_top_idx and top_idx in base_prob_by_act) else raw_bal_top_idx

        if persona_dz_mat is None and persona_w_mat.shape[1] > 0 and a_final.shape[1] == int(persona_w_mat.shape[0]):
            with torch.no_grad():
                persona_dz_mat = (af_t_all @ persona_w_mat).numpy()

        personas_list: list[dict[str, Any]] = []
        for p_idx, p_entry in enumerate(bundle["compiled_personas"]):
            pkey = p_entry["key"]
            p_lbl = p_entry["label_en"] if is_en else p_entry["label_zh"]
            req_ooc = p_entry["require_out_of_combat"]
            app_kinds = p_entry["apply_kinds"]
            is_app = (pkey == "balanced_v22") or (
                (not req_ooc or not in_combat) and (not app_kinds or k_str in app_kinds)
            )
            alpha = float(p_entry["action_alpha"])
            w_vec = p_entry["w_vec"]
            has_steer = bool(
                is_app and alpha != 0.0 and isinstance(w_vec, torch.Tensor) and w_vec.shape[0] == a_final.shape[1]
            )

            has_guard_delta = bool(
                is_app
                and guardrail_logit_deltas
                and (
                    (k_str == "MAP" and p_entry.get("enable_map_guardrail"))
                    or (in_combat and p_entry.get("enable_combat_micro"))
                )
            )
            if has_steer or has_guard_delta:
                if has_steer:
                    if persona_dz_mat is not None and p_idx < persona_dz_mat.shape[1]:
                        dz_all = persona_dz_mat[:, p_idx]
                    else:
                        with torch.no_grad():
                            dz_all = ((af_t_all @ w_vec) * float(alpha)).numpy()
                else:
                    dz_all = None
                g_map = guardrail_logit_deltas if has_guard_delta else None
                z_leg_p = np.asarray(
                    [
                        float(z_raw[ai])
                        + (0.0 if dz_all is None else float(dz_all[ai]))
                        + (0.0 if g_map is None else float(g_map.get(ai, 0.0)))
                        for ai in legal_unbanned
                    ],
                    dtype=np.float64,
                )
                z_max_p = float(np.max(z_leg_p))
                exp_p = np.exp(np.clip(z_leg_p - z_max_p, -60.0, 0.0))
                probs_p = exp_p / max(1e-12, float(np.sum(exp_p)))
                rank_order = np.argsort(-z_leg_p)
                p_top_pos = int(rank_order[0])
                p_top_ai = int(legal_unbanned[p_top_pos])
                p_top_prob = float(probs_p[p_top_pos])
            else:
                probs_p = probs_base
                rank_order = rank_order_base
                p_top_ai = bal_eff_top_idx
                p_top_prob = float(base_prob_by_act.get(bal_eff_top_idx, float(probs_base[int(rank_order_base[0])])))

            shifted = bool(pkey != "balanced_v22" and is_app and p_top_ai != bal_eff_top_idx)
            top_cands_p: list[dict[str, Any]] = []
            for r_pos in rank_order[:3].tolist():
                cai = int(legal_unbanned[int(r_pos)])
                cprob = float(probs_p[int(r_pos)])
                top_cands_p.append(
                    {
                        "action_idx": cai,
                        "label": _lbl(cai),
                        "prob": round(cprob, 4),
                        "delta_prob": round(cprob - base_prob_by_act.get(cai, 0.0), 4),
                    }
                )

            if not is_app:
                scope_note = (
                    "Inactive on this screen (preserves Balanced v2.2)."
                    if is_en
                    else "当前画面不适用该重排（保持原版均衡）。"
                )
            elif shifted:
                scope_note = (
                    f"Shifts #1 to {_lbl(p_top_ai)} ({p_top_prob * 100.0:.0f}%)."
                    if is_en
                    else f"视角改选：首选转为 {_lbl(p_top_ai)}（{p_top_prob * 100.0:.0f}%）。"
                )
            else:
                scope_note = (
                    f"Agrees with #1 {_lbl(p_top_ai)} ({p_top_prob * 100.0:.0f}%)."
                    if is_en
                    else f"与原版首选一致：{_lbl(p_top_ai)}（{p_top_prob * 100.0:.0f}%）。"
                )

            personas_list.append(
                {
                    "key": pkey,
                    "label": p_lbl,
                    "applicable": bool(is_app),
                    "top_action_idx": p_top_ai,
                    "top_label": _lbl(p_top_ai),
                    "top_prob": round(p_top_prob, 4),
                    "shifted_from_balanced": shifted,
                    "bar_multipliers": {k: round(float(v), 3) for k, v in p_entry["bar_multipliers"].items()},
                    "note": scope_note,
                    "candidates": top_cands_p,
                }
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        return {
            "available": True,
            "character": ch,
            "screen_kind": k_str,
            "in_combat": bool(in_combat),
            "affects_gameplay": False,
            "default_persona": "balanced_v22",
            "ledger": ledger_out,
            "personas": personas_list,
            "latency_ms": elapsed_ms,
        }

    def evaluate_sae_indicators(
        self,
        *,
        char_name: str,
        whitebox_out: dict[str, Any] | None,
        pol_res: dict[str, Any] | None,
        lang: str = "zh",
        max_strip_badges: int = 2,
    ) -> dict[str, Any] | None:
        """Evaluate ``wb_val F1 >= 0.80`` TopK SAE residual-stream state indicators in ``< 0.05 ms`` (T17).

        Enforces:
          1. Strict ``whitebox_out["active"] == True`` SHA-256 gate (returns ``None`` when dormant).
          2. Exact bit-for-bit parity with ``t09_label_sae_features.py``:
             ``pre_sub = np.maximum(0.0, (h_final_0 - b_pre) @ W_enc_sub.T + b_enc_sub) >= tau``.
          3. Dual-F1 admission gate (both ``sae_single_latent_wb_val_f1 >= 0.80`` and
             ``sae_full_topk32_wb_val_f1 >= 0.80``) + 1-to-1 latent deduplication.
          4. Compact Top-Strip badge cap ``<= 2`` (filtering strictly to ``strip_badge_candidate == True``),
             while exposing all fired ``F1 >= 0.80`` indicators in ``active_indicators`` for Tab 0 & 1-50 floor Recap.
        """
        if not isinstance(whitebox_out, dict) or not whitebox_out.get("active"):
            return None
        if not isinstance(pol_res, dict) or not pol_res.get("ok"):
            return None

        ch = str(whitebox_out.get("character") or char_name or "").upper()
        bundle, err = self._get_role_bundle(ch)
        if bundle is None or err:
            return None

        b_pre: np.ndarray | None = bundle.get("sae_b_pre")
        w_enc_T: np.ndarray | None = bundle.get("sae_w_enc_T")
        b_enc: np.ndarray | None = bundle.get("sae_b_enc")
        compiled_inds: list[dict[str, Any]] = bundle.get("compiled_sae_indicators") or []
        if b_pre is None or w_enc_T is None or b_enc is None:
            return None

        wb_cap = pol_res.get("_wb_capture") if isinstance(pol_res.get("_wb_capture"), dict) else {}
        h0 = wb_cap.get("h_final_0")
        if not isinstance(h0, np.ndarray) or h0.ndim != 1 or h0.shape[0] != b_pre.shape[0]:
            return None

        t0 = time.perf_counter()
        is_en = str(lang or "zh").lower().startswith("en")
        h0_f32 = h0.astype(np.float32, copy=False)
        if not bool(np.all(np.isfinite(h0_f32))):
            return None

        pre_sub = np.maximum(np.float32(0.0), (h0_f32 - b_pre) @ w_enc_T + b_enc).tolist()
        cap_n = max(0, min(2, int(max_strip_badges)))

        scored: list[tuple[tuple[int, float, float, str], dict[str, Any]]] = []
        for ind in compiled_inds:
            act_val = float(pre_sub[ind["sub_pos"]])
            tau = float(ind["threshold"])
            if not math.isfinite(act_val) or act_val <= 0.0 or act_val < tau:
                continue
            conf_ratio = act_val / max(1e-6, tau)
            tsrc = ind["target_source"]
            if tsrc == "internal_model_belief":
                src_lbl = "Internal Belief" if is_en else "内部信念"
                src_prio = 0
            else:
                src_lbl = "State Latent" if is_en else "局面表征"
                src_prio = 1
            item = {
                "concept_id": ind["concept_id"],
                "label": ind["name_en"] if is_en else ind["name_zh"],
                "name_zh": ind["name_zh"],
                "name_en": ind["name_en"],
                "target_source": tsrc,
                "source_label": src_lbl,
                "strip_badge_candidate": bool(ind["strip_badge_candidate"]),
                "latent_idx": int(ind["latent_idx"]),
                "activation": round(act_val, 5),
                "threshold": round(tau, 5),
                "confidence_ratio": round(conf_ratio, 3),
                "wb_val_f1": round(float(ind["wb_val_f1"]), 4),
                "topk32_wb_val_f1": round(float(ind["topk32_wb_val_f1"]), 4),
                "probe_wb_val_f1": round(float(ind["probe_wb_val_f1"]), 4),
            }
            sort_key = (src_prio, -conf_ratio, -float(ind["wb_val_f1"]), str(ind["concept_id"]))
            scored.append((sort_key, item))

        scored.sort(key=lambda kv: kv[0])
        active_indicators = [kv[1] for kv in scored]
        strip_badges = [dict(x) for x in active_indicators if x["strip_badge_candidate"]][:cap_n]

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        return {
            "available": True,
            "character": ch,
            "affects_gameplay": False,
            "f1_gate": round(float(bundle.get("sae_f1_gate", 0.80)), 2),
            "admitted_catalog_count": len(compiled_inds),
            "max_strip_badges": cap_n,
            "strip_badges": strip_badges,
            "active_indicators": active_indicators,
            "latency_ms": elapsed_ms,
        }

    def evaluate_map_pmno_guardrail(
        self,
        *,
        char_name: str,
        kind_name: str,
        frame: Any,
        state: dict[str, Any],
        vocab: Any,
        pol_res: dict[str, Any] | None,
        policy_out: dict[str, Any] | None,
        whitebox_out: dict[str, Any] | None,
        action_labels: list[str] | None,
        score_2frames_fn: Callable[[bytes, bytes], tuple[np.ndarray, np.ndarray] | None] | None = None,
        run_2frame_expansion: bool = True,
        lang: str = "zh",
    ) -> dict[str, Any] | None:
        """Evaluate Map '?' PMNO Fight-Odds Blindspot Guardrail via 2-Frame Protocol Expansion + Slot-3 LoRA (T18-A).

        Cross-version design:
          - Primary guardrail uses exact 2-frame protocol expansion (``Monster`` vs ``Event``, weighted by
            ``p_fight = (prob_monster + prob_elite) / 10000``) over ``Slot 1`` whenever ``policy_out["mounted"]``
            is ``True`` (works across ANY ``Slot 1`` checkpoint version, even if ``Slot 3`` SHA-256 is inactive!).
          - When ``Slot 3`` ``whitebox_out["active"]`` is ``True``, also evaluates ``map_pmno_lora_<CHAR>.pt`` in
            ``< 0.05 ms`` (serving both as Phase-1 instant preview under ``defer_attribution=True`` and as companion
            verification).
        """
        if (
            kind_name != "MAP"
            or frame is None
            or vocab is None
            or not isinstance(policy_out, dict)
            or not policy_out.get("mounted")
            or bool((policy_out.get("audit") or {}).get("external_conflict", False))
            or not isinstance(pol_res, dict)
            or not pol_res.get("ok")
        ):
            return None

        t0 = time.perf_counter()
        is_en = str(lang or "zh").lower().startswith("en")
        ch = str((whitebox_out or {}).get("character") or state.get("character") or char_name or "IRONCLAD").upper()
        wb_active = bool(isinstance(whitebox_out, dict) and whitebox_out.get("active"))
        bundle: dict[str, Any] | None = None
        if wb_active:
            bundle = self._role_bundles.get(ch)
            if bundle is None:
                bundle, _ = self._get_role_bundle(ch)
        lora_cfg = bundle.get("lora_compiled") if isinstance(bundle, dict) else None
        gate_min = float(lora_cfg["gate_pmno_min"]) if isinstance(lora_cfg, dict) else 0.35

        t_list = getattr(frame, "tables", None)
        if isinstance(t_list, list):
            acts_t = t_list[_T_ACTIONS]
            mnodes = t_list[_T_MAP_NODES]
        else:
            acts_t = frame.table(_T_ACTIONS)
            mnodes = frame.table(_T_MAP_NODES)
        if acts_t is None or mnodes is None:
            return None
        n_act = int(acts_t.shape[0])
        n_mn = int(mnodes.shape[0])
        if n_act < 2 or n_mn == 0:
            return {
                "available": True,
                "evaluated": False,
                "reason": "single_action",
                "guardrail_triggered": False,
                "affects_gameplay": False,
            }

        _isfinite = math.isfinite
        rl_in = pol_res.get("raw_logits")
        z_raw: list[float] | None = None
        if isinstance(rl_in, np.ndarray) and rl_in.shape[0] >= n_act:
            cand_z: list[float] = rl_in[:n_act].tolist()
            if any(_isfinite(x) for x in cand_z):
                z_raw = cand_z
        if z_raw is None:
            z_raw = [math.nan] * n_act
            for a_row in pol_res.get("actions") or ():
                ri = int(a_row.get("row", -1))
                if 0 <= ri < n_act:
                    z_raw[ri] = float(a_row.get("logit", math.nan))

        acts_pol = pol_res.get("actions") or ()
        banned_set = {int(a.get("row", -1)) for a in acts_pol if a.get("banned")} if acts_pol else None
        acts_rows = acts_t.tolist()
        travel_actions: list[int] = []
        travel_node_by_act: dict[int, int] = {}
        for ai in range(n_act):
            if (banned_set is not None and ai in banned_set) or not _isfinite(z_raw[ai]):
                continue
            arow_i = acts_rows[ai]
            if arow_i[_AC_VERB] == _V_TRAVEL and arow_i[_AC_SRC_TABLE] == _T_MAP_NODES:
                mr = arow_i[_AC_SRC_ROW]
                if 0 <= mr < n_mn:
                    travel_actions.append(ai)
                    travel_node_by_act[ai] = mr

        if len(travel_actions) < 2:
            return {
                "available": True,
                "evaluated": False,
                "reason": "single_travel_branch",
                "guardrail_triggered": False,
                "affects_gameplay": False,
            }

        vid_key = id(vocab)
        unk_pt_id = self._unk_pt_id_cache.get(vid_key)
        if unk_pt_id is None:
            unk_pt_id = int(vocab.id("enum:MapPointType", "Unknown"))
            self._unk_pt_id_cache[vid_key] = unk_pt_id

        pmno_map: dict[int, tuple[float, float, float]] = {}
        pub_rows = getattr(frame, "pub_rows", None)
        pub_off = getattr(frame, "pub_off", None)
        if pub_rows is not None and pub_off is not None and len(pub_rows) > 4 and pub_rows[4] > 0:
            n_pm, o_pm = pub_rows[4], pub_off[4]
            pm_words: list[int] = frame.words[o_pm : o_pm + n_pm * 7].tolist()
            for base_i in range(0, n_pm * 7, 7):
                nr = pm_words[base_i + _PMNO_OWNER]
                p0 = pm_words[base_i + _PMNO_MON]
                p1 = pm_words[base_i + _PMNO_ELI]
                p2 = pm_words[base_i + _PMNO_TRE]
                p3 = pm_words[base_i + _PMNO_SHP]
                p4 = pm_words[base_i + _PMNO_EVT]
                s5 = p0 + p1 + p2 + p3 + p4
                if s5 > 0:
                    inv_s5 = 1.0 / s5
                    pmno_map[nr] = (p0 * inv_s5, p1 * inv_s5, p3 * inv_s5)
        else:
            pmno = frame.pub_map_node_odds
            if pmno is not None and len(pmno) > 0:
                for prow in pmno.tolist():
                    nr = prow[_PMNO_OWNER]
                    p0 = prow[_PMNO_MON]
                    p1 = prow[_PMNO_ELI]
                    p2 = prow[_PMNO_TRE]
                    p3 = prow[_PMNO_SHP]
                    p4 = prow[_PMNO_EVT]
                    s5 = p0 + p1 + p2 + p3 + p4
                    if s5 > 0:
                        inv_s5 = 1.0 / s5
                        pmno_map[nr] = (p0 * inv_s5, p1 * inv_s5, p3 * inv_s5)

        _mn_item = mnodes.item
        unk_pf_by_act: dict[int, float] = {}
        branch_pmno_info: list[tuple[float, float, float, float]] = []
        max_pf = 0.0
        for ai in travel_actions:
            mr = travel_node_by_act[ai]
            pm_v, pe_v, ps_v = pmno_map.get(mr, (0.0, 0.0, 0.0))
            if _mn_item((mr, _MN_POINT_TYPE)) == unk_pt_id:
                pf_raw = pm_v + pe_v
                pf_clamped = 1.0 if pf_raw > 1.0 else (0.0 if pf_raw < 0.0 else pf_raw)
                unk_pf_by_act[ai] = pf_clamped
                if pf_clamped > max_pf:
                    max_pf = pf_clamped
                branch_pmno_info.append((1.0, pm_v, pe_v, ps_v))
            else:
                branch_pmno_info.append((0.0, pm_v, pe_v, ps_v))

        if not unk_pf_by_act or max_pf < gate_min:
            return {
                "available": True,
                "evaluated": False,
                "reason": "pmno_below_gate",
                "character": ch,
                "max_unknown_p_fight": round(max_pf, 4),
                "gate_pmno_min": round(gate_min, 2),
                "guardrail_triggered": False,
                "affects_gameplay": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            }

        labels = action_labels or ()
        n_labels = len(labels)

        raw_top_idx = int(policy_out.get("top_action_idx", -1))
        if raw_top_idx not in travel_actions:
            return {
                "available": True,
                "evaluated": False,
                "reason": "top_action_non_travel",
                "character": ch,
                "max_unknown_p_fight": round(max_pf, 4),
                "gate_pmno_min": round(gate_min, 2),
                "guardrail_triggered": False,
                "affects_gameplay": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            }
        slot1_top_idx = raw_top_idx
        slot1_top_is_unk = slot1_top_idx in unk_pf_by_act
        p_fight_eff = unk_pf_by_act[slot1_top_idx] if slot1_top_is_unk else max_pf
        if slot1_top_is_unk and p_fight_eff < gate_min:
            return {
                "available": True,
                "evaluated": False,
                "reason": "selected_unknown_pmno_below_gate",
                "character": ch,
                "max_unknown_p_fight": round(max_pf, 4),
                "effective_p_fight": round(p_fight_eff, 4),
                "gate_pmno_min": round(gate_min, 2),
                "guardrail_triggered": False,
                "affects_gameplay": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            }
        hp_raw = float(state.get("hp", 50)) / max(1.0, float(state.get("max_hp", 80)))
        hp_frac = 1.0 if hp_raw > 1.0 else (0.0 if hp_raw < 0.0 else hp_raw)
        one_minus_hp = 1.0 - hp_frac

        # 1) Fast < 0.05 ms Slot-3 MapPmnoLoRA evaluation when Slot-3 SHA-256 is active
        lora_top_idx: int | None = None
        lora_deltas: dict[int, float] = {}
        wb_cap = pol_res.get("_wb_capture")
        a_final = wb_cap.get("a_final") if isinstance(wb_cap, dict) else None
        if (
            wb_active
            and isinstance(lora_cfg, dict)
            and isinstance(a_final, np.ndarray)
            and a_final.ndim == 2
            and a_final.shape[0] >= n_act
            and a_final.shape[1] + 6 == lora_cfg["d_in"]
            and lora_cfg["w_a_act_T"] is not None
        ):
            if len(travel_actions) == n_act:
                af_sub = a_final[:n_act] if a_final.dtype == np.float32 else a_final[:n_act].astype(np.float32)
            else:
                af_sub = a_final[travel_actions]
                if af_sub.dtype != np.float32:
                    af_sub = af_sub.astype(np.float32)
            act_proj_list = (af_sub @ lora_cfg["w_a_act_T"]).tolist()
            w_ap_list: list[list[float]] = lora_cfg["w_a_pmno_T_list"]
            w0, w1, w2, w3, w4, w5 = w_ap_list[0], w_ap_list[1], w_ap_list[2], w_ap_list[3], w_ap_list[4], w_ap_list[5]
            w_b_list: list[float] = lora_cfg["w_b_list"]
            w_p_list: list[float] = lora_cfg["w_pmno_list"]
            wp0, wp1, wp2, wp3, wp4, wp5 = w_p_list[0], w_p_list[1], w_p_list[2], w_p_list[3], w_p_list[4], w_p_list[5]
            n_rank = len(w_b_list)
            _tanh = math.tanh
            best_lora_score = -1e300
            if n_rank == 8:
                wb0, wb1, wb2, wb3, wb4, wb5, wb6, wb7 = (
                    w_b_list[0], w_b_list[1], w_b_list[2], w_b_list[3],
                    w_b_list[4], w_b_list[5], w_b_list[6], w_b_list[7],
                )
                for bi, ai in enumerate(travel_actions):
                    f0, f1, f2, f4 = branch_pmno_info[bi]
                    f3 = (f1 + f2) * one_minus_hp
                    f5 = hp_frac
                    arow = act_proj_list[bi]
                    dz_val = (
                        f0 * wp0 + f1 * wp1 + f2 * wp2 + f3 * wp3 + f4 * wp4 + f5 * wp5
                        + _tanh(arow[0] + f0 * w0[0] + f1 * w1[0] + f2 * w2[0] + f3 * w3[0] + f4 * w4[0] + f5 * w5[0]) * wb0
                        + _tanh(arow[1] + f0 * w0[1] + f1 * w1[1] + f2 * w2[1] + f3 * w3[1] + f4 * w4[1] + f5 * w5[1]) * wb1
                        + _tanh(arow[2] + f0 * w0[2] + f1 * w1[2] + f2 * w2[2] + f3 * w3[2] + f4 * w4[2] + f5 * w5[2]) * wb2
                        + _tanh(arow[3] + f0 * w0[3] + f1 * w1[3] + f2 * w2[3] + f3 * w3[3] + f4 * w4[3] + f5 * w5[3]) * wb3
                        + _tanh(arow[4] + f0 * w0[4] + f1 * w1[4] + f2 * w2[4] + f3 * w3[4] + f4 * w4[4] + f5 * w5[4]) * wb4
                        + _tanh(arow[5] + f0 * w0[5] + f1 * w1[5] + f2 * w2[5] + f3 * w3[5] + f4 * w4[5] + f5 * w5[5]) * wb5
                        + _tanh(arow[6] + f0 * w0[6] + f1 * w1[6] + f2 * w2[6] + f3 * w3[6] + f4 * w4[6] + f5 * w5[6]) * wb6
                        + _tanh(arow[7] + f0 * w0[7] + f1 * w1[7] + f2 * w2[7] + f3 * w3[7] + f4 * w4[7] + f5 * w5[7]) * wb7
                    )
                    lora_deltas[ai] = dz_val
                    sc_ai = z_raw[ai] + dz_val
                    if sc_ai > best_lora_score:
                        best_lora_score = sc_ai
                        lora_top_idx = ai
            else:
                for bi, ai in enumerate(travel_actions):
                    f0, f1, f2, f4 = branch_pmno_info[bi]
                    f3 = (f1 + f2) * one_minus_hp
                    f5 = hp_frac
                    arow = act_proj_list[bi]
                    dz_val = f0 * wp0 + f1 * wp1 + f2 * wp2 + f3 * wp3 + f4 * wp4 + f5 * wp5
                    for rk in range(n_rank):
                        dz_val += _tanh(arow[rk] + f0 * w0[rk] + f1 * w1[rk] + f2 * w2[rk] + f3 * w3[rk] + f4 * w4[rk] + f5 * w5[rk]) * w_b_list[rk]
                    lora_deltas[ai] = dz_val
                    sc_ai = z_raw[ai] + dz_val
                    if sc_ai > best_lora_score:
                        best_lora_score = sc_ai
                        lora_top_idx = ai
            if lora_deltas:
                l_mean = sum(lora_deltas.values()) / float(len(lora_deltas))
                for ai_k in travel_actions:
                    lora_deltas[ai_k] -= l_mean

        # 2) Exact 2-Frame Protocol Expansion (Monster vs Event) on Slot 1 (cross-version zero mismatch!)
        exp2_top_idx: int | None = None
        exp2_deltas: dict[int, float] = {}
        exp2_scores_centered: dict[int, float] = {}
        if run_2frame_expansion and score_2frames_fn is not None:
            st_col = mnodes[:, _MN_STATE].tolist()
            pt_col_all = mnodes[:, _MN_POINT_TYPE].tolist()
            all_unk_nodes = [nr for nr in range(n_mn) if st_col[nr] == _MNS_REACHABLE and pt_col_all[nr] == unk_pt_id]
            pair_frames = build_map_2state_expansion_frames(frame, all_unk_nodes, vocab)
            if pair_frames is not None:
                scored_2 = score_2frames_fn(pair_frames[0], pair_frames[1])
                if (
                    scored_2 is not None
                    and len(scored_2) == 2
                    and isinstance(scored_2[0], np.ndarray)
                    and isinstance(scored_2[1], np.ndarray)
                    and scored_2[0].shape[0] >= n_act
                    and scored_2[1].shape[0] >= n_act
                ):
                    zm_tr = [float(scored_2[0][ai]) for ai in travel_actions]
                    ze_tr = [float(scored_2[1][ai]) for ai in travel_actions]
                    if all(_isfinite(v) for v in zm_tr) and all(_isfinite(v) for v in ze_tr):
                        n_tr = float(len(travel_actions))
                        zm_mean = sum(zm_tr) / n_tr
                        ze_mean = sum(ze_tr) / n_tr
                        zo_tr = [z_raw[ai] for ai in travel_actions]
                        zo_mean = sum(zo_tr) / n_tr
                        best_exp2 = -1e300
                        for bi, ai in enumerate(travel_actions):
                            z2f_v = p_fight_eff * (zm_tr[bi] - zm_mean) + (1.0 - p_fight_eff) * (ze_tr[bi] - ze_mean)
                            exp2_scores_centered[ai] = z2f_v
                            exp2_deltas[ai] = z2f_v - (zo_tr[bi] - zo_mean)
                            if z2f_v > best_exp2:
                                best_exp2 = z2f_v
                                exp2_top_idx = ai

        if exp2_top_idx is not None:
            mode = "protocol_2frame_exact"
            guarded_top_idx = exp2_top_idx
            active_deltas = exp2_deltas
        elif lora_top_idx is not None:
            mode = "lora_fast_preview"
            guarded_top_idx = lora_top_idx
            active_deltas = lora_deltas
        else:
            mode = "pending_2frame_expansion"
            guarded_top_idx = slot1_top_idx
            active_deltas = {}

        triggered = bool(slot1_top_is_unk and p_fight_eff >= gate_min and guarded_top_idx != slot1_top_idx)
        z_guard_tr = [z_raw[ai] + float(active_deltas.get(ai, 0.0)) for ai in travel_actions]
        zg_max = max(z_guard_tr)
        _exp = math.exp
        eg = [_exp(-60.0 if (zv - zg_max) < -60.0 else (zv - zg_max)) for zv in z_guard_tr]
        eg_sum = sum(eg)
        g_pos = travel_actions.index(guarded_top_idx)
        s_pos = travel_actions.index(slot1_top_idx)
        guarded_prob = eg[g_pos] / (eg_sum if eg_sum > 1e-12 else 1e-12)
        orig_margin = z_raw[slot1_top_idx] - z_raw[guarded_top_idx]
        guarded_margin = z_guard_tr[g_pos] - z_guard_tr[s_pos]
        margin_shift = orig_margin + guarded_margin  # total swing against the ? branch

        s1_lbl = str(labels[slot1_top_idx]) if (0 <= slot1_top_idx < n_labels and labels[slot1_top_idx]) else (
            f"Route#{slot1_top_idx}" if is_en else f"路线#{slot1_top_idx}"
        )
        gd_lbl = s1_lbl if guarded_top_idx == slot1_top_idx else (
            str(labels[guarded_top_idx]) if (0 <= guarded_top_idx < n_labels and labels[guarded_top_idx]) else (
                f"Route#{guarded_top_idx}" if is_en else f"路线#{guarded_top_idx}"
            )
        )
        pf_i = int(p_fight_eff * 100.0 + 0.5)
        hp_i = int(hp_frac * 100.0 + 0.5)
        prob_i = int(guarded_prob * 100.0 + 0.5)
        if mode == "protocol_2frame_exact":
            mode_tag_zh, mode_tag_en = "2帧精确协议展开", "2-Frame Exact Protocol"
        elif mode == "lora_fast_preview":
            mode_tag_zh, mode_tag_en = "Slot-3 LoRA快评", "Slot-3 LoRA Preview"
        else:
            mode_tag_zh, mode_tag_en = "待2帧精确协议展开", "Pending 2-Frame Protocol"
        if mode == "pending_2frame_expansion":
            headline = ""
            detail = (
                "Awaiting 2-frame exact '?' protocol verification..."
                if is_en
                else "正在等待 2 帧精确协议展开核验问号出怪率…"
            )
        elif triggered:
            headline = (
                f"▲ '?' Blindspot Guardrail ({pf_i}% fight odds): switches to {gd_lbl}"
                if is_en
                else f"▲ 问号盲区护栏（出怪率 {pf_i}%）：建议改走 {gd_lbl}"
            )
            detail = (
                f"{mode_tag_en}: base policy treats '?' as 0-fight ({s1_lbl}); "
                f"accounting for {pf_i}% Monster/Elite odds at {hp_i}% HP flips #1 to "
                f"{gd_lbl} ({prob_i}%, Δmargin {guarded_margin:+.2f})."
                if is_en
                else f"{mode_tag_zh}：原策略将 `?` 当作 0 战斗（原选 {s1_lbl}）；"
                f"计入当前 {pf_i}% 出怪率（现血量 {hp_i}%）后重算翻选为 "
                f"{gd_lbl}（{prob_i}%，净优势 +{guarded_margin:.2f}）。"
            )
        elif not slot1_top_is_unk:
            headline = ""
            detail = (
                f"{mode_tag_en}: base #1 {s1_lbl} is a non-'?' node (adjacent '?' fight odds {pf_i}%); guardrail not triggered."
                if is_en
                else f"{mode_tag_zh}：原首选 {s1_lbl} 非问号节点（旁路问号出怪率 {pf_i}%），未触发盲区改选护栏。"
            )
        else:
            headline = ""
            detail = (
                f"{mode_tag_en}: verified against {pf_i}% '?' fight odds; #1 {s1_lbl} holds."
                if is_en
                else f"{mode_tag_zh}：已核对 {pf_i}% 问号出怪率，首选 {s1_lbl} 未翻转。"
            )

        return {
            "available": True,
            "evaluated": mode != "pending_2frame_expansion",
            "mode": mode,
            "character": ch,
            "affects_gameplay": False,
            "gate_pmno_min": round(gate_min, 2),
            "max_unknown_p_fight": round(max_pf, 4),
            "effective_p_fight": round(p_fight_eff, 4),
            "hp_frac": round(hp_frac, 4),
            "guardrail_triggered": triggered,
            "slot1_top_action_idx": slot1_top_idx,
            "slot1_top_label": s1_lbl,
            "slot1_top_is_unknown": slot1_top_is_unk,
            "guarded_top_action_idx": guarded_top_idx,
            "guarded_top_label": gd_lbl,
            "guarded_top_prob": round(guarded_prob, 4),
            "lora_top_action_idx": lora_top_idx,
            "protocol_2frame_top_action_idx": exp2_top_idx,
            "expected_margin_shift": round(margin_shift, 4),
            "guarded_margin_over_slot1": round(guarded_margin, 4),
            "logit_deltas": {str(ai): round(float(dv), 5) for ai, dv in active_deltas.items()} if triggered else {},
            "warning_headline": headline,
            "warning_detail": detail,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    def evaluate_combat_micro_tip(
        self,
        *,
        char_name: str,
        kind_name: str,
        whitebox_out: dict[str, Any] | None,
        pol_res: dict[str, Any] | None,
        policy_out: dict[str, Any] | None,
        action_labels: list[str] | None,
        dominance_ok_fn: Callable[[int], bool] | None = None,
        lang: str = "zh",
    ) -> dict[str, Any] | None:
        """Evaluate de-confounded High-P(Win) Combat Micro HP-Saving Tip in ``< 0.05 ms`` (T18-B).

        Strict safety gates:
          1. ``whitebox_out["active"] == True`` AND ``kind_name == "COMBAT"``.
          2. ``combat_micro["mod_tip_enabled"] is True`` (passed held-out ``wb_val`` CRN + Layer-0 dominance gain
             with zero regression -> ``IRONCLAD`` enabled; other 5 classes strictly disabled).
          3. ``p_win >= min_pwin`` (``0.85``).
          4. Pairwise raw scorer improvement ``>= tip_delta_threshold`` (``0.55``) after ``0.55`` deadband flips ``#1``,
             and candidate action passes ``dominance_ok_fn`` (never recommends a Layer-0 dominated blunder).
        """
        if not isinstance(whitebox_out, dict) or not whitebox_out.get("active"):
            return None
        if kind_name != "COMBAT":
            return None
        if (
            not isinstance(policy_out, dict)
            or not policy_out.get("mounted")
            or bool((policy_out.get("audit") or {}).get("external_conflict", False))
            or not isinstance(pol_res, dict)
            or not pol_res.get("ok")
        ):
            return None

        ch = str(whitebox_out.get("character") or char_name or "").upper()
        bundle, err = self._get_role_bundle(ch)
        if bundle is None or err:
            return None
        cm_cfg = bundle.get("cm_compiled")
        if not isinstance(cm_cfg, dict):
            return None

        t0 = time.perf_counter()
        if not cm_cfg["enabled"]:
            return {
                "available": True,
                "character": ch,
                "enabled_for_role": False,
                "tip_triggered": False,
                "reason": "role_gate_disabled",
                "affects_gameplay": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            }

        p_win = float(policy_out.get("p_win") if policy_out.get("p_win") is not None else pol_res.get("p_win", 0.0))
        min_pwin = float(cm_cfg["min_pwin"])
        if p_win < min_pwin:
            return {
                "available": True,
                "character": ch,
                "enabled_for_role": True,
                "tip_triggered": False,
                "reason": "pwin_below_threshold",
                "p_win": round(p_win, 4),
                "min_pwin": round(min_pwin, 2),
                "affects_gameplay": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            }

        wb_cap = pol_res.get("_wb_capture") if isinstance(pol_res.get("_wb_capture"), dict) else {}
        a_final = wb_cap.get("a_final")
        if not isinstance(a_final, np.ndarray) or a_final.ndim != 2 or a_final.shape[1] != int(cm_cfg["w1_T"].shape[0]):
            return None

        n_act = int(a_final.shape[0])
        _isfinite = math.isfinite
        rl_in = pol_res.get("raw_logits")
        z_raw: list[float] | None = None
        if isinstance(rl_in, np.ndarray) and rl_in.shape[0] >= n_act:
            cand_z = [float(x) for x in rl_in[:n_act].tolist()]
            if any(_isfinite(x) for x in cand_z):
                z_raw = cand_z
        if z_raw is None:
            z_raw = [math.nan] * n_act
            for a_row in pol_res.get("actions") or ():
                ri = int(a_row.get("row", -1))
                if 0 <= ri < n_act:
                    z_raw[ri] = float(a_row.get("logit", math.nan))

        acts_pol = pol_res.get("actions") or ()
        banned_set = {int(a.get("row", -1)) for a in acts_pol if a.get("banned")} if acts_pol else set()
        legal_unbanned = [i for i in range(n_act) if i not in banned_set and _isfinite(z_raw[i])]
        if len(legal_unbanned) < 2:
            return {
                "available": True,
                "character": ch,
                "enabled_for_role": True,
                "tip_triggered": False,
                "reason": "single_legal_action",
                "p_win": round(p_win, 4),
                "min_pwin": round(min_pwin, 2),
                "affects_gameplay": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            }

        slot1_top_idx = int(policy_out.get("top_action_idx", legal_unbanned[0]))
        if slot1_top_idx not in legal_unbanned:
            slot1_top_idx = max(legal_unbanned, key=lambda ai: z_raw[ai])

        af_leg = (
            a_final.astype(np.float32, copy=False)
            if len(legal_unbanned) == n_act
            else a_final[legal_unbanned].astype(np.float32, copy=False)
        )
        pre_mat: list[list[float]] = (af_leg @ cm_cfg["w1_T"]).tolist()
        b1_list: list[float] = cm_cfg["b1_list"]
        w2_list: list[float] = cm_cfg["w2_list"]
        n_hid = len(b1_list)
        _erf = math.erf
        _inv_sqrt2 = 0.7071067811865475

        deadband = float(cm_cfg["deadband"])
        alpha = float(cm_cfg["alpha"])
        raw_s_map: dict[int, float] = {}
        dz_db_map: dict[int, float] = {}
        comb_z_map: dict[int, float] = {}
        for bi, ai in enumerate(legal_unbanned):
            prow = pre_mat[bi]
            s_val = 0.0
            for hk in range(n_hid):
                hv = prow[hk] + b1_list[hk]
                s_val += 0.5 * hv * (1.0 + _erf(hv * _inv_sqrt2)) * w2_list[hk]
            raw_s_map[ai] = s_val
            if deadband > 0.0:
                abs_s = -s_val if s_val < 0.0 else s_val
                if abs_s <= deadband:
                    dz_v = 0.0
                else:
                    dz_v = (abs_s - deadband) if s_val > 0.0 else -(abs_s - deadband)
            else:
                dz_v = s_val
            dz_db_map[ai] = dz_v
            comb_z_map[ai] = z_raw[ai] + alpha * dz_v

        ranked_micro = sorted(legal_unbanned, key=lambda ai: -comb_z_map[ai])
        micro_top_idx = slot1_top_idx
        for cand_ai in ranked_micro:
            if cand_ai == slot1_top_idx:
                micro_top_idx = slot1_top_idx
                break
            if dominance_ok_fn is not None and not bool(dominance_ok_fn(cand_ai)):
                continue
            micro_top_idx = cand_ai
            break

        raw_delta = float(raw_s_map[micro_top_idx] - raw_s_map[slot1_top_idx])
        comb_gain = float(comb_z_map[micro_top_idx] - comb_z_map[slot1_top_idx])
        tip_thresh = float(cm_cfg["tip_delta_threshold"])
        triggered = bool(
            micro_top_idx != slot1_top_idx
            and comb_gain > 1e-6
            and raw_delta >= tip_thresh
        )

        is_en = str(lang or "zh").lower().startswith("en")
        labels = list(action_labels or ())

        def _lbl(ai: int) -> str:
            if 0 <= ai < len(labels) and labels[ai]:
                return str(labels[ai])
            return f"Action#{ai}" if is_en else f"动作#{ai}"

        pw_pct = p_win * 100.0
        if triggered:
            tip_headline = (
                f"◈ High-Win HP-Saving Tip (P(Win) {pw_pct:.0f}%): prefer {_lbl(micro_top_idx)}"
                if is_en
                else f"◈ 稳赢省血微操提示（胜算 {pw_pct:.0f}%）：优先 {_lbl(micro_top_idx)}"
            )
            tip_detail = (
                f"De-confounded CRN micro-head prefers {_lbl(micro_top_idx)} over {_lbl(slot1_top_idx)} "
                f"(Δmicro {raw_delta:+.2f}, net Δz {comb_gain:+.2f}) to trim avoidable HP/potion loss."
                if is_en
                else f"同种子 CRN 去混淆省血头建议先打 {_lbl(micro_top_idx)}（替代原首选 {_lbl(slot1_top_idx)}，"
                f"省血分差 {raw_delta:+.2f}，重排净增益 {comb_gain:+.2f}）以减少稳赢局无谓掉血。"
            )
        else:
            tip_headline = ""
            tip_detail = ""

        return {
            "available": True,
            "character": ch,
            "enabled_for_role": True,
            "tip_triggered": triggered,
            "affects_gameplay": False,
            "p_win": round(p_win, 4),
            "min_pwin": round(min_pwin, 2),
            "alpha": round(alpha, 3),
            "deadband": round(deadband, 3),
            "tip_delta_threshold": round(tip_thresh, 3),
            "slot1_action_idx": int(slot1_top_idx),
            "slot1_label": _lbl(slot1_top_idx),
            "micro_action_idx": int(micro_top_idx),
            "micro_label": _lbl(micro_top_idx),
            "micro_raw_delta": round(raw_delta, 4),
            "combined_logit_gain": round(comb_gain, 4),
            "logit_deltas": {str(ai): round(float(alpha * dz_db_map[ai]), 5) for ai in legal_unbanned} if triggered else {},
            "tip_headline": tip_headline,
            "tip_detail": tip_detail,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }
