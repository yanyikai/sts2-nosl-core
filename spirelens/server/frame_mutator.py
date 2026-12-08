"""Schema-validated binary OBS frame mutator for isolated public-input experiments.

Every mutation rebuilds CSR variable slices, canonical multiset ordering, table
pointers (ACTIONS, OPTIONS, REFS, STRUCT_REF, PUB_CARD_ROW_EXTRA, CARD_X_CALC,
POT_CALC), FNV-1a checksums, and verifies the output with ``check_frame(parse_frame(...,
verify_hashes=True))``. Unsupported enchantments, dynamic variables, or per-instance
metadata are rejected rather than approximated.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from spire.proto import Frame, card_content_key, check_frame, fnv1a32, parse_frame
from spire.schema import (
    ACTION_SORT_COLS,
    ActionCol,
    CARD_X_CALC_N_COLS,
    CARD_X_CALC_TABLE,
    CardCol,
    CardXCalcCol,
    CardXCalcFlag,
    CardXSentinel,
    CostFlag,
    CreatureCol,
    CreatureKind,
    DATA_OFFSET,
    DIR_STRIDE,
    FOE_CALC5_N_COLS,
    FOE_CALC5_TABLE,
    FOE_CALC6_N_COLS,
    FOE_CALC6_TABLE,
    FOE_N_COLS,
    FOE_TABLE,
    FoeCalc5Col,
    FoeCalc5Flag,
    FoeCol,
    FoeFlag,
    G,
    H,
    HandFlag,
    IntentCol,
    ItemZone,
    Kind,
    MapEdgeCol,
    MapNodeCol,
    MapNodeFlag,
    MapNodeState,
    N_COLS,
    N_TABLES,
    OptionCol,
    OptionFlag,
    OptionKind,
    POT_CALC_N_COLS,
    POT_CALC_TABLE,
    PUB_CARD_META_N_COLS,
    PUB_CARD_META_TABLE,
    PUB_CARD_ROW_EXTRA_N_COLS,
    PUB_CARD_ROW_EXTRA_TABLE,
    PUB_FOE_PASSIVE_N_COLS,
    PUB_FOE_PASSIVE_TABLE,
    PUB_MAP_NODE_ODDS_N_COLS,
    PUB_MAP_NODE_ODDS_TABLE,
    PUB_RUN_N_COLS,
    PUB_RUN_TABLE,
    PotCalcCol,
    PotCalcFlag,
    PotionCol,
    PowerCol,
    PubCardMetaCol,
    PubCardRowExtraCol,
    PubCardRowExtraFlag,
    PubFoePassiveCol,
    PubFoePassiveFlag,
    PubMapNodeOddsCol,
    PubMapNodeOddsFlag,
    PubRunCol,
    ROUTE_MAX_ROWS,
    ROUTE_N_COLS,
    ROUTE_TABLE,
    RefCol,
    RelicCol,
    RouteCol,
    STRUCT_REF_N_COLS,
    STRUCT_REF_TABLE,
    SeatCol,
    StructRefCol,
    TURN_CALC6_N_COLS,
    TURN_CALC6_TABLE,
    TURN_N_COLS,
    TURN_TABLE,
    Table,
    TurnCalc6Col,
    TurnCalc6Flag,
    TurnCol,
    TurnFlag,
    VarCol,
    Verb,
    WORD,
    Zone,
)

_KEYWORD_BITS: dict[str, int] = {
    "Exhaust": 1 << 0,
    "Ethereal": 1 << 1,
    "Innate": 1 << 2,
    "Unplayable": 1 << 3,
    "Retain": 1 << 4,
    "Sly": 1 << 5,
    "Eternal": 1 << 6,
}

_CATALOG_CACHE: dict[Path, dict[str, list[dict[str, Any]]]] = {}


def load_card_catalog(vocab_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Load card level metadata indexed by card vocab ID string from catalog.json."""
    key = (vocab_dir / "catalog.json").resolve()
    cached = _CATALOG_CACHE.get(key)
    if cached is not None:
        return cached
    data = json.loads(key.read_text(encoding="utf-8"))
    cards = data["categories"]["card"]
    _CATALOG_CACHE[key] = cards
    return cards


def _i32_hash(raw_b: bytes) -> int:
    h32 = fnv1a32(raw_b)
    return h32 - (1 << 32) if h32 >= (1 << 31) else h32


def _lookup_card_level(
    catalog_cards: dict[str, list[dict[str, Any]]],
    vocab: Any,
    card_name: str,
    level: int,
    *,
    allow_x_cost: bool = False,
) -> tuple[int, dict[str, Any]]:
    if card_name == "MAD_SCIENCE":
        raise ValueError("MAD_SCIENCE requires runtime PUB_CARD_ROW_EXTRA variant metadata")
    cid = vocab.id("card", card_name)
    if cid <= 1:
        raise ValueError(f"unknown card {card_name}")
    levels = catalog_cards.get(str(cid), ())
    info = next((entry for entry in levels if int(entry.get("level", -1)) == int(level)), None)
    if info is None:
        raise ValueError(f"missing catalog level {level} for {card_name}")
    if info.get("multiplayer_constraint") == "MultiplayerOnly":
        raise ValueError(f"multiplayer-only card {card_name}")
    if not allow_x_cost and (info.get("costs_x") or info.get("star_x")):
        raise ValueError(f"X-cost card unsupported for synthetic edit: {card_name}")
    fee = info.get("energy_cost")
    if not info.get("costs_x") and (not isinstance(fee, int) or fee < -1 or fee > 10):
        raise ValueError(f"unsupported energy_cost for {card_name}: {fee}")
    return cid, info


def _build_card_row_and_vars(
    vocab: Any,
    cid: int,
    info: dict[str, Any],
    *,
    zone: int,
    pos: int,
    count: int,
    upgrade: int,
    aux: int = -1,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Construct a schema-valid CARDS row + its VARS rows from catalog metadata (aligned with ObsEncoder.Cards.cs)."""
    kw_bits = 0
    for kw in info.get("keywords", ()):
        bit = _KEYWORD_BITS.get(str(kw))
        if bit is None:
            raise ValueError(f"unsupported keyword {kw}")
        kw_bits |= bit

    costs_x = bool(info.get("costs_x"))
    star_x = bool(info.get("star_x"))
    energy_cost = 0 if costs_x else int(info["energy_cost"])
    raw_star = int(info.get("star_cost", -1))
    star_cost = 0 if star_x else (raw_star if raw_star >= 0 else -1)
    cost_flags = 0
    if costs_x:
        cost_flags |= int(CostFlag.COSTS_X)
    if star_x:
        cost_flags |= int(CostFlag.STAR_X)
    if star_x or star_cost >= 0:
        cost_flags |= int(CostFlag.STAR_VISIBLE)

    row = np.zeros(int(N_COLS[Table.CARDS]), dtype=np.int32)
    row[CardCol.ZONE] = int(zone)
    row[CardCol.SEAT] = 0
    row[CardCol.POS] = int(pos)
    row[CardCol.COUNT] = int(count)
    row[CardCol.CARD_ID] = int(cid)
    row[CardCol.UPGRADE_LEVEL] = int(upgrade)
    row[CardCol.ENERGY_COST] = int(energy_cost)
    row[CardCol.COST_FLAGS] = int(cost_flags)
    row[CardCol.ENERGY_COST_COLOR] = 0
    row[CardCol.STAR_COST] = int(star_cost)
    row[CardCol.STAR_COST_COLOR] = 0
    row[CardCol.KEYWORD_BITS] = int(kw_bits)
    row[CardCol.ENCHANT_ID] = 0
    row[CardCol.ENCHANT_AMOUNT] = -1
    row[CardCol.ENCHANT_STATUS] = 0
    row[CardCol.AFFLICTION_ID] = 0
    row[CardCol.AFFLICTION_AMOUNT] = 0
    row[CardCol.REPLAY_COUNT] = 0
    row[CardCol.HAND_FLAGS] = 0
    row[CardCol.UNPLAYABLE_REASON] = 0
    row[CardCol.VAR_OFF] = -1
    row[CardCol.VAR_CNT] = 0
    row[CardCol.LINK_ROW] = -1
    row[CardCol.AUX] = int(aux)
    row[CardCol.SEL_COUNT] = 0

    printed = list(info.get("printed_vars") or ())
    vars_meta = info.get("vars") or {}
    var_rows: list[np.ndarray] = []
    for name in printed:
        vid = vocab.id("var_name", str(name))
        if vid <= 1:
            raise ValueError(f"unknown var_name {name}")
        meta = vars_meta.get(name) or {}
        base = meta.get("base")
        if not isinstance(base, int) or isinstance(base, bool):
            raise ValueError(f"non-integer dynamic var {name}={base!r}")
        vr = np.zeros(int(N_COLS[Table.VARS]), dtype=np.int32)
        vr[VarCol.OWNER_TABLE] = int(Table.CARDS)
        vr[VarCol.OWNER_ROW] = 0  # filled after card row index is fixed
        vr[VarCol.TARGET_ROW] = -1
        vr[VarCol.VAR_ID] = int(vid)
        vr[VarCol.SHOWN] = int(base)
        vr[VarCol.BASE] = int(base)
        vr[VarCol.ENCHANTED] = int(base)
        vr[VarCol.FLAGS] = 0
        var_rows.append(vr)
    var_rows.sort(key=lambda r: int(r[VarCol.VAR_ID]))
    return row, var_rows


def _card_has_unsafe_metadata(frame: Frame, card_row: int) -> bool:
    cards = frame.table(Table.CARDS)
    c = cards[card_row]
    if (
        int(c[CardCol.ENCHANT_ID]) != 0
        or int(c[CardCol.AFFLICTION_ID]) != 0
        or int(c[CardCol.LINK_ROW]) != -1
        or int(c[CardCol.REPLAY_COUNT]) != 0
    ):
        return True
    pce = frame.pub_card_row_extra
    if pce is not None and len(pce) > 0:
        if bool((pce[:, PubCardRowExtraCol.OWNER_CARD_ROW] == card_row).any()):
            return True
    cxc = frame.card_x_calc
    if cxc is not None and len(cxc) > 0:
        if bool((cxc[:, CardXCalcCol.OWNER_CARD_ROW] == card_row).any()):
            return True
    sr = frame.struct_refs
    if sr is not None and len(sr) > 0:
        if bool(((sr[:, StructRefCol.OWNER_TABLE] == int(Table.CARDS)) & (sr[:, StructRefCol.OWNER_ROW] == card_row)).any()):
            return True
    return False


def assert_no_phantom_entities(frame: Frame) -> None:
    """Reject schema-invalid zeroed phantom rows (ZONE==0 or ID<=0) that Tokenizer would still emit."""
    cards = frame.table(Table.CARDS)
    if len(cards) > 0:
        if bool((cards[:, CardCol.ZONE] == 0).any()) or bool((cards[:, CardCol.CARD_ID] <= 0).any()) or bool((cards[:, CardCol.COUNT] <= 0).any()):
            raise ValueError("phantom card row detected (ZONE==0, CARD_ID<=0, or COUNT<=0)")
    relics = frame.table(Table.RELICS)
    if len(relics) > 0:
        if bool((relics[:, RelicCol.ZONE] == 0).any()) or bool((relics[:, RelicCol.RELIC_ID] <= 0).any()):
            raise ValueError("phantom relic row detected (ZONE==0 or RELIC_ID<=0)")
    potions = frame.table(Table.POTIONS)
    if len(potions) > 0:
        if bool((potions[:, PotionCol.ZONE] == 0).any()) or bool((potions[:, PotionCol.POTION_ID] <= 0).any()):
            raise ValueError("phantom potion row detected (ZONE==0 or POTION_ID<=0)")


def is_eternal_card_row(card_row: np.ndarray) -> bool:
    """True iff CardModel.IsRemovable is false in STS2 (CardKeyword.Eternal bit 1 << 6)."""
    return (int(card_row[CardCol.KEYWORD_BITS]) & int(_KEYWORD_BITS["Eternal"])) != 0


def card_referenced_rows(frame: Frame) -> set[int]:
    """Return all Table.CARDS row indices directly referenced by ACTIONS, OPTIONS, REFS, or CARDS.LINK_ROW."""
    t_cards = int(Table.CARDS)
    cards = frame.table(Table.CARDS)
    acts = frame.table(Table.ACTIONS)
    opts = frame.table(Table.OPTIONS)
    refs = frame.table(Table.REFS)
    used: set[int] = {
        int(cards[i, CardCol.LINK_ROW])
        for i in range(len(cards))
        if int(cards[i, CardCol.LINK_ROW]) >= 0
    }
    for i in range(len(acts)):
        if int(acts[i, ActionCol.SRC_TABLE]) == t_cards:
            used.add(int(acts[i, ActionCol.SRC_ROW]))
    for i in range(len(opts)):
        if int(opts[i, OptionCol.REF_TABLE]) == t_cards:
            used.add(int(opts[i, OptionCol.REF_ROW]))
    for i in range(len(refs)):
        if int(refs[i, RefCol.ENT_TABLE]) == t_cards:
            used.add(int(refs[i, RefCol.ENT_ROW]))
    return used


def _pack_frame(
    orig: Frame,
    gvals: np.ndarray,
    tables: list[np.ndarray],
    *,
    card_map: dict[int, int] | None = None,
    relic_map: dict[int, int] | None = None,
    potion_map: dict[int, int] | None = None,
    trailer_overrides: dict[int, np.ndarray] | None = None,
) -> bytes:
    """Serialize mutated v1 tables + remapped trailers into a schema-valid binary Frame."""
    if orig.elided or orig.hd_rows >= 0:
        raise ValueError("elided or hidden-draw frames unsupported")

    # Rebuild VARS canonical order and owner CSR pointers cleanly.
    t_cards = int(Table.CARDS)
    t_powers = int(Table.POWERS)
    t_relics = int(Table.RELICS)
    t_potions = int(Table.POTIONS)
    t_options = int(Table.OPTIONS)

    vars_arr = tables[int(Table.VARS)]
    if len(vars_arr) > 0:
        order = np.lexsort((
            vars_arr[:, int(VarCol.VAR_ID)],
            vars_arr[:, int(VarCol.TARGET_ROW)],
            vars_arr[:, int(VarCol.OWNER_ROW)],
            vars_arr[:, int(VarCol.OWNER_TABLE)],
        ))
        vars_arr = np.ascontiguousarray(vars_arr[order], dtype="<i4")
    else:
        vars_arr = np.zeros((0, int(N_COLS[Table.VARS])), dtype="<i4")
    tables[int(Table.VARS)] = vars_arr

    owner_specs = (
        (t_cards, tables[t_cards], int(CardCol.VAR_OFF), int(CardCol.VAR_CNT)),
        (t_powers, tables[t_powers], int(PowerCol.VAR_OFF), int(PowerCol.VAR_CNT)),
        (t_relics, tables[t_relics], int(RelicCol.VAR_OFF), int(RelicCol.VAR_CNT)),
        (t_potions, tables[t_potions], int(PotionCol.VAR_OFF), int(PotionCol.VAR_CNT)),
        (t_options, tables[t_options], int(OptionCol.VAR_OFF), int(OptionCol.VAR_CNT)),
    )
    owner_lookup = {tid: (arr, off_c, cnt_c) for tid, arr, off_c, cnt_c in owner_specs}
    for _, arr, off_c, cnt_c in owner_specs:
        if len(arr) > 0:
            arr[:, off_c] = -1
            arr[:, cnt_c] = 0
    n_v = len(vars_arr)
    i = 0
    while i < n_v:
        ot = int(vars_arr[i, int(VarCol.OWNER_TABLE)])
        orow = int(vars_arr[i, int(VarCol.OWNER_ROW)])
        j = i + 1
        while (
            j < n_v
            and int(vars_arr[j, int(VarCol.OWNER_TABLE)]) == ot
            and int(vars_arr[j, int(VarCol.OWNER_ROW)]) == orow
        ):
            j += 1
        spec = owner_lookup.get(ot)
        if spec is not None:
            arr, off_c, cnt_c = spec
            if 0 <= orow < len(arr):
                arr[orow, off_c] = i
                arr[orow, cnt_c] = j - i
        i = j

    # Rebuild OPTIONS -> REFS CSR pointers cleanly so dropping REFS rows never leaves dangling slices.
    opts_arr = tables[t_options]
    refs_arr = tables[int(Table.REFS)]
    if len(opts_arr) > 0:
        opts_arr[:, int(OptionCol.REF_OFF)] = -1
        opts_arr[:, int(OptionCol.REF_CNT)] = 0
    if len(refs_arr) > 0:
        valid_refs = [
            refs_arr[r_i].copy()
            for r_i in range(len(refs_arr))
            if int(refs_arr[r_i, int(RefCol.OWNER_TABLE)]) == t_options
            and 0 <= int(refs_arr[r_i, int(RefCol.OWNER_ROW)]) < len(opts_arr)
        ]
        if valid_refs:
            refs_arr = np.stack(valid_refs, axis=0).astype("<i4", copy=False)
            owner_keys = (
                refs_arr[:, int(RefCol.OWNER_TABLE)].astype(np.int64) * 65536
                + refs_arr[:, int(RefCol.OWNER_ROW)].astype(np.int64)
            )
            ref_order = np.argsort(owner_keys, kind="mergesort")
            refs_arr = np.ascontiguousarray(refs_arr[ref_order], dtype="<i4")
            n_r = len(refs_arr)
            ri = 0
            while ri < n_r:
                orow = int(refs_arr[ri, int(RefCol.OWNER_ROW)])
                rj = ri + 1
                while rj < n_r and int(refs_arr[rj, int(RefCol.OWNER_ROW)]) == orow:
                    rj += 1
                opts_arr[orow, int(OptionCol.REF_OFF)] = ri
                opts_arr[orow, int(OptionCol.REF_CNT)] = rj - ri
                ri = rj
        else:
            refs_arr = np.zeros((0, int(N_COLS[Table.REFS])), dtype="<i4")
    else:
        refs_arr = np.zeros((0, int(N_COLS[Table.REFS])), dtype="<i4")
    tables[int(Table.REFS)] = refs_arr

    # Ensure ACTIONS stays in strictly ascending canonical order.
    acts = tables[int(Table.ACTIONS)]
    if len(acts) > 1:
        sort_cols = [int(c) for c in ACTION_SORT_COLS]
        act_order = np.lexsort(tuple(acts[:, c] for c in reversed(sort_cols)))
        tables[int(Table.ACTIONS)] = np.ascontiguousarray(acts[act_order], dtype="<i4")

    # Pack v1 tables.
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
        dir_arr[tid, 4] = _i32_hash(raw_b)
        v1_bytes.append(raw_b)
        cur_off += len(raw_b)

    new_x0 = cur_off
    orig_hdr = np.array(orig.header, dtype="<i4", copy=True)
    n_tab_total = int(orig_hdr[int(H.N_TABLES)])
    trailer_bytes = bytearray()

    if n_tab_total > N_TABLES:
        old_x0 = DATA_OFFSET + sum(
            int(r) * int(c) * WORD for r, c in zip(orig.rows, N_COLS) if int(r) > 0
        )
        raw_payload = bytes(orig.payload)
        pos = old_x0
        dir_sz = DIR_STRIDE * WORD
        while pos < len(raw_payload):
            tid, nr, nc, _off, _h = struct.unpack_from("<5i", raw_payload, pos)
            data_len = nr * nc * WORD
            new_off = new_x0 + len(trailer_bytes) + dir_sz
            chunk = raw_payload[pos + dir_sz : pos + dir_sz + data_len]
            arr = (
                np.frombuffer(chunk, dtype="<i4").reshape(nr, nc).copy()
                if nr > 0
                else np.zeros((0, nc), dtype="<i4")
            )
            if trailer_overrides is not None and tid in trailer_overrides:
                ov = np.asarray(trailer_overrides[tid], dtype="<i4")
                if ov.ndim != 2 or ov.shape[1] != nc:
                    raise ValueError(f"trailer_overrides[{tid}] shape {ov.shape} != (*, {nc})")
                arr = np.ascontiguousarray(ov, dtype="<i4")
            elif tid == STRUCT_REF_TABLE and nc == STRUCT_REF_N_COLS and nr > 0 and (card_map is not None or relic_map is not None or potion_map is not None):
                kept = []
                for r_i in range(nr):
                    row = arr[r_i].copy()
                    ot = int(row[StructRefCol.OWNER_TABLE])
                    orow = int(row[StructRefCol.OWNER_ROW])
                    if ot == t_cards and card_map is not None:
                        if orow not in card_map:
                            continue
                        row[StructRefCol.OWNER_ROW] = card_map[orow]
                    elif ot == t_relics and relic_map is not None:
                        if orow not in relic_map:
                            continue
                        row[StructRefCol.OWNER_ROW] = relic_map[orow]
                    elif ot == t_potions and potion_map is not None:
                        if orow not in potion_map:
                            continue
                        row[StructRefCol.OWNER_ROW] = potion_map[orow]
                    kept.append(row)
                if kept:
                    arr = np.stack(kept, axis=0).astype("<i4", copy=False)
                    ord_sr = np.lexsort((
                        arr[:, int(StructRefCol.ENCHANT_ID)],
                        arr[:, int(StructRefCol.UPGRADE_LEVEL)],
                        arr[:, int(StructRefCol.VOCAB_ID)],
                        arr[:, int(StructRefCol.ROLE)],
                        arr[:, int(StructRefCol.OWNER_ROW)],
                        arr[:, int(StructRefCol.OWNER_TABLE)],
                    ))
                    arr = np.ascontiguousarray(arr[ord_sr], dtype="<i4")
                else:
                    arr = np.zeros((0, nc), dtype="<i4")
            elif tid == PUB_CARD_ROW_EXTRA_TABLE and nc == PUB_CARD_ROW_EXTRA_N_COLS and nr > 0 and card_map is not None:
                kept = []
                for r_i in range(nr):
                    orow = int(arr[r_i, PubCardRowExtraCol.OWNER_CARD_ROW])
                    if orow in card_map:
                        row = arr[r_i].copy()
                        row[PubCardRowExtraCol.OWNER_CARD_ROW] = card_map[orow]
                        kept.append(row)
                if kept:
                    arr_tmp = np.stack(kept, axis=0).astype("<i4", copy=False)
                    ord_pce = np.lexsort((
                        arr_tmp[:, int(PubCardRowExtraCol.MAD_SCIENCE_RIDER)],
                        arr_tmp[:, int(PubCardRowExtraCol.MAD_SCIENCE_CARD_TYPE)],
                        arr_tmp[:, int(PubCardRowExtraCol.OWNER_CARD_ROW)],
                    ))
                    arr_tmp = np.ascontiguousarray(arr_tmp[ord_pce], dtype="<i4")
                    # Reconcile per-owner VARIANT_COUNT / RETURNS_NEXT_TURN_COUNT with post-edit CARDS.COUNT.
                    cards_now = tables[t_cards]
                    synced: list[np.ndarray] = []
                    p_i = 0
                    n_pce = len(arr_tmp)
                    while p_i < n_pce:
                        owner_c = int(arr_tmp[p_i, PubCardRowExtraCol.OWNER_CARD_ROW])
                        p_j = p_i + 1
                        while p_j < n_pce and int(arr_tmp[p_j, PubCardRowExtraCol.OWNER_CARD_ROW]) == owner_c:
                            p_j += 1
                        target_cnt = int(cards_now[owner_c, CardCol.COUNT]) if 0 <= owner_c < len(cards_now) else 0
                        grp = [arr_tmp[k].copy() for k in range(p_i, p_j)]
                        ms_idxs = [
                            k for k, gr in enumerate(grp)
                            if (int(gr[PubCardRowExtraCol.FLAGS]) & int(PubCardRowExtraFlag.IS_MAD_SCIENCE)) != 0
                        ]
                        if ms_idxs:
                            excess = sum(int(grp[k][PubCardRowExtraCol.VARIANT_COUNT]) for k in ms_idxs) - target_cnt
                            for k in reversed(ms_idxs):
                                if excess <= 0:
                                    break
                                cur_vc = int(grp[k][PubCardRowExtraCol.VARIANT_COUNT])
                                dec = min(cur_vc, excess)
                                grp[k][PubCardRowExtraCol.VARIANT_COUNT] = cur_vc - dec
                                excess -= dec
                        for gr in grp:
                            fl = int(gr[PubCardRowExtraCol.FLAGS])
                            if (fl & int(PubCardRowExtraFlag.IS_MAD_SCIENCE)) != 0:
                                if int(gr[PubCardRowExtraCol.VARIANT_COUNT]) < 1:
                                    continue
                            if (fl & int(PubCardRowExtraFlag.HAS_RETURNS_NEXT_TURN)) != 0:
                                rnt = min(int(gr[PubCardRowExtraCol.RETURNS_NEXT_TURN_COUNT]), target_cnt)
                                if rnt < 1:
                                    continue
                                gr[PubCardRowExtraCol.RETURNS_NEXT_TURN_COUNT] = rnt
                            synced.append(gr)
                        p_i = p_j
                    arr = (
                        np.stack(synced, axis=0).astype("<i4", copy=False)
                        if synced
                        else np.zeros((0, nc), dtype="<i4")
                    )
                else:
                    arr = np.zeros((0, nc), dtype="<i4")
            elif tid == CARD_X_CALC_TABLE and nc == CARD_X_CALC_N_COLS and nr > 0 and card_map is not None:
                kept = []
                for r_i in range(nr):
                    orow = int(arr[r_i, CardXCalcCol.OWNER_CARD_ROW])
                    if orow in card_map:
                        row = arr[r_i].copy()
                        row[CardXCalcCol.OWNER_CARD_ROW] = card_map[orow]
                        kept.append(row)
                if kept:
                    arr = np.stack(kept, axis=0).astype("<i4", copy=False)
                    arr = np.ascontiguousarray(arr[np.argsort(arr[:, int(CardXCalcCol.OWNER_CARD_ROW)])], dtype="<i4")
                else:
                    arr = np.zeros((0, nc), dtype="<i4")
            elif tid == POT_CALC_TABLE and nc == POT_CALC_N_COLS and nr > 0 and potion_map is not None:
                kept = []
                for r_i in range(nr):
                    orow = int(arr[r_i, PotCalcCol.OWNER_POTION_ROW])
                    if orow in potion_map:
                        row = arr[r_i].copy()
                        row[PotCalcCol.OWNER_POTION_ROW] = potion_map[orow]
                        kept.append(row)
                if kept:
                    arr = np.stack(kept, axis=0).astype("<i4", copy=False)
                    arr = np.ascontiguousarray(arr[np.argsort(arr[:, int(PotCalcCol.OWNER_POTION_ROW)])], dtype="<i4")
                else:
                    arr = np.zeros((0, nc), dtype="<i4")
            elif tid == PUB_CARD_META_TABLE and nc == PUB_CARD_META_N_COLS and nr > 0 and relic_map is not None:
                kept = []
                for r_i in range(nr):
                    row = arr[r_i].copy()
                    ot = int(row[PubCardMetaCol.OWNER_TABLE])
                    orow = int(row[PubCardMetaCol.OWNER_ROW])
                    if ot == t_relics:
                        if orow not in relic_map:
                            continue
                        row[PubCardMetaCol.OWNER_ROW] = relic_map[orow]
                    kept.append(row)
                if kept:
                    arr = np.stack(kept, axis=0).astype("<i4", copy=False)
                    ord_pcm = np.lexsort((
                        arr[:, int(PubCardMetaCol.ROLE)],
                        arr[:, int(PubCardMetaCol.OWNER_ROW)],
                        arr[:, int(PubCardMetaCol.OWNER_TABLE)],
                    ))
                    arr = np.ascontiguousarray(arr[ord_pcm], dtype="<i4")
                else:
                    arr = np.zeros((0, nc), dtype="<i4")
            elif tid == PUB_CARD_META_TABLE and nc == PUB_CARD_META_N_COLS:
                pass  # Unaffected when relic rows did not change.

            raw_t = np.ascontiguousarray(arr, dtype="<i4").tobytes()
            trailer_bytes.extend(struct.pack("<5i", tid, arr.shape[0], nc, new_off, _i32_hash(raw_t)))
            trailer_bytes.extend(raw_t)
            pos += dir_sz + data_len

    total_bytes = DATA_OFFSET + sum(len(b) for b in v1_bytes) + len(trailer_bytes)
    orig_hdr[int(H.FRAME_BYTES)] = total_bytes
    orig_hdr[int(H.N_ACTIONS)] = int(tables[int(Table.ACTIONS)].shape[0])

    out = bytearray()
    out.extend(orig_hdr.tobytes())
    out.extend(np.ascontiguousarray(gvals, dtype="<i4").tobytes())
    out.extend(dir_arr.tobytes())
    for b in v1_bytes:
        out.extend(b)
    out.extend(trailer_bytes)
    raw = bytes(out)
    parsed_out = parse_frame(raw, verify_hashes=True)
    check_frame(parsed_out)
    assert_no_phantom_entities(parsed_out)
    return raw


def _rewrite_cards_and_vars(
    orig: Frame,
    card_entries: list[tuple[int | None, np.ndarray, list[np.ndarray]]],
    deck_count_delta: int,
) -> bytes:
    """Rebuild CARDS, VARS, and all card-row references with canonical Zone.DECK sorting."""
    t_cards = int(Table.CARDS)
    tables = [orig.table(t).copy() for t in range(N_TABLES)]
    gvals = np.array(orig.gvals, dtype="<i4", copy=True)

    # Separate Zone.DECK (seat 0, pos == -1) while preserving Schema 5.2 ascending (ZONE, SEAT) order:
    # zones 1..5 (HAND..PLAY) BEFORE Zone.DECK (6, seat 0), and Zone.DECK (seat > 0) / zones 7..9 AFTER.
    deck_by_key: dict[tuple[int, ...], tuple[int | None, np.ndarray, list[np.ndarray]]] = {}
    before_deck_entries: list[tuple[int | None, np.ndarray, list[np.ndarray]]] = []
    after_deck_entries: list[tuple[int | None, np.ndarray, list[np.ndarray]]] = []
    merged_map_extra: dict[int, tuple[int, ...]] = {}

    for old_idx, row, vrows in card_entries:
        if int(row[CardCol.COUNT]) <= 0:
            continue
        z_val = int(row[CardCol.ZONE])
        s_val = int(row[CardCol.SEAT])
        if z_val == int(Zone.DECK) and s_val == 0 and int(row[CardCol.POS]) == -1:
            v_arr = np.stack(vrows, axis=0) if vrows else None
            ckey = card_content_key(row, v_arr)
            if ckey in deck_by_key:
                prev_old, prev_row, prev_vrows = deck_by_key[ckey]
                prev_row[CardCol.COUNT] = int(prev_row[CardCol.COUNT]) + int(row[CardCol.COUNT])
                if old_idx is not None:
                    merged_map_extra[old_idx] = ckey
            else:
                deck_by_key[ckey] = (old_idx, row.copy(), [v.copy() for v in vrows])
        elif z_val < int(Zone.DECK):
            before_deck_entries.append((old_idx, row.copy(), [v.copy() for v in vrows]))
        else:
            after_deck_entries.append((old_idx, row.copy(), [v.copy() for v in vrows]))

    sorted_deck = sorted(deck_by_key.items(), key=lambda kv: kv[0])
    final_entries: list[tuple[int | None, np.ndarray, list[np.ndarray]]] = list(before_deck_entries)
    ckey_to_new_idx: dict[tuple[int, ...], int] = {}
    for ckey, entry in sorted_deck:
        ckey_to_new_idx[ckey] = len(final_entries)
        final_entries.append(entry)
    final_entries.extend(after_deck_entries)

    card_map: dict[int, int] = {}
    for new_i, (old_i, _, _) in enumerate(final_entries):
        if old_i is not None:
            card_map[old_i] = new_i
    for old_i, ckey in merged_map_extra.items():
        card_map[old_i] = ckey_to_new_idx[ckey]

    if final_entries:
        new_cards = np.stack([r for _, r, _ in final_entries], axis=0).astype("<i4", copy=False)
    else:
        new_cards = np.zeros((0, int(N_COLS[Table.CARDS])), dtype="<i4")

    # Remap LINK_ROW inside CARDS.
    for new_i in range(len(new_cards)):
        lr = int(new_cards[new_i, CardCol.LINK_ROW])
        if lr >= 0:
            if lr not in card_map:
                raise ValueError("broken LINK_ROW after card edit")
            new_cards[new_i, CardCol.LINK_ROW] = card_map[lr]

    # Rebuild VARS: keep non-CARDS vars untouched + emit updated CARDS vars with new OWNER_ROW.
    old_vars = tables[int(Table.VARS)]
    new_var_rows: list[np.ndarray] = [
        old_vars[i].copy() for i in range(len(old_vars)) if int(old_vars[i, VarCol.OWNER_TABLE]) != t_cards
    ]
    for new_i, (_, _, vrows) in enumerate(final_entries):
        for vr in vrows:
            r = vr.copy()
            r[VarCol.OWNER_TABLE] = t_cards
            r[VarCol.OWNER_ROW] = new_i
            new_var_rows.append(r)
    tables[int(Table.VARS)] = (
        np.stack(new_var_rows, axis=0).astype("<i4", copy=False)
        if new_var_rows
        else np.zeros((0, int(N_COLS[Table.VARS])), dtype="<i4")
    )
    tables[t_cards] = new_cards

    # Remap ACTIONS, OPTIONS, REFS pointers into Table.CARDS.
    acts = tables[int(Table.ACTIONS)]
    for i in range(len(acts)):
        if int(acts[i, ActionCol.SRC_TABLE]) == t_cards:
            sr = int(acts[i, ActionCol.SRC_ROW])
            if sr not in card_map:
                raise ValueError("action references removed card row")
            acts[i, ActionCol.SRC_ROW] = card_map[sr]

    opts = tables[int(Table.OPTIONS)]
    for i in range(len(opts)):
        if int(opts[i, OptionCol.REF_TABLE]) == t_cards:
            rr = int(opts[i, OptionCol.REF_ROW])
            if rr not in card_map:
                raise ValueError("option references removed card row")
            opts[i, OptionCol.REF_ROW] = card_map[rr]

    refs = tables[int(Table.REFS)]
    for i in range(len(refs)):
        if int(refs[i, RefCol.ENT_TABLE]) == t_cards:
            er = int(refs[i, RefCol.ENT_ROW])
            if er not in card_map:
                raise ValueError("ref references removed card row")
            refs[i, RefCol.ENT_ROW] = card_map[er]

    seats = tables[int(Table.SEATS)]
    if len(seats) > 0:
        new_dc = int(seats[0, SeatCol.DECK_COUNT]) + int(deck_count_delta)
        if not (0 <= new_dc < 1024):
            raise ValueError(f"invalid resulting deck count {new_dc}")
        seats[0, SeatCol.DECK_COUNT] = new_dc

    return _pack_frame(orig, gvals, tables, card_map=card_map)


def _extract_card_entries(frame: Frame) -> list[tuple[int | None, np.ndarray, list[np.ndarray]]]:
    cards = frame.table(Table.CARDS)
    vars_t = frame.table(Table.VARS)
    entries: list[tuple[int | None, np.ndarray, list[np.ndarray]]] = []
    for i in range(len(cards)):
        r = cards[i].copy()
        vo = int(r[CardCol.VAR_OFF])
        vc = int(r[CardCol.VAR_CNT])
        vrows = [vars_t[vo + k].copy() for k in range(vc)] if (vc > 0 and vo >= 0) else []
        entries.append((i, r, vrows))
    return entries


def add_deck_cards(
    raw_bytes: bytes,
    vocab: Any,
    catalog_cards: dict[str, list[dict[str, Any]]],
    additions: list[tuple[str, int, int]],
) -> bytes:
    """Add ``(card_name, upgrade_level, count)`` entries to Zone.DECK (seat 0)."""
    frame = parse_frame(raw_bytes, verify_hashes=True)
    allow_x = int(frame.gvals[G.IN_COMBAT]) == 0
    entries = _extract_card_entries(frame)
    total_added = 0
    for card_name, upgrade, count in additions:
        if count <= 0:
            continue
        cid, info = _lookup_card_level(catalog_cards, vocab, card_name, upgrade, allow_x_cost=allow_x)
        row, vrows = _build_card_row_and_vars(
            vocab, cid, info, zone=int(Zone.DECK), pos=-1, count=count, upgrade=upgrade
        )
        entries.append((None, row, vrows))
        total_added += count
    if total_added == 0:
        return raw_bytes
    return _rewrite_cards_and_vars(frame, entries, deck_count_delta=total_added)


def replace_deck_cards(
    raw_bytes: bytes,
    vocab: Any,
    catalog_cards: dict[str, list[dict[str, Any]]],
    remove_row_idx: int,
    add_card_name: str,
    *,
    count: int = 1,
    add_upgrade: int = 0,
    allow_eternal: bool = False,
) -> bytes:
    """Replace ``count`` copies of an existing plain Zone.DECK row with ``add_card_name`` (same deck size)."""
    frame = parse_frame(raw_bytes, verify_hashes=True)
    cards = frame.table(Table.CARDS)
    if not (0 <= remove_row_idx < len(cards)):
        raise ValueError("remove_row_idx out of range")
    target = cards[remove_row_idx]
    if (
        int(target[CardCol.ZONE]) != int(Zone.DECK)
        or int(target[CardCol.SEAT]) != 0
        or int(target[CardCol.POS]) != -1
        or (not allow_eternal and is_eternal_card_row(target))
        or _card_has_unsafe_metadata(frame, remove_row_idx)
        or int(target[CardCol.COUNT]) < count
        or count <= 0
    ):
        raise ValueError("unsupported deck replacement row")
    if int(target[CardCol.COUNT]) == count and remove_row_idx in card_referenced_rows(frame):
        raise ValueError("cannot replace sole copy of deck card referenced by active frame pointer")

    allow_x = int(frame.gvals[G.IN_COMBAT]) == 0
    cid, info = _lookup_card_level(catalog_cards, vocab, add_card_name, add_upgrade, allow_x_cost=allow_x)
    entries = _extract_card_entries(frame)
    old_i, row, vrows = entries[remove_row_idx]
    rem = int(row[CardCol.COUNT]) - count
    if rem > 0:
        row[CardCol.COUNT] = rem
    else:
        row[CardCol.COUNT] = 0
    add_row, add_vrows = _build_card_row_and_vars(
        vocab, cid, info, zone=int(Zone.DECK), pos=-1, count=count, upgrade=add_upgrade
    )
    entries.append((None, add_row, add_vrows))
    return _rewrite_cards_and_vars(frame, entries, deck_count_delta=0)


def replace_basic_deck_cards(
    raw_bytes: bytes,
    vocab: Any,
    catalog_cards: dict[str, list[dict[str, Any]]],
    add_card_name: str,
    *,
    count: int = 1,
    add_upgrade: int = 0,
    prefer_prefix: tuple[str, ...] = ("STRIKE", "DEFEND"),
    exclude_card_names: set[str] | frozenset[str] = frozenset(),
) -> bytes | None:
    """Replace ``count`` plain level-0 basic Strike/Defend copies in Zone.DECK (even across Strike+Defend rows) keeping deck size fixed."""
    if count <= 0:
        return raw_bytes
    frame = parse_frame(raw_bytes, verify_hashes=True)
    cards = frame.table(Table.CARDS)
    referenced_deck_rows = card_referenced_rows(frame)

    cand_rows: list[tuple[int, int]] = []  # (row_idx, removable_copies)
    for pref in prefer_prefix:
        for r_i in range(len(cards)):
            if any(x[0] == r_i for x in cand_rows):
                continue
            c = cards[r_i]
            if (
                int(c[CardCol.ZONE]) != int(Zone.DECK)
                or int(c[CardCol.SEAT]) != 0
                or int(c[CardCol.POS]) != -1
                or int(c[CardCol.UPGRADE_LEVEL]) != 0
                or is_eternal_card_row(c)
                or _card_has_unsafe_metadata(frame, r_i)
            ):
                continue
            nm = vocab.name("card", int(c[CardCol.CARD_ID]))
            if nm in exclude_card_names or not nm.startswith(pref):
                continue
            cur_cnt = int(c[CardCol.COUNT])
            # Keep at least 1 copy if an active action/option/ref/choice link points to this row
            keep_min = 1 if r_i in referenced_deck_rows else 0
            avail = cur_cnt - keep_min
            if avail > 0:
                cand_rows.append((r_i, avail))

    if sum(av for _, av in cand_rows) < count:
        return None

    allow_x = int(frame.gvals[G.IN_COMBAT]) == 0
    cid, info = _lookup_card_level(catalog_cards, vocab, add_card_name, add_upgrade, allow_x_cost=allow_x)
    entries = _extract_card_entries(frame)
    need = int(count)
    for r_i, avail in cand_rows:
        if need <= 0:
            break
        take = min(need, avail)
        old_i, row, vrows = entries[r_i]
        row[CardCol.COUNT] = int(row[CardCol.COUNT]) - take
        entries[r_i] = (old_i, row, vrows)
        need -= take

    add_row, add_vrows = _build_card_row_and_vars(
        vocab, cid, info, zone=int(Zone.DECK), pos=-1, count=count, upgrade=add_upgrade
    )
    entries.append((None, add_row, add_vrows))
    return _rewrite_cards_and_vars(frame, entries, deck_count_delta=0)


def upgrade_card_row(
    raw_bytes: bytes,
    vocab: Any,
    catalog_cards: dict[str, list[dict[str, Any]]],
    card_row_idx: int,
    *,
    copies: int | None = None,
) -> bytes:
    """Upgrade a plain level-0 deck or offer card to level 1, synchronizing cost, keywords, and vars."""
    frame = parse_frame(raw_bytes, verify_hashes=True)
    cards = frame.table(Table.CARDS)
    if not (0 <= card_row_idx < len(cards)):
        raise ValueError("card_row_idx out of range")
    if _card_has_unsafe_metadata(frame, card_row_idx):
        raise ValueError("card carries enchantment, affliction, link, or per-instance metadata")
    target = cards[card_row_idx]
    zone = int(target[CardCol.ZONE])
    if zone not in (int(Zone.DECK), int(Zone.OFFER)) or int(target[CardCol.SEAT]) != 0:
        raise ValueError("upgrade only supported on seat-0 DECK or OFFER card")
    cur_level = int(target[CardCol.UPGRADE_LEVEL])
    if cur_level != 0:
        raise ValueError(f"card already at upgrade level {cur_level}")
    cid_val = int(target[CardCol.CARD_ID])
    card_name = vocab.name("card", cid_val)
    allow_x = (int(frame.gvals[G.IN_COMBAT]) == 0)
    # Verify both level 0 and level 1 exist cleanly in catalog and printed vars match current row.
    _, info0 = _lookup_card_level(catalog_cards, vocab, card_name, 0, allow_x_cost=allow_x)
    cid1, info1 = _lookup_card_level(catalog_cards, vocab, card_name, 1, allow_x_cost=allow_x)
    if int(info0.get("max_upgrade_level", 0)) < 1:
        raise ValueError(f"card {card_name} is not upgradable")

    entries = _extract_card_entries(frame)
    old_i, row, old_vrows = entries[card_row_idx]
    old_aux = int(row[CardCol.AUX])
    # Verify current card's printed vars/cost are standard (not dynamically modified).
    expected_row0, expected_vrows0 = _build_card_row_and_vars(
        vocab, cid1, info0, zone=zone, pos=int(row[CardCol.POS]), count=int(row[CardCol.COUNT]), upgrade=0, aux=old_aux
    )
    if (
        int(row[CardCol.ENERGY_COST]) != int(expected_row0[CardCol.ENERGY_COST])
        or int(row[CardCol.COST_FLAGS]) != int(expected_row0[CardCol.COST_FLAGS])
        or int(row[CardCol.STAR_COST]) != int(expected_row0[CardCol.STAR_COST])
        or int(row[CardCol.KEYWORD_BITS]) != int(expected_row0[CardCol.KEYWORD_BITS])
        or len(old_vrows) != len(expected_vrows0)
    ):
        raise ValueError(f"card {card_name} has non-standard runtime cost/keywords/vars; refusing upgrade")
    for ov, ev in zip(old_vrows, expected_vrows0):
        if (
            int(ov[VarCol.VAR_ID]) != int(ev[VarCol.VAR_ID])
            or int(ov[VarCol.BASE]) != int(ev[VarCol.BASE])
            or int(ov[VarCol.SHOWN]) != int(ev[VarCol.SHOWN])
        ):
            raise ValueError(f"card {card_name} carries dynamic var values; refusing upgrade")

    cnt = int(row[CardCol.COUNT])
    n_upg = cnt if (copies is None or zone == int(Zone.OFFER)) else min(cnt, max(1, int(copies)))
    upg_row, upg_vrows = _build_card_row_and_vars(
        vocab, cid1, info1, zone=zone, pos=int(row[CardCol.POS]), count=n_upg, upgrade=1, aux=old_aux
    )
    if zone == int(Zone.OFFER) or n_upg == cnt:
        entries[card_row_idx] = (old_i, upg_row, upg_vrows)
    else:
        row[CardCol.COUNT] = cnt - n_upg
        entries.append((None, upg_row, upg_vrows))
    return _rewrite_cards_and_vars(frame, entries, deck_count_delta=0)


def swap_offer_card(
    raw_bytes: bytes,
    vocab: Any,
    catalog_cards: dict[str, list[dict[str, Any]]],
    offer_card_row_idx: int,
    new_card_name: str,
    *,
    new_upgrade: int = 0,
) -> bytes:
    """Replace one Zone.OFFER card with another catalog card (for competitor-option experiments)."""
    frame = parse_frame(raw_bytes, verify_hashes=True)
    cards = frame.table(Table.CARDS)
    if not (0 <= offer_card_row_idx < len(cards)):
        raise ValueError("offer_card_row_idx out of range")
    if _card_has_unsafe_metadata(frame, offer_card_row_idx):
        raise ValueError("offer card carries unsafe metadata")
    target = cards[offer_card_row_idx]
    if int(target[CardCol.ZONE]) != int(Zone.OFFER) or int(target[CardCol.SEAT]) != 0:
        raise ValueError("target row is not a seat-0 OFFER card")
    cid, info = _lookup_card_level(catalog_cards, vocab, new_card_name, new_upgrade)
    new_row, new_vrows = _build_card_row_and_vars(
        vocab,
        cid,
        info,
        zone=int(Zone.OFFER),
        pos=int(target[CardCol.POS]),
        count=1,
        upgrade=new_upgrade,
        aux=int(target[CardCol.AUX]),
    )
    entries = _extract_card_entries(frame)
    entries[offer_card_row_idx] = (offer_card_row_idx, new_row, new_vrows)
    return _rewrite_cards_and_vars(frame, entries, deck_count_delta=0)


def mutate_max_energy(raw_bytes: bytes, new_max_energy: int) -> bytes:
    """Set SeatCol.MAX_ENERGY on seat 0 and validate frame."""
    frame = parse_frame(raw_bytes, verify_hashes=True)
    if not (1 <= int(new_max_energy) <= 10):
        raise ValueError("max_energy out of supported range [1, 10]")
    tables = [frame.table(t).copy() for t in range(N_TABLES)]
    gvals = np.array(frame.gvals, dtype="<i4", copy=True)
    tables[int(Table.SEATS)][0, SeatCol.MAX_ENERGY] = int(new_max_energy)
    return _pack_frame(frame, gvals, tables)


def mutate_boss_encounter(raw_bytes: bytes, vocab: Any, boss_name: str, *, second: bool = False) -> bytes:
    """Set G.BOSS_ENCOUNTER (or G.SECOND_BOSS_ENCOUNTER) to a valid encounter vocab ID."""
    frame = parse_frame(raw_bytes, verify_hashes=True)
    eid = vocab.id("encounter", boss_name)
    if eid <= 1:
        raise ValueError(f"unknown boss encounter {boss_name}")
    tables = [frame.table(t).copy() for t in range(N_TABLES)]
    gvals = np.array(frame.gvals, dtype="<i4", copy=True)
    slot = int(G.SECOND_BOSS_ENCOUNTER if second else G.BOSS_ENCOUNTER)
    gvals[slot] = int(eid)
    return _pack_frame(frame, gvals, tables)


def mutate_relic_counter(raw_bytes: bytes, relic_row_idx: int, new_counter: int) -> bytes:
    """Mutate RelicCol.COUNTER on an owned seat-0 relic row."""
    frame = parse_frame(raw_bytes, verify_hashes=True)
    relics = frame.table(Table.RELICS)
    if not (0 <= relic_row_idx < len(relics)):
        raise ValueError("relic_row_idx out of range")
    if int(relics[relic_row_idx, RelicCol.ZONE]) != int(ItemZone.OWNED) or int(relics[relic_row_idx, RelicCol.SEAT]) != 0:
        raise ValueError("relic is not owned by seat 0")
    tables = [frame.table(t).copy() for t in range(N_TABLES)]
    gvals = np.array(frame.gvals, dtype="<i4", copy=True)
    tables[int(Table.RELICS)][relic_row_idx, RelicCol.COUNTER] = int(new_counter)
    return _pack_frame(frame, gvals, tables)


def swap_potion_slots(raw_bytes: bytes, row_a: int, row_b: int) -> bytes:
    """Swap PotionCol.SLOT between two owned seat-0 potions to test slot-order sensitivity."""
    frame = parse_frame(raw_bytes, verify_hashes=True)
    pots = frame.table(Table.POTIONS)
    if not (0 <= row_a < len(pots) and 0 <= row_b < len(pots)) or row_a == row_b:
        raise ValueError("invalid potion row indices")
    for r in (row_a, row_b):
        if int(pots[r, PotionCol.ZONE]) != int(ItemZone.OWNED) or int(pots[r, PotionCol.SEAT]) != 0:
            raise ValueError("potion row not owned by seat 0")
    tables = [frame.table(t).copy() for t in range(N_TABLES)]
    gvals = np.array(frame.gvals, dtype="<i4", copy=True)
    p = tables[int(Table.POTIONS)]
    sa, sb = int(p[row_a, PotionCol.SLOT]), int(p[row_b, PotionCol.SLOT])
    p[row_a, PotionCol.SLOT] = sb
    p[row_b, PotionCol.SLOT] = sa
    return _pack_frame(frame, gvals, tables)


def mutate_seat_hp(raw_bytes: bytes, new_hp: int) -> bytes:
    """Set SeatCol.HP on seat 0 (clamped to [1, max_hp]) with full validation."""
    frame = parse_frame(raw_bytes, verify_hashes=True)
    tables = [frame.table(t).copy() for t in range(N_TABLES)]
    gvals = np.array(frame.gvals, dtype="<i4", copy=True)
    seats = tables[int(Table.SEATS)]
    if len(seats) == 0:
        raise ValueError("frame has no seats")
    max_hp = max(1, int(seats[0, SeatCol.MAX_HP]))
    seats[0, SeatCol.HP] = max(1, min(max_hp, int(new_hp)))
    return _pack_frame(frame, gvals, tables)


def mutate_seat_gold(raw_bytes: bytes, new_gold: int) -> bytes:
    """Set SeatCol.GOLD on seat 0 (non-shop frames; for SHOP use rebuild_shop_legality)."""
    frame = parse_frame(raw_bytes, verify_hashes=True)
    tables = [frame.table(t).copy() for t in range(N_TABLES)]
    gvals = np.array(frame.gvals, dtype="<i4", copy=True)
    seats = tables[int(Table.SEATS)]
    if len(seats) == 0:
        raise ValueError("frame has no seats")
    seats[0, SeatCol.GOLD] = max(0, int(new_gold))
    return _pack_frame(frame, gvals, tables)


def remove_deck_cards(
    raw_bytes: bytes,
    remove_row_idx: int,
    *,
    count: int = 1,
    allow_eternal: bool = False,
) -> bytes:
    """Cleanly decrement COUNT or delete a Zone.DECK card row (zero phantom ZONE=0 rows)."""
    frame = parse_frame(raw_bytes, verify_hashes=True)
    cards = frame.table(Table.CARDS)
    if not (0 <= remove_row_idx < len(cards)):
        raise ValueError("remove_row_idx out of range")
    target = cards[remove_row_idx]
    if (
        int(target[CardCol.ZONE]) != int(Zone.DECK)
        or int(target[CardCol.SEAT]) != 0
        or int(target[CardCol.POS]) != -1
        or count <= 0
        or int(target[CardCol.COUNT]) < count
    ):
        raise ValueError("unsupported deck card removal row")
    if not allow_eternal and is_eternal_card_row(target):
        raise ValueError("cannot remove Eternal card from deck")
    cur_cnt = int(target[CardCol.COUNT])
    if cur_cnt == count:
        # Check if any ACTION / OPTION / REFS / LINK_ROW points directly at this deck row
        if remove_row_idx in card_referenced_rows(frame):
            raise ValueError("cannot remove deck card referenced by an active action, option, ref, or link")
    entries = _extract_card_entries(frame)
    old_i, row, vrows = entries[remove_row_idx]
    row[CardCol.COUNT] = cur_cnt - int(count)
    entries[remove_row_idx] = (old_i, row, vrows)
    # Keep deduplicated Zone.CHOICE multiset count synced if linked to a multi-copy Zone.DECK row
    if cur_cnt > count:
        for idx_e, (c_old, c_row, c_vrows) in enumerate(entries):
            if (
                int(c_row[CardCol.ZONE]) == int(Zone.CHOICE)
                and int(c_row[CardCol.POS]) == -1
                and int(c_row[CardCol.LINK_ROW]) == remove_row_idx
                and int(c_row[CardCol.COUNT]) > int(count)
            ):
                new_ch_cnt = int(c_row[CardCol.COUNT]) - int(count)
                if new_ch_cnt >= max(1, int(c_row[CardCol.SEL_COUNT])):
                    c_row[CardCol.COUNT] = new_ch_cnt
                    entries[idx_e] = (c_old, c_row, c_vrows)
    return _rewrite_cards_and_vars(frame, entries, deck_count_delta=-int(count))


def remove_deck_card_by_id(
    raw_bytes: bytes,
    target_card_id: int,
    *,
    count: int = 1,
    upgrade_level: int | None = None,
    enchant_id: int | None = None,
) -> bytes | None:
    """Remove ``count`` copies of the matching owned Zone.DECK card cleanly."""
    frame = parse_frame(raw_bytes, verify_hashes=True)
    cards = frame.table(Table.CARDS)
    for i in range(len(cards)):
        if (
            int(cards[i, CardCol.ZONE]) == int(Zone.DECK)
            and int(cards[i, CardCol.SEAT]) == 0
            and int(cards[i, CardCol.POS]) == -1
            and int(cards[i, CardCol.CARD_ID]) == int(target_card_id)
            and int(cards[i, CardCol.COUNT]) >= count
        ):
            if upgrade_level is not None and int(cards[i, CardCol.UPGRADE_LEVEL]) != int(upgrade_level):
                continue
            if enchant_id is not None and int(cards[i, CardCol.ENCHANT_ID]) != int(enchant_id):
                continue
            try:
                return remove_deck_cards(raw_bytes, i, count=count)
            except ValueError:
                continue
    return None


def remove_relic_row(raw_bytes: bytes, relic_row_idx: int) -> bytes:
    """Cleanly delete an owned seat-0 relic row and remap all VARS/REFS/trailers (zero phantom rows)."""
    frame = parse_frame(raw_bytes, verify_hashes=True)
    t_relics = int(Table.RELICS)
    relics = frame.table(Table.RELICS)
    if not (0 <= relic_row_idx < len(relics)):
        raise ValueError("relic_row_idx out of range")
    if int(relics[relic_row_idx, RelicCol.ZONE]) != int(ItemZone.OWNED) or int(relics[relic_row_idx, RelicCol.SEAT]) != 0:
        raise ValueError("relic row is not owned by seat 0")

    tables = [frame.table(t).copy() for t in range(N_TABLES)]
    gvals = np.array(frame.gvals, dtype="<i4", copy=True)

    kept_rows: list[np.ndarray] = []
    relic_map: dict[int, int] = {}
    owned_pos = 0
    for old_i in range(len(relics)):
        if old_i == relic_row_idx:
            continue
        r = relics[old_i].copy()
        if int(r[RelicCol.ZONE]) == int(ItemZone.OWNED) and int(r[RelicCol.SEAT]) == 0:
            r[RelicCol.POS] = owned_pos
            owned_pos += 1
        relic_map[old_i] = len(kept_rows)
        kept_rows.append(r)

    tables[t_relics] = (
        np.stack(kept_rows, axis=0).astype("<i4", copy=False)
        if kept_rows
        else np.zeros((0, int(N_COLS[Table.RELICS])), dtype="<i4")
    )

    # Remap VARS owned by RELICS (drop deleted relic's vars).
    old_vars = tables[int(Table.VARS)]
    if len(old_vars) > 0:
        new_vars = []
        for i in range(len(old_vars)):
            v = old_vars[i].copy()
            if int(v[VarCol.OWNER_TABLE]) == t_relics:
                orow = int(v[VarCol.OWNER_ROW])
                if orow not in relic_map:
                    continue
                v[VarCol.OWNER_ROW] = relic_map[orow]
            new_vars.append(v)
        tables[int(Table.VARS)] = (
            np.stack(new_vars, axis=0).astype("<i4", copy=False)
            if new_vars
            else np.zeros((0, int(N_COLS[Table.VARS])), dtype="<i4")
        )

    # Remap ACTIONS / OPTIONS / REFS referencing RELICS.
    acts = tables[int(Table.ACTIONS)]
    if len(acts) > 0:
        kept_acts = []
        for i in range(len(acts)):
            a = acts[i].copy()
            if int(a[ActionCol.SRC_TABLE]) == t_relics:
                sr = int(a[ActionCol.SRC_ROW])
                if sr not in relic_map:
                    raise ValueError("cannot remove relic referenced by an active action")
                a[ActionCol.SRC_ROW] = relic_map[sr]
            kept_acts.append(a)
        tables[int(Table.ACTIONS)] = np.stack(kept_acts, axis=0).astype("<i4", copy=False)

    opts = tables[int(Table.OPTIONS)]
    for i in range(len(opts)):
        if int(opts[i, OptionCol.REF_TABLE]) == t_relics:
            rr = int(opts[i, OptionCol.REF_ROW])
            if rr not in relic_map:
                raise ValueError("cannot remove relic referenced by an option")
            opts[i, OptionCol.REF_ROW] = relic_map[rr]

    refs = tables[int(Table.REFS)]
    if len(refs) > 0:
        kept_refs = []
        for i in range(len(refs)):
            rf = refs[i].copy()
            if int(rf[RefCol.ENT_TABLE]) == t_relics:
                er = int(rf[RefCol.ENT_ROW])
                if er not in relic_map:
                    continue
                rf[RefCol.ENT_ROW] = relic_map[er]
            kept_refs.append(rf)
        tables[int(Table.REFS)] = (
            np.stack(kept_refs, axis=0).astype("<i4", copy=False)
            if kept_refs
            else np.zeros((0, int(N_COLS[Table.REFS])), dtype="<i4")
        )

    return _pack_frame(frame, gvals, tables, relic_map=relic_map)


def remove_relic_by_id(raw_bytes: bytes, target_relic_id: int) -> bytes | None:
    """Cleanly delete the first owned seat-0 relic matching ``target_relic_id``."""
    frame = parse_frame(raw_bytes, verify_hashes=True)
    relics = frame.table(Table.RELICS)
    for i in range(len(relics)):
        if (
            int(relics[i, RelicCol.ZONE]) == int(ItemZone.OWNED)
            and int(relics[i, RelicCol.SEAT]) == 0
            and int(relics[i, RelicCol.RELIC_ID]) == int(target_relic_id)
        ):
            return remove_relic_row(raw_bytes, i)
    return None


def _remove_potion_rows(raw_bytes: bytes, drop_indices: set[int]) -> bytes:
    """Cleanly delete owned seat-0 potion rows and drop/remap VARS, ACTIONS, OPTIONS, REFS, trailers."""
    frame = parse_frame(raw_bytes, verify_hashes=True)
    t_potions = int(Table.POTIONS)
    pots = frame.table(Table.POTIONS)
    for idx in drop_indices:
        if not (0 <= idx < len(pots)):
            raise ValueError("potion row index out of range")
        if int(pots[idx, PotionCol.ZONE]) != int(ItemZone.OWNED) or int(pots[idx, PotionCol.SEAT]) != 0:
            raise ValueError("potion row is not owned by seat 0")

    tables = [frame.table(t).copy() for t in range(N_TABLES)]
    gvals = np.array(frame.gvals, dtype="<i4", copy=True)

    kept_rows: list[np.ndarray] = []
    potion_map: dict[int, int] = {}
    for old_i in range(len(pots)):
        if old_i in drop_indices:
            continue
        potion_map[old_i] = len(kept_rows)
        kept_rows.append(pots[old_i].copy())
    tables[t_potions] = (
        np.stack(kept_rows, axis=0).astype("<i4", copy=False)
        if kept_rows
        else np.zeros((0, int(N_COLS[Table.POTIONS])), dtype="<i4")
    )

    old_vars = tables[int(Table.VARS)]
    if len(old_vars) > 0:
        new_vars = []
        for i in range(len(old_vars)):
            v = old_vars[i].copy()
            if int(v[VarCol.OWNER_TABLE]) == t_potions:
                orow = int(v[VarCol.OWNER_ROW])
                if orow not in potion_map:
                    continue
                v[VarCol.OWNER_ROW] = potion_map[orow]
            new_vars.append(v)
        tables[int(Table.VARS)] = (
            np.stack(new_vars, axis=0).astype("<i4", copy=False)
            if new_vars
            else np.zeros((0, int(N_COLS[Table.VARS])), dtype="<i4")
        )

    acts = tables[int(Table.ACTIONS)]
    if len(acts) > 0:
        kept_acts = []
        for i in range(len(acts)):
            a = acts[i].copy()
            if int(a[ActionCol.SRC_TABLE]) == t_potions:
                sr = int(a[ActionCol.SRC_ROW])
                if sr not in potion_map:
                    if int(a[ActionCol.VERB]) in (int(Verb.USE_POTION), int(Verb.DISCARD_POTION)):
                        continue
                    raise ValueError("non-potion action references removed potion")
                a[ActionCol.SRC_ROW] = potion_map[sr]
            kept_acts.append(a)
        if not kept_acts:
            raise ValueError("removing potions left zero legal actions")
        tables[int(Table.ACTIONS)] = np.stack(kept_acts, axis=0).astype("<i4", copy=False)

    opts = tables[int(Table.OPTIONS)]
    for i in range(len(opts)):
        if int(opts[i, OptionCol.REF_TABLE]) == t_potions:
            rr = int(opts[i, OptionCol.REF_ROW])
            if rr not in potion_map:
                raise ValueError("option references removed potion")
            opts[i, OptionCol.REF_ROW] = potion_map[rr]

    refs = tables[int(Table.REFS)]
    if len(refs) > 0:
        kept_refs = []
        for i in range(len(refs)):
            rf = refs[i].copy()
            if int(rf[RefCol.ENT_TABLE]) == t_potions:
                er = int(rf[RefCol.ENT_ROW])
                if er not in potion_map:
                    continue
                rf[RefCol.ENT_ROW] = potion_map[er]
            kept_refs.append(rf)
        tables[int(Table.REFS)] = (
            np.stack(kept_refs, axis=0).astype("<i4", copy=False)
            if kept_refs
            else np.zeros((0, int(N_COLS[Table.REFS])), dtype="<i4")
        )

    return _pack_frame(frame, gvals, tables, potion_map=potion_map)


def remove_potion_row(raw_bytes: bytes, potion_row_idx: int) -> bytes:
    """Cleanly delete one owned seat-0 potion row."""
    return _remove_potion_rows(raw_bytes, {int(potion_row_idx)})


def remove_potion_by_id(raw_bytes: bytes, target_potion_id: int) -> bytes | None:
    """Cleanly delete the first owned seat-0 potion matching ``target_potion_id``."""
    frame = parse_frame(raw_bytes, verify_hashes=True)
    pots = frame.table(Table.POTIONS)
    for i in range(len(pots)):
        if (
            int(pots[i, PotionCol.ZONE]) == int(ItemZone.OWNED)
            and int(pots[i, PotionCol.SEAT]) == 0
            and int(pots[i, PotionCol.POTION_ID]) == int(target_potion_id)
        ):
            return remove_potion_row(raw_bytes, i)
    return None


def clear_owned_potions(raw_bytes: bytes) -> bytes | None:
    """Cleanly delete all owned seat-0 potions (zero phantom ZONE=0 rows)."""
    frame = parse_frame(raw_bytes, verify_hashes=True)
    pots = frame.table(Table.POTIONS)
    drop = {
        i for i in range(len(pots))
        if int(pots[i, PotionCol.ZONE]) == int(ItemZone.OWNED) and int(pots[i, PotionCol.SEAT]) == 0
    }
    if not drop:
        return None
    return _remove_potion_rows(raw_bytes, drop)


def add_owned_potion(
    raw_bytes: bytes,
    vocab: Any,
    potion_name: str,
    *,
    slot: int | None = None,
) -> bytes:
    """Add an owned seat-0 potion to an empty belt slot (and append legal DISCARD_POTION in out-of-combat rooms)."""
    frame = parse_frame(raw_bytes, verify_hashes=True)
    pid = vocab.id("potion", potion_name)
    if pid <= 1:
        raise ValueError(f"unknown potion {potion_name}")
    seats = frame.table(Table.SEATS)
    if len(seats) == 0:
        raise ValueError("frame has no seats")
    n_slots = int(seats[0, SeatCol.POTION_SLOTS])
    pots = frame.table(Table.POTIONS)
    used_slots = {
        int(pots[i, PotionCol.SLOT])
        for i in range(len(pots))
        if int(pots[i, PotionCol.ZONE]) == int(ItemZone.OWNED) and int(pots[i, PotionCol.SEAT]) == 0
    }
    if slot is None:
        free = [s for s in range(n_slots) if s not in used_slots]
        if not free:
            raise ValueError("no free potion slot available")
        chosen_slot = free[0]
    else:
        if not (0 <= slot < n_slots) or slot in used_slots:
            raise ValueError(f"potion slot {slot} unavailable")
        chosen_slot = int(slot)

    tables = [frame.table(t).copy() for t in range(N_TABLES)]
    gvals = np.array(frame.gvals, dtype="<i4", copy=True)

    new_row = np.zeros(int(N_COLS[Table.POTIONS]), dtype="<i4")
    new_row[PotionCol.SEAT] = 0
    new_row[PotionCol.ZONE] = int(ItemZone.OWNED)
    new_row[PotionCol.SLOT] = chosen_slot
    new_row[PotionCol.POTION_ID] = int(pid)
    new_row[PotionCol.FLAGS] = 0
    new_row[PotionCol.VAR_OFF] = -1
    new_row[PotionCol.VAR_CNT] = 0

    t_pot = int(Table.POTIONS)
    new_pot_idx = len(tables[t_pot])
    tables[t_pot] = (
        np.vstack([tables[t_pot], new_row[None, :]]).astype("<i4", copy=False)
        if len(tables[t_pot]) > 0
        else new_row[None, :].astype("<i4", copy=False)
    )

    # In out-of-combat rooms where RoomDecisions.ExtendPotions runs, add canonical DISCARD_POTION action.
    if int(frame.kind) in (
        int(Kind.MAP), int(Kind.SHOP), int(Kind.REST),
        int(Kind.EVENT), int(Kind.REWARD), int(Kind.TREASURE),
    ):
        a_row = np.zeros(int(N_COLS[Table.ACTIONS]), dtype="<i4")
        a_row[ActionCol.VERB] = int(Verb.DISCARD_POTION)
        a_row[ActionCol.SEAT] = 0
        a_row[ActionCol.SRC_TABLE] = t_pot
        a_row[ActionCol.SRC_ROW] = new_pot_idx
        a_row[ActionCol.TGT_ROW] = -1
        a_row[ActionCol.AUX] = 0
        a_row[ActionCol.FLAGS] = 0
        t_act = int(Table.ACTIONS)
        tables[t_act] = np.vstack([tables[t_act], a_row[None, :]]).astype("<i4", copy=False)

    return _pack_frame(frame, gvals, tables)


def rebuild_shop_legality(
    raw_bytes: bytes,
    vocab: Any,
    *,
    new_gold: int | None = None,
    price_overrides: dict[int, int] | None = None,
    sold_option_rows: set[int] | None = None,
    force_potion_slots: int | None = None,
    force_has_removable: bool | None = None,
) -> bytes:
    """Mutate a Kind.SHOP frame and rebuild OPTIONS.FLAGS (STOCKED/AFFORDABLE) and ACTIONS canonically."""
    frame = parse_frame(raw_bytes, verify_hashes=True)
    if int(frame.kind) != int(Kind.SHOP):
        raise ValueError("rebuild_shop_legality requires Kind.SHOP")
    if int(frame.gvals[G.SHOP_FLAGS]) != 0:
        raise ValueError("fake merchant shop unsupported")

    tables = [frame.table(t).copy() for t in range(N_TABLES)]
    gvals = np.array(frame.gvals, dtype="<i4", copy=True)
    seats = tables[int(Table.SEATS)]
    if len(seats) == 0:
        raise ValueError("shop frame has no seats")
    if new_gold is not None:
        seats[0, SeatCol.GOLD] = max(0, int(new_gold))
    gold = int(seats[0, SeatCol.GOLD])
    if force_potion_slots is not None:
        seats[0, SeatCol.POTION_SLOTS] = max(0, int(force_potion_slots))
    n_pot_slots = int(seats[0, SeatCol.POTION_SLOTS])

    pots = tables[int(Table.POTIONS)]
    owned_pots = sum(
        1 for i in range(len(pots))
        if int(pots[i, PotionCol.ZONE]) == int(ItemZone.OWNED) and int(pots[i, PotionCol.SEAT]) == 0
    )
    has_open_pot_slot = owned_pots < n_pot_slots

    relics = tables[int(Table.RELICS)]
    sozu_id = vocab.categories["relic"].index.get("SOZU", -1)
    has_sozu = any(
        int(relics[i, RelicCol.ZONE]) == int(ItemZone.OWNED)
        and int(relics[i, RelicCol.SEAT]) == 0
        and int(relics[i, RelicCol.RELIC_ID]) == sozu_id
        for i in range(len(relics))
    )

    if force_has_removable is not None:
        has_removable = bool(force_has_removable)
    else:
        cards = tables[int(Table.CARDS)]
        eternal_bit = _KEYWORD_BITS["Eternal"]
        has_removable = any(
            int(cards[i, CardCol.ZONE]) == int(Zone.DECK)
            and int(cards[i, CardCol.SEAT]) == 0
            and int(cards[i, CardCol.COUNT]) > 0
            and (int(cards[i, CardCol.KEYWORD_BITS]) & eternal_bit) == 0
            for i in range(len(cards))
        )

    opts = tables[int(Table.OPTIONS)]
    t_opts = int(Table.OPTIONS)
    t_pots = int(Table.POTIONS)
    removal_key = vocab.categories.get("shop_section", None)
    removal_kid = removal_key.index.get("CARD_REMOVAL", -1) if removal_key is not None else -1

    purchasable_opts: list[int] = []
    for oi in range(len(opts)):
        if int(opts[oi, OptionCol.KIND]) != int(OptionKind.SHOP_ENTRY) or int(opts[oi, OptionCol.SEAT]) != 0:
            continue
        if price_overrides and oi in price_overrides:
            opts[oi, OptionCol.PRICE] = max(0, int(price_overrides[oi]))
        flags = int(opts[oi, OptionCol.FLAGS])
        if sold_option_rows and oi in sold_option_rows:
            flags &= ~int(OptionFlag.STOCKED)
            flags &= ~int(OptionFlag.AFFORDABLE)
            opts[oi, OptionCol.FLAGS] = flags
            continue
        stocked = bool(flags & int(OptionFlag.STOCKED))
        locked = bool(flags & int(OptionFlag.LOCKED))
        price = int(opts[oi, OptionCol.PRICE])
        enough = stocked and (not locked) and (price >= 0) and (gold >= price)
        ref_t = int(opts[oi, OptionCol.REF_TABLE])
        kid = int(opts[oi, OptionCol.KEY_ID])
        is_pot = (ref_t == t_pots)
        is_rem = (removal_kid > 1 and kid == removal_kid) or (ref_t < 0 and int(opts[oi, OptionCol.REF_ROW]) < 0)
        can_buy = enough
        if is_pot and (not has_open_pot_slot or has_sozu):
            can_buy = False
        if is_rem and not has_removable:
            can_buy = False
        if enough:
            flags |= int(OptionFlag.AFFORDABLE)
        else:
            flags &= ~int(OptionFlag.AFFORDABLE)
        opts[oi, OptionCol.FLAGS] = flags
        if can_buy:
            purchasable_opts.append(oi)

    # Rebuild Table.ACTIONS: preserve native order (SHOP_ENTRY CHOOSE_OPTIONs before PROCEED/potions).
    old_acts = tables[int(Table.ACTIONS)]
    shop_acts: list[np.ndarray] = []
    for oi in purchasable_opts:
        ar = np.zeros(int(N_COLS[Table.ACTIONS]), dtype="<i4")
        ar[ActionCol.VERB] = int(Verb.CHOOSE_OPTION)
        ar[ActionCol.SEAT] = 0
        ar[ActionCol.SRC_TABLE] = t_opts
        ar[ActionCol.SRC_ROW] = oi
        ar[ActionCol.TGT_ROW] = -1
        ar[ActionCol.AUX] = 0
        ar[ActionCol.FLAGS] = 0
        shop_acts.append(ar)

    other_acts: list[np.ndarray] = []
    for i in range(len(old_acts)):
        a = old_acts[i]
        if int(a[ActionCol.VERB]) == int(Verb.CHOOSE_OPTION) and int(a[ActionCol.SRC_TABLE]) == t_opts:
            sr = int(a[ActionCol.SRC_ROW])
            if 0 <= sr < len(opts) and int(opts[sr, OptionCol.KIND]) == int(OptionKind.SHOP_ENTRY):
                continue
        other_acts.append(a.copy())
    new_acts = shop_acts + other_acts

    if not new_acts:
        raise ValueError("shop rebuild produced zero legal actions")
    tables[int(Table.ACTIONS)] = np.stack(new_acts, axis=0).astype("<i4", copy=False)
    return _pack_frame(frame, gvals, tables)


def simulate_shop_purchase(
    raw_bytes: bytes,
    vocab: Any,
    catalog_cards: dict[str, list[dict[str, Any]]],
    option_row_idx: int,
) -> bytes:
    """Simulate executing one legal shop purchase (deduct gold, mark sold, add card/potion or remove basic card, rebuild legality)."""
    frame = parse_frame(raw_bytes, verify_hashes=True)
    if int(frame.kind) != int(Kind.SHOP):
        raise ValueError("simulate_shop_purchase requires Kind.SHOP")
    opts = frame.table(Table.OPTIONS)
    if not (0 <= option_row_idx < len(opts)):
        raise ValueError("option_row_idx out of range")
    opt = opts[option_row_idx]
    if int(opt[OptionCol.KIND]) != int(OptionKind.SHOP_ENTRY):
        raise ValueError("option is not SHOP_ENTRY")
    price = int(opt[OptionCol.PRICE])
    gold = int(frame.table(Table.SEATS)[0, SeatCol.GOLD])
    if price < 0 or gold < price or not (int(opt[OptionCol.FLAGS]) & int(OptionFlag.STOCKED)):
        raise ValueError("shop entry is not currently purchasable")
    new_gold = gold - price
    ref_t = int(opt[OptionCol.REF_TABLE])
    ref_r = int(opt[OptionCol.REF_ROW])

    # Mark sold & deduct gold first via rebuild_shop_legality, then apply inventory effect cleanly.
    cur = rebuild_shop_legality(
        raw_bytes,
        vocab,
        new_gold=new_gold,
        sold_option_rows={int(option_row_idx)},
    )
    if ref_t == int(Table.CARDS) and 0 <= ref_r < len(frame.table(Table.CARDS)):
        crow = frame.table(Table.CARDS)[ref_r]
        cname = vocab.name("card", int(crow[CardCol.CARD_ID]))
        cupg = int(crow[CardCol.UPGRADE_LEVEL])
        try:
            cur = add_deck_cards(cur, vocab, catalog_cards, [(cname, cupg, 1)])
        except ValueError:
            pass
    elif ref_t == int(Table.POTIONS) and 0 <= ref_r < len(frame.table(Table.POTIONS)):
        prow = frame.table(Table.POTIONS)[ref_r]
        pname = vocab.name("potion", int(prow[PotionCol.POTION_ID]))
        try:
            cur = add_owned_potion(cur, vocab, pname)
            cur = rebuild_shop_legality(cur, vocab, new_gold=new_gold)
        except ValueError:
            pass
    elif ref_t == int(Table.RELICS) and 0 <= ref_r < len(frame.table(Table.RELICS)):
        # Move purchased OFFER relic row into ItemZone.OWNED (seat 0) and rebuild shop legality (e.g. SOZU).
        f_rel = parse_frame(cur, verify_hashes=True)
        rels_cur = f_rel.table(Table.RELICS)
        if 0 <= ref_r < len(rels_cur) and int(rels_cur[ref_r, RelicCol.ZONE]) == int(ItemZone.OFFER):
            t_rel = [f_rel.table(t).copy() for t in range(N_TABLES)]
            g_rel = np.array(f_rel.gvals, dtype="<i4", copy=True)
            rc = t_rel[int(Table.RELICS)]
            owned_cnt = sum(
                1 for i in range(len(rc))
                if int(rc[i, RelicCol.ZONE]) == int(ItemZone.OWNED) and int(rc[i, RelicCol.SEAT]) == 0
            )
            rc[ref_r, RelicCol.ZONE] = int(ItemZone.OWNED)
            rc[ref_r, RelicCol.SEAT] = 0
            rc[ref_r, RelicCol.POS] = owned_cnt
            try:
                cur = _pack_frame(f_rel, g_rel, t_rel)
                cur = rebuild_shop_legality(cur, vocab, new_gold=new_gold)
            except ValueError:
                pass
    elif ref_t < 0:
        # Card removal service: remove 1 basic Strike/Defend if available (else fallback to removable deck card),
        # increment PUB_RUN (REMOVALS_USED, NEXT_REMOVAL_PRICE), and rebuild shop legality.
        f_cur = parse_frame(cur, verify_hashes=True)
        cards = f_cur.table(Table.CARDS)
        ref_used = card_referenced_rows(f_cur)
        rm_idx = -1
        fallback_idx = -1
        for i in range(len(cards)):
            c = cards[i]
            if (
                int(c[CardCol.ZONE]) == int(Zone.DECK)
                and int(c[CardCol.SEAT]) == 0
                and int(c[CardCol.POS]) == -1
                and int(c[CardCol.COUNT]) > 0
                and not is_eternal_card_row(c)
                and not (int(c[CardCol.COUNT]) == 1 and i in ref_used)
            ):
                if fallback_idx < 0:
                    fallback_idx = i
                nm = vocab.name("card", int(c[CardCol.CARD_ID]))
                if nm.startswith(("STRIKE", "DEFEND")):
                    rm_idx = i
                    if int(c[CardCol.UPGRADE_LEVEL]) == 0:
                        break
        target_rm = rm_idx if rm_idx >= 0 else fallback_idx
        removed_ok = False
        if target_rm >= 0:
            try:
                cur = remove_deck_cards(cur, target_rm, count=1)
                cur = rebuild_shop_legality(cur, vocab, new_gold=new_gold)
                removed_ok = True
            except ValueError:
                pass
        if removed_ok:
            f_post = parse_frame(cur, verify_hashes=True)
            if f_post.pub_run is not None and len(f_post.pub_run) > 0:
                pr_new = f_post.pub_run.copy()
                old_used = max(0, int(pr_new[0, PubRunCol.REMOVALS_USED]))
                old_next_price = max(0, int(pr_new[0, PubRunCol.NEXT_REMOVAL_PRICE]))
                asc_lvl = int(f_post.gvals[G.ASCENSION])
                base_start, base_step = (100, 50) if asc_lvl >= 6 else (75, 25)
                base_before = base_start + base_step * old_used
                base_after = base_start + base_step * (old_used + 1)
                if old_next_price == base_before or base_before <= 0:
                    new_next_price = base_after
                else:
                    new_next_price = max(0, int((old_next_price * base_after) // base_before))
                pr_new[0, PubRunCol.REMOVALS_USED] = old_used + 1
                pr_new[0, PubRunCol.NEXT_REMOVAL_PRICE] = new_next_price
                t_post = [f_post.table(t).copy() for t in range(N_TABLES)]
                g_post = np.array(f_post.gvals, dtype="<i4", copy=True)
                cur = _pack_frame(f_post, g_post, t_post, trailer_overrides={PUB_RUN_TABLE: pr_new})
    return cur


def mutate_option_var(
    raw_bytes: bytes,
    option_row_idx: int,
    var_idx_within_option: int = 0,
    *,
    new_value: int | None = None,
    scale: float | None = None,
) -> bytes:
    """Mutate a numeric Table.VARS entry owned by Table.OPTIONS[option_row_idx] (for event cost/reward thresholds)."""
    frame = parse_frame(raw_bytes, verify_hashes=True)
    opts = frame.table(Table.OPTIONS)
    if not (0 <= option_row_idx < len(opts)):
        raise ValueError("option_row_idx out of range")
    v_off = int(opts[option_row_idx, OptionCol.VAR_OFF])
    v_cnt = int(opts[option_row_idx, OptionCol.VAR_CNT])
    if v_off < 0 or not (0 <= var_idx_within_option < v_cnt):
        raise ValueError("option has no matching var slot")
    tables = [frame.table(t).copy() for t in range(N_TABLES)]
    gvals = np.array(frame.gvals, dtype="<i4", copy=True)
    vrow = tables[int(Table.VARS)][v_off + var_idx_within_option]
    cur_v = int(vrow[VarCol.SHOWN])
    if new_value is not None:
        val = int(new_value)
    elif scale is not None:
        val = max(0, int(round(cur_v * float(scale))))
    else:
        raise ValueError("specify new_value or scale")
    vrow[VarCol.SHOWN] = val
    vrow[VarCol.BASE] = val
    vrow[VarCol.ENCHANTED] = val
    return _pack_frame(frame, gvals, tables)


def _recompute_route_table(nodes: np.ndarray, edges: np.ndarray, vocab: Any) -> np.ndarray:
    """Exact port of ObsEncoder.Calc.cs::CalcRoute (Table 19 ROUTE_TABLE)."""
    n = len(nodes)
    if n == 0:
        return np.zeros((0, ROUTE_N_COLS), dtype="<i4")
    if n > ROUTE_MAX_ROWS:
        raise ValueError(f"calc: {n} MAP_NODES rows > {ROUTE_MAX_ROWS}")

    boss = -1
    second = -1
    for i in range(n):
        fl = int(nodes[i, MapNodeCol.FLAGS])
        if fl & int(MapNodeFlag.BOSS):
            if boss >= 0:
                raise ValueError("calc: two BOSS map nodes")
            boss = i
        if fl & int(MapNodeFlag.SECOND_BOSS):
            if second >= 0:
                raise ValueError("calc: two SECOND_BOSS map nodes")
            second = i
    if boss < 0:
        return np.zeros((0, ROUTE_N_COLS), dtype="<i4")

    children: list[list[int]] = [[] for _ in range(n)]
    orig_out_deg = [0] * n
    boss_to_second = False
    for k in range(len(edges)):
        u = int(edges[k, MapEdgeCol.FROM_NODE_ROW])
        v = int(edges[k, MapEdgeCol.TO_NODE_ROW])
        if not (0 <= u < n and 0 <= v < n):
            raise ValueError(f"calc: MAP_EDGES row {k} ({u} -> {v}) outside {n} nodes")
        children[u].append(v)
        orig_out_deg[u] += 1
        if second >= 0 and u == boss and v == second:
            boss_to_second = True
    for i in range(n):
        if orig_out_deg[i] == 0 and i != boss and i != second:
            children[i].append(boss)
        if i == boss and second >= 0 and not boss_to_second:
            children[i].append(second)

    color = [0] * n
    order: list[int] = []
    for root in range(n):
        if color[root] != 0:
            continue
        stack: list[tuple[int, int]] = [(root, 0)]
        color[root] = 1
        while stack:
            v, ci = stack[-1]
            if ci < len(children[v]):
                stack[-1] = (v, ci + 1)
                c = children[v][ci]
                if color[c] == 1:
                    raise ValueError(f"calc: map graph has a cycle through node {c}")
                if color[c] == 0:
                    color[c] = 1
                    stack.append((c, 0))
                continue
            color[v] = 2
            order.append(v)
            stack.pop()

    c_rest = vocab.id("enum:MapPointType", "RestSite")
    c_shop = vocab.id("enum:MapPointType", "Shop")
    c_elite = vocab.id("enum:MapPointType", "Elite")
    c_monster = vocab.id("enum:MapPointType", "Monster")
    c_unknown = vocab.id("enum:MapPointType", "Unknown")

    route_inf = 1 << 29

    def _rplus(m: int, add: int) -> int:
        return route_inf if m >= route_inf else m + add

    def _rout(m: int) -> int:
        return -1 if m >= route_inf else m

    r_boss = [route_inf] * n
    r_rest = [route_inf] * n
    r_shop = [route_inf] * n
    r_erest = [route_inf] * n
    r_frest = [route_inf] * n
    r_eboss = [route_inf] * n
    r_fboss = [route_inf] * n
    r_reach = [0] * n

    for v in order:
        tp = int(nodes[v, MapNodeCol.POINT_TYPE])
        is_rest = tp == c_rest
        is_shop = tp == c_shop
        is_elite = tp == c_elite
        is_fight = is_elite or (tp == c_monster)
        m_boss = m_rest = m_shop = m_erest = m_frest = m_eboss = m_fboss = route_inf
        reach_mask = 0
        for c in children[v]:
            if r_boss[c] < m_boss:
                m_boss = r_boss[c]
            if r_rest[c] < m_rest:
                m_rest = r_rest[c]
            if r_shop[c] < m_shop:
                m_shop = r_shop[c]
            if r_erest[c] < m_erest:
                m_erest = r_erest[c]
            if r_frest[c] < m_frest:
                m_frest = r_frest[c]
            if r_eboss[c] < m_eboss:
                m_eboss = r_eboss[c]
            if r_fboss[c] < m_fboss:
                m_fboss = r_fboss[c]
            reach_mask |= r_reach[c]
        ev = 1 if is_elite else 0
        fv = 1 if is_fight else 0
        target = v == boss or v == second
        r_boss[v] = 0 if target else _rplus(m_boss, 1)
        r_eboss[v] = 0 if target else _rplus(m_eboss, ev)
        r_fboss[v] = 0 if target else _rplus(m_fboss, fv)
        r_rest[v] = 0 if is_rest else _rplus(m_rest, 1)
        r_shop[v] = 0 if is_shop else _rplus(m_shop, 1)
        r_erest[v] = 0 if is_rest else _rplus(m_erest, ev)
        r_frest[v] = 0 if is_rest else _rplus(m_frest, fv)
        reach_mask |= 1 << v
        r_reach[v] = reach_mask

    rest_mask = shop_mask = elite_mask = unk_mask = 0
    for i in range(n):
        if i == boss or i == second:
            continue
        tp = int(nodes[i, MapNodeCol.POINT_TYPE])
        bit = 1 << i
        if tp == c_rest:
            rest_mask |= bit
        elif tp == c_shop:
            shop_mask |= bit
        elif tp == c_elite:
            elite_mask |= bit
        elif tp == c_unknown:
            unk_mask |= bit

    out_rows: list[list[int]] = []
    for i in range(n):
        if int(nodes[i, MapNodeCol.STATE]) != int(MapNodeState.REACHABLE):
            continue
        if r_boss[i] >= route_inf:
            raise ValueError(f"calc: BOSS node is not reachable from REACHABLE map node {i}")
        rm = r_reach[i]
        out_rows.append([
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
    return (
        np.asarray(out_rows, dtype="<i4")
        if out_rows
        else np.zeros((0, ROUTE_N_COLS), dtype="<i4")
    )


def _recompute_pub_map_node_odds(
    orig: Frame,
    gvals: np.ndarray,
    nodes: np.ndarray,
    edges: np.ndarray,
    vocab: Any,
) -> np.ndarray:
    """Keep Table 25 PUB_MAP_NODE_ODDS aligned with reachable 'Unknown' MAP_NODES on Kind.MAP."""
    if int(gvals[G.KIND]) != int(Kind.MAP) or len(nodes) == 0:
        return np.zeros((0, PUB_MAP_NODE_ODDS_N_COLS), dtype="<i4")

    c_unknown = vocab.id("enum:MapPointType", "Unknown")
    c_shop = vocab.id("enum:MapPointType", "Shop")
    c_elite = vocab.id("enum:MapPointType", "Elite")
    c_treasure = vocab.id("enum:MapPointType", "Treasure")

    existing_by_node: dict[int, np.ndarray] = {}
    pmno_orig = orig.pub_map_node_odds
    if pmno_orig is not None and len(pmno_orig) > 0:
        for r_i in range(len(pmno_orig)):
            existing_by_node[int(pmno_orig[r_i, PubMapNodeOddsCol.OWNER_MAP_NODE_ROW])] = pmno_orig[r_i].copy()

    base_probs = [1000, 0, 200, 300, 8500]
    base_bl = 0
    pr = orig.pub_run
    if pr is not None and len(pr) > 0:
        cand_p = [
            int(pr[0, PubRunCol.UNK_PROB_MONSTER]),
            int(pr[0, PubRunCol.UNK_PROB_ELITE]),
            int(pr[0, PubRunCol.UNK_PROB_TREASURE]),
            int(pr[0, PubRunCol.UNK_PROB_SHOP]),
            int(pr[0, PubRunCol.UNK_PROB_EVENT]),
        ]
        if sum(cand_p) == 10000 and all(0 <= x <= 10000 for x in cand_p):
            base_probs = cand_p
    if pmno_orig is not None and len(pmno_orig) > 0:
        # Preserve any run-level current-room blacklist flags shared across reachable nodes
        base_bl = int(pmno_orig[0, PubMapNodeOddsCol.FLAGS]) & (
            int(PubMapNodeOddsFlag.BLACKLIST_MONSTER)
            | int(PubMapNodeOddsFlag.BLACKLIST_ELITE)
            | int(PubMapNodeOddsFlag.BLACKLIST_TREASURE)
            | int(PubMapNodeOddsFlag.BLACKLIST_SHOP)
        )

    cur_nodes = [i for i in range(len(nodes)) if int(nodes[i, MapNodeCol.STATE]) == int(MapNodeState.CURRENT)]
    cur_node = cur_nodes[0] if cur_nodes else -1
    children_of: list[list[int]] = [[] for _ in range(len(nodes))]
    for k in range(len(edges)):
        u = int(edges[k, MapEdgeCol.FROM_NODE_ROW])
        v = int(edges[k, MapEdgeCol.TO_NODE_ROW])
        if 0 <= u < len(nodes) and 0 <= v < len(nodes):
            children_of[u].append(v)
    cur_children = set(children_of[cur_node]) if cur_node >= 0 else set()

    rows_out: list[np.ndarray] = []
    for i in range(len(nodes)):
        if int(nodes[i, MapNodeCol.STATE]) != int(MapNodeState.REACHABLE):
            continue
        if int(nodes[i, MapNodeCol.POINT_TYPE]) != c_unknown:
            continue
        ch_i = children_of[i]
        ch_types = [int(nodes[c, MapNodeCol.POINT_TYPE]) for c in ch_i]
        all_shop_ch = bool(ch_types) and all(tp == c_shop for tp in ch_types)
        all_elite_ch = bool(ch_types) and all(tp == c_elite for tp in ch_types)
        all_treas_ch = bool(ch_types) and all(tp == c_treasure for tp in ch_types)
        winged = (cur_node >= 0) and (i not in cur_children)

        p_mon, p_eli, p_tre, p_shp, p_evt = base_probs
        fl = base_bl
        if winged:
            fl |= int(PubMapNodeOddsFlag.WINGED_REACHABLE)
        else:
            fl &= ~int(PubMapNodeOddsFlag.WINGED_REACHABLE)

        if all_shop_ch:
            fl |= int(PubMapNodeOddsFlag.BLACKLIST_SHOP)
            if p_shp > 0:
                p_evt += p_shp
                p_shp = 0
        elif not (base_bl & int(PubMapNodeOddsFlag.BLACKLIST_SHOP)):
            fl &= ~int(PubMapNodeOddsFlag.BLACKLIST_SHOP)
        if all_elite_ch:
            fl |= int(PubMapNodeOddsFlag.BLACKLIST_ELITE)
            if p_eli > 0:
                p_evt += p_eli
                p_eli = 0
        elif not (base_bl & int(PubMapNodeOddsFlag.BLACKLIST_ELITE)):
            fl &= ~int(PubMapNodeOddsFlag.BLACKLIST_ELITE)
        if all_treas_ch:
            fl |= int(PubMapNodeOddsFlag.BLACKLIST_TREASURE)
            if p_tre > 0:
                p_evt += p_tre
                p_tre = 0
        elif not (base_bl & int(PubMapNodeOddsFlag.BLACKLIST_TREASURE)):
            fl &= ~int(PubMapNodeOddsFlag.BLACKLIST_TREASURE)

        r_new = np.array([i, p_mon, p_eli, p_tre, p_shp, p_evt, fl], dtype="<i4")
        rows_out.append(r_new)

    return (
        np.stack(rows_out, axis=0).astype("<i4", copy=False)
        if rows_out
        else np.zeros((0, PUB_MAP_NODE_ODDS_N_COLS), dtype="<i4")
    )


def mutate_map_node_type(
    raw_bytes: bytes,
    vocab: Any,
    node_row_idx: int,
    new_point_type_name: str,
) -> bytes:
    """Mutate MapNodeCol.POINT_TYPE on an unvisited non-boss downstream map node and recompute ROUTE & PUB_MAP_NODE_ODDS."""
    frame = parse_frame(raw_bytes, verify_hashes=True)
    nodes = frame.table(Table.MAP_NODES)
    if not (0 <= node_row_idx < len(nodes)):
        raise ValueError("node_row_idx out of range")
    flags = int(nodes[node_row_idx, MapNodeCol.FLAGS])
    if flags & (int(MapNodeFlag.BOSS) | int(MapNodeFlag.SECOND_BOSS)):
        raise ValueError("cannot mutate boss map node type")
    if int(nodes[node_row_idx, MapNodeCol.STATE]) == int(MapNodeState.VISITED):
        raise ValueError("cannot mutate already-visited map node")
    pt_id = vocab.id("enum:MapPointType", new_point_type_name)
    if pt_id < 0:
        raise ValueError(f"unknown MapPointType {new_point_type_name}")
    tables = [frame.table(t).copy() for t in range(N_TABLES)]
    gvals = np.array(frame.gvals, dtype="<i4", copy=True)
    tables[int(Table.MAP_NODES)][node_row_idx, MapNodeCol.POINT_TYPE] = int(pt_id)

    overrides: dict[int, np.ndarray] = {}
    if frame.route is not None:
        overrides[ROUTE_TABLE] = _recompute_route_table(
            tables[int(Table.MAP_NODES)],
            tables[int(Table.MAP_EDGES)],
            vocab,
        )
    if frame.pub_map_node_odds is not None:
        overrides[PUB_MAP_NODE_ODDS_TABLE] = _recompute_pub_map_node_odds(
            frame,
            gvals,
            tables[int(Table.MAP_NODES)],
            tables[int(Table.MAP_EDGES)],
            vocab,
        )
    return _pack_frame(frame, gvals, tables, trailer_overrides=overrides or None)


def mutate_combat_state(
    raw_bytes: bytes,
    *,
    player_hp: int | None = None,
    player_energy: int | None = None,
    enemy_row: int | None = None,
    enemy_hp: int | None = None,
    intent_dmg_delta: int | None = None,
) -> bytes:
    """Mutate public combat scalars (player HP/energy, enemy HP, or enemy attack intent DMG_SEAT0) and sync Calc trailers."""
    frame = parse_frame(raw_bytes, verify_hashes=True)
    if int(frame.kind) != int(Kind.COMBAT):
        raise ValueError("mutate_combat_state requires Kind.COMBAT")
    tables = [frame.table(t).copy() for t in range(N_TABLES)]
    gvals = np.array(frame.gvals, dtype="<i4", copy=True)
    seats = tables[int(Table.SEATS)]
    creatures = tables[int(Table.CREATURES)]
    intents = tables[int(Table.INTENTS)]

    old_player_hp = int(seats[0, SeatCol.HP]) if len(seats) > 0 else 1
    new_player_hp = old_player_hp
    p_crow = int(seats[0, SeatCol.CREATURE_ROW]) if len(seats) > 0 else -1
    if player_hp is not None and len(seats) > 0:
        max_hp = max(1, int(seats[0, SeatCol.MAX_HP]))
        clamped = max(1, min(max_hp, int(player_hp)))
        seats[0, SeatCol.HP] = clamped
        new_player_hp = clamped
        if 0 <= p_crow < len(creatures):
            creatures[p_crow, CreatureCol.HP] = clamped

    old_energy = int(seats[0, SeatCol.ENERGY]) if len(seats) > 0 else 0
    new_energy = old_energy
    if player_energy is not None and len(seats) > 0:
        new_energy = max(0, min(20, int(player_energy)))
        seats[0, SeatCol.ENERGY] = new_energy
        if new_energy < old_energy:
            # Prune PLAY_CARD actions on Zone.HAND rows whose non-X energy cost exceeds new_energy,
            # and clear HandFlag.CAN_PLAY on those hand rows so illegal plays cannot be chosen.
            t_cards_c = int(Table.CARDS)
            cards_c = tables[t_cards_c]
            acts_c = tables[int(Table.ACTIONS)]
            unaffordable_hand_rows: set[int] = set()
            for ci in range(len(cards_c)):
                if int(cards_c[ci, CardCol.ZONE]) == int(Zone.HAND) and int(cards_c[ci, CardCol.SEAT]) == 0:
                    c_flags = int(cards_c[ci, CardCol.COST_FLAGS])
                    e_cost = int(cards_c[ci, CardCol.ENERGY_COST])
                    if (c_flags & int(CostFlag.COSTS_X)) == 0 and e_cost > new_energy:
                        unaffordable_hand_rows.add(ci)
                        hf = int(cards_c[ci, CardCol.HAND_FLAGS])
                        hf &= ~(int(HandFlag.CAN_PLAY) | int(HandFlag.GLOW_GOLD) | int(HandFlag.GLOW_RED))
                        hf |= int(HandFlag.UNPLAYABLE_ICON)
                        cards_c[ci, CardCol.HAND_FLAGS] = hf
            if unaffordable_hand_rows and len(acts_c) > 0:
                kept_c_acts = [
                    acts_c[ai].copy()
                    for ai in range(len(acts_c))
                    if not (
                        int(acts_c[ai, ActionCol.VERB]) == int(Verb.PLAY_CARD)
                        and int(acts_c[ai, ActionCol.SRC_TABLE]) == t_cards_c
                        and int(acts_c[ai, ActionCol.SRC_ROW]) in unaffordable_hand_rows
                    )
                ]
                if not kept_c_acts:
                    raise ValueError("lowering player_energy left zero legal combat actions")
                tables[int(Table.ACTIONS)] = np.stack(kept_c_acts, axis=0).astype("<i4", copy=False)

    old_ehp: int | None = None
    new_ehp: int | None = None
    if enemy_row is not None and enemy_hp is not None:
        if not (0 <= enemy_row < len(creatures)) or int(creatures[enemy_row, CreatureCol.KIND]) != int(CreatureKind.ENEMY):
            raise ValueError("enemy_row is not an enemy creature")
        old_ehp = int(creatures[enemy_row, CreatureCol.HP])
        emax = max(1, int(creatures[enemy_row, CreatureCol.MAX_HP]))
        ehp = max(1, min(emax, int(enemy_hp)))
        creatures[enemy_row, CreatureCol.HP] = ehp
        new_ehp = ehp

    incoming_delta_by_foe: dict[int, int] = {}
    total_incoming_delta = 0
    if intent_dmg_delta is not None and len(intents) > 0:
        changed = False
        for i in range(len(intents)):
            dmg = int(intents[i, IntentCol.DMG_SEAT0])
            if dmg > 0:
                ndmg = max(0, dmg + int(intent_dmg_delta))
                intents[i, IntentCol.DMG_SEAT0] = ndmg
                hits = max(1, int(intents[i, IntentCol.HITS]))
                d_tot = (ndmg - dmg) * hits
                orow = int(intents[i, IntentCol.OWNER_ROW])
                incoming_delta_by_foe[orow] = incoming_delta_by_foe.get(orow, 0) + d_tot
                total_incoming_delta += d_tot
                changed = True
        if not changed:
            raise ValueError("combat frame has no attacking enemy intent to adjust")

    # Synchronize combat trailer tables (TURN=17, FOE=18, PUB_FOE_PASSIVE=23, POT_CALC=27, CARD_X_CALC=28, FOE_CALC5=29, TURN_CALC6=31)
    overrides: dict[int, np.ndarray] = {}
    new_hp_loss_min: int | None = None

    if frame.turn is not None and len(frame.turn) > 0:
        turn_arr = frame.turn.copy()
        for ti in range(len(turn_arr)):
            t_owner = int(turn_arr[ti, TurnCol.OWNER_ROW])
            if ti == 0 or (p_crow >= 0 and t_owner == p_crow):
                turn_arr[ti, TurnCol.HP] = new_player_hp
                old_inc = int(turn_arr[ti, TurnCol.INCOMING])
                end_blk = max(0, int(turn_arr[ti, TurnCol.END_BLOCK]))
                end_loss = max(0, int(turn_arr[ti, TurnCol.END_LOSS]))
                blk_reach = max(0, int(turn_arr[ti, TurnCol.BLOCK_REACHABLE]))
                new_inc = max(0, old_inc + total_incoming_delta)
                turn_arr[ti, TurnCol.INCOMING] = new_inc
                if total_incoming_delta != 0:
                    hp_loss_now = max(0, new_inc - end_blk) + end_loss
                    hp_loss_min = max(0, new_inc - (end_blk + blk_reach)) + end_loss
                    turn_arr[ti, TurnCol.HP_LOSS_NOW] = hp_loss_now
                    turn_arr[ti, TurnCol.HP_LOSS_MIN] = hp_loss_min
                else:
                    hp_loss_now = int(turn_arr[ti, TurnCol.HP_LOSS_NOW])
                    hp_loss_min = int(turn_arr[ti, TurnCol.HP_LOSS_MIN])
                new_hp_loss_min = hp_loss_min
                t_flags = int(turn_arr[ti, TurnCol.FLAGS])
                if hp_loss_now >= new_player_hp:
                    t_flags |= int(TurnFlag.LETHAL_NOW)
                else:
                    t_flags &= ~int(TurnFlag.LETHAL_NOW)
                if hp_loss_min >= new_player_hp:
                    t_flags |= int(TurnFlag.LETHAL_UNAVOIDABLE)
                else:
                    t_flags &= ~int(TurnFlag.LETHAL_UNAVOIDABLE)
                turn_arr[ti, TurnCol.FLAGS] = t_flags
        overrides[TURN_TABLE] = turn_arr

    foe_to_kill_by_row: dict[int, int] = {}
    foe_guarded_by_row: dict[int, bool] = {}
    if frame.foe is not None and len(frame.foe) > 0:
        foe_arr = frame.foe.copy()
        for fi in range(len(foe_arr)):
            f_owner = int(foe_arr[fi, FoeCol.OWNER_ROW])
            f_flags = int(foe_arr[fi, FoeCol.FLAGS])
            if f_owner in incoming_delta_by_foe:
                foe_arr[fi, FoeCol.INCOMING_FROM] = max(
                    0, int(foe_arr[fi, FoeCol.INCOMING_FROM]) + incoming_delta_by_foe[f_owner]
                )
            if enemy_row is not None and f_owner == enemy_row and old_ehp is not None and new_ehp is not None:
                if (f_flags & int(FoeFlag.HP_HIDDEN)) == 0:
                    old_tk = int(foe_arr[fi, FoeCol.TO_KILL])
                    new_tk = max(1, old_tk + (new_ehp - old_ehp))
                    foe_arr[fi, FoeCol.TO_KILL] = new_tk
                    dmg_reach = int(foe_arr[fi, FoeCol.DMG_REACHABLE])
                    if (f_flags & (int(FoeFlag.GUARDED) | int(FoeFlag.UNHITTABLE))) == 0:
                        if dmg_reach >= new_tk:
                            f_flags |= int(FoeFlag.KILL)
                        else:
                            f_flags &= ~int(FoeFlag.KILL)
                    foe_arr[fi, FoeCol.FLAGS] = f_flags
            foe_to_kill_by_row[f_owner] = int(foe_arr[fi, FoeCol.TO_KILL])
            foe_guarded_by_row[f_owner] = bool(f_flags & (int(FoeFlag.GUARDED) | int(FoeFlag.UNHITTABLE)))
        overrides[FOE_TABLE] = foe_arr

    if enemy_row is not None and new_ehp is not None and frame.pub_foe_passive is not None and len(frame.pub_foe_passive) > 0:
        pf_arr = frame.pub_foe_passive.copy()
        eblk = max(0, int(creatures[enemy_row, CreatureCol.BLOCK])) if 0 <= enemy_row < len(creatures) else 0
        eff_to_kill = foe_to_kill_by_row.get(enemy_row, new_ehp + eblk)
        is_guarded = foe_guarded_by_row.get(enemy_row, False)
        for pi in range(len(pf_arr)):
            if int(pf_arr[pi, PubFoePassiveCol.OWNER_ROW]) == enemy_row:
                end_d = int(pf_arr[pi, PubFoePassiveCol.END_TURN_PASSIVE_DMG])
                nxt_d = int(pf_arr[pi, PubFoePassiveCol.NEXT_TURN_START_DMG])
                pfl = int(pf_arr[pi, PubFoePassiveCol.FLAGS])
                if (not is_guarded) and end_d >= eff_to_kill:
                    pfl |= int(PubFoePassiveFlag.END_TURN_CAN_KILL)
                else:
                    pfl &= ~int(PubFoePassiveFlag.END_TURN_CAN_KILL)
                if (not is_guarded) and (end_d + nxt_d) >= eff_to_kill:
                    pfl |= int(PubFoePassiveFlag.NEXT_TURN_CAN_KILL)
                else:
                    pfl &= ~int(PubFoePassiveFlag.NEXT_TURN_CAN_KILL)
                pf_arr[pi, PubFoePassiveCol.FLAGS] = pfl
        overrides[PUB_FOE_PASSIVE_TABLE] = pf_arr

    if new_hp_loss_min is not None and frame.pot_calc is not None and len(frame.pot_calc) > 0:
        pc_arr = frame.pot_calc.copy()
        for pci in range(len(pc_arr)):
            loss_pot = int(pc_arr[pci, PotCalcCol.HP_LOSS_MIN_WITH_POT])
            pfl = int(pc_arr[pci, PotCalcCol.FLAGS])
            if new_hp_loss_min >= new_player_hp and loss_pot < new_player_hp:
                pfl |= int(PotCalcFlag.SAVES_LETHAL)
            else:
                pfl &= ~int(PotCalcFlag.SAVES_LETHAL)
            pc_arr[pci, PotCalcCol.FLAGS] = pfl
        overrides[POT_CALC_TABLE] = pc_arr

    if frame.card_x_calc is not None and len(frame.card_x_calc) > 0 and (player_energy is not None or enemy_row is not None):
        cx_arr = frame.card_x_calc.copy()
        for cxi in range(len(cx_arr)):
            sent = int(cx_arr[cxi, CardXCalcCol.COST_SENTINEL])
            cfl = int(cx_arr[cxi, CardXCalcCol.FLAGS])
            if player_energy is not None and sent == int(CardXSentinel.ENERGY_X):
                old_raw = int(cx_arr[cxi, CardXCalcCol.RAW_RESOURCE])
                old_eff = int(cx_arr[cxi, CardXCalcCol.EFFECTIVE_X])
                old_hits = int(cx_arr[cxi, CardXCalcCol.EFFECTIVE_HITS])
                old_dmg = int(cx_arr[cxi, CardXCalcCol.TOTAL_DMG_BEST_FOE])
                bonus = max(0, old_eff - old_raw)
                new_eff = max(0, new_energy + bonus)
                cx_arr[cxi, CardXCalcCol.RAW_RESOURCE] = new_energy
                cx_arr[cxi, CardXCalcCol.EFFECTIVE_X] = new_eff
                if old_eff > 0:
                    cx_arr[cxi, CardXCalcCol.EFFECTIVE_HITS] = max(0, (old_hits * new_eff) // old_eff)
                    cx_arr[cxi, CardXCalcCol.TOTAL_DMG_BEST_FOE] = max(0, (old_dmg * new_eff) // old_eff)
                elif new_eff == 0:
                    cx_arr[cxi, CardXCalcCol.EFFECTIVE_HITS] = 0
                    cx_arr[cxi, CardXCalcCol.TOTAL_DMG_BEST_FOE] = 0
                if new_eff == 0:
                    cfl |= int(CardXCalcFlag.IS_ZERO_EFFECT_X)
                else:
                    cfl &= ~int(CardXCalcFlag.IS_ZERO_EFFECT_X)
            bfoe = int(cx_arr[cxi, CardXCalcCol.BEST_FOE_ROW])
            if bfoe >= 0 and bfoe in foe_to_kill_by_row:
                if int(cx_arr[cxi, CardXCalcCol.TOTAL_DMG_BEST_FOE]) >= foe_to_kill_by_row[bfoe]:
                    cfl |= int(CardXCalcFlag.CAN_KILL_BEST_FOE)
                else:
                    cfl &= ~int(CardXCalcFlag.CAN_KILL_BEST_FOE)
            cx_arr[cxi, CardXCalcCol.FLAGS] = cfl
        overrides[CARD_X_CALC_TABLE] = cx_arr

    if frame.foe_calc5 is not None and len(frame.foe_calc5) > 0 and (player_hp is not None or total_incoming_delta != 0):
        f5_arr = frame.foe_calc5.copy()
        for f5i in range(len(f5_arr)):
            fl5 = int(f5_arr[f5i, FoeCalc5Col.FLAGS])
            exp_now = int(f5_arr[f5i, FoeCalc5Col.EXPLOSIVE_SELF_LOSS_NOW])
            exp_min = int(f5_arr[f5i, FoeCalc5Col.EXPLOSIVE_SELF_LOSS_MIN])
            if exp_now > 0:
                if exp_now >= new_player_hp:
                    fl5 |= int(FoeCalc5Flag.DIRECT_KILL_LETHAL_NOW)
                else:
                    fl5 &= ~int(FoeCalc5Flag.DIRECT_KILL_LETHAL_NOW)
            if exp_min > 0:
                if exp_min >= new_player_hp:
                    fl5 |= int(FoeCalc5Flag.DIRECT_KILL_LETHAL_EVEN_MAX_BLOCK)
                else:
                    fl5 &= ~int(FoeCalc5Flag.DIRECT_KILL_LETHAL_EVEN_MAX_BLOCK)
            f5_arr[f5i, FoeCalc5Col.FLAGS] = fl5
        overrides[FOE_CALC5_TABLE] = f5_arr

    if new_hp_loss_min is not None and frame.turn_calc6 is not None and len(frame.turn_calc6) > 0:
        t6_arr = frame.turn_calc6.copy()
        for t6i in range(len(t6_arr)):
            fl6 = int(t6_arr[t6i, TurnCalc6Col.FLAGS])
            orb_min = int(t6_arr[t6i, TurnCalc6Col.ORB_HP_LOSS_MIN])
            sum_min = int(t6_arr[t6i, TurnCalc6Col.SUMMON_HP_LOSS_MIN])
            if new_hp_loss_min >= new_player_hp and orb_min < new_player_hp:
                fl6 |= int(TurnCalc6Flag.ORB_FROST_SAVES_LETHAL)
            else:
                fl6 &= ~int(TurnCalc6Flag.ORB_FROST_SAVES_LETHAL)
            if new_hp_loss_min >= new_player_hp and sum_min < new_player_hp:
                fl6 |= int(TurnCalc6Flag.SUMMON_SAVES_LETHAL)
            else:
                fl6 &= ~int(TurnCalc6Flag.SUMMON_SAVES_LETHAL)
            t6_arr[t6i, TurnCalc6Col.FLAGS] = fl6
        overrides[TURN_CALC6_TABLE] = t6_arr

    return _pack_frame(frame, gvals, tables, trailer_overrides=overrides or None)


def exclude_card_select_action(
    raw_bytes: bytes,
    action_row_idx: int,
) -> bytes:
    """Exclude one selectable SELECT_CARD action on Kind.CARD_SELECT (for 2nd-choice priority rollout).

    Works on both live ObsEncoder frames (where SELECT_CARD points to Zone.CHOICE + optional Zone.PREVIEW)
    and direct Zone.DECK synthetic selection frames, preserving full schema validity.
    """
    frame = parse_frame(raw_bytes, verify_hashes=True)
    if int(frame.kind) != int(Kind.CARD_SELECT):
        raise ValueError("exclude_card_select_action requires Kind.CARD_SELECT")
    acts = frame.table(Table.ACTIONS)
    if not (0 <= action_row_idx < len(acts)) or len(acts) < 2:
        raise ValueError("cannot exclude sole or out-of-range action")
    target_act = acts[action_row_idx]
    t_cards = int(Table.CARDS)
    if int(target_act[ActionCol.VERB]) != int(Verb.SELECT_CARD) or int(target_act[ActionCol.SRC_TABLE]) != t_cards:
        raise ValueError("target action is not a SELECT_CARD card action")

    src_card_row = int(target_act[ActionCol.SRC_ROW])
    cards = frame.table(Table.CARDS)
    if not (0 <= src_card_row < len(cards)):
        raise ValueError("action SRC_ROW out of CARDS range")

    kept_acts = np.stack([acts[i].copy() for i in range(len(acts)) if i != action_row_idx], axis=0).astype("<i4", copy=False)

    # Check whether src_card_row is a Zone.CHOICE row unreferenced by any surviving action/option
    drop_cards: set[int] = set()
    if int(cards[src_card_row, CardCol.ZONE]) == int(Zone.CHOICE):
        still_used = any(
            int(kept_acts[i, ActionCol.SRC_TABLE]) == t_cards and int(kept_acts[i, ActionCol.SRC_ROW]) == src_card_row
            for i in range(len(kept_acts))
        )
        opts = frame.table(Table.OPTIONS)
        if not still_used and len(opts) > 0:
            still_used = any(
                int(opts[i, OptionCol.REF_TABLE]) == t_cards and int(opts[i, OptionCol.REF_ROW]) == src_card_row
                for i in range(len(opts))
            )
        refs_chk = frame.table(Table.REFS)
        if not still_used and len(refs_chk) > 0:
            still_used = any(
                int(refs_chk[i, RefCol.ENT_TABLE]) == t_cards and int(refs_chk[i, RefCol.ENT_ROW]) == src_card_row
                for i in range(len(refs_chk))
            )
        if not still_used:
            drop_cards.add(src_card_row)
            for ci in range(len(cards)):
                if int(cards[ci, CardCol.ZONE]) == int(Zone.PREVIEW) and int(cards[ci, CardCol.LINK_ROW]) == src_card_row:
                    drop_cards.add(ci)

    tables = [frame.table(t).copy() for t in range(N_TABLES)]
    gvals = np.array(frame.gvals, dtype="<i4", copy=True)
    tables[int(Table.ACTIONS)] = kept_acts

    if not drop_cards:
        return _pack_frame(frame, gvals, tables)

    kept_card_rows: list[np.ndarray] = []
    card_map: dict[int, int] = {}
    choice_pos_seq = 0
    for old_ci in range(len(cards)):
        if old_ci in drop_cards:
            continue
        crow = cards[old_ci].copy()
        if int(crow[CardCol.ZONE]) == int(Zone.CHOICE) and int(crow[CardCol.SEAT]) == 0 and int(crow[CardCol.POS]) >= 0:
            crow[CardCol.POS] = choice_pos_seq
            choice_pos_seq += 1
        card_map[old_ci] = len(kept_card_rows)
        kept_card_rows.append(crow)

    new_cards = (
        np.stack(kept_card_rows, axis=0).astype("<i4", copy=False)
        if kept_card_rows
        else np.zeros((0, int(N_COLS[Table.CARDS])), dtype="<i4")
    )
    for new_ci in range(len(new_cards)):
        lr = int(new_cards[new_ci, CardCol.LINK_ROW])
        if lr >= 0:
            if lr not in card_map:
                raise ValueError("broken LINK_ROW after choice exclusion")
            new_cards[new_ci, CardCol.LINK_ROW] = card_map[lr]
    tables[t_cards] = new_cards

    # Remap VARS owned by CARDS (drop deleted choice/preview vars)
    old_vars = tables[int(Table.VARS)]
    if len(old_vars) > 0:
        new_vars = []
        for vi in range(len(old_vars)):
            v = old_vars[vi].copy()
            if int(v[VarCol.OWNER_TABLE]) == t_cards:
                orow = int(v[VarCol.OWNER_ROW])
                if orow not in card_map:
                    continue
                v[VarCol.OWNER_ROW] = card_map[orow]
            new_vars.append(v)
        tables[int(Table.VARS)] = (
            np.stack(new_vars, axis=0).astype("<i4", copy=False)
            if new_vars
            else np.zeros((0, int(N_COLS[Table.VARS])), dtype="<i4")
        )

    # Remap surviving ACTIONS, OPTIONS, and REFS pointers into CARDS
    for i in range(len(kept_acts)):
        if int(kept_acts[i, ActionCol.SRC_TABLE]) == t_cards:
            sr = int(kept_acts[i, ActionCol.SRC_ROW])
            if sr not in card_map:
                raise ValueError("surviving action references dropped card row")
            kept_acts[i, ActionCol.SRC_ROW] = card_map[sr]

    opts = tables[int(Table.OPTIONS)]
    for i in range(len(opts)):
        if int(opts[i, OptionCol.REF_TABLE]) == t_cards:
            rr = int(opts[i, OptionCol.REF_ROW])
            if rr not in card_map:
                raise ValueError("option references dropped card row")
            opts[i, OptionCol.REF_ROW] = card_map[rr]

    refs = tables[int(Table.REFS)]
    if len(refs) > 0:
        kept_refs = []
        for i in range(len(refs)):
            rf = refs[i].copy()
            if int(rf[RefCol.ENT_TABLE]) == t_cards:
                er = int(rf[RefCol.ENT_ROW])
                if er not in card_map:
                    continue
                rf[RefCol.ENT_ROW] = card_map[er]
            kept_refs.append(rf)
        tables[int(Table.REFS)] = (
            np.stack(kept_refs, axis=0).astype("<i4", copy=False)
            if kept_refs
            else np.zeros((0, int(N_COLS[Table.REFS])), dtype="<i4")
        )

    return _pack_frame(frame, gvals, tables, card_map=card_map)
