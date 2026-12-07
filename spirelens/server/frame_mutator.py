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
    CostFlag,
    CreatureCol,
    CreatureKind,
    DATA_OFFSET,
    DIR_STRIDE,
    G,
    H,
    IntentCol,
    ItemZone,
    Kind,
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
    PotCalcCol,
    PotionCol,
    PowerCol,
    PubCardMetaCol,
    PubCardRowExtraCol,
    RefCol,
    RelicCol,
    STRUCT_REF_N_COLS,
    STRUCT_REF_TABLE,
    SeatCol,
    StructRefCol,
    Table,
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
) -> tuple[int, dict[str, Any]]:
    cid = vocab.id("card", card_name)
    if cid <= 1:
        raise ValueError(f"unknown card {card_name}")
    levels = catalog_cards.get(str(cid), ())
    info = next((entry for entry in levels if int(entry.get("level", -1)) == int(level)), None)
    if info is None:
        raise ValueError(f"missing catalog level {level} for {card_name}")
    if info.get("multiplayer_constraint") == "MultiplayerOnly":
        raise ValueError(f"multiplayer-only card {card_name}")
    if info.get("costs_x") or info.get("star_x"):
        raise ValueError(f"X-cost card unsupported for synthetic edit: {card_name}")
    fee = info.get("energy_cost")
    if not isinstance(fee, int) or fee < -1 or fee > 10:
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
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Construct a schema-valid CARDS row + its VARS rows from catalog metadata."""
    kw_bits = 0
    for kw in info.get("keywords", ()):
        bit = _KEYWORD_BITS.get(str(kw))
        if bit is None:
            raise ValueError(f"unsupported keyword {kw}")
        kw_bits |= bit

    star_cost = int(info.get("star_cost", -1))
    cost_flags = 0
    if star_cost >= 0:
        cost_flags |= int(CostFlag.STAR_VISIBLE)

    row = np.zeros(int(N_COLS[Table.CARDS]), dtype=np.int32)
    row[CardCol.ZONE] = int(zone)
    row[CardCol.SEAT] = 0
    row[CardCol.POS] = int(pos)
    row[CardCol.COUNT] = int(count)
    row[CardCol.CARD_ID] = int(cid)
    row[CardCol.UPGRADE_LEVEL] = int(upgrade)
    row[CardCol.ENERGY_COST] = int(info["energy_cost"])
    row[CardCol.COST_FLAGS] = int(cost_flags)
    row[CardCol.ENERGY_COST_COLOR] = 0
    row[CardCol.STAR_COST] = star_cost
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
    row[CardCol.AUX] = -1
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


def _pack_frame(
    orig: Frame,
    gvals: np.ndarray,
    tables: list[np.ndarray],
    *,
    card_map: dict[int, int] | None = None,
    relic_map: dict[int, int] | None = None,
    potion_map: dict[int, int] | None = None,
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
            if tid == STRUCT_REF_TABLE and nc == STRUCT_REF_N_COLS and nr > 0 and (card_map is not None or relic_map is not None or potion_map is not None):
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
                    arr = np.stack(kept, axis=0).astype("<i4", copy=False)
                    ord_pce = np.lexsort((
                        arr[:, int(PubCardRowExtraCol.MAD_SCIENCE_RIDER)],
                        arr[:, int(PubCardRowExtraCol.MAD_SCIENCE_CARD_TYPE)],
                        arr[:, int(PubCardRowExtraCol.OWNER_CARD_ROW)],
                    ))
                    arr = np.ascontiguousarray(arr[ord_pce], dtype="<i4")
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

    # Separate Zone.DECK (seat 0, pos == -1) so we merge identical content keys & sort strictly ascending.
    deck_by_key: dict[tuple[int, ...], tuple[int | None, np.ndarray, list[np.ndarray]]] = {}
    other_entries: list[tuple[int | None, np.ndarray, list[np.ndarray]]] = []
    merged_map_extra: dict[int, tuple[int, ...]] = {}

    for old_idx, row, vrows in card_entries:
        if int(row[CardCol.COUNT]) <= 0:
            continue
        if int(row[CardCol.ZONE]) == int(Zone.DECK) and int(row[CardCol.SEAT]) == 0 and int(row[CardCol.POS]) == -1:
            v_arr = np.stack(vrows, axis=0) if vrows else None
            ckey = card_content_key(row, v_arr)
            if ckey in deck_by_key:
                prev_old, prev_row, prev_vrows = deck_by_key[ckey]
                prev_row[CardCol.COUNT] = int(prev_row[CardCol.COUNT]) + int(row[CardCol.COUNT])
                if old_idx is not None:
                    merged_map_extra[old_idx] = ckey
            else:
                deck_by_key[ckey] = (old_idx, row.copy(), [v.copy() for v in vrows])
        else:
            other_entries.append((old_idx, row.copy(), [v.copy() for v in vrows]))

    sorted_deck = sorted(deck_by_key.items(), key=lambda kv: kv[0])
    final_entries: list[tuple[int | None, np.ndarray, list[np.ndarray]]] = []
    ckey_to_new_idx: dict[tuple[int, ...], int] = {}
    for ckey, entry in sorted_deck:
        ckey_to_new_idx[ckey] = len(final_entries)
        final_entries.append(entry)
    final_entries.extend(other_entries)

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
    entries = _extract_card_entries(frame)
    total_added = 0
    for card_name, upgrade, count in additions:
        if count <= 0:
            continue
        cid, info = _lookup_card_level(catalog_cards, vocab, card_name, upgrade)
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
        or _card_has_unsafe_metadata(frame, remove_row_idx)
        or int(target[CardCol.COUNT]) < count
        or count <= 0
    ):
        raise ValueError("unsupported deck replacement row")

    cid, info = _lookup_card_level(catalog_cards, vocab, add_card_name, add_upgrade)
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
    # Verify both level 0 and level 1 exist cleanly in catalog and printed vars match current row.
    _, info0 = _lookup_card_level(catalog_cards, vocab, card_name, 0)
    cid1, info1 = _lookup_card_level(catalog_cards, vocab, card_name, 1)
    if int(info0.get("max_upgrade_level", 0)) < 1:
        raise ValueError(f"card {card_name} is not upgradable")

    entries = _extract_card_entries(frame)
    old_i, row, old_vrows = entries[card_row_idx]
    # Verify current card's printed vars/cost are standard (not dynamically modified).
    expected_row0, expected_vrows0 = _build_card_row_and_vars(
        vocab, cid1, info0, zone=zone, pos=int(row[CardCol.POS]), count=int(row[CardCol.COUNT]), upgrade=0
    )
    if (
        int(row[CardCol.ENERGY_COST]) != int(expected_row0[CardCol.ENERGY_COST])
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
        vocab, cid1, info1, zone=zone, pos=int(row[CardCol.POS]), count=n_upg, upgrade=1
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
        vocab, cid, info, zone=int(Zone.OFFER), pos=int(target[CardCol.POS]), count=1, upgrade=new_upgrade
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


def remove_deck_cards(raw_bytes: bytes, remove_row_idx: int, *, count: int = 1) -> bytes:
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
    if int(target[CardCol.COUNT]) == count:
        # Check if any ACTION / OPTION / REF points directly at this deck row
        t_cards = int(Table.CARDS)
        acts = frame.table(Table.ACTIONS)
        if len(acts) > 0 and bool(((acts[:, ActionCol.SRC_TABLE] == t_cards) & (acts[:, ActionCol.SRC_ROW] == remove_row_idx)).any()):
            raise ValueError("cannot remove deck card referenced by an active action")
        opts = frame.table(Table.OPTIONS)
        if len(opts) > 0 and bool(((opts[:, OptionCol.REF_TABLE] == t_cards) & (opts[:, OptionCol.REF_ROW] == remove_row_idx)).any()):
            raise ValueError("cannot remove deck card referenced by an option")
    entries = _extract_card_entries(frame)
    old_i, row, vrows = entries[remove_row_idx]
    row[CardCol.COUNT] = int(row[CardCol.COUNT]) - int(count)
    entries[remove_row_idx] = (old_i, row, vrows)
    return _rewrite_cards_and_vars(frame, entries, deck_count_delta=-int(count))


def remove_deck_card_by_id(raw_bytes: bytes, target_card_id: int, *, count: int = 1) -> bytes | None:
    """Remove ``count`` copies of the first matching owned Zone.DECK card cleanly."""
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
    elif ref_t < 0:
        # Card removal service: remove 1 basic Strike/Defend if available, then rebuild legality.
        f_cur = parse_frame(cur, verify_hashes=True)
        cards = f_cur.table(Table.CARDS)
        rm_idx = -1
        for i in range(len(cards)):
            if int(cards[i, CardCol.ZONE]) == int(Zone.DECK) and int(cards[i, CardCol.SEAT]) == 0 and int(cards[i, CardCol.POS]) == -1:
                nm = vocab.name("card", int(cards[i, CardCol.CARD_ID]))
                if nm.startswith(("STRIKE", "DEFEND")):
                    rm_idx = i
                    break
        if rm_idx >= 0:
            try:
                cur = remove_deck_cards(cur, rm_idx, count=1)
                cur = rebuild_shop_legality(cur, vocab, new_gold=new_gold)
            except ValueError:
                pass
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


def mutate_map_node_type(
    raw_bytes: bytes,
    vocab: Any,
    node_row_idx: int,
    new_point_type_name: str,
) -> bytes:
    """Mutate MapNodeCol.POINT_TYPE on an unvisited non-boss downstream map node (for route node-masking ablation)."""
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
    return _pack_frame(frame, gvals, tables)


def mutate_combat_state(
    raw_bytes: bytes,
    *,
    player_hp: int | None = None,
    player_energy: int | None = None,
    enemy_row: int | None = None,
    enemy_hp: int | None = None,
    intent_dmg_delta: int | None = None,
) -> bytes:
    """Mutate public combat scalars (player HP/energy, enemy HP, or enemy attack intent DMG_SEAT0) with full validation."""
    frame = parse_frame(raw_bytes, verify_hashes=True)
    if int(frame.kind) != int(Kind.COMBAT):
        raise ValueError("mutate_combat_state requires Kind.COMBAT")
    tables = [frame.table(t).copy() for t in range(N_TABLES)]
    gvals = np.array(frame.gvals, dtype="<i4", copy=True)
    seats = tables[int(Table.SEATS)]
    creatures = tables[int(Table.CREATURES)]
    intents = tables[int(Table.INTENTS)]

    if player_hp is not None and len(seats) > 0:
        max_hp = max(1, int(seats[0, SeatCol.MAX_HP]))
        clamped = max(1, min(max_hp, int(player_hp)))
        seats[0, SeatCol.HP] = clamped
        p_crow = int(seats[0, SeatCol.CREATURE_ROW])
        if 0 <= p_crow < len(creatures):
            creatures[p_crow, CreatureCol.HP] = clamped
            creatures[p_crow, CreatureCol.HP_DISPLAY] = clamped

    if player_energy is not None and len(seats) > 0:
        seats[0, SeatCol.ENERGY] = max(0, min(20, int(player_energy)))

    if enemy_row is not None and enemy_hp is not None:
        if not (0 <= enemy_row < len(creatures)) or int(creatures[enemy_row, CreatureCol.KIND]) != int(CreatureKind.ENEMY):
            raise ValueError("enemy_row is not an enemy creature")
        emax = max(1, int(creatures[enemy_row, CreatureCol.MAX_HP]))
        ehp = max(1, min(emax, int(enemy_hp)))
        creatures[enemy_row, CreatureCol.HP] = ehp
        creatures[enemy_row, CreatureCol.HP_DISPLAY] = ehp

    if intent_dmg_delta is not None and len(intents) > 0:
        changed = False
        for i in range(len(intents)):
            dmg = int(intents[i, IntentCol.DMG_SEAT0])
            if dmg > 0:
                intents[i, IntentCol.DMG_SEAT0] = max(0, dmg + int(intent_dmg_delta))
                changed = True
        if not changed:
            raise ValueError("combat frame has no attacking enemy intent to adjust")

    return _pack_frame(frame, gvals, tables)
