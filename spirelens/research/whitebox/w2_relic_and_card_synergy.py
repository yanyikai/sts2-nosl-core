#!/usr/bin/env python3
"""W2-05: Full 273/Class Singleplayer Relic Dual-Tag 3-Track White-Box Dissection,
80x273 Card-Relic Causal Synergy Matrix, and 200-Run Stratified 80x80 Card-Card Synergy Matrix.

Implements Section 3 & W2-05 of docs/spirelens-whitebox-v2-optimization-plan.md:
  1. Covers 100% of reachable singleplayer relics per class (265 shared + 8 class-exclusive = 273 relics/class;
     excluding #54 CIRCLET, #66 DEPRECATED_RELIC, #155 MASSIVE_SCROLL) under the 5x3 dual-tag protocol:
       - source_tag in {ancient_boss, shop_exclusive, regular_drop, event_special, starter} (+ is_class_exclusive)
       - eval_mode_tag in {aura_combat_deck, instant_on_pickup (exact 74 = 51 catalog + 23 pure 'Upon pickup' Ancient), macro_rule_economy}
  2. Track 1 (Intrinsic Selection Bias): `ids.weight[relic_off + vid] = 0` forward differential on `tier12k`
     real relic-offer frames (SHOP / TREASURE / EVENT / BUNDLE / REWARD) + schema-valid OFFER-swap anchors
     so 273/273 relics per class have empirical `learned_relic_id_premium`.
  3. Track 2 (200-Run Stratified Anchors — Aura R_{c,r} vs Instant Post-Pickup Virtual Mutation):
       - Stratified 200 distinct-run CARD_REWARD anchors across Act 1 / Act 2 / Act 3 (`<= 1` anchor per run).
       - Cyclic balanced 3-card offer templates (`T = 4` triplets/anchor -> ~30 distinct runs per (c, r) and (c1, c2) cell).
       - `aura_combat_deck` (and non-instant `macro_rule_economy`): schema-validated `Table.RELICS` injection ->
         `80 x 273` `card_relic_matrix` R_{c,r} + `delta_pwin_logit`.
       - `instant_on_pickup` (exact 74 = 51 `has_upon_pickup_effect == True` + 23 pure 'Upon pickup' Ancient relics): NEVER injects empty post-pickup shell
         for R_{c,r} (`is_instant_pickup = True`, `card_relic_matrix[:, r] = 0.0`); simulates post-pickup virtual
         state mutation (HP / MaxHP / Gold / PotionSlots / Upgrade / Remove / Copy / AddCard / AddPotion) across
         200 anchor frames -> Slot-1 `delta_pwin_logit` & RadarNet `-delta_risk` -> `instant_net_gain`.
  4. Track 3 (`macro_rule_economy` Causal Turn Vector): injects macro/economy relics on stratified `MAP / SHOP / REST`
     anchors (synchronizing `PUB_MAP_NODE_ODDS` for `JUZU_BRACELET` and shop prices via `rebuild_shop_legality`
     for `MEMBERSHIP_CARD` / `THE_COURIER` / `SMILING_MASK`) -> `macro_turn_score`.
  5. Upgraded 200-Run `80 x 80` Card-Card Synergy Matrix (`synergy_causal_<CHAR>.npz`, subtracting neutral Strike/Defend
     addition control).
  6. Hard Gates:
       - 273/273 relics & 80/80 cards 100% covered per class;
       - 100% of mutated binary frames pass `check_frame(parse_frame(raw, verify_hashes=True))`;
       - Combined `.npz` compressed size (`relic_synergy_causal_<CHAR>.npz` + `synergy_causal_<CHAR>.npz`) < 450 KiB/class.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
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
RELIC_EXCLUDED_SINGLEPLAYER_IDS = frozenset({"CIRCLET", "DEPRECATED_RELIC", "MASSIVE_SCROLL"})

_BBCODE_TAG_RE = re.compile(r"\[/?[a-zA-Z0-9_=#]+\]")
_MACRO_RELIC_TEXT_RE = re.compile(
    r"Rest Site|Merchant|\bShop\b|\bGold\b|\?\s*room|Unknown\s*room|card reward|"
    r"Elites? drop|Potions? always appear|Whenever you Rest|Whenever you add a|Whenever you enter a",
    re.IGNORECASE,
)
_COMBAT_RELIC_TEXT_RE = re.compile(
    r"start of (?:each|your|\d+\w*) (?:combat|turn)|end of your turn|"
    r"Whenever you (?:play|discard|Exhaust|draw|shuffle|lose HP in combat|apply|Dislodge)|"
    r"Whenever Osty|deal double damage|Block is not removed|persists across turns",
    re.IGNORECASE,
)
_EXPLICIT_MACRO_RELIC_IDS = frozenset({
    "JUZU_BRACELET", "TINY_CHEST", "MEMBERSHIP_CARD", "THE_COURIER", "SMILING_MASK",
    "MEAL_TICKET", "MAW_BANK", "GOLDEN_IDOL", "AMETHYST_AUBERGINE", "BOWLER_HAT",
    "DRAGON_FRUIT", "ECTOPLASM", "SOZU", "SHOVEL", "REGAL_PILLOW", "PEACE_PIPE",
    "GIRYA", "DREAM_CATCHER", "STONE_HUMIDIFIER", "TINY_MAILBOX", "ETERNAL_FEATHER",
    "VENERABLE_TEA_SET", "FAKE_VENERABLE_TEA_SET", "BLACK_STAR", "WHITE_STAR",
    "WHITE_BEAST_STATUE", "DRIFTWOOD", "DINGY_RUG", "WING_CHARM", "MOLTEN_EGG",
    "TOXIC_EGG", "FROZEN_EGG", "BOOK_OF_FIVE_RINGS", "BING_BONG", "WAR_HAMMER",
    "WONGOS_MYSTERY_TICKET", "SWORD_OF_STONE", "FUR_COAT", "SILKEN_TRESS",
})
_HYBRID_ONGOING_UPON_PICKUP_IDS = frozenset({
    "BIIIG_HUG", "FUR_COAT", "SILKEN_TRESS",
})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def classify_relic_dual_tags(relic_id: str, relic_meta: dict[str, Any] | None) -> tuple[str, bool, str]:
    rm = relic_meta or {}
    rarity = str(rm.get("rarity") or "")
    is_cls = rm.get("character") is not None and str(rm.get("character") or "") != ""
    if rarity == "Ancient":
        source_tag = "ancient_boss"
    elif rarity == "Shop":
        source_tag = "shop_exclusive"
    elif rarity == "Event":
        source_tag = "event_special"
    elif rarity == "Starter":
        source_tag = "starter"
    else:
        source_tag = "regular_drop"

    txt = _BBCODE_TAG_RE.sub("", str(rm.get("text") or "")).strip()
    is_pure_text_upon_pickup = (
        txt.lower().startswith("upon pickup")
        and relic_id not in _HYBRID_ONGOING_UPON_PICKUP_IDS
    )
    if bool(rm.get("has_upon_pickup_effect", False)) or is_pure_text_upon_pickup:
        eval_mode_tag = "instant_on_pickup"
    elif relic_id in _EXPLICIT_MACRO_RELIC_IDS:
        eval_mode_tag = "macro_rule_economy"
    else:
        if txt and _MACRO_RELIC_TEXT_RE.search(txt) and not _COMBAT_RELIC_TEXT_RE.search(txt):
            eval_mode_tag = "macro_rule_economy"
        else:
            eval_mode_tag = "aura_combat_deck"
    return source_tag, bool(is_cls), eval_mode_tag


def add_owned_relic_binary(
    raw_bytes: bytes,
    vocab: Any,
    fm: Any,
    schema_mod: Any,
    proto_mod: Any,
    relic_name: str,
    counter: int = -1,
) -> bytes:
    """Insert an owned seat-0 relic into Table.RELICS before any OFFER rows, remapping all pointers & checking hashes."""
    frame = proto_mod.parse_frame(raw_bytes, verify_hashes=True)
    rid = vocab.id("relic", relic_name)
    if rid <= 1:
        raise ValueError(f"Unknown relic {relic_name}")

    Table = schema_mod.Table
    RelicCol = schema_mod.RelicCol
    ItemZone = schema_mod.ItemZone
    VarCol = schema_mod.VarCol
    ActionCol = schema_mod.ActionCol
    OptionCol = schema_mod.OptionCol
    RefCol = schema_mod.RefCol
    N_TABLES = schema_mod.N_TABLES
    N_COLS = schema_mod.N_COLS

    t_relics = int(Table.RELICS)
    relics = frame.table(Table.RELICS)
    # If already owned by seat 0, return validated original frame
    for i in range(len(relics)):
        if (
            int(relics[i, RelicCol.ZONE]) == int(ItemZone.OWNED)
            and int(relics[i, RelicCol.SEAT]) == 0
            and int(relics[i, RelicCol.RELIC_ID]) == int(rid)
        ):
            return raw_bytes

    tables = [frame.table(t).copy() for t in range(N_TABLES)]
    gvals = np.array(frame.gvals, dtype="<i4", copy=True)

    new_rows: list[np.ndarray] = []
    relic_map: dict[int, int] = {}
    inserted = False
    owned_pos = 0

    def _make_new_relic_row(pos_val: int) -> np.ndarray:
        nr = np.zeros(int(N_COLS[Table.RELICS]), dtype="<i4")
        nr[RelicCol.SEAT] = 0
        nr[RelicCol.ZONE] = int(ItemZone.OWNED)
        nr[RelicCol.POS] = int(pos_val)
        nr[RelicCol.RELIC_ID] = int(rid)
        nr[RelicCol.COUNTER] = int(counter)
        nr[RelicCol.STATUS] = 0
        nr[RelicCol.FLAGS] = 0
        nr[RelicCol.VAR_OFF] = -1
        nr[RelicCol.VAR_CNT] = 0
        return nr

    for old_i in range(len(relics)):
        r = relics[old_i].copy()
        is_owned_s0 = int(r[RelicCol.ZONE]) == int(ItemZone.OWNED) and int(r[RelicCol.SEAT]) == 0
        if is_owned_s0:
            r[RelicCol.POS] = owned_pos
            owned_pos += 1
        elif not inserted:
            new_rows.append(_make_new_relic_row(owned_pos))
            inserted = True
        relic_map[old_i] = len(new_rows)
        new_rows.append(r)

    if not inserted:
        new_rows.append(_make_new_relic_row(owned_pos))

    tables[t_relics] = np.stack(new_rows, axis=0).astype("<i4", copy=False)

    # Remap VARS, ACTIONS, OPTIONS, REFS pointing to shifted Table.RELICS rows
    old_vars = tables[int(Table.VARS)]
    if len(old_vars) > 0:
        for i in range(len(old_vars)):
            if int(old_vars[i, VarCol.OWNER_TABLE]) == t_relics:
                orow = int(old_vars[i, VarCol.OWNER_ROW])
                if orow in relic_map:
                    old_vars[i, VarCol.OWNER_ROW] = relic_map[orow]

    acts = tables[int(Table.ACTIONS)]
    for i in range(len(acts)):
        if int(acts[i, ActionCol.SRC_TABLE]) == t_relics:
            sr = int(acts[i, ActionCol.SRC_ROW])
            if sr in relic_map:
                acts[i, ActionCol.SRC_ROW] = relic_map[sr]

    opts = tables[int(Table.OPTIONS)]
    for i in range(len(opts)):
        if int(opts[i, OptionCol.REF_TABLE]) == t_relics:
            rr = int(opts[i, OptionCol.REF_ROW])
            if rr in relic_map:
                opts[i, OptionCol.REF_ROW] = relic_map[rr]

    refs = tables[int(Table.REFS)]
    for i in range(len(refs)):
        if int(refs[i, RefCol.ENT_TABLE]) == t_relics:
            er = int(refs[i, RefCol.ENT_ROW])
            if er in relic_map:
                refs[i, RefCol.ENT_ROW] = relic_map[er]

    return fm._pack_frame(frame, gvals, tables, relic_map=relic_map)


def swap_offer_relic_binary(
    raw_bytes: bytes,
    vocab: Any,
    fm: Any,
    schema_mod: Any,
    proto_mod: Any,
    offer_relic_row: int,
    new_relic_name: str,
    counter: int = -1,
) -> bytes:
    """Swap an ItemZone.OFFER relic row to `new_relic_name`, dropping stale relic VARS & PUB_CARD_META cleanly."""
    frame = proto_mod.parse_frame(raw_bytes, verify_hashes=True)
    rid = vocab.id("relic", new_relic_name)
    if rid <= 1:
        raise ValueError(f"Unknown relic {new_relic_name}")

    Table = schema_mod.Table
    RelicCol = schema_mod.RelicCol
    ItemZone = schema_mod.ItemZone
    VarCol = schema_mod.VarCol
    N_TABLES = schema_mod.N_TABLES
    N_COLS = schema_mod.N_COLS

    t_relics = int(Table.RELICS)
    relics = frame.table(Table.RELICS)
    if not (0 <= offer_relic_row < len(relics)) or int(relics[offer_relic_row, RelicCol.ZONE]) != int(ItemZone.OFFER):
        raise ValueError("Target relic row is not an OFFER relic")

    tables = [frame.table(t).copy() for t in range(N_TABLES)]
    gvals = np.array(frame.gvals, dtype="<i4", copy=True)
    tables[t_relics][offer_relic_row, RelicCol.RELIC_ID] = int(rid)
    tables[t_relics][offer_relic_row, RelicCol.COUNTER] = int(counter)
    tables[t_relics][offer_relic_row, RelicCol.STATUS] = 0
    tables[t_relics][offer_relic_row, RelicCol.FLAGS] = 0

    # Drop any Table.VARS owned by this swapped offer relic row
    old_vars = tables[int(Table.VARS)]
    if len(old_vars) > 0:
        kept_v = [
            old_vars[i].copy()
            for i in range(len(old_vars))
            if not (int(old_vars[i, VarCol.OWNER_TABLE]) == t_relics and int(old_vars[i, VarCol.OWNER_ROW]) == offer_relic_row)
        ]
        tables[int(Table.VARS)] = (
            np.stack(kept_v, axis=0).astype("<i4", copy=False)
            if kept_v
            else np.zeros((0, int(N_COLS[Table.VARS])), dtype="<i4")
        )
    # Pass relic_map excluding offer_relic_row only for PUB_CARD_META/STRUCT_REF cleanup? No, keep identity map
    # unless PUB_CARD_META/STRUCT_REF pointed to offer_relic_row.
    overrides: dict[int, np.ndarray] = {}
    if frame.pub_card_meta is not None and len(frame.pub_card_meta) > 0:
        PubCardMetaCol = schema_mod.PubCardMetaCol
        pcm = frame.pub_card_meta
        kept_pcm = [
            pcm[i].copy()
            for i in range(len(pcm))
            if not (int(pcm[i, PubCardMetaCol.OWNER_TABLE]) == t_relics and int(pcm[i, PubCardMetaCol.OWNER_ROW]) == offer_relic_row)
        ]
        overrides[schema_mod.PUB_CARD_META_TABLE] = (
            np.stack(kept_pcm, axis=0).astype("<i4", copy=False)
            if kept_pcm
            else np.zeros((0, schema_mod.PUB_CARD_META_N_COLS), dtype="<i4")
        )
    if frame.struct_refs is not None and len(frame.struct_refs) > 0:
        StructRefCol = schema_mod.StructRefCol
        sr = frame.struct_refs
        kept_sr = [
            sr[i].copy()
            for i in range(len(sr))
            if not (int(sr[i, StructRefCol.OWNER_TABLE]) == t_relics and int(sr[i, StructRefCol.OWNER_ROW]) == offer_relic_row)
        ]
        overrides[schema_mod.STRUCT_REF_TABLE] = (
            np.stack(kept_sr, axis=0).astype("<i4", copy=False)
            if kept_sr
            else np.zeros((0, schema_mod.STRUCT_REF_N_COLS), dtype="<i4")
        )
    return fm._pack_frame(frame, gvals, tables, trailer_overrides=overrides or None)


def apply_juzu_bracelet_map_binary(
    raw_bytes: bytes,
    vocab: Any,
    fm: Any,
    schema_mod: Any,
    proto_mod: Any,
    counter: int = -1,
) -> bytes:
    """Inject JUZU_BRACELET on Kind.MAP and zero out Unknown-room monster/elite odds in PUB_RUN & PUB_MAP_NODE_ODDS."""
    cur_b = add_owned_relic_binary(raw_bytes, vocab, fm, schema_mod, proto_mod, "JUZU_BRACELET", counter=counter)
    frame = proto_mod.parse_frame(cur_b, verify_hashes=True)
    tables = [frame.table(t).copy() for t in range(schema_mod.N_TABLES)]
    gvals = np.array(frame.gvals, dtype="<i4", copy=True)
    overrides: dict[int, np.ndarray] = {}

    if frame.pub_run is not None and len(frame.pub_run) > 0:
        PubRunCol = schema_mod.PubRunCol
        pr = frame.pub_run.copy()
        freed = int(pr[0, PubRunCol.UNK_PROB_MONSTER]) + int(pr[0, PubRunCol.UNK_PROB_ELITE])
        pr[0, PubRunCol.UNK_PROB_MONSTER] = 0
        pr[0, PubRunCol.UNK_PROB_ELITE] = 0
        pr[0, PubRunCol.UNK_PROB_EVENT] = int(pr[0, PubRunCol.UNK_PROB_EVENT]) + freed
        overrides[schema_mod.PUB_RUN_TABLE] = pr

    if frame.pub_map_node_odds is not None and len(frame.pub_map_node_odds) > 0:
        PubMapNodeOddsCol = schema_mod.PubMapNodeOddsCol
        PubMapNodeOddsFlag = schema_mod.PubMapNodeOddsFlag
        pmno = frame.pub_map_node_odds.copy()
        for ri in range(len(pmno)):
            freed = int(pmno[ri, PubMapNodeOddsCol.PROB_MONSTER]) + int(pmno[ri, PubMapNodeOddsCol.PROB_ELITE])
            pmno[ri, PubMapNodeOddsCol.PROB_MONSTER] = 0
            pmno[ri, PubMapNodeOddsCol.PROB_ELITE] = 0
            pmno[ri, PubMapNodeOddsCol.PROB_EVENT] = int(pmno[ri, PubMapNodeOddsCol.PROB_EVENT]) + freed
            pmno[ri, PubMapNodeOddsCol.FLAGS] = int(pmno[ri, PubMapNodeOddsCol.FLAGS]) | int(
                PubMapNodeOddsFlag.BLACKLIST_MONSTER | PubMapNodeOddsFlag.BLACKLIST_ELITE
            )
        overrides[schema_mod.PUB_MAP_NODE_ODDS_TABLE] = pmno

    return fm._pack_frame(frame, gvals, tables, trailer_overrides=overrides or None)


def apply_instant_pickup_binary_and_public(
    raw_bytes: bytes,
    pub_state: dict[str, Any],
    relic_id: str,
    relic_meta: dict[str, Any],
    vocab: Any,
    cat_cards: dict[str, list[dict[str, Any]]],
    fm: Any,
    schema_mod: Any,
    proto_mod: Any,
    radar_eng: Any,
    apply_upon_pickup_fn: Any,
    edit_deck_fn: Any,
    upgrade_card_fn: Any,
    init_counter_fn: Any,
    role: str,
    rare_card_fallback: str,
    common_pot_fallback: str,
) -> tuple[bytes, dict[str, Any]]:
    """Synchronously mutate BOTH the binary OBS frame (passing check_frame) and public state dict for all 51
    `instant_on_pickup` (`has_upon_pickup_effect == True`) relics according to `catalog.json` vars & text."""
    Table = schema_mod.Table
    SeatCol = schema_mod.SeatCol
    CardCol = schema_mod.CardCol
    Zone = schema_mod.Zone
    N_TABLES = schema_mod.N_TABLES

    cnt_init = int(init_counter_fn(relic_id))
    cur_b = add_owned_relic_binary(raw_bytes, vocab, fm, schema_mod, proto_mod, relic_id, counter=cnt_init)
    vst, _note, was_sim = apply_upon_pickup_fn(pub_state, relic_id, radar_eng, price=0, lang="en")
    if not was_sim:
        vst = dict(pub_state)
        vst["relics"] = sorted(list(pub_state.get("relics", [])) + [[relic_id, cnt_init]], key=lambda x: (x[0], x[1]))

    vd = relic_meta.get("vars") or {}
    txt = str(relic_meta.get("text") or "").lower()

    def _vint(k: str) -> int:
        v = vd.get(k)
        return int(v.get("base", 0) or 0) if isinstance(v, dict) else 0

    # Derive scalar deltas from catalog vars/text when not already covered by `apply_upon_pickup_relic_state`
    if not was_sim:
        mhp_gain = _vint("MaxHp")
        mhp_loss = _vint("MaxHpLoss")
        if "lose" in txt and "max hp" in txt and mhp_gain > 0 and mhp_loss == 0:
            mhp_loss = mhp_gain
            mhp_gain = 0
        hp_heal = _vint("Heal")
        hp_loss = _vint("HpLoss")
        gold_gain = _vint("Gold")
        pot_slots_gain = _vint("PotionSlots")
        energy_gain = _vint("Energy") if ("max energy" in txt or "energy at the start of each turn" in txt) else 0
        cards_var = _vint("Cards")
        potions_var = _vint("Potions")

        cur_hp = max(1, int(vst.get("hp", 70)))
        max_hp = max(1, int(vst.get("max_hp", 80)))
        if "lose all gold" in txt:
            vst["gold"] = 0
        elif gold_gain > 0:
            vst["gold"] = max(0, int(vst.get("gold", 0)) + gold_gain)

        if mhp_gain > 0 or mhp_loss > 0:
            new_mhp = max(1, max_hp + mhp_gain - mhp_loss)
            vst["max_hp"] = new_mhp
            cur_hp = min(new_mhp, cur_hp + mhp_gain)
        if "heal all" in txt or "full hp" in txt or "heal to full" in txt:
            cur_hp = int(vst["max_hp"])
        elif hp_heal > 0:
            cur_hp = min(int(vst["max_hp"]), cur_hp + hp_heal)
        if hp_loss > 0 and cur_hp > hp_loss:
            cur_hp = cur_hp - hp_loss
        vst["hp"] = max(1, min(int(vst["max_hp"]), cur_hp))

        if pot_slots_gain > 0:
            vst["potion_slots"] = int(vst.get("potion_slots", 2)) + pot_slots_gain
        if energy_gain > 0 and "upon pickup" in txt:
            vst["max_energy"] = min(8, int(vst.get("max_energy", 3)) + energy_gain)

        # Deck mutations for transform / Pandora / Astrolabe / Orrery / Calling Bell / Cursed / Enchant / Upgrade / Remove
        deck_cur = [list(x) for x in vst.get("deck", [])]
        strike_nm, defend_nm = BASIC_NEUTRALS_BY_CHAR[role]
        if "pandora" in relic_id.lower() or ("transform all" in txt and "strike" in txt):
            n_basic = sum(int(x[3]) for x in deck_cur if str(x[0]) in (strike_nm, defend_nm))
            deck_cur = [x for x in deck_cur if str(x[0]) not in (strike_nm, defend_nm)]
            if n_basic > 0 and rare_card_fallback:
                deck_cur = edit_deck_fn(deck_cur, add_cards=[(rare_card_fallback, 0, min(4, n_basic))])
        elif "astrolabe" in relic_id.lower() or ("transform" in txt and ("upgrade" in txt or "starter" in txt or "strike" in txt or "maul" in txt)):
            rem_n = min(max(1, cards_var), max(1, sum(int(x[3]) for x in deck_cur if str(x[0]) in (strike_nm, defend_nm))))
            removed_actual = 0
            for _ in range(rem_n):
                if any(str(x[0]) == strike_nm and int(x[3]) > 0 for x in deck_cur):
                    deck_cur = edit_deck_fn(deck_cur, remove_cards=[(strike_nm, 0, 1)])
                    removed_actual += 1
                elif any(str(x[0]) == defend_nm and int(x[3]) > 0 for x in deck_cur):
                    deck_cur = edit_deck_fn(deck_cur, remove_cards=[(defend_nm, 0, 1)])
                    removed_actual += 1
            if removed_actual > 0 and rare_card_fallback:
                deck_cur = edit_deck_fn(deck_cur, add_cards=[(rare_card_fallback, 1 if "upgrade" in txt else 0, removed_actual)])
        elif "upgrade" in txt and (cards_var > 0 or "upgrade a card" in txt):
            target_up = max(1, cards_var)
            up_done = 0
            for cname, upg, ench, cnt in list(deck_cur):
                if up_done >= target_up:
                    break
                if int(upg) == 0 and str(cname) in radar_eng.upgradable_cards:
                    deck_cur = upgrade_card_fn(deck_cur, str(cname), upg=0, ench=str(ench or ""))
                    up_done += 1
        elif "remove" in txt and cards_var > 0:
            for _ in range(min(3, cards_var)):
                if any(str(x[0]) == strike_nm and int(x[3]) > 0 for x in deck_cur):
                    deck_cur = edit_deck_fn(deck_cur, remove_cards=[(strike_nm, 0, 1)])
                elif any(str(x[0]) == defend_nm and int(x[3]) > 0 for x in deck_cur):
                    deck_cur = edit_deck_fn(deck_cur, remove_cards=[(defend_nm, 0, 1)])
        elif ("card reward" in txt or "add" in txt or "obtain" in txt or "choose" in txt) and rare_card_fallback and ("card" in txt or "pack" in txt):
            n_add = max(1, min(3, cards_var if cards_var > 0 else 1))
            if "curse" not in txt:
                deck_cur = edit_deck_fn(deck_cur, add_cards=[(rare_card_fallback, 0, n_add)])
        vst["deck"] = deck_cur

        if ("potion" in txt and (potions_var > 0 or "brew" in txt or "fill" in txt)) and common_pot_fallback:
            p_slots = int(vst.get("potion_slots", 2))
            cur_p = list(vst.get("potions", []))
            while len(cur_p) < p_slots:
                cur_p.append(common_pot_fallback)
            vst["potions"] = cur_p

    # Apply synchronized seat scalars (MAX_HP, HP, GOLD, POTION_SLOTS, MAX_ENERGY) to `cur_b`
    fr_s = proto_mod.parse_frame(cur_b, verify_hashes=True)
    t_s = [fr_s.table(t).copy() for t in range(N_TABLES)]
    g_s = np.array(fr_s.gvals, dtype="<i4", copy=True)
    seats = t_s[int(Table.SEATS)]
    if len(seats) > 0:
        new_mhp_b = max(1, int(vst.get("max_hp", int(seats[0, SeatCol.MAX_HP]))))
        new_hp_b = max(1, min(new_mhp_b, int(vst.get("hp", int(seats[0, SeatCol.HP])))))
        seats[0, SeatCol.MAX_HP] = new_mhp_b
        seats[0, SeatCol.HP] = new_hp_b
        seats[0, SeatCol.GOLD] = max(0, int(vst.get("gold", int(seats[0, SeatCol.GOLD]))))
        seats[0, SeatCol.POTION_SLOTS] = max(0, int(vst.get("potion_slots", int(seats[0, SeatCol.POTION_SLOTS]))))
        seats[0, SeatCol.MAX_ENERGY] = max(1, min(10, int(vst.get("max_energy", int(seats[0, SeatCol.MAX_ENERGY])))))
    cur_b = fm._pack_frame(fr_s, g_s, t_s)

    # Synchronize deck additions/removals/upgrades on `cur_b` where schema-supported (clean fallback if X-cost/special)
    orig_cnts: dict[tuple[str, int], int] = defaultdict(int)
    new_cnts: dict[tuple[str, int], int] = defaultdict(int)
    for c, u, _e, n in pub_state.get("deck", []):
        orig_cnts[(str(c), int(u))] += int(n)
    for c, u, _e, n in vst.get("deck", []):
        new_cnts[(str(c), int(u))] += int(n)

    for (cn, up), n0 in orig_cnts.items():
        diff = n0 - new_cnts.get((cn, up), 0)
        if diff > 0:
            cid_v = vocab.id("card", cn)
            if cid_v > 1:
                for _ in range(diff):
                    nxt_b = fm.remove_deck_card_by_id(cur_b, cid_v, count=1, upgrade_level=up)
                    if nxt_b is not None:
                        cur_b = nxt_b
    for (cn, up), n1 in new_cnts.items():
        diff = n1 - orig_cnts.get((cn, up), 0)
        if diff > 0:
            try:
                cur_b = fm.add_deck_cards(cur_b, vocab, cat_cards, [(cn, min(1, up), diff)])
            except ValueError:
                pass

    # Add potions if vst gained potions
    n_p0 = len(pub_state.get("potions", []))
    for p_nm in vst.get("potions", [])[n_p0:]:
        try:
            cur_b = fm.add_owned_potion(cur_b, vocab, str(p_nm))
        except ValueError:
            break

    proto_mod.check_frame(proto_mod.parse_frame(cur_b, verify_hashes=True))
    return cur_b, vst


def _role_worker(args_tuple: tuple[Any, ...]) -> dict[str, Any]:
    (
        role,
        base_str,
        out_str,
        lens_ro_str,
        radar_models_str,
        tier_subdir,
        threads_per_role,
        n_anchors_target,
        triplets_per_anchor,
    ) = args_tuple

    tpw = str(max(1, int(threads_per_role)))
    import torch

    os.environ["OMP_NUM_THREADS"] = tpw
    os.environ["MKL_NUM_THREADS"] = tpw
    os.environ["OPENBLAS_NUM_THREADS"] = tpw
    torch.set_num_threads(max(1, int(threads_per_role)))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    base_dir = Path(base_str)
    out_dir = Path(out_str)
    cf_dir = out_dir / "counterfactuals"
    cf_dir.mkdir(parents=True, exist_ok=True)
    existing_sum = cf_dir / f"w205_summary_{role}.json"
    rel_npz_cur = cf_dir / f"relic_synergy_causal_{role}.npz"
    if existing_sum.is_file() and (cf_dir / f"synergy_causal_{role}.npz").is_file() and rel_npz_cur.is_file():
        try:
            prev_s = json.loads(existing_sum.read_text(encoding="utf-8"))
            if (
                int(prev_s.get("instant_on_pickup_count", 0)) == 74
                and prev_s.get("relic_synergy_causal_npz", {}).get("sha256") == sha256_file(rel_npz_cur)
            ):
                print(f"[W2-05 {role}] already completed (74 instant_on_pickup verified); reusing {existing_sum.name}", flush=True)
                return prev_s
        except Exception:
            pass
    adv_str = str(base_dir / "v22-eval-20261205/spire-advisor-v1.7.4")
    host_str = str(base_dir / "fixed-hosts-1204/spirenet-fool")
    w_fname, w_sha = EXPECTED_V22[role]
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
    from exact_mechanics import initial_relic_counter
    from frame_extractor import extract_public_state, resolve_analysis_state
    from load_whitebox_data import iter_raw_frames_archive
    from radar_engine import (
        IndependentRadarEngine,
        apply_upon_pickup_relic_state,
        edit_deck,
        upgrade_deck_card,
    )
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

    radar_dir = Path(radar_models_str)
    radar_ckpt = next(
        (radar_dir / nm for nm in (f"RadarNet_v21_{role}.pt", f"RadarNet_v22_{role}.pt", f"RadarNet_{role}.pt") if (radar_dir / nm).is_file()),
        radar_dir / f"RadarNet_v21_{role}.pt",
    )
    loc_json = vocab_dir / "fair-localization-eng.json"
    radar_eng = IndependentRadarEngine(
        [radar_ckpt],
        vocab_json=vocab_dir / "vocab.json",
        catalog_json=vocab_dir / "catalog.json",
        loc_json=loc_json if loc_json.is_file() else None,
        device="cpu",
        num_threads=max(1, int(threads_per_role)),
        use_bf16_batch=False,
    )

    # Hook both raw act_score logits AND pwin_logit in one forward pass
    raw_box: dict[str, Any] = {"raw": None}
    net.act_score.register_forward_hook(lambda _mod, _inp, out: raw_box.__setitem__("raw", out.detach().float()))

    def _score_frames_with_pwin(frames_list: list[Any], histories_list: list[np.ndarray]) -> tuple[list[np.ndarray], np.ndarray]:
        if not frames_list:
            return [], np.zeros((0,), dtype=np.float32)
        out_logits: list[np.ndarray] = []
        out_pwin: list[np.ndarray] = []
        BS = 96
        for b0 in range(0, len(frames_list), BS):
            sub_f = frames_list[b0 : b0 + BS]
            sub_h = histories_list[b0 : b0 + BS]
            enc = tok.encode_batch(sub_f, sort=False)
            for bi, hv in enumerate(sub_h):
                if hv is not None and len(hv) > 0:
                    enc.history[bi] = hv
            batch = tok.collate_encoded(enc, 0, len(sub_f))
            with torch.inference_mode():
                out = net(batch)
            A_pad = int(batch["act_mask"].shape[1])
            rs = raw_box["raw"].view(len(sub_f), A_pad).cpu().numpy()
            pw = out["pwin_logit"].detach().float().view(-1).cpu().numpy()
            out_pwin.append(pw)
            for bi, fr in enumerate(sub_f):
                out_logits.append(rs[bi, : int(fr.n_actions)].copy())
        return out_logits, np.concatenate(out_pwin, axis=0)

    # 1. Enumerate all 80 collectible singleplayer cards & all 273 reachable singleplayer relics for `role`
    cat_raw = json.loads((vocab_dir / "catalog.json").read_text(encoding="utf-8"))["categories"]
    cat_cards = cat_raw["card"]
    cat_relics = cat_raw["relic"]
    card_off, card_rows = tok.layout.regions["card"]
    relic_off, relic_rows = tok.layout.regions["relic"]

    collectible_cards: list[str] = []
    swappable_cards: list[str] = []
    rare_cards_role: list[str] = []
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
            if rar == "Rare":
                rare_cards_role.append(cname)
            try:
                fm._lookup_card_level(cat_cards, vocab, cname, 0)
                swappable_cards.append(cname)
            except ValueError:
                pass
    collectible_cards.sort()
    swappable_set = set(swappable_cards)
    n_cards = len(collectible_cards)
    card_to_pidx = {c: i for i, c in enumerate(collectible_cards)}
    rare_fallback = sorted(rare_cards_role)[0] if rare_cards_role else collectible_cards[0]
    pot_fallback = radar_eng.char_potion_pools.get(role, ["FIRE_POTION"])[0]

    reachable_relics: list[str] = []
    relic_meta_by_name: dict[str, dict[str, Any]] = {}
    relic_dual_tags: dict[str, tuple[str, bool, str]] = {}
    for r_vid_str, r_info in cat_relics.items():
        r_vid = int(r_vid_str)
        if r_vid <= 0 or r_vid >= relic_rows or not isinstance(r_info, dict):
            continue
        rname = vocab.name("relic", r_vid)
        if not rname or rname.startswith("<") or rname in RELIC_EXCLUDED_SINGLEPLAYER_IDS:
            continue
        r_char = r_info.get("character")
        if r_char is not None and str(r_char).upper() not in ("", role):
            continue
        reachable_relics.append(rname)
        relic_meta_by_name[rname] = r_info
        relic_dual_tags[rname] = classify_relic_dual_tags(rname, r_info)

    reachable_relics.sort()
    n_relics = len(reachable_relics)
    if n_relics != 273:
        raise AssertionError(f"{role}: expected 273 reachable singleplayer relics, got {n_relics}")
    n_instant = sum(1 for rn in reachable_relics if relic_dual_tags[rn][2] == "instant_on_pickup")
    print(f"[W2-05 {role}] cards={n_cards} relics={n_relics} (instant_on_pickup={n_instant})", flush=True)

    # 2. Scan tier12k raw frames to collect:
    #    - 200 distinct-run CARD_REWARD anchors stratified across Act 1 / Act 2 / Act 3
    #    - Real relic-offer frames (SHOP / TREASURE / EVENT / BUNDLE / REWARD) for Track 1 `ids.weight[relic]=0`
    #    - Stratified MAP (60), SHOP (60), and REST (60) anchors for Track 3 `macro_rule_economy`
    Table = schema_mod.Table
    CardCol = schema_mod.CardCol
    VarCol = schema_mod.VarCol
    RelicCol = schema_mod.RelicCol
    ActionCol = schema_mod.ActionCol
    OptionCol = schema_mod.OptionCol
    OptionKind = schema_mod.OptionKind
    MapNodeCol = schema_mod.MapNodeCol
    ItemZone = schema_mod.ItemZone
    Verb = schema_mod.Verb
    Zone = schema_mod.Zone
    Kind = schema_mod.Kind

    raw_archive_p = out_dir / tier_subdir / f"macro_raw_frames_{role}.bin.zst"
    per_act_cap = math.ceil(int(n_anchors_target) / 3) + 4
    anchors_by_act: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 3: []}
    anchor_runs_seen: set[int] = set()

    xcost_deck_templates: dict[str, tuple[np.ndarray, list[np.ndarray]]] = {}
    natural_card_offer_frames: dict[str, list[tuple[Any, np.ndarray, int, int]]] = defaultdict(list)
    natural_card_offer_raw: dict[str, list[tuple[bytes, np.ndarray, int]]] = defaultdict(list)
    natural_card_offer_runs: dict[str, set[int]] = defaultdict(set)

    natural_relic_offer_frames: dict[str, list[tuple[Any, np.ndarray, int, int]]] = defaultdict(list)
    shop_offer_swap_anchors: list[tuple[bytes, np.ndarray, int, int, int]] = []  # (raw_b, h_vec, relic_row, buy_act, leave_act)
    map_anchors: list[tuple[bytes, np.ndarray, list[int], list[int]]] = []       # (raw_b, h_vec, bold_acts, safe_acts)
    shop_macro_anchors: list[tuple[bytes, np.ndarray, list[int], int]] = []      # (raw_b, h_vec, buy_acts, leave_act)
    rest_anchors: list[tuple[bytes, np.ndarray, list[int], int]] = []            # (raw_b, h_vec, non_rest_acts, rest_act)

    unk_pt_id = vocab.id("enum:MapPointType", "Unknown")
    eli_pt_id = vocab.id("enum:MapPointType", "Elite")

    mutated_checked_frames = 0

    for f_idx, rrec in enumerate(iter_raw_frames_archive(raw_archive_p)):
        if str(rrec.get("split", "train")) != "train":
            continue
        k_int = int(rrec["kind"])
        raw_b = rrec["raw_frame"]
        h_vec = np.asarray(rrec.get("history_vec", []), dtype=np.int16)
        r_idx_cur = int(rrec["run_idx"])
        act_cur = max(1, min(3, int(rrec["act"])))

        if k_int == int(Kind.CARD_REWARD):
            fr = proto_mod.parse_frame(raw_b, verify_hashes=False)
            cards = fr.table(Table.CARDS)
            vars_tbl = fr.table(Table.VARS)
            acts = fr.table(Table.ACTIONS)
            opts = fr.table(Table.OPTIONS)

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

            offer_slots: list[tuple[int, int, str]] = []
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
                        if vocab.name("card_reward_alt", int(opts[sr, OptionCol.KEY_ID])) == "SKIP":
                            skip_act = ai

            if skip_act >= 0 and offer_slots:
                for cr_s, ai_c, cn in offer_slots:
                    if len(natural_card_offer_frames[cn]) < 32 and (r_idx_cur not in natural_card_offer_runs[cn] or len(natural_card_offer_frames[cn]) < 8):
                        natural_card_offer_frames[cn].append((fr, h_vec, ai_c, skip_act))
                        if len(natural_card_offer_raw[cn]) < 16 and r_idx_cur not in natural_card_offer_runs[cn]:
                            natural_card_offer_raw[cn].append((raw_b, h_vec, int(cards[cr_s, CardCol.CARD_ID])))
                        natural_card_offer_runs[cn].add(r_idx_cur)

                if len(offer_slots) == 3 and (r_idx_cur not in anchor_runs_seen) and len(anchors_by_act[act_cur]) < per_act_cap:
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

        # Capture real relic-offer frames across SHOP / TREASURE / EVENT / BUNDLE / REWARD
        if k_int in (int(Kind.SHOP), int(Kind.TREASURE), int(Kind.EVENT), int(Kind.BUNDLE), int(Kind.REWARD)):
            fr = proto_mod.parse_frame(raw_b, verify_hashes=False)
            rels = fr.table(Table.RELICS)
            if len(rels) > 0:
                acts = fr.table(Table.ACTIONS)
                opts = fr.table(Table.OPTIONS)
                leave_act = -1
                rel_acts: list[tuple[int, int, str]] = []  # (relic_row, act_idx, relic_name)
                for ai in range(len(acts)):
                    vb = int(acts[ai, ActionCol.VERB])
                    st = int(acts[ai, ActionCol.SRC_TABLE])
                    sr = int(acts[ai, ActionCol.SRC_ROW])
                    if vb in (int(Verb.PROCEED), int(Verb.SKIP), int(Verb.CANCEL)):
                        leave_act = ai
                    elif st == int(Table.RELICS) and 0 <= sr < len(rels) and int(rels[sr, RelicCol.ZONE]) == int(ItemZone.OFFER):
                        rn = vocab.name("relic", int(rels[sr, RelicCol.RELIC_ID]))
                        if rn:
                            rel_acts.append((sr, ai, rn))
                    elif vb == int(Verb.CHOOSE_OPTION) and st == int(Table.OPTIONS) and 0 <= sr < len(opts):
                        rt = int(opts[sr, OptionCol.REF_TABLE])
                        rr = int(opts[sr, OptionCol.REF_ROW])
                        if rt == int(Table.RELICS) and 0 <= rr < len(rels) and int(rels[rr, RelicCol.ZONE]) == int(ItemZone.OFFER):
                            rn = vocab.name("relic", int(rels[rr, RelicCol.RELIC_ID]))
                            if rn:
                                rel_acts.append((rr, ai, rn))
                if rel_acts:
                    for r_row, r_ai, r_nm in rel_acts:
                        comp_ai = leave_act
                        if comp_ai < 0 and len(rel_acts) >= 2:
                            comp_ai = next((oa for _, oa, _ in rel_acts if oa != r_ai), -1)
                        if comp_ai >= 0 and len(natural_relic_offer_frames[r_nm]) < 28:
                            natural_relic_offer_frames[r_nm].append((fr, h_vec, r_ai, comp_ai))
                        if (
                            k_int == int(Kind.SHOP)
                            and int(fr.gvals[schema_mod.G.SHOP_FLAGS]) == 0
                            and leave_act >= 0
                            and len(shop_offer_swap_anchors) < 18
                        ):
                            shop_offer_swap_anchors.append((raw_b, h_vec, r_row, r_ai, leave_act))

            if k_int == int(Kind.SHOP) and len(shop_macro_anchors) < 60:
                acts = fr.table(Table.ACTIONS)
                opts = fr.table(Table.OPTIONS)
                if int(fr.gvals[schema_mod.G.SHOP_FLAGS]) == 0:
                    lv_a = -1
                    buy_a: list[int] = []
                    for ai in range(len(acts)):
                        vb = int(acts[ai, ActionCol.VERB])
                        if vb in (int(Verb.PROCEED), int(Verb.SKIP), int(Verb.CANCEL)):
                            lv_a = ai
                        elif vb == int(Verb.CHOOSE_OPTION) and int(acts[ai, ActionCol.SRC_TABLE]) == int(Table.OPTIONS):
                            buy_a.append(ai)
                    if lv_a >= 0 and buy_a:
                        shop_macro_anchors.append((raw_b, h_vec, buy_a, lv_a))

        elif k_int == int(Kind.MAP) and len(map_anchors) < 60:
            fr = proto_mod.parse_frame(raw_b, verify_hashes=False)
            acts = fr.table(Table.ACTIONS)
            mnodes = fr.table(Table.MAP_NODES)
            bold_a: list[int] = []
            safe_a: list[int] = []
            for ai in range(len(acts)):
                if int(acts[ai, ActionCol.VERB]) == int(Verb.TRAVEL) and int(acts[ai, ActionCol.SRC_TABLE]) == int(Table.MAP_NODES):
                    mr = int(acts[ai, ActionCol.SRC_ROW])
                    if 0 <= mr < len(mnodes):
                        pt = int(mnodes[mr, MapNodeCol.POINT_TYPE])
                        if pt in (unk_pt_id, eli_pt_id):
                            bold_a.append(ai)
                        else:
                            safe_a.append(ai)
            if bold_a and safe_a:
                map_anchors.append((raw_b, h_vec, bold_a, safe_a))

        elif k_int == int(Kind.REST) and len(rest_anchors) < 60:
            fr = proto_mod.parse_frame(raw_b, verify_hashes=False)
            acts = fr.table(Table.ACTIONS)
            opts = fr.table(Table.OPTIONS)
            rest_a = -1
            alt_a: list[int] = []
            for ai in range(len(acts)):
                if int(acts[ai, ActionCol.VERB]) == int(Verb.CHOOSE_OPTION) and int(acts[ai, ActionCol.SRC_TABLE]) == int(Table.OPTIONS):
                    sr = int(acts[ai, ActionCol.SRC_ROW])
                    if 0 <= sr < len(opts):
                        knm = vocab.name("rest_option", int(opts[sr, OptionCol.KEY_ID])).upper() if "rest_option" in vocab else ""
                        if "HEAL" in knm or "REST" in knm or int(opts[sr, OptionCol.POS]) == 0:
                            if rest_a < 0:
                                rest_a = ai
                            else:
                                alt_a.append(ai)
                        else:
                            alt_a.append(ai)
            if rest_a >= 0 and alt_a:
                rest_anchors.append((raw_b, h_vec, alt_a, rest_a))

        # Early-stop raw-frame scan once all 3 Acts hit per_act_cap, macro anchors are full, and X-cost templates exist
        if (
            f_idx >= 35000
            and all(len(anchors_by_act[a]) >= per_act_cap for a in (1, 2, 3))
            and len(map_anchors) >= 60
            and len(shop_macro_anchors) >= 60
            and len(rest_anchors) >= 60
            and len(shop_offer_swap_anchors) >= 12
            and all((c in swappable_set or c in xcost_deck_templates) for c in collectible_cards)
        ):
            break

    # Interleave anchors across Act 1 / Act 2 / Act 3 up to `n_anchors_target` (200 runs)
    card_reward_anchors: list[dict[str, Any]] = []
    max_len_act = max(len(v) for v in anchors_by_act.values())
    for k_i in range(max_len_act):
        for act_k in (1, 2, 3):
            if k_i < len(anchors_by_act[act_k]) and len(card_reward_anchors) < int(n_anchors_target):
                card_reward_anchors.append(anchors_by_act[act_k][k_i])
    n_anc = len(card_reward_anchors)
    print(f"[W2-05 {role}] selected {n_anc} stratified distinct-run anchors (acts={[len(anchors_by_act[a]) for a in (1,2,3)]})", flush=True)

    # ------------------------------------------------------------------
    # PART A: Card intrinsic bias + 200-run cyclic stratified templates
    # ------------------------------------------------------------------
    # Reuse cached Part A (80x80 card synergy) & unchanged Part B relics when matching w_sha cache exists!
    syn_cache_p = cf_dir / f"synergy_causal_{role}.npz"
    rel_cache_p = cf_dir / f"relic_synergy_causal_{role}.npz"
    sum_cache_p = cf_dir / f"w205_summary_{role}.json"
    cached_syn: dict[str, np.ndarray] | None = None
    cached_rel: dict[str, np.ndarray] | None = None
    if syn_cache_p.is_file() and rel_cache_p.is_file():
        try:
            with np.load(syn_cache_p, allow_pickle=False) as zs:
                if str(zs["target_v22_weight_sha256"]) == w_sha and [str(x) for x in zs["card_names"]] == collectible_cards:
                    cached_syn = {k: zs[k].copy() for k in zs.files}
            with np.load(rel_cache_p, allow_pickle=False) as zr:
                if (
                    str(zr["target_v22_weight_sha256"]) == w_sha
                    and [str(x) for x in zr["card_names"]] == collectible_cards
                    and [str(x) for x in zr["relic_names"]] == reachable_relics
                ):
                    cached_rel = {k: zr[k].copy() for k in zr.files}
            if cached_syn is not None and cached_rel is not None and sum_cache_p.is_file():
                prev_checked = int(json.loads(sum_cache_p.read_text(encoding="utf-8")).get("mutated_frames_hash_checked", 0))
                mutated_checked_frames += prev_checked
        except Exception:
            cached_syn = None
            cached_rel = None

    anchors_id0 = card_reward_anchors[:24]
    orig_margins = np.zeros((n_cards,), dtype=np.float32)
    prior_margins = np.zeros((n_cards,), dtype=np.float32)
    id_zero_delta = np.zeros((n_cards,), dtype=np.float32)
    orig_pick_rate = np.zeros((n_cards,), dtype=np.float32)
    prior_pick_rate = np.zeros((n_cards,), dtype=np.float32)
    eval_frame_counts = np.zeros((n_cards,), dtype=np.int32)

    for ci, cname in enumerate(collectible_cards):
        if cached_syn is not None:
            orig_margins = cached_syn["orig_margin_vs_skip"].astype(np.float32)
            prior_margins = cached_syn["prior_only_margin_vs_skip"].astype(np.float32)
            id_zero_delta = cached_syn["id_zero_delta_skip"].astype(np.float32)
            orig_pick_rate = cached_syn["orig_pick_rate"].astype(np.float32)
            prior_pick_rate = cached_syn["prior_only_pick_rate"].astype(np.float32)
            eval_frame_counts = cached_syn["eval_frame_counts"].astype(np.int32)
            break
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
                    proto_mod.check_frame(pf)
                    mutated_checked_frames += 1
                    acts_pf = pf.table(Table.ACTIONS)
                    cards_pf = pf.table(Table.CARDS)
                    opts_pf = pf.table(Table.OPTIONS)
                    c_act, s_act = -1, -1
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

        if not test_frames and natural_card_offer_frames.get(cname):
            for pf, hv, c_act, s_act in natural_card_offer_frames[cname]:
                test_frames.append(pf)
                test_hists.append(hv)
                offer_act_idxs.append(c_act)
                skip_act_idxs.append(s_act)
        if not test_frames:
            continue

        z_orig_list, _ = _score_frames_with_pwin(test_frames, test_hists)
        learned_row = card_off + vid
        saved_vec = net.ids.weight.data[learned_row].clone()
        try:
            net.ids.weight.data[learned_row].zero_()
            z_zero_list, _ = _score_frames_with_pwin(test_frames, test_hists)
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

    # Build cyclic Latin-balanced 3-card offer templates across all 200 distinct-run anchors!
    swappable_sorted = [c for c in collectible_cards if c in swappable_set]
    nonswappable_sorted = [c for c in collectible_cards if c not in swappable_set]
    triplets: list[list[str]] = [swappable_sorted[i : i + 3] for i in range(0, len(swappable_sorted), 3)]
    n_trip = len(triplets)
    t_per_anc = max(1, min(n_trip, int(triplets_per_anchor)))

    offer_templates: list[tuple[bytes, np.ndarray, list[tuple[str, int]]]] = []
    for anc_i, anc in enumerate(card_reward_anchors):
        for k_t in range(t_per_anc):
            trip = triplets[(anc_i * t_per_anc + k_t) % n_trip]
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
                proto_mod.check_frame(proto_mod.parse_frame(cur_b, verify_hashes=True))
                mutated_checked_frames += 1
                offer_templates.append((cur_b, anc["history_vec"], placed))

    for ns_cn in nonswappable_sorted:
        for nat_b, nat_hv, nat_vid in natural_card_offer_raw.get(ns_cn, [])[:16]:
            offer_templates.append((nat_b, nat_hv, [(ns_cn, nat_vid)]))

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

    def _eval_templates_under_mutation(mut_fn: Any | None) -> tuple[np.ndarray, np.ndarray, float]:
        nonlocal mutated_checked_frames
        sums = np.zeros((n_cards,), dtype=np.float64)
        cnts = np.zeros((n_cards,), dtype=np.int32)
        batch_f: list[Any] = []
        batch_h: list[np.ndarray] = []
        batch_meta: list[tuple[list[tuple[int, int]], int]] = []

        for tpl_b, hv, placed in offer_templates:
            try:
                use_b = mut_fn(tpl_b) if mut_fn is not None else tpl_b
                pf = proto_mod.parse_frame(use_b, verify_hashes=True)
                if mut_fn is not None:
                    proto_mod.check_frame(pf)
                    mutated_checked_frames += 1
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

        z_all, pw_all = _score_frames_with_pwin(batch_f, batch_h)
        for z_vec, (pairs_here, s_act) in zip(z_all, batch_meta):
            z_skip = float(z_vec[s_act])
            for pidx, c_act in pairs_here:
                sums[pidx] += float(z_vec[c_act]) - z_skip
                cnts[pidx] += 1
        means = np.divide(sums, np.maximum(1, cnts), dtype=np.float64)
        mean_pw = float(np.mean(pw_all)) if len(pw_all) > 0 else 0.0
        return means, cnts, mean_pw

    # Base & neutral card baselines across all 200-run templates
    t_mat0 = time.perf_counter()
    need_tpl_eval = (cached_syn is None) or (cached_rel is None)
    if cached_rel is not None:
        old_inst_flags = cached_rel["is_instant_pickup"].astype(np.bool_)
        for ri_chk, rn_chk in enumerate(reachable_relics):
            now_inst = (relic_dual_tags[rn_chk][2] == "instant_on_pickup")
            if (not now_inst) and bool(old_inst_flags[ri_chk]):
                need_tpl_eval = True
                break
    if need_tpl_eval:
        m_orig_tpl, cnt_orig_tpl, pwin_orig_tpl = _eval_templates_under_mutation(None)
    else:
        m_orig_tpl = np.zeros((n_cards,), dtype=np.float64)
        cnt_orig_tpl = np.zeros((n_cards,), dtype=np.int64)
        pwin_orig_tpl = 0.0

    # 80x80 Card-Card Synergy Matrix S(x | y)
    if cached_syn is not None:
        syn_mat = cached_syn["synergy_matrix"].astype(np.float32)
        print(f"[W2-05 {role}] Reused verified 80x80 card synergy from {syn_cache_p.name}", flush=True)
    else:
        strike_nm, defend_nm = BASIC_NEUTRALS_BY_CHAR[role]
        m_strike, cnt_neut, _ = _eval_templates_under_mutation(lambda b: _add_any_card_to_deck(b, strike_nm))
        m_defend, _, _ = _eval_templates_under_mutation(lambda b: _add_any_card_to_deck(b, defend_nm))
        m_neutral = 0.5 * (m_strike + m_defend)
        syn_mat = np.zeros((n_cards, n_cards), dtype=np.float32)
        for cond_y in collectible_cards:
            yi = card_to_pidx[cond_y]
            if (cond_y not in swappable_set) and (cond_y not in xcost_deck_templates):
                continue
            m_y, cnt_y, _ = _eval_templates_under_mutation(lambda b, cy=cond_y: _add_any_card_to_deck(b, cy))
            valid = (cnt_y > 0) & (cnt_neut > 0)
            syn_mat[valid, yi] = (m_y[valid] - m_neutral[valid]).astype(np.float32)
            syn_mat[yi, yi] = 0.0
        print(f"[W2-05 {role}] 80x80 card synergy done in {time.perf_counter()-t_mat0:.1f}s (templates={len(offer_templates)})", flush=True)

    # ------------------------------------------------------------------
    # PART B: Full 273/Class Relic 3-Track White-Box Dissection
    # ------------------------------------------------------------------
    source_tags_arr: list[str] = []
    is_cls_arr = np.zeros((n_relics,), dtype=np.bool_)
    eval_modes_arr: list[str] = []
    is_instant_arr = np.zeros((n_relics,), dtype=np.bool_)
    relic_id_prem = np.zeros((n_relics,), dtype=np.float32)
    relic_offer_cnts = np.zeros((n_relics,), dtype=np.int32)
    delta_pwin_arr = np.zeros((n_relics,), dtype=np.float32)
    instant_net_gain_arr = np.zeros((n_relics,), dtype=np.float32)
    macro_turn_score_arr = np.zeros((n_relics,), dtype=np.float32)
    card_relic_mat = np.zeros((n_cards, n_relics), dtype=np.float32)

    # Precompute base public states + base pwin_logit + base RadarNet risk across all 200 CARD_REWARD anchors for Track 2 instant relics
    anc_frames_200 = [proto_mod.parse_frame(a["raw_frame"], verify_hashes=False) for a in card_reward_anchors]
    anc_hists_200 = [a["history_vec"] for a in card_reward_anchors]
    _, anc_base_pwin_200 = _score_frames_with_pwin(anc_frames_200, anc_hists_200)
    anc_pub_states_200 = [resolve_analysis_state(extract_public_state(fr, vocab)[0]) for fr in anc_frames_200]
    anc_base_rad_raw = radar_eng.predict_states(anc_pub_states_200)
    anc_base_rad_cal = radar_eng._calibrate_per_row_hp_preds(
        anc_base_rad_raw,
        [max(1, int(s["hp"])) for s in anc_pub_states_200],
        [max(1, int(s["max_hp"])) for s in anc_pub_states_200],
    )
    anc_base_wr_200 = np.array(
        [radar_eng.weighted_risk_for_row(anc_base_rad_cal, i, radar_eng._active_weights(anc_pub_states_200[i])[1]) for i in range(n_anc)],
        dtype=np.float64,
    )

    # Precompute Track 3 MAP / SHOP / REST baseline scores
    map_base_z, map_base_pw = (
        _score_frames_with_pwin([proto_mod.parse_frame(x[0], verify_hashes=False) for x in map_anchors], [x[1] for x in map_anchors])
        if map_anchors
        else ([], np.zeros((0,), dtype=np.float32))
    )
    shop_base_z, shop_base_pw = (
        _score_frames_with_pwin([proto_mod.parse_frame(x[0], verify_hashes=False) for x in shop_macro_anchors], [x[1] for x in shop_macro_anchors])
        if shop_macro_anchors
        else ([], np.zeros((0,), dtype=np.float32))
    )
    rest_base_z, rest_base_pw = (
        _score_frames_with_pwin([proto_mod.parse_frame(x[0], verify_hashes=False) for x in rest_anchors], [x[1] for x in rest_anchors])
        if rest_anchors
        else ([], np.zeros((0,), dtype=np.float32))
    )

    for ri, rname in enumerate(reachable_relics):
        stag, is_cls, emode = relic_dual_tags[rname]
        rmeta = relic_meta_by_name[rname]
        source_tags_arr.append(stag)
        is_cls_arr[ri] = is_cls
        eval_modes_arr.append(emode)
        is_inst = (emode == "instant_on_pickup")
        is_instant_arr[ri] = is_inst
        r_vid = vocab.id("relic", rname)
        cnt_init = int(initial_relic_counter(rname))
        old_inst_i = False

        if cached_rel is not None:
            old_em_i = str(cached_rel["eval_mode_tags"][ri])
            old_inst_i = bool(cached_rel["is_instant_pickup"][ri])
            relic_id_prem[ri] = float(cached_rel["learned_relic_id_premium"][ri])
            relic_offer_cnts[ri] = int(cached_rel["relic_offer_counts"][ri])
            if old_inst_i == is_inst and ((old_em_i == "macro_rule_economy") == (emode == "macro_rule_economy")):
                delta_pwin_arr[ri] = float(cached_rel["delta_pwin_logit"][ri])
                instant_net_gain_arr[ri] = float(cached_rel["instant_net_gain"][ri]) if is_inst else 0.0
                macro_turn_score_arr[ri] = float(cached_rel["macro_turn_score"][ri]) if emode == "macro_rule_economy" else 0.0
                if not is_inst:
                    card_relic_mat[:, ri] = cached_rel["card_relic_matrix"][:, ri].astype(np.float32)
                continue
            elif (not is_inst) and (not old_inst_i):
                delta_pwin_arr[ri] = float(cached_rel["delta_pwin_logit"][ri])
                card_relic_mat[:, ri] = cached_rel["card_relic_matrix"][:, ri].astype(np.float32)
                if emode != "macro_rule_economy":
                    macro_turn_score_arr[ri] = 0.0
                    continue
        else:
            # --- TRACK 1: `ids.weight[relic_off + r_vid] = 0` intrinsic selection bias ---
            nat_offers = list(natural_relic_offer_frames.get(rname, []))
            relic_offer_cnts[ri] = len(nat_offers)
            t1_frames: list[Any] = [x[0] for x in nat_offers]
            t1_hists: list[np.ndarray] = [x[1] for x in nat_offers]
            t1_pick_a: list[int] = [x[2] for x in nat_offers]
            t1_comp_a: list[int] = [x[3] for x in nat_offers]

            if len(t1_frames) < 6 and shop_offer_swap_anchors:
                for s_raw, s_hv, s_rrow, s_buy_a, s_lv_a in shop_offer_swap_anchors[:12]:
                    try:
                        sw_b = swap_offer_relic_binary(s_raw, vocab, fm, schema_mod, proto_mod, s_rrow, rname, counter=cnt_init)
                        pf_sw = proto_mod.parse_frame(sw_b, verify_hashes=True)
                        proto_mod.check_frame(pf_sw)
                        mutated_checked_frames += 1
                        t1_frames.append(pf_sw)
                        t1_hists.append(s_hv)
                        t1_pick_a.append(s_buy_a)
                        t1_comp_a.append(s_lv_a)
                    except ValueError:
                        continue

            if t1_frames:
                z1_orig, pw1_orig = _score_frames_with_pwin(t1_frames, t1_hists)
                r_row_w = relic_off + r_vid
                saved_rw = net.ids.weight.data[r_row_w].clone()
                try:
                    net.ids.weight.data[r_row_w].zero_()
                    z1_zero, pw1_zero = _score_frames_with_pwin(t1_frames, t1_hists)
                finally:
                    net.ids.weight.data[r_row_w].copy_(saved_rw)
                m1_orig = np.array([float(z[pa] - z[ca]) for z, pa, ca in zip(z1_orig, t1_pick_a, t1_comp_a)], dtype=np.float32)
                m1_zero = np.array([float(z[pa] - z[ca]) for z, pa, ca in zip(z1_zero, t1_pick_a, t1_comp_a)], dtype=np.float32)
                relic_id_prem[ri] = float((m1_orig - m1_zero).mean())

        # --- TRACK 2: Instant Post-Pickup Virtual Mutation (74 relics) VS Aura/Macro 80x273 Card-Relic Matrix ---
        if is_inst:
            # Strict rule: NEVER inject empty shell for R_{c,r}; keep card_relic_mat[:, ri] == 0.0
            mut_frames_inst: list[Any] = []
            mut_hists_inst: list[np.ndarray] = []
            mut_pub_inst: list[dict[str, Any]] = []
            valid_anc_idx: list[int] = []
            for ai_200, anc in enumerate(card_reward_anchors):
                try:
                    mb_i, vst_i = apply_instant_pickup_binary_and_public(
                        anc["raw_frame"],
                        anc_pub_states_200[ai_200],
                        rname,
                        rmeta,
                        vocab,
                        cat_cards,
                        fm,
                        schema_mod,
                        proto_mod,
                        radar_eng,
                        apply_upon_pickup_relic_state,
                        edit_deck,
                        upgrade_deck_card,
                        initial_relic_counter,
                        role,
                        rare_fallback,
                        pot_fallback,
                    )
                    pf_i = proto_mod.parse_frame(mb_i, verify_hashes=True)
                    mutated_checked_frames += 1
                    mut_frames_inst.append(pf_i)
                    mut_hists_inst.append(anc["history_vec"])
                    mut_pub_inst.append(vst_i)
                    valid_anc_idx.append(ai_200)
                except ValueError:
                    continue
            if mut_frames_inst:
                _, pw_inst = _score_frames_with_pwin(mut_frames_inst, mut_hists_inst)
                dpw = float(np.mean(pw_inst - anc_base_pwin_200[valid_anc_idx]))
                delta_pwin_arr[ri] = dpw
                rad_inst_raw = radar_eng.predict_states(mut_pub_inst)
                rad_inst_cal = radar_eng._calibrate_per_row_hp_preds(
                    rad_inst_raw,
                    [max(1, int(s["hp"])) for s in mut_pub_inst],
                    [max(1, int(s["max_hp"])) for s in mut_pub_inst],
                )
                wr_inst = np.array(
                    [
                        radar_eng.weighted_risk_for_row(rad_inst_cal, k, radar_eng._active_weights(anc_pub_states_200[valid_anc_idx[k]])[1])
                        for k in range(len(valid_anc_idx))
                    ],
                    dtype=np.float64,
                )
                risk_drop = float(np.mean(anc_base_wr_200[valid_anc_idx] - wr_inst))
                instant_net_gain_arr[ri] = float(dpw + risk_drop / 15.0)
        else:
            if cached_rel is None or old_inst_i:
                m_rel, cnt_rel, pw_rel = _eval_templates_under_mutation(
                    lambda b, rn=rname, ci_c=cnt_init: add_owned_relic_binary(b, vocab, fm, schema_mod, proto_mod, rn, counter=ci_c)
                )
                valid_cr = (cnt_rel > 0) & (cnt_orig_tpl > 0)
                card_relic_mat[valid_cr, ri] = (m_rel[valid_cr] - m_orig_tpl[valid_cr]).astype(np.float32)
                delta_pwin_arr[ri] = float(pw_rel - pwin_orig_tpl)

        # --- TRACK 3: `macro_rule_economy` Causal Turn Vector on MAP / SHOP / REST ---
        if emode == "macro_rule_economy":
            turn_deltas: list[float] = []
            # 3a. MAP boldness shift (Unknown/Elite vs Normal/Rest/Shop)
            if map_anchors:
                mf_list: list[Any] = []
                mh_list: list[np.ndarray] = []
                m_idx_keep: list[int] = []
                for mi, (m_raw, m_hv, _ba, _sa) in enumerate(map_anchors):
                    try:
                        if rname == "JUZU_BRACELET":
                            mb = apply_juzu_bracelet_map_binary(m_raw, vocab, fm, schema_mod, proto_mod, counter=cnt_init)
                        else:
                            mb = add_owned_relic_binary(m_raw, vocab, fm, schema_mod, proto_mod, rname, counter=cnt_init)
                        pf_m = proto_mod.parse_frame(mb, verify_hashes=True)
                        proto_mod.check_frame(pf_m)
                        mutated_checked_frames += 1
                        mf_list.append(pf_m)
                        mh_list.append(m_hv)
                        m_idx_keep.append(mi)
                    except ValueError:
                        continue
                if mf_list:
                    zm_mut, pwm_mut = _score_frames_with_pwin(mf_list, mh_list)
                    d_bold = []
                    for k_m, orig_mi in enumerate(m_idx_keep):
                        ba, sa = map_anchors[orig_mi][2], map_anchors[orig_mi][3]
                        b0 = float(np.max(map_base_z[orig_mi][ba]) - np.max(map_base_z[orig_mi][sa]))
                        b1 = float(np.max(zm_mut[k_m][ba]) - np.max(zm_mut[k_m][sa]))
                        d_bold.append(b1 - b0)
                    turn_deltas.append(float(np.mean(d_bold)) + float(np.mean(pwm_mut - map_base_pw[m_idx_keep])))

            # 3b. SHOP purchase propensity shift (synchronizing discounts for MEMBERSHIP_CARD / THE_COURIER / SMILING_MASK)
            if shop_macro_anchors:
                sf_list: list[Any] = []
                sh_list: list[np.ndarray] = []
                s_idx_keep: list[int] = []
                for si, (s_raw, s_hv, _buy_a, _lv_a) in enumerate(shop_macro_anchors[:36]):
                    try:
                        sb = add_owned_relic_binary(s_raw, vocab, fm, schema_mod, proto_mod, rname, counter=cnt_init)
                        if rname in ("MEMBERSHIP_CARD", "THE_COURIER", "SMILING_MASK", "SOZU"):
                            fr_sb = proto_mod.parse_frame(sb, verify_hashes=True)
                            opts_sb = fr_sb.table(Table.OPTIONS)
                            pov: dict[int, int] = {}
                            if rname == "MEMBERSHIP_CARD":
                                pov = {oi: max(0, int(round(int(opts_sb[oi, OptionCol.PRICE]) * 0.50))) for oi in range(len(opts_sb)) if int(opts_sb[oi, OptionCol.PRICE]) > 0}
                            elif rname == "THE_COURIER":
                                pov = {oi: max(0, int(round(int(opts_sb[oi, OptionCol.PRICE]) * 0.80))) for oi in range(len(opts_sb)) if int(opts_sb[oi, OptionCol.PRICE]) > 0}
                            elif rname == "SMILING_MASK":
                                pov = {oi: 50 for oi in range(len(opts_sb)) if int(opts_sb[oi, OptionCol.REF_TABLE]) < 0 and int(opts_sb[oi, OptionCol.PRICE]) > 0}
                            sb = fm.rebuild_shop_legality(sb, vocab, price_overrides=pov or None)
                        pf_s = proto_mod.parse_frame(sb, verify_hashes=True)
                        proto_mod.check_frame(pf_s)
                        mutated_checked_frames += 1
                        sf_list.append(pf_s)
                        sh_list.append(s_hv)
                        s_idx_keep.append(si)
                    except ValueError:
                        continue
                if sf_list:
                    zs_mut, pws_mut = _score_frames_with_pwin(sf_list, sh_list)
                    turn_deltas.append(float(np.mean(pws_mut - shop_base_pw[s_idx_keep])))

            # 3c. REST action shift (Smith/Dig/Lift/Toke vs Rest Heal)
            if rest_anchors:
                rf_list: list[Any] = []
                rh_list: list[np.ndarray] = []
                r_idx_keep: list[int] = []
                for rti, (rt_raw, rt_hv, _alt_a, _rst_a) in enumerate(rest_anchors[:36]):
                    try:
                        rb = add_owned_relic_binary(rt_raw, vocab, fm, schema_mod, proto_mod, rname, counter=cnt_init)
                        pf_r = proto_mod.parse_frame(rb, verify_hashes=True)
                        proto_mod.check_frame(pf_r)
                        mutated_checked_frames += 1
                        rf_list.append(pf_r)
                        rh_list.append(rt_hv)
                        r_idx_keep.append(rti)
                    except ValueError:
                        continue
                if rf_list:
                    zr_mut, pwr_mut = _score_frames_with_pwin(rf_list, rh_list)
                    d_rest_turn = []
                    for k_r, orig_ri in enumerate(r_idx_keep):
                        alt_a, rst_a = rest_anchors[orig_ri][2], rest_anchors[orig_ri][3]
                        m0 = float(np.max(rest_base_z[orig_ri][alt_a]) - rest_base_z[orig_ri][rst_a])
                        m1 = float(np.max(zr_mut[k_r][alt_a]) - zr_mut[k_r][rst_a])
                        d_rest_turn.append(abs(m1 - m0))
                    turn_deltas.append(float(np.mean(d_rest_turn)) + float(np.mean(pwr_mut - rest_base_pw[r_idx_keep])))

            macro_turn_score_arr[ri] = float(np.mean(turn_deltas)) if turn_deltas else float(delta_pwin_arr[ri])

        if (ri + 1) % 60 == 0 or (ri + 1) == n_relics:
            print(f"  [W2-05 {role}] relics {ri+1}/{n_relics} dissected ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 3. Save `synergy_causal_<CHAR>.npz` and `relic_synergy_causal_<CHAR>.npz` (quantized float16-rounded float32 for crisp compression < 450 KiB!)
    nonzero_syn_row_mask = np.linalg.norm(syn_mat, axis=1) > 1e-8
    nonzero_syn_col_mask = np.linalg.norm(syn_mat, axis=0) > 1e-8
    syn_path = cf_dir / f"synergy_causal_{role}.npz"
    np.savez_compressed(
        syn_path,
        role=np.array(role),
        target_v22_weight_sha256=np.array(w_sha),
        anchor_runs_count=np.int32(n_anc),
        card_names=np.array(collectible_cards),
        swappable_mask=np.array([c in swappable_set for c in collectible_cards], dtype=np.bool_),
        synergy_covered_row_mask=nonzero_syn_row_mask.astype(np.bool_),
        synergy_covered_col_mask=nonzero_syn_col_mask.astype(np.bool_),
        eval_frame_counts=eval_frame_counts,
        orig_margin_vs_skip=np.round(orig_margins, 5),
        prior_only_margin_vs_skip=np.round(prior_margins, 5),
        id_zero_delta_skip=np.round(id_zero_delta, 5),
        learned_id_premium=np.round((-id_zero_delta).astype(np.float32), 5),
        orig_pick_rate=np.round(orig_pick_rate, 4),
        prior_only_pick_rate=np.round(prior_pick_rate, 4),
        synergy_matrix=np.round(syn_mat, 4),
    )
    os.chmod(syn_path, 0o600)

    rel_path = cf_dir / f"relic_synergy_causal_{role}.npz"
    np.savez_compressed(
        rel_path,
        role=np.array(role),
        target_v22_weight_sha256=np.array(w_sha),
        anchor_runs_count=np.int32(n_anc),
        card_names=np.array(collectible_cards),
        relic_names=np.array(reachable_relics),
        source_tags=np.array(source_tags_arr),
        is_class_exclusive=is_cls_arr,
        eval_mode_tags=np.array(eval_modes_arr),
        is_instant_pickup=is_instant_arr,
        learned_relic_id_premium=np.round(relic_id_prem, 4),
        relic_offer_counts=relic_offer_cnts,
        delta_pwin_logit=np.round(delta_pwin_arr, 4),
        instant_net_gain=np.round(instant_net_gain_arr, 4),
        macro_turn_score=np.round(macro_turn_score_arr, 4),
        card_relic_matrix=np.round(card_relic_mat, 4),
    )
    os.chmod(rel_path, 0o600)

    syn_bytes = syn_path.stat().st_size
    rel_bytes = rel_path.stat().st_size
    combined_kib = (syn_bytes + rel_bytes) / 1024.0
    if combined_kib >= 450.0:
        raise AssertionError(f"{role}: combined .npz size {combined_kib:.1f} KiB >= 450 KiB gate!")

    # Top card-relic resonance summary for research report
    top_cr_pairs: list[dict[str, Any]] = []
    for ci in range(n_cards):
        for ri in range(n_relics):
            if not is_instant_arr[ri] and source_tags_arr[ri] != "starter":
                val = float(card_relic_mat[ci, ri])
                if abs(val) > 0.05:
                    top_cr_pairs.append({"lift": round(val, 4), "card": collectible_cards[ci], "relic": reachable_relics[ri], "source_tag": source_tags_arr[ri]})
    top_cr_pairs.sort(key=lambda d: -float(d["lift"]))

    top_inst = sorted(
        [
            {
                "relic": reachable_relics[ri],
                "source_tag": source_tags_arr[ri],
                "id_premium": round(float(relic_id_prem[ri]), 4),
                "delta_pwin_logit": round(float(delta_pwin_arr[ri]), 4),
                "instant_net_gain": round(float(instant_net_gain_arr[ri]), 4),
            }
            for ri in range(n_relics)
            if is_instant_arr[ri]
        ],
        key=lambda d: -float(d["instant_net_gain"]),
    )[:8]

    wall_s = round(time.perf_counter() - t0, 2)
    summary = {
        "role": role,
        "anchor_runs_used": n_anc,
        "offer_templates_count": len(offer_templates),
        "cards_covered": n_cards,
        "relics_covered": n_relics,
        "instant_on_pickup_count": int(is_instant_arr.sum()),
        "aura_combat_deck_count": sum(1 for e in eval_modes_arr if e == "aura_combat_deck"),
        "macro_rule_economy_count": sum(1 for e in eval_modes_arr if e == "macro_rule_economy"),
        "source_tag_counts": {st: sum(1 for s in source_tags_arr if s == st) for st in sorted(set(source_tags_arr))},
        "mutated_frames_hash_checked": mutated_checked_frames,
        "synergy_causal_npz": {"file": syn_path.name, "bytes": syn_bytes, "sha256": sha256_file(syn_path)},
        "relic_synergy_causal_npz": {"file": rel_path.name, "bytes": rel_bytes, "sha256": sha256_file(rel_path)},
        "combined_kib": round(combined_kib, 2),
        "passes_lt_450kib_gate": combined_kib < 450.0,
        "top_card_relic_synergies": top_cr_pairs[:12],
        "top_instant_pickup_relics": top_inst,
        "wall_seconds": wall_s,
    }
    (cf_dir / f"w205_summary_{role}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[W2-05 {role} DONE in {wall_s:.1f}s] combined_kib={combined_kib:.1f} checked_frames={mutated_checked_frames}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True, help="Whitebox v2 root containing tier12k/")
    ap.add_argument("--lens-ro-dir", type=Path, default=None, help="Path to spirelens/server (auto-detected if omitted)")
    ap.add_argument("--radar-models-dir", type=Path, default=None)
    ap.add_argument("--tier-subdir", type=str, default="tier12k")
    ap.add_argument("--roles", type=str, default=",".join(CHARACTERS))
    ap.add_argument("--anchors", type=int, default=200)
    ap.add_argument("--triplets-per-anchor", type=int, default=4)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads-per-role", type=int, default=6)
    args = ap.parse_args()

    os.umask(0o077)
    roles = [r.strip().upper() for r in args.roles.split(",") if r.strip()]
    for r in roles:
        if r not in CHARACTERS:
            ap.error(f"Unknown role {r}")

    lens_ro_dir = args.lens_ro_dir
    if lens_ro_dir is None:
        for cand_l in (args.out_dir / "lens_ro_v2", Path(__file__).resolve().parent.parent.parent / "server"):
            if (cand_l / "frame_mutator.py").is_file():
                lens_ro_dir = cand_l
                break
    if lens_ro_dir is None or not lens_ro_dir.exists():
        ap.error("Could not locate spirelens/server; pass --lens-ro-dir explicitly.")

    radar_dir = args.radar_models_dir or (args.base / "interp-advisor-20261205/v22/models_final")
    if not radar_dir.exists():
        radar_dir = args.base / "interp-advisor-20261205/v22/models"

    t0 = time.perf_counter()
    job_args = [
        (
            r,
            str(args.base),
            str(args.out_dir),
            str(lens_ro_dir),
            str(radar_dir),
            args.tier_subdir,
            args.threads_per_role,
            args.anchors,
            args.triplets_per_anchor,
        )
        for r in roles
    ]
    eff_w = max(1, min(int(args.workers), len(job_args)))
    if eff_w == 1:
        outs = [_role_worker(ja) for ja in job_args]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=eff_w) as pool:
            outs = pool.map(_role_worker, job_args)

    # Aggregate any per-role w205_summary_<CHAR>.json present in out_dir/counterfactuals
    cf_dir = args.out_dir / "counterfactuals"
    per_role: dict[str, Any] = {o["role"]: o for o in outs}
    for ch in CHARACTERS:
        sp = cf_dir / f"w205_summary_{ch}.json"
        if ch not in per_role and sp.is_file():
            per_role[ch] = json.loads(sp.read_text(encoding="utf-8"))

    rep = {
        "schema": "spirelens_whitebox_v2_w205_relic_and_card_synergy_v1",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "roles_present": sorted(per_role.keys()),
        "all_6_roles_complete": len(per_role) == 6,
        "all_pass_273_relics_gate": all(v["relics_covered"] == 273 for v in per_role.values()),
        "all_pass_lt_450kib_gate": all(v["passes_lt_450kib_gate"] for v in per_role.values()),
        "wall_seconds_invocation": round(time.perf_counter() - t0, 2),
        "per_role": per_role,
    }
    rep_p = cf_dir / "w205_relic_synergy_report.json"
    rep_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.chmod(rep_p, 0o600)
    print(json.dumps({"status": "OK", "roles": sorted(per_role.keys()), "wall_seconds": rep["wall_seconds_invocation"]}), flush=True)


if __name__ == "__main__":
    main()
