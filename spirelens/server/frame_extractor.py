#!/usr/bin/env python3
"""Extracts public game-state dicts, action labels, counterfactual virtual states,
and combat dominance snapshots from raw binary SpireHost OBS frames.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from exact_mechanics import META_SCALING_CARDS, _card_props, initial_relic_counter, rest_heal_amount
from radar_engine import (
    IndependentRadarEngine,
    UPON_PICKUP_SIM_RELICS,
    apply_upon_pickup_relic_state,
    edit_deck,
    upgrade_deck_card,
)
from spire.proto import Frame
from spire.schema import (
    ActionCol,
    CardCol,
    CardSelectSub,
    CostFlag,
    CreatureCol,
    CreatureKind,
    G,
    HandFlag,
    IntentCol,
    ItemZone,
    Kind,
    MapNodeCol,
    OptionCol,
    OptionFlag,
    OptionKind,
    PotionCol,
    PowerCol,
    PubCardRowExtraCol,
    PubRunCol,
    RelicCol,
    SeatCol,
    Table,
    VarCol,
    Verb,
    Zone,
)


ETERNAL_KEYWORD_BIT = 1 << 6  # CardKeyword.Eternal == 7 -> HookCache bit (7 - 1) == 6


def card_cf_key(prefix: str, cid: str, upg: int, ench: str = "") -> str:
    """Match HoverDetector and LensHighlighter, using the pre-edit level."""
    return f"{prefix}_{cid}_{upg}" + (f"_e_{ench}" if ench else "")


def extract_unremovable_deck_cards(frame: Frame, vocab: Any) -> list[list[Any]]:
    """Extract deck cards carrying runtime CardKeyword.Eternal (cannot be removed at shops/events)."""
    tbl = frame.table(Table.CARDS)
    if len(tbl) == 0:
        return []
    z_deck = int(Zone.DECK)
    found: set[tuple[str, int, str]] = set()
    for row in tbl:
        if int(row[CardCol.ZONE]) != z_deck or int(row[CardCol.SEAT]) != 0:
            continue
        if int(row[CardCol.COUNT]) <= 0:
            continue
        if (int(row[CardCol.KEYWORD_BITS]) & ETERNAL_KEYWORD_BIT) != 0:
            cname = vocab.name("card", int(row[CardCol.CARD_ID]))
            upg = int(row[CardCol.UPGRADE_LEVEL])
            eid = int(row[CardCol.ENCHANT_ID])
            ename = vocab.name("enchantment", eid) if eid > 1 else ""
            found.add((cname, upg, ename))
    return [[c, u, e] for (c, u, e) in sorted(found)]


def extract_deck_multiset(frame: Frame, vocab: Any) -> list[list[Any]]:
    """Extract canonical sorted Zone.DECK multiset from frame if present."""
    tbl = frame.table(Table.CARDS)
    if len(tbl) == 0:
        return []
    z_deck = int(Zone.DECK)
    agg: dict[tuple[str, int, str], int] = defaultdict(int)
    for row in tbl:
        if int(row[CardCol.ZONE]) != z_deck or int(row[CardCol.SEAT]) != 0:
            continue
        cnt = int(row[CardCol.COUNT])
        if cnt <= 0:
            continue
        cname = vocab.name("card", int(row[CardCol.CARD_ID]))
        upg = int(row[CardCol.UPGRADE_LEVEL])
        eid = int(row[CardCol.ENCHANT_ID])
        ename = vocab.name("enchantment", eid) if eid > 1 else ""
        agg[(cname, upg, ename)] += cnt
    return [[c, u, e, n] for (c, u, e), n in sorted(agg.items())]


def extract_deck_fallback_from_combat(frame: Frame, vocab: Any) -> list[list[Any]]:
    """Fallback when first frame received is already mid-combat (sum HAND+DRAW+DISCARD+EXHAUST)."""
    tbl = frame.table(Table.CARDS)
    combat_zones = {int(Zone.HAND), int(Zone.DRAW), int(Zone.DISCARD), int(Zone.EXHAUST), int(Zone.PLAY)}
    agg: dict[tuple[str, int, str], int] = defaultdict(int)
    for row in tbl:
        if int(row[CardCol.ZONE]) not in combat_zones or int(row[CardCol.SEAT]) != 0:
            continue
        cnt = max(1, int(row[CardCol.COUNT]))
        cname = vocab.name("card", int(row[CardCol.CARD_ID]))
        upg = int(row[CardCol.UPGRADE_LEVEL])
        eid = int(row[CardCol.ENCHANT_ID])
        ename = vocab.name("enchantment", eid) if eid > 1 else ""
        agg[(cname, upg, ename)] += cnt
    return [[c, u, e, n] for (c, u, e), n in sorted(agg.items())]


def extract_public_state(
    frame: Frame,
    vocab: Any,
    cached_deck: list[list[Any]] | None = None,
) -> tuple[dict[str, Any], list[list[Any]]]:
    """Extract normalized public state dict matching RadarFeatureBuilder + updated master deck cache."""
    gv = frame.gvals
    seat = frame.table(Table.SEATS)
    hp = int(seat[0, SeatCol.HP]) if len(seat) else 80
    max_hp = int(seat[0, SeatCol.MAX_HP]) if len(seat) else 80
    gold = int(seat[0, SeatCol.GOLD]) if len(seat) else 0
    pot_slots = int(seat[0, SeatCol.POTION_SLOTS]) if len(seat) else 2
    max_energy = int(seat[0, SeatCol.MAX_ENERGY]) if len(seat) else 3
    char_id_val = int(seat[0, SeatCol.CHARACTER_ID]) if len(seat) else 0
    char_nm = vocab.name("character", char_id_val) if char_id_val > 1 else "IRONCLAD"

    act_id_val = int(gv[G.ACT_ID])
    act_nm = vocab.name("act", act_id_val) if act_id_val > 1 else "OVERGROWTH"
    boss_id = int(gv[G.BOSS_ENCOUNTER])
    boss2_id = int(gv[G.SECOND_BOSS_ENCOUNTER])
    boss_nm = vocab.name("encounter", boss_id) if boss_id > 1 else ""
    boss2_nm = vocab.name("encounter", boss2_id) if boss2_id > 1 else ""

    deck_now = extract_deck_multiset(frame, vocab)
    if deck_now:
        deck_use = deck_now
    elif cached_deck:
        deck_use = [list(x) for x in cached_deck]
    else:
        deck_use = extract_deck_fallback_from_combat(frame, vocab)

    # Owned relics
    rtbl = frame.table(Table.RELICS)
    relics: list[list[Any]] = []
    for row in rtbl:
        if int(row[RelicCol.ZONE]) == int(ItemZone.OWNED) and int(row[RelicCol.SEAT]) == 0:
            relics.append([vocab.name("relic", int(row[RelicCol.RELIC_ID])), int(row[RelicCol.COUNTER])])
    relics.sort(key=lambda x: (x[0], x[1]))

    # Owned potions
    ptbl = frame.table(Table.POTIONS)
    potion_belt: list[list[Any]] = []
    for row in ptbl:
        if int(row[PotionCol.ZONE]) == int(ItemZone.OWNED) and int(row[PotionCol.SEAT]) == 0:
            potion_belt.append([int(row[PotionCol.SLOT]), vocab.name("potion", int(row[PotionCol.POTION_ID]))])
    potion_belt.sort()
    potions = sorted(pid for _, pid in potion_belt)

    unremovable_now = extract_unremovable_deck_cards(frame, vocab)
    room_type_id = int(gv[G.ROOM_TYPE])
    room_type_nm = vocab.name("enum:RoomType", room_type_id) if room_type_id > 1 else ""
    last_won_rt_id = int(gv[G.LAST_WON_ROOM_TYPE])
    last_won_rt_nm = vocab.name("enum:RoomType", last_won_rt_id) if last_won_rt_id > 1 else ""
    in_combat_flag = (int(frame.kind) == int(Kind.COMBAT)) or (int(gv[G.IN_COMBAT]) != 0)

    # Extract public run history from PUB_RUN (Table 21) when present
    last_elite_nm = ""
    last_normal_nm = ""
    act_normal_visited = 0
    act_elite_visited = 0
    act_weak_pool_len = 3 if int(gv[G.ACT_INDEX]) == 0 else 2
    removals_used = 0
    next_removal_price = 75
    try:
        pr = frame.pub_run
        if pr is not None and len(pr) > 0 and pr.shape[1] >= 7:
            removals_used = max(0, int(pr[0, int(PubRunCol.REMOVALS_USED)]))
            nrp = int(pr[0, int(PubRunCol.NEXT_REMOVAL_PRICE)])
            if nrp > 0:
                next_removal_price = nrp
            act_normal_visited = max(0, int(pr[0, int(PubRunCol.ACT_NORMAL_VISITED)]))
            act_elite_visited = max(0, int(pr[0, int(PubRunCol.ACT_ELITE_VISITED)]))
            wpl = int(pr[0, int(PubRunCol.ACT_WEAK_POOL_LEN)])
            if wpl >= 0:
                act_weak_pool_len = wpl
            ln_id = int(pr[0, int(PubRunCol.LAST_NORMAL_ENCOUNTER)])
            if ln_id > 1:
                last_normal_nm = vocab.name("encounter", ln_id)
            le_id = int(pr[0, int(PubRunCol.LAST_ELITE_ENCOUNTER)])
            if le_id > 1:
                last_elite_nm = vocab.name("encounter", le_id)
    except Exception:
        pass

    state = {
        "character": char_nm,
        "ascension": int(gv[G.ASCENSION]),
        "act_name": act_nm,
        "act_index": int(gv[G.ACT_INDEX]),
        "act_floor": int(gv[G.ACT_FLOOR]),
        "total_floor": int(gv[G.TOTAL_FLOOR]),
        "room_type": room_type_nm,
        "last_won_room_type": last_won_rt_nm,
        "in_combat": in_combat_flag,
        "boss_encounter": boss_nm,
        "second_boss_encounter": boss2_nm,
        "last_elite_encounter": last_elite_nm,
        "last_normal_encounter": last_normal_nm,
        "act_normal_visited": act_normal_visited,
        "act_elite_visited": act_elite_visited,
        "act_weak_pool_len": act_weak_pool_len,
        "removals_used": removals_used,
        "next_removal_price": next_removal_price,
        "hp": hp,
        "max_hp": max_hp,
        "gold": gold,
        "potion_slots": pot_slots,
        "max_energy": max(1, max_energy),
        "combats_won": int(gv[G.COMBATS_WON]),
        "elites_won": int(gv[G.ELITES_WON]),
        "bosses_won": int(gv[G.BOSSES_WON]),
        "deck": deck_use,
        "unremovable_cards": unremovable_now,
        "relics": relics,
        "potions": potions,
        "potion_belt": potion_belt,
    }
    return state, deck_use


def resolve_analysis_state(state: dict[str, Any]) -> dict[str, Any]:
    """Return the effective evaluation state for Slot-2 RadarNet / Wishlist / v2 analytics.

    Right after defeating Act 1 Boss (OVERGROWTH/UNDERDOCKS) or Act 2 Boss (HIVE), the player
    is still technically inside the old act's Boss room during post-boss rewards / card reward /
    relic selection before transitioning. Shift Slot-2 analysis forward to the upcoming Act
    (HIVE for post-Act-1-Boss, GLORY for post-Act-2-Boss) using the projected post-act heal HP
    (A5+: +75% missing HP; A0-A4: full HP) while leaving Slot-1 raw OBS frames untouched.
    """
    in_combat = bool(state.get("in_combat", False))
    act_idx = int(state.get("act_index", 0))
    act_nm = str(state.get("act_name", "OVERGROWTH"))
    room_type = str(state.get("room_type", ""))
    bosses_won = int(state.get("bosses_won", 0))

    is_post_boss = (
        (not in_combat)
        and (act_idx in (0, 1))
        and (room_type == "Boss" or bosses_won > act_idx)
    )
    if not is_post_boss:
        return state

    next_act_name = "HIVE" if act_idx == 0 else "GLORY"
    next_act_idx = act_idx + 1
    cur_hp = max(1, int(state.get("hp", 80)))
    max_hp = max(1, int(state.get("max_hp", 80)))
    asc = int(state.get("ascension", 10))
    missing = max(0, max_hp - cur_hp)
    heal_frac = 0.75 if asc >= 5 else 1.0
    projected_hp = min(max_hp, max(cur_hp, cur_hp + round(heal_frac * missing)))

    eff = dict(state)
    eff["act_name"] = next_act_name
    eff["act_index"] = next_act_idx
    eff["act_floor"] = 1
    eff["total_floor"] = int(state.get("total_floor", 1)) + 1
    eff["boss_encounter"] = ""
    eff["second_boss_encounter"] = ""
    eff["last_elite_encounter"] = ""
    eff["last_normal_encounter"] = ""
    eff["act_normal_visited"] = 0
    eff["act_elite_visited"] = 0
    eff["act_weak_pool_len"] = 2
    eff["hp"] = projected_hp
    eff["raw_hp"] = cur_hp
    eff["post_boss_next_act"] = True
    eff["source_act_name"] = act_nm
    eff["source_act_floor"] = int(state.get("act_floor", 1))
    return eff


def legal_event_options(frame: Frame):
    """Yield action index, actual button position and source row on a live event page."""
    if int(frame.kind) != int(Kind.EVENT) or int(frame.gvals[G.EVENT_FLAGS]) & 4:
        return
    opts = frame.table(Table.OPTIONS)
    for ai, act in enumerate(frame.table(Table.ACTIONS)):
        if int(act[ActionCol.VERB]) != int(Verb.CHOOSE_OPTION) or int(act[ActionCol.SRC_TABLE]) != int(Table.OPTIONS):
            continue
        row = int(act[ActionCol.SRC_ROW])
        if not 0 <= row < len(opts) or int(opts[row, OptionCol.KIND]) != int(OptionKind.EVENT_OPTION):
            continue
        if int(opts[row, OptionCol.FLAGS]) & (OptionFlag.LOCKED | OptionFlag.IS_PROCEED):
            continue
        pos = int(opts[row, OptionCol.POS])
        if pos >= 0:
            yield ai, pos, row


def describe_actions_and_virtual_states(
    frame: Frame,
    state: dict[str, Any],
    vocab: Any,
    engine: IndependentRadarEngine,
    lang: str = "zh",
    preferred_smith_card: str | dict[str, Any] | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Decode every legal action into human-readable labels and optional virtual states for ΔRadar & [精确机制]."""
    is_en = (lang or "zh").strip().lower().startswith("en")
    acts = frame.table(Table.ACTIONS)
    cards = frame.table(Table.CARDS)
    pots = frame.table(Table.POTIONS)
    opts = frame.table(Table.OPTIONS)
    rels = frame.table(Table.RELICS)
    cres = frame.table(Table.CREATURES)
    mnodes = frame.table(Table.MAP_NODES)
    kind = int(frame.kind)
    in_combat = (kind == int(Kind.COMBAT)) or (int(frame.gvals[G.IN_COMBAT]) != 0)

    labels: list[str] = []
    cf_candidates: list[dict[str, Any]] = []
    seen_cf_keys: set[str] = set()

    def _add_cf(item: dict[str, Any]) -> None:
        k = str(item.get("key", ""))
        if k and k in seen_cf_keys:
            return
        if k:
            seen_cf_keys.add(k)
        cf_candidates.append(item)

    for ai in range(len(acts)):
        verb = int(acts[ai, ActionCol.VERB])
        stbl = int(acts[ai, ActionCol.SRC_TABLE])
        srow = int(acts[ai, ActionCol.SRC_ROW])
        trow = int(acts[ai, ActionCol.TGT_ROW])

        lbl = Verb(verb).name if verb in Verb._value2member_map_ else f"VERB_{verb}"
        if verb == int(Verb.END_TURN):
            lbl = "End Turn" if is_en else "结束回合"
        elif verb == int(Verb.SKIP):
            lbl = "Skip" if is_en else "跳过"
        elif verb == int(Verb.PROCEED):
            lbl = "Proceed" if is_en else "继续前进"
        elif verb == int(Verb.CANCEL):
            lbl = "Cancel" if is_en else "取消"
        elif verb == int(Verb.CONFIRM_SELECTION):
            lbl = "Confirm" if is_en else "确认选择"
        elif verb == int(Verb.OPEN_CHEST):
            lbl = "Open Chest" if is_en else "打开宝箱"
        elif verb == int(Verb.PLAY_CARD) and stbl == int(Table.CARDS) and 0 <= srow < len(cards):
            cid = vocab.name("card", int(cards[srow, CardCol.CARD_ID]))
            upg = int(cards[srow, CardCol.UPGRADE_LEVEL])
            cdisp = engine.card_label(cid, upg, lang=lang)
            if 0 <= trow < len(cres):
                enm_id = vocab.name("monster", int(cres[trow, CreatureCol.MODEL_ID]))
                enm = engine.monster_label(enm_id, lang=lang)
                lbl = f"Play [{cdisp}] → {enm}" if is_en else f"打出 [{cdisp}] → {enm}"
            else:
                lbl = f"Play [{cdisp}]" if is_en else f"打出 [{cdisp}]"
        elif verb == int(Verb.PICK_OFFER_CARD) and stbl == int(Table.CARDS) and 0 <= srow < len(cards):
            cid = vocab.name("card", int(cards[srow, CardCol.CARD_ID]))
            upg = int(cards[srow, CardCol.UPGRADE_LEVEL])
            eid_o = int(cards[srow, CardCol.ENCHANT_ID])
            ename_o = vocab.name("enchantment", eid_o) if eid_o > 1 else ""
            cdisp = engine.card_label(cid, upg, lang=lang)
            lbl = f"Take [{cdisp}]" if is_en else f"拿牌 [{cdisp}]"
            if not in_combat:
                vst = dict(state)
                vst["deck"] = edit_deck(state["deck"], add_cards=[(cid, upg, ename_o, 1)])
                _add_cf({
                    "action_idx": ai,
                    "key": card_cf_key("pick", cid, upg, ename_o),
                    "enchantment": ename_o,
                    "label": f"Take [{cdisp}]" if is_en else f"拿 [{cdisp}]",
                    "edit_kind": "add_card",
                    "card_id": cid,
                    "upgrade": upg,
                    "state": vst,
                })
        elif verb == int(Verb.SELECT_CARD) and stbl == int(Table.CARDS) and 0 <= srow < len(cards):
            cid = vocab.name("card", int(cards[srow, CardCol.CARD_ID]))
            upg = int(cards[srow, CardCol.UPGRADE_LEVEL])
            eid_s = int(cards[srow, CardCol.ENCHANT_ID])
            ename_s = vocab.name("enchantment", eid_s) if eid_s > 1 else ""
            cdisp = engine.card_label(cid, upg, lang=lang)
            lbl = f"Pick [{cdisp}]" if is_en else f"选择 [{cdisp}]"
            # Attach exact counterfactual state on out-of-combat deck edit & card reward selection screens!
            sub = int(frame.gvals[G.KIND_SUB])
            if not in_combat and kind == int(Kind.CARD_SELECT):
                if sub == int(CardSelectSub.DECK_UPGRADE) and upg < engine.max_upgrade_level.get(cid, 0):
                    vst = dict(state)
                    vst["deck"] = upgrade_deck_card(state["deck"], cid, upg=upg, ench=ename_s)
                    _add_cf({
                        "action_idx": ai,
                        "key": card_cf_key("upg", cid, upg, ename_s),
                        "enchantment": ename_s,
                        "from_upgrade": upg,
                        "model_level_capped": upg >= 3,
                        "label": f"Upgrade [{cdisp}]" if is_en else f"升级 [{cdisp}]",
                        "edit_kind": "upgrade_card",
                        "card_id": cid,
                        "upgrade": upg,
                        "state": vst,
                    })
                elif sub == int(CardSelectSub.DECK_REMOVAL):
                    vst = dict(state)
                    vst["deck"] = edit_deck(state["deck"], remove_cards=[(cid, upg, ename_s, 1)])
                    _add_cf({
                        "action_idx": ai,
                        "key": card_cf_key("rem", cid, upg, ename_s),
                        "enchantment": ename_s,
                        "label": f"Remove [{cdisp}]" if is_en else f"删牌 [{cdisp}]",
                        "edit_kind": "remove_card",
                        "card_id": cid,
                        "upgrade": upg,
                        "state": vst,
                    })
                elif sub in (int(CardSelectSub.CHOOSE_A_CARD), int(CardSelectSub.SIMPLE_GRID_REWARDS)):
                    vst = dict(state)
                    vst["deck"] = edit_deck(state["deck"], add_cards=[(cid, upg, ename_s, 1)])
                    _add_cf({
                        "action_idx": ai,
                        "key": card_cf_key("pick", cid, upg, ename_s),
                        "enchantment": ename_s,
                        "label": f"Take [{cdisp}]" if is_en else f"拿 [{cdisp}]",
                        "edit_kind": "add_card",
                        "card_id": cid,
                        "upgrade": upg,
                        "state": vst,
                    })
        elif verb in (int(Verb.USE_POTION), int(Verb.DISCARD_POTION)) and stbl == int(Table.POTIONS) and 0 <= srow < len(pots):
            pid = vocab.name("potion", int(pots[srow, PotionCol.POTION_ID]))
            pdisp = engine.potion_label(pid, lang=lang)
            if is_en:
                act_s = "Use Potion" if verb == int(Verb.USE_POTION) else "Discard Potion"
            else:
                act_s = "使用药水" if verb == int(Verb.USE_POTION) else "丢弃药水"
            lbl = f"{act_s} [{pdisp}]"
        elif verb == int(Verb.TRAVEL) and stbl == int(Table.MAP_NODES) and 0 <= srow < len(mnodes):
            pt_id = int(mnodes[srow, MapNodeCol.POINT_TYPE])
            pt_nm = vocab.name("enum:MapPointType", pt_id) if "enum:MapPointType" in vocab else str(pt_id)
            row_i = int(mnodes[srow, MapNodeCol.ROW])
            col_i = int(mnodes[srow, MapNodeCol.COL])
            lbl = f"Go {pt_nm} (r{row_i} c{col_i})" if is_en else f"前往 {pt_nm} (行{row_i}列{col_i})"
        elif verb == int(Verb.CHOOSE_OPTION) and stbl == int(Table.OPTIONS) and 0 <= srow < len(opts):
            okind = int(opts[srow, OptionCol.KIND])
            key_id = int(opts[srow, OptionCol.KEY_ID])
            price = int(opts[srow, OptionCol.PRICE])
            rtbl = int(opts[srow, OptionCol.REF_TABLE])
            rrow = int(opts[srow, OptionCol.REF_ROW])
            if okind == int(OptionKind.REST_OPTION):
                rnm = vocab.name("rest_option", key_id) if "rest_option" in vocab else str(key_id)
                if rnm == "HEAL":
                    heal_amt = rest_heal_amount(state["max_hp"], {r[0] for r in state.get("relics", [])})
                    new_hp = min(state["max_hp"], state["hp"] + heal_amt)
                    lbl = f"Rest Heal ({state['hp']}→{new_hp} HP)" if is_en else f"火堆休息回血 ({state['hp']}→{new_hp} HP)"
                    vst = dict(state)
                    vst["hp"] = new_hp
                    _add_cf({
                        "action_idx": ai,
                        "key": "rest_heal",
                        "label": f"Rest (+{new_hp - state['hp']} HP)" if is_en else f"休息回血 (+{new_hp - state['hp']} HP)",
                        "edit_kind": "hp_delta",
                        "state": vst,
                    })
                elif rnm == "SMITH":
                    lbl = "Smith (Upgrade)" if is_en else "火堆锻造升级"
                    # Prefer wishlist top_upgrade[0] when available (supports multi-upgrade cards too)
                    def _can_upg_row(cn_s: str, u_i: int) -> bool:
                        max_u = int(getattr(engine, "max_upgrade_level", {}).get(cn_s, 1 if cn_s in engine.upgradable_cards else 0))
                        return u_i < max_u

                    up_pair: tuple[str, int, str] | None = None
                    if isinstance(preferred_smith_card, dict):
                        wanted = (str(preferred_smith_card["card_id"]), int(preferred_smith_card["from_upgrade"]),
                                  str(preferred_smith_card.get("enchantment") or ""))
                        if _can_upg_row(*wanted[:2]) and any(tuple(row[:3]) == wanted for row in state.get("deck", [])):
                            up_pair = wanted
                    elif preferred_smith_card:
                        up_pair = next(
                            ((str(cn), int(u), str(en or "")) for cn, u, en, _ in state.get("deck", []) if str(cn) == preferred_smith_card and _can_upg_row(str(cn), int(u))),
                            None,
                        )
                    if up_pair is None:
                        up_pair = next(
                            ((str(cn), int(u), str(en or "")) for cn, u, en, _ in state.get("deck", []) if _can_upg_row(str(cn), int(u)) and not str(cn).startswith(("STRIKE_", "DEFEND_"))),
                            None,
                        ) or next(
                            ((str(cn), int(u), str(en or "")) for cn, u, en, _ in state.get("deck", []) if _can_upg_row(str(cn), int(u))),
                            None,
                        )
                    if up_pair is not None:
                        up_cand, up_cur, up_ench = up_pair
                        udisp = engine.card_label(up_cand, up_cur + 1, lang=lang)
                        vst = dict(state)
                        vst["deck"] = upgrade_deck_card(state["deck"], up_cand, upg=up_cur, ench=up_ench)
                        _add_cf({
                            "action_idx": ai,
                            "key": "rest_smith",
                            "label": f"Smith [{udisp}]" if is_en else f"锻造 [{udisp}]",
                            "edit_kind": "upgrade_card",
                            "card_id": up_cand,
                            "upgrade": up_cur,
                            "from_upgrade": up_cur,
                            "enchantment": up_ench,
                            "model_level_capped": up_cur >= 3,
                            "state": vst,
                        })
                else:
                    lbl = f"Rest [{rnm}]" if is_en else f"火堆选项 [{rnm}]"
            elif okind == int(OptionKind.SHOP_ENTRY):
                if rtbl == int(Table.CARDS) and 0 <= rrow < len(cards):
                    cid = vocab.name("card", int(cards[rrow, CardCol.CARD_ID]))
                    upg = int(cards[rrow, CardCol.UPGRADE_LEVEL])
                    eid_sh = int(cards[rrow, CardCol.ENCHANT_ID])
                    ename_sh = vocab.name("enchantment", eid_sh) if eid_sh > 1 else ""
                    cdisp = engine.card_label(cid, upg, lang=lang)
                    lbl = f"Buy [{cdisp}] ({price}G)" if is_en else f"商店买牌 [{cdisp}] ({price}G)"
                    vst = dict(state)
                    vst["deck"] = edit_deck(state["deck"], add_cards=[(cid, upg, ename_sh, 1)])
                    vst["gold"] = max(0, state["gold"] - max(0, price))
                    _add_cf({
                        "action_idx": ai,
                        "key": card_cf_key("shop", cid, upg, ename_sh),
                        "enchantment": ename_sh,
                        "label": f"Buy [{cdisp}]" if is_en else f"购买 [{cdisp}]",
                        "edit_kind": "add_card",
                        "card_id": cid,
                        "upgrade": upg,
                        "price": max(0, price),
                        "state": vst,
                    })
                elif rtbl == int(Table.POTIONS) and 0 <= rrow < len(pots):
                    pid = vocab.name("potion", int(pots[rrow, PotionCol.POTION_ID]))
                    pdisp = engine.potion_label(pid, lang=lang)
                    lbl = f"Buy Potion [{pdisp}] ({price}G)" if is_en else f"商店买药 [{pdisp}] ({price}G)"
                    if len(state.get("potions", [])) < int(state.get("potion_slots", 2)):
                        vst = dict(state)
                        vst["potions"] = sorted(list(state.get("potions", [])) + [pid])
                        if "potion_belt" in state:
                            occupied = {slot for slot, _ in state["potion_belt"]}
                            slot = next(i for i in range(int(state["potion_slots"])) if i not in occupied)
                            vst["potion_belt"] = sorted([*state["potion_belt"], [slot, pid]])
                        vst["gold"] = max(0, state["gold"] - max(0, price))
                        _add_cf({
                            "action_idx": ai,
                            "key": f"shop_pot_{pid}",
                            "label": f"Buy [{pdisp}]" if is_en else f"买药 [{pdisp}]",
                            "edit_kind": "add_potion",
                            "potion_id": pid,
                            "price": max(0, price),
                            "state": vst,
                        })
                elif rtbl == int(Table.RELICS) and 0 <= rrow < len(rels):
                    rid = vocab.name("relic", int(rels[rrow, RelicCol.RELIC_ID]))
                    rdisp = engine.relic_label(rid, lang=lang)
                    lbl = f"Buy Relic [{rdisp}] ({price}G)" if is_en else f"商店买遗物 [{rdisp}] ({price}G)"
                    if rid in UPON_PICKUP_SIM_RELICS:
                        vst, _, simulated = apply_upon_pickup_relic_state(state, rid, engine, price=price, lang=lang)
                    else:
                        vst = dict(state)
                        simulated = True
                        vst["relics"] = sorted(list(state.get("relics", [])) + [[rid, initial_relic_counter(rid)]])
                        vst["gold"] = max(0, state["gold"] - max(0, price))
                    if simulated:
                        _add_cf({
                            "action_idx": ai,
                            "key": f"shop_rel_{rid}",
                            "label": f"Buy [{rdisp}]" if is_en else f"买遗物 [{rdisp}]",
                            "edit_kind": "add_relic",
                            "relic_id": rid,
                            "price": max(0, price),
                            "state": vst,
                        })
                else:
                    sec = vocab.name("shop_section", key_id) if "shop_section" in vocab else str(key_id)
                    lbl = f"Shop [{sec}] ({price}G)" if is_en else f"商店 [{sec}] ({price}G)"
                    if sec == "CARD_REMOVAL":
                        rem_c = engine.pick_best_default_removal(state)
                        if rem_c is not None:
                            rc_disp = engine.card_label(rem_c[0], rem_c[1], lang=lang)
                            vst = dict(state)
                            vst["deck"] = edit_deck(state["deck"], remove_cards=[(*rem_c, 1)])
                            vst["gold"] = max(0, state["gold"] - max(0, price))
                            _add_cf({
                                "action_idx": ai,
                                "key": "shop_rem",
                                "label": f"Remove [{rc_disp}]" if is_en else f"删牌 [{rc_disp}]",
                                "edit_kind": "remove_card",
                                "card_id": rem_c[0],
                                "upgrade": rem_c[1],
                                "enchantment": rem_c[2],
                                "price": max(0, price),
                                "state": vst,
                            })
            elif okind == int(OptionKind.CARD_REWARD_ALT):
                alt = vocab.name("card_reward_alt", key_id) if "card_reward_alt" in vocab else str(key_id)
                if alt == "SKIP":
                    lbl = "Skip Card Reward" if is_en else "跳过选牌"
                else:
                    lbl = f"Card Reward [{alt}]" if is_en else f"牌奖选项 [{alt}]"
            elif okind == int(OptionKind.EVENT_OPTION):
                idx1 = int(opts[srow, OptionCol.POS]) + 1
                lbl = f"Event Option #{idx1}" if is_en else f"事件选项 #{idx1}"
                # Only an actual relic icon is an offered relic. Hover-tip model
                # references alone do not guarantee a pickup on this page.
                flags = int(opts[srow, OptionCol.FLAGS])
                if (idx1 > 0 and kind == int(Kind.EVENT) and int(frame.gvals[G.EVENT_FLAGS]) & 2
                        and not int(frame.gvals[G.EVENT_FLAGS]) & 4
                        and not flags & (OptionFlag.LOCKED | OptionFlag.LETHAL | OptionFlag.IS_PROCEED)
                        and rtbl == int(Table.RELICS) and 0 <= rrow < len(rels)):
                    rid = vocab.name("relic", int(rels[rrow, RelicCol.RELIC_ID]))
                    if rid in UPON_PICKUP_SIM_RELICS:
                        vst, note, simulated = apply_upon_pickup_relic_state(state, rid, engine, lang=lang)
                        lbl = f"{engine.relic_label(rid, lang=lang)} · {note}"
                        if simulated:
                            _add_cf({"action_idx": ai, "key": f"event_opt_{idx1 - 1}", "label": lbl,
                                     "edit_kind": "add_relic", "relic_id": rid, "state": vst})
            elif okind == int(OptionKind.REWARD_ITEM):
                idx1 = int(opts[srow, OptionCol.POS]) + 1
                lbl = f"Claim Reward #{idx1}" if is_en else f"领取战利品 #{idx1}"
            else:
                lbl = f"Option #{ai}" if is_en else f"选项 #{ai}"
        labels.append(lbl)

    return labels, cf_candidates


def extract_combat_dominance_snapshot(
    frame: Frame,
    vocab: Any,
    builder: Any,
    top_action_idx: int,
) -> dict[str, Any]:
    """Build exact public combat snapshot for Option-A check_combat_dominance()."""
    seat = frame.table(Table.SEATS)
    cres = frame.table(Table.CREATURES)
    pwrs = frame.table(Table.POWERS)
    ints = frame.table(Table.INTENTS)
    cards = frame.table(Table.CARDS)
    vars_t = frame.table(Table.VARS)
    rels = frame.table(Table.RELICS)
    pots = frame.table(Table.POTIONS)
    acts = frame.table(Table.ACTIONS)

    hp = int(seat[0, SeatCol.HP]) if len(seat) else 1
    max_hp = int(seat[0, SeatCol.MAX_HP]) if len(seat) else 1
    p_block = int(seat[0, SeatCol.BLOCK]) if len(seat) else 0
    energy = int(seat[0, SeatCol.ENERGY]) if len(seat) else 0
    cards_played = int(seat[0, SeatCol.CARDS_PLAYED_TURN]) if len(seat) else 0
    p_crow = int(seat[0, SeatCol.CREATURE_ROW]) if len(seat) else -1

    # Map powers by creature row
    powers_by_cre: dict[int, dict[str, int]] = defaultdict(dict)
    for row in pwrs:
        orow = int(row[PowerCol.OWNER_ROW])
        pnm = vocab.name("power", int(row[PowerCol.POWER_ID]))
        powers_by_cre[orow][pnm] = int(row[PowerCol.AMOUNT])

    # Map incoming attack damage by enemy creature row
    inc_by_cre: dict[int, int] = defaultdict(int)
    for row in ints:
        orow = int(row[IntentCol.OWNER_ROW])
        dmg0 = int(row[IntentCol.DMG_SEAT0])
        hits = max(1, int(row[IntentCol.HITS]))
        if dmg0 > 0:
            inc_by_cre[orow] += dmg0 * hits

    enemies = []
    for ci in range(len(cres)):
        if int(cres[ci, CreatureCol.KIND]) == int(CreatureKind.ENEMY) and int(cres[ci, CreatureCol.ALIVE]) != 0:
            enemies.append({
                "idx": ci,
                "name": vocab.name("monster", int(cres[ci, CreatureCol.MODEL_ID])),
                "hp": int(cres[ci, CreatureCol.HP]),
                "block": int(cres[ci, CreatureCol.BLOCK]),
                "alive": True,
                "incoming_damage": int(inc_by_cre.get(ci, 0)),
                "powers": dict(powers_by_cre.get(ci, {})),
            })

    # Map shown card vars (Damage / Block) per card row (untargeted / general)
    card_shown_dmg: dict[int, int] = {}
    card_shown_blk: dict[int, int] = {}
    for row in vars_t:
        if int(row[VarCol.OWNER_TABLE]) != int(Table.CARDS):
            continue
        orow = int(row[VarCol.OWNER_ROW])
        vnm = vocab.name("var_name", int(row[VarCol.VAR_ID])) if "var_name" in vocab else ""
        shown = int(row[VarCol.SHOWN])
        if vnm == "Damage":
            # Take conservative min across targets if multiple target rows exist
            card_shown_dmg[orow] = min(shown, card_shown_dmg[orow]) if orow in card_shown_dmg else shown
        elif vnm == "Block":
            card_shown_blk[orow] = shown

    plays: dict[int, dict[int, int]] = defaultdict(dict)
    for ai, action in enumerate(acts):
        if int(action[ActionCol.VERB]) == int(Verb.PLAY_CARD) and int(action[ActionCol.SRC_TABLE]) == int(Table.CARDS):
            plays[int(action[ActionCol.SRC_ROW])][int(action[ActionCol.TGT_ROW])] = ai

    # TinkerTime.RiderEffect.Improvement = 9, grants a permanent upgrade.
    # For older OBS payloads without this public variant info, fail closed
    # only when a Mad Science card is actually present in an active pile.
    riders: dict[int, set[int]] = defaultdict(set)
    extras = frame.pub_card_row_extra
    if extras is not None:
        for row in extras:
            riders[int(row[PubCardRowExtraCol.OWNER_CARD_ROW])].add(int(row[PubCardRowExtraCol.MAD_SCIENCE_RIDER]))
    may_upgrade = False
    hand = []
    combat_pile_card_ids: set[str] = set()
    active_pile_zones = {int(Zone.HAND), int(Zone.DRAW), int(Zone.DISCARD)}
    for ci in range(len(cards)):
        z = int(cards[ci, CardCol.ZONE])
        if int(cards[ci, CardCol.SEAT]) != 0:
            continue
        cname = vocab.name("card", int(cards[ci, CardCol.CARD_ID]))
        if z in active_pile_zones:
            combat_pile_card_ids.add(cname)
            if cname == "MAD_SCIENCE" and (not riders.get(ci) or 9 in riders[ci]):
                may_upgrade = True
        if z != int(Zone.HAND):
            continue
        upg = int(cards[ci, CardCol.UPGRADE_LEVEL])
        props = _card_props(cname, upg, builder)
        hflags = int(cards[ci, CardCol.HAND_FLAGS])
        cflags = int(cards[ci, CardCol.COST_FLAGS])
        dmg = card_shown_dmg.get(ci, int(round(props["damage"])))
        blk = card_shown_blk.get(ci, int(round(props["block"])))
        # Derive self-HP-loss directly from catalog.json HpLoss vars across all 6 characters (+ fallback set)
        cmeta = builder.card_meta_by_name.get(cname) or {}
        cvars = cmeta.get("vars") or {}
        has_hploss_var = isinstance(cvars, dict) and ("HpLoss" in cvars) and (cname != "HAUNT")
        self_dmg = has_hploss_var or (cname in {"BLOODLETTING", "OFFERING", "HEMOKINESIS", "BREAKTHROUGH", "BRAND", "BLOOD_WALL", "DEMONIC_SHIELD", "COMBUST", "BRUTALITY"})
        hand.append({
            "card_row": ci,
            "actions_by_target": plays.get(ci, {}),
            "card_id": cname,
            "cost": int(cards[ci, CardCol.ENERGY_COST]),
            "star_cost": max(0, int(cards[ci, CardCol.STAR_COST])),
            "playable": bool(hflags & int(HandFlag.CAN_PLAY)) and ci in plays,
            "type": props["type"],
            "damage": dmg,
            "block": blk,
            "is_aoe": props["is_aoe"],
            "costs_x": bool(cflags & int(CostFlag.COSTS_X)),
            "self_damage": self_dmg,
        })

    relics_map = {
        vocab.name("relic", int(row[RelicCol.RELIC_ID])): int(row[RelicCol.COUNTER])
        for row in rels
        if int(row[RelicCol.ZONE]) == int(ItemZone.OWNED) and int(row[RelicCol.SEAT]) == 0
    }
    owned_potions = [
        vocab.name("potion", int(row[PotionCol.POTION_ID]))
        for row in pots
        if int(row[PotionCol.ZONE]) == int(ItemZone.OWNED) and int(row[PotionCol.SEAT]) == 0
    ]

    top_act: dict[str, Any] = {}
    if 0 <= top_action_idx < len(acts):
        vb = int(acts[top_action_idx, ActionCol.VERB])
        stbl = int(acts[top_action_idx, ActionCol.SRC_TABLE])
        srow = int(acts[top_action_idx, ActionCol.SRC_ROW])
        trow = int(acts[top_action_idx, ActionCol.TGT_ROW])
        if vb == int(Verb.END_TURN):
            top_act = {"verb": "END_TURN", "action_idx": top_action_idx}
        elif vb == int(Verb.USE_POTION) and stbl == int(Table.POTIONS) and 0 <= srow < len(pots):
            top_act = {"verb": "USE_POTION", "action_idx": top_action_idx,
                       "potion_id": vocab.name("potion", int(pots[srow, PotionCol.POTION_ID]))}
        elif vb == int(Verb.PLAY_CARD) and stbl == int(Table.CARDS) and 0 <= srow < len(cards):
            top_act = {
                "verb": "PLAY_CARD",
                "action_idx": top_action_idx,
                "card_row": srow,
                "card_id": vocab.name("card", int(cards[srow, CardCol.CARD_ID])),
                "target_idx": trow if trow >= 0 else None,
            }

    return {
        "hp": hp,
        "max_hp": max_hp,
        "block": p_block,
        "energy": energy,
        "cards_played_turn": cards_played,
        "player_powers": dict(powers_by_cre.get(p_crow, {})),
        "relics": relics_map,
        "owned_potions": owned_potions,
        "hand": hand,
        "combat_pile_card_ids": sorted(combat_pile_card_ids),
        "may_upgrade_after_combat": may_upgrade,
        "has_meta_scaling_available": bool((combat_pile_card_ids & META_SCALING_CARDS)
                                           - ({"NOT_YET"} if hp >= max_hp else set())),
        "enemies": enemies,
        "top_action": top_act,
    }
