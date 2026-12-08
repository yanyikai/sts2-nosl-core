"""Verify public HP & controlled-input sensitivity on a fixed, single-player card-reward observation.

The network is shared under the live engine lock. A separate AdvisorEngine owns
the replay trackers, so even a failed probe cannot advance the real game.
All gap comparisons use raw pre-mask logits D(A,B) = z(A) - z(B) on legal actions;
masked-action sentinels (-1e9 / -inf) are never treated as real score differences.
"""
from __future__ import annotations

import logging
import math
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from advisor_explain import (
    align_action_identities,
    classify_probe_outcome,
    collect_rule_reasons,
    compute_action_gaps,
    extract_action_identities,
    format_share,
)
from attribution import _clone_mutate_seat, _clone_remove_one_relic, _patch_table_hash
from ablation_engine import (
    _catalog_card_info,
    _catalog_has_card,
    _pick_mechanism_anchors_for_offers,
    ARCHETYPE_ANCHORS,
    count_replaceable_basics,
    detect_card_tags,
    frame_cache_key,
    prioritize_deck_cards_for_ablation,
    prioritize_owned_relics,
)
from frame_mutator import (
    add_deck_cards,
    load_card_catalog,
    mutate_boss_encounter,
    mutate_max_energy,
    mutate_relic_counter,
    remove_deck_card_by_id,
    remove_deck_cards,
    remove_relic_by_id,
    replace_basic_deck_cards,
    replace_deck_cards,
    swap_potion_slots,
    upgrade_card_row,
)
from pick_history import POISON
from radar_dataset import ACT_ENCOUNTERS
from radar_engine import normalize_lang
from reward_comparison import _FIXED, _VARIABLE
from spire.proto import check_frame, parse_frame
from spire.schema import (
    ActionCol,
    CardCol,
    G,
    ItemZone,
    Kind,
    N_COLS,
    OptionCol,
    OptionFlag,
    OptionKind,
    PotionCol,
    PubCardRowExtraCol,
    RelicCol,
    SeatCol,
    Table,
    Verb,
    WORD,
    Zone,
)

log = logging.getLogger(__name__)
_CLOSE = 0.01  # one percentage point of policy mass, not a statistical test
_CLOSE_LOGIT = 0.05
_TIME_LIMIT = 18.0  # Leave headroom for attribution and the client's 30 s socket timeout.
_BATCH_CHUNK = 16
_SILENT_DISCARD_DRAW = frozenset({
    "ACROBATICS", "CALCULATED_GAMBLE", "DAGGER_THROW", "EVISCERATE",
    "HIDDEN_DAGGERS", "PREPARED", "REFLEX", "SNEAKY_STRIKE", "TACTICIAN",
})


def _unavailable(en: bool, reason: str, **extra: Any) -> dict[str, Any]:
    return {
        "status": "unavailable",
        "reason": reason,
        "complete_coverage": False,
        "candidates": [],
        "nearest": None,
        "by_action": {},
        "probes": [],
        "rejected_probes": [],
        "summary": "Not yet verified" if en else "尚未验证",
        "details": "",
        **extra,
    }


def _reward_rows(f, vocab):
    """Only HP-independent public reward actions. Never modify offers, prices or masks."""
    if (not f.is_obs or f.elided or f.kind != Kind.CARD_REWARD or f.gvals[G.IN_COMBAT]
            or f.gvals[G.ASCENSION] != 10 or f.gvals[G.N_SEATS] != 1
            or vocab.name("enum:GameMode", int(f.gvals[G.GAME_MODE])) != "Standard"
            or len(f.table(Table.SEATS)) != 1 or len(f.table(Table.CREATURES))):
        return []
    seat = f.table(Table.SEATS)[0]
    if seat[SeatCol.SEAT] != 0 or not seat[SeatCol.ALIVE] or seat[SeatCol.CREATURE_ROW] != -1:
        return []
    cards, opts = f.table(Table.CARDS), f.table(Table.OPTIONS)
    rows = []
    for i, a in enumerate(f.table(Table.ACTIONS)):
        if a[ActionCol.SEAT] != 0:
            return []
        verb, tab, idx = a[ActionCol.VERB], a[ActionCol.SRC_TABLE], int(a[ActionCol.SRC_ROW])
        if verb == Verb.PICK_OFFER_CARD:
            if (tab != Table.CARDS or not 0 <= idx < len(cards)
                    or cards[idx, CardCol.ZONE] != Zone.OFFER or cards[idx, CardCol.SEAT] != 0):
                return []
        elif verb == Verb.CHOOSE_OPTION:
            if (tab != Table.OPTIONS or not 0 <= idx < len(opts)
                    or opts[idx, OptionCol.KIND] != OptionKind.CARD_REWARD_ALT
                    or int(opts[idx, OptionCol.FLAGS]) & (OptionFlag.LOCKED | OptionFlag.LETHAL)
                    or vocab.name("card_reward_alt", int(opts[idx, OptionCol.KEY_ID])) not in ("SKIP", "REROLL")):
                return []
        elif verb == Verb.DISCARD_POTION:
            continue  # Keep in the model's legal set, never call it a card choice.
        elif verb != Verb.SKIP:
            return []
        rows.append(i)
    return rows


def _rank(actions, count):
    if len(actions) != count or {a["row"] for a in actions} != set(range(count)):
        raise ValueError("incomplete action table")
    legal = [a for a in actions if not a["banned"]]
    if len(legal) < 2 or any(not math.isfinite(a["prob"]) for a in legal):
        raise ValueError("no comparison")
    # Use the final policy order, including UXGuard and its tie-breaking rules.
    return [(int(a["row"]), float(a["prob"])) for a in legal]


def _extract_scores(actions: list[dict[str, Any]], count: int) -> tuple[list[tuple[int, float]], dict[int, float], dict[int, float], set[int]]:
    ranked = _rank(actions, count)
    logits = {int(a["row"]): float(a["logit"]) for a in actions}
    probs = {int(a["row"]): float(a["prob"]) for a in actions}
    banned = {int(a["row"]) for a in actions if a.get("banned")}
    return ranked, logits, probs, banned


def _summarize(points, hp, rows, labels, en, *, complete_coverage: bool = True, max_hp: int | None = None,
               point_details: dict[int, dict[str, Any]] | None = None):
    """points[hp] = (first, actual runner-up, probability gap). No interpolation."""
    total_hp = int(max_hp) if max_hp is not None else len(points)
    current = points[hp][0]
    segments: dict[int, list[list[int]]] = {row: [] for row in rows}
    prev = None
    prev_x = None
    for x in sorted(points):
        winner = points[x][0]
        if prev == winner and prev_x is not None and x == prev_x + 1:
            segments[winner][-1][1] = x
        elif winner in segments:
            segments[winner].append([x, x])
        prev = winner
        prev_x = x

    # Detect HP points where B beats A (z(B) > z(A)) even though a third option C won #1.
    beat_a_only: dict[int, list[list[int]]] = {row: [] for row in rows}
    if point_details:
        for row in rows:
            if row == current:
                continue
            prev_b = None
            for x in sorted(point_details):
                pd = point_details[x]
                w = pd["winner"]
                zs = pd["logits"]
                if w != current and w != row and row in zs and current in zs and zs[row] > zs[current]:
                    if prev_b is not None and x == prev_b + 1:
                        beat_a_only[row][-1][1] = x
                    else:
                        beat_a_only[row].append([x, x])
                    prev_b = x

    candidates = []
    for row in rows:
        ranges = segments[row]
        intervals = ", ".join(str(a) if a == b else f"{a}–{b}" for a, b in ranges)
        nearest_for_row = None
        if complete_coverage and row != current and ranges:
            row_hps = [x for a, b in ranges for x in range(a, b + 1)]
            rx = min(row_hps, key=lambda v: (abs(v - hp), v))
            w, runner, gap = points[rx]
            edge = rx + (1 if rx < hp else -1)
            lo, hi = next((a, b) for a, b in ranges if a <= rx <= b)
            nearest_for_row = {
                "hp": rx,
                "action_idx": row,
                "label": labels[row],
                "runner_up_idx": runner,
                "gap_pp": round(gap * 100, 3),
                "close": gap < _CLOSE,
                "single_point": lo == hi,
                "adjacent_hp": edge if edge in points else None,
                "adjacent_gap_pp": round(points[edge][2] * 100, 3) if edge in points else None,
            }
        if ranges:
            text = f"First at {intervals} HP" if en else f"{intervals} 血时排第一"
            if not complete_coverage:
                text += " (partial HP coverage)" if en else "（部分血量覆盖）"
        elif complete_coverage:
            text = f"Not #1 across tested 1–{total_hp} HP" if en else f"在已测 1–{total_hp} 血内未排第一"
        else:
            text = f"Not #1 in {len(points)}/{total_hp} tested HP" if en else f"在已测 {len(points)}/{total_hp} 个血量点内未排第一"
        candidates.append({
            "action_idx": row,
            "label": labels[row],
            "ranges": ranges,
            "nearest_flip": nearest_for_row,
            "beat_a_only_ranges": beat_a_only[row],
            "summary": text,
        })

    nearest = None
    alternatives = [x for x, (winner, _, _) in points.items() if winner != current]
    if complete_coverage and alternatives:
        x = min(alternatives, key=lambda v: (abs(v - hp), v))
        winner, runner, gap = points[x]
        edge = x + (1 if x < hp else -1)
        lo, hi = next((a, b) for a, b in segments[winner] if a <= x <= b)
        nearest = {
            "hp": x,
            "action_idx": winner,
            "label": labels[winner],
            "runner_up_idx": runner,
            "gap_pp": round(gap * 100, 3),
            "close": gap < _CLOSE,
            "single_point": lo == hi,
            "adjacent_hp": edge,
            "adjacent_gap_pp": round(points[edge][2] * 100, 3),
        }
        summary = (
            f"At {x} HP, local policy switches to {labels[winner]}"
            if en else f"{x} 血时，本地策略改选{labels[winner]}"
        )
        if lo == hi:
            summary += " · one point only" if en else " · 仅此一点"
    elif not complete_coverage:
        summary = (
            f"Partial HP coverage ({len(points)}/{total_hp} HP tested); nearest switch withheld"
            if en else f"仅覆盖 {len(points)}/{total_hp} 血（部分覆盖），未报最近改选点"
        )
    else:
        summary = (
            f"No switch across tested 1–{total_hp} HP"
            if en else f"在已测 1–{total_hp} 血内未改选"
        )

    close_candidates = [hp] + ([nearest["hp"], nearest["adjacent_hp"]] if nearest else [])
    close = [x for x in dict.fromkeys(close_candidates) if x in points and points[x][2] < _CLOSE]
    if close:
        vals = ", ".join(map(str, close))
        summary += (f" · near tie at {vals} HP" if en else f" · {vals} 血接近持平")

    status = "partial" if not complete_coverage else ("verified" if nearest else "unchanged")
    return {
        "status": status,
        "complete_coverage": complete_coverage,
        "hp": hp,
        "max_hp": total_hp,
        "tested": len(points),
        "current_action_idx": current,
        "nearest": nearest,
        "candidates": candidates,
        "summary": summary,
        "close_hp": close,
        "details": (
            f"Only HP varied, {len(points)}/{total_hp} tested. Policy input sensitivity, not run win rate."
            if en else f"逐点复核 {len(points)}/{total_hp} 血，只改当前血量。反映策略输入敏感性，不代表通关率。"
        ),
    }


def _copy_deck_row(frame, index):
    """One more copy of an existing multiset row, without shifting any action references."""
    cards = frame.table(Table.CARDS)
    card = cards[index]
    size = int(frame.table(Table.SEATS)[0, SeatCol.DECK_COUNT])
    if (card[CardCol.ZONE] != Zone.DECK or card[CardCol.SEAT] != 0 or card[CardCol.POS] != -1
            or card[CardCol.ENCHANT_ID] or card[CardCol.AFFLICTION_ID] or card[CardCol.LINK_ROW] != -1
            or not 0 < card[CardCol.COUNT] <= size < 1024):
        raise ValueError("unsupported deck copy")
    extra = frame.pub_card_row_extra
    if extra is not None and any(r[PubCardRowExtraCol.OWNER_CARD_ROW] == index for r in extra):
        raise ValueError("deck copy carries per-instance metadata")
    buf = bytearray(frame.payload)
    for table, row, col, value in (
            (Table.CARDS, index, CardCol.COUNT, int(card[CardCol.COUNT]) + 1),
            (Table.SEATS, 0, SeatCol.DECK_COUNT, size + 1)):
        offset = (frame.offsets[table] + row * N_COLS[table] + col) * WORD
        struct.pack_into("<i", buf, offset, value)
        _patch_table_hash(buf, int(table))
    raw = bytes(buf)
    check_frame(parse_frame(raw, verify_hashes=True))
    return raw


def _shiv_pair(frame, vocab, rows):
    """Choose one producer and one plain starter before observing any probe result."""
    if (frame.hd_rows >= 0 or frame.vocab_hash != vocab.hash
            or (vocab.hash & 0xffffffff) != 0x82D83FD5 or frame.kind != Kind.CARD_REWARD):
        return None
    seat = frame.table(Table.SEATS)[0]
    role = vocab.name("character", int(seat[SeatCol.CHARACTER_ID]))
    cards, actions = frame.table(Table.CARDS), frame.table(Table.ACTIONS)
    accuracy = []
    for action in rows:
        if actions[action, ActionCol.VERB] != Verb.PICK_OFFER_CARD:
            continue
        card = cards[int(actions[action, ActionCol.SRC_ROW])]
        if vocab.name("card", int(card[CardCol.CARD_ID])) == "ACCURACY":
            if card[CardCol.ENCHANT_ID] or card[CardCol.UPGRADE_LEVEL] not in (0, 1):
                return None
            accuracy.append(action)
    if len(accuracy) != 1:
        return None
    source, control, size = [], [], 0
    for idx, card in enumerate(cards):
        if card[CardCol.ZONE] != Zone.DECK:
            continue
        if card[CardCol.SEAT] != 0 or int(card[CardCol.COUNT]) <= 0:
            return None
        size += int(card[CardCol.COUNT])
        level = int(card[CardCol.UPGRADE_LEVEL])
        if card[CardCol.ENCHANT_ID] or card[CardCol.AFFLICTION_ID] or level not in (0, 1):
            continue
        cid = vocab.name("card", int(card[CardCol.CARD_ID]))
        if cid in _FIXED or cid in _VARIABLE:
            source.append((cid not in _FIXED, -int(card[CardCol.COUNT]), cid, level, idx))
        elif level == 0 and cid in ("STRIKE_" + role, "DEFEND_" + role):
            control.append((not cid.startswith("STRIKE_"), cid, idx))
    if not source or not control or size != int(seat[SeatCol.DECK_COUNT]):
        return None
    _, _, producer, upgrade, src = min(source)
    _, starter, ref = min(control)
    check_frame(frame)
    return accuracy[0], (producer, upgrade, src), (starter, 0, ref)


def _synergy_test(frame, vocab, rows, baseline, probe, en, card_label=None):
    pair = _shiv_pair(frame, vocab, rows)
    if pair is None:
        return None
    action, source, control = pair

    def measure(rank):
        for place, (row, probability) in enumerate(rank, 1):
            if row == action:
                return dict(top_action_idx=rank[0][0], rank=place, share=float(probability))
        raise ValueError("Accuracy unavailable")

    original = measure(baseline)
    added = measure(probe(_copy_deck_row(frame, source[2])))
    reference = measure(probe(_copy_deck_row(frame, control[2])))
    if card_label:
        name, basic = card_label(*source[:2]), card_label(*control[:2])
    elif en:
        name = source[0].replace("_", " ").title() + ("+" if source[1] else "")
        basic = "Strike" if control[0].startswith("STRIKE_") else "Defend"
    else:
        name = "产刀牌+" if source[1] else "产刀牌"
        basic = "基础打击" if control[0].startswith("STRIKE_") else "基础防御"
    ranks = [r["rank"] for r in (original, added, reference)]
    shares = " / ".join(format_share(r["share"]) for r in (original, added, reference))
    if en:
        summary = f"Input replay · Accuracy #{ranks[0]}, +1 {name} #{ranks[1]}, +1 {basic} #{ranks[2]}."
        details = f"Original and two separate one-card additions at the same HP. Policy shares {shares}. No motive or win-rate inference."
    else:
        summary = f"输入复算 · 精准原排第 {ranks[0]}，多一张{name}排第 {ranks[1]}，多一张{basic}排第 {ranks[2]}。"
        details = f"血量不变，分别多一张牌。原牌组、加产刀牌、加基础牌的精准策略占比为 {shares}。不能据此推断动机或通关率。"
    if ranks[0] == ranks[1] == ranks[2]:
        summary = (f"Input replay · Adding {name} or {basic} leaves Accuracy at #{ranks[0]}." if en
                   else f"输入复算 · 分别多一张{name}或{basic}，精准都仍排第 {ranks[0]}。")
    return dict(action_idx=action, source_card_id=source[0], source_upgrade=source[1],
                control_card_id=control[0], baseline=original, with_source=added, with_control=reference,
                summary=summary, details=details)


def _find_plain_deck_rows(frame, vocab, role: str) -> dict[str, list[tuple[int, int, int]]]:
    """Return plain (unenchanted, level 0/1) Zone.DECK rows indexed by card_id: [(row_idx, level, count), ...]."""
    out: dict[str, list[tuple[int, int, int]]] = {}
    cards = frame.table(Table.CARDS)
    extra = frame.pub_card_row_extra
    extra_rows = set(int(r[PubCardRowExtraCol.OWNER_CARD_ROW]) for r in extra) if (extra is not None and len(extra) > 0) else set()
    for idx, card in enumerate(cards):
        if int(card[CardCol.ZONE]) != int(Zone.DECK) or int(card[CardCol.SEAT]) != 0:
            continue
        if int(card[CardCol.POS]) != -1 or int(card[CardCol.COUNT]) <= 0:
            continue
        if int(card[CardCol.ENCHANT_ID]) or int(card[CardCol.AFFLICTION_ID]) or int(card[CardCol.LINK_ROW]) != -1:
            continue
        if idx in extra_rows:
            continue
        lvl = int(card[CardCol.UPGRADE_LEVEL])
        if lvl not in (0, 1):
            continue
        cid = vocab.name("card", int(card[CardCol.CARD_ID]))
        out.setdefault(cid, []).append((idx, lvl, int(card[CardCol.COUNT])))
    return out


def _build_controlled_probes(
    raw_bytes: bytes,
    frame,
    vocab,
    catalog_cards: dict[str, list[dict[str, Any]]] | None,
    base_ids: list[dict[str, Any]],
    rows: list[int],
    *,
    card_label=None,
    enc_label=None,
    relic_label=None,
    en: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Build deterministic, schema-validated P1 input-hypothesis probes from the unmodified frame."""
    probes: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    if catalog_cards is None or frame.hd_rows >= 0:
        return probes, rejected

    seat = frame.table(Table.SEATS)[0]
    role = vocab.name("character", int(seat[SeatCol.CHARACTER_ID]))
    strike_id = f"STRIKE_{role}"
    defend_id = f"DEFEND_{role}"
    deck_plain = _find_plain_deck_rows(frame, vocab, role)
    offer_items = [base_ids[r] for r in rows if base_ids[r]["kind"] == "take"]
    offer_cids = {it["card_id"] for it in offer_items}

    def cname(cid: str, lvl: int = 0) -> str:
        if card_label is not None:
            return card_label(cid, lvl)
        return cid.replace("_", " ").title() + ("+" if lvl else "")

    def try_add(pid: str, group: str, label_zh: str, label_en: str, builder_fn, *, expected_overrides=None):
        try:
            payload = builder_fn()
            if payload is None or payload == raw_bytes:
                return
            probes.append({
                "id": pid,
                "group": group,
                "scope": "input_hypothesis",
                "label": label_en if en else label_zh,
                "payload": payload,
                "expected_overrides": expected_overrides,
            })
        except Exception as exc:
            rejected.append({"id": pid, "group": group, "reason": f"{type(exc).__name__}: {exc}"})

    # Choose basic controls available in deck (prefer level 0 Strike / Defend).
    strike_row = next((r for r, lvl, cnt in deck_plain.get(strike_id, ()) if lvl == 0 and cnt >= 1), None)
    strike_cnt = next((cnt for r, lvl, cnt in deck_plain.get(strike_id, ()) if r == strike_row), 0)
    defend_row = next((r for r, lvl, cnt in deck_plain.get(defend_id, ()) if lvl == 0 and cnt >= 1), None)

    has_basics_added = False

    # 1. Silent Shiv / Accuracy priority suite:
    #    +1/+2 producer with +1/+2 Strike & Defend controls, equal-size replacement,
    #    alternative Shiv sources (Blade Dance / Infinite Blades), and producer upgrade.
    if role == "SILENT" and "ACCURACY" in offer_cids:
        shiv_in_deck = [
            (cid not in _FIXED, -cnt, cid, lvl, r_idx, cnt)
            for cid, entries in deck_plain.items()
            if cid in _FIXED or cid in _VARIABLE
            for (r_idx, lvl, cnt) in entries
        ]
        if shiv_in_deck:
            _, _, prod_cid, prod_lvl, prod_row, _ = min(shiv_in_deck)
            pname = cname(prod_cid, prod_lvl)
            sname = cname(strike_id, 0)
            dname = cname(defend_id, 0)
            try_add("shiv_add_1", "deck_add", f"牌组再加 1 张{pname}", f"+1 {pname} in deck",
                    lambda: add_deck_cards(raw_bytes, vocab, catalog_cards, [(prod_cid, prod_lvl, 1)]))
            try_add("ctrl_strike_1", "deck_control", f"对照：牌组加 1 张{sname}", f"Control: +1 {sname}",
                    lambda: add_deck_cards(raw_bytes, vocab, catalog_cards, [(strike_id, 0, 1)]))
            try_add("ctrl_defend_1", "deck_control", f"对照：牌组加 1 张{dname}", f"Control: +1 {dname}",
                    lambda: add_deck_cards(raw_bytes, vocab, catalog_cards, [(defend_id, 0, 1)]))
            try_add("shiv_add_2", "deck_add", f"牌组再加 2 张{pname}", f"+2 {pname} in deck",
                    lambda: add_deck_cards(raw_bytes, vocab, catalog_cards, [(prod_cid, prod_lvl, 2)]))
            try_add("ctrl_strike_2", "deck_control", f"对照：牌组加 2 张{sname}", f"Control: +2 {sname}",
                    lambda: add_deck_cards(raw_bytes, vocab, catalog_cards, [(strike_id, 0, 2)]))
            try_add("ctrl_defend_2", "deck_control", f"对照：牌组加 2 张{dname}", f"Control: +2 {dname}",
                    lambda: add_deck_cards(raw_bytes, vocab, catalog_cards, [(defend_id, 0, 2)]))
            has_basics_added = True
            if strike_row is not None and strike_cnt >= 2:
                try_add("shiv_replace_2_strike", "deck_replace",
                        f"同牌数替换：2 张{sname}换成 2 张{pname}",
                        f"Same deck size: replace 2 {sname} with 2 {pname}",
                        lambda: replace_deck_cards(raw_bytes, vocab, catalog_cards, strike_row, prod_cid, count=2, add_upgrade=prod_lvl))
            elif strike_row is not None:
                try_add("shiv_replace_1_strike", "deck_replace",
                        f"同牌数替换：1 张{sname}换成 1 张{pname}",
                        f"Same deck size: replace 1 {sname} with 1 {pname}",
                        lambda: replace_deck_cards(raw_bytes, vocab, catalog_cards, strike_row, prod_cid, count=1, add_upgrade=prod_lvl))
            # Alternative Shiv producer sources (explicitly addresses different Shiv generators).
            alt_sources = [c for c in ("BLADE_DANCE", "INFINITE_BLADES", "CLOAK_AND_DAGGER") if c != prod_cid][:2]
            for alt_cid in alt_sources:
                aname = cname(alt_cid, 0)
                try_add(f"shiv_swap_src_{alt_cid.lower()}", "producer_swap",
                        f"换产刀来源：{pname}换成{aname}",
                        f"Swap Shiv source: {pname} -> {aname}",
                        lambda ac=alt_cid: replace_deck_cards(raw_bytes, vocab, catalog_cards, prod_row, ac, count=1, add_upgrade=0))
                if strike_row is not None and strike_cnt >= 2:
                    try_add(f"shiv_replace_2_{alt_cid.lower()}", "producer_swap",
                            f"同牌数替换：2 张{sname}换成 2 张{aname}",
                            f"Same deck size: replace 2 {sname} with 2 {aname}",
                            lambda ac=alt_cid: replace_deck_cards(raw_bytes, vocab, catalog_cards, strike_row, ac, count=2, add_upgrade=0))
            if prod_lvl == 0:
                try_add("shiv_upgrade_prod", "upgrade_deck",
                        f"已有产刀牌升级：{pname}→{cname(prod_cid, 1)}",
                        f"Upgrade existing {pname} -> {cname(prod_cid, 1)}",
                        lambda: upgrade_card_row(raw_bytes, vocab, catalog_cards, prod_row, copies=1))
        else:
            sname = cname(strike_id, 0)
            dname = cname(defend_id, 0)
            bd = cname("BLADE_DANCE", 0)
            cd = cname("CLOAK_AND_DAGGER", 0)
            try_add("shiv_add_2_blade_dance", "deck_add", f"牌组加 2 张{bd}", f"+2 {bd} in deck",
                    lambda: add_deck_cards(raw_bytes, vocab, catalog_cards, [("BLADE_DANCE", 0, 2)]))
            try_add("shiv_add_2_cloak", "deck_add", f"牌组加 2 张{cd}", f"+2 {cd} in deck",
                    lambda: add_deck_cards(raw_bytes, vocab, catalog_cards, [("CLOAK_AND_DAGGER", 0, 2)]))
            try_add("ctrl_strike_2", "deck_control", f"对照：牌组加 2 张{sname}", f"Control: +2 {sname}",
                    lambda: add_deck_cards(raw_bytes, vocab, catalog_cards, [(strike_id, 0, 2)]))
            try_add("ctrl_defend_2", "deck_control", f"对照：牌组加 2 张{dname}", f"Control: +2 {dname}",
                    lambda: add_deck_cards(raw_bytes, vocab, catalog_cards, [(defend_id, 0, 2)]))
            has_basics_added = True

    # 2. Silent Poison & Discard/Draw synergy controls (when offered).
    if role == "SILENT":
        if offer_cids & POISON and "ACCURACY" not in offer_cids:
            dp = cname("DEADLY_POISON", 0)
            try_add("silent_add_poison", "deck_add", f"牌组加 2 张{dp}", f"+2 {dp} in deck",
                    lambda: add_deck_cards(raw_bytes, vocab, catalog_cards, [("DEADLY_POISON", 0, 2)]))
        if offer_cids & _SILENT_DISCARD_DRAW:
            ac = cname("ACROBATICS", 0)
            try_add("silent_add_acrobatics", "deck_add", f"牌组加 2 张{ac}", f"+2 {ac} in deck",
                    lambda: add_deck_cards(raw_bytes, vocab, catalog_cards, [("ACROBATICS", 0, 2)]))

    # 3. Unified 1-card all-6-class mechanism-anchor & prioritized removal probes (shared cache w/ ablation_engine)
    #    Keep Silent Accuracy suite unchanged above; for all other rewards, run 1-card equal-deck-size replacement first!
    is_silent_accuracy = (role == "SILENT" and "ACCURACY" in offer_cids)
    if not is_silent_accuracy:
        char_name, anchors, offered_names = _pick_mechanism_anchors_for_offers(frame, vocab, catalog_cards, max_anchors=3)
        n_basics, basic_nm = count_replaceable_basics(frame, vocab)
        ctrl_candidates = ARCHETYPE_ANCHORS.get(char_name, {}).get("control") or []
        if n_basics >= 1 and basic_nm:
            bdisp = cname(basic_nm, 0)
            ctrl_nm = next((c for c in ctrl_candidates if c != basic_nm and _catalog_has_card(catalog_cards, vocab, c)), None)
            if ctrl_nm is not None:
                cdisp = cname(ctrl_nm, 0)
                try_add(
                    "ctrl_deck_rep1",
                    "deck_control",
                    f"对照：1张{bdisp} → 1张{cdisp}",
                    f"Control: 1x {bdisp} -> 1x {cdisp}",
                    lambda an=ctrl_nm: replace_basic_deck_cards(raw_bytes, vocab, catalog_cards, an, count=1),
                )
            for tag, anc_nm in anchors:
                adisp = cname(anc_nm, 0)
                try_add(
                    f"deck_rep1_{tag}_{anc_nm.lower()}",
                    "deck_replace",
                    f"卡组已有 1 张{adisp}（替换 1 张{bdisp}）",
                    f"Deck has 1x {adisp} (replacing 1x {bdisp})",
                    lambda an=anc_nm: replace_basic_deck_cards(raw_bytes, vocab, catalog_cards, an, count=1),
                )
            has_basics_added = True
        else:
            ctrl_nm = next((c for c in ctrl_candidates if _catalog_has_card(catalog_cards, vocab, c)), None)
            if ctrl_nm is not None:
                cdisp = cname(ctrl_nm, 0)
                try_add(
                    "ctrl_deck_add1",
                    "deck_control",
                    f"对照：牌组加 1 张{cdisp}",
                    f"Control: +1 {cdisp}",
                    lambda an=ctrl_nm: add_deck_cards(raw_bytes, vocab, catalog_cards, [(an, 0, 1)]),
                )
            for tag, anc_nm in anchors:
                adisp = cname(anc_nm, 0)
                try_add(
                    f"deck_add1_{tag}_{anc_nm.lower()}",
                    "deck_add",
                    f"牌组加 1 张{adisp}",
                    f"+1 {adisp} in deck",
                    lambda an=anc_nm: add_deck_cards(raw_bytes, vocab, catalog_cards, [(an, 0, 1)]),
                )
            has_basics_added = True

        # Prioritized high-impact deck card removal & non-starter relic removal (all 6 classes)
        offer_tags: list[str] = []
        for onm in offered_names:
            offer_tags.extend(detect_card_tags(_catalog_card_info(catalog_cards, vocab, onm), onm))
        for ri_rm, _cid_rm, nm_rm, upg_rm in prioritize_deck_cards_for_ablation(
            frame, vocab, catalog_cards, target_tags=offer_tags, max_cards=2
        ):
            rdisp_c = cname(nm_rm, upg_rm)
            rm_suf = f"_{upg_rm}" if upg_rm > 0 else ""
            try_add(
                f"rm_deck_{nm_rm.lower()}{rm_suf}_r{ri_rm}",
                "deck_remove",
                f"移出卡组中 1 张{rdisp_c}",
                f"Remove 1x {rdisp_c} from deck",
                lambda r_idx=ri_rm: remove_deck_cards(raw_bytes, r_idx, count=1),
            )
        for _, rid_rm, rnm_rm in prioritize_owned_relics(frame, vocab, max_relics=2):
            rdisp_r = relic_label(rnm_rm) if callable(relic_label) else rnm_rm.replace("_", " ").title()
            try_add(
                f"rm_relic_{rnm_rm.lower()}",
                "relic",
                f"移除遗物{rdisp_r}",
                f"Without relic {rdisp_r}",
                lambda rv=rid_rm: remove_relic_by_id(raw_bytes, rv),
            )

    if not has_basics_added and vocab.id("card", strike_id) > 1 and vocab.id("card", defend_id) > 1:
        sname = cname(strike_id, 0)
        dname = cname(defend_id, 0)
        try_add("ctrl_strike_2", "deck_control", f"牌组加 2 张{sname}", f"+2 {sname} in deck",
                lambda: add_deck_cards(raw_bytes, vocab, catalog_cards, [(strike_id, 0, 2)]))
        try_add("ctrl_defend_2", "deck_control", f"牌组加 2 张{dname}", f"+2 {dname} in deck",
                lambda: add_deck_cards(raw_bytes, vocab, catalog_cards, [(defend_id, 0, 2)]))

    # 4. Upgrade each plain level-0 offer card (synchronizes cost, keywords, vars, and aligns B+ -> B).
    for it in offer_items[:3]:
        act_row = int(it["row"])
        card_row = int(it["src_row"])
        cid = it["card_id"]
        if it["upgrade"] != 0 or it["enchantment"]:
            if it["enchantment"]:
                rejected.append({"id": f"upgrade_offer_{act_row}", "group": "upgrade_offer",
                                 "reason": f"enchanted_offer:{it['enchantment']}"})
            continue
        new_key = f"take:{cid}+1::pos={it['offer_pos']}"
        try_add(
            f"upgrade_offer_{act_row}",
            "upgrade_offer",
            f"候选升级：{cname(cid, 0)}→{cname(cid, 1)}",
            f"Offered upgraded: {cname(cid, 0)} -> {cname(cid, 1)}",
            lambda cr=card_row: upgrade_card_row(raw_bytes, vocab, catalog_cards, cr),
            expected_overrides={act_row: new_key},
        )

    # 5. Base energy probe (SeatCol.MAX_ENERGY verified in tokenizer).
    cur_energy = int(seat[SeatCol.MAX_ENERGY])
    if 1 <= cur_energy < 5:
        try_add(
            "energy_plus_1",
            "energy",
            f"基础能量 +{1}（{cur_energy}→{cur_energy + 1} 费）",
            f"Base energy +1 ({cur_energy} -> {cur_energy + 1})",
            lambda: mutate_max_energy(raw_bytes, cur_energy + 1),
        )

    # 6. Public Boss encounter probe (G.BOSS_ENCOUNTER verified in tokenizer & MapBossMacroV1).
    act_id = int(frame.gvals[G.ACT_ID])
    cur_boss_id = int(frame.gvals[G.BOSS_ENCOUNTER])
    if act_id > 1 and cur_boss_id > 1:
        act_name = vocab.name("act", act_id)
        cur_boss = vocab.name("encounter", cur_boss_id)
        act_bosses = ACT_ENCOUNTERS.get(act_name, {}).get("bosses", ())
        alt_boss = next((b for b in act_bosses if b != cur_boss and vocab.id("encounter", b) > 1), None)
        if alt_boss:
            bname = enc_label(alt_boss) if enc_label is not None else alt_boss.replace("_BOSS", "").replace("_", " ").title()
            try_add(
                "boss_swap",
                "boss",
                f"本幕公开 Boss 改为{bname}",
                f"Public Act Boss set to {bname}",
                lambda ab=alt_boss: mutate_boss_encounter(raw_bytes, vocab, ab),
            )

    # 7. Relic counter sensitivity (first owned relic with non-negative counter).
    relics = frame.table(Table.RELICS)
    for r_i in range(len(relics)):
        if (
            int(relics[r_i, RelicCol.ZONE]) == int(ItemZone.OWNED)
            and int(relics[r_i, RelicCol.SEAT]) == 0
            and int(relics[r_i, RelicCol.COUNTER]) >= 0
        ):
            cur_c = int(relics[r_i, RelicCol.COUNTER])
            r_name = vocab.name("relic", int(relics[r_i, RelicCol.RELIC_ID]))
            try_add(
                "relic_counter_plus",
                "relic_counter",
                f"遗物计数变动（{r_name} {cur_c}→{cur_c + 1}）",
                f"Relic counter ({r_name} {cur_c} -> {cur_c + 1})",
                lambda ri=r_i, nc=cur_c + 1: mutate_relic_counter(raw_bytes, ri, nc),
            )
            break

    # 8. Potion slot order sensitivity (if >=2 distinct owned potions).
    pots = frame.table(Table.POTIONS)
    owned_pots = [
        (i, int(pots[i, PotionCol.POTION_ID]))
        for i in range(len(pots))
        if int(pots[i, PotionCol.ZONE]) == int(ItemZone.OWNED) and int(pots[i, PotionCol.SEAT]) == 0
    ]
    if len(owned_pots) >= 2 and owned_pots[0][1] != owned_pots[1][1]:
        try_add(
            "potion_order_swap",
            "potion_order",
            "交换前两瓶药水顺序",
            "Swap first two potion slots",
            lambda r0=owned_pots[0][0], r1=owned_pots[1][0]: swap_potion_slots(raw_bytes, r0, r1),
        )

    return probes, rejected


def _clean_choice_label(label: str) -> str:
    s = str(label or "").strip()
    for prefix in ("拿牌 [", "Pick [", "选牌 ["):
        if s.startswith(prefix) and s.endswith("]"):
            return s[len(prefix):-1].strip()
    if s.startswith("跳过") and "（" in s:
        return "跳过"
    if s.lower().startswith("skip") and "(" in s:
        return "Skip"
    return s


def _build_per_action_summaries(
    rows: list[int],
    action_labels: list[str],
    base_gaps: dict[str, Any],
    hp_summary: dict[str, Any],
    probe_results: list[dict[str, Any]],
    replay_check: dict[str, Any],
    en: bool,
) -> dict[str, dict[str, Any]]:
    """Build faithful per-action B explanations answering: why not B, B vs S, when does B flip."""
    top_idx = int(base_gaps["top_action_idx"])
    skip_idx = base_gaps.get("skip_action_idx")
    complete_hp = bool(hp_summary.get("complete_coverage", False))
    hp_tested = int(hp_summary.get("tested", 0))
    hp_max = int(hp_summary.get("max_hp", 0))
    hp_cand_by_row = {int(c["action_idx"]): c for c in hp_summary.get("candidates", ())}
    clean_labels = [_clean_choice_label(lbl) for lbl in action_labels]
    by_action: dict[str, dict[str, Any]] = {}

    n_deck_probes = len(probe_results)
    scope_tested_zh = f"已测 1–{hp_max} 血" if complete_hp else f"已测 {hp_tested}/{hp_max} 血"
    scope_tested_en = f"tested 1–{hp_max} HP" if complete_hp else f"tested {hp_tested}/{hp_max} HP"
    if n_deck_probes:
        scope_tested_zh += f"及 {n_deck_probes} 项牌组/费用输入对照"
        scope_tested_en += f" and {n_deck_probes} deck/input probes"

    for row in rows:
        g = base_gaps["by_action"].get(str(row))
        if g is None:
            continue
        label = clean_labels[row]
        top_label = clean_labels[top_idx]
        if g.get("banned"):
            ban_text = g.get("ban_reason") or ("Restricted by rule" if en else "规则限制屏蔽")
            by_action[str(row)] = {
                **g,
                "hp_ranges": [],
                "hp_nearest_flip": None,
                "hp_beat_a_only_ranges": [],
                "flipped_probes": [],
                "beat_a_third_won_probes": [],
                "gap_narrowed_probes": [],
                "when_switch_short": f"Rule · {ban_text}" if en else f"规则 · {ban_text}，未参与排序",
                "probe_note_short": "",
                "details": (f"Masked by rule ({ban_text}). No score gap computed from mask sentinel."
                            if en else f"被规则限制（{ban_text}），不使用屏蔽哨兵计算分差。"),
            }
            continue

        hp_c = hp_cand_by_row.get(row) or {}
        hp_ranges = hp_c.get("ranges") or []
        hp_nearest = hp_c.get("nearest_flip")
        hp_beat_a_only = hp_c.get("beat_a_only_ranges") or []

        flipped_probes: list[dict[str, Any]] = []
        beat_a_third_probes: list[dict[str, Any]] = []
        narrowed_probes: list[dict[str, Any]] = []
        lost_top_probes: list[dict[str, Any]] = []

        for pr in probe_results:
            po = (pr.get("per_action") or {}).get(str(row))
            if not po:
                continue
            outcome = po["outcome"]
            winner_row = int(po["top_after_action_idx"])
            winner_lbl = clean_labels[winner_row] if 0 <= winner_row < len(clean_labels) else f"#{winner_row}"
            rec = {
                "id": pr["id"],
                "group": pr["group"],
                "label": pr["label"],
                "outcome": outcome,
                "top_after_action_idx": winner_row,
                "top_after_label": winner_lbl,
                "d_a_b": po["d_a_b"],
                "delta_d_a_b": po["delta_d_a_b"],
                "d_b_s": po["d_b_s"],
                "delta_d_b_s": po["delta_d_b_s"],
                "rank_b_after": po["rank_b_after"],
                "share_b_after": po["share_b_after"],
            }
            if row == top_idx:
                if outcome == "lost_top":
                    lost_top_probes.append(rec)
            elif outcome == "switched_to_b":
                flipped_probes.append(rec)
            elif outcome == "beat_a_third_won":
                beat_a_third_probes.append(rec)
            elif outcome == "closed_gap_no_switch" and po["delta_d_a_b"] <= -0.05:
                narrowed_probes.append(rec)

        narrowed_probes.sort(key=lambda r: r["delta_d_a_b"])

        # Compose concise, strictly honest "何时改选" line for B.
        if row == top_idx:
            if complete_hp and hp_summary.get("nearest"):
                n_hp = hp_summary["nearest"]
                n_lbl = _clean_choice_label(n_hp["label"])
                sp = (" (one point)" if en else "（仅此一点）") if n_hp.get("single_point") else ""
                when_short = (
                    f"Tested · Switches to {n_lbl} at {n_hp['hp']} HP{sp}"
                    if en else f"实测 · {n_hp['hp']} 血时改选{n_lbl}{sp}"
                )
            elif lost_top_probes:
                p0 = lost_top_probes[0]
                when_short = (
                    f"Tested · {p0['label']} switches to {p0['top_after_label']} (input hypothesis)"
                    if en else f"实测 · {p0['label']}时改选{p0['top_after_label']}（输入假设）"
                )
            elif not complete_hp:
                when_short = (
                    f"Not yet verified · Partial HP coverage ({hp_tested}/{hp_max})"
                    if en else f"尚未验证 · 血量仅覆 {hp_tested}/{hp_max}，未报改选点"
                )
            else:
                when_short = (
                    f"Tested · No switch under tested conditions ({scope_tested_en})"
                    if en else f"实测 · 在已测条件下未改选（{scope_tested_zh}）"
                )
        else:
            switch_bits: list[str] = []
            if complete_hp and hp_nearest is not None:
                sp = (" (one point)" if en else "（仅此一点）") if hp_nearest.get("single_point") else ""
                switch_bits.append(
                    f"{hp_nearest['hp']} HP{sp}" if en else f"{hp_nearest['hp']} 血{sp}"
                )
            if flipped_probes:
                # Prefer non-control meaningful probes first (upgrade_offer, producer_swap, deck_replace, deck_add, upgrade_deck, energy, boss, relic, deck_remove).
                pref_order = {
                    "upgrade_offer": 0,
                    "producer_swap": 1,
                    "deck_replace": 2,
                    "deck_add": 3,
                    "upgrade_deck": 4,
                    "energy": 5,
                    "boss": 6,
                    "relic": 7,
                    "deck_remove": 8,
                }
                flipped_probes.sort(key=lambda r: pref_order.get(r["group"], 9))
                switch_bits.append(flipped_probes[0]["label"])
            if switch_bits:
                joined = (" or " if en else "，或").join(switch_bits[:2])
                when_short = (
                    f"Tested · Switches to {label} under {joined}"
                    if en else f"实测 · {joined}时改选{label}"
                )
            elif beat_a_third_probes:
                p0 = beat_a_third_probes[0]
                when_short = (
                    f"Tested · {p0['label']}: beats {top_label}, but switches to {p0['top_after_label']} (not {label})"
                    if en else f"实测 · {p0['label']}下超过{top_label}，但改选{p0['top_after_label']}（未改选{label}）"
                )
            elif hp_beat_a_only:
                rng = ", ".join(str(a) if a == b else f"{a}–{b}" for a, b in hp_beat_a_only[:2])
                when_short = (
                    f"Tested · At {rng} HP passes {top_label}, but another option takes #1"
                    if en else f"实测 · {rng} 血时超过{top_label}，但其他选项排第一（未改选{label}）"
                )
            elif not complete_hp:
                when_short = (
                    f"Not yet verified · Partial HP coverage ({hp_tested}/{hp_max})"
                    if en else f"尚未验证 · 仅覆 {hp_tested}/{hp_max} 血，未完成全部改选核查"
                )
            else:
                when_short = (
                    f"Tested · No switch to {label} under tested conditions ({scope_tested_en})"
                    if en else f"实测 · 在已测条件下未改选{label}（{scope_tested_zh}）"
                )

        # Concise factual probe note (e.g. "closed gap to A, still behind Skip").
        probe_note_short = ""
        if row != top_idx and not flipped_probes and narrowed_probes:
            # Prefer non-control probe with largest gap reduction.
            non_ctrl = [p for p in narrowed_probes if p["group"] != "deck_control"]
            best_n = non_ctrl[0] if non_ctrl else narrowed_probes[0]
            if best_n["d_b_s"] is not None and best_n["d_b_s"] < 0:
                if best_n["delta_d_b_s"] is not None and best_n["delta_d_b_s"] < -1e-4:
                    probe_note_short = (
                        f"Tested · {best_n['label']} narrowed gap to {top_label}, yet {label} fell further behind Skip."
                        if en else f"实测 · {best_n['label']}后追近{top_label}，但相对跳过仍落后。"
                    )
                else:
                    probe_note_short = (
                        f"Tested · {best_n['label']} narrowed gap to {top_label}, but {label} stays behind Skip."
                        if en else f"实测 · {best_n['label']}后追近{top_label}，但仍排在跳过之后。"
                    )
            else:
                probe_note_short = (
                    f"Tested · {best_n['label']} narrowed gap to {top_label} without switching #1."
                    if en else f"实测 · {best_n['label']}后追近{top_label}，但仍未改选。"
                )

        # Detailed numerical breakdown for the Details (详情) view only.
        detail_lines: list[str] = []
        rank_str = f"#{g['rank']}" if g.get("rank") else "—"
        share_str = format_share(float(g["share"]))
        if row == top_idx:
            line0 = (f"Policy rank {rank_str} ({share_str})" if en else f"策略排序第 {rank_str}（份额 {share_str}）")
            if g.get("d_a_s") is not None:
                line0 += f" · D({top_label}, Skip) = {g['d_a_s']:+.3f}" if en else f" · {top_label} − 跳过 = {g['d_a_s']:+.3f}"
        else:
            line0 = (
                f"Policy rank {rank_str} ({share_str}) · D({top_label}, {label}) = {g['d_a_b']:+.3f}"
                if en else f"策略排序第 {rank_str}（份额 {share_str}）· {top_label} − {label} = {g['d_a_b']:+.3f}"
            )
            if g.get("d_b_s") is not None and not g.get("a_is_skip"):
                line0 += (
                    f" · D({label}, Skip) = {g['d_b_s']:+.3f}"
                    if en else f" · {label} − 跳过 = {g['d_b_s']:+.3f}"
                )
            elif base_gaps.get("skip_action_idx") is None:
                if base_gaps.get("skip_banned"):
                    line0 += (f" · {base_gaps['skip_ban_reason']}" if base_gaps.get("skip_ban_reason") else "")
                else:
                    line0 += " · No Skip option" if en else " · 本帧无跳过选项"
        if g.get("near_tie_with_a"):
            line0 += " · near tie" if en else " · 接近持平"
        detail_lines.append(line0)
        detail_lines.append(f"HP · {hp_c.get('summary', '')}")
        # Include up to 5 most informative probe rows in details.
        shown_probes = (flipped_probes[:2] + beat_a_third_probes[:1] + narrowed_probes[:2])
        seen_pid = {p["id"] for p in shown_probes}
        for pr in probe_results:
            if len(shown_probes) >= 5:
                break
            if pr["id"] in seen_pid or pr["group"] == "deck_control":
                continue
            po = (pr.get("per_action") or {}).get(str(row))
            if not po:
                continue
            seen_pid.add(pr["id"])
            w_row = int(po["top_after_action_idx"])
            shown_probes.append({
                "id": pr["id"], "label": pr["label"], "d_a_b": po["d_a_b"],
                "delta_d_a_b": po["delta_d_a_b"], "d_b_s": po["d_b_s"],
                "rank_b_after": po["rank_b_after"], "top_after_label": clean_labels[w_row],
            })
        for p in shown_probes:
            bs_part = (
                f", D(B,S)={p['d_b_s']:+.2f}" if (p.get("d_b_s") is not None and not g.get("a_is_skip")) else ""
            )
            detail_lines.append(
                f"Input hypothesis · {p['label']}: #{p['rank_b_after']}, #1={p['top_after_label']}, "
                f"D(A,B)={p['d_a_b']:+.2f} (Δ{p['delta_d_a_b']:+.2f}){bs_part}"
                if en else
                f"输入假设 · {p['label']}：排第 {p['rank_b_after']}，首选 {p['top_after_label']}，"
                f"分差 {p['d_a_b']:+.2f}（Δ{p['delta_d_a_b']:+.2f}）{bs_part}"
            )
        detail_lines.append(
            f"Replay check · max Δp={replay_check['max_prob_abs_err']:.1e}, max ΔD={replay_check['max_logit_diff_abs_err']:.1e}. "
            f"Score gaps reflect policy preference, not win-rate gain."
            if en else
            f"无改动复算误差 · 概率 ≤{replay_check['max_prob_abs_err']:.1e}，原始分差 ≤{replay_check['max_logit_diff_abs_err']:.1e}。"
            f"分差反映策略偏好，不能换算为通关胜率。"
        )

        by_action[str(row)] = {
            **g,
            "hp_ranges": hp_ranges,
            "hp_nearest_flip": hp_nearest,
            "hp_beat_a_only_ranges": hp_beat_a_only,
            "flipped_probes": flipped_probes,
            "beat_a_third_won_probes": beat_a_third_probes,
            "gap_narrowed_probes": narrowed_probes[:4],
            "when_switch_short": when_short,
            "probe_note_short": probe_note_short,
            "details": "\n".join(detail_lines),
        }

    return by_action


def verify_reward_flips(
    slot,
    game_id,
    frame_bytes,
    pol_res,
    action_labels,
    lang="zh",
    peek=False,
    cancelled=None,
    card_label=None,
    enc_label=None,
    relic_label=None,
    vocab_dir: Path | None = None,
    shared_raw_cache: dict[Any, Any] | None = None,
):
    """Replay only the matching live policy decision; return JSON-safe, bounded evidence."""
    en = normalize_lang(lang) == "en"
    engine = getattr(slot, "engine", None)
    if not engine or not pol_res or not pol_res.get("ok") or not frame_bytes or peek:
        return _unavailable(en, "no_committed_policy")
    try:
        with engine.lock:
            state = engine.games.get(game_id)
            if (state is None or state.last_response is None or state.reward_origin is None or state.pending_frame is None
                    or state.reward_origin is not pol_res.get("_reward_origin")
                    or state.pending_frame.payload != frame_bytes
                    or engine.model.ckpt_path.name != pol_res.get("model_file")):
                return _unavailable(en, "stale")
            frame = parse_frame(frame_bytes, verify_hashes=True)
            vocab = engine.model.vocab
            rows = _reward_rows(frame, vocab)
            if len(rows) < 2 or len(action_labels) != frame.n_actions:
                return _unavailable(en, "unsupported_reward")
            seat = frame.table(Table.SEATS)[0]
            hp, maximum = int(seat[SeatCol.HP]), int(seat[SeatCol.MAX_HP])
            if not 1 <= hp <= maximum <= 512:
                return _unavailable(en, "hp_range")

            history, cycle, episode = state.reward_origin
            shadow = slot._infer.AdvisorEngine.from_loaded_model(engine.model, ux_guard=engine.ux_guard_enabled)
            shadow.games[game_id] = slot._infer.GameTrackers(
                history=history.fork() if history is not None else None,
                cycle=cycle.fork() if cycle is not None else None,
            )
            if episode is not None:
                shadow.ux_guard._ep[game_id] = episode.clone()

            base_ids = extract_action_identities(frame, vocab, action_labels)
            baseline_ranked, live_logits, live_probs, live_banned = _extract_scores(pol_res["actions"], frame.n_actions)
            legal = {r for r, _ in baseline_ranked}
            if baseline_ranked[0][0] != pol_res["top_action_idx"] or len(legal.intersection(rows)) < 2:
                return _unavailable(en, "no_alternative")

            deadline = time.monotonic() + _TIME_LIMIT
            if time.monotonic() >= deadline or (cancelled is not None and cancelled()):
                return _unavailable(en, "timeout")

            def _record_shared(pf, acts_out: list[dict[str, Any]], *, single_verified: bool) -> None:
                if shared_raw_cache is None:
                    return
                n_a = int(pf.n_actions)
                rl_arr = np.full(n_a, -np.inf, dtype=np.float64)
                pr_arr = np.zeros(n_a, dtype=np.float64)
                ban_set: set[int] = set()
                for a_item in acts_out:
                    r_i = int(a_item["row"])
                    if 0 <= r_i < n_a:
                        rl_arr[r_i] = float(a_item.get("logit", -np.inf))
                        pr_arr[r_i] = float(a_item.get("prob", 0.0))
                        if a_item.get("banned"):
                            ban_set.add(r_i)
                ck = frame_cache_key(pf)
                prev_sv = bool((shared_raw_cache.get(ck) or {}).get("single_verified", False))
                shared_raw_cache[ck] = {
                    "raw_logits": rl_arr,
                    "probs": pr_arr,
                    "banned": ban_set,
                    "single_verified": bool(single_verified or prev_sv),
                }

            # --- P0.3 Unmodified Baseline Self-Check (single-frame shadow replay) ---
            def probe_single(raw: bytes, *, expected_overrides: dict[int, str] | None = None, require_same_mask: bool = True):
                if time.monotonic() >= deadline or (cancelled is not None and cancelled()):
                    raise TimeoutError()
                resp = shadow.infer(req_id=1, game=game_id, frame_bytes=raw, peek=True)
                if not resp["ok"] or resp.get("character_mismatch") or resp["model_file"] != pol_res["model_file"]:
                    raise ValueError("model mismatch")
                pf = parse_frame(raw, verify_hashes=True)
                _record_shared(pf, resp["actions"], single_verified=True)
                p_ids = extract_action_identities(pf, vocab)
                mapping, align_info = align_action_identities(
                    base_ids, p_ids, required_rows=rows, expected_key_overrides=expected_overrides
                )
                if mapping is None:
                    raise ValueError(f"action alignment failed: {align_info['reason']}")
                inv_map = {pr: br for br, pr in mapping.items()}
                ranked_p, logits_p, probs_p, banned_p = _extract_scores(resp["actions"], pf.n_actions)
                # Map probe indices back to base action_idx coordinates for reward rows.
                ranked_base = [(inv_map[pr], prob) for pr, prob in ranked_p if pr in inv_map]
                if not ranked_base or ranked_base[0][0] not in rows:
                    raise ValueError("non-reward winner")
                if require_same_mask:
                    mapped_legal = {inv_map[pr] for pr, _ in ranked_p if pr in inv_map}
                    base_reward_legal = legal.intersection(rows)
                    if mapped_legal != base_reward_legal:
                        raise ValueError("changed mask")
                logits_base = {br: logits_p[pr] for br, pr in mapping.items()}
                probs_base = {br: probs_p[pr] for br, pr in mapping.items()}
                banned_base = {br for br, pr in mapping.items() if pr in banned_p}
                return {
                    "ranked": ranked_base,
                    "logits": logits_base,
                    "probs": probs_base,
                    "banned": banned_base,
                    "raw_actions": resp["actions"],
                    "align_info": align_info,
                }

            base_replay = probe_single(frame_bytes)
            replay_ranked_full, replay_logits_full, replay_probs_full, replay_banned_full = _extract_scores(
                base_replay["raw_actions"], frame.n_actions
            )
            if (
                replay_banned_full != live_banned
                or [r for r, _ in replay_ranked_full] != [r for r, _ in baseline_ranked]
            ):
                return _unavailable(en, "not_reproduced")
            max_prob_err = max(abs(replay_probs_full[r] - live_probs[r]) for r in range(frame.n_actions))
            if max_prob_err > 1e-5:
                return _unavailable(en, "not_reproduced")
            finite_rows = [r for r in range(frame.n_actions) if math.isfinite(live_logits[r]) and math.isfinite(replay_logits_full[r])]
            max_diff_err = 0.0
            for i_r in finite_rows:
                for j_r in finite_rows:
                    err = abs((replay_logits_full[i_r] - replay_logits_full[j_r]) - (live_logits[i_r] - live_logits[j_r]))
                    if err > max_diff_err:
                        max_diff_err = err
            if not math.isfinite(max_diff_err) or max_diff_err > 1e-3:
                return _unavailable(en, "not_reproduced")
            replay_check = {
                "ok": True,
                "max_prob_abs_err": round(float(max_prob_err), 8),
                "max_logit_diff_abs_err": round(float(max_diff_err), 8),
                "precision": str(pol_res.get("precision", "float32")),
            }

            # --- Fast Verified Batched Scorer (used only when public_history=False & exact match verified) ---
            m = engine.model
            use_batched = (not m.tok.config.public_history)

            def _score_batch_raw(raw_list: list[bytes]) -> list[tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]]:
                """Run batched SpireNet forward + per-item forked CycleBan + UXGuard (peek=True)."""
                parsed = [parse_frame(b, verify_hashes=True) for b in raw_list]
                # CRITICAL: sort=False preserves exact 1:1 input order across token-bucket boundaries.
                enc = m.tok.encode_batch(parsed, sort=False)
                if enc.order is not None:
                    raise RuntimeError("encode_batch(sort=False) unexpectedly reordered batch")
                samples = enc.samples()
                per_cyc_bans: list[set[int]] = []
                for f_i, s_i in zip(parsed, samples):
                    if cycle is not None:
                        c_fork = cycle.fork()
                        c_fork.observe(f_i, s_i)
                        per_cyc_bans.append(set(c_fork.active_bans))
                    else:
                        per_cyc_bans.append(set())
                batch = m.tok.collate_encoded(enc, 0, len(parsed))
                dev_batch = slot._infer.batch_to(batch, m.device, non_blocking=False)
                bf16_fn = getattr(slot._infer, "_bf16_autocast_enabled", None)
                use_bf16 = bool(bf16_fn(m.device)) if callable(bf16_fn) else (m.device.type == "cuda" and torch.cuda.is_bf16_supported())
                m.raw_score_box[0] = None
                with torch.inference_mode(), torch.autocast(m.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = m.net(dev_batch)
                    raw_score_t = m.raw_score_box[0]
                m.raw_score_box[0] = None
                B = len(parsed)
                logits_b = out["logits"].float().cpu().numpy()
                raw_b = raw_score_t.view(B, -1).float().cpu().numpy() if raw_score_t is not None else logits_b
                results_out = []
                for idx_i, f_i in enumerate(parsed):
                    n_a = int(f_i.n_actions)
                    ml = logits_b[idx_i, :n_a].copy()
                    rl = raw_b[idx_i, :n_a]
                    for cbi in per_cyc_bans[idx_i]:
                        if 0 <= cbi < n_a:
                            ml[cbi] = -np.inf
                    leg = np.isfinite(ml)
                    zm_base = np.where(leg, ml, -np.inf)
                    orig_a = int(np.argmax(zm_base))
                    if shadow.ux_guard_enabled:
                        ux_r = shadow.ux_guard.evaluate(game_id, f_i, zm_base, orig_action=orig_a, peek=True, observe=False)
                    else:
                        ux_r = slot._infer.UXGuardDecision(chosen=orig_a, orig_action=orig_a, event=None)
                    eff = leg.copy()
                    for bi in ux_r.extra_banned:
                        if 0 <= bi < n_a:
                            eff[bi] = False
                    zm = np.where(eff, ml, -np.inf)
                    z_max = float(zm.max())
                    e = np.where(eff, np.exp(zm - z_max), 0.0)
                    probs = e / float(e.sum())
                    acts_out = []
                    for r_i in range(n_a):
                        is_b = not bool(eff[r_i])
                        z_v = float(rl[r_i])
                        p_v = 0.0 if is_b else float(probs[r_i])
                        acts_out.append({"row": r_i, "prob": p_v, "logit": z_v, "delta_logit": z_v - z_max, "banned": is_b})
                    acts_out.sort(key=lambda item: (item["banned"], -item["prob"], -item["logit"], item["row"]))
                    _record_shared(f_i, acts_out, single_verified=False)
                    results_out.append((rl, probs, acts_out))
                return results_out

            if use_batched:
                try:
                    # Verify batched path matches single-frame replay within <= 1e-5 on probs!
                    test_b = _score_batch_raw([frame_bytes, frame_bytes])
                    b_probs = {a["row"]: a["prob"] for a in test_b[0][2]}
                    b_logits = {a["row"]: a["logit"] for a in test_b[0][2]}
                    p_tol = 1e-2 if m.device.type == "cuda" else 1e-5
                    l_tol = 0.25 if m.device.type == "cuda" else 1e-4
                    if (
                        max(abs(b_probs[r] - replay_probs_full[r]) for r in range(frame.n_actions)) > p_tol
                        or max(abs(b_logits[r] - replay_logits_full[r]) for r in finite_rows) > l_tol
                    ):
                        use_batched = False
                    elif shared_raw_cache is not None:
                        shared_raw_cache["__batched_verified__"] = (game_id, m.ckpt_path.name)
                except Exception:
                    use_batched = False

            def eval_batch_aligned(items: list[tuple[bytes, dict[int, str] | None]], *, require_same_mask: bool = True):
                """Evaluate a list of (raw_bytes, expected_overrides) using verified batched or single-frame replay."""
                out_list: list[dict[str, Any] | None] = []
                if not items:
                    return out_list
                if not use_batched or len(items) == 1:
                    for raw_b, ov in items:
                        out_list.append(probe_single(raw_b, expected_overrides=ov, require_same_mask=require_same_mask))
                    return out_list
                for start in range(0, len(items), _BATCH_CHUNK):
                    if time.monotonic() >= deadline or (cancelled is not None and cancelled()):
                        raise TimeoutError()
                    chunk = items[start : start + _BATCH_CHUNK]
                    scored = _score_batch_raw([b for b, _ in chunk])
                    for (raw_b, ov), (_, _, acts_out) in zip(chunk, scored):
                        pf = parse_frame(raw_b, verify_hashes=True)
                        p_ids = extract_action_identities(pf, vocab)
                        mapping, align_info = align_action_identities(
                            base_ids, p_ids, required_rows=rows, expected_key_overrides=ov
                        )
                        if mapping is None:
                            raise ValueError(f"action alignment failed: {align_info['reason']}")
                        inv_map = {pr: br for br, pr in mapping.items()}
                        ranked_p, logits_p, probs_p, banned_p = _extract_scores(acts_out, pf.n_actions)
                        ranked_base = [(inv_map[pr], prob) for pr, prob in ranked_p if pr in inv_map]
                        if not ranked_base or ranked_base[0][0] not in rows:
                            raise ValueError("non-reward winner")
                        if require_same_mask:
                            mapped_legal = {inv_map[pr] for pr, _ in ranked_p if pr in inv_map}
                            if mapped_legal != legal.intersection(rows):
                                raise ValueError("changed mask")
                        out_list.append({
                            "ranked": ranked_base,
                            "logits": {br: logits_p[pr] for br, pr in mapping.items()},
                            "probs": {br: probs_p[pr] for br, pr in mapping.items()},
                            "banned": {br for br, pr in mapping.items() if pr in banned_p},
                            "raw_actions": acts_out,
                            "align_info": align_info,
                        })
                return out_list

            # --- Step 2: Outward HP Sweep (1..max_hp), honest partial handling, single-frame boundary verify ---
            def sweep(raw_origin: bytes, is_primary: bool = False):
                hp_order = [hp]
                for delta in range(1, maximum):
                    if hp - delta >= 1:
                        hp_order.append(hp - delta)
                    if hp + delta <= maximum:
                        hp_order.append(hp + delta)

                points: dict[int, tuple[int, int, float]] = {}
                point_details: dict[int, dict[str, Any]] = {}
                if is_primary:
                    r0 = base_replay["ranked"]
                    points[hp] = (r0[0][0], r0[1][0], r0[0][1] - r0[1][1])
                    point_details[hp] = {"winner": r0[0][0], "logits": base_replay["logits"]}
                    rem_hps = hp_order[1:]
                else:
                    rem_hps = hp_order

                timed_out = False
                for start in range(0, len(rem_hps), _BATCH_CHUNK):
                    if time.monotonic() >= deadline or (cancelled is not None and cancelled()):
                        timed_out = True
                        break
                    chunk_hps = rem_hps[start : start + _BATCH_CHUNK]
                    chunk_items = [
                        (raw_origin if x == hp else _clone_mutate_seat(raw_origin, SeatCol.HP, x).payload, None)
                        for x in chunk_hps
                    ]
                    try:
                        chunk_res = eval_batch_aligned(chunk_items)
                    except TimeoutError:
                        timed_out = True
                        break
                    for x, res in zip(chunk_hps, chunk_res):
                        rk = res["ranked"]
                        points[x] = (rk[0][0], rk[1][0], rk[0][1] - rk[1][1])
                        point_details[x] = {"winner": rk[0][0], "logits": res["logits"]}

                if not points:
                    raise TimeoutError()
                complete = (not timed_out) and (len(points) == maximum)

                # Fixed-point single-frame (B=1) verification of all reported flip boundaries & adjacent HPs.
                if complete and use_batched:
                    verified_b1_hps: set[int] = {hp} if is_primary else set()
                    while True:
                        if time.monotonic() >= deadline or (cancelled is not None and cancelled()):
                            complete = False
                            break
                        if hp not in verified_b1_hps:
                            try:
                                vres0 = probe_single(raw_origin)
                            except TimeoutError:
                                complete = False
                                break
                            rk0 = vres0["ranked"]
                            points[hp] = (rk0[0][0], rk0[1][0], rk0[0][1] - rk0[1][1])
                            point_details[hp] = {"winner": rk0[0][0], "logits": vres0["logits"]}
                            verified_b1_hps.add(hp)

                        cur_w = points[hp][0]
                        need_hps: set[int] = set()
                        alts = [x for x, (w, _, _) in points.items() if w != cur_w]
                        if alts:
                            nx = min(alts, key=lambda v: (abs(v - hp), v))
                            if nx not in verified_b1_hps:
                                need_hps.add(nx)
                            adj = nx + (1 if nx < hp else -1)
                            if 1 <= adj <= maximum and adj not in verified_b1_hps:
                                need_hps.add(adj)

                        # Verify every candidate's nearest_flip + adjacent_hp and non-baseline segment endpoints.
                        for r in rows:
                            if r == cur_w:
                                continue
                            r_hps = sorted(x for x, (w, _, _) in points.items() if w == r)
                            if not r_hps:
                                continue
                            r_nx = min(r_hps, key=lambda v: (abs(v - hp), v))
                            if r_nx not in verified_b1_hps:
                                need_hps.add(r_nx)
                            r_adj = r_nx + (1 if r_nx < hp else -1)
                            if 1 <= r_adj <= maximum and r_adj not in verified_b1_hps:
                                need_hps.add(r_adj)
                            # Segment boundary endpoints for r
                            seg_start = r_hps[0]
                            seg_prev = r_hps[0]
                            r_segs: list[tuple[int, int]] = []
                            for x_r in r_hps[1:]:
                                if x_r == seg_prev + 1:
                                    seg_prev = x_r
                                else:
                                    r_segs.append((seg_start, seg_prev))
                                    seg_start = seg_prev = x_r
                            r_segs.append((seg_start, seg_prev))
                            for s_lo, s_hi in r_segs:
                                for b_pt in (s_lo, s_hi, s_lo - 1, s_hi + 1):
                                    if 1 <= b_pt <= maximum and b_pt not in verified_b1_hps:
                                        need_hps.add(b_pt)

                        if not need_hps:
                            break
                        aborted_verify = False
                        for vx in sorted(need_hps, key=lambda v: (abs(v - hp), v)):
                            if time.monotonic() >= deadline or (cancelled is not None and cancelled()):
                                complete = False
                                aborted_verify = True
                                break
                            vraw = raw_origin if vx == hp else _clone_mutate_seat(raw_origin, SeatCol.HP, vx).payload
                            try:
                                vres = probe_single(vraw)
                            except TimeoutError:
                                complete = False
                                aborted_verify = True
                                break
                            rk = vres["ranked"]
                            points[vx] = (rk[0][0], rk[1][0], rk[0][1] - rk[1][1])
                            point_details[vx] = {"winner": rk[0][0], "logits": vres["logits"]}
                            verified_b1_hps.add(vx)
                        if aborted_verify:
                            break

                    if not complete:
                        # Strip any unverified non-baseline batch points so partial reports never emit unverified flips.
                        cur_w_safe = points[hp][0] if hp in points else -1
                        for x_k in list(points.keys()):
                            if x_k not in verified_b1_hps and points[x_k][0] != cur_w_safe:
                                del points[x_k]
                                point_details.pop(x_k, None)

                return _summarize(
                    points,
                    hp,
                    rows,
                    action_labels,
                    en,
                    complete_coverage=complete,
                    max_hp=maximum,
                    point_details=point_details,
                )

            result = sweep(frame_bytes, is_primary=True)
            result["replay_check"] = replay_check

            # Baseline gaps (raw pre-mask D(A,B), D(B,S), D(A,S)).
            rule_reasons = collect_rule_reasons(pol_res, en=en)
            base_gaps = compute_action_gaps(
                pol_res["actions"],
                base_ids,
                top_action_idx=int(pol_res["top_action_idx"]),
                rule_reasons=rule_reasons,
                en=en,
            )
            result["gaps"] = base_gaps

            # --- Step 3: Legacy synergy_test compatibility + full P1 controlled probes ---
            def legacy_probe_fn(raw_p: bytes):
                return probe_single(raw_p)["ranked"]

            try:
                synergy = _synergy_test(frame, vocab, rows, baseline_ranked, legacy_probe_fn, en, card_label)
                if synergy is not None:
                    result["synergy_test"] = synergy
            except Exception as exc:
                log.debug("Shiv comparison unavailable (%s)", type(exc).__name__)

            # Build & evaluate structured P1 controlled probes from unmodified frame_bytes.
            vdir = vocab_dir or getattr(slot, "vocab_dir", None)
            if vdir is None and engine.model.vocab_path is not None:
                vdir = engine.model.vocab_path.parent
            catalog_cards = None
            if vdir is not None and (Path(vdir) / "catalog.json").is_file():
                try:
                    catalog_cards = load_card_catalog(Path(vdir))
                except Exception:
                    catalog_cards = None

            probe_specs, rejected_probes = _build_controlled_probes(
                frame_bytes,
                frame,
                vocab,
                catalog_cards,
                base_ids,
                rows,
                card_label=card_label,
                enc_label=enc_label,
                relic_label=relic_label,
                en=en,
            )
            probe_results: list[dict[str, Any]] = []
            a_base = int(base_gaps["top_action_idx"])
            s_base = base_gaps.get("skip_action_idx")
            z_a0 = float(live_logits[a_base])
            z_s0 = float(live_logits[s_base]) if s_base is not None else None

            if probe_specs and result.get("complete_coverage"):
                # Evaluate structured probes in fast verified batches when possible,
                # falling back per-probe on any alignment/mask error, and single-frame
                # verifying every probe that changes the top choice.
                scored_specs: list[tuple[dict[str, Any], dict[str, Any]]] = []
                if use_batched and len(probe_specs) > 1:
                    for start in range(0, len(probe_specs), _BATCH_CHUNK):
                        if time.monotonic() >= deadline or (cancelled is not None and cancelled()):
                            for rem in probe_specs[start:]:
                                rejected_probes.append({"id": rem["id"], "group": rem["group"], "reason": "timeout"})
                            break
                        chunk = probe_specs[start : start + _BATCH_CHUNK]
                        try:
                            chunk_res = eval_batch_aligned([(s["payload"], s.get("expected_overrides")) for s in chunk])
                            for s, pres in zip(chunk, chunk_res):
                                # Single-frame verify any probe that flips #1 so reported flips are 100% exact.
                                if int(pres["ranked"][0][0]) != a_base:
                                    pres = probe_single(s["payload"], expected_overrides=s.get("expected_overrides"))
                                scored_specs.append((s, pres))
                        except TimeoutError:
                            for rem in probe_specs[start:]:
                                rejected_probes.append({"id": rem["id"], "group": rem["group"], "reason": "timeout"})
                            break
                        except Exception:
                            # Fall back to single-frame evaluation so one rejected probe never discards its chunk.
                            for s in chunk:
                                if time.monotonic() >= deadline or (cancelled is not None and cancelled()):
                                    rejected_probes.append({"id": s["id"], "group": s["group"], "reason": "timeout"})
                                    continue
                                try:
                                    pres = probe_single(s["payload"], expected_overrides=s.get("expected_overrides"))
                                    scored_specs.append((s, pres))
                                except TimeoutError:
                                    rejected_probes.append({"id": s["id"], "group": s["group"], "reason": "timeout"})
                                    break
                                except Exception as exc:
                                    rejected_probes.append({"id": s["id"], "group": s["group"], "reason": str(exc)})
                else:
                    for spec in probe_specs:
                        if time.monotonic() >= deadline or (cancelled is not None and cancelled()):
                            rejected_probes.append({"id": spec["id"], "group": spec["group"], "reason": "timeout"})
                            continue
                        try:
                            pres = probe_single(spec["payload"], expected_overrides=spec.get("expected_overrides"))
                            scored_specs.append((spec, pres))
                        except TimeoutError:
                            rejected_probes.append({"id": spec["id"], "group": spec["group"], "reason": "timeout"})
                            break
                        except Exception as exc:
                            rejected_probes.append({"id": spec["id"], "group": spec["group"], "reason": str(exc)})

                for spec, pres in scored_specs:
                    rk_p = pres["ranked"]
                    top_after = int(rk_p[0][0])
                    rank_pos_after = {r: idx for idx, (r, _) in enumerate(rk_p, 1)}
                    z_after = pres["logits"]
                    p_after = pres["probs"]
                    per_act: dict[str, dict[str, Any]] = {}
                    for b_row in rows:
                        if b_row in live_banned or b_row not in z_after:
                            continue
                        per_act[str(b_row)] = classify_probe_outcome(
                            a_base=a_base,
                            b_base=b_row,
                            s_base=s_base,
                            top_after_base=top_after,
                            z_a_base=z_a0,
                            z_b_base=float(live_logits[b_row]),
                            z_s_base=z_s0,
                            z_a_after=float(z_after[a_base]),
                            z_b_after=float(z_after[b_row]),
                            z_s_after=float(z_after[s_base]) if (s_base is not None and s_base in z_after) else None,
                            rank_b_after=rank_pos_after.get(b_row),
                            share_b_after=float(p_after.get(b_row, 0.0)),
                        )
                    probe_results.append({
                        "id": spec["id"],
                        "group": spec["group"],
                        "scope": spec["scope"],
                        "label": spec["label"],
                        "top_after_action_idx": top_after,
                        "reordered": bool(pres["align_info"].get("reordered", False)),
                        "per_action": per_act,
                    })

            result["probes"] = probe_results
            result["rejected_probes"] = rejected_probes
            result["by_action"] = _build_per_action_summaries(
                rows, action_labels, base_gaps, result, probe_results, replay_check, en
            )

            # Conch changes elite openings, not the current reward list. Schema-valid row removal (zero phantom ZONE=0).
            conch = vocab.categories["relic"].index.get("BOOMING_CONCH")
            without_bytes = None
            if conch:
                try:
                    from frame_mutator import remove_relic_by_id
                    without_bytes = remove_relic_by_id(frame_bytes, conch)
                except Exception:
                    without_bytes = None
            if without_bytes is not None and result.get("complete_coverage"):
                try:
                    alt = sweep(without_bytes, is_primary=False)
                except (TimeoutError, ValueError):
                    return result
                row = alt["current_action_idx"]
                selected = next(c for c in alt["candidates"] if c["action_idx"] == row)
                result["without_conch"] = alt
                result["details"] += (
                    f" Input test without Booming Conch: {action_labels[row]} at {hp} HP. {selected['summary']}."
                    if en else f" 模拟移除海螺，{hp} 血时首选{action_labels[row]}。该项{selected['summary']}。"
                )
            return result
    except TimeoutError:
        return _unavailable(en, "timeout")
    except Exception as exc:
        log.warning("Reward flip verification skipped (%s): %s", type(exc).__name__, exc)
        return _unavailable(en, "not_reproduced")
