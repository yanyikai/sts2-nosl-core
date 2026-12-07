"""Audit paired v0.114.0 A10 card rewards. Only aggregated counts leave a worker.

Run once per panel with --root PANEL --split formal|holdout --out report.json.
Actions are ordered by wire row, cards/alternatives by their separate display
positions. The immediately following decision is an observation, not proof of
causality. A count change alone never verifies which upgraded card was added.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import struct
import sys
import zlib

from extract_battles import BASE, LAYOUTS, PACKET, ROLES, SCREENS, WireFrame, cached_vocab
from spire.schema import (
    ACTION_SORT_COLS, ActionCol as A, CardCol as C, CreatureCol, CreatureKind,
    FrameFlag, G, H, ItemZone, Kind, MsgType, OptionCol as O, OptionFlag, OptionKind,
    PotionCol, RelicCol, Result, SeatCol as S, Table as T, TerminalReason, Verb, Zone,
)

EXPECTED = {"formal": (6000, 158018), "holdout": (144, 3795)}
ALT = frozenset(("REROLL", "SACRIFICE", "SKIP"))


class Rejected(ValueError):
    """Only fixed diagnostic codes are permitted in aggregate output."""


def check(ok, code):
    if not ok:
        raise Rejected(code)


def _model(vocab, category, index):
    check(1 < index < len(vocab.entries[category]), "unknown_id")
    return vocab.name(category, index)


def _identity(row, vocab):
    check(row[C.SEAT] == 0 and row[C.COUNT] > 0 and row[C.UPGRADE_LEVEL] >= 0, "invalid_card")
    return (_model(vocab, "card", row[C.CARD_ID]), row[C.UPGRADE_LEVEL],
            row[C.ENCHANT_ID], row[C.ENCHANT_AMOUNT], row[C.AFFLICTION_ID], row[C.AFFLICTION_AMOUNT])


def _deck(frame, public, vocab):
    """Physical deck multiset with upgrade and enchantment/affliction amounts."""
    full, simple = Counter(), Counter()
    for card in frame.table(T.CARDS):
        if card[C.ZONE] == Zone.DECK:
            key = _identity(card, vocab)
            full[key] += card[C.COUNT]
            simple[key[:2]] += card[C.COUNT]
    check(sum(full.values()) == frame.table(T.SEATS)[0][S.DECK_COUNT], "deck_count")
    if "deck" in public:
        check(Counter(map(tuple, public["deck"])) == simple, "deck_projection")
    return full, simple


def _potion(action, frame):
    index = action[A.SRC_ROW]
    rows = frame.table(T.POTIONS)
    check(action[A.SRC_TABLE] == T.POTIONS and 0 <= index < len(rows)
          and rows[index][PotionCol.ZONE] == ItemZone.OWNED, "potion_source")
    slot = rows[index][PotionCol.SLOT]
    check(0 <= slot < frame.table(T.SEATS)[0][S.POTION_SLOTS], "potion_slot")
    if action[A.VERB] == Verb.DISCARD_POTION:
        return ["discard_potion", slot]
    target = action[A.TGT_ROW]
    if target == -1:
        return ["potion", slot, "none", -1]
    creatures = frame.table(T.CREATURES)
    check(0 <= target < len(creatures), "potion_target")
    creature = creatures[target]
    side = "enemy" if creature[CreatureCol.KIND] == CreatureKind.ENEMY else "ally"
    return ["potion", slot, side, creature[CreatureCol.POS]]


def decode_offer(frame, projected, chosen, choice, vocab):
    """Reconstruct actions independently of projection, including duplicate picks."""
    cards, opts, actions = frame.table(T.CARDS), frame.table(T.OPTIONS), frame.table(T.ACTIONS)
    offers = {i: row[C.POS] for i, row in enumerate(cards) if row[C.ZONE] == Zone.OFFER}
    buttons = {i: row[O.POS] for i, row in enumerate(opts) if row[O.KIND] == OptionKind.CARD_REWARD_ALT}
    check(sorted(offers.values()) == list(range(len(offers))), "card_positions")
    check(sorted(buttons.values()) == list(range(len(buttons))), "button_positions")
    check(0 <= choice < len(actions), "choice_range")
    projected_actions = projected.get("actions")
    check(isinstance(projected_actions, list) and len(projected_actions) == len(actions), "action_count")
    counts = Counter()
    seen, seen_alt, kinds, physical, semantic = [], [], [], [], []
    previous = None
    for idx, action in enumerate(actions):
        order = tuple(action[c] for c in ACTION_SORT_COLS)
        check(previous is None or previous < order, "noncanonical_actions")
        previous = order
        verb, src, row = action[A.VERB], action[A.SRC_TABLE], action[A.SRC_ROW]
        check(action[A.SEAT] == 0, "action_seat")
        identity, pos = None, None
        if verb == Verb.PICK_OFFER_CARD:
            check(src == T.CARDS and row in offers and cards[row][C.COUNT] == 1, "pick_source")
            identity, pos = _identity(cards[row], vocab), offers[row]
            seen.append(pos)
            kind, key = "PICK", ["pick", *identity[:2]]
            counts["cards_upgraded"] += int(identity[1] > 0)
            counts["cards_multilevel"] += int(identity[1] > 1)
            counts["cards_enchanted"] += int(identity[2] > 1)
        elif verb == Verb.CHOOSE_OPTION:
            check(src == T.OPTIONS and row in buttons and opts[row][O.SEAT] == 0, "alt_source")
            check(not opts[row][O.FLAGS] & OptionFlag.LOCKED, "locked_alt")
            kind = _model(vocab, "card_reward_alt", opts[row][O.KEY_ID])
            check(kind in ALT, "unknown_alt")
            key = ["skip"] if kind == "SKIP" else ["reward_alt", kind]
            pos = buttons[row]
            seen_alt.append(pos)
            counts["option_" + kind] += 1
        elif verb == Verb.SKIP:
            kind, key = "SKIP", ["skip"]
            counts["explicit_skip"] += 1
        elif verb in (Verb.DISCARD_POTION, Verb.USE_POTION):
            kind, key = Verb(verb).name, _potion(action, frame)
        else:
            raise Rejected("unexpected_verb")
        check(projected_actions[idx] == key, "action_projection")
        kinds.append(kind)
        physical.append((kind, pos, identity))
        semantic.append(tuple(key))
    check(sorted(seen) == list(range(len(offers))), "unmapped_offers")
    unlocked = sorted(pos for i, pos in buttons.items() if not opts[i][O.FLAGS] & OptionFlag.LOCKED)
    check(sorted(seen_alt) == unlocked, "unmapped_buttons")
    check(chosen == projected_actions[choice], "chosen_projection")
    check("deck" in projected["public"], "missing_offer_deck")
    before = _deck(frame, projected["public"], vocab)
    kind, pos, selected = physical[choice]
    counts["valid"] += 1
    counts["native_rows"] += len(actions)
    counts["cards_visible"] += len(offers)
    counts[f"offer_size_{len(offers)}"] += 1
    counts["pick_order_matches_display"] += int(seen == sorted(seen))
    counts["alt_order_matches_display"] += int(seen_alt == sorted(seen_alt))
    counts["semantic_duplicates"] += int(len(set(semantic)) < len(semantic))
    counts["chosen_ambiguous_in_projection"] += int(semantic.count(semantic[choice]) > 1)
    counts["first_row_is_pick"] += int(kinds[0] == "PICK")
    counts["three_plus_skip"] += int(len(offers) == 3 and "SKIP" in kinds)
    counts["chosen_" + kind] += 1
    if pos is not None:
        counts[f"choice_{kind}_pos_{pos}"] += 1
    for action_kind in set(kinds):
        counts["available_" + action_kind] += 1
    for alt, flag in (("SKIP", 1), ("REROLL", 2)):
        if bool(frame.gvals[G.CARD_REWARD_FLAGS] & flag) != (alt in kinds):
            counts["flag_disagrees_" + alt] += 1
    return counts, (kind, selected, before)


def next_observation(pending, frame, projected, vocab, counts):
    kind, selected, (full, simple) = pending
    prefix = "next_" + kind + "_"
    if frame.header[H.MSG_TYPE] == MsgType.TERMINAL:
        counts[prefix + "terminal"] += 1
        return
    if frame.gvals[G.IN_COMBAT]:
        counts[prefix + "combat"] += 1
        return
    public = projected.get("public", {})
    try:
        after, reduced = _deck(frame, public, vocab)
    except Rejected as exc:
        counts[prefix + str(exc)] += 1
        return
    counts[prefix + "comparable"] += 1
    counts[prefix + "projection_confirmed"] += int("deck" in public)
    counts[prefix + "reward_again"] += int(frame.gvals[G.KIND] == Kind.CARD_REWARD)
    delta = sum(after.values()) - sum(full.values())
    counts[prefix + ("plus_one" if delta == 1 else "same_size" if delta == 0 else "other_delta")] += 1
    if kind == "PICK":
        counts[prefix + "selected_copy_added"] += int(reduced[selected[:2]] == simple[selected[:2]] + 1)
        counts[prefix + "id_level_exact"] += int(reduced == simple + Counter({selected[:2]: 1}))
        counts[prefix + "full_exact"] += int(after == full + Counter({selected: 1}))
    else:
        counts[prefix + "unchanged"] += int(after == full)


def _scope(frame, projected, role, vocab):
    g = frame.gvals
    seats = frame.table(T.SEATS)
    check(g[G.N_SEATS] == len(seats) == 1 and g[G.ASCENSION] == 10
          and _model(vocab, "enum:GameMode", g[G.GAME_MODE]) == "Standard"
          and _model(vocab, "character", seats[0][S.CHARACTER_ID]) == role, "scope")
    public = projected.get("public", {})
    if projected.get("type") != "bridge_coverage" or public:
        check((public.get("character"), public.get("ascension"), public.get("floor"),
               public.get("act"), public.get("hp"), public.get("max_hp")) ==
              (role, 10, g[G.TOTAL_FLOOR], g[G.ACT_INDEX] + 1, seats[0][S.HP], seats[0][S.MAX_HP]),
              "step_projection")
    return "PANDORAS_BOX" in public.get("relics", ()) or any(
        r[RelicCol.ZONE] == ItemZone.OWNED and vocab.name("relic", r[RelicCol.RELIC_ID]) == "PANDORAS_BOX"
        for r in frame.table(T.RELICS))


def _scan(trace, wire, role, index, vocab):
    check(wire.readline(32) == b"SPIRE-WIRE-1\n", "magic")
    meta, start = json.loads(wire.readline(500)), json.loads(trace.readline())
    check(start["type"] == "start" and start["schema"] == 1 and role in ROLES
          and all((m["character"], m["panel_index"]) == (role, index) for m in (start, meta))
          and meta["reset_flags"] in LAYOUTS, "identity")
    stats, pending, pandora = Counter(games=1), None, False
    for seq, line in enumerate(trace):
        x = json.loads(line)
        packet, step, chosen_row, length = PACKET.unpack(wire.read(PACKET.size))
        check(step == seq == x["seq"] and packet in (1, 2) and 0 < length <= 16 * 1024 * 1024, "sequence")
        frame = WireFrame(wire.read(length), LAYOUTS[meta["reset_flags"]], seq, vocab.hash)
        h, g, projected = frame.header, frame.gvals, x["frame"]
        if packet == 2:
            death = g[G.TERMINAL_REASON] == TerminalReason.DEATH
            check(chosen_row == -1 and h[H.MSG_TYPE] == MsgType.TERMINAL and h[H.FLAGS] & FrameFlag.TERMINAL
                  and x["type"] == "finish" and projected["type"] == "terminal"
                  and (death or g[G.TERMINAL_REASON] == TerminalReason.WIN)
                  and h[H.RESULT] == (Result.LOSS if death else Result.WIN)
                  and projected["public"].get("outcome") == ("loss" if death else "win")
                  and projected["public"].get("floor") == g[G.TOTAL_FLOOR]
                  and not trace.read(1) and not wire.read(1), "terminal")
            if pending:
                next_observation(pending, frame, projected, vocab, stats)
            return ("pandora" if pandora else "clean"), stats
        check(h[H.MSG_TYPE] == MsgType.OBS and not h[H.FLAGS] & FrameFlag.TERMINAL
              and h[H.RESULT] == Result.IN_PROGRESS and x["type"] == "step"
              and SCREENS.get(g[G.KIND]) == projected["screen"], "step")
        pandora |= _scope(frame, projected, role, vocab) or x.get("chosen") == ["event_relic", "PANDORAS_BOX"]
        if pending:
            next_observation(pending, frame, projected, vocab, stats)
            pending = None
        if g[G.KIND] != Kind.CARD_REWARD:
            check(0 <= chosen_row < h[H.N_ACTIONS], "nonreward_choice")
            continue
        stats["rewards"] += 1
        try:
            counts, pending = decode_offer(frame, projected, x.get("chosen"), chosen_row, vocab)
        except Rejected as exc:
            stats["invalid_" + str(exc)] += 1
        else:
            stats.update(counts)
    raise Rejected("missing_terminal")


def read_game(path):
    role = path.parent.name
    try:
        index = int(path.name.split(".")[0])
        wire = path.parents[2] / "wire" / role / f"{index:06d}.wire.gz"
        vocab = cached_vocab(BASE / "vocab" / "vocab.json")
        with gzip.open(path, "rb") as t, gzip.open(wire, "rb") as w:
            group, counts = _scan(t, w, role, index, vocab)
        return role, group, counts
    except (ValueError, EOFError, OSError, KeyError, TypeError, IndexError, AttributeError,
            struct.error, zlib.error) as exc:
        # Never print an exception string from JSON, gzip, pathlib or the wire.
        code = str(exc) if isinstance(exc, Rejected) else type(exc).__name__
        return role, "rejected", Counter(games=1, **{"reason_" + code: 1})


def summary(counts):
    rates = {}
    for label, numerator, denominator in (
            ("valid", "valid", "rewards"),
            ("next_pick_visible", "next_PICK_comparable", "chosen_PICK"),
            ("next_pick_plus_one", "next_PICK_plus_one", "chosen_PICK"),
            ("next_pick_id_level", "next_PICK_id_level_exact", "chosen_PICK"),
            ("next_pick_full", "next_PICK_full_exact", "chosen_PICK"),
            ("next_skip_unchanged", "next_SKIP_unchanged", "chosen_SKIP")):
        rates[label] = counts[numerator] / counts[denominator] if counts[denominator] else None
    return dict(counts=dict(sorted(counts.items())), rates=rates)


def audit(root, split, workers, limit=None):
    files = [p for role in sorted(ROLES)
             for p in sorted((root / "traces" / role).glob("*.jsonl.gz"))[:limit]]
    if not files or workers < 1 or (limit is not None and limit < 1):
        raise ValueError("no traces or invalid workers/limit")
    totals = defaultdict(Counter)
    by_role = defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (role, group, counts) in enumerate(pool.map(read_game, files), 1):
            totals[group].update(counts)
            if group != "rejected":
                totals["all"].update(counts)
                by_role[role].update(counts)
            if i % 200 == 0 or i == len(files):
                print(json.dumps(dict(processed=i, total=len(files), paired=totals["all"]["rewards"],
                                      rejected=totals["rejected"]["games"])), file=sys.stderr, flush=True)
    expected_runs, expected_rewards = EXPECTED[split]
    all_counts = totals["all"]
    complete = (limit is None and len(files) == all_counts["games"] == expected_runs
                and all_counts["rewards"] == expected_rewards)
    return dict(split=split, game_version="v0.114.0", ascension=10, files=len(files), complete=complete,
                expected_runs=expected_runs, expected_rewards=expected_rewards,
                all=summary(all_counts), clean=summary(totals["clean"]), pandora=summary(totals["pandora"]),
                rejected=dict(totals["rejected"]), by_role={k: summary(v) for k, v in sorted(by_role.items())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", choices=EXPECTED, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, help="sample N runs per character")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output already exists")
    report = audit(args.root, args.split, args.workers, args.limit)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
    if report["rejected"] or (args.limit is None and not report["complete"]):
        raise SystemExit("Incomplete coverage. See aggregate report.")


if __name__ == "__main__":
    main()
