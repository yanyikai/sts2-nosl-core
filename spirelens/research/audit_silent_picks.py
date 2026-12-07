"""Silent v0.114.0 solo A10, historical card rewards only. Standard library.

python3 -B -S spirelens/research/audit_silent_picks.py --root PANEL --split formal \
    --out silent.formal.json --workers 12

Read paired traces/wire, not model logits or post-pick outcomes. The unit is an
executed pick/skip decision with a choice. Reopened screens can count again.
Only aggregate counts and names resolved from the local card vocabulary leave
the worker. Different opponent buckets overlap. Never add their denominators.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import itertools
import json
from pathlib import Path
import struct
import sys
import zlib

from audit_offers import Rejected, _scope, check, decode_offer
from extract_battles import BASE, cached_vocab
from spire.schema import G, H, Kind, MsgType, Result, TerminalReason

# extract_battles prepends server/, which has a different route_history module.
sys.path.insert(0, str(BASE))
from research.route_history import _packets, Reject

ROLE = "SILENT"
EXPECTED = {"formal": 1000, "holdout": 24}
ACCURACY = "ACCURACY"
# v0.114.0 card text and OnPlay. Fixed quantity, not necessarily usable this turn.
IMMEDIATE_SHIV = frozenset({
    "BLADE_DANCE", "BLADE_OF_INK", "CLOAK_AND_DAGGER", "FAN_OF_KNIVES",
    "HIDDEN_DAGGERS", "LEADING_STRIKE", "UP_MY_SLEEVE",
})
SHIV = IMMEDIATE_SHIV | {"INFINITE_BLADES"}
# BUBBLE_BUBBLE requires existing Poison. NOXIOUS_FUMES, ENVENOM and
# CORROSIVE_WAVE need a later turn, an unblocked hit, or another draw.
POISON = frozenset({"BOUNCING_FLASK", "DEADLY_POISON", "HAZE", "OUTBREAK",
                    "POISONED_STAB", "SNAKEBITE"})
OUTCOMES = ("accuracy", "direct_poison", "other", "skip")
DIMENSIONS = ("shiv_in_deck", "accuracy_offered", "direct_poison_offered", "accuracy_in_deck")


def check_catalog(vocab):
    catalog = json.loads((BASE / "vocab" / "catalog.json").read_bytes())
    check(catalog["game_version"] == "v0.114.0" and catalog["vocab_hash"] == vocab.hash, "catalog")
    cards = catalog["categories"]["card"]
    names = vocab.entries["card"]
    for name in SHIV | POISON | {ACCURACY, "STORM_OF_STEEL"}:
        levels = cards[str(names.index(name))]
        check(levels and all(x["pool"] == "SILENT_CARD_POOL" and
                             x["multiplayer_constraint"] != "MultiplayerOnly" for x in levels), "card_scope")
        if name in POISON:
            check(all(x["vars"]["PoisonPower"]["base"] > 0 for x in levels), "poison_definition")
        if name in IMMEDIATE_SHIV:
            check(all(any(x["vars"].get(k, {}).get("base", 0) > 0 for k in ("Cards", "Shivs"))
                      for x in levels), "shiv_definition")
    return {
        "accuracy": ACCURACY, "shiv_sources": sorted(SHIV), "immediate_shiv": sorted(IMMEDIATE_SHIV),
        "conditional_shiv_in_broad_only": ["STORM_OF_STEEL"], "direct_poison": sorted(POISON),
        "excluded_conditional_or_delayed_poison": ["BUBBLE_BUBBLE", "NOXIOUS_FUMES", "CORROSIVE_WAVE", "ENVENOM"],
        "unit": "Executed pick or skip with at least two legal pick/skip alternatives. Reopens count again.",
        "denominator": "n counts decisions, games counts distinct runs in the bucket. Rates divide by n.",
        "opponents": "Each distinct other card offered alongside Accuracy counts once per decision. Buckets overlap.",
        "scope": "Historical observed actions only. No attribution, policy causation, or win-rate inference.",
    }


def record(buckets, deck, offers, picked):
    """Call only on a verified choice. IDs collapse copies and levels for opportunity counts."""
    has_shiv, has_acc = bool(deck & SHIV), ACCURACY in deck
    acc, poison = ACCURACY in offers, bool(offers & POISON)
    outcome = ("skip" if picked is None else "accuracy" if picked == ACCURACY
               else "direct_poison" if picked in POISON else "other")

    def add(key, value=outcome):
        buckets[key][value] += 1

    add(("group", has_shiv, acc, poison, has_acc))
    add(("summary", "all"))
    if poison:
        add(("summary", "direct_poison_offered"))
        if offers - POISON:
            add(("summary", "direct_poison_and_nonpoison_offered"))
        for card in offers & POISON:
            add(("poison_card", card), "target" if picked == card else "other" if picked in POISON else outcome)
    if not acc:
        return
    add(("summary", "accuracy_offered"))
    if poison:
        add(("summary", "accuracy_vs_direct_poison"))
    if has_shiv:
        add(("summary", "shiv_accuracy_offered"))
        if poison:
            add(("summary", "shiv_accuracy_vs_direct_poison"))
    for label, present in (("shiv", has_shiv), ("no_shiv", not has_shiv),
                           ("immediate_shiv", bool(deck & IMMEDIATE_SHIV)),
                           ("broad_shiv", has_shiv or "STORM_OF_STEEL" in deck)):
        if present and not has_acc:
            add(("summary", label + "_first_accuracy"))
            if poison:
                add(("summary", label + "_first_accuracy_vs_direct_poison"))
    for card in offers - {ACCURACY}:
        pair_result = ("target" if card == picked else "other" if picked in POISON else outcome)
        add(("opponent", "all", card), pair_result)
        if has_shiv:
            add(("opponent", "shiv", card), pair_result)
            if not has_acc:
                add(("opponent", "shiv_first_accuracy", card), pair_result)
    if picked is not None and picked != ACCURACY:
        add(("chosen_instead", "all"), picked)
        if has_shiv and not has_acc:
            add(("chosen_instead", "shiv_first_accuracy"), picked)


def reward(frame, projection, chosen, row, vocab, counts, buckets):
    counts["reward_frames"] += 1
    # The shared decoder verifies every action against the physical source row,
    # checks chosen == projected[row], and cross-checks the complete pre-pick deck.
    decoded, (kind, selected, (deck, _)) = decode_offer(frame, projection, chosen, row, vocab)
    counts["action_" + kind] += 1
    if kind not in ("PICK", "SKIP"):
        return
    actions = projection["actions"]
    offers = {a[1] for a in actions if a[0] == "pick"}
    if not offers or decoded["available_PICK"] == 0 or (
            decoded["cards_visible"] + int(bool(decoded["available_SKIP"])) < 2):
        counts["no_choice"] += 1
        return
    counts["decisions"] += 1
    record(buckets, {identity[0] for identity in deck}, offers, selected[0] if selected else None)


def scan(packets, vocab):
    counts, buckets = Counter(games=1), defaultdict(Counter)
    pandora = False
    for f, projection, chosen, row in packets:
        g, h = f.gvals, f.header
        if h[H.MSG_TYPE] == MsgType.TERMINAL:
            win = g[G.TERMINAL_REASON] == TerminalReason.WIN
            check((win or g[G.TERMINAL_REASON] == TerminalReason.DEATH)
                  and h[H.RESULT] == (Result.WIN if win else Result.LOSS)
                  and projection["public"].get("outcome") == ("win" if win else "loss")
                  and projection["public"].get("floor") == g[G.TOTAL_FLOOR], "terminal")
            for key, counter in buckets.items():
                if key[0] != "chosen_instead":
                    counter["games"] = 1
            return ("pandora" if pandora else "clean"), counts, dict(buckets)
        pandora |= _scope(f, projection, ROLE, vocab) or chosen == ["event_relic", "PANDORAS_BOX"]
        if g[G.KIND] == Kind.CARD_REWARD:
            reward(f, projection, chosen, row, vocab, counts, buckets)
    raise Rejected("missing_terminal")


def read_game(path):
    try:
        index = int(path.name.split(".")[0])
        wire = path.parents[2] / "wire" / ROLE / f"{index:06d}.wire.gz"
        vocab = cached_vocab(BASE / "vocab" / "vocab.json")
        with gzip.open(path, "rb") as t, gzip.open(wire, "rb") as w:
            return scan(_packets(t, w, ROLE, index, vocab), vocab)
    except (ValueError, EOFError, OSError, KeyError, TypeError, IndexError, AttributeError,
            struct.error, zlib.error) as exc:
        code = str(exc) if isinstance(exc, (Rejected, Reject)) else type(exc).__name__
        return "rejected", Counter({code: 1}), {}


def distribution(counter, target=False):
    names = ("accuracy", "target", "other", "skip") if target else OUTCOMES
    values = {name: counter[name] for name in names}
    n = sum(values.values())
    return {"n": n, "games": counter["games"], **values,
            "rates": {k: round(v / n, 6) if n else None for k, v in values.items()}}


def report(buckets):
    def summary(label):
        return distribution(buckets["summary", label])
    common = ["all", "direct_poison_offered", "direct_poison_and_nonpoison_offered",
              "accuracy_offered", "accuracy_vs_direct_poison", "shiv_accuracy_offered",
              "shiv_accuracy_vs_direct_poison"]
    common += [prefix + "_first_accuracy" + suffix
               for prefix in ("shiv", "no_shiv", "immediate_shiv", "broad_shiv")
               for suffix in ("", "_vs_direct_poison")]
    return {
        "summary": {name: summary(name) for name in common},
        "groups": [{**dict(zip(DIMENSIONS, flags)), **distribution(buckets[("group", *flags)])}
                   for flags in itertools.product((False, True), repeat=4)],
        "direct_poison_by_card": {cid: distribution(buckets["poison_card", cid], True)
                                  for cid in sorted(POISON)},
        "accuracy_by_opponent": {name: {key[2]: distribution(buckets[key], True)
                                        for key in sorted(buckets) if key[:2] == ("opponent", name)}
                                 for name in ("all", "shiv", "shiv_first_accuracy")},
        "chosen_instead": {name: dict(buckets["chosen_instead", name].most_common())
                           for name in ("all", "shiv_first_accuracy")},
    }


def audit(root, split, workers=1, limit=None):
    definitions = check_catalog(cached_vocab(BASE / "vocab" / "vocab.json"))
    files = sorted((root / "traces" / ROLE).glob("*.jsonl.gz"))[:limit]
    check(files and workers > 0 and (limit is None or limit > 0), "no_inputs_or_invalid_workers")
    check(all(p.name.split(".")[0].isdecimal() for p in files), "invalid_filename")
    check(len({int(p.name.split(".")[0]) for p in files}) == len(files), "duplicate_game")
    totals, buckets, rejected = Counter(), defaultdict(Counter), Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for group, counts, cells in pool.map(read_game, files):
            if group == "rejected":
                rejected.update(counts)
                continue
            totals.update(counts)
            totals[group + "_games"] += 1
            for key, cell in cells.items():
                buckets[key].update(cell)
    aggregate = report(buckets)
    check(sum(x["n"] for x in aggregate["groups"]) == totals["decisions"]
          == aggregate["summary"]["all"]["n"], "inconsistent_denominator")
    complete = limit is None and len(files) == totals["games"] == EXPECTED[split] and not rejected
    return dict(split=split, role=ROLE, game_version="v0.114.0", ascension=10, complete=complete,
                files=len(files), rejected=dict(rejected), counts=dict(totals), definitions=definitions, **aggregate)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", choices=EXPECTED, required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("output exists")
    data = audit(args.root, args.split, args.workers, args.limit)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    if data["rejected"] or (args.limit is None and not data["complete"]):
        raise SystemExit("Incomplete panel, inspect aggregate rejection counts.")


if __name__ == "__main__":
    main()
