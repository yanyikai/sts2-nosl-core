"""Offline Chinese reward-copy audit, one aggregate per panel.

python -S audit_copy.py --root PANEL --split formal --workers 8 --out NEW.json

Only the wire is needed. audit_offers separately checks trace/wire agreement.
Render every actual offer with its public deck and relics, including Pandora.
No inference, live localization, hidden state, trajectory or generated text export.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import json
from pathlib import Path
import re
import struct
import sys
import zlib

from audit_offers import ALT, EXPECTED, Rejected, check, _model
from extract_battles import BASE, HEADER, LAYOUTS, PACKET, ROLES, WireFrame, cached_vocab
from choice_explainer import build_choice_explanations
from spire import schema as sc
from spire.schema import (
    ActionCol as A, CardCol as C, FrameFlag, G, H, ItemZone, Kind, MsgType,
    OptionCol as O, OptionFlag, OptionKind, RelicCol as R, Result, SeatCol as S,
    Table as T, TerminalReason, Verb, Zone,
)

FIELDS = ("name", "brief", "now", "future", "fit", "threat", "cost")
IDENTITY = ("action_idx", "offer_pos", "kind", "card_id", "upgrade", "enchantment")
BAD_LITERAL = re.compile(r"(?<![a-z0-9_])(?:none|null|nan|undefined|inf)(?![a-z0-9_])", re.I)
MARKUP = re.compile(r"[{}]|\[/?[a-zA-Z][^\]]*\]|(?:diff|energyIcons|starIcons)\(\)")
TOKEN = re.compile(r"[A-Za-z][A-Za-z_0-9]*")
HAN = re.compile(r"[\u3400-\u9fff]")
KIND_AT = struct.Struct("<i")


class CopyEngine:
    """Mirror RadarFeatureBuilder's level lookup and unsynced RadarEngine.card_label."""
    def __init__(self, vocab, directory):
        catalog = json.loads((directory / "catalog.json").read_bytes())
        check(catalog["game_version"] == "v0.114.0" and catalog["vocab_hash"] == vocab.hash, "catalog")
        self.builder = self
        self.card_levels_by_name = {
            vocab.name("card", int(k)): levels
            for k, levels in catalog["categories"]["card"].items() if levels
        }
        titles = json.loads((directory / "fair-localization-eng.json").read_bytes())["tables"]["cards"]
        self.titles = {k[:-6]: v for k, v in titles.items()
                       if k.endswith(".title") and "." not in k[:-6] and isinstance(v, str)}
        check(self.titles, "titles")
        self.title_values = frozenset(self.titles.values())
        self.variables = {key for levels in self.card_levels_by_name.values()
                          for level in levels for key in level.get("vars", {})}

    def card_label(self, cid, upg=0, lang="zh"):
        title = self.titles.get(cid) or cid.replace("_", " ").title()
        return title + (f"+{upg}" if upg > 1 else "+" if upg == 1 else "")

    @lru_cache(maxsize=16384)
    def issues(self, text, is_name):
        # "Null", "TURBO", "FTL" and other official English titles are valid
        # fallback names. inspect_reward still validates the exact card and level.
        if is_name and re.sub(r"\+\d*$", "", text) in self.title_values:
            return ()
        flags = []
        if BAD_LITERAL.search(text):
            flags.append("null_literal")
        if MARKUP.search(text):
            flags.append("markup")
        if not is_name and not HAN.search(text):
            flags.append("no_han")
        # Titles can overlap single-word variables. Check prose separately.
        tokens = TOKEN.findall(text)
        if not is_name and any(t in self.variables or t.endswith("Var") for t in tokens):
            flags.append("variable_candidate")
        if any("_" in t or (t.isupper() and len(t) >= 3) for t in tokens):
            flags.append("id_candidate")
        return tuple(flags)


@lru_cache(maxsize=1)
def assets():
    directory = BASE / "vocab"
    vocab = cached_vocab(directory / "vocab.json")
    return vocab, CopyEngine(vocab, directory)


class Rows(list):
    """Allow the same row and two-index access as the live frame."""
    def __getitem__(self, index):
        if isinstance(index, tuple):
            return super().__getitem__(index[0])[index[1]]
        return super().__getitem__(index)


class Reward:
    kind = Kind.CARD_REWARD

    def __init__(self, native):
        self.rows = {t: Rows(native.table(t)) for t in (T.CARDS, T.ACTIONS, T.OPTIONS)}

    def table(self, tid):
        return self.rows[tid]


def inputs(native, vocab):
    """Independent public-state projection and expected output for each physical button."""
    frame = Reward(native)
    deck, offered, buttons = Counter(), {}, {}
    for i, card in enumerate(frame.table(T.CARDS)):
        zone, n, up, eid = (card[c] for c in (C.ZONE, C.COUNT, C.UPGRADE_LEVEL, C.ENCHANT_ID))
        if zone not in (Zone.DECK, Zone.OFFER):
            continue
        check(card[C.SEAT] == 0 and n > 0 and up >= 0, "card")
        key = (_model(vocab, "card", card[C.CARD_ID]), up,
               _model(vocab, "enchantment", eid) if eid > 1 else "")
        if zone == Zone.DECK:
            deck[key] += n
        else:
            check(n == 1, "offer_count")
            offered[i] = (card[C.POS], "take", *key)
    check(sorted(v[0] for v in offered.values()) == list(range(len(offered))), "positions")
    check(sum(deck.values()) == native.table(T.SEATS)[0][S.DECK_COUNT], "deck")
    relics = sorted((vocab.name("relic", r[R.RELIC_ID]), r[R.COUNTER])
                    for r in native.table(T.RELICS) if r[R.ZONE] == ItemZone.OWNED and r[R.SEAT] == 0)
    for i, option in enumerate(frame.table(T.OPTIONS)):
        if option[O.KIND] == OptionKind.CARD_REWARD_ALT and not option[O.FLAGS] & OptionFlag.LOCKED:
            kind = _model(vocab, "card_reward_alt", option[O.KEY_ID])
            check(kind in ALT and option[O.SEAT] == 0, "alternative")
            buttons[i] = kind.lower()
    expected = []
    for idx, action in enumerate(frame.table(T.ACTIONS)):
        verb, src, row = (action[c] for c in (A.VERB, A.SRC_TABLE, A.SRC_ROW))
        check(action[A.SEAT] == 0, "seat")
        if verb == Verb.PICK_OFFER_CARD:
            check(src == T.CARDS and row in offered, "pick")
            expected.append((idx, *offered.pop(row)))
        elif verb == Verb.CHOOSE_OPTION:
            check(src == T.OPTIONS and row in buttons, "option")
            expected.append((idx, -1, buttons.pop(row), "", 0, ""))
        elif verb == Verb.SKIP:
            expected.append((idx, -1, "skip", "", 0, ""))
        else:
            check(verb in (Verb.USE_POTION, Verb.DISCARD_POTION), "verb")
    check(not offered and not buttons, "unmapped")
    return frame, dict(deck=[[*k, n] for k, n in sorted(deck.items())], relics=relics), expected


def inspect_reward(native, vocab, engine, counts):
    frame, state, expected = inputs(native, vocab)
    counts["rewards"] += 1
    counts["expected"] += len(expected)
    for key in expected:
        counts[key[2]] += 1
    try:
        rows = build_choice_explanations(state, {}, [], engine, "zh", frame=frame, vocab=vocab)
    except Exception:
        counts["render_error_frames"] += 1
        return
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        counts["bad_output_frames"] += 1
        return
    counts["rendered"] += len(rows)
    actual = [tuple(r.get(k) for k in IDENTITY) for r in rows]
    if actual != expected:
        counts["misaligned_frames"] += 1
    if len({repr(k[0]) for k in actual}) < len(rows):
        counts["duplicate_action_frames"] += 1
    briefs, bodies = {}, {}
    different = set()
    for i, row in enumerate(rows):
        matched = i < len(expected) and actual[i] == expected[i]
        take = matched and expected[i][2] == "take"
        flags = set()
        for field in FIELDS:
            text = row.get(field)
            if not isinstance(text, str) or not text.strip():
                counts["empty_" + field] += 1
                flags.add("empty")
                continue
            flags.update(engine.issues(text, field == "name"))
        if take:
            cid, up, ench = expected[i][3:]
            if row.get("name") != engine.card_label(cid, up):
                flags.add("wrong_title")
            if not any(lv["level"] == up for lv in engine.card_levels_by_name.get(cid, ())):
                counts["no_catalog_level"] += 1
            counts["take_aligned"] += 1
            counts["generic_brief"] += int("具体触发条件请看牌面" in str(row.get("brief")))
            counts["generic_now"] += int("具体触发条件请看牌面" in str(row.get("now")))
            counts["brief_equals_now"] += int(row.get("brief") == row.get("now"))
            counts["take_nonempty"] += int("empty" not in flags)
            different.add(cid)
            if "empty" not in flags:
                briefs.setdefault(row["brief"].strip(), set()).add(cid)
                bodies.setdefault(tuple(row[k].strip() for k in FIELDS[1:]), set()).add(cid)
        if matched:
            counts["aligned"] += 1
            counts["aligned_nonempty"] += int("empty" not in flags)
        counts.update(flags)
    counts["multiple_ids_frames"] += int(len(different) > 1)
    counts["same_brief_frames"] += int(any(len(ids) > 1 for ids in briefs.values()))
    counts["same_body_frames"] += int(any(len(ids) > 1 for ids in bodies.values()))


def scan(stream, role, index, vocab, engine):
    check(stream.readline(32) == b"SPIRE-WIRE-1\n", "magic")
    meta = json.loads(stream.readline(500))
    check(role in ROLES and (meta["character"], meta["panel_index"]) == (role, index)
          and meta["reset_flags"] in LAYOUTS, "identity")
    layout = LAYOUTS[meta["reset_flags"]]
    counts = Counter(games=1)
    seq = 0
    while True:
        packet, step, choice, size = PACKET.unpack(stream.read(PACKET.size))
        check(packet in (1, 2) and seq == step and sc.DATA_OFFSET <= size <= 16 * 1024 * 1024, "packet")
        payload = stream.read(size)
        h = HEADER.unpack_from(payload)
        check(len(payload) == h[H.FRAME_BYTES] == size and h[H.STEP_ID] == seq
              and h[H.VOCAB_HASH] == vocab.hash and h[H.MAGIC] == sc.FRAME_MAGIC
              and h[H.SCHEMA_VERSION] == sc.SCHEMA_VERSION, "header")
        seq += 1
        if packet == 2:
            terminal = WireFrame(payload, layout, step, vocab.hash)
            check(choice == -1 and h[H.MSG_TYPE] == MsgType.TERMINAL and h[H.FLAGS] & FrameFlag.TERMINAL
                  and (terminal.gvals[G.TERMINAL_REASON], h[H.RESULT]) in
                  ((TerminalReason.DEATH, Result.LOSS), (TerminalReason.WIN, Result.WIN))
                  and not stream.read(1), "terminal")
            return counts
        check(h[H.MSG_TYPE] == MsgType.OBS and h[H.RESULT] == Result.IN_PROGRESS
              and not h[H.FLAGS] & FrameFlag.TERMINAL and 0 <= choice < h[H.N_ACTIONS], "step")
        if KIND_AT.unpack_from(payload, sc.GLOBAL_OFFSET + sc.WORD * G.KIND)[0] == Kind.CARD_REWARD:
            native = WireFrame(payload, layout, step, vocab.hash)
            g, seats = native.gvals, native.table(T.SEATS)
            check(g[G.N_SEATS] == len(seats) == 1 and g[G.ASCENSION] == 10
                  and _model(vocab, "enum:GameMode", g[G.GAME_MODE]) == "Standard"
                  and _model(vocab, "character", seats[0][S.CHARACTER_ID]) == role, "scope")
            inspect_reward(native, vocab, engine, counts)


def read_game(path):
    vocab, engine = assets()
    role = path.parent.name
    try:
        index = int(path.name.split(".")[0])
        check(path.name == f"{index:06d}.wire.gz", "filename")
        with gzip.open(path, "rb") as stream:
            return role, scan(stream, role, index, vocab, engine)
    except (ValueError, OSError, EOFError, TypeError, IndexError, KeyError, AttributeError,
            struct.error, zlib.error) as error:
        code = str(error) if isinstance(error, Rejected) else type(error).__name__
        return "rejected", Counter(games=1, **{"reason_" + code: 1})


def summary(c):
    c = c.copy()
    for key in ("games rewards expected take skip reroll sacrifice rendered aligned aligned_nonempty "
                "take_aligned take_nonempty no_catalog_level generic_brief generic_now brief_equals_now "
                "multiple_ids_frames same_brief_frames same_body_frames misaligned_frames duplicate_action_frames "
                "render_error_frames bad_output_frames empty null_literal markup no_han variable_candidate "
                "id_candidate wrong_title").split():
        c.setdefault(key, 0)
    rates = {n: c[n] / c[d] if c[d] else None for n, d in (
        ("aligned", "expected"), ("aligned_nonempty", "expected"), ("take_nonempty", "take"),
        ("generic_brief", "take_aligned"), ("generic_now", "take_aligned"),
        ("brief_equals_now", "take_aligned"), ("same_brief_frames", "multiple_ids_frames"),
        ("same_body_frames", "multiple_ids_frames"))}
    return dict(counts=dict(sorted(c.items())), rates=rates)


def audit(root, split, workers, limit=None):
    files = [p for role in sorted(ROLES)
             for p in sorted((root / "wire" / role).glob("*.wire.gz"))[:limit]]
    if not files or workers < 1 or (limit is not None and limit < 1):
        raise ValueError("no wire or invalid workers/limit")
    totals = defaultdict(Counter)
    all_counts = Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (role, counts) in enumerate(pool.map(read_game, files), 1):
            totals[role].update(counts)
            if role != "rejected":
                all_counts.update(counts)
            if i % 200 == 0 or i == len(files):
                print(json.dumps(dict(processed=i, files=len(files), rewards=all_counts["rewards"])),
                      file=sys.stderr, flush=True)
    runs, rewards = EXPECTED[split]
    complete = (limit is None and len(files) == all_counts["games"] == runs
                and all_counts["rewards"] == rewards and all(totals[r]["games"] == runs // len(ROLES) for r in ROLES))
    return dict(split=split, game_version="v0.114.0", ascension=10, language="zh", files=len(files),
                expected_runs=runs, expected_rewards=rewards, complete=complete,
                scope="Wire reward actions with public deck and relics. English title fallback. "
                      "No live localization, policy, inference or elite values. Not semantic accuracy.",
                metrics="Aligned means ordered action, position, kind, card, upgrade and enchantment. "
                        "Nonempty requires all seven text fields. Issue counters count rows. "
                        "Variable and ID matches are candidates. Repetition compares distinct card IDs "
                        "within a reward, excluding titles. Shared wording can be intentional.",
                all=summary(all_counts), rejected=dict(totals.pop("rejected", {})),
                by_role={r: summary(c) for r, c in sorted(totals.items())})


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
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(report, output, allow_nan=False, indent=2)
        output.write("\n")
    if report["rejected"] or (args.limit is None and not report["complete"]):
        raise SystemExit("Incomplete panel. See aggregate report.")


if __name__ == "__main__":
    main()
