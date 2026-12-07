"""Stream paired public SpireHost observations, emitting one gzip JSON line per fight.

Run with --root <panel-directory> --split formal --out formal.jsonl.gz --workers 12.
Deploy this file alongside ../server/combat_features.py, ../server/spire/schema.py and
../vocab/vocab.json. Only Python's standard library is required.

panel_index groups the same seed across characters within a split. Only the
snapshots are features. A reward endpoint includes automatic victory healing
before the first reward decision. A death has zero remaining HP. Other verified
wins lack an HP observation and must be masked for survivor HP regression.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import struct
import sys
import zlib

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "server"))
from combat_features import ROLES, combat_features
from spire import schema as sc
from spire.schema import G, H, Kind, SeatCol as S, Table as T

# examples/sts2_lockstep/wire.py. No resets, hidden-draw or unknown layouts.
LAYOUTS = {795: 20, 6939: 21, 15131: 27, 134216475: 32}
PACKET = struct.Struct("<BiiI")
HEADER = struct.Struct(f"<{sc.HEADER_LEN}i")
GLOBAL = struct.Struct(f"<{sc.GLOBAL_LEN}i")
DIRECTORY = struct.Struct(f"<{sc.DIR_STRIDE * sc.N_TABLES}i")
ENTRY = struct.Struct(f"<{sc.DIR_STRIDE}i")
ROWS = tuple(struct.Struct(f"<{width}i") for width in sc.N_COLS)
WIDTHS = (*sc.N_COLS, sc.FORECAST_N_COLS, *sc.CALC_N_COLS, sc.STRUCT_REF_N_COLS,
          *sc.PUB_V2_N_COLS, *sc.CALC5_N_COLS, *sc.CALC6_N_COLS)
SCREENS = {Kind.MAP: "map", Kind.COMBAT: "combat", Kind.CARD_SELECT: "select",
           Kind.REWARD: "reward_list", Kind.CARD_REWARD: "reward", Kind.EVENT: "event",
           Kind.SHOP: "shop", Kind.REST: "rest", Kind.TREASURE: "treasure",
           Kind.CONFIRM: "confirm", Kind.BUNDLE: "bundle", Kind.CRYSTAL: "crystal"}


class Vocab:
    def __init__(self, path):
        obj = json.loads(Path(path).read_bytes())
        if obj["game_version"] != "v0.114.0":
            raise ValueError("wrong_game_version")
        data = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        self.hash = int.from_bytes(hashlib.sha256(data).digest()[:4], "little", signed=True)
        self.entries = {k: v["entries"] for k, v in obj["categories"].items()}

    def name(self, category, index):
        if index < 0:
            raise ValueError("negative_vocab_id")
        return self.entries[category][index]


class WireFrame:
    """Read only approved v1 tables. Check trailer boundaries, never decode trailers."""
    def __init__(self, payload, tables, seq, vocab_hash):
        self.payload = payload
        h = self.header = HEADER.unpack_from(payload)
        self.gvals = GLOBAL.unpack_from(payload, sc.GLOBAL_OFFSET)
        if (h[H.MAGIC] != sc.FRAME_MAGIC or h[H.SCHEMA_VERSION] != sc.SCHEMA_VERSION
                or h[H.FRAME_BYTES] != len(payload) or h[H.GLOBAL_LEN] != sc.GLOBAL_LEN
                or h[H.STEP_ID] != seq or h[H.VOCAB_HASH] != vocab_hash):
            raise ValueError("bad_frame_header_or_vocab")
        self.directory = d = DIRECTORY.unpack_from(payload, sc.DIR_OFFSET)
        if h[H.N_TABLES] != tables and not (
                h[H.MSG_TYPE] == sc.MsgType.TERMINAL and not d[1] and h[H.N_TABLES] == sc.N_TABLES):
            raise ValueError("unexpected_table_count")
        end = sc.DATA_OFFSET
        for i in range(0, len(d), sc.DIR_STRIDE):
            if d[i + 1] >= 0:
                end = d[i + 3] + sc.WORD * d[i + 1] * d[i + 2]
        sc.validate_directory(d, end, h[H.FLAGS])
        for tid in range(sc.N_TABLES, h[H.N_TABLES]):
            ident, n, width, off, _ = ENTRY.unpack_from(payload, end)
            # Table 20 can also denote HDRAW. Only STRUCT_REF has width seven.
            if ident != tid or n < 0 or width != WIDTHS[tid] or off != end + ENTRY.size:
                raise ValueError("hidden_or_bad_trailer")
            end = off + sc.WORD * n * width
        if end != len(payload) or h[H.N_ACTIONS] != d[sc.DIR_STRIDE * T.ACTIONS + 1]:
            raise ValueError("bad_frame_length_or_actions")

    def table(self, table):
        pos = sc.DIR_STRIDE * table
        n, off = self.directory[pos + 1], self.directory[pos + 3]
        if n < 0:
            raise ValueError("missing_public_table")
        row = ROWS[table]
        return list(row.iter_unpack(memoryview(self.payload)[off:off + n * row.size]))


def paired(trace, wire, role, index, vocab):
    """Validate the two envelopes through gzip EOF, including trailing CRCs."""
    if wire.readline(32) != b"SPIRE-WIRE-1\n":
        raise ValueError("bad_wire_magic")
    meta, start = json.loads(wire.readline(500)), json.loads(trace.readline())
    if (start["type"] != "start" or start["schema"] != 1 or role not in ROLES
            or any((m["character"], m["panel_index"]) != (role, index) for m in (start, meta))
            or meta["reset_flags"] not in LAYOUTS):
        raise ValueError("unpaired_or_unaudited_run")
    tables = LAYOUTS[meta["reset_flags"]]
    for seq, line in enumerate(trace):
        x = json.loads(line)
        kind, step, choice, length = PACKET.unpack(wire.read(PACKET.size))
        if step != seq or x["seq"] != seq or not 0 < length <= 16 * 1024 * 1024 or kind not in (1, 2):
            raise ValueError("unpaired_or_interrupted_packet")
        native = WireFrame(wire.read(length), tables, seq, vocab.hash)
        h, g, f = native.header, native.gvals, x["frame"]
        if kind == 2:
            if (choice != -1 or x["type"] != "finish" or h[H.MSG_TYPE] != sc.MsgType.TERMINAL
                    or not h[H.FLAGS] & sc.FrameFlag.TERMINAL or f["type"] != "terminal"
                    or trace.read(1) or wire.read(1)):
                raise ValueError("invalid_terminal")
            yield native, f
            return
        if (h[H.MSG_TYPE] != sc.MsgType.OBS or h[H.RESULT] != sc.Result.IN_PROGRESS
                or h[H.FLAGS] & sc.FrameFlag.TERMINAL or not 0 <= choice < h[H.N_ACTIONS]
                or x["type"] != "step" or SCREENS.get(g[G.KIND]) != f["screen"]):
            raise ValueError("invalid_step")
        if x.get("chosen") == ["event_relic", "PANDORAS_BOX"]:
            raise ValueError("pandora")
        yield native, f
    raise ValueError("missing_terminal")


def extract_game(pairs, role, index, split, vocab, counts):
    """Buffer one run. A late Pandora pickup or corrupt packet rejects the whole run."""
    fights, active, previous_wins = [], None, 0

    def close(endpoint, hp=None, potions=None):
        nonlocal active
        if active is None:
            return
        if endpoint and active["snapshots"] and not active["invalid"]:
            snapshots = active["snapshots"]
            first = snapshots[0]
            fights.append(dict(split=split, panel_index=index, character=role, act=first["act"],
                               floor=first["floor"], room=first["room"], battle=active["wins"] + 1,
                               opening=first["lineup"], death=int(endpoint == "death"), post_hp=hp,
                               endpoint=endpoint, post_potions=potions, snapshots=snapshots))
        else:
            counts["discarded_fights"] += 1
        active = None

    for frame, projected in pairs:
        g, p = frame.gvals, projected.get("public", {})
        floor, wins = g[G.TOTAL_FLOOR], g[G.COMBATS_WON]
        if frame.header[H.MSG_TYPE] == sc.MsgType.TERMINAL:
            death = g[G.TERMINAL_REASON] == sc.TerminalReason.DEATH
            if (not death and g[G.TERMINAL_REASON] != sc.TerminalReason.WIN
                    or frame.header[H.RESULT] != (sc.Result.LOSS if death else sc.Result.WIN)
                    or p.get("outcome") != ("loss" if death else "win") or p.get("floor") != floor):
                raise ValueError("unconfirmed_terminal")
            if active and active["floor"] == floor:
                if death and wins == active["wins"]:
                    close("death", 0)
                elif wins == active["wins"] + 1 and g[G.LAST_WON_TOTAL_FLOOR] == floor:
                    close("win_only")
                elif not death and wins == active["wins"]:
                    close("win_only")
            close(None)
            continue
        seats = frame.table(T.SEATS)
        if (len(seats) != 1 or g[G.N_SEATS] != 1 or g[G.ASCENSION] != 10
                or vocab.name("enum:GameMode", g[G.GAME_MODE]) != "Standard"
                or vocab.name("character", seats[0][S.CHARACTER_ID]) != role):
            raise ValueError("outside_scope")
        seat = seats[0]
        expected = dict(character=role, floor=floor, act=g[G.ACT_INDEX] + 1, ascension=10,
                        hp=seat[S.HP], max_hp=seat[S.MAX_HP])
        if any(p.get(k) != v for k, v in expected.items()) and projected.get("type") != "bridge_coverage":
            raise ValueError("projection_mismatch")
        if "PANDORAS_BOX" in p.get("relics", ()) or any(
                r[sc.RelicCol.ZONE] == sc.ItemZone.OWNED
                and vocab.name("relic", r[sc.RelicCol.RELIC_ID]) == "PANDORAS_BOX"
                for r in frame.table(T.RELICS)):
            raise ValueError("pandora")
        if wins < previous_wins:
            raise ValueError("win_counter_rewind")
        previous_wins = wins
        combat = bool(g[G.IN_COMBAT])
        if active and (not combat or active["floor"] != floor or wins != active["wins"]):
            if wins == active["wins"] + 1 and g[G.LAST_WON_TOTAL_FLOOR] == active["floor"]:
                if (not combat and floor == active["floor"] and g[G.KIND] in (Kind.REWARD, Kind.CARD_REWARD)
                        and 0 < seat[S.HP] <= seat[S.MAX_HP] and p.get("hp") == seat[S.HP]):
                    potions = sum(row[sc.PotionCol.ZONE] == sc.ItemZone.OWNED for row in frame.table(T.POTIONS))
                    close("reward", seat[S.HP], potions)
                else:
                    close("win_only")
            else:
                close(None)
        if not combat or g[G.KIND] != Kind.COMBAT:
            continue
        turn = seat[S.TURN_NUMBER]
        if active is None:
            active = dict(floor=floor, wins=wins, turn=turn, n=0, snapshots=[], invalid=False)
        if turn < active["turn"]:
            active["invalid"] = True
        if turn != active["turn"]:
            active.update(turn=turn, n=0)
        active["n"] += 1
        if active["n"] in (1, 3):
            snapshot = combat_features(frame, vocab)
            if snapshot is None:
                if not active["snapshots"]:
                    active["invalid"] = True
                counts["missing_snapshot"] += 1
            else:
                if p and (p.get("turn") != turn or [e[0] for e in p["enemies"]] != [
                        vocab.name("monster", r[sc.CreatureCol.MODEL_ID])
                        for r in frame.table(T.CREATURES) if r[sc.CreatureCol.KIND] == sc.CreatureKind.ENEMY]):
                    raise ValueError("projection_combat_mismatch")
                active["snapshots"].append(snapshot)
    return fights


def read_game(job):
    path, split, vocab_path = job
    role, index = path.parent.name, int(path.name.split(".")[0])
    wire = path.parents[2] / "wire" / role / f"{index:06d}.wire.gz"
    counts = Counter()
    try:
        vocab = cached_vocab(vocab_path)
        with gzip.open(path, "rb") as t, gzip.open(wire, "rb") as w:
            fights = extract_game(paired(t, w, role, index, vocab), role, index, split, vocab, counts)
    except (ValueError, EOFError, OSError, IndexError, KeyError, TypeError, struct.error, zlib.error) as exc:
        why = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        return [], Counter({"excluded:" + why[:80]: 1})
    counts["games"] = 1
    counts["fights"] = len(fights)
    counts["snapshots"] = sum(len(f["snapshots"]) for f in fights)
    counts.update(f["endpoint"] for f in fights)
    return fights, counts


cached_vocab = lru_cache(maxsize=1)(Vocab)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", choices=("formal", "holdout"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, default=BASE / "vocab" / "vocab.json")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, help="first N runs per character for a smoke check")
    args = parser.parse_args()
    vocab = cached_vocab(args.vocab)
    files = [path for role in sorted(ROLES)
             for path in sorted((args.root / "traces" / role).glob("*.jsonl.gz"))[:args.limit]]
    if not files or args.workers < 1:
        parser.error("no panel traces or invalid worker count")
    jobs = [(p, args.split, args.vocab) for p in files]
    counts = Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool, gzip.open(args.out, "xt", encoding="utf-8",
                                                                         compresslevel=1) as out:
        for i, (fights, report) in enumerate(pool.map(read_game, jobs), 1):
            counts.update(report)
            for fight in fights:
                out.write(json.dumps(fight, separators=(",", ":"), allow_nan=False) + "\n")
            if i % 100 == 0 or i == len(files):
                print(json.dumps(dict(split=args.split, processed=i, total=len(files), vocab_hash=vocab.hash,
                                      counts=counts)), file=sys.stderr, flush=True)
    if not counts["fights"]:
        raise SystemExit("No verified fights")


if __name__ == "__main__":
    main()
