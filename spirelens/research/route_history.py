"""Read original map choices and jointly observed act endpoints. Standard library only.

python3 -B -S spirelens/research/route_history.py --formal PANEL --holdout PANEL2 \
    --out route_history.json.gz --workers 12

Historical associations under the observed policies, never a comparison of forks.
Unknown nodes retain the question mark. No future room, realized alternative,
chosen index or identifier is used as a covariate. Nothing per-run is exported.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import gzip
import hashlib
import json
from math import sqrt
from pathlib import Path
import struct
import sys
import zlib

from extract_battles import BASE, LAYOUTS, PACKET, ROLES, SCREENS, WireFrame, cached_vocab
from spire.schema import (
    ActionCol as A, FrameFlag, G, H, ItemZone, Kind, MapNodeCol as N, MapNodeState,
    MsgType, PotionCol as P, RelicCol as R, Result, SeatCol as S, Table as T,
    TerminalReason, Verb,
)

MIN_N, MIN_DOOR = 60, 40
NODES = {"Unknown", "Shop", "Treasure", "RestSite", "Monster", "Elite", "Boss", "Ancient"}


class Reject(ValueError):
    """Fixed aggregate exclusion codes, without raw trajectories or file names."""


def require(test, code):
    if not test:
        raise Reject(code)


def keys(role, act, stage, node, floor, hp, max_hp, pots):
    """Independent buckets at each relaxation. Never pool roles, acts, stages or nodes."""
    prefix = f"{role}|{act}|{stage}|{node}|{floor // 4}|"
    quartile = min(3, 4 * hp // max_hp)
    half = "L" if 2 * hp < max_hp else "H"
    return (prefix + f"{quartile}|{int(pots > 0)}", prefix + f"{quartile}|*",
            prefix + f"{half}|*", prefix + "*|*")


def selected_node(frame, projection, chosen, native_row, vocab):
    """Validate native row, projected action and visible map position independently."""
    actions = frame.table(T.ACTIONS)
    require(0 <= native_row < len(actions), "map_row")
    action = actions[native_row]
    if action[A.VERB] in (Verb.DISCARD_POTION, Verb.USE_POTION):
        return None
    nodes, source = frame.table(T.MAP_NODES), action[A.SRC_ROW]
    require(action[A.VERB] == Verb.TRAVEL and action[A.SEAT] == 0
            and action[A.SRC_TABLE] == T.MAP_NODES and 0 <= source < len(nodes), "map_source")
    row = nodes[source]
    require(row[N.STATE] == MapNodeState.REACHABLE, "unreachable")
    point = vocab.name("enum:MapPointType", row[N.POINT_TYPE])
    coord = [row[N.COL], row[N.ROW]]
    require(point in NODES and len(projection["actions"]) == len(actions)
            and projection["actions"][native_row] == chosen == ["map", *coord], "map_projection")
    matches = [r[2] for r in projection["public"]["map"] if r[:2] == coord]
    require(matches == [point], "map_type")
    return point


def _packets(trace, wire, role, index, vocab):
    require(wire.readline(32) == b"SPIRE-WIRE-1\n", "wire_magic")
    meta, start = json.loads(wire.readline(500)), json.loads(trace.readline())
    require(meta["reset_flags"] in LAYOUTS and start["type"] == "start" and start["schema"] == 1
            and all((r["character"], r["panel_index"]) == (role, index) for r in (meta, start)), "pair")
    for seq, line in enumerate(trace):
        x = json.loads(line)
        kind, step, choice, length = PACKET.unpack(wire.read(PACKET.size))
        require(seq == step == x["seq"] and kind in (1, 2) and 0 < length <= 16 * 1024 * 1024, "incomplete")
        f = WireFrame(wire.read(length), LAYOUTS[meta["reset_flags"]], seq, vocab.hash)
        h, g, projection = f.header, f.gvals, x["frame"]
        if kind == 2:
            require(choice == -1 and h[H.MSG_TYPE] == MsgType.TERMINAL and h[H.FLAGS] & FrameFlag.TERMINAL
                    and x["type"] == "finish" and projection["type"] == "terminal"
                    and not trace.read(1) and not wire.read(1), "incomplete")
            yield f, projection, None, -1
            return
        require(h[H.MSG_TYPE] == MsgType.OBS and h[H.RESULT] == Result.IN_PROGRESS
                and not h[H.FLAGS] & FrameFlag.TERMINAL and 0 <= choice < h[H.N_ACTIONS]
                and x["type"] == "step" and SCREENS.get(g[G.KIND]) == projection["screen"], "step")
        yield f, projection, x.get("chosen"), choice
    raise Reject("incomplete")


def extract(packets, role, vocab):
    """Buffer a single run until a verified terminal. A late rejection drops all of it."""
    maps, doors, seen_boss = [], {}, set()
    max_act, won, victory = 0, 0, None
    for frame, projection, chosen, native_row in packets:
        g, p = frame.gvals, projection.get("public", {})
        if frame.header[H.MSG_TYPE] == MsgType.TERMINAL:
            victory = g[G.TERMINAL_REASON] == TerminalReason.WIN
            require((victory or g[G.TERMINAL_REASON] == TerminalReason.DEATH)
                    and frame.header[H.RESULT] == (Result.WIN if victory else Result.LOSS)
                    and p.get("outcome") == ("win" if victory else "loss")
                    and p.get("floor") == g[G.TOTAL_FLOOR], "unconfirmed_terminal")
            won = max(won, g[G.BOSSES_WON])
            continue
        seats = frame.table(T.SEATS)
        require(len(seats) == g[G.N_SEATS] == 1 and g[G.ASCENSION] == 10
                and vocab.name("enum:GameMode", g[G.GAME_MODE]) == "Standard"
                and vocab.name("character", seats[0][S.CHARACTER_ID]) == role, "scope")
        seat = seats[0]
        act, floor = g[G.ACT_INDEX] + 1, g[G.ACT_FLOOR]
        hp, limit = seat[S.HP], seat[S.MAX_HP]
        require(1 <= act <= 3 and act >= max_act and won <= g[G.BOSSES_WON] <= 4, "history_rewind")
        max_act, won = act, g[G.BOSSES_WON]
        if p or projection.get("type") != "bridge_coverage":
            require((p["character"], p["ascension"], p["act"], p["floor"], p["hp"], p["max_hp"])
                    == (role, 10, act, g[G.TOTAL_FLOOR], hp, limit), "public_disagreement")
        if (chosen == ["event_relic", "PANDORAS_BOX"] or "PANDORAS_BOX" in p.get("relics", ())
                or any(r[R.ZONE] == ItemZone.OWNED and vocab.name("relic", r[R.RELIC_ID]) == "PANDORAS_BOX"
                       for r in frame.table(T.RELICS))):
            raise Reject("pandora")
        stage = won - (act - 1)
        if g[G.IN_COMBAT] and vocab.name("enum:RoomType", g[G.ROOM_TYPE]) == "Boss":
            require(stage == 0 or (act == 3 and stage == 1), "boss_stage")
            seen_boss.add((act, stage))
            if g[G.KIND] == Kind.COMBAT and (act, stage) not in doors:
                # First visible decision, after automatic start effects. A later
                # turn is evidence of arrival, never an entry HP observation.
                doors[act, stage] = hp if seat[S.TURN_NUMBER] == 1 and 0 < hp <= limit else None
        if g[G.KIND] != Kind.MAP:
            continue
        point = selected_node(frame, projection, chosen, native_row, vocab)
        if point is None:
            continue
        require(not g[G.IN_COMBAT] and floor >= 0 and 0 < hp <= limit
                and (stage == 0 or (act == 3 and stage == 1)), "map_stage")
        belt = [None] * seat[S.POTION_SLOTS]
        for row in frame.table(T.POTIONS):
            if row[P.ZONE] == ItemZone.OWNED:
                slot = row[P.SLOT]
                require(row[P.SEAT] == 0 and 0 <= slot < len(belt) and belt[slot] is None, "slot")
                belt[slot] = vocab.name("potion", row[P.POTION_ID])
        require(p.get("potions") == belt, "belt")
        maps.append((act, stage, floor, keys(role, act, stage, point, floor, hp, limit, sum(map(bool, belt)))))
    require(victory is not None, "incomplete")
    require(not victory or max_act == 3, "premature_win")
    result = []
    for act, stage, floor, group in maps:
        # Winning the first of two final bosses is not an act clear.
        clear = victory if act == 3 else max_act > act or won >= act
        reach = clear or (act, stage) in seen_boss or won >= act + stage
        result.append((group, int(reach), int(clear), doors.get((act, stage)), act, floor))
    return result


def read_game(job):
    split, path = job
    role, index = path.parent.name, int(path.name.split(".")[0])
    arm = "holdout" if split == "holdout" else "test" if index % 10 >= 8 else "fit"
    try:
        wire = path.parents[2] / "wire" / role / f"{index:06d}.wire.gz"
        vocab = cached_vocab(BASE / "vocab" / "vocab.json")
        with gzip.open(path, "rb") as t, gzip.open(wire, "rb") as w:
            data = extract(_packets(t, w, role, index, vocab), role, vocab)
        return arm, role, index, None, data
    except (ValueError, EOFError, OSError, IndexError, KeyError, AttributeError, TypeError, struct.error, zlib.error) as exc:
        return arm, role, index, str(exc) if isinstance(exc, Reject) else type(exc).__name__, []


def wilson(k, n):
    z = 1.95996398454
    p = k / n
    mid = p + z * z / (2 * n)
    spread = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(max(0., (mid - spread) / (1 + z * z / n)), 6),
            round(min(1., (mid + spread) / (1 + z * z / n)), 6)]


@dataclass
class Bucket:
    n: int = 0
    reach: int = 0
    clear: int = 0
    hp: list = field(default_factory=list)

    def add(self, reach, clear, door):
        self.n += 1
        self.reach += reach
        self.clear += clear
        if door is not None:
            self.hp.append(door)

    def publish(self):
        if self.n < MIN_N or len(self.hp) < MIN_DOOR:
            return None
        values = sorted(self.hp)
        lo, med, hi = (values[round(p * (len(values) - 1))] for p in (.2, .5, .8))
        return dict(n=self.n, reach=self.reach, clear=self.clear, hp_n=len(values),
                    hp_lo=lo, hp_med=med, hp_hi=hi, reach_ci=wilson(self.reach, self.n),
                    clear_ci=wilson(self.clear, self.n), after_ci=wilson(self.clear, self.reach))


def add_game(buckets, data):
    seen = set()
    for group, reach, clear, hp, _, _ in data:
        for key in group:
            if key not in seen:
                buckets[key].add(reach, clear, hp)
                seen.add(key)


def lookup(rows, group):
    for level, key in enumerate(group):
        if key in rows:
            return level, rows[key]
    return None, None


def assess(rows, probes):
    """One prespecified probe per game. Independent seeds are shared across roles."""
    totals = Counter()
    levels = Counter()
    seeds = set()
    for index, (group, reach, clear, hp, _, _) in probes:
        seeds.add(index)
        level, row = lookup(rows, group)
        if row is None:
            continue
        levels[str(level)] += 1
        totals["shown"] += 1
        for field, observed, probability in (
                ("reach", reach, row["reach"] / row["n"]),
                ("clear", clear, row["clear"] / row["n"]),
                ("after", clear, row["clear"] / row["reach"])):
            if field == "after" and not reach:
                continue
            totals[field + "_n"] += 1
            totals[field + "_observed"] += observed
            totals[field + "_predicted"] += probability
            totals[field + "_brier"] += (probability - observed) ** 2
        if hp is not None:
            totals["hp_n"] += 1
            totals["hp_mae"] += abs(row["hp_med"] - hp)
            totals["hp_p20_p80_coverage"] += int(row["hp_lo"] <= hp <= row["hp_hi"])
    result = dict(probes=len(probes), seed_groups=len(seeds), shown=totals["shown"], levels=dict(levels),
                  coverage=totals["shown"] / len(probes) if probes else None)
    for field in ("reach", "clear", "after", "hp"):
        count = totals[field + "_n"]
        result[field + "_n"] = count
        for suffix in (("mae", "p20_p80_coverage") if field == "hp" else ("observed", "predicted", "brier")):
            name = field + "_" + suffix
            result[name] = round(totals[name] / count, 6) if count else None
    return result


def build(jobs, workers):
    buckets = defaultdict(Bucket)
    probes, counts = defaultdict(list), defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (arm, role, index, reason, data) in enumerate(pool.map(read_game, jobs), 1):
            tally = counts[arm]
            tally["files"] += 1
            if reason:
                tally["excluded_" + reason] += 1
            else:
                tally["games"] += 1
                tally["map_choices"] += len(data)
                if arm == "fit":
                    add_game(buckets, data)
                elif data:
                    # Pick one historical map observation uniformly within this game.
                    # No resampling to obtain a supported key or a successful outcome.
                    salt = hashlib.sha256(f"route-v1/{arm}/{role}/{index}".encode()).digest()
                    probes[arm].append((index, data[int.from_bytes(salt[:8], "big") % len(data)]))
            if i % 200 == 0 or i == len(jobs):
                print(json.dumps(dict(processed=i, total=len(jobs), counts=counts)), file=sys.stderr, flush=True)
    rows = {key: row for key, bucket in buckets.items() if (row := bucket.publish()) is not None}
    validation = {name: assess(rows, probes[name]) for name in ("test", "holdout")}
    vocab = cached_vocab(BASE / "vocab" / "vocab.json")
    return dict(schema=1, game="v0.114.0", ascension=10, vocab_hash=vocab.hash & 0xffffffff,
                min_n=MIN_N, min_door=MIN_DOOR, rows=rows, counts=dict(counts), validation=validation,
                source="observed_next_node", split="formal panel_index % 10 < 8 fit, 8-9 test, holdout separate",
                unit="first per game per key; evaluation one sampled map per game")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, help="sample N files per role and panel for smoke tests")
    args = parser.parse_args()
    if args.out.exists() or args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("output exists or invalid workers/limit")
    if args.formal.resolve() == args.holdout.resolve():
        parser.error("panels must be disjoint")
    jobs = []
    for split, root, size in (("formal", args.formal, 1000), ("holdout", args.holdout, 24)):
        for role in sorted(ROLES):
            files = sorted((root / "traces" / role).glob("*.jsonl.gz"))[:args.limit]
            if not args.limit and (len(files) != size or len({int(f.name.split(".")[0]) for f in files}) != size):
                parser.error("missing or duplicate panel entries")
            jobs.extend((split, path) for path in files)
    if not jobs:
        parser.error("no trace files")
    bundle = build(jobs, args.workers)
    if not args.limit and (not bundle["rows"] or any(
            k.startswith("excluded_") and k != "excluded_pandora" and v
            for tally in bundle["counts"].values() for k, v in tally.items())):
        raise SystemExit("Unverified routes or incomplete panel. Inspect aggregate counts before export.")
    blob = json.dumps(bundle, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    with args.out.open("xb") as out:
        out.write(gzip.compress(blob, compresslevel=9, mtime=0))
    print(json.dumps(dict(keys=len(bundle["rows"]), counts=bundle["counts"], validation=bundle["validation"])))


if __name__ == "__main__":
    main()
