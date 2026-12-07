"""Public MAP frame and artificial boundary cases. No simulation or remote I/O."""
import base64
from collections import defaultdict
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE), str(BASE / "research")]
from research import route_history as rh
import extract_battles as wire
from spire import schema as sc
from spire.schema import ActionCol as A, G, H, Kind, MapNodeCol as N, SeatCol as S, Table as T

V = wire.cached_vocab(BASE / "vocab" / "vocab.json")
ROLE = "IRONCLAD"


def vid(category, label):
    return V.entries[category].index(label)


class Frame:
    def __init__(self):
        with gzip.open(BASE / "tests" / "phase2_sample_frames.json.gz", "rt", encoding="utf-8") as f:
            sample = json.load(f)["MAP"]
        raw = base64.b64decode(sample.get("raw_b64") or sample["frame_b64"])
        self.header = list(wire.HEADER.unpack_from(raw))
        f = wire.WireFrame(raw, self.header[H.N_TABLES], self.header[H.STEP_ID], V.hash)
        self.gvals = list(f.gvals)
        self.rows = {t: [list(row) for row in f.table(t)] for t in T}

    def table(self, t):
        return self.rows[t]

    def raw(self, seq):
        data, directory = bytearray(), []
        for tid in T:
            rows = self.table(tid)
            directory.extend((tid, len(rows), sc.N_COLS[tid], sc.DATA_OFFSET + len(data), 0))
            for row in rows:
                data.extend(wire.ROWS[tid].pack(*row))
        self.header[H.N_TABLES] = wire.LAYOUTS[795]
        for tid in range(sc.N_TABLES, self.header[H.N_TABLES]):
            data.extend(wire.ENTRY.pack(tid, 0, wire.WIDTHS[tid], sc.DATA_OFFSET + len(data) + wire.ENTRY.size, 0))
        self.header[H.STEP_ID], self.header[H.N_ACTIONS] = seq, len(self.table(T.ACTIONS))
        self.header[H.FRAME_BYTES] = sc.DATA_OFFSET + len(data)
        return wire.HEADER.pack(*self.header) + wire.GLOBAL.pack(*self.gvals) + wire.DIRECTORY.pack(*directory) + data


def packet(act=1, wins=None, *, kind=Kind.MAP, turn=1, hp=64, node=None, victory=False, floor=1):
    f = Frame()
    g, seat = f.gvals, f.table(T.SEATS)[0]
    g[G.ACT_INDEX], g[G.ACT_FLOOR], g[G.TOTAL_FLOOR] = act - 1, floor, 17 * (act - 1) + floor
    g[G.BOSSES_WON] = act - 1 if wins is None else wins
    g[G.KIND], g[G.IN_COMBAT] = kind, int(kind == Kind.COMBAT)
    seat[S.TURN_NUMBER], seat[S.HP], seat[S.MAX_HP] = turn, hp, 80
    public = dict(character=ROLE, ascension=10, hp=hp, max_hp=80, act=act, floor=g[G.TOTAL_FLOOR],
                  potions=[None] * seat[S.POTION_SLOTS], relics=[])
    if kind == Kind.TERMINAL:
        f.header[H.MSG_TYPE], f.header[H.FLAGS] = sc.MsgType.TERMINAL, sc.FrameFlag.TERMINAL
        f.header[H.RESULT] = sc.Result.WIN if victory else sc.Result.LOSS
        g[G.TERMINAL_REASON] = sc.TerminalReason.WIN if victory else sc.TerminalReason.DEATH
        f.rows[T.ACTIONS] = []
        public.update(outcome="win" if victory else "loss")
        return f, dict(type="terminal", public=public), None, -1
    projected = dict(type="decision", public=public, screen=wire.SCREENS[kind])
    if kind == Kind.COMBAT:
        g[G.ROOM_TYPE] = vid("enum:RoomType", "Boss")
        return f, projected, None, 0
    nodes = f.table(T.MAP_NODES)
    if node:
        nodes[f.table(T.ACTIONS)[1][A.SRC_ROW]][N.POINT_TYPE] = vid("enum:MapPointType", node)
    projected["actions"] = [["map", nodes[a[A.SRC_ROW]][N.COL], nodes[a[A.SRC_ROW]][N.ROW]]
                            for a in f.table(T.ACTIONS)]
    public["map"] = [[r[N.COL], r[N.ROW], V.name("enum:MapPointType", r[N.POINT_TYPE]), []] for r in nodes]
    return f, projected, projected["actions"][1], 1


def game(*steps):
    return rh.extract(steps, ROLE, V)


class RouteHistory(unittest.TestCase):
    def test_map_native_projection_and_question_mark(self):
        step = packet()
        self.assertEqual(rh.selected_node(*step, V), "Monster")
        step = packet(node="Unknown")
        f, projected, chosen, idx = step
        f.table(T.MAP_NODES)[f.table(T.ACTIONS)[idx][A.SRC_ROW]][N.RESOLVED_ROOM] = vid("enum:RoomType", "Elite")
        self.assertEqual(rh.selected_node(*step, V), "Unknown")
        with self.assertRaisesRegex(rh.Reject, "map_projection"):
            rh.selected_node(f, projected, projected["actions"][0], idx, V)
        f.table(T.ACTIONS)[idx][A.SRC_ROW] = -1
        with self.assertRaisesRegex(rh.Reject, "map_source"):
            rh.selected_node(f, projected, chosen, idx, V)

    def test_death_before_door_and_turn_two_only(self):
        end = packet(kind=Kind.TERMINAL)
        row = game(packet(), end)[0]
        self.assertEqual(row[0][0], "IRONCLAD|1|0|Monster|0|3|0")
        self.assertEqual(row[1:4], (0, 0, None))
        self.assertEqual(game(packet(), packet(kind=Kind.COMBAT, turn=2), end)[0][1:4], (1, 0, None))
        self.assertEqual(game(packet(), packet(kind=Kind.COMBAT, hp=16), end)[0][1:4], (1, 0, 16))

    def test_changing_act_credits_only_previous_act(self):
        rows = game(packet(), packet(kind=Kind.COMBAT, hp=13), packet(2), packet(2, kind=Kind.TERMINAL))
        self.assertEqual([row[1:4] for row in rows], [(1, 1, 13), (0, 0, None)])

    def test_double_boss_requires_terminal_victory_and_distinct_doors(self):
        for victory in (False, True):
            rows = game(packet(3), packet(3, kind=Kind.COMBAT, hp=51),
                        packet(3, 3, node="Boss", hp=24, floor=17),
                        packet(3, 3, kind=Kind.COMBAT, hp=22), packet(3, 3, kind=Kind.TERMINAL, victory=victory))
            self.assertEqual([r[1:4] for r in rows], [(1, int(victory), 51), (1, int(victory), 22)])
            self.assertIn("|3|1|Boss|", rows[-1][0][0])
        rows = game(packet(3), packet(3, kind=Kind.COMBAT, hp=51), packet(3, 3, node="Boss"),
                    packet(3, 3, kind=Kind.TERMINAL))
        self.assertEqual(rows[-1][1:4], (0, 0, None))

    def test_incomplete_pandora_and_bad_belt_reject_game(self):
        with self.assertRaisesRegex(rh.Reject, "incomplete"):
            game(packet())
        end = packet(kind=Kind.TERMINAL)
        end[0].gvals[G.TERMINAL_REASON] = sc.TerminalReason.DECISION_CAP
        with self.assertRaisesRegex(rh.Reject, "unconfirmed_terminal"):
            game(packet(), end)
        bad = packet()
        bad[1]["public"]["potions"] = ["made-up"]
        with self.assertRaisesRegex(rh.Reject, "belt"):
            game(bad)
        bad[1]["public"]["relics"] = ["PANDORAS_BOX"]
        with self.assertRaisesRegex(rh.Reject, "pandora"):
            game(packet(), bad)

    def test_each_level_deduplicates_per_run_thresholds_and_fallback(self):
        groups = [rh.keys(ROLE, 1, 0, "Unknown", 3, 45, 80, pots) for pots in [0, 1]]
        buckets = defaultdict(rh.Bucket)
        for i in range(60):
            records = [(g, int(i < 48), int(i < 40), 24 if i < 42 else None, 1, 3) for g in groups]
            rh.add_game(buckets, records * 3)
            if i == 58:
                self.assertIsNone(buckets[groups[0][-1]].publish())
        row = buckets[groups[0][-1]].publish()
        self.assertEqual((row["n"], row["reach"], row["clear"], row["hp_n"]), (60, 48, 40, 42))
        self.assertLess(row["after_ci"][0], 40 / 48)
        self.assertGreater(row["after_ci"][1], 40 / 48)
        self.assertIsNone(rh.Bucket(n=100, reach=39, hp=[25] * 39).publish())
        table = {groups[0][1]: row, groups[0][-1]: row}
        self.assertEqual(rh.lookup(table, groups[1])[0], 1)
        self.assertEqual(rh.lookup(table, rh.keys(ROLE, 1, 0, "Elite", 3, 45, 80, 1)), (None, None))
        report = rh.assess(table, [(2, records[0]), (2, records[1])])
        self.assertEqual((report["shown"], report["seed_groups"], report["after_n"]), (2, 1, 0))
        self.assertAlmostEqual(report["clear_brier"], (40 / 60) ** 2, places=6)

    def test_two_panel_cli_never_exports_raw_rows_or_fits_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for panel, index in (("formal", 0), ("formal", 8), ("holdout", 0)):
                path = root / panel
                for sub in ("traces", "wire"):
                    (path / sub / ROLE).mkdir(parents=True, exist_ok=True)
                with gzip.open(path / "traces" / ROLE / f"{index:06d}.jsonl.gz", "wt", encoding="utf-8") as t, \
                        gzip.open(path / "wire" / ROLE / f"{index:06d}.wire.gz", "wb") as w:
                    meta = dict(character=ROLE, panel_index=index)
                    print(json.dumps(dict(type="start", schema=1, **meta)), file=t)
                    w.write(b"SPIRE-WIRE-1\n" + json.dumps(dict(reset_flags=795, **meta)).encode() + b"\n")
                    for seq, (frame, projection, chosen, choice) in enumerate((packet(), packet(kind=Kind.TERMINAL))):
                        print(json.dumps(dict(seq=seq, type="finish" if seq else "step", frame=projection,
                                              chosen=chosen)), file=t)
                        raw = frame.raw(seq)
                        w.write(wire.PACKET.pack(seq + 1, seq, choice, len(raw)) + raw)
            out = root / "history.gz"
            run = subprocess.run([sys.executable, "-B", "-S", str(Path(rh.__file__)),
                                  "--formal", str(root / "formal"), "--holdout", str(root / "holdout"),
                                  "--out", str(out), "--workers", "2", "--limit", "2"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            report = json.loads(gzip.decompress(out.read_bytes()))
            self.assertEqual(report["rows"], {})
            self.assertEqual(report["counts"]["fit"]["games"], 1)
            for arm in ("test", "holdout"):
                self.assertEqual(report["validation"][arm]["probes"], 1)
                self.assertEqual(report["validation"][arm]["shown"], 0)
            self.assertNotIn("chosen", json.dumps(report))


if __name__ == "__main__":
    unittest.main()
