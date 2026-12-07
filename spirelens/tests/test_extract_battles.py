"""Synthetic public wire/trace pairs. No game, model, recorded seed or network."""
import base64
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "research"))
import extract_battles as eb
from spire import schema as sc
from spire.schema import G, H, Kind, SeatCol as S, Table as T

VOCAB_PATH = BASE / "vocab" / "vocab.json"
V = eb.Vocab(VOCAB_PATH)
ROLE = "IRONCLAD"


def vid(category, name):
    return V.entries[category].index(name)


def frame(seq, flags, *, kind=Kind.COMBAT, turn=1, hp=37, floor=8, wins=0,
          death=False, gap=False, asc=10, hidden=False, mismatch=False,
          pandora=False, enemy=2, concealed=False, last_floor=None):
    terminal = kind == Kind.TERMINAL
    combat = kind in (Kind.COMBAT, Kind.CARD_SELECT)
    h = [0] * sc.HEADER_LEN
    h[H.MAGIC], h[H.SCHEMA_VERSION], h[H.VOCAB_HASH] = sc.FRAME_MAGIC, sc.SCHEMA_VERSION, V.hash
    h[H.STEP_ID], h[H.GLOBAL_LEN], h[H.N_TABLES] = seq, sc.GLOBAL_LEN, eb.LAYOUTS[flags]
    h[H.MSG_TYPE] = sc.MsgType.TERMINAL if terminal else sc.MsgType.OBS
    h[H.FLAGS], h[H.N_ACTIONS] = int(terminal), int(not terminal)
    g = [0] * sc.GLOBAL_LEN
    g[G.KIND], g[G.N_SEATS], g[G.ASCENSION], g[G.IN_COMBAT] = kind, 1, asc, int(combat)
    g[G.GAME_MODE], g[G.ROOM_TYPE] = vid("enum:GameMode", "Standard"), vid("enum:RoomType", "Monster")
    g[G.TOTAL_FLOOR], g[G.COMBATS_WON], g[G.COMBAT_ROUND] = floor, wins, turn
    g[G.LAST_WON_TOTAL_FLOOR] = floor if last_floor is None else last_floor
    data = [[] for _ in range(sc.N_TABLES)]

    def row(table, values):
        r = [0] * sc.N_COLS[table]
        for col, value in values.items():
            r[col] = value
        data[table].append(r)

    if terminal:
        h[H.RESULT] = sc.Result.LOSS if death else sc.Result.WIN
        g[G.TERMINAL_REASON] = sc.TerminalReason.DEATH if death else sc.TerminalReason.WIN
        projected = dict(type="terminal", public=dict(floor=floor, outcome="loss" if death else "win", hp=0))
    else:
        row(T.ACTIONS, {})
        row(T.SEATS, {S.CHARACTER_ID: vid("character", ROLE), S.HP: hp, S.MAX_HP: 80, S.BLOCK: 4,
                      S.TURN_NUMBER: turn, S.DECK_COUNT: 17, S.POTION_SLOTS: 3, S.ENERGY: 3})
        row(T.POTIONS, {sc.PotionCol.ZONE: 1, sc.PotionCol.SLOT: 1, sc.PotionCol.POTION_ID: 2})
        if pandora:
            row(T.RELICS, {sc.RelicCol.ZONE: 1, sc.RelicCol.RELIC_ID: vid("relic", "PANDORAS_BOX")})
        p = dict(character=ROLE, hp=hp + int(mismatch), max_hp=80, act=1, floor=floor, ascension=asc)
        if combat:
            f, i = sc.CreatureCol, sc.IntentCol
            for alive in (0, 1):
                row(T.CREATURES, {f.KIND: sc.CreatureKind.ENEMY, f.ALIVE: alive, f.MODEL_ID: enemy,
                                  f.HP: -1 if concealed else 23, f.MAX_HP: 50})
                row(T.INTENTS, {i.OWNER_ROW: alive, i.HITS: 2, i.DMG_SEAT0: 7,
                                i.INTENT_TYPE: vid("enum:IntentType", "Hidden" if concealed else "Attack")})
            p.update(turn=turn, enemies=[[V.name("monster", enemy)]] * 2)
        projected = dict(screen=eb.SCREENS[kind], type="bridge_coverage" if gap else "decision")
        if not gap:
            projected["public"] = p
    body = bytearray()
    directory = []
    for tid, rows in enumerate(data):
        directory.extend((tid, len(rows), sc.N_COLS[tid], sc.DATA_OFFSET + len(body), 0))
        for r in rows:
            body.extend(eb.ROWS[tid].pack(*r))
    for tid in range(sc.N_TABLES, h[H.N_TABLES]):
        width = sc.HDRAW_N_COLS if hidden and tid == sc.HDRAW_TABLE else eb.WIDTHS[tid]
        body.extend(eb.ENTRY.pack(tid, 0, width, sc.DATA_OFFSET + len(body) + eb.ENTRY.size, 0))
    h[H.FRAME_BYTES] = sc.DATA_OFFSET + len(body)
    raw = eb.HEADER.pack(*h) + eb.GLOBAL.pack(*g) + eb.DIRECTORY.pack(*directory) + body
    return raw, projected


class Extraction(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.trace = self.root / "traces" / ROLE / "000007.jsonl.gz"
        self.wire = self.root / "wire" / ROLE / "000007.wire.gz"
        for path in (self.trace, self.wire):
            path.parent.mkdir(parents=True)

    def write(self, steps, flags=6939, trailing=False):
        meta = dict(character=ROLE, panel_index=7)
        with gzip.open(self.trace, "wt", encoding="utf-8") as t, gzip.open(self.wire, "wb") as w:
            print(json.dumps(dict(type="start", schema=1, **meta)), file=t)
            w.write(b"SPIRE-WIRE-1\n" + json.dumps(dict(reset_flags=flags, **meta)).encode() + b"\n")
            for seq, options in enumerate(steps):
                raw, projected = frame(seq, flags, **options)
                terminal = projected["type"] == "terminal"
                print(json.dumps(dict(type="finish" if terminal else "step", seq=seq, frame=projected)), file=t)
                w.write(eb.PACKET.pack(2 if terminal else 1, seq, -1 if terminal else 0, len(raw)) + raw)
            if trailing:
                w.write(b"x")
        return eb.read_game((self.trace, "formal", VOCAB_PATH))

    def test_layouts_subscreen_sampling_and_post_reward_healing(self):
        for flags in eb.LAYOUTS:
            with self.subTest(flags=flags):
                rows, report = self.write([{}, dict(kind=Kind.CARD_SELECT, gap=True), {}, {}, {},
                                           dict(turn=2, hp=32), dict(kind=Kind.REWARD, wins=1, hp=39),
                                           dict(kind=Kind.CARD_REWARD, wins=1, hp=55),
                                           dict(kind=Kind.TERMINAL, wins=1)], flags=flags)
                self.assertEqual(len(rows), 1, report)
                battle = rows[0]
                self.assertEqual((battle["endpoint"], battle["post_hp"], battle["death"]), ("reward", 39, 0))
                self.assertEqual([r["turn"] for r in battle["snapshots"]], [1, 1, 2])
                s = battle["snapshots"][0]
                self.assertEqual((s["enemy_count"], s["enemy_hp"], s["incoming"], s["unblocked"]), (1, 23, 14, 10))
                self.assertEqual(s["potion_slots"], [None, V.name("potion", 2), None])
                self.assertEqual((s["deck_size"], s["hp_frac"]), (17, 37 / 80))
                self.assertFalse({"death", "chosen", "post_hp", "panel_index", "wins"} & s.keys())
                json.dumps(rows, allow_nan=False)

    def test_terminal_zero_masked_for_wins_and_true_for_deaths(self):
        for death in (False, True):
            rows, report = self.write([dict(concealed=True), dict(kind=Kind.TERMINAL, death=death)])
            self.assertEqual(len(rows), 1, report)
            self.assertEqual(rows[0]["post_hp"], 0 if death else None)
            self.assertEqual(rows[0]["death"], int(death))
            for key in ("enemy_hp", "unblocked", "incoming"):
                self.assertIsNone(rows[0]["snapshots"][0][key])

    def test_same_floor_next_battle_and_summons(self):
        fights, _ = self.write([{}, dict(turn=2, enemy=3), dict(wins=1, enemy=4),
                                dict(kind=Kind.TERMINAL, wins=1, death=True)])
        self.assertEqual([f["endpoint"] for f in fights], ["win_only", "death"])
        self.assertEqual(fights[0]["opening"], V.name("monster", 2))
        self.assertEqual(fights[0]["snapshots"][-1]["lineup"], V.name("monster", 3))

    def test_event_death_and_unproven_boundary(self):
        fights, report = self.write([{}, dict(kind=Kind.EVENT), dict(kind=Kind.TERMINAL, death=True)])
        self.assertEqual(fights, [])
        self.assertEqual(report["discarded_fights"], 1)
        fights, _ = self.write([{}, dict(kind=Kind.EVENT, wins=1), dict(kind=Kind.TERMINAL, wins=1, death=True)])
        self.assertEqual(fights[0]["endpoint"], "win_only")

    def test_late_errors_and_pandora_quarantine_whole_run(self):
        for bad in (dict(pandora=True), dict(asc=9), dict(mismatch=True), dict(hidden=True)):
            rows, report = self.write([{}, dict(kind=Kind.REWARD, wins=1), dict(wins=1, **bad),
                                       dict(kind=Kind.TERMINAL, wins=1)])
            self.assertFalse(rows)
            self.assertTrue(any(k.startswith("excluded:") for k in report), report)
        self.assertFalse(self.write([{}, dict(kind=Kind.TERMINAL)], trailing=True)[0])
        self.assertFalse(self.write([{}, dict(kind=Kind.REWARD, wins=1)])[0])

    def test_command_line_standard_library_only(self):
        self.write([{}, dict(kind=Kind.TERMINAL, death=True)])
        out = self.root / "records.jsonl.gz"
        run = subprocess.run([sys.executable, "-B", "-S", str(Path(eb.__file__)), "--root", str(self.root),
                              "--out", str(out), "--split", "holdout", "--workers", "2", "--limit", "1"],
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        with gzip.open(out, "rt", encoding="utf-8") as f:
            self.assertEqual(json.loads(f.read())["split"], "holdout")

    def test_real_frame_public_parser_parity(self):
        with gzip.open(BASE / "tests" / "phase2_sample_frames.json.gz", "rt", encoding="utf-8") as f:
            sample = json.load(f)["COMBAT"]
        raw = base64.b64decode(sample.get("raw_b64") or sample["frame_b64"])
        h = eb.HEADER.unpack_from(raw)
        offline = eb.WireFrame(raw, h[H.N_TABLES], h[H.STEP_ID], V.hash)
        snapshot = eb.combat_features(offline, V)
        self.assertEqual((snapshot["lineup"], snapshot["enemy_hp"], snapshot["incoming"]),
                         ("SEAPUNK", 48, 13))
        try:
            from spire.proto import parse_frame
        except ModuleNotFoundError as exc:
            if exc.name != "numpy":
                raise
            self.skipTest("live parser needs NumPy")
        self.assertEqual(snapshot, eb.combat_features(parse_frame(raw), V))


if __name__ == "__main__":
    unittest.main()
