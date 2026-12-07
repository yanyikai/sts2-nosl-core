"""Public reward fixture remapped to synthetic Silent choices, no player files."""
from collections import Counter, defaultdict
from io import BytesIO
import itertools
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "tests"))
sys.path.insert(0, str(BASE / "research"))
from test_audit_offers import C, G, H, Kind, O, Reward, S, T, Verb, VOCAB, Zone, sc, wire
import audit_silent_picks as audit
import pick_history as history


def fixture(offers=("ACCURACY", "DEADLY_POISON", "BACKFLIP"), deck=("BLADE_DANCE",)):
    f = Reward()
    f.table(T.SEATS)[0][S.CHARACTER_ID] = VOCAB.entries["character"].index("SILENT")
    for i, card in enumerate(c for c in f.table(T.CARDS) if c[C.ZONE] == Zone.DECK):
        card[C.CARD_ID] = VOCAB.entries["card"].index(deck[i] if i < len(deck) else "DEFEND_SILENT")
    for row, cid in zip(f.offers, offers):
        row[C.CARD_ID] = VOCAB.entries["card"].index(cid)
    f.refresh_projection()
    f.projected["public"]["character"] = "SILENT"
    return f


def streams(*, damage=False, wrong_choice=False):
    f, trace, binary = fixture(), BytesIO(), BytesIO()
    meta = dict(character="SILENT", panel_index=3, seed="private-secret")
    line = lambda x: json.dumps(x).encode() + b"\n"
    trace.write(line(dict(type="start", schema=1, **meta)))
    binary.write(b"SPIRE-WIRE-1\n" + line(dict(reset_flags=795, **meta)))
    for seq, row in enumerate((0, 2, -1)):
        if row >= 0:
            chosen = f.projected["actions"][1 if wrong_choice else row]
            trace.write(line(dict(type="step", seq=seq, chosen=chosen, frame=f.projected)))
        else:
            f.header[H.MSG_TYPE], f.header[H.FLAGS], f.header[H.RESULT] = sc.MsgType.TERMINAL, 1, sc.Result.WIN
            f.gvals[G.KIND], f.gvals[G.TERMINAL_REASON] = Kind.TERMINAL, sc.TerminalReason.WIN
            f.rows[T.ACTIONS] = []
            terminal = dict(type="terminal", public=dict(outcome="win", floor=f.gvals[G.TOTAL_FLOOR]))
            trace.write(line(dict(type="finish", seq=seq, frame=terminal)))
        raw = f.raw(seq)
        binary.write(wire.PACKET.pack(1 if row >= 0 else 2, seq, row, len(raw)) + raw)
    if damage:
        binary.write(b"private-secret")
    trace.seek(0)
    binary.seek(0)
    return trace, binary


class SilentAudit(unittest.TestCase):
    def setUp(self):
        self.counts, self.buckets = Counter(), defaultdict(Counter)

    def feed(self, frame, row):
        audit.reward(frame, frame.projected, frame.projected["actions"][row],
                     row, VOCAB, self.counts, self.buckets)

    def test_catalog_fixed_conditional_and_delayed(self):
        d = audit.check_catalog(VOCAB)
        self.assertEqual((len(d["shiv_sources"]), len(d["direct_poison"])), (8, 6))
        self.assertNotIn("BUBBLE_BUBBLE", audit.POISON)
        self.assertNotIn("BLADE_SYMPHONY", audit.SHIV)
        for card in ["STORM_OF_STEEL", "INFINITE_BLADES", "BLADE_OF_INK"]:
            self.feed(fixture(deck=(card,)), 1)
        summary = audit.report(self.buckets)["summary"]
        self.assertEqual([summary[p + "_first_accuracy"]["n"]
                          for p in ["immediate_shiv", "shiv", "broad_shiv", "no_shiv"]], [1, 2, 3, 1])

    def test_sixteen_disjoint_groups_and_explicit_denominators(self):
        for flags in itertools.product((False, True), repeat=4):
            shiv, acc, poison, previous = flags
            deck = tuple(c for c, include in (("BLADE_DANCE", shiv), ("ACCURACY", previous)) if include)
            cards = ("ACCURACY" if acc else "ENVENOM", "HAZE" if poison else "NOXIOUS_FUMES", "BACKFLIP")
            for row in range(4):
                self.feed(fixture(cards, deck), row)
        data = audit.report(self.buckets)
        self.assertEqual(len(data["groups"]), 16)
        for group in data["groups"]:
            self.assertEqual(group["n"], 4)
            self.assertEqual(group["accuracy"], int(group["accuracy_offered"]))
            self.assertEqual(group["direct_poison"], int(group["direct_poison_offered"]))
            self.assertEqual(group["skip"], 1)
        self.assertEqual(data["summary"]["all"]["n"], 64)
        self.assertEqual(data["summary"]["direct_poison_offered"]["n"], 32)
        self.assertEqual(data["summary"]["shiv_first_accuracy_vs_direct_poison"]["n"], 4)
        self.assertIsNone(data["direct_poison_by_card"]["SNAKEBITE"]["rates"]["target"])

    def test_duplicates_third_choice_and_existing_accuracy(self):
        self.feed(fixture(("ACCURACY", "HAZE", "HAZE")), 3)
        self.feed(fixture(("ACCURACY", "HAZE", "SNAKEBITE")), 3)
        self.feed(fixture(("ACCURACY", "HAZE", "BACKFLIP"), ("ACCURACY", "BLADE_DANCE")), 1)
        data = audit.report(self.buckets)
        pair = data["accuracy_by_opponent"]["shiv_first_accuracy"]["HAZE"]
        self.assertEqual((pair["n"], pair["target"], pair["other"]), (2, 1, 1))
        self.assertEqual(data["accuracy_by_opponent"]["shiv"]["HAZE"]["accuracy"], 1)
        self.assertEqual(data["direct_poison_by_card"]["HAZE"]["n"], 3)
        self.assertEqual(data["chosen_instead"]["all"], {"SNAKEBITE": 1, "HAZE": 1})
        self.assertEqual(data["summary"]["accuracy_vs_direct_poison"]["direct_poison"], 2)

    def test_excluded_actions_and_forced_pick(self):
        for kind in ("REROLL", "SACRIFICE"):
            f = fixture()
            f.table(T.OPTIONS)[0][O.KEY_ID] = VOCAB.entries["card_reward_alt"].index(kind)
            f.projected["actions"][0] = ["reward_alt", kind]
            self.feed(f, 0)
        f = fixture()
        f.table(T.POTIONS).append([0, sc.ItemZone.OWNED, 1, 2, 0, -1, 0])
        f.table(T.ACTIONS).insert(0, [Verb.DISCARD_POTION, 0, T.POTIONS, 0, -1, 0, 0])
        f.projected["actions"].insert(0, ["discard_potion", 1])
        self.feed(f, 0)
        f = fixture()
        f.rows[T.OPTIONS] = []
        f.rows[T.ACTIONS] = f.rows[T.ACTIONS][1:2]
        for row in f.offers[1:]:
            f.rows[T.CARDS].remove(row)
        f.projected["actions"] = f.projected["actions"][1:2]
        self.feed(f, 0)
        self.assertEqual((self.counts["reward_frames"], self.counts["no_choice"]), (4, 1))
        self.assertEqual(self.counts["decisions"], 0)
        self.assertFalse(self.buckets)

    def test_wire_validation_privacy_and_run_denominator(self):
        path = Path("private-secret/traces/SILENT/000003.jsonl.gz")
        for args, expected in (({}, "clean"), ({"damage": True}, "rejected"), ({"wrong_choice": True}, "rejected")):
            with patch.object(audit.gzip, "open", side_effect=streams(**args)):
                group, counts, cells = audit.read_game(path)
            self.assertEqual(group, expected, counts)
            self.assertNotIn("private-secret", str((group, counts, cells)))
            if group == "clean":
                data = audit.report(defaultdict(Counter, cells))
                self.assertNotIn("panel_index", json.dumps(data))
                s = data["summary"]["shiv_first_accuracy_vs_direct_poison"]
                self.assertEqual((s["games"], s["n"], s["direct_poison"], s["skip"]), (1, 2, 1, 1))
                self.assertEqual(s["rates"]["direct_poison"], 0.5)
            else:
                self.assertEqual(cells, {})

    def test_scope_and_native_row_are_not_inferred_from_trace(self):
        f = fixture()
        f.gvals[G.ASCENSION] = 9
        with self.assertRaisesRegex(audit.Rejected, "scope"):
            audit.scan([(f, f.projected, ["skip"], 0)], VOCAB)
        f = fixture()
        f.projected["actions"][2][1] = "ACCURACY"
        with self.assertRaisesRegex(audit.Rejected, "action_projection"):
            self.feed(f, 2)


class SilentHistory(unittest.TestCase):
    def setUp(self):
        self.state = dict(character="SILENT", ascension=10, deck=[["BLADE_DANCE", 1, "E", 2]])
        self.actions = [dict(kind="take", card_id="ACCURACY"), dict(kind="skip")]

    def test_matches_offline_definitions_and_both_cells(self):
        self.assertEqual((history.SHIV, history.POISON), (audit.SHIV, audit.POISON))
        for cid in audit.SHIV:
            state = dict(self.state, deck=[[cid, 0, "", 1]])
            plain = history.accuracy_history(state, self.actions, "zh")
            self.assertEqual(plain["summary"], "历史同场 235 次 · 精准 1 / 其他 120 / 跳过 114")
            self.assertIn("141 局", plain["details"])
            self.assertIn("没有直接施毒牌", plain["details"])
        for cid in audit.POISON:
            rows = self.actions + [dict(kind="take", card_id=cid)] * 2
            match = history.accuracy_history(self.state, rows, "zh")
            self.assertEqual(match["summary"], "历史同场 79 次 · 精准 0 / 毒 21 / 其他 19 / 跳过 39")
            self.assertIn("56 局", match["details"])
            self.assertIn("无法说明", match["details"])
            en = history.accuracy_history(self.state, rows, "en-US")
            self.assertIn("79 past offers", en["summary"])
            self.assertIn("56 runs", en["details"])
            self.assertIn("cannot explain", en["details"])
        rows = self.actions + [dict(kind="take", card_id="ENVENOM"), dict(kind="reroll", card_id="HAZE")]
        self.assertIn("235", history.accuracy_history(self.state, rows, "en")["summary"])

    def test_suppress_out_of_scope_or_unavailable(self):
        for edit in [dict(character="IRONCLAD"), dict(ascension=9), dict(in_combat=True),
                     dict(deck=[]), dict(deck=[["BLADE_DANCE", 1, "", 0]]),
                     dict(deck=[["STORM_OF_STEEL", 0, "", 1]]),
                     dict(deck=[*self.state["deck"], ["ACCURACY", 1, "", 1]])]:
            self.assertIsNone(history.accuracy_history(dict(self.state, **edit), self.actions, "zh"))
        for rows in [[], self.actions[:1], self.actions[1:], [self.actions[0], dict(kind="reroll")],
                     [self.actions[1], dict(kind="skip", card_id="ACCURACY")]]:
            self.assertIsNone(history.accuracy_history(self.state, rows, "en"))

    @unittest.skipUnless(os.environ.get("SPIRELENS_SILENT_AUDIT_DIR"), "optional external aggregate reports")
    def test_generated_reports(self):
        """Set SPIRELENS_SILENT_AUDIT_DIR to the folder containing silent-{split}-01.json."""
        root = Path(os.environ["SPIRELENS_SILENT_AUDIT_DIR"])
        for split, expected in (("formal", history.FORMAL), ("holdout", {
                False: (3, 0, 0, 1, 4), True: (1, 0, 1, 0, 0)})):
            data = json.loads((root / f"silent-{split}-01.json").read_bytes())
            self.assertEqual((data["complete"], data["rejected"], data["role"], data["split"],
                              data["game_version"], data["ascension"], data["counts"]["games"]),
                             (True, {}, "SILENT", split, "v0.114.0", 10, audit.EXPECTED[split]))
            self.assertEqual(data["definitions"], audit.check_catalog(VOCAB))
            cells = [g for g in data["groups"] if g["shiv_in_deck"] and g["accuracy_offered"]
                     and not g["accuracy_in_deck"]]
            self.assertEqual(len(cells), 2)
            self.assertEqual({g["direct_poison_offered"]: tuple(g[k] for k in ("games", *audit.OUTCOMES))
                              for g in cells}, expected)
            for cell in cells:
                self.assertEqual(cell["n"], sum(cell[k] for k in audit.OUTCOMES))


if __name__ == "__main__":
    unittest.main()
