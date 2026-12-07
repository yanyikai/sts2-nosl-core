"""Synthetic corruption, duplicate and alignment checks on the public reward fixture."""
from collections import Counter
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE / "research"), str(BASE / "tests")]
import audit_copy as audit
from test_audit_offers import Reward
from spire import schema as sc
from spire.schema import CardCol as C, G, H, Kind, OptionCol as O, Table as T, Verb


class CopyAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vocab, cls.engine = audit.assets()

    def check_reward(self, reward, mutate=None):
        counts = Counter()
        render = audit.build_choice_explanations

        def altered(*args, **kwargs):
            rows = render(*args, **kwargs)
            if mutate:
                mutate(rows)
            return rows

        with patch.object(audit, "build_choice_explanations", altered):
            audit.inspect_reward(reward, self.vocab, self.engine, counts)
        return counts

    def test_real_order_duplicate_upgrade_and_enchant(self):
        r = Reward()
        r.offers[0][C.POS], r.offers[1][C.POS] = 1, 0
        for card in r.offers:
            card[C.CARD_ID] = self.vocab.entries["card"].index("BASH")
            card[C.UPGRADE_LEVEL] = 3
        r.offers[0][C.ENCHANT_ID] = 2
        _, state, expected = audit.inputs(r, self.vocab)
        self.assertEqual(expected[1], (1, 1, "take", "BASH", 3, self.vocab.name("enchantment", 2)))
        self.assertEqual(self.engine.card_label("BASH", 3), "Bash+3")
        self.assertEqual(sum(x[3] for x in state["deck"]), len(r.projected["public"]["deck"]))
        c = self.check_reward(r)
        self.assertEqual((c["expected"], c["aligned_nonempty"], c["no_catalog_level"]), (4, 4, 3))
        self.assertEqual((c["same_brief_frames"], c["multiple_ids_frames"]), (0, 0))
        self.assertIsNone(audit.summary(c)["rates"]["same_body_frames"])

    def test_official_title_is_not_a_missing_value(self):
        for name in ("Null", "Null+", "TURBO", "FTL+2"):
            self.assertFalse(self.engine.issues(name, True))
        self.assertIn("null_literal", self.engine.issues("打 Null 伤害", False))
        self.assertIn("id_candidate", self.engine.issues("PRIVATE_TEST_TOKEN", True))

    def test_alternatives_are_separate_from_potions(self):
        for alt in ("REROLL", "SACRIFICE"):
            r = Reward()
            r.table(T.OPTIONS)[0][O.KEY_ID] = self.vocab.entries["card_reward_alt"].index(alt)
            r.table(T.ACTIONS).insert(0, [Verb.DISCARD_POTION, 0, T.POTIONS, 0, -1, 0, 0])
            c = self.check_reward(r)
            self.assertEqual((c[alt.lower()], c["skip"], c["aligned_nonempty"]), (1, 0, 4))
            self.assertEqual(audit.summary(c)["rates"]["take_nonempty"], 1)

    def test_detect_bad_fields_once_per_row_and_hide_payload(self):
        def mutate(rows):
            rows[1].update(brief="打 None 伤害 {Damage:diff()}", fit=" ", cost=None,
                           now="PRIVATE_TEST_TOKEN 出现了 CalculatedDamage", name="wrong")
            rows[2].update(now="[gold]格挡[/gold]", future="undefined")
        c = self.check_reward(Reward(), mutate)
        for key in ("empty", "empty_cost", "empty_fit", "variable_candidate", "id_candidate",
                    "wrong_title", "no_han"):
            self.assertEqual(c[key], 1, key)
        self.assertEqual((c["null_literal"], c["markup"], c["take_nonempty"]), (2, 2, 2))
        self.assertNotIn("PRIVATE_TEST_TOKEN", json.dumps(audit.summary(c)))

    def test_reordered_duplicate_and_missing(self):
        def mutate(rows):
            rows[1]["offer_pos"] = 5
            rows[2]["action_idx"] = 1
            rows.pop()
        c = self.check_reward(Reward(), mutate)
        self.assertEqual((c["misaligned_frames"], c["duplicate_action_frames"], c["aligned"]), (1, 1, 1))
        self.assertEqual(audit.summary(c)["rates"]["aligned_nonempty"], .25)

    def test_shared_text_across_distinct_ids_and_render_error(self):
        def repeat(rows):
            for key in audit.FIELDS[1:]:
                rows[2][key] = rows[1][key]
        c = self.check_reward(Reward(), repeat)
        self.assertEqual((c["same_body_frames"], c["same_brief_frames"]), (1, 1))

        def fail(rows):
            raise ValueError("private message")
        c = self.check_reward(Reward(), fail)
        self.assertEqual((c["render_error_frames"], c["expected"], c["take"]), (1, 4, 3))
        self.assertEqual(audit.summary(c)["rates"]["take_nonempty"], 0)

    def test_complete_wire_and_late_damage(self):
        r = Reward()
        payload = r.raw(0)
        meta = dict(character="IRONCLAD", panel_index=0, reset_flags=795)
        wire = b"SPIRE-WIRE-1\n" + json.dumps(meta).encode() + b"\n"
        wire += audit.PACKET.pack(1, 0, 1, len(payload)) + payload
        r.header[H.MSG_TYPE], r.header[H.FLAGS], r.header[H.RESULT] = sc.MsgType.TERMINAL, 1, sc.Result.WIN
        r.gvals[G.KIND], r.gvals[G.TERMINAL_REASON] = Kind.TERMINAL, sc.TerminalReason.WIN
        r.rows[T.ACTIONS] = []
        payload = r.raw(1)
        wire += audit.PACKET.pack(2, 1, -1, len(payload)) + payload
        args = ("IRONCLAD", 0, self.vocab, self.engine)
        c = audit.scan(io.BytesIO(wire), *args)
        self.assertEqual((c["games"], c["rewards"], c["take_nonempty"]), (1, 1, 3))
        with self.assertRaisesRegex(audit.Rejected, "terminal"):
            audit.scan(io.BytesIO(wire + b"private"), *args)


if __name__ == "__main__":
    unittest.main()
