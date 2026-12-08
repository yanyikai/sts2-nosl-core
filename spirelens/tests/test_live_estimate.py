"""Check the portable model against public A10 fixture and remote aggregate results."""
import base64
import gzip
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import live_estimate as live
from spire.proto import parse_frame
from spire.vocab import Vocab


class LiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vocab = Vocab.load(ROOT / "vocab/vocab.json")
        with gzip.open(ROOT / "tests/phase2_sample_frames.json.gz", "rt", encoding="utf8") as f:
            obs = json.load(f)["COMBAT"]
        cls.frame = parse_frame(base64.b64decode(obs.get("raw_b64") or obs["frame_b64"]))
        cls.s = live.combat_features(cls.frame, cls.vocab)

    def test_public_frame(self):
        got = live.current_estimate(self.frame, self.vocab)
        self.assertEqual(got["scope"], "historical_policy")
        self.assertEqual(got["support"], 1765)
        self.assertAlmostEqual(got["net_loss"], 2.3, places=2)
        self.assertAlmostEqual(got["survival_hp"] * (1 - got["death"]),
                               self.s["hp"] - got["net_loss"], delta=.011)
        self.assertIsNone(got["fewer_potions_if_alive"])
        # Conditional quantile and unconditional mean need not be ordered.
        self.assertIn("loss_q90", got)
        self.assertIsNotNone(got["loss_q90"])
        self.assertEqual(got["loss_q90_scope"], "if_alive")
        self.assertLessEqual(got["loss_q90"], self.s["hp"] - 1)
        # With potions present, schema v2 expected_pots_spent must be bounded in [0, potions]
        b = live.load_bundle()
        self.assertEqual(b["schema"], 2)
        ep, q90 = live.evaluate_extras(b, dict(self.s, potions=2))
        self.assertIsNotNone(ep)
        self.assertGreaterEqual(ep, 0.0)
        self.assertLessEqual(ep, 2.0)
        self.assertIsNotNone(q90)

    def test_no_numeric_fallback(self):
        for change, reason in [({"lineup": "unknown"}, "unseen"), ({"enemy_hp": None}, "hidden_hp"),
                               ({"character": "unsupported"}, "rare")]:
            with patch.object(live, "combat_features", return_value={**self.s, **change}):
                got = live.current_estimate(self.frame, self.vocab)
                self.assertEqual(got["reason"], reason)
                self.assertNotIn("death", got)
        with patch.object(live, "load_bundle", return_value=None):
            self.assertEqual(live.current_estimate(self.frame, self.vocab), {"reason": "version"})

    def test_healing_and_bounds(self):
        s = dict(self.s, hp=25, max_hp=50, potions=1)
        with patch.object(live, "margin", side_effect=[-1000, -50, 0]):
            p, loss, spent = live.evaluate(live.load_bundle(), s)
        self.assertLess(p, .001)
        self.assertAlmostEqual(loss, -25)
        self.assertEqual(spent, .5)

    def test_conditional_bounds_and_net_belt_decrease(self):
        b = live.load_bundle()
        with self.assertRaises(ValueError):
            live.vector(dict(self.s, hp=0), b["columns"])
        for hp, raw, expected in ((1, 20, 0), (8, 8, 7), (30, -2, -2)):
            with patch.object(live, "margin", side_effect=[.432, raw]):
                count, q = live.evaluate_extras(b, dict(self.s, hp=hp, potions=1), .0718)
            self.assertEqual((count, q), (.0718, expected))
        for raw, expected in ((.1, .25), (.4, .4), (1.7, .5)):
            with patch.object(live, "margin", side_effect=[raw, 0]):
                count, _ = live.evaluate_extras(b, dict(self.s, potions=2), .25)
            self.assertEqual(count, expected)
        with patch.object(live, "combat_features", return_value=dict(self.s, potions=1)):
            out = live.current_estimate(self.frame, self.vocab)
        self.assertEqual(out["expected_pots_spent"], out["fewer_potions_if_alive"])
        self.assertEqual(out["potion_target"], "net_decrease_at_reward")

    def test_serving_holdout_counts(self):
        served = json.loads((ROOT / "tests/live_serving_eval.json").read_text("utf8"))
        frozen = json.loads((ROOT / "tests/live_eval.json").read_text("utf8"))
        self.assertEqual(served["sha256"], frozen["sha256"])
        self.assertEqual(served["input_sha256"], frozen["input_sha256"])
        for name, counts in served["holdout"].items():
            base = frozen["holdout"][name]["all"]
            self.assertEqual((counts["sampled"], counts["shown"]), (base["total"], base["covered"]))
            self.assertEqual(counts["survivors"], base["loss_q90_n"])
            self.assertAlmostEqual(counts["covered"] / counts["survivors"], base["loss_q90_coverage"], places=5)
            self.assertLess(counts["belt_mae"], base["spent_count_const_mae"])

    def test_independent_report(self):
        report = json.loads((ROOT / "tests/live_eval.json").read_text("utf8"))
        self.assertEqual(report["schema"], 2)
        self.assertEqual(hashlib.sha256(live.MODEL.read_bytes()).hexdigest(), report["sha256"])
        self.assertLess(max(report["parity"]), .002)
        self.assertLess(max(report["parity_v2"]), .002)
        for phase in ["opening", "ongoing"]:
            a = report["holdout"][phase]["all"]
            self.assertLess(a["brier"], a["constant_brier"])
            self.assertLess(a["mae"], a["unchanged_mae"])
            self.assertLess(a["covered"], a["total"])
            self.assertLess(a["spent_count_mae"], a["spent_count_const_mae"])
            self.assertLess(a["loss_q90_pinball"], a["loss_q90_const_pinball"])
            self.assertGreaterEqual(a["loss_q90_coverage"], 0.85)
            self.assertLessEqual(a["loss_q90_coverage"], 0.95)

    def test_non_combat_screen_with_in_combat_flag_omits_combat_payload(self):
        ckpt = ROOT / "models/RadarNet_v21_IRONCLAD.pt"
        if not ckpt.is_file():
            self.skipTest("RadarNet_v21_IRONCLAD.pt not installed")
        import numpy as np
        import frame_mutator as fm
        import spirelens_server as srv
        from spire.schema import G, Kind, Table

        rt = srv.SpireLensRuntime(ROOT / "vocab", [ckpt], device="cpu", num_threads=2)
        with gzip.open(ROOT / "tests/phase2_sample_frames.json.gz", "rt", encoding="utf8") as f:
            obs = json.load(f)["COMBAT"]
        raw_combat = base64.b64decode(obs.get("raw_b64") or obs["frame_b64"])
        res_combat = rt._handle_infer(
            {"op": "infer", "id": 1, "game": "t_combat", "wishlist": False, "attribution": False},
            raw_combat,
        )
        self.assertEqual(res_combat["screen_kind"], "COMBAT")
        self.assertIsNotNone(res_combat["combat"])

        # Simulate mid-combat CARD_SELECT where G.IN_COMBAT is still 1.
        gvals = np.array(self.frame.gvals, dtype="<i4")
        gvals[G.KIND] = int(Kind.CARD_SELECT)
        self.assertNotEqual(int(gvals[G.IN_COMBAT]), 0)
        tables = [self.frame.table(t).copy() for t in range(len(Table))]
        raw_select = fm._pack_frame(self.frame, gvals, tables)
        res_select = rt._handle_infer(
            {"op": "infer", "id": 2, "game": "t_combat", "wishlist": False, "attribution": False},
            raw_select,
        )
        self.assertEqual(res_select["screen_kind"], "CARD_SELECT")
        self.assertIsNone(res_select["combat"])


if __name__ == "__main__":
    unittest.main()
