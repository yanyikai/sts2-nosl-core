"""Shop budget arithmetic is independent of stateless scores and live preferences."""
import base64
import gzip
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
from attribution import (_clone_mutate_seat, run_minimal_perturbation_attribution,
                         shop_price_thresholds)
from spire.proto import parse_frame
from spire.schema import (ActionCol as A, G, Kind, OptionCol as O, OptionFlag as F,
                          RelicCol as R, SeatCol as S, Table as T)
from spire.vocab import Vocab


def shop_bytes():
    with gzip.open(ROOT / "tests/phase2_sample_frames.json.gz", "rt", encoding="utf8") as stream:
        row = json.load(stream)["SHOP"]
    return base64.b64decode(row.get("raw_b64") or row["frame_b64"])


def title(name, *args, **kwargs):
    return name


class ShopContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vocab = Vocab.load(ROOT / "vocab/vocab.json")
        cls.raw = shop_bytes()

    def setUp(self):
        self.frame = parse_frame(self.raw)
        self.tables = {t: self.frame.table(t).copy() for t in T}
        self.view = NS(kind=Kind.SHOP, is_obs=True, elided=(), gvals=list(self.frame.gvals),
                       table=self.tables.__getitem__)
        self.engine = NS(card_label=title, potion_label=title, relic_label=title,
                         pick_best_default_removal=lambda state: "BASH")
        self.state = {"gold": 114}

    def prices(self, lang="zh"):
        return shop_price_thresholds(self.view, self.state, self.vocab, self.engine, lang)

    def test_visible_item_omitted_from_legal_actions_is_not_a_preference(self):
        thresholds = self.prices()
        self.assertEqual(thresholds["status"], "price_only")
        items = thresholds["thresholds"]
        self.assertEqual([x["gold_gap"] for x in items], [52, 77, 117, 138])
        self.assertEqual(items[0]["item_id"], "GOLD_AXE")
        self.assertNotIn(6, self.frame.actions[:, A.SRC_ROW])
        self.assertNotIn("action_idx", items[0])
        self.assertNotIn("flipped", thresholds)
        self.assertIn("还差 52G", thresholds["summary"])
        self.assertIn("52G short", self.prices("en")["summary"])
        self.assertIn("Price gaps only", self.prices("en")["details"])
        json.dumps(thresholds, allow_nan=False)

    def test_current_sale_price_exact_boundary_and_sold_out(self):
        opts = self.tables[T.OPTIONS]
        opts[6, O.FLAGS] |= F.ON_SALE
        opts[6, O.PRICE] = 115
        self.assertEqual(self.prices()["thresholds"][0]["gold_gap"], 1)
        opts[6, O.PRICE] = 114
        opts[6, O.FLAGS] |= F.AFFORDABLE
        self.assertEqual(self.prices()["thresholds"][0]["gold_gap"], 77)
        opts[9, O.FLAGS] |= F.LOCKED
        opts[8, O.FLAGS] = 0
        opts[7, O.PRICE] = -1
        self.assertEqual(self.prices()["status"], "none")

    def test_stale_gold_without_action_and_affordability_rebuild_is_rejected(self):
        for gold in (14, 264):
            edited = _clone_mutate_seat(self.raw, S.GOLD, gold)
            result = shop_price_thresholds(edited, {"gold": gold}, self.vocab, self.engine)
            self.assertEqual(result["status"], "unavailable")
            self.assertEqual(result["thresholds"], [])
        self.tables[T.ACTIONS][1, A.SRC_ROW] = 6
        self.assertEqual(self.prices()["status"], "unavailable")

    def test_fake_shop_a9_and_bad_references_are_suppressed(self):
        self.view.gvals[G.SHOP_FLAGS] = 1
        self.assertEqual(self.prices()["status"], "unavailable")
        self.view.gvals[G.SHOP_FLAGS] = 0
        self.view.gvals[G.ASCENSION] = 9
        self.assertEqual(self.prices()["status"], "unavailable")
        self.view.gvals[G.ASCENSION] = 10
        self.tables[T.OPTIONS][6, O.REF_ROW] = -1
        self.assertEqual(self.prices()["thresholds"][0]["gold_gap"], 77)
        self.tables[T.OPTIONS][9, O.KEY_ID] = 999999
        self.assertEqual(self.prices()["thresholds"][0]["gold_gap"], 117)

    def test_full_belt_sozu_and_no_removable_card(self):
        # Preserve real refs, but make the potion and removal unaffordable.
        self.tables[T.ACTIONS] = self.frame.actions[~np.isin(self.frame.actions[:, A.SRC_ROW], [10, 13])]
        for oi in (10, 13):
            self.tables[T.OPTIONS][oi, O.PRICE] = 116
            self.tables[T.OPTIONS][oi, O.FLAGS] = int(F.STOCKED)
        self.assertEqual([x["item_kind"] for x in self.prices()["thresholds"][:2]], ["potion", "removal"])
        self.tables[T.SEATS][0, S.POTION_SLOTS] = 0
        self.assertEqual(self.prices()["thresholds"][0]["item_kind"], "removal")
        self.tables[T.SEATS][0, S.POTION_SLOTS] = 2
        self.tables[T.RELICS][0, R.RELIC_ID] = self.vocab.id("relic", "SOZU")
        self.engine.pick_best_default_removal = lambda state: None
        self.assertEqual(self.prices()["thresholds"][0]["item_kind"], "card")

    def test_only_hp_changes_and_banned_rows_cannot_become_winners(self):
        for gold in (14, 114):
            # No cloned input may change the original amount, inventory, or action set.
            frame = _clone_mutate_seat(self.raw, S.GOLD, gold)
            logits = np.zeros(frame.n_actions)
            logits[:3] = [-1e9, 20, 10]
            def score(frames):
                self.assertIs(frames[0], frame)
                scores = np.zeros((len(frames), frame.n_actions))
                for i, candidate in enumerate(frames):
                    self.assertEqual(candidate.table(T.SEATS)[0, S.GOLD], gold)
                    for t in (T.ACTIONS, T.OPTIONS, T.RELICS, T.POTIONS, T.CARDS):
                        np.testing.assert_array_equal(candidate.table(t), frame.table(t))
                    scores[i, :3] = [999, 1 if i == 0 else -1, 0.50]
                return scores, None
            result = run_minimal_perturbation_attribution(
                bytes(frame.payload), frame, logits, [], self.vocab, NS(score_frames_batch=score))
            self.assertEqual(result["scope"], "fixed_shop_actions")
            self.assertEqual(result["top1_idx"], 1)
            self.assertEqual(result["top2_idx"], 2)
            self.assertEqual(result["base_margin"], 0.5)  # stateless baseline, not live margin 10
            self.assertEqual(result["verified_flips"], [])
            self.assertEqual(result["isolated_rank_changes"], [])
            self.assertTrue(result["top_drivers"])
            for d in result["top_drivers"]:
                self.assertTrue(d["perturbation"].startswith("hp_"))
                self.assertEqual(d["delta_margin"], -2)
                self.assertNotIn("flipped", d)
            json.dumps(result, allow_nan=False)

    def test_one_unmasked_action_has_no_comparison(self):
        logits = np.full(self.frame.n_actions, -1e9)
        logits[-1] = 0
        scorer = Mock()
        out = run_minimal_perturbation_attribution(self.raw, self.frame, logits, [], self.vocab, scorer)
        scorer.score_frames_batch.assert_not_called()
        self.assertEqual(out["top_drivers"], [])

    def test_runtime_threshold_is_immediate_without_policy_and_survives_deferred_reply(self):
        from spirelens_server import SpireLensRuntime
        rt = SpireLensRuntime(ROOT / "vocab", [ROOT / "models/RadarNet_v21_IRONCLAD.pt"], num_threads=1)
        header = {"op": "infer", "game": "shop", "id": 1, "lang": "en", "wishlist": False,
                  "attribution": False, "defer_attribution": True}
        first = rt.handle_request(header, self.raw)
        prices = first["v2"]["shop"]["price_thresholds"]
        self.assertEqual(prices["thresholds"][0]["gold_gap"], 52)
        self.assertNotIn("policy_flips", first["rationale"])
        path = os.environ.get("SPIRELENS_TEST_POLICY")
        if not path:
            return
        reply = rt.handle_request({"op": "reload_policy", "ckpt": path}, b"")
        self.assertTrue(reply["ok"])
        first = rt.handle_request(dict(header, id=2, attribution=True), self.raw)
        self.assertTrue(first["attribution_pending"])
        full = rt.handle_request({"op": "attribution", "id": 2, "game": "shop"}, b"")
        for result in (first, full):
            self.assertEqual(result["v2"]["shop"]["price_thresholds"], prices)
            self.assertNotIn("policy_flips", result["rationale"])
        self.assertEqual(full["rationale"]["model_attribution"]["scope"], "fixed_shop_actions")


if __name__ == "__main__":
    unittest.main()
