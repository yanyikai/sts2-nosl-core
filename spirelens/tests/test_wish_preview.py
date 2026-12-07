"""A10 reward previews: public pool, conditional additions and independent action identity."""
import base64
import copy
import gzip
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

from wish_preview import build_wish_preview
from spirelens_server import SpireLensRuntime, extract_public_state, parse_frame, resolve_analysis_state


def fight(eid, death, **flags):
    return dict(encounter_id=eid, display_name=eid, p_death=death, **flags)


def pair(before, after, hp=0):
    return dict(p_death_before=before, p_death_after=after, exp_rem_hp_before=30, exp_rem_hp_after=30+hp)


class FakeEngine:
    char_pools = {"IRONCLAD": ["A", "B", "C", "D", "E", "F", "LOCKED"]}

    def __init__(self):
        self.calls = []

    def card_label(self, cid, up, lang):
        return lang + "-" + cid

    def evaluate_counterfactuals(self, base, cands, lang):
        self.calls.append((copy.deepcopy(base), copy.deepcopy(cands)))
        picked = any(c[:3] == ["A", 2, "GLOW"] for c in base["deck"])
        # The best continuation reverses. C trades more deaths for more HP and
        # D is sub-threshold. E is helpful via HP even with flat mortality.
        order = {"A": .22 if picked else .10, "B": .10 if picked else .22, "C": .31,
                 "D": .299, "E": .30, "F": .28}
        return [dict(card_id=c["card_id"], per_encounter_after={
            "ELITE": pair(.30, order[c["card_id"]], 12 if c["card_id"] == "C" else 1 if c["card_id"] == "E" else 0),
            "HALL": pair(.2, .2, 1.3 if c["card_id"] == "E" else 0),
        }) for c in reversed(cands)]


class WishTests(unittest.TestCase):
    def setUp(self):
        self.engine = FakeEngine()
        self.state = dict(character="IRONCLAD", ascension=10, deck=[["START", 0, "", 5]],
                          relics=[["DINGY_RUG", 0]], last_elite_encounter="LAST")
        self.pool = dict(character="IRONCLAD", cards=["A", "B", "C", "D", "E", "F", "A", "OFF_CLASS"])
        self.radar = dict(elites=[fight("ELITE", .5), fight("LAST", .9), fight("EXCLUDED", .9, is_last_elite=True)],
                          hard_normals=[fight("HALL", .2)], bosses=[fight("KNOWN", .99, is_visible_boss=True),
                                                                   fight("HIDDEN", .99, is_visible_boss=False)])
        self.choices = [dict(kind="take", action_idx=i, offer_pos=p, card_id="A", upgrade=2,
                             enchantment="GLOW", name="Alpha+", cf_key="pick_A_2_e_GLOW")
                        for p, i in enumerate((4, 8))]
        self.choices += [dict(kind=k, action_idx=i, name=k) for i, k in enumerate(("skip", "reroll", "sacrifice"))]
        self.edits = [dict(edit_kind="add_card", card_id="A", upgrade=2, enchantment="GLOW",
                           action_idx=4, key="pick_A_2_e_GLOW",
                           per_encounter_after={"ELITE": pair(.5, .3), "HALL": pair(.2, .4),
                                                "HIDDEN": pair(.99, 0), "KNOWN": pair(.99, .97)})]

    def preview(self, lang="en"):
        return build_wish_preview(self.state, self.radar, self.choices, self.edits, self.engine, self.pool, lang)

    def test_rebases_and_does_not_mutate_live_deck_or_wishes(self):
        inputs = [self.state, self.radar, self.choices, self.edits, self.pool]
        saved = copy.deepcopy(inputs)
        out = self.preview()
        self.assertEqual(inputs, saved)
        self.assertEqual(out["pool_size"], 6)
        self.assertIn("Extra relic", out["pool_note"])
        self.assertEqual(len(self.engine.calls), 2)  # Original and skip share; both identical copies share.
        post, scans = self.engine.calls[1]
        self.assertIn(["A", 2, "GLOW", 1], post["deck"])
        self.assertEqual([r["card_id"] for r in scans], list("ABCDEF"))
        self.assertIn(["A", 2, "GLOW", 1], scans[0]["state"]["deck"])
        self.assertIn(["A", 0, "", 1], scans[0]["state"]["deck"])
        original, pick, duplicate, skip, reroll, sacrifice = out["branches"]
        self.assertEqual([b["action_idx"] for b in out["branches"]], [-1, 4, 8, 0, 1, 2])
        self.assertEqual(original["needs"], skip["needs"])
        self.assertEqual(pick["needs"], duplicate["needs"])
        self.assertEqual(duplicate["offer_pos"], 1)
        self.assertEqual(reroll["needs"], [])
        self.assertEqual(sacrifice["needs"], [])
        self.assertNotEqual(reroll["summary"], sacrifice["summary"])
        self.assertIn("Higher risk", pick["summary"])
        self.assertEqual([r["encounter_id"] for r in pick["needs"]], ["HALL", "ELITE", "KNOWN"])
        self.assertEqual(original["needs"][0]["followups"][0]["card_id"], "A")
        after = pick["needs"][1]["followups"]
        self.assertEqual([r["card_id"] for r in after], ["B", "A", "F"])
        self.assertTrue(after[1]["another_copy"])
        self.assertEqual(pick["needs"][0]["followups"][0]["card_id"], "E")
        self.assertEqual(pick["needs"][0]["followups"][0]["delta_exp_rem_hp"], 1.3)
        self.assertNotIn("HIDDEN", json.dumps(out, allow_nan=False))

    def test_unconfirmed_unlocks_keep_only_measured_comparisons(self):
        for bad in (None, {}, [], {"character": "SILENT", "cards": ["A"]},
                    {"character": "IRONCLAD", "cards": ["OFF_CLASS"]},
                    {"character": "IRONCLAD", "cards": ["A", {}]}):
            with self.subTest(snapshot=bad):
                self.pool = bad
                out = self.preview("zh")
                self.assertEqual(out["pool_size"], 0)
                self.assertIn("仅比较对局", out["pool_note"])
                self.assertEqual(out["branches"][1]["needs"][0]["p_death_after"], .4)
                self.assertTrue(all(not n["followups"] for b in out["branches"] for n in b["needs"]))
                self.assertFalse(self.engine.calls)

    def test_forced_pick_and_new_pool_on_same_state(self):
        self.choices = [self.choices[0]]
        self.state["relics"] = [["PRISMATIC_GEM", -1], ["MOLTEN_EGG", -1]]
        self.pool["cards"] = ["A"]
        a = self.preview()
        self.pool["cards"] = ["B"]
        b = self.preview()
        self.assertIn("Extra relic", a["pool_note"])
        self.assertIn("Relic changes", b["pool_note"])
        for result, cid in ((a, "A"), (b, "B")):
            self.assertEqual([r["kind"] for r in result["branches"]], ["original", "take"])
            self.assertEqual(result["branches"][0]["needs"][0]["followups"][0]["card_id"], cid)

    def test_missing_or_uncalibrated_estimates_are_not_zero(self):
        self.choices[0]["enchantment"] = "OTHER"
        self.edits[0]["per_encounter_after"]["HALL"]["p_death_after"] = float("nan")
        out = self.preview()
        self.assertFalse(out["branches"][1]["needs"])
        self.assertEqual([n["encounter_id"] for n in out["branches"][2]["needs"]], ["ELITE", "KNOWN"])
        json.dumps(out, allow_nan=False)
        self.edits[0]["model_level_capped"] = True
        self.assertFalse(self.preview()["branches"][2]["needs"])
        self.radar["character_calibrated"] = False
        self.assertFalse(any(b["needs"] for b in self.preview()["branches"]))

    def test_optional_scan_failure_preserves_comparison(self):
        def broken(*args, **kwargs):
            raise RuntimeError("boom")
        self.engine.evaluate_counterfactuals = broken
        with self.assertLogs("wish_preview", "WARNING"):
            out = self.preview()
        self.assertIn("unavailable", out["branches"][1]["summary"])
        self.assertEqual(out["branches"][1]["needs"][0]["delta_p_death"], .2)

    def test_real_reward_and_restricted_pool(self):
        rt = SpireLensRuntime(ROOT / "vocab", [ROOT / "models/RadarNet_v21_IRONCLAD.pt"])
        with gzip.open(ROOT / "tests/phase2_sample_frames.json.gz", "rt", encoding="utf-8") as stream:
            sample = json.load(stream)["CARD_REWARD"]
        raw = base64.b64decode(sample.get("raw_b64") or sample["frame_b64"])
        state = resolve_analysis_state(extract_public_state(parse_frame(raw), rt.vocab, None)[0])
        self.assertEqual(state["ascension"], 10)
        header = dict(op="infer", id=1, game="wish-test", lang="zh", wishlist=True, attribution=False)
        reply = rt.handle_request(header, raw)
        self.assertTrue(reply["ok"])
        r = reply["rationale"]
        self.assertEqual(r["wish_preview"]["pool_size"], 0)
        self.assertTrue(r["wish_preview"]["branches"][1]["needs"])
        pool = dict(character="IRONCLAD", cards=["PRIMAL_FORCE", "MANGLE", "UPPERCUT"])
        with_pool = rt.handle_request(dict(header, id=2, wish_pool=pool), raw)
        self.assertTrue(with_pool["ok"])
        out = with_pool["rationale"]["wish_preview"]
        self.assertEqual(reply["wishlist"]["top_add"], with_pool["wishlist"]["top_add"])
        self.assertEqual(r["choices"], with_pool["rationale"]["choices"])
        without = rt.handle_request(dict(header, id=3, wishlist=False, wish_pool=pool), raw)
        self.assertNotIn("wish_preview", without["rationale"])
        self.assertEqual(out["pool_size"], 3)
        self.assertEqual([b["action_idx"] for b in out["branches"]], [-1, 1, 2, 3, 0])
        self.assertEqual(out["branches"][0]["needs"], out["branches"][4]["needs"])
        def colony(b):
            return next(n for n in b["needs"] if n["encounter_id"] == "SKULKING_COLONY_ELITE")
        current, cinder = (colony(out["branches"][i]) for i in (0, 2))
        self.assertGreater(current["p_death_after"], cinder["p_death_after"])
        self.assertTrue(current["followups"] and cinder["followups"])
        self.assertIn(current["followups"][0]["card_id"], pool["cards"])
        self.assertIn(cinder["followups"][0]["card_id"], pool["cards"])
        self.assertTrue(all(fo["card_id"] in pool["cards"] for branch in out["branches"]
                            for row in branch["needs"] for fo in row["followups"]))


if __name__ == "__main__":
    unittest.main()
