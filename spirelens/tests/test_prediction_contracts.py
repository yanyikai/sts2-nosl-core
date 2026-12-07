"""A10 public OBS fixtures and synthetic HP/belt variants. No policy or network needed."""
import base64
import gzip
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

from attribution import _clone_mutate_seat
from frame_extractor import SeatCol
from radar_engine import _attach_potion_comparison, composite_risk, prediction_frame
from spirelens_server import SpireLensRuntime, extract_public_state, parse_frame, resolve_analysis_state
from v2_analytics import evaluate_map_routes, evaluate_potion_plans


class PredictionContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rt = SpireLensRuntime(ROOT / "vocab", [ROOT / "models/RadarNet_v21_IRONCLAD.pt"])
        cls.eng = cls.rt.radar
        with gzip.open(ROOT / "tests/phase2_sample_frames.json.gz", "rt", encoding="utf-8") as f:
            cls.frames = {k: base64.b64decode(v.get("raw_b64") or v["frame_b64"])
                          for k, v in json.load(f).items()}

    def setUp(self):
        self.rt.handle_request(dict(op="reset", game="probe"), b"")

    def read(self, name):
        frame = parse_frame(self.frames[name])
        state = resolve_analysis_state(extract_public_state(frame, self.rt.vocab, None)[0])
        self.assertEqual(state["ascension"], 10)
        return frame, state

    def infer(self, raw, wishlist=True, lang="zh"):
        res = self.rt.handle_request(dict(op="infer", id=1, game="probe", wishlist=wishlist,
                                          attribution=False, lang=lang), raw)
        self.assertTrue(res["ok"], res.get("error"))
        json.dumps(res, allow_nan=False)
        return res

    def test_grid_anchors_raw_and_physical_bounds(self):
        state = dict(self.read("MAP")[1], hp=13)
        anchors = [13, 48, 64, 80]
        grid = [1, 5, 13, 13, 37, 48, 57, 64, 75, 80]
        base = self.eng.predict_hp_sweep(state, anchors)
        extended = self.eng.predict_hp_sweep(state, grid)
        for head in base:
            np.testing.assert_array_equal(extended[head][[2, 5, 7, 9]], base[head])
            np.testing.assert_array_equal(extended[head][2], extended[head][3])
        self.assertTrue(np.all(np.diff(extended["p_death"], axis=0) <= 1e-7))
        rem = extended["exp_rem_hp_frac"]
        self.assertTrue(np.all(np.diff(rem, axis=0) >= -1e-7))
        self.assertTrue(np.all((0 <= rem) & (rem <= np.array(grid)[:, None] / 80 + 1e-7)))
        raw = self.eng.predict_states([dict(state, hp=h) for h in anchors])
        for head in raw:
            np.testing.assert_array_equal(base.raw[head], raw[head])
        raw["exp_rem_hp_frac"][:] = 2
        cal = self.eng._calibrate_per_row_hp_preds(raw, [1, 3, 9, 30], [80, 90, 60, 60])
        np.testing.assert_allclose(cal["exp_rem_hp_frac"][:, 0], [1/80, 3/90, 9/60, .5])
        self.assertTrue(np.all(raw["exp_rem_hp_frac"] == 2))

    def test_route_arrival_reuse_requires_raw(self):
        frame, state = self.read("MAP")
        state["hp"] = 1
        radar = self.eng.evaluate_radar(state, return_sweep=True)
        sweep = radar.pop("_hp_sweep")
        pp = evaluate_potion_plans(state, radar, self.eng)
        def routes(base):
            result = evaluate_map_routes(frame, state, radar, pp, None, self.rt.vocab, self.eng,
                                         precomputed_base_sweep=base)
            return [(b["expected_boss_door_hp"], b["route_wipe_prob"]) for b in result["branches"]]
        baseline = routes(None)
        self.assertEqual(len(baseline), 4)
        self.assertEqual(routes(sweep), baseline)
        self.assertEqual(routes(dict(sweep)), baseline)

    def test_route_only_displays_revealed_single_boss(self):
        frame, state = self.read("MAP")
        radar = self.eng.evaluate_radar(state)
        pp = evaluate_potion_plans(state, radar, self.eng)
        for visible in (False, True):
            with patch.dict(radar["primary_boss"], is_visible_boss=visible, display_name="TestBoss"):
                for lang in ("zh", "en"):
                    data = evaluate_map_routes(frame, state, radar, pp, None, self.rt.vocab, self.eng, lang=lang)
                    self.assertTrue(data["branches"])
                    self.assertEqual(data["one_rest_value"]["heal_boss_pass_delta"] is not None, visible)
                    self.assertTrue(all((b["boss_pass_at_door_hp"] is not None) == visible for b in data["branches"]))
                    self.assertEqual("TestBoss" in " ".join(data["comparison_bullets"]), visible)

    def test_belt_slots_and_single_point_calibration(self):
        state = dict(self.read("REST")[1], hp=5)
        radar = self.eng.evaluate_radar(state, return_sweep=True)
        sweep, empty = radar.pop("_hp_sweep"), radar.pop("_nopot_preds")
        baseline = evaluate_potion_plans(state, radar, self.eng)
        reused = evaluate_potion_plans(state, radar, self.eng, precomputed_base_sweep=sweep,
                                       precomputed_nopot_preds=empty)
        self.assertEqual(baseline["plans"], reused["plans"])
        for a, b in [("BLOCK_POTION", "FIRE_POTION"), ("FIRE_POTION", "BLOCK_POTION")]:
            belt = dict(state, potion_slots=3, potions=sorted([a, b]), potion_belt=[[0, a], [2, b]])
            plans = evaluate_potion_plans(belt, radar, self.eng)["plans"]
            self.assertEqual([p["key"] for p in plans], ["none", f"p1_{a}", f"p3_{b}", "all"])

    def test_map_repeat_preserves_local_threat_and_door(self):
        for hp in (13, 30, 1, 64, 80):
            raw = bytes(_clone_mutate_seat(self.frames["MAP"], SeatCol.HP, hp).payload)
            a, b = [self.infer(raw)["rationale"]["counterfactuals"] for _ in range(2)]
            self.assertEqual(a, b)
            self.assertEqual(len(a), 4)
            for cf in a:
                e = cf["top_elite_after"]
                self.assertAlmostEqual(e["risk_after"], composite_risk(e["p_death_after"],
                                       e["surv_mean_hp_after"]), delta=.11)
                self.assertEqual(cf["risk_breakdown"]["delta_elite_risk"], 0)
                self.assertIn("mean_pass_80_after", cf["act3_endgame_after"])

    def test_wishlist_invalidates_and_bounds_gain(self):
        def outs(enabled):
            return self.infer(self.frames["MAP"], enabled)["v2"]["outs_5d"]["live_outs"]["count"]
        self.assertEqual(outs(False), 0)
        enabled = outs(True)
        self.assertGreater(enabled, 0)
        self.rt.handle_request(dict(op="reset", game="probe"), b"")
        self.assertEqual(outs(True), enabled)
        _, state = self.read("SHOP")
        old = self.eng.compute_wishlist(state)
        state["gold"] = 0
        new = self.eng.compute_wishlist(state)
        self.assertFalse(new["cached"])
        self.assertNotEqual(old["base_weighted_risk"], new["base_weighted_risk"])
        self.assertEqual(len(self.eng.compute_wishlist(state, top_k=1)["top_add"]), 1)
        for change in (dict(relics=[["HAPPY_FLOWER", 1]]), dict(relics=[["HAPPY_FLOWER", 2]]),
                       dict(deck=[["DINGY_DAGGER", 2, "VIGOROUS", 1]]),
                       dict(deck=[["DINGY_DAGGER", 2, "", 1]])):
            state.update(change)
            self.assertFalse(self.eng.compute_wishlist(state, top_k=1)["cached"])
        self.assertFalse(self.eng.compute_wishlist(state, top_k=1, lang="en")["cached"])
        self.assertTrue(self.eng.compute_wishlist(state, top_k=1, lang="en")["cached"])
        low = self.eng.compute_wishlist(dict(self.read("REST")[1], hp=1))
        self.assertTrue(all(abs(c["delta_exp_rem_hp"]) <= 1 for c in low["top_add"]))
        self.assertNotIn("SECRET_TECHNIQUE", self.eng.strictly_dominant_upgrades)

    def test_request_memo_is_local_and_copy_safe(self):
        _, state = self.read("REST")
        with patch.object(self.eng, "_forward_states", wraps=self.eng._forward_states) as f:
            with prediction_frame():
                raw = self.eng.predict_states([state, state])
                raw["p_death"][:] = -1
                self.assertTrue(np.all(self.eng.predict_states([state])["p_death"] >= 0))
                self.assertEqual(f.call_count, 1)
            with prediction_frame():
                self.eng.predict_states([state])
            self.assertEqual(f.call_count, 2)

    def test_radar_player_summary_next_fire_and_act3_double_boss(self):
        frame, state = self.read("MAP")
        st_pot = dict(state, potions=["BLOCK_POTION", "FIRE_POTION"], potion_belt=[[0, "BLOCK_POTION"], [1, "FIRE_POTION"]])
        radar = self.eng.evaluate_radar(st_pot, return_sweep=True)
        ps = radar["player_summary"]
        self.assertTrue(ps["has_potions"])
        self.assertEqual(ps["potion_count"], 2)
        self.assertTrue(ps["reference_scope"])
        for row in radar["elites"] + radar["bosses"] + radar["hard_normals"]:
            self.assertIn("nopot_p_death", row)
            self.assertIn("nopot_surv_mean_hp", row)
            self.assertAlmostEqual(row["potion_save_death"], row["nopot_p_death"] - row["p_death"])
            self.assertAlmostEqual(row["potion_save_hp"], row["nopot_surv_mean_hp"] - row["surv_mean_hp"])

        pp = evaluate_potion_plans(st_pot, radar, self.eng)
        routes = evaluate_map_routes(frame, st_pot, radar, pp, None, self.rt.vocab, self.eng)
        for br in routes["branches"]:
            self.assertIn("next_fire", br)
            self.assertIn("door_hp_no_rest", br)
            self.assertIn("door_hp_one_rest", br)
            self.assertIn("policy_conditioned_door_hp", br)
            self.assertGreaterEqual(br["door_hp_one_rest"], br["door_hp_no_rest"])
            if br["next_fire"]["has_rest"]:
                self.assertGreaterEqual(br["next_fire"]["hp"], 1.0)
                self.assertLessEqual(br["next_fire"]["hp"], st_pot["max_hp"])

        # Act 3 Glory double-Boss joint survival must be <= single Boss pass
        st_a3 = dict(st_pot, act_name="GLORY", act_index=2, act_floor=5, visible_boss="AEONGLASS_BOSS", second_boss_encounter="QUEEN_BOSS")
        rad_a3 = self.eng.evaluate_radar(st_a3, return_sweep=True)
        pp_a3 = evaluate_potion_plans(st_a3, rad_a3, self.eng)
        routes_a3 = evaluate_map_routes(frame, st_a3, rad_a3, pp_a3, None, self.rt.vocab, self.eng)
        for br in routes_a3["branches"]:
            self.assertIsNotNone(br["double_boss_pass_at_door_hp"])
            self.assertLessEqual(br["double_boss_pass_at_door_hp"], br["boss_pass_at_door_hp"] + 1e-6)
            self.assertEqual(br["double_boss_detail"]["boss1_id"], "AEONGLASS_BOSS")
            self.assertEqual(br["double_boss_detail"]["boss2_candidates"], ["QUEEN_BOSS"])

        # Forward-compatible live_combat schema v2 evaluation check
        import live_estimate as le
        fake_v2 = {
            "schema": 2,
            "columns": {"character": ["IRONCLAD"], "room": ["Boss"], "lineup": ["1/Boss/VANTOM"], "hand_ids": []},
            "spent_count": {"offset": 0.85, "trees": []},
            "loss_q90": {"offset": 24.5, "trees": []},
        }
        s = {k: 1 for k in le.NUMERIC}
        s.update(hp=60, max_hp=80, potions=2, unblocked=10, enemy_hp=100, enemy_max_hp=100,
                 character="IRONCLAD", room="Boss", lineup="1/Boss/VANTOM", hand_ids=[])
        ep, q90 = le.evaluate_extras(fake_v2, s)
        self.assertAlmostEqual(ep, 0.85, places=4)
        self.assertAlmostEqual(q90, 24.5, places=4)

    def test_inverted_potion_arms_stay_intact(self):
        def arm(p, hp, pots):
            return {k: np.array([[v]]) for k, v in zip(("p_death","surv_mean_hp","mean_pots"), (p,hp,pots))}
        row = dict(p_death=.1, surv_mean_hp=12., mean_pots=1.)
        _attach_potion_comparison(row, 0, arm(.04, 9., 0.), arm(.3, 17., .75))
        self.assertEqual([row[k] for k in ("allin_p_death", "allin_surv_mean_hp", "allin_mean_pots",
                          "allin_save_death", "allin_save_hp", "potion_save_death", "potion_save_hp")],
                         [.3, 17., .75, -.2, -5., -.06, -3.])
        _attach_potion_comparison(row, 0, None, arm(.02, 8., 1.5))
        self.assertEqual((row["potion_save_hp"],row["allin_save_death"],row["allin_save_hp"]), (0.,.08,4.))

    def test_v22_three_way_potion_policy_and_split_invariance(self):
        """Verify all 6 audited RadarNet v2.2 checkpoints expose 3-way potion contrast and exact <1e-4 split invariance."""
        from radar_engine import IndependentRadarEngine

        _, base_state = self.read("MAP")
        st_pot = dict(base_state, hp=45, max_hp=80, potions=["FIRE_POTION", "BLOCK_POTION"],
                      potion_belt=[[0, "FIRE_POTION"], [1, "BLOCK_POTION"]])
        radar = self.eng.evaluate_radar(st_pot)
        self.assertTrue(self.eng.has_potion_policy)
        self.assertTrue(radar["player_summary"]["has_allin_policy"])
        for row in radar["elites"] + radar["bosses"] + radar["hard_normals"]:
            self.assertIn("allin_p_death", row)
            self.assertIn("allin_surv_mean_hp", row)
            self.assertIn("allin_mean_pots", row)
            self.assertAlmostEqual(row["allin_save_death"], row["p_death"] - row["allin_p_death"])
            self.assertAlmostEqual(row["allin_save_hp"], row["surv_mean_hp"] - row["allin_surv_mean_hp"])

        # Verify all 6 characters' v2.2 checkpoints have n_potion_policies==3 and exact FP32 split invariance < 1e-4
        for ch in ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL"):
            eng_c = IndependentRadarEngine(
                [ROOT / f"models/RadarNet_v21_{ch}.pt"],
                ROOT / "vocab/vocab.json",
                ROOT / "vocab/catalog.json",
            )
            self.assertTrue(eng_c.has_potion_policy, ch)
            st_merged = dict(st_pot, character=ch, deck=[["STRIKE_IRONCLAD", 0, "", 4], ["DEFEND_IRONCLAD", 0, "", 4]])
            st_split = dict(st_pot, character=ch, deck=[["STRIKE_IRONCLAD", 0, "", 3], ["STRIKE_IRONCLAD", 0, "", 1], ["DEFEND_IRONCLAD", 0, "", 4]])
            # Compare every displayed contrast to a separate arm prediction, including inversions.
            results = eng_c.evaluate_radar(st_merged, include_endgame_pot_scan=False)
            ai = eng_c.predict_hp_sweep(dict(st_merged, potion_policy=2), [45])
            empty = eng_c.predict_hp_sweep(dict(st_merged, potions=[], potion_belt=[]), [45])
            rows = results["elites"] + results["bosses"] + results["hard_normals"]
            self.assertTrue(rows, ch)
            for row in rows:
                idx = eng_c.enc_to_idx[row["encounter_id"]]
                for key, digits in (("p_death", 4), ("surv_mean_hp", 1), ("mean_pots", 2)):
                    self.assertEqual(row["allin_" + key], round(float(ai[key][0, idx]), digits), ch)
                    if key != "mean_pots":
                        self.assertEqual(row["nopot_" + key], round(float(empty[key][0, idx]), digits), ch)
            p_m = eng_c.predict_states([st_merged])
            p_s = eng_c.predict_states([st_split])
            r_m = p_m["p_death"][0] * 100.0 + (1.0 - p_m["p_death"][0]) * p_m["surv_mean_hp"][0]
            r_s = p_s["p_death"][0] * 100.0 + (1.0 - p_s["p_death"][0]) * p_s["surv_mean_hp"][0]
            self.assertLess(float(np.max(np.abs(r_m - r_s))), 1e-4, f"{ch} split diff too large")


if __name__ == "__main__":
    unittest.main()
