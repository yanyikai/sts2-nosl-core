"""Deterministic scoring checks. No game, training, or model files required."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
import compare_retrain as compare


def potion_rows():
    return [
        dict(potion_policy_group_id="group", character="IRONCLAD", seed_int=11, hp=40,
             potion_policy=arm, targets={"A": {"outcome_k": outcomes}})
        for arm, outcomes in [(2, [2, 1, 2]), (0, [1, 1, 2]), (1, [1, 3, 2])]
    ]


class RetrainComparisonTests(unittest.TestCase):
    def test_arm_order_and_common_valid_rollouts(self):
        cells = compare.paired_cells(potion_rows(), {"A": 7})
        self.assertEqual([x.item() for x in cells], [2, 0, 7, .5, 1., 2, 1, 11])

    def test_broken_pairing_fails_closed(self):
        rows = potion_rows()
        for invalid in (rows[:-1], rows + rows[:1], [dict(rows[0], seed_int=9), *rows[1:]],
                        [dict(rows[0], targets={"A": {"outcome_k": [0, 3, 3]}}), *rows[1:]]):
            with self.assertRaises(ValueError):
                compare.paired_cells(invalid, {"A": 0})

    def test_seed_clusters_keep_unequal_observation_counts(self):
        change = compare.paired_change(np.array([1., 1., -1.]), np.array([11, 11, 12]))
        self.assertEqual((3, 2), (change["n"], change["clusters"]))
        self.assertAlmostEqual(change["change"], 1 / 3)
        self.assertAlmostEqual(change["ci95"][1], 1 / 3 + 1.96 * 8 / 9)
        self.assertIsNone(compare.paired_change(np.array([0.]), np.array([11]))["ci95"])

    def test_raw_reached_only_and_direction_without_ties(self):
        data = dict(natural=[.5, .5, .5], allin=[.5, .25, .75], valid=[8, 8, 8],
                    dropped=[0, 0, 0], potion_seed=[1, 2, 3], arrival_seed=[1, 1, 2],
                    radar_seed=[1, 2, 3], death=[.5, .5, .5], surv=[8., 2., 6.],
                    hp=[10, 50, 30], low_hp=[True, False, True],
                    max_hp=[80, 80, 80], raw=[100, 0, 60], wipe=[0, 1, 0])
        for tag in compare.MODELS:
            for key, val in dict(death=data["death"], surv=data["surv"], p90=[10, 60, 10],
                                 natural=data["natural"], allin=[.7, .45, .4],
                                 hp=[80, 80, 60], wipe=[.1, .8, .2]).items():
                data[tag + "_" + key] = val
        data["old_hp"] = [70, 1, 60]
        out = compare.score({k: np.array(v) for k, v in data.items()})
        self.assertEqual(out["new"]["arrival"]["door_hp_mae_raw"], 10)
        self.assertEqual(out["new"]["arrival"]["door_hp_mae_clipped"], 0)
        self.assertEqual(out["new_minus_old"]["door_hp_mae_raw"]["change"], -5)
        delta = out["new"]["allin_minus_natural"]
        self.assertEqual((delta["direction_n"], delta["direction_accuracy"]), (2, .5))
        self.assertEqual(out["new"]["overall"]["raw_p90_ge_hp"], 1)
        json.dumps(out, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
