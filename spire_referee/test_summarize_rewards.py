"""Synthetic unit checks of paired counts, signs, and exclusion of duplicates."""
import copy
from hashlib import sha256
import json
import unittest

if __package__:
    from .summarize_rewards import summarize
else:
    from summarize_rewards import summarize


def example(i, skip=False):
    meta = {"panel": "full", "policy_sha256": "model",
            "arm_rows": {"policy": 0, "short": 1, "skip": 0 if skip else 2},
            "reward_actions": [{"kind": "skip" if skip else "pick"}, {"kind": "pick"}, {"kind": "skip"}]}
    case = dict(case_id=str(i), case_num=i+250000, reset_int=i, meta=meta,
                character="IRONCLAD", ascension=10, category="CARD_REWARD")
    opts = [{"action_idx": k, "summary": {"n": 4, "wins": w}}
            for k, w in enumerate([3, 2] if skip else [3, 2, 4])]
    settings = {"sampling": [1, 4, 4, .65, 2], "weights_sha256": "model"}
    contract = "paired-world-v3.2"
    digest = sha256(json.dumps([contract, case, settings], sort_keys=True).encode()).hexdigest()
    result = dict(case_id=str(i), settings=settings, contract=contract, case_digest=digest, options=opts,
                  primary_comparison=dict(selection="explicit", a_idx=0, b_idx=1, n_pairs=4,
                                          table_2x2=dict(both_win=1, a_only=2, b_only=1, both_loss=0)),
                  world_audit={"screen": dict(excluded_worlds=0),
                               "confirm": dict(valid=4, excluded_worlds=0, attempted=4)})
    return case, result


class SummaryTests(unittest.TestCase):
    def test_cases_are_not_worlds_and_skip_is_not_two_arms(self):
        c, r = zip(*(example(i, i % 2) for i in range(6)))
        out = summarize(c, r[::-1])
        self.assertEqual(out["counts"]["worlds"], 24)
        self.assertEqual(out["policy_vs_short"]["positive"], 6)
        self.assertEqual(out["policy_vs_short"]["sign_p"], .03125)
        self.assertEqual(out["policy_pick_vs_skip"]["negative"], 3)
        self.assertEqual(out["short_vs_skip"]["negative"], 6)
        self.assertNotIn("reset_int", json.dumps(out))

    def test_denominator_and_identity_guards(self):
        c, r = example(0)
        with self.assertRaises(ValueError):
            summarize([c, c], [r, r])
        for field, bad in (("a_idx", 1), ("n_pairs", 5), ("selection", "post_hoc")):
            wrong = copy.deepcopy(r)
            wrong["primary_comparison"][field] = bad
            with self.assertRaises(ValueError):
                summarize([c], [wrong])
        r["options"][0]["summary"]["wins"] = 1
        with self.assertRaises(ValueError):
            summarize([c], [r])


if __name__ == "__main__":
    unittest.main()
