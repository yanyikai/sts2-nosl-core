"""Regression cases for delayed options, independent of winner sorting and rollout counts."""
import json
import unittest
from pathlib import Path

if __package__:
    from .build_causal_priors import delayed_branch
else:
    from build_causal_priors import delayed_branch


class DelayedPriorsTest(unittest.TestCase):
    def test_zero_payoff_tie_does_not_select_winner(self):
        options = [{"label": f"Event:Opt#{i}", "summary": {"delayed_fulfillment_rate": 0}} for i in range(2)]
        case = {"event_id": "BYRDONIS_NEST", "options": options}
        self.assertEqual(delayed_branch(case), (options[1], 0.0))
        self.assertEqual(delayed_branch({**case, "options": options[:1]}), (None, None))
        self.assertEqual(delayed_branch({**case, "event_id": "UNKNOWN"}), (None, None))
        self.assertEqual(delayed_branch({**case, "delayed_option_label": "Event:Opt#0"}), (options[0], 0.0))

    def test_case_mean_vs_pooled_rate(self):
        folder = Path(__file__).parent / "outputs"
        cases = json.loads((folder / "referee_all_cases.json").read_text(encoding="utf-8"))
        priors = json.loads((folder / "causal_event_priors.json").read_text(encoding="utf-8"))
        for event, successes in (("THE_LANTERN_KEY", 210), ("COLOSSAL_FLOWER", 224), ("BYRDONIS_NEST", 8)):
            rows = [delayed_branch(c) for c in cases if c.get("event_id") == event]
            self.assertEqual(len(rows), 3)
            self.assertEqual(sum(o["summary"]["n"] for o, _ in rows), 224)
            self.assertEqual(sum(round(o["summary"]["n"] * rate) for o, rate in rows), successes)
            self.assertEqual(round(sum(rate for _, rate in rows) / len(rows), 4), priors[event]["mean_delayed_fulfill_rate"])


if __name__ == "__main__":
    unittest.main()
