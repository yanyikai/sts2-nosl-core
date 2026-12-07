"""Referee and serialization unit checks. No original host or simulation is started."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from sts2_lockstep.compare import verified_dispatch
from sts2_lockstep.protocol import Unsupported, compare, key, rank_reward_claims
from sts2_lockstep.shadow import ShadowSession
from sts2_lockstep.sim_frame import BoundFrame, canonical


def raw(seq, names):
    options = [{"key":n,"textKey":n,"relic":None} for n in names]
    return {"type":"decision","seq":seq,"screen":"Event",
            "detail":{"character":"SILENT","act":1,"floor":1,"eventId":"UNIT","potionSlots":[None],
                      "deck":[{"id":"TEST","upgrades":0}],"context":options},
            "obs":{"ascensionLevel":10,"player":{"currentHp":6,"maxHp":10,"gold":2},"relics":[],
                   "candidates":[{"slotIndex":i+11,"label":n} for i,n in enumerate(names)]}}


def event(names):
    actions = [["event",n] for n in names]
    return {"type":"decision","screen":"event",
            "public":{"character":"SILENT","ascension":10,"act":1,"floor":1,"hp":6,"max_hp":10,"gold":2,
                      "relics":[],"potions":[None],"deck":[["TEST",0]],"event":"UNIT","event_options":actions},
            "actions":list(actions)}


class RefereeTest(unittest.TestCase):
    def test_event_keeps_physical_positions_across_a_disabled_button(self):
        frame = raw(0, ["A", "LOCKED", "C", "D", "trade"])
        for index, option in enumerate(frame["detail"]["context"]):
            option.update(slot=index, position=index, enabled=index != 1)
        frame["detail"]["context"][-1].update(textKey="THE_FUTURE_OF_POTIONS.pages.INITIAL.options.POTION",
                                               tradePotion="TEST_POTION", tradeCardType="Attack")
        candidates = frame["obs"]["candidates"]
        for index, choice in enumerate(candidates):
            choice["slotIndex"] = index
        expected = [["event", "A"], ["event", "C"], ["event", "D"], ["event_potion", "TEST_POTION", "Attack", 4]]
        for inputs in (candidates, [c for c in candidates if c["slotIndex"] != 1]):
            frame["obs"]["candidates"] = inputs
            result = canonical(frame)
            self.assertEqual(result.frame["public"]["event_options"], expected)
            self.assertEqual(result.bindings[key(expected[-1])], [4])

    def test_deck_cancellation_and_confirmation_do_not_commit_early(self):
        s = object.__new__(ShadowSession)
        action = ["select_group","TEST",0]
        selection = BoundFrame({"public":{"deck":[["TEST",0]],"select_options":[["TEST",0,1]]}},
                               {key(action):[4]}, {})
        for room, label in (("RestSite","smith:1:CARD.TEST"), ("Shop","remove_card:1:CARD.TEST:price=75")):
            s.engine = Mock()
            s.raw = {"screen":room,"obs":{"candidates":[{"slotIndex":4,"label":label}]}}
            for next_action in (["cancel"], ["confirm"]):
                s.pending = selection
                s._apply(selection, action)
                self.assertEqual(s.pending.frame["actions"], [["confirm"], ["cancel"]])
                self.assertEqual(s.pending.frame["public"]["select_options"], [])
                s.engine.step.assert_not_called()
                s._apply(s.pending, next_action)
                self.assertIsNone(s.pending)
            s.engine.step.assert_called_once_with(4)

    def test_identical_closed_rewards_are_ranked_only_by_public_button_position(self):
        card = ["claim", "Card", None, -1]
        gold = ["claim", "Gold", None, 20]
        actions = [card, ["leave"], gold, card]
        self.assertEqual(rank_reward_claims(actions, [5, None, 2, 3]),
                         [card + [1], ["leave"], gold, card + [0]])
        with self.assertRaises(Unsupported):
            rank_reward_claims(actions, [5, None, 2, 5])

    def test_replay_requires_exact_private_dispatch(self):
        seeds = ["EXAMPLE0", "EXAMPLE1"]
        row = {"panel_index": 1, "seed": "EXAMPLE1", "character": "SILENT", "ascension": 10}
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "dispatch.jsonl"
            ledger.write_text(json.dumps(row) + "\n")
            self.assertEqual(verified_dispatch([ledger], seeds, "Silent"), {1})
            self.assertEqual(verified_dispatch([ledger], seeds, "Fool"), set())
            with self.assertRaises(ValueError):
                verified_dispatch([ledger, ledger], seeds, "Silent")
            with self.assertRaises(ValueError):
                verified_dispatch([ledger], list(reversed(seeds)), "Silent")

    def test_candidate_permutation_preserves_physical_slots_but_not_option_order(self):
        fixture = event(["B","A"])
        second = copy.deepcopy(fixture)
        second["actions"].reverse()
        self.assertIsNone(compare(fixture, second))
        second["public"]["event_options"].reverse()
        self.assertEqual(compare(fixture, second)["first_field"]["path"],"public.event_options[0][1]")
        self.assertEqual(json.loads(key(["claim","Relic",["relic","TEST"],-1]))[2],["relic","TEST"])

    def test_live_callback_executes_original_key_and_records_first_difference_once(self):
        class Transport:
            def __init__(self, *args):
                self.slots = []
            def next(self):
                return raw(0,["B","A"])
            def step(self, slot):
                self.slots.append(slot)
                return raw(1,["L","R"])
            def close(self):
                pass
        with tempfile.TemporaryDirectory() as tmp, patch("sts2_lockstep.shadow.Engine",Transport):
            path = Path(tmp) / "result.json"
            with ShadowSession("unused","unused","PRIVATE-SEED","Silent",path) as s:
                self.assertTrue(s.before_action(event(["B","A"]),["event","A"]))
                changed = event(["L","R"])
                changed["public"]["hp"] = 5
                self.assertFalse(s.before_action(changed,["event","L"]))
                self.assertFalse(s.before_action(changed,["event","L"]))
                self.assertEqual(s.engine.slots,[12])
            report = json.loads(path.read_bytes())
            self.assertEqual(report["first_difference"]["first_field"]["path"],"public.hp")
            self.assertEqual(report["matched_original_steps"],1)
            self.assertNotIn("PRIVATE-SEED",path.read_text())

    def test_unmapped_ambiguity_never_clicks_first_slot(self):
        class NoClick:
            def __init__(self, *args):
                pass
            def next(self):
                return raw(0,["A","A"])
            def step(self, slot):
                raise AssertionError("must not execute")
            def close(self):
                pass
        with tempfile.TemporaryDirectory() as tmp, patch("sts2_lockstep.shadow.Engine",NoClick):
            path = Path(tmp) / "result.json"
            with ShadowSession("unused","unused","private","Silent",path) as s:
                self.assertFalse(s.before_action(event(["A","A"]),["event","A"]))
            self.assertEqual(json.loads(path.read_bytes())["first_difference"]["status"],"bridge_coverage")

    def test_forced_single_requires_original_auto_step_and_terminal_is_checked(self):
        class Stream:
            def __init__(self, *args):
                self.sent = []
            def next(self):
                return raw(0,["PROCEED"])
            def step(self, slot):
                self.sent.append(slot)
                if len(self.sent) == 1:
                    return raw(1,["A","B"])
                return {"type":"terminal","outcome":"PlayerDefeated","floor":2,"hp":0}
            def close(self):
                pass
        with tempfile.TemporaryDirectory() as tmp, patch("sts2_lockstep.shadow.Engine",Stream):
            with ShadowSession("unused","unused","private","Silent",Path(tmp)/"a.json") as session:
                self.assertFalse(session.before_action(event(["A","B"]),["event","A"]))
                self.assertEqual(session.engine.sent,[])
            with ShadowSession("unused","unused","private","Silent",Path(tmp)/"b.json") as session:
                frame = event(["A","B"])
                frame["auto_steps"] = 1
                self.assertTrue(session.before_action(frame,["event","B"]))
                self.assertTrue(session.finish({"type":"terminal","public":{"outcome":"loss","floor":2,"hp":0}}))
                self.assertEqual(session.engine.sent,[11,12])
                self.assertEqual(session.first["status"],"matched_terminal")


if __name__ == "__main__":
    unittest.main()
