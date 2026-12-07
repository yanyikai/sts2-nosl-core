import unittest

from sts2_lockstep.grouped_select import align_grouped, align_selection, forced_choice
from sts2_lockstep.protocol import Unsupported, key
from sts2_lockstep.sim_frame import BoundFrame


class GroupedSelection(unittest.TestCase):
    def test_equivalent_members_bind_to_first_native_instance(self):
        original = {"screen":"select","actions":[["select_group","STRIKE",0]]}
        members = [{"id":"STRIKE","upgrades":0,"cost":1} for _ in range(2)]
        actions = [["select","STRIKE",0,i] for i in range(2)]
        view = BoundFrame({"screen":"select","actions":actions,"public":{}},
                          {key(a):[i+5] for i,a in enumerate(actions)}, {})
        raw = {"detail":{"context":{"choices":members}}}
        grouped = align_grouped(original, view, raw, False)
        self.assertEqual(grouped.frame["public"]["select_options"],[["STRIKE",0,2]])
        self.assertEqual(grouped.bindings[key(original["actions"][0])],[5])
        members[1]["cost"] = 0
        grouped = align_grouped(original, view, raw, False)
        self.assertEqual(grouped.frame["public"]["select_options"],
                         [["STRIKE",0,"cost",0,1],["STRIKE",0,"cost",1,1]])
        self.assertEqual(grouped.bindings[key(["select_group","STRIKE",0,"cost",0])],[6])
        members[0]["cost"] = 0
        members[0]["keywords"] = []
        members[1]["keywords"] = ["Ethereal"]
        grouped = align_grouped(original, view, raw, False)
        self.assertEqual(grouped.bindings[key(["select_group","STRIKE",0,"keywords","Ethereal"])],[6])
        members[1]["keywords"] = []
        members[1]["starCost"] = 2
        with self.assertRaises(Unsupported):
            align_grouped(original, view, raw, False)

    def test_ordered_selection_is_unchanged(self):
        view = BoundFrame({"screen":"select","actions":[],"public":{}},{},{})
        self.assertIs(align_grouped({"screen":"select","actions":[["select","STRIKE",0,1]]},view,{},False),view)

    def test_optional_empty_grid_uses_native_empty_result(self):
        original = {"screen": "select", "selection_kind": 12, "actions": [["skip"]]}
        card = ["select", "STRIKE", 0, 0]
        actions = [card, ["cancel"], ["confirm"]]
        bindings = {key(action): [slot] for slot, action in enumerate(actions)}
        view = BoundFrame({"screen": "select", "actions": actions, "public": {}}, bindings, {})
        raw = {"detail": {"context": {"selected": []}}}
        result = align_selection(original, view, raw, False)
        self.assertEqual(result.frame["actions"], [card, ["skip"]])
        self.assertEqual(result.bindings[key(["skip"])], bindings[key(["confirm"])])
        raw["detail"]["context"]["selected"] = [0]
        self.assertIs(align_selection(original, view, raw, False), view)

    def test_required_grid_keeps_its_native_candidates(self):
        original = {"screen": "select", "selection_kind": 12, "actions": [["skip"]]}
        card = ["select", "STRIKE", 0, 0]
        view = BoundFrame({"screen": "select", "actions": [card], "public": {}}, {key(card): [0]}, {})
        raw = {"detail": {"context": {"selected": []}}}
        self.assertIs(align_selection(original, view, raw, False), view)

    def test_split_ordinary_and_enchanted_group_members(self):
        ordinary = {"id": "STRIKE", "upgrades": 0, "enchantments": [], "enchantmentDetails": []}
        enchanted = dict(ordinary, enchantments=["SWIFT"],
                         enchantmentDetails=[{"id": "SWIFT", "magnitude": 1, "status": "Normal"}])
        members = [ordinary, enchanted, ordinary]
        native = [["select", "STRIKE", 0, i] for i in range(3)]
        view = BoundFrame({"screen": "select", "actions": native, "public": {}},
                          {key(action): [slot] for slot, action in enumerate(native)}, {})
        plain = ["select_group", "STRIKE", 0]
        variant = [*plain, "enchantment", "SWIFT", 1, "Normal"]
        original = {"screen": "select", "actions": [plain, variant]}
        raw = {"detail": {"context": {"choices": members}}}
        result = align_grouped(original, view, raw, False)
        self.assertEqual(result.frame["public"]["select_options"], [[*plain[1:], 2], [*variant[1:], 1]])
        self.assertEqual(result.bindings[key(variant)], [1])
        self.assertEqual(result.bindings[key(plain)], [0])
        del enchanted["enchantmentDetails"]
        with self.assertRaises(Unsupported):
            align_grouped(original, view, raw, False)

    def test_headbutt_autostep_requires_native_equivalence_and_no_other_actions(self):
        picks = [["select", "DEFEND_IRONCLAD", 0, i] for i in range(2)]
        view = BoundFrame({"screen": "select", "actions": picks}, {}, {})
        context = {"equivalentHeadbuttChoices": True}
        raw = {"screen": "CardSelection", "detail": {"context": context}}
        self.assertEqual(forced_choice({"screen": "combat"}, view, raw), picks[0])
        self.assertIsNone(forced_choice({"screen": "select"}, view, raw))
        context["equivalentHeadbuttChoices"] = False
        self.assertIsNone(forced_choice({"screen": "combat"}, view, raw))
        context["equivalentHeadbuttChoices"] = True
        picks.append(["cancel"])
        self.assertIsNone(forced_choice({"screen": "combat"}, view, raw))

    def test_event_auto_pick_requires_verified_equivalence_and_the_same_event(self):
        choices = [["select", "DEFEND_DEFECT", 0, i] for i in range(3)]
        view = BoundFrame({"screen":"select", "actions":choices}, {}, {})
        context = {"source":"AMALGAMATOR", "equivalentEventChoices":True, "choices":[{}]*3}
        raw = {"screen":"CardSelection", "detail":{"context":context}}
        original = {"screen":"event", "public":{"event":"AMALGAMATOR"}}
        self.assertEqual(forced_choice(original, view, raw), choices[0])
        context["source"] = "SELF_HELP_BOOK"
        self.assertIsNone(forced_choice(original, view, raw))
        original["public"]["event"] = context["source"]
        self.assertEqual(forced_choice(original, view, raw), choices[0])
        context["equivalentEventChoices"] = False
        self.assertIsNone(forced_choice(original, view, raw))
        context["equivalentEventChoices"] = True
        choices[-1][2] = 1
        self.assertIsNone(forced_choice(original, view, raw))
        choices[-1][2] = 0
        choices.append(["cancel"])
        self.assertIsNone(forced_choice(original, view, raw))

    def test_grouped_select_splits_visible_star_cost_replay_affliction_and_comparison_vars(self):
        base = {"id": "THE_SCYTHE", "upgrades": 0, "cost": 2, "keywords": []}
        high = dict(base, comparisonVars={"Damage": 28})
        low = dict(base, comparisonVars={"Damage": 18})
        members = [high, low]
        native = [["select", "THE_SCYTHE", 0, i] for i in range(2)]
        view = BoundFrame({"screen": "select", "actions": native, "public": {}},
                          {key(a): [i + 10] for i, a in enumerate(native)}, {})
        a_high = ["select_group", "THE_SCYTHE", 0, "var", "Damage", 28]
        a_low = ["select_group", "THE_SCYTHE", 0, "var", "Damage", 18]
        original = {"screen": "select", "actions": [a_high, a_low]}
        result = align_grouped(original, view, {"detail": {"context": {"choices": members}}}, False)
        self.assertEqual(result.frame["public"]["select_options"], [[*a_low[1:], 1], [*a_high[1:], 1]])
        self.assertEqual(result.bindings[key(a_high)], [10])
        self.assertEqual(result.bindings[key(a_low)], [11])

        s0 = {"id": "SOLAR_STRIKE", "upgrades": 0, "cost": 1, "keywords": [], "visibleStarCost": 0, "replayCount": 0}
        s1 = dict(s0, visibleStarCost=1)
        s2 = dict(s0, replayCount=1)
        members2 = [s0, s1, s2]
        native2 = [["select", "SOLAR_STRIKE", 0, i] for i in range(3)]
        view2 = BoundFrame({"screen": "select", "actions": native2, "public": {}},
                           {key(a): [i] for i, a in enumerate(native2)}, {})
        orig2 = {"screen": "select", "actions": [["select_group", "SOLAR_STRIKE", 0]]}
        res2 = align_grouped(orig2, view2, {"detail": {"context": {"choices": members2}}}, False)
        self.assertEqual(res2.bindings[key(["select_group", "SOLAR_STRIKE", 0, "replay", 0, "star_cost", 1])], [1])
        self.assertEqual(res2.bindings[key(["select_group", "SOLAR_STRIKE", 0, "replay", 1])], [2])

    def test_combat_pile_and_floor_advanced_event_forced_choice(self):
        choices = [["select", "DEFEND_IRONCLAD", 0, i] for i in range(2)]
        view = BoundFrame({"screen": "select", "actions": choices}, {}, {})
        context = {"equivalentCombatPileChoices": True, "choices": [{}] * 2}
        raw = {"screen": "CardSelection", "detail": {"turn": 2, "floor": 5, "context": context}}
        # Same-turn matching single select_options stays manual; turn advance or different select_options auto-steps.
        same = {"screen": "select", "public": {"turn": 2, "select_options": [["DEFEND_IRONCLAD", 0, 2]]}}
        self.assertIsNone(forced_choice(same, view, raw))
        next_turn = {"screen": "select", "public": {"turn": 3, "select_options": [["DEFEND_IRONCLAD", 0, 2]]}}
        self.assertEqual(forced_choice(next_turn, view, raw), choices[0])
        other_select = {"screen": "select", "public": {"turn": 2, "select_options": [["STRIKE_IRONCLAD", 0, 2]]}}
        self.assertEqual(forced_choice(other_select, view, raw), choices[0])
        # Event equivalence auto-steps when original already advanced to a later floor.
        ev_ctx = {"source": "AMALGAMATOR", "equivalentEventChoices": True, "choices": [{}] * 2}
        ev_raw = {"screen": "CardSelection", "detail": {"floor": 5, "context": ev_ctx}}
        ev_orig = {"screen": "select", "public": {"floor": 6}}
        self.assertEqual(forced_choice(ev_orig, view, ev_raw), choices[0])
        ev_same_floor = {"screen": "select", "public": {"floor": 5}}
        self.assertIsNone(forced_choice(ev_same_floor, view, ev_raw))

    def test_deck_selection_skip_only_when_non_cancelable(self):
        card = ["select", "STRIKE", 0, 0]
        raw = {"detail": {"context": {"selected": []}}}
        non_cancel = BoundFrame(
            {"screen": "select", "actions": [card, ["confirm"]], "public": {}},
            {key(card): [0], key(["confirm"]): [1]},
            {},
        )
        res = align_selection({"screen": "select", "selection_kind": 11, "actions": [["skip"]]}, non_cancel, raw, False)
        self.assertEqual(res.frame["actions"], [card, ["skip"]])
        self.assertEqual(res.bindings[key(["skip"])], [1])
        cancelable = BoundFrame(
            {"screen": "select", "actions": [card, ["cancel"], ["confirm"]], "public": {}},
            {key(card): [0], key(["cancel"]): [1], key(["confirm"]): [2]},
            {},
        )
        self.assertIs(
            align_selection({"screen": "select", "selection_kind": 11, "actions": [["cancel"]]}, cancelable, raw, False),
            cancelable,
        )
