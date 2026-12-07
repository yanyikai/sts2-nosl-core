"""Local, read-only v0.114.0 rule checks. Mutations below are synthetic public OBS cases."""
from __future__ import annotations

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

from exact_mechanics import _card_props, check_combat_dominance, initial_relic_counter, rest_heal_amount
from frame_extractor import card_cf_key, describe_actions_and_virtual_states, extract_public_state
from radar_engine import UPON_PICKUP_SIM_RELICS, apply_upon_pickup_relic_state, edit_deck, upgrade_deck_card
from spire.proto import parse_frame
from spire.schema import (
    ActionCol, CardCol, CardSelectSub, G, ItemZone, Kind, N_COLS, OptionCol, OptionFlag,
    OptionKind, PotionCol, Table, Verb,
)
from spirelens_server import SpireLensRuntime
from v2_analytics import evaluate_delayed_events, evaluate_map_routes, evaluate_potion_plans, evaluate_rest_reconciliation


def rows(table, n):
    return np.zeros((n, N_COLS[table]), dtype=np.int32)


class PublicStateChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rt = SpireLensRuntime(ROOT / "vocab", [ROOT / "models/RadarNet_v21_IRONCLAD.pt"])
        cls.engine, cls.vocab = cls.rt.radar, cls.rt.vocab
        with gzip.open(ROOT / "tests/phase2_sample_frames.json.gz", "rt", encoding="utf-8") as f:
            cls.samples = json.load(f)

    def sample(self, name):
        item = self.samples[name]
        frame = parse_frame(base64.b64decode(item.get("raw_b64") or item["frame_b64"]))
        gv = list(frame.gvals)
        gv[G.ASCENSION] = 10
        frame._gvals = tuple(gv)
        return frame

    def setUp(self):
        self.state = extract_public_state(self.sample("REST"), self.vocab)[0]
        self.state.update(hp=40, max_hp=79, gold=250, relics=[],
                          deck=[["DINGY_DAGGER", 2, "VIGOROUS", 1], ["DEFEND_IRONCLAD", 0, "", 3]])

    def pickup(self, rid, **kwargs):
        return apply_upon_pickup_relic_state(dict(self.state, **kwargs), rid, self.engine)

    def test_pickup_amounts_and_counters(self):
        gains = {"MANGO": 14, "FAKE_MANGO": 3, "PEAR": 10, "STRAWBERRY": 7,
                 "LOOMING_FRUIT": 31, "NUTRITIOUS_OYSTER": 11}
        for rid, gain in gains.items():
            after, _, ok = self.pickup(rid)
            self.assertTrue(ok)
            self.assertEqual((after["hp"], after["max_hp"]), (40 + gain, 79 + gain))
        for rid in UPON_PICKUP_SIM_RELICS:
            after, _, ok = self.pickup(rid)
            self.assertTrue(ok, rid)
            self.assertIn([rid, -1], after["relics"])
        self.assertEqual(self.pickup("LEES_WAFFLE")[0]["hp"], 86)
        self.assertEqual(self.pickup("FAKE_LEES_WAFFLE")[0]["hp"], 47)
        self.assertEqual(self.pickup("FAKE_LEES_WAFFLE", max_hp=7, hp=3)[0]["hp"], 3)
        self.assertEqual(self.pickup("OLD_COIN")[0]["gold"], 550)
        self.assertEqual(self.pickup("GOLDEN_PEARL")[0]["gold"], 400)
        self.assertEqual(self.pickup("POTION_BELT", potion_slots=2)[0]["potion_slots"], 4)
        self.assertIn(["APOTHEOSIS", 0, "", 1], self.pickup("JEWELRY_BOX")[0]["deck"])
        self.assertEqual(initial_relic_counter("POLLINOUS_CORE"), 0)
        self.assertEqual(initial_relic_counter("WINGED_BOOTS"), 3)
        self.assertEqual(initial_relic_counter("MANGO"), -1)
        self.assertEqual(self.state["relics"], [])

    def test_removal_and_lethal_pickup(self):
        for rid, left in [("PRECISE_SCISSORS", 3), ("EMPTY_CAGE", 2), ("PRECARIOUS_SHEARS", 2)]:
            self.assertEqual(sum(r[3] for r in self.pickup(rid)[0]["deck"]), left)
        self.assertFalse(self.pickup("PRECARIOUS_SHEARS", hp=16)[2])
        after, _, ok = self.pickup("PRECARIOUS_SHEARS", hp=16, relics=[["TUNGSTEN_ROD", -1]])
        self.assertTrue(ok)
        self.assertEqual(after["hp"], 1)
        deck = [["STRIKE_IRONCLAD", 0, "", 1], ["STRIKE_IRONCLAD", 0, "VIGOROUS", 1]]
        after, _, _ = self.pickup("PRECISE_SCISSORS", deck=deck, unremovable_cards=[deck[0][:3]])
        self.assertEqual(after["deck"], [deck[0]])
        self.assertEqual(edit_deck(deck, remove_cards=[("STRIKE_IRONCLAD", 0, "OTHER", 1)]), deck)
        self.assertEqual(upgrade_deck_card(deck, "STRIKE_IRONCLAD", 1), deck)

    def test_upgrade_and_clone_identity(self):
        for rid in ("SAND_CASTLE", "YUMMY_COOKIE", "WHETSTONE"):
            self.assertIn(["DINGY_DAGGER", 3, "VIGOROUS", 1], self.pickup(rid)[0]["deck"])
        self.assertIn(["DEFEND_IRONCLAD", 1, "", 2], self.pickup("WAR_PAINT")[0]["deck"])
        self.assertIn(["DINGY_DAGGER", 2, "VIGOROUS", 2], self.pickup("DOLLYS_MIRROR")[0]["deck"])
        quest = [["LANTERN_KEY", 0, "", 1]]
        self.assertEqual(self.pickup("DOLLYS_MIRROR", deck=quest)[0]["deck"], quest)
        self.assertEqual(_card_props("DINGY_DAGGER", 3, self.engine.builder)["damage"], 22)
        self.assertEqual(card_cf_key("upg", "DINGY_DAGGER", 2, "VIGOROUS"), "upg_DINGY_DAGGER_2_e_VIGOROUS")

    def test_rest_choice_identity_and_unavailable_actions(self):
        f = self.sample("REST")
        self.state["deck"] = [["DINGY_DAGGER", 0, "", 1], ["DINGY_DAGGER", 3, "VIGOROUS", 1]]
        top = {"card_id": "DINGY_DAGGER", "from_upgrade": 3, "upgrade": 4,
               "display_name": "Dagger+4", "enchantment": "VIGOROUS"}
        _, cfs = describe_actions_and_virtual_states(f, self.state, self.vocab, self.engine, preferred_smith_card=top)
        smith = next(x for x in cfs if x["key"] == "rest_smith")
        self.assertEqual(smith["state"]["deck"], [["DINGY_DAGGER", 0, "", 1], ["DINGY_DAGGER", 4, "VIGOROUS", 1]])
        self.assertEqual(next(x for x in cfs if x["key"] == "rest_heal")["state"]["hp"], 63)
        self.assertEqual(rest_heal_amount(79, {"REGAL_PILLOW"}), 38)
        radar = self.engine.evaluate_radar(self.state)
        def evaluate():
            return evaluate_rest_reconciliation(f, self.state, radar, {"top_upgrade": [top]},
                                                self.engine, vocab=self.vocab)
        with patch.object(self.engine, "predict_states", wraps=self.engine.predict_states) as predict:
            result = evaluate()
            self.assertTrue(result["top_smith"][0]["model_level_capped"])
            self.assertEqual(predict.call_args.args[0][1]["deck"], smith["state"]["deck"])
        self.assertIn("63/79", result["heal"]["label"])
        self.options(f, [], OptionKind.REST_OPTION)
        self.assertIsNone(evaluate()["recommended_action"])
        self.options(f, ["HATCH"], OptionKind.REST_OPTION)
        result = evaluate()
        self.assertFalse(result["can_smith"] or result["can_rest"])
        self.assertIsNone(result["recommended_action"])
        self.assertEqual(result["extra_options"][0]["option_id"], "HATCH")

    def test_card_select_keys_do_not_collapse_versions(self):
        f = self.sample("REST")
        gv = list(f.gvals)
        gv[G.KIND], gv[G.KIND_SUB] = Kind.CARD_SELECT, CardSelectSub.DECK_UPGRADE
        f._gvals = tuple(gv)
        cards, acts = rows(Table.CARDS, 3), rows(Table.ACTIONS, 3)
        deck = []
        for i, (level, enchantment) in enumerate([(0, ""), (2, ""), (2, "VIGOROUS")]):
            cards[i, CardCol.CARD_ID] = self.vocab.id("card", "DINGY_DAGGER")
            cards[i, CardCol.UPGRADE_LEVEL] = level
            cards[i, CardCol.ENCHANT_ID] = self.vocab.id("enchantment", enchantment) if enchantment else 0
            acts[i, ActionCol.VERB] = Verb.SELECT_CARD
            acts[i, ActionCol.SRC_TABLE] = Table.CARDS
            acts[i, ActionCol.SRC_ROW] = i
            deck.append(["DINGY_DAGGER", level, enchantment, 1])
        f.tables[Table.CARDS], f.tables[Table.ACTIONS] = cards, acts
        _, cfs = describe_actions_and_virtual_states(f, dict(self.state, deck=deck), self.vocab, self.engine)
        self.assertEqual([c["key"] for c in cfs],
                         ["upg_DINGY_DAGGER_0", "upg_DINGY_DAGGER_2", "upg_DINGY_DAGGER_2_e_VIGOROUS"])
        self.assertIn(["DINGY_DAGGER", 3, "VIGOROUS", 1], cfs[2]["state"]["deck"])
        self.assertEqual(cfs[2]["action_idx"], 2)

    def options(self, f, names, kind, locked=()):
        opts = rows(Table.OPTIONS, len(names))
        legal = [i for i in range(len(names)) if i not in locked]
        acts = rows(Table.ACTIONS, max(1, len(legal)))
        category = "rest_option" if kind == OptionKind.REST_OPTION else "event_option_key"
        for i, name in enumerate(names):
            opts[i, OptionCol.KIND] = kind
            opts[i, OptionCol.POS] = i
            opts[i, OptionCol.KEY_ID] = self.vocab.id(category, name)
            self.assertGreater(opts[i, OptionCol.KEY_ID], 1, name)
            if i in locked:
                opts[i, OptionCol.FLAGS] = OptionFlag.LOCKED
        for ai, i in enumerate(legal):
            acts[ai, ActionCol.VERB] = Verb.CHOOSE_OPTION
            acts[ai, ActionCol.SRC_TABLE] = Table.OPTIONS
            acts[ai, ActionCol.SRC_ROW] = i
        if not legal:
            acts[0, ActionCol.VERB] = Verb.PROCEED
        f.tables[Table.OPTIONS], f.tables[Table.ACTIONS] = opts, acts
        f.tables[Table.VARS] = rows(Table.VARS, 0)
        f.n_actions = len(acts)

    def event(self, name, page, names, *, locked=(), finished=False, lang="zh"):
        f = self.sample("EVENT")
        gv = list(f.gvals)
        gv[G.EVENT_ID] = self.vocab.id("event", name)
        gv[G.EVENT_PAGE_KEY] = self.vocab.id("event_page", f"{name}.pages.{page}.description")
        gv[G.EVENT_FLAGS] = 4 if finished else 0
        f._gvals = tuple(gv)
        self.options(f, [f"{name}.pages.{page}.options.{key}" for key in names], OptionKind.EVENT_OPTION, locked)
        return evaluate_delayed_events(f, self.state, {}, None, self.vocab, self.engine, lang=lang)

    def test_delayed_payoff_cannot_use_exploratory_winners(self):
        path = ROOT / "models" / "causal_event_priors.json"
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {})
        # An existing installation may still have an old file with a plausible p-value.
        original_read = Path.read_text
        def stale_read(file, *args, **kwargs):
            if file.name == path.name:
                return json.dumps({"BYRDONIS_NEST": {
                    "evidence": "exploratory", "p_value": 0.001, "sample_winner_label": "Event:Opt#0",
                    "delayed_option_label": "Event:Opt#0", "mean_delayed_fulfill_rate": 0.04,
                }})
            return original_read(file, *args, **kwargs)
        with patch.object(Path, "read_text", stale_read):
            for lang in ("zh", "en"):
                event = self.event("BYRDONIS_NEST", "INITIAL", ["EAT", "TAKE"], lang=lang)
                self.assertEqual(event["delayed_option_idx"], 1)
                self.assertIsNone(event["causal_prior"])
                self.assertFalse(event["causal_prior_significant"])
                payoff = event["stage2_bullets"][0]
                self.assertIn("BYRDINE", payoff)
                self.assertNotIn("%", payoff)
                self.assertIsNone(self.event("BYRDONIS_NEST", "INITIAL", ["EAT", "TAKE"], locked=(1,), lang=lang))

    def test_starting_belt_and_signed_arrival_predictions(self):
        frame = self.sample("MAP")
        state = extract_public_state(frame, self.vocab)[0]
        state.update(potions=["FIRE_POTION"], potion_belt=[[0, "FIRE_POTION"]])
        radar = self.engine.evaluate_radar(state, include_endgame_pot_scan=False)

        def reverse_arrival(st, features, **kwargs):
            # Empty starting belt gets the better estimate on both axes.
            hp, wipe = (15.0, 0.3) if st["potions"] else (28.0, 0.1)
            return [{"door_hp": hp, "wipe_prob": wipe} for _ in features]

        for lang, label, condition in (("zh", "空药带开局", "生还"), ("en", "Empty starting belt", "survivors")):
            plans = evaluate_potion_plans(state, radar, self.engine, lang=lang)
            self.assertIn(condition, plans["note"])
            self.assertEqual(plans["plans"][0]["label"], label)
            self.assertEqual([p["starts_empty"] for p in plans["plans"]], [True, False])
            self.assertFalse(any(p["is_strict_no_potion"] for p in plans["plans"]))
            with patch.object(self.engine, "predict_arrival_hp_batch", side_effect=reverse_arrival):
                routes = evaluate_map_routes(frame, state, radar, plans, None, self.vocab, self.engine, lang=lang)
            self.assertTrue(routes["branches"])
            for branch in routes["branches"]:
                self.assertTrue(branch["calibrated_arrival_head"])
                self.assertEqual((branch["expected_boss_door_hp"], branch["expected_boss_door_hp_nopot"]), (15, 28))
                self.assertEqual((branch["route_wipe_prob"], branch["route_wipe_prob_nopot"]), (0.3, 0.1))
                self.assertIn("15→28", branch["potion_route_note"])
                self.assertIn("30%→10%", branch["potion_route_note"])

    def test_public_event_pages(self):
        self.assertIsNone(self.event("WAR_HISTORIAN_REPY", "UNLOCK_CAGE", [], finished=True))
        self.assertIsNone(self.event("WAR_HISTORIAN_REPY", "INITIAL", []))
        self.assertIsNone(self.event("STONE_OF_ALL_TIME", "INITIAL", ["LIFT_LOCKED", "PUSH"], locked=(0,)))
        tablet = self.event("TABLET_OF_TRUTH", "INITIAL", ["DECIPHER_1", "SMASH"])
        self.assertEqual((tablet["delayed_option_idx"], tablet["stage1_hp"], tablet["stage1_max_hp"]), (0, 40, 76))
        last = self.event("TABLET_OF_TRUTH", "DECIPHER_4", ["DECIPHER"])
        self.assertEqual((last["stage1_max_hp"], last["stage1_hp"]), (1, 1))
        self.assertIsNone(last["causal_prior"])
        flower = self.event("COLOSSAL_FLOWER", "REACH_DEEPER_2", ["EXTRACT_INSTEAD", "POLLINOUS_CORE"], locked=(0,))
        self.assertEqual((flower["delayed_option_idx"], flower["stage1_hp"]), (1, 33))
        bath = self.event("ABYSSAL_BATHS", "INITIAL", ["IMMERSE", "ABSTAIN"])
        self.assertEqual((bath["stage1_hp"], bath["stage1_max_hp"]), (39, 81))
        self.state["hp"] = 6
        fatal = self.event("COLOSSAL_FLOWER", "REACH_DEEPER_2", ["EXTRACT_INSTEAD", "POLLINOUS_CORE"])
        self.assertTrue(fatal["potentially_lethal"])
        self.assertIsNone(fatal["payoff_act3_delta"])

    def test_real_ancient_and_belt_order(self):
        f = self.sample("EVENT")
        pots = rows(Table.POTIONS, 2)
        for i, (slot, pid) in enumerate([(2, "BLOCK_POTION"), (0, "SWIFT_POTION")]):
            pots[i, PotionCol.SLOT] = slot
            pots[i, PotionCol.POTION_ID] = self.vocab.id("potion", pid)
            pots[i, PotionCol.ZONE] = ItemZone.OWNED
        f.tables[Table.POTIONS] = pots
        state, _ = extract_public_state(f, self.vocab)
        self.assertEqual(state["potion_belt"], [[0, "SWIFT_POTION"], [2, "BLOCK_POTION"]])
        self.assertEqual(state["potions"], ["BLOCK_POTION", "SWIFT_POTION"])
        _, cfs = describe_actions_and_virtual_states(f, state, self.vocab, self.engine)
        oyster = next(c for c in cfs if c["key"] == "event_opt_0")
        self.assertEqual(oyster["relic_id"], "NUTRITIOUS_OYSTER")
        self.assertEqual(oyster["state"]["max_hp"], state["max_hp"] + 11)

    def test_alert_tradeoffs_and_identity(self):
        case = dict(hp=60, max_hp=80, energy=3, hand=[
            dict(card_id="STRIKE_IRONCLAD", type="Attack", damage=6, cost=1, playable=True, actions_by_target={1: 7})
        ], enemies=[dict(idx=1, hp=6)], top_action=dict(verb="USE_POTION", potion_id="SWIFT_POTION", action_idx=4))
        self.assertEqual(check_combat_dominance(case)[0]["highlight_action_idx"], 4)
        for cid in ("FEED", "NOT_YET", "ROYALTIES", "FORBIDDEN_GRIMOIRE"):
            self.assertFalse(check_combat_dominance(dict(case, combat_pile_card_ids=[cid])))
        self.assertFalse(check_combat_dominance(dict(case, may_upgrade_after_combat=True)))
        self.assertFalse(check_combat_dominance(dict(case, enemies=[dict(idx=1, hp=6, powers={"ILLUSION_POWER": 0})])))
        free = dict(case, hp=80, combat_pile_card_ids=["NOT_YET"], top_action={}, owned_potions=["BLOCK_POTION"])
        self.assertEqual(check_combat_dominance(free)[0]["highlight_action_idx"], 7)


if __name__ == "__main__":
    unittest.main(verbosity=2)
