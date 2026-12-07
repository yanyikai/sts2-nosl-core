"""Synthetic reward wire rows only. Does not open a game, a replay or a user save."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spirelens.server.spire import schema as S
from spire_referee import rebuild_rewards as b


class SyntheticVocab:
    game_version = "v0.114.0"
    names = {
        "enum:GameMode": {3: "Standard"}, "character": {4: b.ROLE},
        "card": {9: "FIRST", 10: "SECOND"}, "card_reward_alt": {2: "REROLL", 5: "SKIP"},
    }

    def name(self, cat, idx):
        return self.names[cat][idx]

    def id(self, cat, name):
        return next(idx for idx, key in self.names[cat].items() if key == name)


def offer():
    cards = np.zeros((3, len(S.CardCol)), dtype=np.int32)
    C, O = S.CardCol, S.OptionCol
    cards[:, C.COUNT] = 1
    cards[:, C.ZONE] = S.Zone.OFFER
    cards[:, C.CARD_ID] = [9, 10, 9]
    cards[:, C.UPGRADE_LEVEL] = [0, 2, 0]
    cards[:, C.POS] = [2, 0, 1]
    opts = np.zeros((2, len(O)), dtype=np.int32)
    opts[:, O.KIND] = S.OptionKind.CARD_REWARD_ALT
    opts[:, O.KEY_ID] = [2, 5]
    opts[:, O.POS] = [0, 1]
    # Deliberately omit Skip from the first three rows. Keep a non-card row, reroll
    # and identical physical copies in different positions.
    acts = np.array([[S.Verb.DISCARD_POTION, 0, S.Table.POTIONS, 0],
                     [S.Verb.CHOOSE_OPTION, 0, S.Table.OPTIONS, 0],
                     [S.Verb.PICK_OFFER_CARD, 0, S.Table.CARDS, 1],
                     [S.Verb.PICK_OFFER_CARD, 0, S.Table.CARDS, 0],
                     [S.Verb.PICK_OFFER_CARD, 0, S.Table.CARDS, 2],
                     [S.Verb.CHOOSE_OPTION, 0, S.Table.OPTIONS, 1]], dtype=np.int32)
    seat = np.zeros((1, len(S.SeatCol)), dtype=np.int32)
    seat[0, S.SeatCol.CHARACTER_ID] = 4
    seat[0, S.SeatCol.DECK_COUNT] = 9
    g = {S.G.N_SEATS: 1, S.G.IN_COMBAT: 0, S.G.ASCENSION: 10,
         S.G.GAME_MODE: 3, S.G.ACT_FLOOR: 1, S.G.TOTAL_FLOOR: 1}
    data = {S.Table.CARDS: cards, S.Table.OPTIONS: opts, S.Table.SEATS: seat, S.Table.ACTIONS: acts}
    return NS(gvals=g, is_obs=True, elided=False, kind=S.Kind.CARD_REWARD, actions=acts,
              n_actions=len(acts), table=data.__getitem__, step_id=17)


def policy(top):
    order = [top] + [i for i in range(6) if i != top]
    actions = [dict(row=i, prob=0.5 if i == top else 0.1, banned=False) for i in order]
    return dict(actions=actions, ok=True, model_character=b.ROLE, top_action_idx=top)


def scores(first=-3, second=-1):
    return [dict(action_idx=3, edit_kind="add_card", card_id="FIRST", upgrade=0,
                 delta_weighted_risk=first),
            dict(action_idx=2, edit_kind="add_card", card_id="SECOND", upgrade=2,
                 delta_weighted_risk=second)]


class RebuildRewardsTest(unittest.TestCase):
    def setUp(self):
        self.frame = offer()
        self.vocab = SyntheticVocab()
        self.rows = b.decode(self.frame, self.vocab, S)

    def test_miner_is_locator_only(self):
        entry = {"category": "CARD_REWARD", "ascension": 10, "character": b.ROLE,
                 "seed_int": 99, "prefix_actions": [5, 0, 4]}
        def parse(**changes):
            return list(b.source_keys(dict(character=b.ROLE, mined_cases=[dict(entry, **changes)])))
        self.assertEqual(parse(candidate_actions=None, p1=9999, gap="stale", won=True),
                         [(99, (5, 0, 4))])
        for change in (dict(source="mod_snapshot"), dict(save_json_path="unused"),
                       dict(ascension=9), dict(seed_int=True), dict(prefix_actions=[-1])):
            with self.assertRaises(b.Rejected):
                parse(**change)

    def test_physical_rows_and_three_arms_revalidate(self):
        self.assertEqual([r["kind"] for r in self.rows], ["potion", "reroll", "pick", "pick", "pick", "skip"])
        self.assertEqual(self.rows[5]["pos"], 1)
        self.assertEqual(self.rows[2]["label"], "Pick SECOND+2")
        reason, roles = b.choose(self.rows, policy(2), scores())
        self.assertEqual(reason, "eligible")
        self.assertEqual(roles, dict(policy=2, short=3, skip=5))
        self.assertEqual(self.rows[4]["delta_weighted_risk"], -3)
        self.assertNotIn("delta_weighted_risk", self.rows[5])
        case = b.make_case(1, (5, (2, 4)), self.rows, roles, {"act_name": "TEST", "act_floor": 1})
        self.assertEqual(case["primary_pair"], [2, 3])
        self.assertEqual([c["action_idx"] for c in case["candidate_actions"]], [2, 3, 5])
        self.assertEqual(b.ref.select_primary(case, {2: {}, 3: {}, 5: {}}), [2, 3])
        b.ref._validate_decision(case, self.frame, self.vocab, vars(S))
        self.frame.actions[3, S.ActionCol.SRC_ROW] = 2
        with self.assertRaises(ValueError):
            b.ref._validate_decision(case, self.frame, self.vocab, vars(S))

    def test_skip_policy_is_not_a_duplicate_control(self):
        reason, roles = b.choose(self.rows, policy(5), scores())
        self.assertEqual(reason, "eligible")
        case = b.make_case(2, (2, (5,)), self.rows, roles, {"act_name": "TEST", "act_floor": 1})
        self.assertEqual(case["primary_pair"], [5, 3])
        self.assertEqual(len(case["candidate_actions"]), 2)

    def test_no_false_conflict_on_repeated_cards_missing_score_or_ties(self):
        self.assertEqual(b.choose(self.rows, policy(4), scores())[0], "aligned")
        self.assertEqual(b.choose(self.rows, policy(5), scores(-2, -2))[0], "short_tie")
        self.assertEqual(b.choose(self.rows, policy(2), scores()[:1])[0], "unsupported_edit")
        self.assertEqual(b.choose(self.rows, policy(1), scores())[0], "other_policy_action")
        self.assertEqual(b.choose(self.rows, policy(0), scores())[0], "other_policy_action")
        with self.assertRaises(b.Rejected):
            b.choose(self.rows, policy(2), scores(float("nan")))

    def test_locked_alt_wrong_id_and_invalid_refs_never_become_skip(self):
        self.frame.table(S.Table.OPTIONS)[1, S.OptionCol.FLAGS] = S.OptionFlag.LOCKED
        with self.assertRaises(b.Rejected):
            b.decode(self.frame, self.vocab, S)
        self.frame = offer()
        self.frame.table(S.Table.OPTIONS)[1, S.OptionCol.KEY_ID] = 2
        self.assertEqual(b.choose(b.decode(self.frame, self.vocab, S), policy(2), scores())[0],
                         "skip_not_unique")
        self.frame.actions[2, S.ActionCol.SRC_ROW] = -1
        with self.assertRaises(b.Rejected):
            b.decode(self.frame, self.vocab, S)

    def test_replay_feeds_actual_prefix_once_for_nested_decisions(self):
        sent, previous = [], []
        proc = NS(stdin=NS(write=sent.append, flush=lambda: None), stdout=None)
        proto = NS(ResetCmd=NS, encode_reset=lambda cmd: ("RESET", cmd.seed),
                   encode_step=lambda step, a: ("STEP", a), parse_frame=lambda raw: self.frame)
        engine = NS(model=NS(vocab=self.vocab, reset_flags=32), games={"rebuild": NS(cycle=None)},
                    reset_game=Mock())
        def infer(game, blob, f, char, req_id, prev_action):
            previous.append(prev_action)
            return policy(2)
        slot = NS(engine=engine, infer_single=infer)
        group = [(3, (7, (5, 0))), (2, (7, (5,)))]
        with patch.object(b.ref, "read_pipe_msg", return_value=b"fake"), \
                patch.object(b, "assess", side_effect=lambda i, *rest: i):
            records = list(b.replay_group(proc, group, slot, None, None, S, proto))
        self.assertEqual(records, [2, 3])
        self.assertEqual(previous, [-1, 5, 0])
        self.assertEqual(sent, [("RESET", 7), ("STEP", 5), ("STEP", 0)])
        engine.reset_game.assert_called_once_with("rebuild")

    def test_fixed_order_one_sample_per_reset(self):
        records = [{"index": i, "case": {"reset_int": k, "i": i}}
                   for i, k in ((3, 10), (8, 23), (1, 10), (2, 22))]
        self.assertEqual(b.sample_cases(records, 2), b.sample_cases(records[::-1], 2))
        self.assertEqual([c["i"] for c in b.sample_cases(records, 4)], [1, 2, 8])
        pilot = b.sample_cases(records, 1, smoke=True)[0]
        full = b.sample_cases(records, 1)[0]
        self.assertEqual(pilot["i"], full["i"])
        self.assertTrue(set(b.ref.stage_seeds(pilot["case_num"], 2, 64)).isdisjoint(
            b.ref.stage_seeds(full["case_num"], 2, 64)))


if __name__ == "__main__":
    unittest.main()
