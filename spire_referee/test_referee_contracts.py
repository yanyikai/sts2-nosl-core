"""Synthetic protocol contracts only. No Game DLL, remote process or real rollout."""
import copy
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spirelens.server.spire import schema
from spire_referee import run_referee as r
from spire_referee.build_causal_priors import load_cases
from spire_referee.stats import (align_option_runs, compare_paired_options, outcome_error,
                                 paired_mean_ci, summarize_option_runs)


def row(key, won, hp=None):
    result = 1 if won else 2
    return {"seed": key, "won": won, "result": result, "terminal_reason": result,
            "cur_act_boss_door_hp": hp, "end_act": 1}


class Tracker:
    active_bans = ()

    def __init__(self):
        self.actions = []

    def fork(self):
        return copy.deepcopy(self)

    def observe(self, frame, *args):
        return ()

    def record(self, frame, *args):
        self.actions.append(args[-1])


def fake_model():
    def encode(frames, sort):
        return NS(samples=lambda: [object() for _ in frames], history=[None] * len(frames))
    return NS(tok=NS(encode_batch=encode), vocab={})


class ForkContracts(unittest.TestCase):
    def test_prefix_then_branch_track_and_send_same_actual_row(self):
        # Synthetic wire frames exercising the entire branch step without starting any host.
        frame = NS(payload=b"obs", episode_id=2, step_id=4, n_actions=3, kind=schema.Kind.CARD_REWARD,
                   elided=False)
        m, hist, cyc = fake_model(), Tracker(), Tracker()
        S = dict(vars(schema))
        r.choose_actions(m, [frame], [hist], [cyc], S, forced_actions=[1])
        parent = NS(pid=90, stdin=MagicMock(), stdout=None)
        acks = [NS(episode_id=2, step_id=4, tag=t, mode=1, n=1, pids=(200+t,)) for t in range(2)]
        srv = MagicMock()
        srv.__enter__.return_value = srv
        conns = [MagicMock(), MagicMock()]
        srv.accept.side_effect = [(c, None) for c in conns]
        # Reverse connection order. Child #1 gets action 2, child #0 gets action 0.
        for c, tag in zip(conns, [1, 0]):
            h = NS(tag=tag, index=0, seed=45, mode=1, episode_id=2, step_id=4, flags=3,
                   pid=200+tag, depth=1, root_pid=90, parent_pid=90)
            c.messages = iter([h, b"obs", b"term"])
        gvals = {schema.G.ACT_INDEX: 1, schema.G.TOTAL_FLOOR: 35, schema.G.TERMINAL_REASON: 1}
        terminal = NS(elided=False, gvals=gvals, result=1)
        S.update(FLAG_GAME=1, FLAG_DIE_WITH_PARENT=2, MODE_RESAMPLE=1, MSG_FORKED=50,
                 encode_fork=lambda *a, **kw: b"fork", parse_forked=lambda x: x, parse_hello=lambda x: x,
                 same_obs=lambda a, b: a == b, encode_step=lambda step, action: bytes([step, action]),
                 msg_type=lambda x: 50 if isinstance(x, NS) else (
                     schema.MsgType.OBS if x == b"obs" else schema.MsgType.TERMINAL),
                 parse_frame=lambda x: frame if x == b"obs" else terminal)
        with patch.object(r.socket, "AF_UNIX", 1, create=True), patch.object(Path, "unlink"), \
                patch.object(r.socket, "socket", return_value=srv), \
                patch.object(r, "read_sock_msg", side_effect=lambda c: next(c.messages)), \
                patch.object(r, "read_pipe_msg", side_effect=acks), \
                patch.object(r, "choose_actions", wraps=r.choose_actions) as choose:
            runs = r.run_paired_crn_batch(parent, frame, (hist, cyc), 0, [0, 2], (45,), m, S,
                                          "fake.sock")
        self.assertEqual([runs[x][0]["seed"] for x in (0, 2)], [45, 45])
        self.assertEqual([hist.actions, cyc.actions], [[1], [1]])
        for trackers in choose.call_args.args[2:4]:
            self.assertEqual([t.actions for t in trackers], [[1, 2], [1, 0]])
        conns[0].sendall.assert_called_once_with(bytes([4, 2]))
        conns[1].sendall.assert_called_once_with(bytes([4, 0]))
        self.assertEqual(len({rng.random() for rng in choose.call_args.kwargs["rngs"]}), 1)

    def test_wrong_hello_or_ack_fails_before_world_claim(self):
        parent = NS(episode_id=2, step_id=4)
        ack = NS(episode_id=2, step_id=4, tag=0, n=2, mode=1, pids=(101, 102))
        expected = {}
        r._register_fork(expected, ack, parent, 0, (99, 100), 1)
        correct = dict(episode_id=2, step_id=4, tag=0, index=1, pid=102, mode=1, seed=100,
                       root_pid=90, parent_pid=90, depth=1, flags=3)
        for key in correct:
            with self.subTest(key=key), self.assertRaises(ValueError):
                r._claim_world(expected, NS(**{**correct, key: -1}), 90, 3)
        self.assertEqual(len(expected), 2)
        r._claim_world(expected, NS(**correct), 90, 3)
        with self.assertRaises(ValueError):
            r._claim_world(expected, NS(**correct), 90, 3)
        ack.pids = (101,)
        with self.assertRaises(ValueError):
            r._register_fork({}, ack, parent, 0, (99, 100), 1)

    def test_illegal_forced_action_rejected_before_record(self):
        for a in (-1, 2, True, 1):
            h, c = Tracker(), Tracker()
            c.active_bans = (1,)
            with self.assertRaises(ValueError):
                r.choose_actions(fake_model(), [NS(n_actions=2, step_id=4)], [h], [c], {},
                                 forced_actions=[a])
            self.assertEqual((h.actions, c.actions), ([], []))

    def test_event_label_uses_button_pos_and_checks_locked_row(self):
        S = dict(vars(schema))
        g = {schema.G.N_SEATS: 1, schema.G.ASCENSION: 10, schema.G.GAME_MODE: 2,
             schema.G.ACT_FLOOR: 2, schema.G.TOTAL_FLOOR: 2, schema.G.EVENT_FLAGS: 2}
        options = np.array([[schema.OptionKind.EVENT_OPTION, 0, 1, 0, 0]])
        actions = np.array([[schema.Verb.CHOOSE_OPTION, 0, schema.Table.OPTIONS, 0]])
        frame = NS(gvals=g, kind=schema.Kind.EVENT, n_actions=1, actions=actions,
                   table={schema.Table.SEATS: np.zeros((1, 10)), schema.Table.OPTIONS: options}.__getitem__)
        vocab = NS(name=lambda *args: "Standard", game_version="v0.114.0")
        c = {"candidate_actions": [{"action_idx": 0, "label": "Event:Opt#1"}]}
        r._validate_decision(c, frame, vocab, S)
        for col, value in ((schema.OptionCol.POS, 0), (schema.OptionCol.FLAGS, schema.OptionFlag.LOCKED)):
            old = options[0, col]
            options[0, col] = value
            with self.assertRaises(ValueError):
                r._validate_decision(c, frame, vocab, S)
            options[0, col] = old
        g[schema.G.ASCENSION] = 9
        with self.assertRaises(ValueError):
            r._validate_decision(c, frame, vocab, S)

    def test_card_action_must_agree_with_id_and_upgrade(self):
        S = dict(vars(schema))
        g = {schema.G.N_SEATS: 1, schema.G.ASCENSION: 10, schema.G.GAME_MODE: 3,
             schema.G.ACT_FLOOR: 2, schema.G.TOTAL_FLOOR: 2}
        actions = np.array([[schema.Verb.PICK_OFFER_CARD, 0, schema.Table.CARDS, 0]])
        cards = np.array([[0, 0, 0, 0, 18, 1]])
        frame = NS(gvals=g, kind=schema.Kind.CARD_REWARD, n_actions=1, actions=actions,
                   table={schema.Table.SEATS: np.zeros((1, 10)), schema.Table.CARDS: cards}.__getitem__)
        vocab = NS(name=lambda cat, idx: "Standard" if cat == "enum:GameMode" else "TEST_CARD",
                   game_version="v0.114.0")
        c = {"candidate_actions": [{"action_idx": 0, "label": "Pick TEST_CARD+"}]}
        r._validate_decision(c, frame, vocab, S)
        cards[0, schema.CardCol.UPGRADE_LEVEL] = 0
        with self.assertRaises(ValueError):
            r._validate_decision(c, frame, vocab, S)


class PairedInference(unittest.TestCase):
    def test_world_alignment_is_order_invariant_but_not_lossy(self):
        first = [row(11, True, 12), row(12, False, 60)]
        second = [row(12, False, 70), row(11, True, 20)]
        p = compare_paired_options(first, second)
        self.assertEqual(p["table_2x2"]["both_win"], 1)
        self.assertEqual(p["table_2x2"]["both_loss"], 1)
        self.assertEqual(p["delta_cur_act_boss_door_hp"], -9)
        self.assertEqual(compare_paired_options(second, first)["delta_cur_act_boss_door_hp"], 9)
        for bad in (second[:1], second * 2, second + [row(13, True)], [row(11, True), row(13, True)],
                    [row(None, True), row(12, False)]):
            with self.assertRaises(ValueError):
                compare_paired_options(first, bad)

    def test_abnormal_is_never_a_death_or_one_sided_drop(self):
        for reason, expected in [(3, "decision_cap"), (4, "combat_turn_cap"), (5, "other_truncation"),
                                 (6, "aborted"), (0, "unverified_terminal")]:
            bad = {**row(1, False), "terminal_reason": reason}
            self.assertEqual(outcome_error(bad), expected)
            aligned, audit = align_option_runs({0: [row(1, True), row(2, False)],
                                                1: [bad, row(2, True)], 2: [row(2, True), row(1, True)]})
            self.assertEqual(audit["invalid_by_option"][1], {expected: 1})
            self.assertEqual([len(rows) for rows in aligned.values()], [1, 1, 1])
            self.assertEqual(summarize_option_runs(aligned[0])["win_rate"], 0)
            with self.assertRaises(ValueError):
                summarize_option_runs([bad])
            with self.assertRaises(ValueError):
                align_option_runs({0: [bad], 1: [row(1, True)]})
        for error in ("step_cap", "unexpected_message_3", "TimeoutError"):
            self.assertEqual(outcome_error({"error": error, "won": None}), error)

    def test_door_denominator_and_signed_headline(self):
        a = [row(1, True, 30), row(2, False)]
        b = [row(1, True, 39), row(2, False, 55)]
        p = dict(compare_paired_options(a, b), a_label="A", b_label="B")
        self.assertEqual(p["n_paired_cur_act_boss_door"], 1)
        self.assertIsNone(p["ci95_cur_act_boss_door_hp"])
        self.assertIsNone(p["delta_act3_boss_door_hp"])
        text = r.headline(p, 0)
        self.assertIn("【B】样本均值较高", text)
        self.assertIn("尚未分清", text)
        self.assertNotIn("持平", text)
        self.assertAlmostEqual(paired_mean_ci([0, 2])[2], 13.7062)
        p.update(delta_win_rate=-0.5, mcnemar_p=0.005)
        self.assertIn("【B】整局胜率较高", r.headline(p, 0))
        self.assertNotIn("整局胜率较高", r.headline(p, 1))

    def test_independent_stages_and_prespecified_pair(self):
        sets = [set(r.stage_seeds(i, j, 2048)) for i in (0, 1, 158018) for j in (1, 2, 3)]
        self.assertEqual(len(set.union(*sets)), 2048 * len(sets))
        for args in ((-1, 1, 1), (0, 0, 1), (0, 1, 0), (0, 1, 2049)):
            with self.assertRaises(ValueError):
                r.stage_seeds(*args)
        summaries = {3: {"wins": 1}, 7: {"wins": 3}, 1: {"wins": 3}}
        self.assertEqual(r.select_primary({}, summaries), [7, 1])
        self.assertEqual(r.select_primary({"primary_pair": [3, 7]}, summaries), [3, 7])
        with self.assertRaises(ValueError):
            r.select_primary({"primary_pair": [1, 1]}, summaries)

    def test_sampling_noise_not_proof_of_policy_flip(self):
        p = dict(a_label="A", b_label="B", delta_win_rate=0.1, mcnemar_p=0.01)
        q = dict(delta_win_rate=-0.03, mcnemar_p=0.80)
        self.assertFalse(r.sensitivity_summary(p, q, 0)["flipped"])
        q["mcnemar_p"] = 0.02
        self.assertTrue(r.sensitivity_summary(p, q, 0)["flipped"])
        self.assertFalse(r.sensitivity_summary(p, q, 1)["flipped"])

    def test_resume_and_aggregate_never_mix_cases(self):
        root = Path("synthetic")
        case = {"case_id": "t", "case_num": 1}
        data = dict(case, options=[{"action_idx": 0}], contract=r.CONTRACT,
                    case_digest=r._case_digest(case, {}))
        path, merged = root / "t.json", root / "referee_all_cases.json"
        files = {path: data, merged: [data]}
        with patch.object(Path, "glob", return_value=list(files)), patch.object(
                Path, "read_text", lambda p, **kw: json.dumps(files[p])):
            self.assertEqual(load_cases(root), [data])
            self.assertEqual(r._read_result(path, case, {}), data)
            with self.assertRaises(ValueError):
                r._read_result(path, case, {"sampling": [21]})
            for changed in (dict(data, case_digest="stale"), dict(data, case_id="other", contract=None)):
                files[path] = changed
                with self.assertRaises(ValueError):
                    load_cases(root)


if __name__ == "__main__":
    unittest.main()
