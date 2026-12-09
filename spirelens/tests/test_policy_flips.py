"""Public reward sensitivity, tested with and without a local Slot-1 checkpoint."""
import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

from attribution import _clone_mutate_global, _clone_mutate_seat, _patch_table_hash
from policy_flips import _rank, _reward_rows, _summarize, _synergy_test, _shiv_pair, verify_reward_flips
from spire.proto import check_frame, parse_frame
from spire.schema import CardCol, G, N_COLS, RelicCol, SeatCol, Table, VarCol, WORD
from spire.vocab import Vocab

LABELS = ["Skip", "Iron Wave", "Cinder", "Ashen Strike"]


def reward():
    with gzip.open(ROOT / "tests/phase2_sample_frames.json.gz", "rt", encoding="utf-8") as f:
        record = json.load(f)["CARD_REWARD"]
    return base64.b64decode(record.get("raw_b64") or record["frame_b64"])


def silent_reward(first_offer="NEUTRALIZE"):
    """Synthetic legal-row fixture, not a Silent run. Keep the public frame's wire layout."""
    v = Vocab.load(ROOT / "vocab/vocab.json")
    catalog = json.loads((ROOT / "vocab/catalog.json").read_bytes())["categories"]
    buf = bytearray(reward())
    f = parse_frame(bytes(buf), verify_hashes=True)

    def put(t, row, col, value):
        struct.pack_into("<i", buf, WORD * (f.offsets[t] + N_COLS[t] * row + col), value)

    def var(i, name, value):
        put(Table.VARS, i, VarCol.VAR_ID, v.id("var_name", name))
        for col in (VarCol.SHOWN, VarCol.BASE, VarCol.ENCHANTED):
            put(Table.VARS, i, col, value)

    put(Table.SEATS, 0, SeatCol.CHARACTER_ID, v.id("character", "SILENT"))
    put(Table.RELICS, 0, RelicCol.RELIC_ID, v.id("relic", "RING_OF_THE_SNAKE"))
    var(9, "Cards", 2)
    for row, cid in enumerate(("CLOAK_AND_DAGGER", "DEFEND_SILENT", "STRIKE_SILENT",
                               first_offer, "ACCURACY", "HIDDEN_DAGGERS"), 1):
        key = v.id("card", cid)
        info = catalog["card"][str(key)][0]
        put(Table.CARDS, row, CardCol.CARD_ID, key)
        put(Table.CARDS, row, CardCol.ENERGY_COST, info["energy_cost"])
        card = f.table(Table.CARDS)[row]
        names = sorted(info["printed_vars"], key=lambda n: v.id("var_name", n))
        assert len(names) == int(card[CardCol.VAR_CNT])
        for k, name in enumerate(names):
            var(int(card[CardCol.VAR_OFF]) + k, name, info["vars"][name]["base"])
    for table in (Table.SEATS, Table.CARDS, Table.RELICS, Table.VARS):
        _patch_table_hash(buf, int(table))
    check_frame(parse_frame(bytes(buf), verify_hashes=True))
    return bytes(buf), v


class FlipContracts(unittest.TestCase):
    def test_nonmonotone_single_point_and_true_runner_up(self):
        # At HP 3 row 2 beats row 1, not the original winner (row 3).
        pts = {1: (2, 3, .08), 2: (3, 1, .08), 3: (2, 1, .002),
               4: (3, 1, .05), 5: (3, 1, .02)}
        got = _summarize(pts, 4, range(4), LABELS, False)
        self.assertEqual(got["nearest"]["runner_up_idx"], 1)
        self.assertEqual(got["nearest"]["gap_pp"], .2)
        self.assertEqual(got["nearest"]["hp"], 3)
        self.assertTrue(got["nearest"]["single_point"])
        self.assertTrue(got["nearest"]["close"])
        self.assertEqual(got["candidates"][2]["ranges"], [[1, 1], [3, 3]])
        self.assertEqual(got["candidates"][3]["ranges"], [[2, 2], [4, 5]])
        self.assertFalse(got["candidates"][0]["ranges"])

    def test_unchanged_and_tied(self):
        pts = {1: (0, 1, .05), 2: (0, 1, 0), 3: (0, 1, .01)}
        got = _summarize(pts, 2, range(2), LABELS, True)
        self.assertIsNone(got["nearest"])
        self.assertEqual(got["status"], "unchanged")
        self.assertIn("near tie", got["summary"])
        self.assertEqual(got["candidates"][0]["ranges"], [[1, 3]])

    def test_rank_preserves_policy_order_and_mask(self):
        acts = [{"row": r, "prob": .5, "banned": r == 0} for r in (1, 2, 0)]
        self.assertEqual(_rank(acts, 3), [(1, .5), (2, .5)])
        with self.assertRaises(ValueError):
            _rank(acts[:2], 3)
        with self.assertRaises(ValueError):
            _rank(acts[:2] + [acts[0]], 3)

    def test_reward_guards(self):
        v = Vocab.load(ROOT / "vocab/vocab.json")
        raw = reward()
        self.assertEqual(_reward_rows(parse_frame(raw), v), [0, 1, 2, 3])
        for field, value in [(G.N_SEATS, 2), (G.IN_COMBAT, 1), (G.GAME_MODE, 4), (G.ASCENSION, 8)]:
            self.assertFalse(_reward_rows(_clone_mutate_global(raw, field, value), v))
        self.assertEqual(verify_reward_flips(None, "g", raw, None, LABELS)["status"], "unavailable")

    def test_controlled_shiv_copies_only_change_counts_and_checksums(self):
        raw, vocab = silent_reward()
        original = parse_frame(raw)
        rows = _reward_rows(original, vocab)
        baseline = [(0, .45), (3, .25), (2, .20), (1, .10)]
        results = [[(2, .55), (0, .20), (1, .15), (3, .10)], baseline]
        probes = []

        def probe(payload):
            near = parse_frame(payload, verify_hashes=True)
            check_frame(near)
            self.assertEqual(near.gvals, original.gvals)
            expect = len(probes) * 2 + 1
            for table in Table:
                expected = original.table(table).copy()
                if table == Table.CARDS:
                    expected[expect, CardCol.COUNT] += 1
                if table == Table.SEATS:
                    expected[0, SeatCol.DECK_COUNT] += 1
                self.assertTrue((near.table(table) == expected).all(), table)
            probes.append(payload)
            return results[len(probes) - 1]

        test = _synergy_test(original, vocab, rows, baseline, probe, False,
                             lambda cid, level: "斗篷与匕首" if cid == "CLOAK_AND_DAGGER" else "打击")
        self.assertEqual(len(probes), 2)
        self.assertEqual(test["action_idx"], 2)
        self.assertEqual(test["source_card_id"], "CLOAK_AND_DAGGER")
        self.assertEqual(test["control_card_id"], "STRIKE_SILENT")
        self.assertEqual([test[k]["rank"] for k in ("baseline", "with_source", "with_control")], [3, 1, 3])
        self.assertIn("斗篷与匕首", test["summary"])
        self.assertIn("输入复算", test["summary"])
        self.assertIn("不能据此推断动机", test["details"])
        self.assertEqual(raw, original.payload)
        self.assertIsNone(_shiv_pair(parse_frame(reward()), vocab, rows))
        changed = _clone_mutate_seat(raw, SeatCol.DECK_COUNT, 12)
        self.assertIsNone(_shiv_pair(changed, vocab, rows))
        with self.assertRaisesRegex(ValueError, "unavailable"):
            _synergy_test(original, vocab, rows, [(0, .8), (1, .2)], probe, False)
        self.assertEqual(len(probes), 2)

    def test_tiny_shares_do_not_collapse_to_zero(self):
        raw, vocab = silent_reward()
        frame = parse_frame(raw)
        rank = lambda p: [(3, 1 - p), (2, p)]
        answers = iter([rank(.000435), rank(.00000002)])
        result = _synergy_test(frame, vocab, _reward_rows(frame, vocab), rank(.000327),
                               lambda payload: next(answers), True)
        self.assertIn("0.033% / 0.043% / <0.001%", result["details"])
        self.assertGreater(result["with_control"]["share"], 0)

    def test_unsupported_shiv_and_control_edits_suppressed(self):
        raw, vocab = silent_reward()
        f = parse_frame(raw)
        rows = _reward_rows(f, vocab)

        def change(*edits):
            buf = bytearray(raw)
            for index, column, value in edits:
                offset = (f.offsets[Table.CARDS] + index * N_COLS[Table.CARDS] + column) * WORD
                struct.pack_into("<i", buf, offset, value)
            _patch_table_hash(buf, int(Table.CARDS))
            return parse_frame(bytes(buf), verify_hashes=True)

        for unsupported in (change((1, CardCol.ENCHANT_ID, 4)), change((1, CardCol.UPGRADE_LEVEL, 9)),
                            change((5, CardCol.ENCHANT_ID, 4)), change((5, CardCol.UPGRADE_LEVEL, 2)),
                            change((3, CardCol.UPGRADE_LEVEL, 1), (2, CardCol.UPGRADE_LEVEL, 1)),
                            change((4, CardCol.CARD_ID, vocab.id("card", "ACCURACY")))):
            self.assertIsNone(_shiv_pair(unsupported, vocab, rows))
        self.assertEqual(_shiv_pair(change((3, CardCol.UPGRADE_LEVEL, 1)), vocab, rows)[2][0], "DEFEND_SILENT")

    def test_clean_removals_have_no_phantom_entities(self):
        from frame_mutator import (
            assert_no_phantom_entities,
            clear_owned_potions,
            remove_deck_card_by_id,
            remove_relic_by_id,
        )
        raw = reward()
        f0 = parse_frame(raw, verify_hashes=True)
        relics0 = f0.table(Table.RELICS)
        self.assertGreater(len(relics0), 0)
        rid0 = int(relics0[0, RelicCol.RELIC_ID])
        mut_r_bytes = remove_relic_by_id(raw, rid0)
        self.assertIsNotNone(mut_r_bytes)
        mut_r = parse_frame(mut_r_bytes, verify_hashes=True)
        check_frame(mut_r)
        assert_no_phantom_entities(mut_r)
        self.assertEqual(len(mut_r.table(Table.RELICS)), len(relics0) - 1)
        # Deck card removal cleanly decrements or deletes removable row without ZONE=0, and rejects Eternal cards
        from spire.schema import Zone
        from frame_mutator import is_eternal_card_row, remove_deck_cards
        cards0 = f0.table(Table.CARDS)
        eternal_rows = [
            i for i in range(len(cards0))
            if int(cards0[i, CardCol.ZONE]) == int(Zone.DECK) and is_eternal_card_row(cards0[i])
        ]
        if eternal_rows:
            with self.assertRaises(ValueError):
                remove_deck_cards(raw, eternal_rows[0], count=1)
            self.assertIsNone(remove_deck_card_by_id(raw, int(cards0[eternal_rows[0], CardCol.CARD_ID]), count=1))
        deck_rows = [
            i for i in range(len(cards0))
            if int(cards0[i, CardCol.ZONE]) == int(Zone.DECK)
            and int(cards0[i, CardCol.COUNT]) == 1
            and not is_eternal_card_row(cards0[i])
        ]
        self.assertTrue(deck_rows)
        cid1 = int(cards0[deck_rows[0], CardCol.CARD_ID])
        mut_c_bytes = remove_deck_card_by_id(raw, cid1, count=1)
        self.assertIsNotNone(mut_c_bytes)
        mut_c = parse_frame(mut_c_bytes, verify_hashes=True)
        check_frame(mut_c)
        assert_no_phantom_entities(mut_c)
        self.assertEqual(len(mut_c.table(Table.CARDS)), len(cards0) - 1)
        self.assertEqual(int(mut_c.table(Table.SEATS)[0, SeatCol.DECK_COUNT]), int(f0.table(Table.SEATS)[0, SeatCol.DECK_COUNT]) - 1)
        # Potions clear returns None when empty (no crash)
        self.assertIsNone(clear_owned_potions(raw))

    def test_controlled_probes_strictly_single_card(self):
        from advisor_explain import extract_action_identities
        from frame_mutator import load_card_catalog
        from policy_flips import _build_controlled_probes

        v = Vocab.load(ROOT / "vocab/vocab.json")
        catalog_cards = load_card_catalog(ROOT / "vocab")
        for raw_fixture in (reward(), silent_reward()[0], silent_reward("POISONED_STAB")[0]):
            fr = parse_frame(raw_fixture, verify_hashes=True)
            rows = _reward_rows(fr, v)
            base_ids = extract_action_identities(fr, v)
            for en in (False, True):
                probes, _ = _build_controlled_probes(raw_fixture, fr, v, catalog_cards, base_ids, rows, en=en)
                self.assertTrue(probes)
                for p in probes:
                    if p["group"].startswith("deck_") or p["group"] in ("producer_swap", "upgrade_deck"):
                        lbl = p["label"]
                        self.assertNotIn("2 张", lbl, p)
                        self.assertNotIn("2张", lbl, p)
                        self.assertNotIn("+2 ", lbl, p)
                        self.assertNotIn("replace 2 ", lbl, p)


@unittest.skipUnless(os.environ.get("SPIRELENS_TEST_POLICY"), "set SPIRELENS_TEST_POLICY to SpireAdvisor/models")
class RealRewardReplay(unittest.TestCase):
    def test_accuracy_margins_against_poison_and_skip(self):
        """Replay the eight CPU contrasts without assuming deck or action row order."""
        import torch
        from spire.schema import ActionCol, OptionCol, Verb, Zone
        from policy_flips import _copy_deck_row
        from spirelens_server import OptionalPolicySlot

        ref = json.loads((ROOT / "tests/reward_margins.json").read_bytes())
        source = Path(os.environ["SPIRELENS_TEST_POLICY"])
        ckpt = source / ref["model"] if source.is_dir() else source
        if ckpt.name != ref["model"] or not ckpt.is_file():
            self.skipTest("requires the v2.2 Silent reference policy")
        self.assertEqual(hashlib.sha256(ckpt.read_bytes()).hexdigest(), ref["model_sha256"])
        raw, vocab = silent_reward("POISONED_STAB")
        self.assertEqual(hashlib.sha256(raw).hexdigest(), ref["frame_sha256"])
        base = parse_frame(raw, verify_hashes=True)
        cards = base.table(Table.CARDS)
        deck = {vocab.name("card", int(c[CardCol.CARD_ID])): i
                for i, c in enumerate(cards) if c[CardCol.ZONE] == Zone.DECK}
        self.assertEqual({name: int(cards[i, CardCol.COUNT]) for name, i in deck.items()},
                         ref["base_deck"])
        size = sum(ref["base_deck"].values())
        self.assertEqual(len(ref["rows"]), 8)
        self.assertEqual(len({tuple(r["added"]) for r in ref["rows"]}), 8)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(3)
        slot = OptionalPolicySlot(ckpt, ROOT / "vocab", device="cpu")
        for number, case in enumerate(ref["rows"]):
            with self.subTest(added=case["added"]):
                frame = base
                for name in case["added"]:
                    frame = parse_frame(_copy_deck_row(frame, deck[name]), verify_hashes=True)
                self.assertEqual(frame.table(Table.SEATS)[0, SeatCol.DECK_COUNT],
                                 size + len(case["added"]))
                labels = {}
                for i in _reward_rows(frame, vocab):
                    action = frame.actions[i]
                    src = int(action[ActionCol.SRC_ROW])
                    if action[ActionCol.VERB] == Verb.PICK_OFFER_CARD:
                        cid = frame.table(Table.CARDS)[src, CardCol.CARD_ID]
                        labels[i] = vocab.name("card", int(cid))
                    else:
                        self.assertEqual(action[ActionCol.VERB], Verb.CHOOSE_OPTION)
                        opt = frame.table(Table.OPTIONS)[src, OptionCol.KEY_ID]
                        labels[i] = vocab.name("card_reward_alt", int(opt))
                self.assertCountEqual(labels.values(), case["policy_percent"])
                key = f"synthetic-margin-{number}"
                out = slot.infer_single(key, frame.payload, frame, "SILENT")
                self.assertTrue(out["ok"], out.get("error"))
                self.assertIsNone(slot.engine.games[key].last_response["ux_guard_event"])
                self.assertCountEqual([a["row"] for a in out["actions"]], labels.keys())
                self.assertFalse(any(a["banned"] for a in out["actions"]))
                self.assertEqual(labels[out["top_action_idx"]], "POISONED_STAB")
                self.assertEqual(labels[out["actions"][-1]["row"]], "ACCURACY")
                z = {}
                for a in out["actions"]:
                    name = labels[a["row"]]
                    z[name] = a["logit"]
                    self.assertAlmostEqual(a["prob"], case["policy_percent"][name] / 100,
                                           delta=1e-5)
                for a, b, metric in (
                    ("POISONED_STAB", "ACCURACY", "poison_minus_accuracy"),
                    ("POISONED_STAB", "SKIP", "poison_minus_skip"),
                    ("ACCURACY", "SKIP", "accuracy_minus_skip"),
                    ("HIDDEN_DAGGERS", "ACCURACY", "hidden_minus_accuracy"),
                ):
                    self.assertAlmostEqual(z[a] - z[b], case[metric], delta=1e-4, msg=metric)

    def test_runtime_poison_comparison_and_history(self):
        from spirelens_server import SpireLensRuntime
        source = Path(os.environ["SPIRELENS_TEST_POLICY"])
        if source.is_dir():
            source = source / "SILENT-s59r4-h18-v244774-ema.pt"
        if not source.is_file() or not source.name.startswith("SILENT-"):
            self.skipTest("requires a Silent checkpoint")
        rt = SpireLensRuntime(ROOT / "vocab", [ROOT / "models/RadarNet_v21_SILENT.pt"],
                              policy_ckpt=source, policy_device="cpu")
        raw, _ = silent_reward("POISONED_STAB")
        header = dict(op="infer", id=8, game="synthetic-poison", lang="zh", wishlist=False,
                      attribution=True, defer_attribution=True)
        first = rt.handle_request(header, raw)
        self.assertTrue(first["ok"] and first["attribution_pending"])
        with patch("policy_flips._TIME_LIMIT", 120):
            final = rt.handle_request(dict(op="attribution", id=8, game=header["game"]), b"")
        rat = final["rationale"]
        self.assertEqual(first["rationale"]["pick_history"], rat["pick_history"])
        self.assertIn("79", rat["pick_history"]["summary"])
        self.assertEqual(rat["comparison"]["preferred_action"], final["policy"]["top_action_idx"])
        self.assertIn(2, [rat["comparison"][k] for k in ("preferred_action", "focus_action")])
        self.assertEqual(rat["policy_flips"]["synergy_test"]["action_idx"], 2)
        self.assertNotIn("未找到", next(c for c in rat["choices"] if c["card_id"] == "ACCURACY")["fit"])

    def test_real_silent_model_on_synthetic_reward(self):
        import torch
        from spirelens_server import OptionalPolicySlot
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(4)
        source = Path(os.environ["SPIRELENS_TEST_POLICY"])
        name = "SILENT-s59r4-h18-v244774-ema.pt"
        ckpt = source / name if source.is_dir() else source
        if ckpt.name != name or not ckpt.is_file():
            self.skipTest("requires the v2.2 Silent reference policy")
        slot = OptionalPolicySlot(ckpt, ROOT / "vocab", device="cpu")
        raw, _ = silent_reward()
        labels = ["Skip", "Neutralize", "Accuracy", "Hidden Daggers"]
        pol = slot.infer_single("synthetic", raw, parse_frame(raw), "SILENT")
        state = slot.engine.games["synthetic"]
        prior = (state.pending_frame, state.pending_sample, state.last_response)
        guard = slot.engine.ux_guard.stats.as_dict()
        with patch("policy_flips._TIME_LIMIT", 120):
            verified = verify_reward_flips(slot, "synthetic", raw, pol, labels, lang="en")
        self.assertEqual(verified["tested"], 80)
        test = verified["synergy_test"]
        self.assertEqual(test["baseline"]["top_action_idx"], pol["top_action_idx"])
        self.assertEqual(test["action_idx"], 2)
        self.assertIn("Input replay", test["summary"])
        self.assertIn("Cloak And Dagger", test["summary"])
        self.assertIn("Strike", test["summary"])
        self.assertEqual(guard, slot.engine.ux_guard.stats.as_dict())
        for attr, original in zip(("pending_frame", "pending_sample", "last_response"), prior):
            self.assertIs(getattr(state, attr), original)
        self.assertEqual(state.pending_frame.payload, raw)
        # A failed optional deck copy must leave the same verified HP segments.
        with patch("policy_flips._TIME_LIMIT", 120), patch("policy_flips._copy_deck_row", side_effect=ValueError):
            missing = verify_reward_flips(slot, "synthetic", raw, pol, labels, lang="en")
        self.assertNotIn("synergy_test", missing)
        self.assertEqual({k: v for k, v in verified.items() if k != "synergy_test"}, missing)
        json.dumps(verified, allow_nan=False)

    def test_all_hp_and_relic_points_leave_live_session_untouched(self):
        import torch
        from spirelens_server import OptionalPolicySlot
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(4)
        source = Path(os.environ["SPIRELENS_TEST_POLICY"])
        name = "IRONCLAD-s49r4-h18-v97070-ema.pt"
        ckpt = source / name if source.is_dir() else source
        if ckpt.name != name or not ckpt.is_file():
            self.skipTest("requires the v2.2 Ironclad reference policy")
        slot = OptionalPolicySlot(ckpt, ROOT / "vocab", device="cpu")
        raw = reward()
        frame = parse_frame(raw)
        pol = slot.infer_single("g", raw, frame, "IRONCLAD")
        eng = slot.engine
        st = eng.games["g"]
        guard = eng.ux_guard.stats.as_dict()
        live_frame, live_sample, live_response = st.pending_frame, st.pending_sample, st.last_response
        cycle_before = (st.cycle.observed, st.cycle.active_bans, set(st.cycle._seen_card_rewards))

        def verify(data=raw, result=pol):
            return verify_reward_flips(slot, "g", data, result, LABELS)

        self.assertEqual(verify(_clone_mutate_seat(raw, SeatCol.HP, 2).payload)["reason"], "stale")
        with patch("policy_flips._TIME_LIMIT", 0):
            self.assertEqual(verify()["reason"], "timeout")
        with patch("policy_flips._TIME_LIMIT", 120):
            # Exercise all 160 single-frame forwards even on a slow CI machine.
            result = verify()
        self.assertEqual(result["tested"], 80)
        self.assertEqual(result["current_action_idx"], 3)
        self.assertEqual(result["nearest"]["hp"], 22)
        self.assertEqual(result["nearest"]["adjacent_hp"], 23)
        self.assertIn(23, result["close_hp"])
        self.assertEqual([c["ranges"] for c in result["candidates"]], [[], [[1, 22]], [], [[23, 80]]])
        alt = result["without_conch"]
        # Clean schema-valid relic row deletion (zero phantom ZONE=0 token) raises Iron Wave threshold 22 -> 46 HP
        # without falsely flipping the HP=59 choice to Iron Wave (old phantom ZONE=0 artifact gave 67 HP).
        self.assertEqual(alt["current_action_idx"], 3)
        self.assertEqual([c["ranges"] for c in alt["candidates"]], [[], [[1, 46]], [], [[47, 80]]])
        json.dumps(result, allow_nan=False)
        self.assertIs(st.pending_frame, live_frame)
        self.assertIs(st.pending_sample, live_sample)
        self.assertIs(st.last_response, live_response)
        self.assertEqual(eng.ux_guard.stats.as_dict(), guard)
        self.assertEqual(cycle_before, (st.cycle.observed, st.cycle.active_bans, set(st.cycle._seen_card_rewards)))
        self.assertEqual(set(eng.games), {"g"})
        # Even the same game name and frame bytes cannot resurrect a pre-reset probe.
        slot.reset_game("g")
        slot.infer_single("g", raw, frame, "IRONCLAD")
        self.assertEqual(verify()["reason"], "stale")

    def test_cross_bucket_batch_matches_single_frame(self):
        """Regression for sort=True cross-bucket logit swap at 96->97 token boundary."""
        import torch
        from frame_mutator import add_deck_cards
        from spirelens_server import OptionalPolicySlot

        source = Path(os.environ["SPIRELENS_TEST_POLICY"])
        ckpt = source / "SILENT-s59r4-h18-v244774-ema.pt" if source.is_dir() else source
        if ckpt.name != "SILENT-s59r4-h18-v244774-ema.pt" or not ckpt.is_file():
            self.skipTest("requires the v2.2 Silent reference policy")
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(4)
        slot = OptionalPolicySlot(ckpt, ROOT / "vocab", device="cpu")
        tok = slot.engine.model.tok
        raw_s, vocab = silent_reward("POISONED_STAB")
        catalog = json.loads((ROOT / "vocab/catalog.json").read_bytes())["categories"]["card"]
        all_silent = [
            vocab.name("card", int(k))
            for k, lvs in catalog.items()
            if lvs and lvs[0].get("pool") == "SILENT_CARD_POOL"
        ]
        cur = raw_s
        raw_96 = None
        for cid in all_silent:
            if cid in ("BLADE_DANCE", "CLOAK_AND_DAGGER", "STRIKE_SILENT", "DEFEND_SILENT",
                       "ACCURACY", "POISONED_STAB", "HIDDEN_DAGGERS", "INFINITE_BLADES", "ACROBATICS"):
                continue
            try:
                cur = add_deck_cards(cur, vocab, catalog, [(cid, 0, 1)])
            except Exception:
                continue
            if int(tok.encode(parse_frame(cur)).counts[0]) == 96:
                raw_96 = cur
                break
        self.assertIsNotNone(raw_96, "failed to construct 96-token boundary frame")
        labels = ["Skip", "Poisoned Stab", "Accuracy", "Hidden Daggers"]
        pol = slot.infer_single("bucket96", raw_96, parse_frame(raw_96, verify_hashes=True), "SILENT")
        with patch("policy_flips._TIME_LIMIT", 120):
            batched = verify_reward_flips(slot, "bucket96", raw_96, pol, labels, lang="en")
        with patch("policy_flips._TIME_LIMIT", 120), patch("policy_flips._BATCH_CHUNK", 1):
            single = verify_reward_flips(slot, "bucket96", raw_96, pol, labels, lang="en")
        self.assertEqual(len(batched["probes"]), len(single["probes"]))
        self.assertGreaterEqual(len(batched["probes"]), 16)
        for bi, si in zip(batched["probes"], single["probes"]):
            self.assertEqual(bi["id"], si["id"])
            for k in bi["per_action"]:
                self.assertEqual(bi["per_action"][k]["outcome"], si["per_action"][k]["outcome"], bi["id"])
                self.assertAlmostEqual(bi["per_action"][k]["delta_d_a_b"], si["per_action"][k]["delta_d_a_b"], delta=1e-4, msg=bi["id"])


if __name__ == "__main__":
    unittest.main()
