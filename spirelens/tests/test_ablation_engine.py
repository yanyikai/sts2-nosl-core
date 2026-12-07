"""Unit and real-model tests for FrameMutator v2 and unified AblationEngine."""
from __future__ import annotations

import base64
import gzip
import json
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

import ablation_engine as ae
import frame_mutator as fm
from spire.proto import check_frame, parse_frame
from spire.schema import (
    ActionCol,
    CreatureCol,
    CreatureKind,
    IntentCol,
    ItemZone,
    MapNodeCol,
    MapNodeFlag,
    MapNodeState,
    OptionCol,
    OptionFlag,
    OptionKind,
    PotionCol,
    SeatCol,
    Table,
    Verb,
)
from spire.vocab import Vocab


def load_samples() -> dict[str, bytes]:
    with gzip.open(ROOT / "tests/phase2_sample_frames.json.gz", "rt", encoding="utf-8") as f:
        data = json.load(f)
    return {k: base64.b64decode(v.get("raw_b64") or v["frame_b64"]) for k, v in data.items()}


class FrameMutatorV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vocab = Vocab.load(ROOT / "vocab/vocab.json")
        cls.catalog = fm.load_card_catalog(ROOT / "vocab")
        cls.samples = load_samples()

    def test_shop_legality_rebuild_and_purchase_simulation(self):
        raw = self.samples["SHOP"]
        f0 = parse_frame(raw, verify_hashes=True)
        gold0 = int(f0.table(Table.SEATS)[0, SeatCol.GOLD])
        opts0 = f0.table(Table.OPTIONS)
        # Find an unaffordable stocked item (e.g., GOLD_AXE at price > gold0)
        unaff = [
            oi for oi in range(len(opts0))
            if int(opts0[oi, OptionCol.KIND]) == int(OptionKind.SHOP_ENTRY)
            and (int(opts0[oi, OptionCol.FLAGS]) & int(OptionFlag.STOCKED))
            and not (int(opts0[oi, OptionCol.FLAGS]) & int(OptionFlag.AFFORDABLE))
            and int(opts0[oi, OptionCol.PRICE]) > gold0
        ]
        self.assertTrue(unaff)
        target_oi = unaff[0]
        target_price = int(opts0[target_oi, OptionCol.PRICE])

        # Raising gold to target_price must mark it AFFORDABLE and add CHOOSE_OPTION to ACTIONS!
        rich = fm.rebuild_shop_legality(raw, self.vocab, new_gold=target_price)
        f_rich = parse_frame(rich, verify_hashes=True)
        check_frame(f_rich)
        fm.assert_no_phantom_entities(f_rich)
        self.assertEqual(int(f_rich.table(Table.SEATS)[0, SeatCol.GOLD]), target_price)
        self.assertTrue(int(f_rich.table(Table.OPTIONS)[target_oi, OptionCol.FLAGS]) & int(OptionFlag.AFFORDABLE))
        rich_shop_rows = {
            int(a[ActionCol.SRC_ROW])
            for a in f_rich.table(Table.ACTIONS)
            if int(a[ActionCol.VERB]) == int(Verb.CHOOSE_OPTION) and int(a[ActionCol.SRC_TABLE]) == int(Table.OPTIONS)
        }
        self.assertIn(target_oi, rich_shop_rows)

        # Marking it sold must clear STOCKED & AFFORDABLE and remove its action!
        sold = fm.rebuild_shop_legality(rich, self.vocab, sold_option_rows={target_oi})
        f_sold = parse_frame(sold, verify_hashes=True)
        check_frame(f_sold)
        self.assertFalse(int(f_sold.table(Table.OPTIONS)[target_oi, OptionCol.FLAGS]) & int(OptionFlag.STOCKED))
        sold_shop_rows = {
            int(a[ActionCol.SRC_ROW])
            for a in f_sold.table(Table.ACTIONS)
            if int(a[ActionCol.VERB]) == int(Verb.CHOOSE_OPTION) and int(a[ActionCol.SRC_TABLE]) == int(Table.OPTIONS)
        }
        self.assertNotIn(target_oi, sold_shop_rows)

        # Simulate executing a purchase of an affordable item!
        aff_acts = [
            int(a[ActionCol.SRC_ROW])
            for a in f0.table(Table.ACTIONS)
            if int(a[ActionCol.VERB]) == int(Verb.CHOOSE_OPTION) and int(a[ActionCol.SRC_TABLE]) == int(Table.OPTIONS)
        ]
        self.assertTrue(aff_acts)
        buy_oi = aff_acts[0]
        buy_price = int(opts0[buy_oi, OptionCol.PRICE])
        after_buy = fm.simulate_shop_purchase(raw, self.vocab, self.catalog, buy_oi)
        f_after = parse_frame(after_buy, verify_hashes=True)
        check_frame(f_after)
        fm.assert_no_phantom_entities(f_after)
        self.assertEqual(int(f_after.table(Table.SEATS)[0, SeatCol.GOLD]), gold0 - buy_price)
        self.assertFalse(int(f_after.table(Table.OPTIONS)[buy_oi, OptionCol.FLAGS]) & int(OptionFlag.STOCKED))

    def test_add_and_clear_owned_potion_roundtrip(self):
        raw = self.samples["MAP"]
        f0 = parse_frame(raw, verify_hashes=True)
        n_pots0 = len(f0.table(Table.POTIONS))
        n_acts0 = int(f0.n_actions)
        added = fm.add_owned_potion(raw, self.vocab, "BLOCK_POTION")
        f_add = parse_frame(added, verify_hashes=True)
        check_frame(f_add)
        fm.assert_no_phantom_entities(f_add)
        self.assertEqual(len(f_add.table(Table.POTIONS)), n_pots0 + 1)
        self.assertEqual(int(f_add.n_actions), n_acts0 + 1)
        cleared = fm.clear_owned_potions(added)
        self.assertIsNotNone(cleared)
        f_clr = parse_frame(cleared, verify_hashes=True)
        check_frame(f_clr)
        fm.assert_no_phantom_entities(f_clr)
        self.assertEqual(len(f_clr.table(Table.POTIONS)), 0)

    def test_map_node_type_and_combat_state_mutations(self):
        # Map node mutation on unvisited non-boss node
        raw_map = self.samples["MAP"]
        fm_map = parse_frame(raw_map, verify_hashes=True)
        nodes = fm_map.table(Table.MAP_NODES)
        cand = next(
            i for i in range(len(nodes))
            if int(nodes[i, MapNodeCol.STATE]) != int(MapNodeState.VISITED)
            and not (int(nodes[i, MapNodeCol.FLAGS]) & (int(MapNodeFlag.BOSS) | int(MapNodeFlag.SECOND_BOSS)))
        )
        mut_map = fm.mutate_map_node_type(raw_map, self.vocab, cand, "Monster")
        f_mm = parse_frame(mut_map, verify_hashes=True)
        check_frame(f_mm)
        self.assertEqual(self.vocab.name("enum:MapPointType", int(f_mm.table(Table.MAP_NODES)[cand, MapNodeCol.POINT_TYPE])), "Monster")

        # Combat state mutation (player HP + energy + enemy HP + intent damage)
        raw_c = self.samples["COMBAT"]
        fc = parse_frame(raw_c, verify_hashes=True)
        creatures = fc.table(Table.CREATURES)
        enemy_row = next(i for i in range(len(creatures)) if int(creatures[i, CreatureCol.KIND]) == int(CreatureKind.ENEMY))
        mut_c = fm.mutate_combat_state(raw_c, player_hp=15, player_energy=4, enemy_row=enemy_row, enemy_hp=5)
        f_mc = parse_frame(mut_c, verify_hashes=True)
        check_frame(f_mc)
        self.assertEqual(int(f_mc.table(Table.SEATS)[0, SeatCol.HP]), 15)
        self.assertEqual(int(f_mc.table(Table.SEATS)[0, SeatCol.ENERGY]), 4)
        self.assertEqual(int(f_mc.table(Table.CREATURES)[enemy_row, CreatureCol.HP]), 5)


class AblationEvidenceTests(unittest.TestCase):
    """Synthetic decisions with deliberately non-monotone and incomplete evidence."""

    class Scorer(ae.VerifiedReplayScorer):
        def __init__(self, switches, single_switches=None):
            super().__init__(None, "test", b"original", None)
            self.switches = switches
            self.single_switches = switches if single_switches is None else single_switches
            self.base_scored = self.result(False)
            self.singles = []

        @staticmethod
        def result(switch):
            import numpy as np

            i = int(switch)
            return ae.ScoredFrame(
                b"", None, np.array([1-i, i]), np.array([1-i, i]), set(),
                [(i, 1.0), (1-i, 0.0)], [], {"A": 0, "B": 1}, {0: "A", 1: "B"},
            )

        def score_batch(self, raws):
            self.n_forwards += 1
            return [self.result(int(raw) in self.switches) for raw in raws]

        def score_single(self, raw):
            self.n_forwards += 1
            self.singles.append(int(raw))
            return self.result(int(raw) in self.single_switches)

    def report(self, scorer, boundaries=(), probes=()):
        return ae.build_unified_ablation_report(
            screen_kind="CARD_REWARD", scorer=scorer, action_labels=["A", "B"],
            focus_idx=1, boundaries=list(boundaries), probes=list(probes), combo_flips=[],
        )

    def search(self, scorer, current=9, high=9, invalid=()):
        def mutate(n):
            if n in invalid:
                raise ValueError("invalid frame")
            return str(n).encode()

        return ae.binary_search_threshold(scorer, mutate, current, 1, high, a_key="A", action_labels=["A", "B"])

    def test_isolated_switch_reports_two_points_without_an_interval(self):
        for value, current, adjacent in [(5, 9, 6), (6, 9, 7), (6, 1, 5)]:
            with self.subTest(value=value, current=current):
                scorer = self.Scorer({value})
                pair, = self.search(scorer, current)
                self.assertEqual((pair["threshold"], pair["adjacent_keep"]), (value, adjacent))
                self.assertEqual(scorer.singles, [value, adjacent])
                for dim in ("hp", "price", "gold", "var_cost", "intent_dmg"):
                    r = self.report(scorer, [dict(pair, dim=dim, item_label="C")])
                    self.assertEqual(r["verdict_kind"], "flipped_single")
                    for msg in (r["summary_zh"], r["summary_en"]):
                        self.assertNotRegex(msg, r"≤|≥|<=|>=")
                        self.assertIn(str(value), msg)
                        self.assertIn(str(adjacent), msg)
                        self.assertIn("[B]", msg)
                        self.assertIn("[A]", msg)

    def test_no_data_or_control_only_is_unavailable(self):
        scorer = self.Scorer(set())
        for probes in ([], [{"is_control": True, "flipped": True}]):
            r = self.report(scorer, probes=probes)
            self.assertEqual(r["status"], "unavailable")
            self.assertEqual(r["reason"], "no_valid_probes")
            self.assertEqual(r["coverage"]["tested"], 0)
        r = self.report(scorer, self.search(scorer, invalid=range(1, 9)))
        self.assertEqual(r["status"], "unavailable")
        self.assertEqual(r["coverage"]["failed"], 8)

    def test_no_switch_at_sampled_points_does_not_imply_lock(self):
        scorer = self.Scorer({6})  # 6 is between the sparse anchors 5 and 9
        r = self.report(scorer, self.search(scorer, current=17, high=17, invalid={1}))
        self.assertEqual(r["coverage"]["tested"], 3)
        self.assertEqual(r["coverage"]["failed"], 1)
        self.assertEqual(r["verdict_kind"], "no_flip_observed")
        self.assertNotIn("锁定", r["summary_zh"])
        self.assertNotIn("locked", r["summary_en"].lower())

    def test_missing_midpoint_or_disagreement_never_yields_a_boundary(self):
        for invalid, singles in [({6}, {5}), (set(), {5, 6}), (set(), set())]:
            with self.subTest(invalid=invalid, singles=singles):
                scorer = self.Scorer({5}, singles)
                r = self.report(scorer, self.search(scorer, invalid=invalid))
                self.assertEqual(r["boundaries"], [])
                self.assertEqual(r["status"], "unavailable")
                self.assertEqual(r["reason"], "unverified_switch")
                self.assertGreater(r["coverage"]["failed"], 0)

    def test_failed_discrete_probe_cannot_turn_into_a_lock(self):
        scorer = self.Scorer({5}, set())
        probes, combos = ae.evaluate_probes_with_beam2(
            scorer, [{"id": "bad", "apply": lambda b: int("invalid")},
                     {"id": "flip", "payload": b"5", "label": "flip"}],
            a_key="A", b_key="B", action_labels=["A", "B"],
        )
        self.assertEqual((probes, combos), ([], []))
        r = self.report(scorer, probes=probes)
        self.assertEqual(r["status"], "unavailable")
        self.assertEqual(r["coverage"]["failed"], 2)


@unittest.skipUnless(os.environ.get("SPIRELENS_TEST_POLICY"), "set SPIRELENS_TEST_POLICY to SpireAdvisor/models")
class RealAblationCoreTests(unittest.TestCase):
    def test_binary_search_hp_matches_exact_80pt_boundary_in_far_fewer_forwards(self):
        import torch
        from spirelens_server import OptionalPolicySlot

        source = Path(os.environ["SPIRELENS_TEST_POLICY"])
        ckpt = source / "IRONCLAD-s49r4-h18-v97070-ema.pt" if source.is_dir() else source
        if not ckpt.is_file():
            self.skipTest("requires Ironclad v2.2 model")
        torch.set_num_threads(4)
        slot = OptionalPolicySlot(ckpt, ROOT / "vocab", device="cpu")
        raw = load_samples()["CARD_REWARD"]
        frame = parse_frame(raw, verify_hashes=True)
        pol = slot.infer_single("bin_test", raw, frame, "IRONCLAD")
        labels = ["Skip", "Iron Wave", "Cinder", "Ashen Strike"]

        scorer = ae.VerifiedReplayScorer(slot, "bin_test", raw, pol, time_limit=30.0)
        with slot.engine.lock:
            self.assertTrue(scorer.open(), scorer.unavailable_reason)
            cur_hp = int(frame.table(Table.SEATS)[0, SeatCol.HP])
            max_hp = int(frame.table(Table.SEATS)[0, SeatCol.MAX_HP])
            bounds = ae.binary_search_threshold(
                scorer,
                lambda h: fm.mutate_seat_hp(raw, h),
                cur_hp,
                1,
                max_hp,
                a_key=scorer.base_scored.top_key,
                action_labels=labels,
            )
        # Must find the EXACT same HP=22/23 boundary verified earlier by 80-point sweep, in <= 20 forwards!
        self.assertEqual(len(bounds), 1)
        self.assertEqual(bounds[0]["threshold"], 22)
        self.assertEqual(bounds[0]["adjacent_keep"], 23)
        self.assertEqual(bounds[0]["new_top_label"], "Iron Wave")
        self.assertLessEqual(scorer.n_forwards, 22, f"Expected O(log N) forwards, got {scorer.n_forwards}")

    def test_all_6_character_anchors_valid_in_v01140_catalog(self):
        vocab = Vocab.load(ROOT / "vocab/vocab.json")
        catalog = fm.load_card_catalog(ROOT / "vocab")
        for ch in ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL"):
            self.assertIn(ch, ae.ARCHETYPE_ANCHORS)
            anchors = ae.ARCHETYPE_ANCHORS[ch]
            valid_non_ctrl = 0
            for tag, names in anchors.items():
                valid_in_tag = [n for n in names if vocab.id("card", n) > 1 and str(vocab.id("card", n)) in catalog]
                if tag == "control":
                    self.assertGreaterEqual(len(valid_in_tag), 2, f"{ch} control anchors missing in catalog: {names}")
                elif valid_in_tag:
                    valid_non_ctrl += 1
            self.assertGreaterEqual(valid_non_ctrl, 3, f"{ch} has too few valid anchor tags in v0.114.0 catalog")

    def test_card_reward_auto_ablation_real_ironclad_and_silent(self):
        import torch
        from spirelens_server import OptionalPolicySlot

        source = Path(os.environ["SPIRELENS_TEST_POLICY"])
        ic_ckpt = source / "IRONCLAD-s49r4-h18-v97070-ema.pt" if source.is_dir() else source
        if not ic_ckpt.is_file():
            self.skipTest("requires Ironclad v2.2 model")
        torch.set_num_threads(4)
        slot = OptionalPolicySlot(ic_ckpt, ROOT / "vocab", device="cpu")
        raw = load_samples()["CARD_REWARD"]
        frame = parse_frame(raw, verify_hashes=True)
        pol = slot.infer_single("ic_cr_abl", raw, frame, "IRONCLAD")
        labels = ["Skip", "Iron Wave", "Cinder", "Ashen Strike"]

        rep = ae.run_card_reward_ablation(
            slot, "ic_cr_abl", raw, pol, labels, vocab_dir=ROOT / "vocab", lang="zh", time_limit=20.0
        )
        self.assertEqual(rep["status"], "verified")
        self.assertEqual(rep["screen_kind"], "CARD_REWARD")
        self.assertIn(rep["verdict_kind"], ("flipped_single", "flipped_combo", "no_flip_observed"))
        hp_bds = [b for b in rep["boundaries"] if b.get("dim") == "hp"]
        self.assertEqual(len(hp_bds), 1)
        self.assertEqual(hp_bds[0]["threshold"], 22)
        self.assertTrue(any(p.get("delta_net") is not None for p in rep["probes"]), "Expected neutral-controlled delta_net")
        self.assertTrue(any(p.get("group") == "offer_upgrade" for p in rep["probes"]))
        json.dumps(rep, allow_nan=False)

        # Also check real SILENT model if available!
        si_ckpt = source / "SILENT-s59r4-h18-v244774-ema.pt" if source.is_dir() else None
        if si_ckpt is not None and si_ckpt.is_file():
            from tests.test_policy_flips import silent_reward
            s_slot = OptionalPolicySlot(si_ckpt, ROOT / "vocab", device="cpu")
            s_raw, _ = silent_reward("POISONED_STAB")
            s_frame = parse_frame(s_raw, verify_hashes=True)
            s_pol = s_slot.infer_single("si_cr_abl", s_raw, s_frame, "SILENT")
            s_labels = [f"A{i}" for i in range(s_frame.n_actions)]
            s_rep = ae.run_card_reward_ablation(
                s_slot, "si_cr_abl", s_raw, s_pol, s_labels, vocab_dir=ROOT / "vocab", lang="zh", time_limit=20.0
            )
            self.assertEqual(s_rep["status"], "verified")
            self.assertGreater(len(s_rep["probes"]), 4)
            self.assertTrue(any(p.get("delta_net") is not None for p in s_rep["probes"]))
            json.dumps(s_rep, allow_nan=False)

    def test_shop_5d_auto_ablation_real_ironclad(self):
        import torch
        from spirelens_server import OptionalPolicySlot

        source = Path(os.environ["SPIRELENS_TEST_POLICY"])
        ic_ckpt = source / "IRONCLAD-s49r4-h18-v97070-ema.pt" if source.is_dir() else source
        if not ic_ckpt.is_file():
            self.skipTest("requires Ironclad v2.2 model")
        torch.set_num_threads(4)
        slot = OptionalPolicySlot(ic_ckpt, ROOT / "vocab", device="cpu")
        raw = load_samples()["SHOP"]
        frame = parse_frame(raw, verify_hashes=True)
        pol = slot.infer_single("ic_shop_abl", raw, frame, "IRONCLAD")
        labels = [f"A{i}" for i in range(frame.n_actions)]

        rep = ae.run_shop_ablation(
            slot, "ic_shop_abl", raw, pol, labels, vocab_dir=ROOT / "vocab", lang="zh", time_limit=25.0
        )
        self.assertEqual(rep["status"], "verified")
        self.assertEqual(rep["screen_kind"], "SHOP")
        self.assertIn("unaffordable_intent", rep["extra"])
        self.assertEqual(len(rep["extra"]["unaffordable_intent"]), 4)
        self.assertIn("planned_basket", rep["extra"])
        self.assertGreaterEqual(len(rep["probes"]), 4)
        self.assertTrue(rep["bullets"])
        json.dumps(rep, allow_nan=False)

    def test_event_auto_ablation_real_ironclad(self):
        import torch
        from spirelens_server import OptionalPolicySlot

        source = Path(os.environ["SPIRELENS_TEST_POLICY"])
        ic_ckpt = source / "IRONCLAD-s49r4-h18-v97070-ema.pt" if source.is_dir() else source
        if not ic_ckpt.is_file():
            self.skipTest("requires Ironclad v2.2 model")
        torch.set_num_threads(4)
        slot = OptionalPolicySlot(ic_ckpt, ROOT / "vocab", device="cpu")
        raw = load_samples()["EVENT"]
        frame = parse_frame(raw, verify_hashes=True)
        pol = slot.infer_single("ic_ev_abl", raw, frame, "IRONCLAD")
        labels = ["MaxHp+11", "Cards2+Energy1", "Cards3"]

        rep = ae.run_event_ablation(
            slot, "ic_ev_abl", raw, pol, labels, vocab_dir=ROOT / "vocab", lang="zh", time_limit=25.0
        )
        self.assertEqual(rep["status"], "verified")
        self.assertEqual(rep["screen_kind"], "EVENT")
        self.assertGreaterEqual(rep["extra"]["vars_scanned"], 3)
        self.assertIn(rep["verdict_kind"], ("flipped_single", "flipped_combo", "no_flip_observed"))
        self.assertTrue(rep["bullets"])
        json.dumps(rep, allow_nan=False)

    def test_map_route_and_node_masking_ablation_real_ironclad(self):
        import torch
        from spirelens_server import OptionalPolicySlot

        source = Path(os.environ["SPIRELENS_TEST_POLICY"])
        ic_ckpt = source / "IRONCLAD-s49r4-h18-v97070-ema.pt" if source.is_dir() else source
        if not ic_ckpt.is_file():
            self.skipTest("requires Ironclad v2.2 model")
        torch.set_num_threads(4)
        slot = OptionalPolicySlot(ic_ckpt, ROOT / "vocab", device="cpu")
        raw = load_samples()["MAP"]
        frame = parse_frame(raw, verify_hashes=True)
        pol = slot.infer_single("ic_map_abl", raw, frame, "IRONCLAD")
        labels = [f"Route#{i}" for i in range(frame.n_actions)]

        rep = ae.run_map_ablation(
            slot, "ic_map_abl", raw, pol, labels, vocab_dir=ROOT / "vocab", lang="zh", time_limit=25.0
        )
        self.assertEqual(rep["status"], "verified")
        self.assertEqual(rep["screen_kind"], "MAP")
        self.assertGreater(len(rep["extra"]["tested_downstream_nodes"]), 0)
        self.assertTrue(any(p["group"].startswith("map_node") for p in rep["probes"]))
        self.assertTrue(rep["bullets"])
        json.dumps(rep, allow_nan=False)

    def test_rest_and_card_select_auto_ablation_real_ironclad(self):
        import numpy as np
        import torch
        from spire.schema import CardCol, CardSelectSub, G, Kind, N_COLS, N_TABLES, Zone
        from spirelens_server import OptionalPolicySlot

        source = Path(os.environ["SPIRELENS_TEST_POLICY"])
        ic_ckpt = source / "IRONCLAD-s49r4-h18-v97070-ema.pt" if source.is_dir() else source
        if not ic_ckpt.is_file():
            self.skipTest("requires Ironclad v2.2 model")
        torch.set_num_threads(4)
        slot = OptionalPolicySlot(ic_ckpt, ROOT / "vocab", device="cpu")
        raw_rest = load_samples()["REST"]
        f_rest = parse_frame(raw_rest, verify_hashes=True)
        pol_rest = slot.infer_single("ic_rest_abl", raw_rest, f_rest, "IRONCLAD")
        labels_rest = ["丢弃药水", "休息回血", "锻造升级"]

        rep_rest = ae.run_rest_ablation(
            slot, "ic_rest_abl", raw_rest, pol_rest, labels_rest, vocab_dir=ROOT / "vocab", lang="zh", time_limit=25.0
        )
        self.assertEqual(rep_rest["status"], "verified")
        self.assertEqual(rep_rest["screen_kind"], "REST")
        self.assertGreaterEqual(len(rep_rest["probes"]), 4)
        self.assertTrue(rep_rest["bullets"])
        json.dumps(rep_rest, allow_nan=False)

        # Construct a valid schema-checked DECK_UPGRADE CARD_SELECT frame from the real REST deck
        tables = [f_rest.table(t).copy() for t in range(N_TABLES)]
        gvals = np.array(f_rest.gvals, dtype="<i4", copy=True)
        gvals[G.KIND] = int(Kind.CARD_SELECT)
        gvals[G.KIND_SUB] = int(CardSelectSub.DECK_UPGRADE)
        tables[int(Table.OPTIONS)] = np.zeros((0, int(N_COLS[Table.OPTIONS])), dtype="<i4")
        # Remove OPTIONS-owned VARS rows so schema checks stay 100% clean
        vt = tables[int(Table.VARS)]
        tables[int(Table.VARS)] = vt[vt[:, 0] != int(Table.OPTIONS)]
        cards = tables[int(Table.CARDS)]
        sel_acts = []
        sel_labels = []
        vocab = Vocab.load(ROOT / "vocab/vocab.json")
        for ri in range(len(cards)):
            if int(cards[ri, CardCol.ZONE]) == int(Zone.DECK) and int(cards[ri, CardCol.UPGRADE_LEVEL]) == 0:
                nm = vocab.name("card", int(cards[ri, CardCol.CARD_ID]))
                if nm == "ASCENDERS_BANE":
                    continue
                ar = np.zeros(int(N_COLS[Table.ACTIONS]), dtype="<i4")
                ar[ActionCol.VERB] = int(Verb.SELECT_CARD)
                ar[ActionCol.SEAT] = 0
                ar[ActionCol.SRC_TABLE] = int(Table.CARDS)
                ar[ActionCol.SRC_ROW] = ri
                ar[ActionCol.TGT_ROW] = -1
                sel_acts.append(ar)
                sel_labels.append(nm)
        tables[int(Table.ACTIONS)] = np.stack(sel_acts, axis=0).astype("<i4")
        raw_cs = fm._pack_frame(f_rest, gvals, tables)
        f_cs = parse_frame(raw_cs, verify_hashes=True)
        pol_cs = slot.infer_single("ic_cs_abl", raw_cs, f_cs, "IRONCLAD")

        rep_cs = ae.run_card_select_ablation(
            slot, "ic_cs_abl", raw_cs, pol_cs, sel_labels, vocab_dir=ROOT / "vocab", lang="zh", time_limit=25.0
        )
        self.assertEqual(rep_cs["status"], "verified")
        self.assertEqual(rep_cs["screen_kind"], "CARD_SELECT")
        self.assertEqual(rep_cs["extra"]["kind_sub"], int(CardSelectSub.DECK_UPGRADE))
        self.assertTrue(any(p.get("delta_net") is not None for p in rep_cs["probes"]))
        self.assertTrue(rep_cs["bullets"])
        json.dumps(rep_cs, allow_nan=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
