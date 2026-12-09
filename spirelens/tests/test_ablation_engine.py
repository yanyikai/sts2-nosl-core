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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT / "tests"))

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

    def test_replace_basic_deck_cards_across_split_basics_and_card_select_exclusion(self):
        import numpy as np
        from spire.schema import CardCol, CardSelectSub, G, Kind, N_COLS, N_TABLES, Zone

        raw = self.samples["CARD_REWARD"]
        f0 = parse_frame(raw, verify_hashes=True)
        dc0 = int(f0.table(Table.SEATS)[0, SeatCol.DECK_COUNT])

        # 1-card equal-deck-size replacement
        rep1 = fm.replace_basic_deck_cards(raw, self.vocab, self.catalog, "INFLAME", count=1)
        self.assertIsNotNone(rep1)
        f_rep1 = parse_frame(rep1, verify_hashes=True)
        check_frame(f_rep1)
        fm.assert_no_phantom_entities(f_rep1)
        self.assertEqual(int(f_rep1.table(Table.SEATS)[0, SeatCol.DECK_COUNT]), dc0)

        # Force Strike count down to 1 so count=2 must span 1 Strike + 1 Defend while keeping deck size fixed!
        cards = f0.table(Table.CARDS)
        strike_ri = next(
            i for i in range(len(cards))
            if int(cards[i, CardCol.ZONE]) == int(Zone.DECK)
            and self.vocab.name("card", int(cards[i, CardCol.CARD_ID])).startswith("STRIKE_")
        )
        cur_strikes = int(cards[strike_ri, CardCol.COUNT])
        one_strike = fm.remove_deck_cards(raw, strike_ri, count=cur_strikes - 1) if cur_strikes > 1 else raw
        dc_one = int(parse_frame(one_strike, verify_hashes=True).table(Table.SEATS)[0, SeatCol.DECK_COUNT])
        rep2_split = fm.replace_basic_deck_cards(one_strike, self.vocab, self.catalog, "SHRUG_IT_OFF", count=2)
        self.assertIsNotNone(rep2_split)
        f_split = parse_frame(rep2_split, verify_hashes=True)
        check_frame(f_split)
        fm.assert_no_phantom_entities(f_split)
        self.assertEqual(int(f_split.table(Table.SEATS)[0, SeatCol.DECK_COUNT]), dc_one)

        # Build realistic CARD_SELECT frame with Zone.CHOICE + Zone.PREVIEW (LINK_ROW -> Zone.CHOICE)
        f_rest = parse_frame(self.samples["REST"], verify_hashes=True)
        tables = [f_rest.table(t).copy() for t in range(N_TABLES)]
        gvals = np.array(f_rest.gvals, dtype="<i4", copy=True)
        gvals[G.KIND] = int(Kind.CARD_SELECT)
        gvals[G.KIND_SUB] = int(CardSelectSub.DECK_UPGRADE)
        tables[int(Table.OPTIONS)] = np.zeros((0, int(N_COLS[Table.OPTIONS])), dtype="<i4")
        vt = tables[int(Table.VARS)]
        tables[int(Table.VARS)] = vt[vt[:, 0] != int(Table.OPTIONS)]

        base_cards = tables[int(Table.CARDS)]
        new_card_rows = [base_cards[i].copy() for i in range(len(base_cards))]
        choice_acts = []
        pos_idx = 0
        for ri in range(len(base_cards)):
            if int(base_cards[ri, CardCol.ZONE]) == int(Zone.DECK) and int(base_cards[ri, CardCol.UPGRADE_LEVEL]) == 0:
                nm = self.vocab.name("card", int(base_cards[ri, CardCol.CARD_ID]))
                if nm == "ASCENDERS_BANE":
                    continue
                ch_row = base_cards[ri].copy()
                ch_row[CardCol.ZONE] = int(Zone.CHOICE)
                ch_row[CardCol.POS] = pos_idx
                ch_row[CardCol.COUNT] = 1
                ch_row[CardCol.LINK_ROW] = ri
                ch_idx = len(new_card_rows)
                new_card_rows.append(ch_row)

                pv_row = ch_row.copy()
                pv_row[CardCol.ZONE] = int(Zone.PREVIEW)
                pv_row[CardCol.POS] = 0
                pv_row[CardCol.UPGRADE_LEVEL] = 1
                pv_row[CardCol.LINK_ROW] = ch_idx
                new_card_rows.append(pv_row)

                ar = np.zeros(int(N_COLS[Table.ACTIONS]), dtype="<i4")
                ar[ActionCol.VERB] = int(Verb.SELECT_CARD)
                ar[ActionCol.SEAT] = 0
                ar[ActionCol.SRC_TABLE] = int(Table.CARDS)
                ar[ActionCol.SRC_ROW] = ch_idx
                ar[ActionCol.TGT_ROW] = -1
                choice_acts.append(ar)
                pos_idx += 1
                if pos_idx >= 3:
                    break
        # Drop CARDS-owned VARS on synthetic test rows to keep CSR clean
        tables[int(Table.VARS)] = tables[int(Table.VARS)][tables[int(Table.VARS)][:, 0] != int(Table.CARDS)]
        tables[int(Table.CARDS)] = np.stack(new_card_rows, axis=0).astype("<i4")
        tables[int(Table.ACTIONS)] = np.stack(choice_acts, axis=0).astype("<i4")
        raw_choice_cs = fm._pack_frame(f_rest, gvals, tables)

        excluded = fm.exclude_card_select_action(raw_choice_cs, 0)
        f_ex = parse_frame(excluded, verify_hashes=True)
        check_frame(f_ex)
        fm.assert_no_phantom_entities(f_ex)
        self.assertEqual(int(f_ex.n_actions), 2)
        ex_cards = f_ex.table(Table.CARDS)
        self.assertEqual(sum(1 for i in range(len(ex_cards)) if int(ex_cards[i, CardCol.ZONE]) == int(Zone.CHOICE)), 2)
        self.assertEqual(sum(1 for i in range(len(ex_cards)) if int(ex_cards[i, CardCol.ZONE]) == int(Zone.PREVIEW)), 2)

    def test_out_of_combat_x_cost_synthesis_and_100pct_six_class_singleplayer_pools(self):
        from spire.schema import CardCol, CostFlag, Zone

        raw_macro = self.samples["CARD_REWARD"]
        raw_combat = self.samples["COMBAT"]
        expected_counts = {
            "IRONCLAD": 85,
            "SILENT": 86,
            "DEFECT": 86,
            "REGENT": 86,
            "NECROBINDER": 86,
            "FOOL": 85,
        }
        colorless_names = {
            self.vocab.name("card", int(cid_s))
            for cid_s, lvls in self.catalog.items()
            if lvls and lvls[0].get("pool") == "COLORLESS_CARD_POOL"
        }
        for ch, exp_n in expected_counts.items():
            pool = ae.list_character_singleplayer_pool(self.vocab, self.catalog, ch)
            self.assertEqual(len(pool), exp_n, f"{ch} pool count mismatch: {len(pool)} != {exp_n}")
            self.assertTrue(colorless_names.isdisjoint(pool), f"{ch} pool leaked Colorless cards!")
            # Synthesize every single card in this class's single-player pool into Zone.DECK!
            mut = fm.add_deck_cards(raw_macro, self.vocab, self.catalog, [(nm, 0, 1) for nm in pool])
            f_mut = parse_frame(mut, verify_hashes=True)
            check_frame(f_mut)
            fm.assert_no_phantom_entities(f_mut)

        # Verify exact CostFlag bits on energy-X (WHIRLWIND) and star-X (REGENT star_x card) + out-of-combat X upgrade!
        star_x_nm = next(
            self.vocab.name("card", int(cid_s))
            for cid_s, lvls in self.catalog.items()
            if lvls and lvls[0].get("pool") == "REGENT_CARD_POOL" and lvls[0].get("star_x")
        )
        x_frame_b = fm.add_deck_cards(raw_macro, self.vocab, self.catalog, [("WHIRLWIND", 0, 1), (star_x_nm, 0, 1)])
        fx = parse_frame(x_frame_b, verify_hashes=True)
        check_frame(fx)
        ct = fx.table(Table.CARDS)
        ww_id = self.vocab.id("card", "WHIRLWIND")
        sx_id = self.vocab.id("card", star_x_nm)
        ww_row = next(i for i in range(len(ct)) if int(ct[i, CardCol.ZONE]) == int(Zone.DECK) and int(ct[i, CardCol.CARD_ID]) == ww_id)
        sx_row = next(i for i in range(len(ct)) if int(ct[i, CardCol.ZONE]) == int(Zone.DECK) and int(ct[i, CardCol.CARD_ID]) == sx_id)
        self.assertEqual(int(ct[ww_row, CardCol.ENERGY_COST]), 0)
        self.assertTrue(int(ct[ww_row, CardCol.COST_FLAGS]) & int(CostFlag.COSTS_X))
        self.assertEqual(int(ct[sx_row, CardCol.STAR_COST]), 0)
        self.assertTrue(int(ct[sx_row, CardCol.COST_FLAGS]) & int(CostFlag.STAR_X))
        self.assertTrue(int(ct[sx_row, CardCol.COST_FLAGS]) & int(CostFlag.STAR_VISIBLE))

        # Upgrading an out-of-combat X-cost deck card must also succeed cleanly
        ww_upg_b = fm.upgrade_card_row(x_frame_b, self.vocab, self.catalog, ww_row, copies=1)
        check_frame(parse_frame(ww_upg_b, verify_hashes=True))

        # In-combat synthetic X-cost deck edits and MAD_SCIENCE remain strictly rejected
        with self.assertRaises(ValueError):
            fm.add_deck_cards(raw_combat, self.vocab, self.catalog, [("WHIRLWIND", 0, 1)])
        with self.assertRaises(ValueError):
            fm.add_deck_cards(raw_macro, self.vocab, self.catalog, [("MAD_SCIENCE", 0, 1)])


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

    def test_adaptive_1_to_2_dose_ladder_and_anchor_root_dedup(self):
        import numpy as np

        class DoseScorer(ae.VerifiedReplayScorer):
            def __init__(self):
                super().__init__(None, "dose_test", b"base", None)
                self.seen_payloads = []
                # Base logits: A=2.0, B=0.0 -> margin = +2.0
                self.table = {
                    b"base": (2.0, 0.0),
                    b"ctrl1": (2.0, 0.0),
                    b"ctrl2": (2.0, 0.0),
                    b"flip1": (0.2, 1.5),      # flips at 1 card -> must NOT escalate to flip2!
                    b"flip2": (0.0, 2.5),
                    b"close1": (1.6, 0.2),     # margin +1.4 (delta = -0.6 <= -0.08) -> escalates ONLY when Stage 1 has 0 flips!
                    b"close2": (1.1, 0.4),     # margin +0.7 (delta = -1.3, still no flip alone)
                    b"close2_flip": (0.1, 1.7),  # flips at dose=2 when dose=1 only narrowed gap
                    b"flat1": (2.05, -0.02),   # margin +2.07 (delta = +0.07) -> must NOT escalate to flat2!
                    b"flat2": (0.0, 3.0),
                    b"energy": (1.5, 0.3),     # margin +1.2 (delta = -0.8)
                    b"close2+energy": (0.1, 1.8),  # Beam-2 combo of close2 + energy flips!
                }
                self.base_scored = self._mk(b"base")

            def _mk(self, raw: bytes) -> ae.ScoredFrame:
                za, zb = self.table[raw]
                ez = np.exp(np.array([za, zb], dtype=np.float64) - max(za, zb))
                pr = ez / ez.sum()
                rk = [(0, float(pr[0])), (1, float(pr[1]))] if za >= zb else [(1, float(pr[1])), (0, float(pr[0]))]
                return ae.ScoredFrame(raw, None, np.array([za, zb]), pr, set(), rk, [], {"A": 0, "B": 1}, {0: "A", 1: "B"})

            def score_batch(self, raws):
                self.n_forwards += len(raws)
                self.seen_payloads.extend(raws)
                return [self._mk(r) for r in raws]

            def score_single(self, raw):
                self.n_forwards += 1
                self.seen_payloads.append(raw)
                return self._mk(raw)

        # Case 1A: When Stage 1 already finds ANY 1-card flip (f1), Stage 2 MUST NOT escalate any 2-card probe (cl2 skipped!)
        sc1 = DoseScorer()
        ctrl2_spec = {"id": "c2", "group": "control", "dose": 2, "label": "ctrl2", "is_control": True, "apply": lambda b: b"ctrl2"}
        specs1 = [
            {"id": "c1", "group": "control", "dose": 1, "label": "ctrl1", "is_control": True, "apply": lambda b: b"ctrl1"},
            {
                "id": "f1", "group": "deck_synergy", "dose": 1, "anchor_root": "card_f", "label": "1x F", "control_id": "c1",
                "apply": lambda b: b"flip1",
                "escalate_spec": {"id": "f2", "group": "deck_synergy", "dose": 2, "anchor_root": "card_f", "label": "2x F", "control_id": "c2", "apply": lambda b: b"flip2"},
                "escalate_control_spec": ctrl2_spec,
            },
            {
                "id": "fl1", "group": "deck_synergy", "dose": 1, "anchor_root": "card_flat", "label": "1x Flat", "control_id": "c1",
                "apply": lambda b: b"flat1",
                "escalate_spec": {"id": "fl2", "group": "deck_synergy", "dose": 2, "anchor_root": "card_flat", "label": "2x Flat", "control_id": "c2", "apply": lambda b: b"flat2"},
                "escalate_control_spec": ctrl2_spec,
            },
            {
                "id": "cl1", "group": "deck_synergy", "dose": 1, "is_pool_scan": True, "anchor_root": "card_close", "label": "1x Close", "control_id": "c1",
                "apply": lambda b: b"close1",
                "escalate_spec": {"id": "cl2", "group": "deck_synergy", "dose": 2, "is_pool_scan": True, "anchor_root": "card_close", "label": "2x Close", "control_id": "c2", "apply": lambda b: b"close2_flip"},
                "escalate_control_spec": ctrl2_spec,
            },
        ]
        probes1, _ = ae.evaluate_probes_with_beam2(sc1, specs1, a_key="A", b_key="B", action_labels=["A", "B"])
        ids1 = {p["id"] for p in probes1}
        self.assertIn("f1", ids1)
        self.assertNotIn("f2", ids1, "Already-flipped 1-card probe must NOT escalate to 2 cards")
        self.assertNotIn("fl2", ids1, "Unresponsive 1-card probe must NOT escalate to 2 cards")
        self.assertNotIn("cl2", ids1, "When a 1-card probe already flipped, 2-card probes must NOT run or pollute results")

        # Case 1B: Only when ZERO 1-card probes flip in Stage 1 does Stage 2 fall back to 2-card escalation,
        # and build_unified_ablation_report explicitly classifies & labels it as a 2-card fallback (flipped_combo)!
        sc1b = DoseScorer()
        specs1b = [s for s in specs1 if s["id"] != "f1"]
        probes1b, combos1b = ae.evaluate_probes_with_beam2(sc1b, specs1b, a_key="A", b_key="B", action_labels=["A", "B"])
        ids1b = {p["id"] for p in probes1b}
        self.assertNotIn("fl2", ids1b, "Unresponsive 1-card probe must NOT escalate even on 0-flip fallback")
        self.assertIn("cl2", ids1b, "Gap-narrowing 1-card probe MUST escalate to 2 cards when 0 Stage-1 probes flipped")
        self.assertEqual(len(combos1b), 0)
        rep1b = ae.build_unified_ablation_report(
            screen_kind="CARD_REWARD",
            scorer=sc1b,
            action_labels=["A", "B"],
            focus_idx=1,
            boundaries=[],
            probes=probes1b,
            combo_flips=combos1b,
            lang="zh",
        )
        self.assertEqual(rep1b["verdict_kind"], "flipped_combo", "Pure 2-card fallback flip must NOT claim flipped_single")
        self.assertTrue(any("单张卡均未改选" in b for b in rep1b["bullets_zh"]), rep1b["bullets_zh"])
        self.assertTrue(any("No 1-card flip" in b for b in rep1b["bullets_en"]), rep1b["bullets_en"])
        self.assertEqual(rep1b["extra"]["exhaustive_scan"]["verified_add_flips"], 0, "2-card fallback flip must NOT be counted as 1-card verified_add_flips")
        self.assertEqual(rep1b["extra"]["exhaustive_scan"]["verified_dose2_fallback_flips"], 1)

        # Case 1C: When a numeric single-condition boundary ALREADY flipped (has_prior_single_flip=True),
        # Stage 2 MUST NOT escalate to 2 cards and flipped_single MUST NEVER mix in 2-card fallback bullets!
        sc1c = DoseScorer()
        sc1c.coverage.numeric_points = 6
        probes1c, combos1c = ae.evaluate_probes_with_beam2(
            sc1c, specs1b, a_key="A", b_key="B", action_labels=["A", "B"], has_prior_single_flip=True
        )
        ids1c = {p["id"] for p in probes1c}
        self.assertNotIn("cl2", ids1c, "Numeric boundary single-flip must suppress Stage-2 2-card escalation")
        self.assertEqual(len(combos1c), 0)
        rep1c = ae.build_unified_ablation_report(
            screen_kind="CARD_REWARD",
            scorer=sc1c,
            action_labels=["A", "B"],
            focus_idx=1,
            boundaries=[{"dim": "hp", "threshold": 22, "adjacent_keep": 23, "new_top_label": "B", "new_top_base_idx": 1}],
            probes=probes1b,  # even if a dose=2 probe were passed in, flipped_single must suppress dose=2 fallback bullets!
            combo_flips=[{"id": "x+y", "factors": ["x", "y"], "labels": ["X", "Y"], "new_top_label": "B"}],
            lang="zh",
        )
        self.assertEqual(rep1c["verdict_kind"], "flipped_single")
        self.assertFalse(any("单张卡均未改选" in b for b in rep1c["bullets_zh"]), rep1c["bullets_zh"])
        self.assertFalse(any("两项分别测试" in b for b in rep1c["bullets_zh"]), rep1c["bullets_zh"])

        # Case 2: Beam-2 strictly composes single-dose (dose <= 1) factors (1x Close + Energy),
        # NEVER substituting 2x Close into Beam-2 (which would disguise 4-card 2x+2x edits as a 2-factor combo!)
        sc2 = DoseScorer()
        sc2.table[b"close1+energy"] = (0.1, 1.8)
        specs2 = [
            {"id": "c1", "group": "control", "dose": 1, "label": "ctrl1", "is_control": True, "apply": lambda b: b"ctrl1"},
            {
                "id": "cl1", "group": "deck_synergy", "dose": 1, "anchor_root": "card_close", "label": "1x Close", "control_id": "c1",
                "apply": lambda b: b"close1" if b == b"base" else b"close1+energy",
                "escalate_spec": {
                    "id": "cl2", "group": "deck_synergy", "dose": 2, "anchor_root": "card_close", "label": "2x Close", "control_id": "c2",
                    "apply": lambda b: b"close2",
                },
                "escalate_control_spec": ctrl2_spec,
            },
            {
                "id": "en1", "group": "energy", "label": "Energy +1",
                "apply": lambda b: b"energy" if b == b"base" else b"close1+energy",
            },
        ]
        _, combos2 = ae.evaluate_probes_with_beam2(sc2, specs2, a_key="A", b_key="B", action_labels=["A", "B"])
        self.assertEqual(len(combos2), 1)
        self.assertEqual(set(combos2[0]["factors"]), {"cl1", "en1"})

    def test_smart_relic_and_deck_card_prioritization(self):
        vocab = Vocab.load(ROOT / "vocab/vocab.json")
        catalog = fm.load_card_catalog(ROOT / "vocab")
        samples = load_samples()

        # SHOP sample has Burning Blood (starter) + non-starter relics -> non-starter relics MUST rank ahead of Burning Blood!
        f_shop = parse_frame(samples["SHOP"], verify_hashes=True)
        prio_rels = ae.prioritize_owned_relics(f_shop, vocab, max_relics=5)
        rel_names = [nm for _, _, nm in prio_rels]
        if "BURNING_BLOOD" in rel_names and len(rel_names) > 1:
            self.assertEqual(rel_names[-1], "BURNING_BLOOD", f"Starter relic should rank last: {rel_names}")

        # Deck card prioritization must skip Strikes/Defends/Ascender's Bane and rank Rare/Power/synergy above starter Bash!
        raw_cr = samples["CARD_REWARD"]
        rich_deck = fm.add_deck_cards(raw_cr, vocab, catalog, [("FEEL_NO_PAIN", 0, 1), ("DEMON_FORM", 0, 1)])
        f_rich = parse_frame(rich_deck, verify_hashes=True)
        prio_cards = ae.prioritize_deck_cards_for_ablation(
            f_rich, vocab, catalog, target_tags=["exhaust"], max_cards=4
        )
        c_names = [nm for _, _, nm, _ in prio_cards]
        self.assertNotIn("ASCENDERS_BANE", c_names)
        self.assertEqual(c_names[0], "FEEL_NO_PAIN", f"Tag-matched Power should rank #1: {c_names}")
        self.assertIn("DEMON_FORM", c_names[:2])
        if "BASH" in c_names:
            self.assertEqual(c_names[-1], "BASH")

        # Exhaustive deck removal enumeration MUST include Strikes, Defends, Bash, and both unupgraded & upgraded rows,
        # while still excluding unremovable Ascender's Bane!
        with_upg = fm.add_deck_cards(rich_deck, vocab, catalog, [("POMMEL_STRIKE", 0, 1), ("POMMEL_STRIKE", 1, 1)])
        f_upg = parse_frame(with_upg, verify_hashes=True)
        all_rem = ae.list_all_removable_deck_cards(f_upg, vocab)
        rem_pairs = {(nm, upg) for _, _, nm, upg, _ in all_rem}
        self.assertIn(("STRIKE_IRONCLAD", 0), rem_pairs)
        self.assertIn(("DEFEND_IRONCLAD", 0), rem_pairs)
        self.assertIn(("BASH", 0), rem_pairs)
        self.assertIn(("POMMEL_STRIKE", 0), rem_pairs)
        self.assertIn(("POMMEL_STRIKE", 1), rem_pairs)
        self.assertFalse(any(nm == "ASCENDERS_BANE" for nm, _ in rem_pairs))
        for _, cid_rm, nm, upg, ench in all_rem:
            mut_rm = fm.remove_deck_card_by_id(with_upg, cid_rm, count=1, upgrade_level=upg, enchant_id=ench)
            self.assertIsNotNone(mut_rm, f"Failed to remove {(nm, upg, ench)}")
            check_frame(parse_frame(mut_rm, verify_hashes=True))

    def test_top_k_single_frame_flip_verification_cap_is_bounded_and_honest(self):
        # 20 batch-detected flips -> only _MAX_VERIFY_FLIPS (8) call score_single; 12 recorded as unverified_extra_flips
        flip_ids = set(range(1, 21))
        scorer = self.Scorer(flip_ids, flip_ids)
        specs = [
            {
                "id": f"p_{i}",
                "group": "deck_remove" if i <= 4 else "deck_synergy",
                "is_pool_scan": i > 4,
                "is_deck_remove_scan": i <= 4,
                "label": f"Probe #{i}",
                "payload": str(i).encode(),
            }
            for i in range(1, 25)
        ]
        probes, _ = ae.evaluate_probes_with_beam2(scorer, specs, a_key="A", b_key="B", action_labels=["A", "B"])
        verified_flips = [p for p in probes if p["flipped"]]
        self.assertEqual(len(verified_flips), ae._MAX_VERIFY_FLIPS)
        self.assertEqual(len(scorer.singles), ae._MAX_VERIFY_FLIPS)
        self.assertEqual(scorer.coverage.unresolved, 0)
        self.assertEqual(scorer.scan_stats["unverified_extra_flips"], 20 - ae._MAX_VERIFY_FLIPS)
        rep = self.report(scorer, probes=probes)
        self.assertEqual(rep["status"], "verified")
        self.assertEqual(rep["verdict_kind"], "flipped_single")
        self.assertEqual(rep["extra"]["exhaustive_scan"]["unverified_extra_flips"], 20 - ae._MAX_VERIFY_FLIPS)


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
            from test_policy_flips import silent_reward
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
        self.assertGreaterEqual(len(rep_cs["extra"].get("priority_chain") or []), 1)
        self.assertTrue(rep_cs["bullets"])
        json.dumps(rep_cs, allow_nan=False)

    def test_unified_pipeline_shared_cache_and_zero_forward_attribution(self):
        import torch
        from policy_flips import verify_reward_flips
        from spirelens_server import OptionalPolicySlot

        source = Path(os.environ["SPIRELENS_TEST_POLICY"])
        ic_ckpt = source / "IRONCLAD-s49r4-h18-v97070-ema.pt" if source.is_dir() else source
        if not ic_ckpt.is_file():
            self.skipTest("requires Ironclad v2.2 model")
        torch.set_num_threads(4)
        slot = OptionalPolicySlot(ic_ckpt, ROOT / "vocab", device="cpu")
        raw = load_samples()["CARD_REWARD"]
        frame = parse_frame(raw, verify_hashes=True)
        labels = ["Skip", "Iron Wave", "Cinder", "Ashen Strike"]

        # Uncached ablation forward count
        pol1 = slot.infer_single("ic_uncached", raw, frame, "IRONCLAD")
        rep_uncached = ae.run_card_reward_ablation(
            slot, "ic_uncached", raw, pol1, labels, vocab_dir=ROOT / "vocab", lang="zh", time_limit=25.0
        )
        self.assertEqual(rep_uncached["status"], "verified")

        # Unified shared-cache pipeline: verify_reward_flips populates shared_cache -> run_card_reward_ablation reuses it!
        pol2 = slot.infer_single("ic_cached", raw, frame, "IRONCLAD")
        shared_cache = {}
        pf = verify_reward_flips(
            slot, "ic_cached", raw, pol2, labels, lang="zh", vocab_dir=ROOT / "vocab", shared_raw_cache=shared_cache
        )
        self.assertEqual(pf["status"], "verified")
        self.assertEqual(pf["nearest"]["hp"], 22)
        # Ironclad reward now also gets rich 1-card equal-deck-size probes in policy_flips!
        self.assertTrue(any(p["group"] in ("deck_replace", "deck_remove", "relic") for p in pf["probes"]))

        rep_cached = ae.run_card_reward_ablation(
            slot, "ic_cached", raw, pol2, labels, vocab_dir=ROOT / "vocab", lang="zh", time_limit=25.0,
            shared_raw_cache=shared_cache,
        )
        self.assertEqual(rep_cached["status"], "verified")
        self.assertEqual(rep_cached["boundaries"], rep_uncached["boundaries"])
        self.assertEqual(rep_cached["verdict_kind"], rep_uncached["verdict_kind"])
        self.assertGreaterEqual(rep_cached["n_cache_hits"], 12)
        self.assertLess(rep_cached["n_forwards"], rep_uncached["n_forwards"])

        # Zero-forward model_attribution synthesis
        attr = ae.build_attribution_from_ablation(rep_cached, labels, lang="zh")
        self.assertEqual(attr["mode"], "isolated_scores")
        self.assertEqual(attr["source"], "unified_ablation")
        self.assertTrue(isinstance(attr["bullets"], list) and len(attr["bullets"]) >= 1)
        json.dumps(attr, allow_nan=False)

    def test_map_avoidance_rest_upgrade_and_combat_multi_enemy_upgrades(self):
        import torch
        from spirelens_server import OptionalPolicySlot

        source = Path(os.environ["SPIRELENS_TEST_POLICY"])
        ic_ckpt = source / "IRONCLAD-s49r4-h18-v97070-ema.pt" if source.is_dir() else source
        if not ic_ckpt.is_file():
            self.skipTest("requires Ironclad v2.2 model")
        torch.set_num_threads(4)
        slot = OptionalPolicySlot(ic_ckpt, ROOT / "vocab", device="cpu")
        vocab = Vocab.load(ROOT / "vocab/vocab.json")
        samples = load_samples()

        # 1. REST: verify rest_upg_deck_* ("already upgraded (+)") probe is generated & evaluated!
        raw_rest = samples["REST"]
        f_rest = parse_frame(raw_rest, verify_hashes=True)
        pol_rest = slot.infer_single("ic_rest_upg", raw_rest, f_rest, "IRONCLAD")
        rep_rest = ae.run_rest_ablation(
            slot, "ic_rest_upg", raw_rest, pol_rest, ["丢弃药水", "休息回血", "锻造升级"],
            vocab_dir=ROOT / "vocab", lang="zh", time_limit=20.0,
        )
        self.assertEqual(rep_rest["status"], "verified")
        self.assertTrue(any(p["group"] == "deck_upgrade" for p in rep_rest["probes"]))

        # 2. MAP: mutate an exclusive node on runner-up route B to Elite and verify map_avoid hazard-avoidance probe!
        raw_map = samples["MAP"]
        f_map = parse_frame(raw_map, verify_hashes=True)
        pol_map0 = slot.infer_single("ic_map_base", raw_map, f_map, "IRONCLAD")
        acts_m = f_map.table(Table.ACTIONS)
        edges_m = f_map.table(Table.MAP_EDGES)
        nodes_m = f_map.table(Table.MAP_NODES)
        ranked_rows = [int(a["row"]) for a in pol_map0["actions"] if not a.get("banned")]
        u_top = int(acts_m[ranked_rows[0], ActionCol.SRC_ROW])
        u_ru = int(acts_m[ranked_rows[1], ActionCol.SRC_ROW])
        excl_ru = sorted(ae._bfs_reachable_nodes(edges_m, u_ru) - ae._bfs_reachable_nodes(edges_m, u_top))
        non_boss_ru = [
            n for n in excl_ru
            if not (int(nodes_m[n, MapNodeCol.FLAGS]) & (int(MapNodeFlag.BOSS) | int(MapNodeFlag.SECOND_BOSS)))
            and int(nodes_m[n, MapNodeCol.STATE]) != int(MapNodeState.VISITED)
        ]
        if non_boss_ru:
            raw_map_el = fm.mutate_map_node_type(raw_map, vocab, non_boss_ru[0], "Elite")
            f_map_el = parse_frame(raw_map_el, verify_hashes=True)
            pol_map_el = slot.infer_single("ic_map_avoid", raw_map_el, f_map_el, "IRONCLAD")
            rep_map = ae.run_map_ablation(
                slot, "ic_map_avoid", raw_map_el, pol_map_el, [f"R{i}" for i in range(f_map_el.n_actions)],
                vocab_dir=ROOT / "vocab", lang="zh", time_limit=25.0,
            )
            self.assertEqual(rep_map["status"], "verified")
            self.assertTrue(
                any(p["group"] in ("map_avoid", "map_node") for p in rep_map["probes"]),
                f"Expected map_avoid/map_node probes: {[p['group'] for p in rep_map['probes']]}",
            )

        # 3. COMBAT: verify Turn Energy -1 and localized monster name in enemy_hp probes!
        raw_c = samples["COMBAT"]
        f_c = parse_frame(raw_c, verify_hashes=True)
        pol_c = slot.infer_single("ic_combat_abl", raw_c, f_c, "IRONCLAD")
        rep_c = ae.run_combat_ablation(
            slot, "ic_combat_abl", raw_c, pol_c, [f"C{i}" for i in range(f_c.n_actions)],
            monster_label_fn=lambda mid: f"怪物_{mid}",
            lang="zh", time_limit=20.0,
        )
        self.assertEqual(rep_c["status"], "verified")
        c_ids = {p["id"] for p in rep_c["probes"]}
        self.assertIn("combat_energy_plus_1", c_ids)
        if int(f_c.table(Table.SEATS)[0, SeatCol.ENERGY]) >= 1:
            self.assertIn("combat_energy_minus_1", c_ids)
        enemy_probes = [p for p in rep_c["probes"] if p["group"] == "enemy_hp"]
        if enemy_probes:
            self.assertIn("怪物_", enemy_probes[0]["label"])
        json.dumps(rep_c, allow_nan=False)

    def test_scheme_b_exhaustive_pool_and_deck_scan_cpu_and_cuda(self):
        import torch
        from spirelens_server import OptionalPolicySlot

        source = Path(os.environ["SPIRELENS_TEST_POLICY"])
        ic_ckpt = source / "IRONCLAD-s49r4-h18-v97070-ema.pt" if source.is_dir() else source
        if not ic_ckpt.is_file():
            self.skipTest("requires Ironclad v2.2 model")
        torch.set_num_threads(4)
        raw = load_samples()["CARD_REWARD"]
        frame = parse_frame(raw, verify_hashes=True)
        labels = ["Skip", "Iron Wave", "Cinder", "Ashen Strike"]

        devices = ["cpu"] + (["auto"] if torch.cuda.is_available() else [])
        for dev in devices:
            slot = OptionalPolicySlot(ic_ckpt, ROOT / "vocab", device=dev)
            pol = slot.infer_single(f"ic_scheme_b_{dev}", raw, frame, "IRONCLAD")
            rep = ae.run_screen_ablation(
                int(frame.kind),
                slot,
                f"ic_scheme_b_{dev}",
                raw,
                pol,
                labels,
                vocab_dir=ROOT / "vocab",
                lang="zh",
            )
            self.assertIsNotNone(rep)
            self.assertEqual(rep["status"], "verified", f"Failed on {dev}: {rep}")
            ex = rep["extra"].get("exhaustive_scan") or {}
            self.assertIs(ex.get("colorless_included"), False)
            # 100% of 85 single-player Ironclad cards (including Strike via Defend->Strike swap) tested!
            self.assertEqual(ex.get("pool_cards_tested"), 85)
            self.assertGreaterEqual(ex.get("deck_removes_tested", 0), 3)
            self.assertGreaterEqual(
                rep["coverage"]["tested"],
                int(ex["pool_cards_tested"]) + int(ex["deck_removes_tested"]) + int(rep["coverage"]["numeric_points"]),
            )
            self.assertEqual(rep["coverage"]["unresolved"], 0)
            self.assertEqual(rep["coverage"]["failed"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
