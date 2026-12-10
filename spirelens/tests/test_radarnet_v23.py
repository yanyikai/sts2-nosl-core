#!/usr/bin/env python3
"""W2-03 unit tests for RadarNet v2.3 & dual-mode ArrivalHPHead v2.3.

Verifies:
  1. Global TF32 disable lock (matmul & cuDNN allow_tf32 == False).
  2. 7th head `uncond_rem_hp_frac` (and `exp_rem_hp_frac` alias) target extraction & forward range [0, 1].
  3. Gate 1 (D2): Homogeneous multi-copy card 1 -> 2 token split max |delta_risk| <= 5e-5 in FP32.
  4. Gate 2 (Low-HP bound): 1,000 random synthetic extreme low-HP inputs (HP in [1, 35], including HP=1
     and adversarial large positive head bias) have 0 violations of `surv_p90_hp >= HP` and preserve
     `0 <= p10 <= p50 <= p90 < HP`.
  5. Gate 3 (Dual-mode ArrivalHPHead v2.3): unclipped `max_hp + delta` output (`door_hp > max_hp` supported),
     exact parity between `h_final=None` and `has_h_final=0`, finite outputs for `has_h_final in {0, 1}`,
     backward compatibility with v2.1/v2.2 checkpoints, and single-frame CPU latency < 0.3 ms.
"""
from __future__ import annotations

import gc
import random
import sys
import time
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = ROOT / "server"
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from radar_dataset import (  # noqa: E402
    CARD_STATIC_DIM_V21,
    ENCOUNTERS_24,
    POTION_STATIC_DIM_V21,
    RELIC_STATIC_DIM_V21,
    RadarDataset,
    RadarFeatureBuilder,
    collate_radar_batch,
)
from radar_model import (  # noqa: E402
    ARRIVAL_FEAT_DIM,
    ArrivalHPHead,
    RadarNetV21,
    RadarNetV21Config,
)


class TestRadarNetV23(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(4)
        vocab_dir = ROOT / "vocab"
        cls.builder = RadarFeatureBuilder(
            vocab_dir / "vocab.json",
            vocab_dir / "catalog.json",
            card_static_dim=CARD_STATIC_DIM_V21,
            relic_static_dim=RELIC_STATIC_DIM_V21,
            potion_static_dim=POTION_STATIC_DIM_V21,
        )
        cls.cfg_v23 = RadarNetV21Config(
            n_cards=cls.builder.n_cards,
            n_relics=cls.builder.n_relics,
            n_potions=cls.builder.n_potions,
            n_enchants=cls.builder.n_enchants,
            n_chars=max(16, cls.builder.n_chars),
            n_acts=4,
            n_encounters=36,
            n_outputs=7,
            d_model=256,
            n_heads=4,
            n_enc_layers=3,
            n_dec_layers=2,
            d_ff=768,
            dropout=0.0,
            card_static_dim=CARD_STATIC_DIM_V21,
            relic_static_dim=RELIC_STATIC_DIM_V21,
            potion_static_dim=POTION_STATIC_DIM_V21,
            use_count_weighted_attn=True,
            use_2d_death_temp=True,
            n_potion_policies=3,
            bounded_low_hp_head=True,
        )

    def test_tf32_globally_disabled(self) -> None:
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
        self.assertFalse(torch.backends.cudnn.allow_tf32)

    def test_uncond_rem_hp_frac_target_and_relic_pair_indexing(self) -> None:
        base_rec = {
            "state_id": "s0_rel_base",
            "character": "IRONCLAD",
            "act_index": 0,
            "act_name": "OVERGROWTH",
            "act_floor": 6,
            "total_floor": 6,
            "hp": 50,
            "max_hp": 80,
            "gold": 120,
            "deck": [["STRIKE_IRONCLAD", 0, "", 4], ["DEFEND_IRONCLAD", 0, "", 4], ["BASH", 0, "", 1]],
            "relics": [["BURNING_BLOOD", -1]],
            "potions": [],
            "targets": {
                ENCOUNTERS_24[0]: {
                    "hp_fork": 50,
                    "outcome_k": [1, 1, 2, 2],  # 2 wins (40 HP, 20 HP), 2 deaths (0 HP)
                    "hp_end_k": [40, 20, 0, 0],
                    "pots_used_k": [0, 1, 0, 0],
                }
            },
        }
        cf_rec = {
            **base_rec,
            "state_id": "s0_rel_mut",
            "base_state_id": "s0_rel_base",
            "cf_type": "relic_pickup_mut",
            "hp": 64,
            "max_hp": 94,
            "relics": [["BURNING_BLOOD", -1], ["MANGO", -1]],
        }
        ds = RadarDataset([base_rec, cf_rec], self.builder, encounters=ENCOUNTERS_24)
        self.assertEqual(len(ds.strict_relic_pairs), 1)
        self.assertEqual(ds.strict_relic_pairs[0], (0, 1))

        # Expected uncond_rem_hp_frac = (40/80 + 20/80 + 0 + 0) / 4 = 0.75 / 4 = 0.1875
        t0 = ds.targets[0]
        self.assertAlmostEqual(float(t0["uncond_rem_hp_frac"][0]), 0.1875, places=6)
        self.assertAlmostEqual(float(t0["exp_rem_hp_frac"][0]), 0.1875, places=6)
        batch = collate_radar_batch([ds[0], ds[1]])
        self.assertIn("uncond_rem_hp_frac", batch)
        self.assertIn("exp_rem_hp_frac", batch)

    def test_d2_homogeneous_token_split_invariance_le_5e5(self) -> None:
        torch.manual_seed(20261210)
        model = RadarNetV21(self.cfg_v23).eval()
        sample_cards = [c for c in self.builder.card_to_id.keys() if not c.startswith("DEPRECATED")][:30]
        sample_relics = [r for r in self.builder.relic_to_id.keys() if not r.startswith("DEPRECATED")][:15]
        rng = random.Random(20261210)

        max_delta_risk = 0.0
        for case_i in range(40):
            hp = rng.randint(1, 85)
            max_hp = max(hp, rng.randint(60, 100))
            c0, c1, c2 = rng.sample(sample_cards, 3)
            rec = {
                "character": "IRONCLAD",
                "act_index": case_i % 3,
                "act_name": ("OVERGROWTH", "HIVE", "GLORY")[case_i % 3],
                "act_floor": rng.randint(1, 15),
                "total_floor": rng.randint(1, 48),
                "hp": hp,
                "max_hp": max_hp,
                "gold": rng.randint(0, 400),
                "deck": [[c0, 0, "", rng.randint(2, 5)], [c1, 1, "", 2], [c2, 0, "", 1]],
                "relics": [[sample_relics[case_i % len(sample_relics)], -1]],
                "potions": [],
            }
            e_merged = self.builder.encode_state(rec)
            e_split = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in e_merged.items()}
            c_old = float(e_merged["card_cnts"][0])
            e_split["card_cnts"] = np.append(e_merged["card_cnts"].copy(), np.float32(1.0))
            e_split["card_cnts"][0] = np.float32(c_old - 1.0)
            for ak in ("card_ids", "card_upgs", "card_enchs", "card_total_cnts"):
                e_split[ak] = np.append(e_merged[ak], e_merged[ak][0])
            e_split["card_static"] = np.concatenate([e_merged["card_static"], e_merged["card_static"][0:1]], axis=0)

            with torch.no_grad():
                o0 = model(collate_radar_batch([e_merged]))
                o1 = model(collate_radar_batch([e_split]))
            r0 = o0["p_death"][0] * 100.0 + (1.0 - o0["p_death"][0]) * o0["surv_mean_hp"][0]
            r1 = o1["p_death"][0] * 100.0 + (1.0 - o1["p_death"][0]) * o1["surv_mean_hp"][0]
            diff = float((r1 - r0).abs().max().item())
            max_delta_risk = max(max_delta_risk, diff)
            self.assertLessEqual(
                float((o1["uncond_rem_hp_frac"][0] - o0["uncond_rem_hp_frac"][0]).abs().max().item()),
                1e-6,
            )

        self.assertLessEqual(max_delta_risk, 5.0e-5, f"D2 split invariance {max_delta_risk:.6e} > 5e-5")

    def test_1000_extreme_low_hp_inputs_zero_p90_violations(self) -> None:
        torch.manual_seed(20261211)
        model = RadarNetV21(self.cfg_v23).eval()
        # Push final head linear bias strongly positive (+12.0) on loss/quantile channels so an unbounded
        # softplus head would output p90 > 350 HP on 100% of rows; topological bound must still yield 0 violations!
        with torch.no_grad():
            final_lin = model.head[-1]
            assert isinstance(final_lin, torch.nn.Linear)
            final_lin.bias[1:5].fill_(12.0)

        rng = random.Random(20261211)
        sample_cards = [c for c in self.builder.card_to_id.keys() if not c.startswith("DEPRECATED")][:40]
        sample_relics = [r for r in self.builder.relic_to_id.keys() if not r.startswith("DEPRECATED")][:20]
        encoded_items = []
        hps: list[int] = []
        for i in range(1000):
            # Explicitly cover HP=1, HP=2, ..., HP=35 across 1,000 synthetic states
            hp = (i % 35) + 1 if i < 350 else rng.randint(1, 35)
            max_hp = rng.randint(max(hp, 45), 110)
            c_pick = rng.sample(sample_cards, 4)
            rec = {
                "character": ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")[i % 6],
                "act_index": i % 3,
                "act_name": ("OVERGROWTH", "UNDERDOCKS", "HIVE", "GLORY")[i % 4],
                "act_floor": rng.randint(1, 16),
                "total_floor": rng.randint(1, 50),
                "hp": hp,
                "max_hp": max_hp,
                "gold": rng.randint(0, 500),
                "deck": [[c_pick[0], 0, "", 3], [c_pick[1], 1, "", 2], [c_pick[2], 0, "", 2], [c_pick[3], 1, "", 1]],
                "relics": [[sample_relics[i % len(sample_relics)], -1]],
                "potions": [],
            }
            encoded_items.append(self.builder.encode_state(rec))
            hps.append(hp)

        violations = 0
        quantile_order_violations = 0
        with torch.no_grad():
            for off in range(0, 1000, 125):
                batch = collate_radar_batch(encoded_items[off : off + 125])
                out = model(batch)
                p10 = out["surv_p10_hp"].cpu().numpy()
                p50 = out["surv_p50_hp"].cpu().numpy()
                p90 = out["surv_p90_hp"].cpu().numpy()
                smean = out["surv_mean_hp"].cpu().numpy()
                rem = out["uncond_rem_hp_frac"].cpu().numpy()
                self.assertTrue(np.all(np.isfinite(p90)))
                self.assertTrue(np.all((rem >= 0.0) & (rem <= 1.0)))
                hp_col = np.asarray(hps[off : off + 125], dtype=np.float32)[:, None]
                violations += int(np.sum(p90 >= hp_col))
                violations += int(np.sum(smean >= hp_col))
                quantile_order_violations += int(np.sum((p10 < -1e-6) | (p50 + 1e-6 < p10) | (p90 + 1e-6 < p50)))

        self.assertEqual(violations, 0, f"Expected 0 p90 >= HP violations across 1,000 low-HP states, got {violations}")
        self.assertEqual(quantile_order_violations, 0)

    def test_dual_mode_arrival_hp_head_v23_unclipped_and_latency(self) -> None:
        torch.manual_seed(20261212)
        head = ArrivalHPHead(
            in_dim=ARRIVAL_FEAT_DIM,
            hidden=128,
            dropout=0.0,
            unclipped_residual=True,
            h_final_dim=384,
        ).eval()

        # At initialization, h_final_proj and has_h_proj are zero-initialized so has_h_final=0 and has_h_final=1 agree
        x = torch.randn(4, ARRIVAL_FEAT_DIM, dtype=torch.float32)
        x[:, 1] = 0.80  # max_hp = 80
        h0 = torch.randn(1, 384, dtype=torch.float32)
        with torch.no_grad():
            out_none = head(x)
            out_zero_flag = head(x, h_final=h0, has_h_final=0.0)
            out_nan_zero = head(x, h_final=torch.full((4, 384), float("nan")), has_h_final=0.0)
            out_init_one = head(x, h_final=h0, has_h_final=1.0)
        self.assertTrue(torch.allclose(out_none["door_hp_frac"], out_zero_flag["door_hp_frac"], atol=1e-7))
        self.assertTrue(torch.allclose(out_none["door_hp_frac"], out_nan_zero["door_hp_frac"], atol=1e-7))
        self.assertTrue(torch.all(torch.isfinite(out_nan_zero["door_hp_frac"])))
        self.assertTrue(torch.allclose(out_none["door_hp_frac"], out_init_one["door_hp_frac"], atol=1e-7))

        # Non-zero learned h_final_proj + positive out_head bias -> unclipped door_hp > max_hp & distinct fusion mode
        with torch.no_grad():
            assert head.h_final_proj is not None and head.has_h_proj is not None
            torch.nn.init.normal_(head.h_final_proj.weight, std=0.15)
            torch.nn.init.normal_(head.has_h_proj.weight, std=0.10)
            head.out_head.bias[0] = 2.0  # softplus(>=2.0) > 2.12 => door_hp > max_hp

            out_pure = head(x, h_final=None, has_h_final=0.0)
            out_pure_z = head(x, h_final=torch.zeros(4, 384), has_h_final=0.0)
            out_fused = head(x, h_final=h0, has_h_final=1.0)

        self.assertTrue(torch.all(torch.isfinite(out_pure["door_hp_frac"])))
        self.assertTrue(torch.all(torch.isfinite(out_fused["door_hp_frac"])))
        self.assertTrue(torch.all(torch.isfinite(out_fused["wipe_prob"])))
        self.assertTrue(torch.allclose(out_pure["door_hp_frac"], out_pure_z["door_hp_frac"], atol=1e-7))
        self.assertGreater(float(out_fused["door_hp_frac"].max().item()), 1.0, "ArrivalHPHead v2.3 must allow > max_hp!")
        self.assertGreater(float(out_fused["door_hp_delta_from_max"].max().item()), 0.0)
        self.assertGreater(float((out_fused["door_hp_frac"] - out_pure["door_hp_frac"]).abs().max().item()), 1e-4)

        # Legacy v2.1/v2.2 backward compatibility (no h_final_proj keys in state_dict, bounded in (0, 1))
        legacy_head = ArrivalHPHead(in_dim=ARRIVAL_FEAT_DIM, hidden=128, dropout=0.0).eval()
        self.assertNotIn("h_final_proj.weight", legacy_head.state_dict())
        with torch.no_grad():
            leg_out = legacy_head(x)
        self.assertTrue(torch.all((leg_out["door_hp_frac"] > 0.0) & (leg_out["door_hp_frac"] <= 1.0)))

        # Single-frame latency benchmark (< 0.3 ms for BOTH has_h_final=0 and has_h_final=1 under production num_threads=1)
        x_1 = x[:3].contiguous()  # Typical 3 map branches on a single MAP frame
        h_1 = h0.contiguous()
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with torch.no_grad():
                for _ in range(20):
                    _ = head(x_1, h_final=None, has_h_final=0.0)
                    _ = head(x_1, h_final=h_1, has_h_final=1.0)
                gc.collect()
                t_m0: list[float] = []
                t_m1: list[float] = []
                for _ in range(5):
                    t0 = time.perf_counter()
                    for _ in range(300):
                        _ = head(x_1, h_final=None, has_h_final=0.0)
                    t_m0.append(((time.perf_counter() - t0) * 1000.0) / 300.0)

                    t1 = time.perf_counter()
                    for _ in range(300):
                        _ = head(x_1, h_final=h_1, has_h_final=1.0)
                    t_m1.append(((time.perf_counter() - t1) * 1000.0) / 300.0)
        finally:
            torch.set_num_threads(prev_threads)

        self.assertLess(min(t_m0), 0.30, f"Pure-coach ArrivalHPHead latency {min(t_m0):.4f} ms >= 0.30 ms")
        self.assertLess(min(t_m1), 0.30, f"Whitebox-fused ArrivalHPHead latency {min(t_m1):.4f} ms >= 0.30 ms")


if __name__ == "__main__":
    unittest.main()
