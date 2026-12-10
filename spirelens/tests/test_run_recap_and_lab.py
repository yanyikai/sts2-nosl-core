"""Tests for Direction 7 (Controversy Lab), Direction 8 (On-demand Combat Ablation), and Direction 9 (Run Recap & Bookmarks)."""
from __future__ import annotations

import base64
import gzip
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
sys.path.append(str(ROOT / "research"))

import ablation_engine as ae
import controversy_lab as clab
from run_recap import RunRecapTracker
from spire.proto import parse_frame


def load_samples() -> dict[str, bytes]:
    with gzip.open(ROOT / "tests/phase2_sample_frames.json.gz", "rt", encoding="utf-8") as fh:
        raw = json.load(fh)
    return {k: base64.b64decode(v.get("raw_b64") or v["frame_b64"]) for k, v in raw.items()}


class RunRecapUnitTests(unittest.TestCase):
    def test_combat_surprise_divergence_and_bookmark_roundtrip(self):
        tracker = RunRecapTracker()
        samples = load_samples()

        # 1. Macro CARD_REWARD frame where policy prefers action 3 (82%) over action 1 (15%)
        tracker.observe_frame(
            game_id="g1",
            screen_kind="CARD_REWARD",
            state={"character": "IRONCLAD", "floor": 5, "hp": 59, "max_hp": 80, "gold": 99, "potions": ["FIRE_POTION"]},
            raw_bytes=samples["CARD_REWARD"],
            action_labels=["Skip", "Iron Wave", "Cinder", "Ashen Strike"],
            prev_action=-1,
            policy_out={
                "mounted": True,
                "ok": True,
                "top_action_idx": 3,
                "candidates": [
                    {"action_idx": 3, "label": "Ashen Strike", "prob": 0.82},
                    {"action_idx": 1, "label": "Iron Wave", "prob": 0.15},
                ],
            },
            combat_out=None,
            ablation_out={"status": "verified", "summary": "血量为 22 HP 时改选 [Iron Wave]，为 23 HP 时仍选 [Skip]"},
        )
        with tempfile.TemporaryDirectory() as td:
            bm_path = Path(td) / "bm1.json"
            bm = tracker.add_bookmark("g1", note="铁波还是余烬打击？", export_path=bm_path)
            self.assertTrue(bm["ok"])
            self.assertEqual(bm["bookmark_id"], 1)
            self.assertTrue(bm_path.is_file())
            saved = json.loads(bm_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["screen_kind"], "CARD_REWARD")
            self.assertTrue(saved["frame_b64"])
            # Bookmark JSON must load cleanly into controversy_lab!
            loaded_cases = clab.load_input_cases(bm_path)
            self.assertEqual(len(loaded_cases), 1)
            self.assertEqual(loaded_cases[0]["note"], "铁波还是余烬打击？")

        # 2. Player picks action 1 (diverges by 67pp!) -> enters COMBAT on floor 6
        tracker.observe_frame(
            game_id="g1",
            screen_kind="COMBAT",
            state={"character": "IRONCLAD", "floor": 6, "hp": 59, "max_hp": 80, "gold": 99, "potions": ["FIRE_POTION"]},
            raw_bytes=samples["COMBAT"],
            action_labels=["End Turn", "Strike"],
            prev_action=1,
            policy_out=None,
            combat_out={"encounter_id": "SLIMED_ELITE", "encounter_name": "测试精英", "net_loss": 12.0, "death": 0.05},
            ablation_out=None,
        )

        # 3. Combat ends -> returns to MAP at 14 HP (actual net loss = 45, surprise = +33, used 1 potion, close call!)
        tracker.observe_frame(
            game_id="g1",
            screen_kind="MAP",
            state={"character": "IRONCLAD", "floor": 6, "hp": 14, "max_hp": 80, "gold": 120, "potions": []},
            raw_bytes=samples["MAP"],
            action_labels=["Route A", "Route B"],
            prev_action=-1,
            policy_out=None,
            combat_out=None,
            ablation_out=None,
        )

        recap = tracker.build_recap("g1", lang="zh")
        self.assertTrue(recap["ok"])
        self.assertEqual(recap["combats_logged"], 1)
        self.assertEqual(recap["divergences_logged"], 1)
        self.assertEqual(recap["bookmarks_count"], 1)
        c0 = recap["top_combat_surprises"][0]
        self.assertEqual(c0["actual_net_loss"], 45)
        self.assertEqual(c0["surprise_hp"], 33.0)
        self.assertEqual(c0["potions_used"], 1)
        self.assertTrue(c0["close_call"])
        d0 = recap["top_divergences"][0]
        self.assertEqual(d0["player_label"], "Iron Wave")
        self.assertEqual(d0["policy_label"], "Ashen Strike")
        self.assertIn("Top-3 惊险战斗", recap["markdown"])
        self.assertIn("Top-3 局外人机分歧点", recap["markdown"])
        json.dumps(recap, allow_nan=False)


@unittest.skipUnless(os.environ.get("SPIRELENS_TEST_POLICY"), "set SPIRELENS_TEST_POLICY to SpireAdvisor/models")
class RealCombatAblationAndControversyLabTests(unittest.TestCase):
    def test_on_demand_combat_ablation_and_runtime_ops(self):
        import torch
        from spirelens_server import SpireLensRuntime

        source = Path(os.environ["SPIRELENS_TEST_POLICY"])
        ic_ckpt = source / "IRONCLAD-s49r4-h18-v97070-ema.pt" if source.is_dir() else source
        if not ic_ckpt.is_file():
            self.skipTest("requires Ironclad v2.2 model")
        torch.set_num_threads(4)
        radar_ckpts = sorted((ROOT / "models").glob("RadarNet_v21_IRONCLAD.pt"))
        if not radar_ckpts:
            self.skipTest("requires RadarNet_v21_IRONCLAD.pt")

        rt = SpireLensRuntime(ROOT / "vocab", radar_ckpts, policy_ckpt=ic_ckpt, device="cpu", policy_device="cpu")
        samples = load_samples()

        # Infer COMBAT frame (must remain fast & not auto-run combat ablation!)
        r_c = rt.handle_request({"op": "infer", "id": 1, "game": "rt_c", "attribution": True}, samples["COMBAT"])
        self.assertTrue(r_c["ok"])
        self.assertNotIn("ablation", r_c["rationale"])

        # Now request on-demand combat_ablation!
        r_ca = rt.handle_request({"op": "combat_ablation", "game": "rt_c", "time_limit": 20.0}, b"")
        self.assertTrue(r_ca["ok"], r_ca)
        abl = r_ca["ablation"]
        self.assertEqual(abl["status"], "verified")
        self.assertEqual(abl["screen_kind"], "COMBAT")
        self.assertTrue(abl["extra"]["on_demand_only"])
        self.assertTrue(abl["bullets"])
        json.dumps(r_ca, allow_nan=False)

        # Bookmark & run_recap RPCs over runtime
        r_bm = rt.handle_request({"op": "bookmark", "game": "rt_c", "note": "首回合关键抉择"}, b"")
        self.assertTrue(r_bm["ok"])
        self.assertEqual(r_bm["bookmark_id"], 1)
        r_rc = rt.handle_request({"op": "run_recap", "game": "rt_c", "lang": "zh"}, b"")
        self.assertTrue(r_rc["ok"])
        self.assertEqual(r_rc["bookmarks_count"], 1)
        self.assertIn("首回合关键抉择", r_rc["markdown"])

    def test_controversy_lab_end_to_end_markdown_report(self):
        source = Path(os.environ["SPIRELENS_TEST_POLICY"])
        ic_ckpt = source / "IRONCLAD-s49r4-h18-v97070-ema.pt" if source.is_dir() else source
        if not ic_ckpt.is_file():
            self.skipTest("requires Ironclad v2.2 model")
        with tempfile.TemporaryDirectory() as td:
            out_md = Path(td) / "report.md"
            rc = clab.main([
                "--input", str(ROOT / "tests/phase2_sample_frames.json.gz"),
                "--screen", "CARD_REWARD",
                "--policy", str(ic_ckpt),
                "--out", str(out_md),
            ])
            self.assertEqual(rc, 0)
            txt = out_md.read_text(encoding="utf-8")
            self.assertIn("SpireLens 社区争议裁决实验报告", txt)
            self.assertIn("血量为 22 HP 时改选", txt)
            self.assertIn("为 23 HP 时仍选", txt)
            self.assertNotIn("血量 ≤ 22 HP", txt)
            expected_radar_ver = json.loads((ROOT / "tests/eval_v21_all_chars_summary.json").read_text(encoding="utf-8"))["version"]
            self.assertIn(f"radarnet_{expected_radar_ver}", txt)
            self.assertIn("独立雷达短线风险体检", txt)
            self.assertIn("CRN", txt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
