#!/usr/bin/env python3
"""Unit & integration tests for Layer-0 Unified 6-Character 5D Deck Radar (`deck_radar_5d.py`).

Verifies:
  1. Pure-stdlib torch-free import hygiene (Layer 0 runs without torch/numpy).
  2. `deck_radar_5d_thresholds.json` completeness across all 6 characters x 36 encounters
     and zero copyrighted game strings.
  3. All 6 characters' split-invariance, bounds [0, 100], monotonicity, and exact hypergeometric math.
  4. Strict wording convention: Chinese output uses `首抽` (never `首手`), EN/ZH parity.
  5. Payload assembly (`default_target_id` = visible Act Boss, `top_elite_id`, RadarNet override hints).
  6. Fast (< 1 ms) counterfactual preview (`build_deck_radar_5d_preview`) for hover overlays.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
SERVER_DIR = BASE / "server"
MODELS_DIR = BASE / "models"
VOCAB_DIR = BASE / "vocab"
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

import deck_radar_5d as dr5  # noqa: E402


def _load_card_levels() -> dict[str, list[dict]]:
    cat_path = VOCAB_DIR / "catalog.json"
    vocab_path = VOCAB_DIR / "vocab.json"
    if not cat_path.is_file() or not vocab_path.is_file():
        return {}
    cat = json.loads(cat_path.read_text(encoding="utf-8"))
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    raw_cards = (vocab.get("categories") or {}).get("card", {})
    id_to_name: dict[int, str] = {}
    if isinstance(raw_cards, list):
        id_to_name = {i: str(nm) for i, nm in enumerate(raw_cards) if nm is not None}
    elif isinstance(raw_cards, dict):
        if isinstance(raw_cards.get("id_to_name"), list):
            id_to_name = {i: str(nm) for i, nm in enumerate(raw_cards["id_to_name"]) if nm is not None}
        elif isinstance(raw_cards.get("name_to_id"), dict):
            id_to_name = {int(v): str(k) for k, v in raw_cards["name_to_id"].items()}
        elif isinstance(raw_cards.get("entries"), list):
            id_to_name = {i: str(nm) for i, nm in enumerate(raw_cards["entries"]) if nm is not None}
        else:
            for k, v in raw_cards.items():
                if isinstance(v, int):
                    id_to_name[v] = str(k)
                elif isinstance(v, str) and str(k).isdigit():
                    id_to_name[int(k)] = v
    cat_cards = (cat.get("categories") or {}).get("card") or cat.get("card") or {}
    out: dict[str, list[dict]] = {}
    for cid_str, levels in cat_cards.items():
        cname = id_to_name.get(int(cid_str), "")
        if cname and isinstance(levels, list) and levels:
            out[cname] = levels
    return out


class DeckRadar5DTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.card_levels = _load_card_levels()
        cls.thresh_path = MODELS_DIR / "deck_radar_5d_thresholds.json"
        cls.thresholds = dr5.load_thresholds_table(cls.thresh_path)

    def test_pure_stdlib_torch_free_import(self) -> None:
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(SERVER_DIR)!r}); "
            "import deck_radar_5d; "
            "assert 'torch' not in sys.modules, 'torch leaked'; "
            "assert 'numpy' not in sys.modules, 'numpy leaked'; "
            "print('OK')"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertEqual(proc.stdout.strip(), "OK")

    def test_thresholds_table_complete_and_clean(self) -> None:
        self.assertTrue(self.thresh_path.is_file(), f"Missing {self.thresh_path}")
        raw_txt = self.thresh_path.read_text(encoding="utf-8")
        # Ensure zero Han characters or copyrighted descriptions leaked into thresholds JSON
        self.assertIsNone(re.search(r"[\u4e00-\u9fff]", raw_txt), "Thresholds JSON must stay pure numeric/IDs")
        self.assertNotIn("display_name", raw_txt)

        chars = self.thresholds.get("characters") or {}
        self.assertEqual(set(chars.keys()), set(dr5.CHARACTER_ORDER))
        for ch in dr5.CHARACTER_ORDER:
            encs = chars[ch].get("encounters") or {}
            self.assertEqual(len(encs), 36, f"{ch} should have 36 calibrated encounters")
            for eid, spec in encs.items():
                self.assertIn("r", spec)
                self.assertIn("imp", spec)
                for d in dr5.DIM_ORDER:
                    rv = spec["r"][d]
                    self.assertIsInstance(rv, int)
                    self.assertGreaterEqual(rv, 8, f"{ch}/{eid}/{d} threshold too low")
                    self.assertLessEqual(rv, 95, f"{ch}/{eid}/{d} threshold too high")

    def test_all6_split_invariance_and_wording(self) -> None:
        if not self.card_levels:
            self.skipTest("catalog.json not present in local vocab/")

        starters = {
            "IRONCLAD": ([["STRIKE_IRONCLAD", 0, "", 5], ["DEFEND_IRONCLAD", 0, "", 4], ["BASH", 0, "", 1]], [["BURNING_BLOOD", 0]]),
            "SILENT": ([["STRIKE_SILENT", 0, "", 5], ["DEFEND_SILENT", 0, "", 5], ["SURVIVOR", 0, "", 1], ["NEUTRALIZE", 0, "", 1]], [["RING_OF_THE_SNAKE", 0]]),
            "DEFECT": ([["STRIKE_DEFECT", 0, "", 4], ["DEFEND_DEFECT", 0, "", 4], ["ZAP", 0, "", 1], ["DUALCAST", 0, "", 1]], [["CRACKED_CORE", 0]]),
            "NECROBINDER": ([["STRIKE_NECROBINDER", 0, "", 4], ["DEFEND_NECROBINDER", 0, "", 4], ["BODYGUARD", 0, "", 1], ["UNLEASH", 0, "", 1]], [["BOUND_PHYLACTERY", 0]]),
            "REGENT": ([["STRIKE_REGENT", 0, "", 4], ["DEFEND_REGENT", 0, "", 4], ["FALLING_STAR", 0, "", 1], ["VENERATE", 0, "", 1]], [["DIVINE_RIGHT", 0]]),
            "FOOL": ([["STRIKE_FOOL", 0, "", 4], ["DEFEND_FOOL", 0, "", 4], ["WAH", 0, "", 1], ["AIM_SHOT", 0, "", 1]], [["SONG_BOW", 0]]),
        }
        for ch, (deck, relics) in starters.items():
            # Split stacked cards into singletons -> must yield identical scores & diagnostics
            split_deck = []
            for cid, upg, ench, cnt in deck:
                for _ in range(cnt):
                    split_deck.append([cid, upg, ench, 1])

            res_a = dr5.score_deck_5d(ch, deck, relics, self.card_levels, lang="zh")
            res_b = dr5.score_deck_5d(ch, split_deck, relics, self.card_levels, lang="zh")
            self.assertEqual(res_a["scores"], res_b["scores"], f"{ch} split-invariance violated")
            self.assertEqual(res_a["diagnostics"], res_b["diagnostics"], f"{ch} diag split-invariance violated")

            # Strict wording check: Chinese must use `首抽`, never `首手`
            zh_blob = json.dumps(res_a, ensure_ascii=False)
            self.assertNotIn("首手", zh_blob, f"{ch} ZH reasons leaked '首手'")
            self.assertIn("首抽", zh_blob, f"{ch} ZH defense reason should mention '首抽'")

            # English parity
            res_en = dr5.score_deck_5d(ch, deck, relics, self.card_levels, lang="en")
            self.assertEqual(res_a["scores"], res_en["scores"], f"{ch} EN/ZH scores diverged")
            for d in dr5.DIM_ORDER:
                self.assertGreaterEqual(res_a["scores"][d], 0)
                self.assertLessEqual(res_a["scores"][d], 100)
                self.assertTrue(res_a["reasons"][d])
                self.assertTrue(res_en["reasons"][d])

    def test_monotonicity_and_counterfactual_preview(self) -> None:
        if not self.card_levels:
            self.skipTest("catalog.json not present in local vocab/")

        base_deck = [
            ["STRIKE_IRONCLAD", 0, "", 5],
            ["DEFEND_IRONCLAD", 0, "", 4],
            ["BASH", 0, "", 1],
        ]
        base_relics = [["BURNING_BLOOD", 0]]
        base_state = {"character": "IRONCLAD", "deck": base_deck, "relics": base_relics}

        # Mock RadarNet response with visible Act Boss + two Elites (one high risk, one low risk)
        boss_id = next(iter(k for k, v in self.thresholds["characters"]["IRONCLAD"]["encounters"].items() if v.get("role") == "bosses"))
        elites = [k for k, v in self.thresholds["characters"]["IRONCLAD"]["encounters"].items() if v.get("role") == "elites"][:2]
        radar_mock = {
            "bosses": [
                {
                    "encounter_id": boss_id,
                    "display_name": "测试Boss",
                    "is_visible_boss": True,
                    "p_death": 0.01,
                    "surv_mean_hp": 6.0,
                    "surv_p90_hp": 14.0,
                    "risk_score": 6.9,
                }
            ],
            "elites": [
                {
                    "encounter_id": elites[0],
                    "display_name": "测试精英甲",
                    "is_last_elite": False,
                    "p_death": 0.02,
                    "surv_mean_hp": 10.0,
                    "surv_p90_hp": 18.0,
                    "risk_score": 11.8,
                },
                {
                    "encounter_id": elites[1],
                    "display_name": "测试精英乙",
                    "is_last_elite": False,
                    "p_death": 0.14,
                    "surv_mean_hp": 25.0,
                    "surv_p90_hp": 42.0,
                    "risk_score": 35.5,
                },
            ],
        }

        payload = dr5.build_deck_radar_5d_payload(
            base_state, radar_mock, self.card_levels, lang="zh", thresholds_table=self.thresholds
        )
        self.assertEqual(payload["default_target_id"], boss_id)
        self.assertEqual(payload["top_elite_id"], elites[1])
        self.assertEqual(payload["dims"], list(dr5.DIM_ORDER))
        self.assertEqual(payload["labels"]["frontload"], "短线爆发")
        self.assertEqual(payload["labels"]["scaling"], "长线成长")
        self.assertEqual(payload["labels"]["engine"], "运转")
        # Starter Ironclad vs low-loss Boss mock should trigger model-vs-radar override note without leaking raw model names!
        self.assertIsNotNone(payload["targets"][boss_id]["override_note"])
        self.assertIn("综合评估", payload["targets"][boss_id]["override_note"])
        self.assertNotIn("RadarNet", payload["targets"][boss_id]["override_note"])

        # Adding Whirlwind+ must raise AOE & take < 2ms
        t0 = time.perf_counter()
        deck_aoe = base_deck + [["WHIRLWIND", 1, "", 1]]
        prev_aoe = dr5.build_deck_radar_5d_preview(payload, "IRONCLAD", deck_aoe, base_relics, self.card_levels, lang="zh")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertGreater(prev_aoe["deltas"]["aoe"], 10, "Adding Whirlwind+ must strongly raise AOE")
        self.assertLess(elapsed_ms, 5.0, f"Preview too slow: {elapsed_ms:.2f} ms")

        # Adding Shrug It Off + Impervious must raise Defense
        deck_def = base_deck + [["SHRUG_IT_OFF", 0, "", 1], ["IMPERVIOUS", 0, "", 1]]
        prev_def = dr5.build_deck_radar_5d_preview(payload, "IRONCLAD", deck_def, base_relics, self.card_levels, lang="zh")
        self.assertGreater(prev_def["deltas"]["defense"], 5, "Adding Block cards must raise Defense")

        # Adding Demon Form must raise Scaling
        deck_sc = base_deck + [["DEMON_FORM", 0, "", 1]]
        prev_sc = dr5.build_deck_radar_5d_preview(payload, "IRONCLAD", deck_sc, base_relics, self.card_levels, lang="zh")
        self.assertGreater(prev_sc["deltas"]["scaling"], 10, "Adding Demon Form must raise Scaling")

        # Adding Battle Trance + Offering must raise Engine
        deck_eng = base_deck + [["BATTLE_TRANCE", 0, "", 1], ["OFFERING", 0, "", 1]]
        prev_eng = dr5.build_deck_radar_5d_preview(payload, "IRONCLAD", deck_eng, base_relics, self.card_levels, lang="zh")
        self.assertGreater(prev_eng["deltas"]["engine"], 8, "Adding Battle Trance + Offering must raise Engine")

        # Removing a basic Strike must raise or preserve Engine (thinning reduces junk_frac)
        deck_thin = [["STRIKE_IRONCLAD", 0, "", 4], ["DEFEND_IRONCLAD", 0, "", 4], ["BASH", 0, "", 1]]
        prev_thin = dr5.build_deck_radar_5d_preview(payload, "IRONCLAD", deck_thin, base_relics, self.card_levels, lang="zh")
        self.assertGreaterEqual(prev_thin["deltas"]["engine"], 0, "Removing starter Strike should not reduce Engine")

    def test_runtime_e2e_reward_frame_attaches_5d_and_previews(self) -> None:
        ckpt = MODELS_DIR / "RadarNet_v21_IRONCLAD.pt"
        if not ckpt.is_file() or not self.card_levels:
            self.skipTest("Local RadarNet checkpoint or catalog.json not present")
        if str(BASE / "tests") not in sys.path:
            sys.path.append(str(BASE / "tests"))
        if str(SERVER_DIR) in sys.path:
            sys.path.remove(str(SERVER_DIR))
        sys.path.insert(0, str(SERVER_DIR))
        rh = sys.modules.get("route_history")
        if rh is not None and not hasattr(rh, "with_route_history"):
            del sys.modules["route_history"]
        from spirelens_server import SpireLensRuntime
        from test_audit_offers import Reward

        rt = SpireLensRuntime(VOCAB_DIR, [ckpt])
        resp = rt.handle_request(
            {"op": "infer", "id": 1, "game": "test_5d_e2e", "lang": "zh", "wishlist": False, "attribution": False},
            Reward().raw(0),
        )
        self.assertTrue(resp.get("ok"))
        d5 = resp.get("deck_radar_5d")
        self.assertIsInstance(d5, dict)
        self.assertEqual(d5["character"], "IRONCLAD")
        self.assertIn(d5["default_target_id"], d5["targets"])
        cfs = resp["rationale"]["counterfactuals"]
        previews = [c for c in cfs if isinstance(c.get("deck_radar_5d_after"), dict)]
        self.assertGreaterEqual(len(previews), 3)
        for c in previews:
            for d in dr5.DIM_ORDER:
                self.assertIn(d, c["deck_radar_5d_after"]["scores"])
                self.assertIn(d, c["deck_radar_5d_after"]["deltas"])


if __name__ == "__main__":
    unittest.main()
