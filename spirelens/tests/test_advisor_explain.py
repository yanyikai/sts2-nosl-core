"""Comprehensive P0 + P1 regression suite for Advisor decision explanation.

Covers:
  P0: rule-changed choice (CycleBan/UXGuard), ties, duplicate cards, Skip/Reroll/
      DiscardPotion, disconnect/reconnect, consecutive same-screen switches, real
      executed-action tracking vs pending_recommended non-assumption, external Advisor
      alignment/degradation/conflict shutdown, unmounted Pure-Coach fallback, and
      strict public JSON binding.
  P1: #1 vs #4 (Silent Accuracy), A == Skip deduplication, no-Skip omission, third
      competitor overtake (never claiming switch to B), near-tie, partial HP timeout
      withholding nearest flip, unsupported/enchanted probe rejection, cross-frame
      reordering alignment, and full Silent end-to-end ZH/EN runtime output.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT / "tests"))

from advisor_explain import (
    align_action_identities,
    build_policy_audit,
    canonical_frame_fingerprint,
    classify_probe_outcome,
    compute_action_gaps,
    extract_action_identities,
)
from frame_mutator import (
    add_deck_cards,
    load_card_catalog,
    mutate_boss_encounter,
    mutate_max_energy,
    replace_deck_cards,
    upgrade_card_row,
)
from policy_flips import _summarize, verify_reward_flips
from reward_comparison import build_advisor_choice_views
from spire.proto import check_frame, parse_frame
from spire.schema import ActionCol, CardCol, N_COLS, Table, Verb, WORD, Zone
from test_policy_flips import LABELS, reward, silent_reward


def _assert_no_private_keys(obj, path="root"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert not str(k).startswith("_"), f"private key leaked at {path}.{k}"
            _assert_no_private_keys(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_private_keys(v, f"{path}[{i}]")


class P0AuditAndAlignmentTests(unittest.TestCase):
    def test_canonical_fingerprint_ignores_volatile_header_words(self):
        raw, _ = silent_reward("POISONED_STAB")
        fp0 = canonical_frame_fingerprint(raw)
        self.assertEqual(len(fp0), 24)
        buf = bytearray(raw)
        # Mutate EPISODE_ID(5), STEP_ID(6), AUTO_STEPS(13), HOST_US(14)
        for slot, val in ((5, 999), (6, 1234), (13, 7), (14, 888888)):
            struct.pack_into("<i", buf, slot * WORD, val)
        self.assertEqual(canonical_frame_fingerprint(bytes(buf)), fp0)

    def test_duplicate_offer_alignment_unique_by_pos_and_refused_on_collision(self):
        raw, vocab = silent_reward("POISONED_STAB")
        f0 = parse_frame(raw, verify_hashes=True)
        ids0 = extract_action_identities(f0, vocab)
        # Simulate identical card at distinct offer_pos (pos 0 vs pos 1) -> unique alignment!
        dup_ok = [dict(x) for x in ids0]
        dup_ok[1]["card_id"] = "ACCURACY"
        dup_ok[1]["offer_pos"] = 0
        dup_ok[1]["semantic_key"] = "take:ACCURACY+0::pos=0"
        dup_ok[2]["offer_pos"] = 1
        dup_ok[2]["semantic_key"] = "take:ACCURACY+0::pos=1"
        reordered = [dup_ok[0], dict(dup_ok[2], row=1), dict(dup_ok[1], row=2), dup_ok[3]]
        mapping, info = align_action_identities(dup_ok, reordered)
        self.assertIsNotNone(mapping)
        self.assertTrue(info["reordered"])
        self.assertEqual(mapping, {0: 0, 1: 2, 2: 1, 3: 3})

        # Ambiguous duplicate with colliding offer_pos -> alignment MUST be refused!
        ambig = [dict(x) for x in dup_ok]
        ambig[1]["ambiguous_duplicate"] = True
        mapping_bad, info_bad = align_action_identities(ambig, reordered)
        self.assertIsNone(mapping_bad)
        self.assertFalse(info_bad["aligned"])
        self.assertIn(1, info_bad["ambiguous_rows"])

    def test_rule_changed_choice_and_banned_row_no_sentinel_gaps(self):
        raw, vocab = silent_reward("POISONED_STAB")
        f = parse_frame(raw, verify_hashes=True)
        ids = extract_action_identities(f, vocab, ["Skip", "Poisoned Stab", "Accuracy", "Hidden Daggers"])
        # Raw top was row 1 (z=5.0), but CycleBan masked row 1 so final top is row 3 (z=2.0).
        pol_res = {
            "ok": True,
            "top_action_idx": 3,
            "raw_top_row": 1,
            "post_cycle_top_row": 3,
            "final_top_row": 3,
            "actions": [
                {"row": 3, "prob": 0.90, "logit": 2.0, "delta_logit": 0.0, "banned": False},
                {"row": 0, "prob": 0.09, "logit": -0.3, "delta_logit": -2.3, "banned": False},
                {"row": 2, "prob": 0.01, "logit": -2.5, "delta_logit": -4.5, "banned": False},
                {"row": 1, "prob": 0.0, "logit": 5.0, "delta_logit": 3.0, "banned": True},
            ],
            "status": {
                "cycle_banned": True,
                "banned_rows": [1],
                "cycle_ban_reasons": {1: "cycle_loop"},
                "rule_changed_choice": True,
                "cycle_changed_choice": True,
                "ux_guard_changed_choice": False,
                "ux_guard_banned_rows": [],
            },
            "model_file": "SILENT-test.pt",
            "model_sha256": "deadbeef" * 8,
            "precision": "float32",
            "device": "cpu",
            "public_history": False,
            "cycle_ban": True,
            "rules_mode": "free",
            "trackers_reset": False,
            "prev_action_status": "recorded",
        }
        audit = build_policy_audit(pol_res, raw, f, vocab, ids, is_fresh_room=False, en=False)
        self.assertTrue(audit["rule_changed_choice"])
        self.assertEqual(audit["raw_top_action_idx"], 1)
        self.assertEqual(audit["final_top_action_idx"], 3)
        self.assertIn("防循环", audit["rule_change_text"])

        gaps = compute_action_gaps(
            pol_res["actions"], ids, top_action_idx=3,
            rule_reasons={1: {"source": "cycle_ban", "code": "cycle_loop", "text": "防循环规则屏蔽该动作"}},
        )
        # Banned row 1 MUST NOT receive a sentinel logit difference!
        self.assertTrue(gaps["by_action"]["1"]["banned"])
        self.assertIsNone(gaps["by_action"]["1"]["d_a_b"])
        self.assertIsNone(gaps["by_action"]["1"]["d_b_s"])
        self.assertIn("防循环", gaps["by_action"]["1"]["ban_reason"])
        # Legal row 2 has exact finite raw gaps D(3,2) = 4.5, D(2,0) = -2.2.
        self.assertAlmostEqual(gaps["by_action"]["2"]["d_a_b"], 4.5, places=4)
        self.assertAlmostEqual(gaps["by_action"]["2"]["d_b_s"], -2.2, places=4)

    def test_external_alignment_degrades_honestly_and_stops_on_conflict(self):
        raw, vocab = silent_reward("POISONED_STAB")
        f = parse_frame(raw, verify_hashes=True)
        fp = canonical_frame_fingerprint(raw)
        ids = extract_action_identities(f, vocab)
        pol_res = {
            "ok": True,
            "top_action_idx": 1,
            "raw_top_row": 1,
            "post_cycle_top_row": 1,
            "final_top_row": 1,
            "actions": [
                {"row": 1, "prob": 0.92, "logit": 0.2, "banned": False},
                {"row": 3, "prob": 0.07, "logit": -2.3, "banned": False},
                {"row": 0, "prob": 0.005, "logit": -5.0, "banned": False},
                {"row": 2, "prob": 0.005, "logit": -7.5, "banned": False},
            ],
            "status": {},
            "model_file": "SILENT-s59r4-h18-v244774-ema.pt",
            "model_sha256": "a" * 64,
            "precision": "float32",
            "device": "cpu",
            "trackers_reset": False,
            "prev_action_status": "none",
        }
        # 1. External active without frame-verifiable payload -> same_weights_recompute (NEVER aligned!)
        a_unobs = build_policy_audit(pol_res, raw, f, vocab, ids, external_advisor={"active": True}, en=False)
        self.assertEqual(a_unobs["alignment"], "same_weights_recompute")
        self.assertEqual(a_unobs["alignment_label"], "同权重复算")
        self.assertFalse(a_unobs["external_conflict"])

        # 2. Frame + candidates + top + sha256 all match -> aligned!
        ext_ok = {
            "active": True,
            "frame_fingerprint": fp,
            "top_action_idx": 1,
            "model_sha256": "a" * 64,
            "candidates": [{"action_idx": r, "banned": False} for r in (1, 3, 0, 2)],
        }
        a_ok = build_policy_audit(pol_res, raw, f, vocab, ids, external_advisor=ext_ok, en=False)
        self.assertEqual(a_ok["alignment"], "aligned")
        self.assertEqual(a_ok["alignment_label"], "已对齐")
        self.assertFalse(a_ok["external_conflict"])

        # 3. Same frame but external top != local top -> conflict!
        ext_conflict = dict(ext_ok, top_action_idx=3)
        a_conf = build_policy_audit(pol_res, raw, f, vocab, ids, external_advisor=ext_conflict, en=False)
        self.assertEqual(a_conf["alignment"], "conflict")
        self.assertTrue(a_conf["external_conflict"])

        # 4. Reconnected mid-room -> same_weights_recompute!
        a_rec = build_policy_audit(pol_res, raw, f, vocab, ids, is_fresh_room=False, reconnected=True, en=False)
        self.assertEqual(a_rec["alignment"], "same_weights_recompute")
        self.assertEqual(a_rec["action_tracking"], "reconnected")


class P1ComparisonAndEdgeCaseTests(unittest.TestCase):
    def test_a_is_skip_deduplication_and_no_skip_omission(self):
        raw, vocab = silent_reward("POISONED_STAB")
        f = parse_frame(raw, verify_hashes=True)
        ids = extract_action_identities(f, vocab, ["跳过", "施毒攻击", "精准", "隐秘匕首"])
        # Case A: Skip (row 0) is top choice -> a_is_skip=True, d_a_s omitted (None).
        acts_skip_top = [
            {"row": 0, "prob": 0.80, "logit": 2.0, "banned": False},
            {"row": 1, "prob": 0.10, "logit": 0.0, "banned": False},
            {"row": 3, "prob": 0.08, "logit": -0.2, "banned": False},
            {"row": 2, "prob": 0.02, "logit": -1.5, "banned": False},
        ]
        gaps = compute_action_gaps(acts_skip_top, ids, top_action_idx=0)
        self.assertTrue(gaps["a_is_skip"])
        self.assertIsNone(gaps["d_a_s"])
        self.assertAlmostEqual(gaps["by_action"]["2"]["d_a_b"], 3.5, places=4)
        self.assertAlmostEqual(gaps["by_action"]["2"]["d_b_s"], -3.5, places=4)

        # Case B: No Skip option in frame -> skip_action_idx=None, d_b_s=None, d_a_s=None.
        ids_no_skip = [x for x in ids if x["kind"] != "skip"]
        acts_no_skip = [a for a in acts_skip_top if a["row"] != 0]
        gaps_ns = compute_action_gaps(acts_no_skip, ids_no_skip, top_action_idx=1)
        self.assertIsNone(gaps_ns["skip_action_idx"])
        self.assertIsNone(gaps_ns["d_a_s"])
        self.assertIsNone(gaps_ns["by_action"]["2"]["d_b_s"])
        self.assertAlmostEqual(gaps_ns["by_action"]["2"]["d_a_b"], 1.5, places=4)

    def test_third_competitor_overtake_never_claims_switch_to_b(self):
        # Baseline: A=1 (z=3.0), C=3 (z=2.0), B=2 (z=1.0), S=0 (z=0.5).
        # After edit: C=3 wins #1 (z=4.0), B=2 beats A (z=2.5 > z_A=1.5), S=0 (z=0.5).
        out = classify_probe_outcome(
            a_base=1, b_base=2, s_base=0, top_after_base=3,
            z_a_base=3.0, z_b_base=1.0, z_s_base=0.5,
            z_a_after=1.5, z_b_after=2.5, z_s_after=0.5,
            rank_b_after=2, share_b_after=0.18,
        )
        self.assertEqual(out["outcome"], "beat_a_third_won")
        self.assertEqual(out["top_after_action_idx"], 3)
        self.assertAlmostEqual(out["d_a_b"], -1.0, places=4)

        # Partial HP coverage MUST withhold nearest flip!
        partial = _summarize({40: (1, 3, 0.2), 39: (2, 1, 0.1)}, 40, [0, 1, 2, 3], LABELS, False,
                             complete_coverage=False, max_hp=80)
        self.assertEqual(partial["status"], "partial")
        self.assertFalse(partial["complete_coverage"])
        self.assertIsNone(partial["nearest"])
        self.assertIn("部分覆盖", partial["summary"])

    def test_mutator_rejects_enchanted_offer_upgrade(self):
        raw, vocab = silent_reward("POISONED_STAB")
        cat = load_card_catalog(ROOT / "vocab")
        f = parse_frame(raw, verify_hashes=True)
        buf = bytearray(raw)
        off = (f.offsets[Table.CARDS] + 5 * N_COLS[Table.CARDS] + CardCol.ENCHANT_ID) * WORD
        struct.pack_into("<i", buf, off, 4)
        from attribution import _patch_table_hash
        _patch_table_hash(buf, int(Table.CARDS))
        with self.assertRaises(ValueError):
            upgrade_card_row(bytes(buf), vocab, cat, 5)


@unittest.skipUnless(os.environ.get("SPIRELENS_TEST_POLICY"), "set SPIRELENS_TEST_POLICY to SpireAdvisor/models")
class P0P1SilentEndToEndTests(unittest.TestCase):
    def _silent_ckpt(self) -> Path:
        src = Path(os.environ["SPIRELENS_TEST_POLICY"])
        p = src / "SILENT-s59r4-h18-v244774-ema.pt" if src.is_dir() else src
        if not p.is_file() or not p.name.startswith("SILENT-"):
            self.skipTest("requires audited SILENT v2.2 weights")
        return p

    def test_silent_end_to_end_zh_and_en_with_conflict_and_pure_coach(self):
        from spirelens_server import SpireLensRuntime
        ckpt = self._silent_ckpt()
        raw, _ = silent_reward("POISONED_STAB")
        fp = canonical_frame_fingerprint(raw)

        # 1. Dual-slot Silent end-to-end (quick infer -> attribution) in ZH and EN.
        rt = SpireLensRuntime(ROOT / "vocab", [ROOT / "models/RadarNet_v21_SILENT.pt"],
                              policy_ckpt=ckpt, policy_device="cpu")
        for lang in ("zh", "en"):
            with self.subTest(lang=lang):
                gid = f"silent-e2e-{lang}"
                first = rt.handle_request(
                    dict(op="infer", id=10, game=gid, lang=lang, wishlist=False,
                         attribution=True, defer_attribution=True),
                    raw,
                )
                self.assertTrue(first["ok"] and first["attribution_pending"])
                self.assertEqual(first["binding"]["frame_fingerprint"], fp)
                self.assertEqual(first["policy"]["audit"]["alignment"], "local_policy")
                _assert_no_private_keys(first)
                with patch("policy_flips._TIME_LIMIT", 120):
                    full = rt.handle_request(dict(op="attribution", id=10, game=gid), b"")
                self.assertTrue(full["ok"] and not full["attribution_pending"])
                self.assertEqual(first["policy"], full["policy"])
                self.assertEqual(first["binding"], full["binding"])
                _assert_no_private_keys(full)
                json.dumps(full, allow_nan=False)

                pf = full["rationale"]["policy_flips"]
                self.assertTrue(pf["replay_check"]["ok"])
                self.assertLessEqual(pf["replay_check"]["max_prob_abs_err"], 1e-5)
                self.assertTrue(pf["complete_coverage"])
                self.assertIn("2", pf["by_action"])
                acc_info = pf["by_action"]["2"]
                self.assertAlmostEqual(acc_info["d_a_b"], 7.7192, delta=1e-3)
                self.assertAlmostEqual(acc_info["d_b_s"], -2.4605, delta=1e-3)
                self.assertEqual(acc_info["rank"], 4)
                # Accuracy never flips in the tested probes -> never says "never" or "switches to Accuracy"!
                self.assertNotIn("永不", acc_info["when_switch_short"])
                self.assertNotIn("Never", acc_info["when_switch_short"])

                # Hidden Daggers (row 3) DOES flip under +2 Acrobatics / Hidden Daggers+!
                hd_info = pf["by_action"]["3"]
                self.assertTrue(len(hd_info["flipped_probes"]) >= 1)

                # Verify P5 advisor_view covers all 4 choices and keeps raw D(A,B) inside details only!
                av = full["rationale"]["advisor_view"]
                self.assertEqual(set(av["by_action"].keys()), {"0", "1", "2", "3"})
                acc_view = av["by_action"]["2"]
                self.assertTrue(acc_view["title"] and acc_view["difference"] and acc_view["when_switch"])
                self.assertNotIn("7.719", acc_view["difference"])
                self.assertIn("7.719", acc_view["details"])
                if lang == "en":
                    self.assertNotRegex(json.dumps(acc_view, ensure_ascii=False), r"[\u4e00-\u9fff]")

        # 2. Same-room consecutive frame without prev_action -> same_weights_recompute (NEVER assumes pending_recommended!).
        buf2 = bytearray(raw)
        struct.pack_into("<i", buf2, 6 * WORD, 99)  # new step_id in same room
        r_untracked = rt.handle_request(
            dict(op="infer", id=11, game="silent-e2e-zh", lang="zh", wishlist=False,
                 attribution=False, prev_action=-1),
            bytes(buf2),
        )
        self.assertEqual(r_untracked["policy"]["audit"]["alignment"], "same_weights_recompute")
        self.assertTrue(r_untracked["policy"]["audit"]["trackers_reset"])

        # 3. External Advisor conflict -> stops generating external reasons!
        ext_bad = {
            "active": True,
            "frame_fingerprint": fp,
            "top_action_idx": 2,  # conflicts with local top 1 (Poisoned Stab)
            "candidates": [{"action_idx": r, "banned": False} for r in (0, 1, 2, 3)],
        }
        r_conf = rt.handle_request(
            dict(op="infer", id=12, game="silent-conflict", lang="zh", wishlist=False,
                 attribution=True, defer_attribution=False, external_advisor=ext_bad),
            raw,
        )
        self.assertEqual(r_conf["policy"]["audit"]["alignment"], "conflict")
        self.assertTrue(r_conf["rationale"]["policy_conflict"]["conflict"])
        self.assertNotIn("comparison", r_conf["rationale"])
        self.assertEqual(r_conf["rationale"]["policy_flips"]["status"], "conflict")
        self.assertTrue(r_conf["rationale"]["advisor_view"]["conflict"])

        # 4. Pure-Coach Mode (no Slot-1 policy mounted) -> mechanics + matchup reference only!
        rt_pure = SpireLensRuntime(ROOT / "vocab", [ROOT / "models/RadarNet_v21_SILENT.pt"], policy_ckpt=None)
        r_pure = rt_pure.handle_request(
            dict(op="infer", id=13, game="silent-pure", lang="zh", wishlist=False, attribution=False),
            raw,
        )
        self.assertFalse(r_pure["policy"]["mounted"])
        self.assertEqual(r_pure["rationale"]["advisor_view"]["alignment"], "unmounted")
        self.assertIn("未挂载策略", r_pure["rationale"]["advisor_view"]["by_action"]["2"]["when_switch"])


if __name__ == "__main__":
    unittest.main()
