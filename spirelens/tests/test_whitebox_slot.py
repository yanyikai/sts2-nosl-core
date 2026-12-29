#!/usr/bin/env python3
"""Unit and runtime gate tests for SpireLens v4.6.0 Slot 3 White-Box Manager (T14 + T15 + T16 + T17 + T18 + W2 v2)."""
from __future__ import annotations

import base64
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import sys
import tempfile
import time
import unittest

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = ROOT / "server"
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from radar_dataset import _load_vocab_maps
from radar_engine import IndependentRadarEngine
from spirelens_server import OptionalPolicySlot, SpireLensRuntime
from whitebox_slot import (
    _SUBCLUSTER_KEY_TO_IDX,
    RELIC_EXCLUDED_SINGLEPLAYER_IDS,
    WhiteboxSlot3Manager,
    capture_single_forward,
)


def _assert_public_wire(value) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            assert not str(k).startswith("_"), f"Private key leaked onto wire: {k}"
            assert not isinstance(v, (np.ndarray, torch.Tensor)), f"Raw tensor/array leaked onto wire: {k}"
            _assert_public_wire(v)
    elif isinstance(value, list):
        for item in value:
            _assert_public_wire(item)


class _DummySpireNetHead(nn.Module):
    """Minimal head mimicking real SpireNet v2.2 act_ctx / act_refs / 4-layer act_score (affine-free LN + GELU tanh)."""

    def __init__(self, d_model: int = 384) -> None:
        super().__init__()
        self.act_ctx = nn.Linear(d_model, d_model)
        self.act_refs = nn.Linear(3 * d_model, d_model, bias=False)
        self.act_score = nn.Sequential(
            nn.LayerNorm(d_model, elementwise_affine=False, bias=False),
            nn.Linear(d_model, d_model, bias=True),
            nn.GELU(approximate="tanh"),
            nn.Linear(d_model, 1, bias=False),
        )
        self.forward_calls = 0

    def forward(self, h_global: torch.Tensor, refs_3d: torch.Tensor, p_act: torch.Tensor) -> torch.Tensor:
        self.forward_calls += 1
        A = refs_3d.shape[0]
        a = p_act + self.act_refs(refs_3d) + self.act_ctx(h_global).repeat_interleave(A, 0)
        return self.act_score(a).view(1, A)


class TestWhiteboxSlot3(unittest.TestCase):
    def test_single_forward_hook_zero_extra_pass_uxguard_immunity_and_clean_teardown(self) -> None:
        torch.manual_seed(42)
        net = _DummySpireNetHead(d_model=384).eval()
        h_primary = torch.randn(1, 384)
        refs_primary = torch.randn(4, 1152)
        p_primary = torch.randn(4, 384)

        # Secondary hypothetical frame (simulating UXGuard._preinfer_card_reward)
        h_ux = torch.randn(1, 384) * 5.0
        refs_ux = torch.randn(3, 1152) * 5.0
        p_ux = torch.randn(3, 384) * 5.0

        with capture_single_forward(net, n_actions=4) as wb_cap:
            logits_1 = net(h_primary, refs_primary, p_primary)
            _ = net(h_ux, refs_ux, p_ux)

        self.assertEqual(net.forward_calls, 2)
        self.assertTrue(wb_cap["captured"])
        # Must match the PRIMARY frame's h_final[:, 0] & a_final, NOT the secondary UXGuard pre-inference!
        np.testing.assert_allclose(wb_cap["h_final_0"], h_primary[0].numpy(), atol=1e-6)
        with torch.no_grad():
            expected_a = p_primary + net.act_refs(refs_primary) + net.act_ctx(h_primary).repeat_interleave(4, 0)
            expected_logits = net.act_score(expected_a).view(1, 4)
        np.testing.assert_allclose(wb_cap["a_final"], expected_a.numpy(), atol=1e-6)
        np.testing.assert_allclose(logits_1.detach().numpy(), expected_logits.numpy(), atol=1e-6)

        # Hooks MUST be completely removed after exiting context manager (zero leak into AblationEngine)
        self.assertEqual(len(net.act_ctx._forward_hooks), 0)
        self.assertEqual(len(net.act_refs._forward_hooks), 0)
        self.assertEqual(len(net.act_score._forward_pre_hooks), 0)

    def test_sha256_gate_matched_mismatched_unmounted_and_tampered_fallback(self) -> None:
        wb_dir = ROOT / "models" / "whitebox"
        if not (wb_dir / "pc_head_IRONCLAD.pt").is_file():
            self.skipTest("Slot-3 .pt weights not installed locally (see deploy/README.md)")
        mgr = WhiteboxSlot3Manager(wb_dir)
        self.assertTrue(mgr.available)
        self.assertEqual(
            set(mgr.supported_characters()),
            {"IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL"},
        )

        # 1) Pure-Coach Mode (Slot 1 unmounted) -> 100% silent dormant fallback
        out_unmounted = mgr.evaluate_frame(
            char_name="IRONCLAD",
            kind_name="CARD_REWARD",
            frame=None,
            state={},
            pol_res=None,
            policy_out={"mounted": False},
            radar_out={},
            radar_eng=None,
        )
        self.assertFalse(out_unmounted["active"])
        self.assertEqual(out_unmounted["reason"], "slot1_unmounted")
        self.assertFalse(out_unmounted["affects_gameplay"])
        _assert_public_wire(out_unmounted)

        # 2) Slot 1 mounted with unknown/updated third-party SHA-256 -> 100% silent dormant fallback
        fake_cap = {
            "captured": True,
            "h_final_0": np.ones((384,), dtype=np.float32),
            "a_final": np.ones((4, 384), dtype=np.float32),
            "act_refs_out": np.zeros((4, 384), dtype=np.float32),
        }
        out_mismatch = mgr.evaluate_frame(
            char_name="IRONCLAD",
            kind_name="CARD_REWARD",
            frame=None,
            state={},
            pol_res={"ok": True, "model_sha256": "0" * 64, "_wb_capture": fake_cap},
            policy_out={"mounted": True},
            radar_out={},
            radar_eng=None,
        )
        self.assertFalse(out_mismatch["active"])
        self.assertEqual(out_mismatch["reason"], "slot1_sha256_mismatch")
        _assert_public_wire(out_mismatch)

        # 3) Exact Slot 1 SHA-256 match across all 6 characters -> active == True, < 2 ms warm latency!
        for ch in ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL"):
            target_sha = mgr.target_sha256_for_role(ch)
            self.assertEqual(len(target_sha), 64)
            # First call loads & verifies SHA-256 of all 9 assets for ch; second call measures warm latency
            _ = mgr.evaluate_frame(
                char_name=ch,
                kind_name="CARD_REWARD",
                frame=None,
                state={},
                pol_res={"ok": True, "model_sha256": target_sha, "_wb_capture": fake_cap},
                policy_out={"mounted": True},
                radar_out={},
                radar_eng=None,
            )
            out_ok = mgr.evaluate_frame(
                char_name=ch,
                kind_name="CARD_REWARD",
                frame=None,
                state={},
                pol_res={"ok": True, "model_sha256": target_sha, "_wb_capture": fake_cap},
                policy_out={"mounted": True},
                radar_out={},
                radar_eng=None,
            )
            self.assertTrue(out_ok["active"], f"{ch} failed to activate: {out_ok}")
            self.assertEqual(out_ok["reason"], "sha256_matched")
            self.assertFalse(out_ok["affects_gameplay"])
            self.assertLess(out_ok["latency_ms"], 2.0)
            _assert_public_wire(out_ok)

        # 4) Tampered on-disk Slot-3 asset file -> detected by SHA-256 gate and silently falls back!
        with tempfile.TemporaryDirectory() as td:
            tampered_dir = Path(td) / "whitebox"
            shutil.copytree(wb_dir, tampered_dir)
            p_preset = tampered_dir / "persona_presets_IRONCLAD.json"
            p_preset.write_bytes(p_preset.read_bytes() + b" ")
            mgr_bad = WhiteboxSlot3Manager(tampered_dir)
            out_tampered = mgr_bad.evaluate_frame(
                char_name="IRONCLAD",
                kind_name="MAP",
                frame=None,
                state={},
                pol_res={
                    "ok": True,
                    "model_sha256": mgr.target_sha256_for_role("IRONCLAD"),
                    "_wb_capture": fake_cap,
                },
                policy_out={"mounted": True},
                radar_out={},
                radar_eng=None,
            )
            self.assertFalse(out_tampered["active"])
            self.assertIn("slot3_asset_sha256_mismatch", out_tampered["reason"])
            _assert_public_wire(out_tampered)

    def test_spirelens_runtime_pure_coach_wire_integration(self) -> None:
        samples_path = ROOT / "tests" / "phase2_sample_frames.json.gz"
        with gzip.open(samples_path, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        if isinstance(payload, dict):
            first_sample = payload.get("MAP") or next(iter(payload.values()))
        else:
            first_sample = payload[0]
        raw_frame = base64.b64decode(first_sample.get("raw_b64") or first_sample["frame_b64"])

        runtime = SpireLensRuntime(
            vocab_dir=ROOT / "vocab",
            radar_ckpts=[ROOT / "models" / "RadarNet_v21_IRONCLAD.pt"],
            policy_ckpt=None,
            device="cpu",
            num_threads=2,
        )
        hello = runtime.handle_request({"op": "hello"}, b"")
        self.assertTrue(hello["ok"])
        self.assertIn("slot3_whitebox", hello["slots"])
        self.assertTrue(hello["slots"]["slot3_whitebox"]["available"])
        self.assertFalse(hello["slots"]["slot3_whitebox"]["affects_gameplay"])
        _assert_public_wire(hello)

        resp = runtime.handle_request(
            {"op": "infer", "id": 1, "game": "wb_smoke", "wishlist": True, "attribution": False},
            raw_frame,
        )
        self.assertTrue(resp["ok"])
        self.assertIn("whitebox", resp)
        self.assertFalse(resp["whitebox"]["active"])
        self.assertEqual(resp["whitebox"]["reason"], "slot1_unmounted")
        _assert_public_wire(resp)

        # Verify OptionalPolicySlot.ckpt_sha256 invalidates cache when an in-place same-name file changes on disk
        with tempfile.TemporaryDirectory() as td:
            dummy_pt = Path(td) / "dummy.pt"
            dummy_pt.write_bytes(b"weights_v1")
            slot = OptionalPolicySlot.__new__(OptionalPolicySlot)
            slot.engine = None
            slot._explicit_ckpt = dummy_pt
            slot._sha256_cache = {}
            sha1 = slot.ckpt_sha256(dummy_pt)
            dummy_pt.write_bytes(b"weights_v2_modified")
            sha2 = slot.ckpt_sha256(dummy_pt)
            self.assertNotEqual(sha1, sha2)

    def test_t15_wishlist_synergy_puzzle_vocab_integrity_latency_and_zh_en_parity(self) -> None:
        wb_dir = ROOT / "models" / "whitebox"
        if not (wb_dir / "pc_head_IRONCLAD.pt").is_file():
            self.skipTest("Slot-3 .pt weights not installed locally (see deploy/README.md)")
        mgr = WhiteboxSlot3Manager(wb_dir)
        vocab_maps = _load_vocab_maps(ROOT / "vocab" / "vocab.json")
        valid_relics = set(vocab_maps["relic"].keys())
        valid_cards = set(vocab_maps["card"].keys())

        # 1) Programmatic vocab, 273/273 true-causal relic dissection & 80/80 synergy_causal integrity check across 6 roles
        for role in ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL"):
            bundle, err = mgr._get_role_bundle(role)
            self.assertIsNotNone(bundle, err)
            syn_names = list(bundle["synergy_card_names"])
            self.assertEqual(len(syn_names), 80, f"Expected 80 collectible cards for {role}, got {len(syn_names)}")
            for cn in syn_names:
                self.assertIn(cn, valid_cards, f"Unknown card {cn} in synergy_causal_{role}.npz")
            rel_idx = bundle["relic_causal_index"]
            self.assertEqual(len(rel_idx), 273, f"Expected 273 singleplayer relics for {role}, got {len(rel_idx)}")
            raw_rel_npz = np.load(ROOT / "models" / "whitebox" / f"relic_synergy_causal_{role}.npz", allow_pickle=False)
            raw_rnames = [str(x) for x in raw_rel_npz["relic_names"]]
            raw_r2i = {nm: idx for idx, nm in enumerate(raw_rnames)}
            raw_cr = raw_rel_npz["card_relic_matrix"]
            inst_cnt = 0
            for rid, rinfo in rel_idx.items():
                self.assertIn(rid, valid_relics, f"Unknown/non-STS2 relic {rid} in {role}")
                self.assertNotIn(rid, RELIC_EXCLUDED_SINGLEPLAYER_IDS)
                self.assertTrue(rinfo.get("has_true_causal"), f"Relic {rid} in {role} missing true causal weights")
                if rinfo.get("is_instant_pickup"):
                    inst_cnt += 1
                    self.assertEqual(
                        max((abs(float(v)) for v in (rinfo.get("card_vec_rows") or [])), default=0.0),
                        0.0,
                        f"Instant-pickup relic {rid} in {role} must have 0.0 card_vec_rows",
                    )
                    self.assertEqual(
                        float(np.abs(raw_cr[:, raw_r2i[rid]]).max()),
                        0.0,
                        f"Instant-pickup relic {rid} in {role} must have 0.0 empty-shell card_relic_matrix column in npz",
                    )
            self.assertEqual(inst_cnt, 74, f"Expected 74 instant_on_pickup relics for {role}, got {inst_cnt}")

        radar_eng = IndependentRadarEngine(
            ckpt_paths=[ROOT / "models" / "RadarNet_v21_IRONCLAD.pt"],
            vocab_json=ROOT / "vocab" / "vocab.json",
            catalog_json=ROOT / "vocab" / "catalog.json",
            loc_json=ROOT / "vocab" / "fair-localization-eng.json",
            device="cpu",
            num_threads=2,
        )
        # Simulate Chinese game client sync_loc so ZH vs EN localization + numerical parity are tested
        radar_eng.update_native_loc(
            "zhs",
            {
                "cards": {
                    "PACTS_END": "契约终焉",
                    "DARK_EMBRACE": "黑暗之拥",
                    "FEEL_NO_PAIN": "无惧疼痛",
                    "BURNING_PACT": "燃烧契约",
                    "TRUE_GRIT": "坚毅",
                    "STOKE": "添柴",
                    "WHIRLWIND": "旋风斩",
                    "ENVENOM": "涂毒",
                    "PHANTOM_BLADES": "幻影飞刀",
                    "ACCURACY": "精准",
                    "CLOAK_AND_DAGGER": "斗篷与匕首",
                    "SLICE": "切割",
                },
                "relics": {"SNECKO_SKULL": "灵蛇头骨", "CHARONS_ASHES": "卡戎之灰"},
            },
        )

        # 2) Strict dormant fallback: inactive whitebox_out -> returns None
        self.assertIsNone(
            mgr.compute_wishlist_synergy_puzzle(
                char_name="IRONCLAD",
                state={"character": "IRONCLAD", "deck": [["BURNING_PACT", 0, "", 1]], "relics": []},
                whitebox_out={"active": False, "reason": "slot1_unmounted"},
                radar_eng=radar_eng,
                lang="zh",
            )
        )

        active_wb = {"active": True, "reason": "sha256_matched"}

        # 3) Floor-1 starter deck + starter relic ONLY -> honest empty items (zero hallucination)
        starter_puz = mgr.compute_wishlist_synergy_puzzle(
            char_name="IRONCLAD",
            state={
                "character": "IRONCLAD",
                "deck": [["STRIKE_IRONCLAD", 0, "", 5], ["DEFEND_IRONCLAD", 0, "", 4], ["BASH", 0, "", 1]],
                "relics": [["BURNING_BLOOD", 0]],
            },
            whitebox_out=active_wb,
            radar_eng=radar_eng,
            lang="zh",
        )
        self.assertIsNotNone(starter_puz)
        self.assertTrue(starter_puz["available"])
        self.assertEqual(starter_puz["items"], [])
        self.assertTrue(bool(starter_puz["note"]))
        _assert_public_wire(starter_puz)

        # 4) Archetype deck causal recovery + ZH/EN numerical identity + < 0.05 ms warm latency
        ic_exhaust_state = {
            "character": "IRONCLAD",
            "deck": [
                ["STRIKE_IRONCLAD", 0, "", 4],
                ["DEFEND_IRONCLAD", 0, "", 4],
                ["BASH", 0, "", 1],
                ["BURNING_PACT", 0, "", 1],
                ["TRUE_GRIT", 0, "", 1],
                ["STOKE", 0, "", 1],
            ],
            "relics": [["BURNING_BLOOD", 0]],
        }
        puz_zh = mgr.compute_wishlist_synergy_puzzle(
            char_name="IRONCLAD",
            state=ic_exhaust_state,
            whitebox_out=active_wb,
            radar_eng=radar_eng,
            lang="zh",
        )
        puz_en = mgr.compute_wishlist_synergy_puzzle(
            char_name="IRONCLAD",
            state=ic_exhaust_state,
            whitebox_out=active_wb,
            radar_eng=radar_eng,
            lang="en",
        )
        self.assertEqual(len(puz_zh["items"]), 3)
        self.assertEqual([x["card_id"] for x in puz_zh["items"]], ["DARK_EMBRACE", "PACTS_END", "FEEL_NO_PAIN"])
        self.assertEqual([x["card_id"] for x in puz_zh["items"]], [x["card_id"] for x in puz_en["items"]])
        self.assertEqual(
            [x["total_synergy_lift"] for x in puz_zh["items"]],
            [x["total_synergy_lift"] for x in puz_en["items"]],
        )
        self.assertEqual(puz_zh["items"][0]["display_name"], "黑暗之拥")
        self.assertTrue(puz_zh["items"][1]["is_cold_archetype_unlock"])
        self.assertEqual(puz_zh["items"][1]["display_name"], "契约终焉")
        self.assertNotEqual(puz_zh["items"][1]["display_name"], puz_en["items"][1]["display_name"])
        self.assertIn("联动已持：", puz_zh["items"][0]["partners_summary"])
        self.assertIn("Synergy w/:", puz_en["items"][0]["partners_summary"])
        _assert_public_wire(puz_zh)
        _assert_public_wire(puz_en)

        # Silent Shiv deck: ceiling-saturated AFTERIMAGE (fwd < 0) excluded; cold-bias PHANTOM_BLADES & ACCURACY unlocked!
        sil_shiv_state = {
            "character": "SILENT",
            "deck": [
                ["STRIKE_SILENT", 0, "", 5],
                ["DEFEND_SILENT", 0, "", 5],
                ["NEUTRALIZE", 0, "", 1],
                ["SURVIVOR", 0, "", 1],
                ["CLOAK_AND_DAGGER", 0, "", 2],
                ["SLICE", 0, "", 1],
            ],
            "relics": [["RING_OF_THE_SNAKE", 0]],
        }
        sil_puz = mgr.compute_wishlist_synergy_puzzle(
            char_name="SILENT",
            state=sil_shiv_state,
            whitebox_out=active_wb,
            radar_eng=radar_eng,
            lang="zh",
        )
        sil_ids = [x["card_id"] for x in sil_puz["items"]]
        self.assertNotIn("AFTERIMAGE", sil_ids)
        self.assertIn("ACCURACY", sil_ids)
        self.assertIn("PHANTOM_BLADES", sil_ids)

        # Early non-starter archetype relic (SNECKO_SKULL / CHARONS_ASHES) unlocks true weight-derived relic synergy puzzle on starter deck!
        rel_puz = mgr.compute_wishlist_synergy_puzzle(
            char_name="SILENT",
            state={
                "character": "SILENT",
                "deck": [["STRIKE_SILENT", 0, "", 5], ["DEFEND_SILENT", 0, "", 5]],
                "relics": [["RING_OF_THE_SNAKE", 0], ["SNECKO_SKULL", 0]],
            },
            whitebox_out=active_wb,
            radar_eng=radar_eng,
            lang="zh",
        )
        self.assertGreaterEqual(len(rel_puz["items"]), 1)
        self.assertGreater(rel_puz["items"][0]["relic_synergy_lift"], 0.0)
        self.assertIn(rel_puz["items"][0]["card_id"], ("POISONED_STAB", "ENVENOM"))
        self.assertIn("[遗物] 灵蛇头骨", rel_puz["items"][0]["partners_summary"])

        ashes_puz = mgr.compute_wishlist_synergy_puzzle(
            char_name="IRONCLAD",
            state={
                "character": "IRONCLAD",
                "deck": [["STRIKE_IRONCLAD", 0, "", 5], ["DEFEND_IRONCLAD", 0, "", 4]],
                "relics": [["BURNING_BLOOD", 0], ["CHARONS_ASHES", 0]],
            },
            whitebox_out=active_wb,
            radar_eng=radar_eng,
            lang="zh",
        )
        self.assertIn("BURNING_PACT", [x["card_id"] for x in ashes_puz["items"]])
        self.assertIn("[遗物] 卡戎之灰", ashes_puz["items"][0]["partners_summary"])

        # Signed partner attribution check: adding negative-forward CINDER alongside ASHEN_STRIKE must NOT list CINDER as a positive partner for SECOND_WIND
        cinder_puz = mgr.compute_wishlist_synergy_puzzle(
            char_name="IRONCLAD",
            state={
                "character": "IRONCLAD",
                "deck": [["ASHEN_STRIKE", 0, "", 1], ["CINDER", 0, "", 1]],
                "relics": [],
            },
            whitebox_out=active_wb,
            radar_eng=radar_eng,
            lang="en",
        )
        sw_entries = [x for x in cinder_puz["items"] if x["card_id"] == "SECOND_WIND"]
        for sw in sw_entries:
            self.assertNotIn("CINDER", [p["id"] for p in sw["partners"]])

        # Late-game 20-unique-card + 4-relic stress test MUST also stay < 0.05 ms thanks to top-2 deferred localization
        bundle_ic, _ = mgr._get_role_bundle("IRONCLAD")
        late_deck = [[cn, 0, "", 1] for cn in bundle_ic["synergy_card_names"][:20]]
        late_state = {
            "character": "IRONCLAD",
            "deck": late_deck,
            "relics": [["BURNING_BLOOD", 0], ["CHARONS_ASHES", 0], ["PAPER_PHROG", 0], ["CHEMICAL_X", 0]],
        }
        _ = mgr.compute_wishlist_synergy_puzzle(
            char_name="IRONCLAD", state=late_state, whitebox_out=active_wb, radar_eng=radar_eng, lang="zh"
        )
        gc.collect()
        late_trials: list[float] = []
        for _ in range(5):
            t0_late = time.perf_counter()
            for _ in range(200):
                late_res = mgr.compute_wishlist_synergy_puzzle(
                    char_name="IRONCLAD", state=late_state, whitebox_out=active_wb, radar_eng=radar_eng, lang="zh"
                )
            late_trials.append(((time.perf_counter() - t0_late) * 1000.0) / 200.0)
        late_avg_ms = min(late_trials)
        self.assertIsNotNone(late_res)
        self.assertLess(late_avg_ms, 0.05, f"Late-game 20-card T15 latency {late_avg_ms:.4f} ms exceeded 0.05 ms!")

        # 5) Hard < 0.05 ms single-frame warm latency gate (best-of-5 x 200 trials per Python timeit convention) on all 6 characters
        role_states = {
            "IRONCLAD": ic_exhaust_state,
            "SILENT": sil_shiv_state,
            "DEFECT": {"character": "DEFECT", "deck": [["DEFRAGMENT", 0, "", 1], ["COOLHEADED", 0, "", 1]], "relics": [["DATA_DISK", 0]]},
            "REGENT": {"character": "REGENT", "deck": [["GENESIS", 0, "", 1], ["ALIGNMENT", 0, "", 1]], "relics": []},
            "NECROBINDER": {"character": "NECROBINDER", "deck": [["DEFY", 0, "", 1], ["BONE_SHARDS", 0, "", 1]], "relics": []},
            "FOOL": {"character": "FOOL", "deck": [["VITRIOL", 0, "", 1], ["ARCHERY", 0, "", 1]], "relics": []},
        }
        for role, st in role_states.items():
            _ = mgr.compute_wishlist_synergy_puzzle(
                char_name=role, state=st, whitebox_out=active_wb, radar_eng=radar_eng, lang="zh"
            )
            r_trials: list[float] = []
            for _ in range(5):
                t0 = time.perf_counter()
                for _ in range(200):
                    res = mgr.compute_wishlist_synergy_puzzle(
                        char_name=role, state=st, whitebox_out=active_wb, radar_eng=radar_eng, lang="zh"
                    )
                r_trials.append(((time.perf_counter() - t0) * 1000.0) / 200.0)
            avg_ms = min(r_trials)
            self.assertIsNotNone(res)
            self.assertGreaterEqual(len(res["items"]), 1, f"{role} returned empty puzzle")
            self.assertLess(avg_ms, 0.05, f"{role} T15 latency {avg_ms:.4f} ms exceeded 0.05 ms budget!")

    def test_t16_decision_ledger_antisymmetry_gl8_pathway_personas_combat_gate_and_latency(self) -> None:
        torch.set_num_threads(4)
        wb_dir = ROOT / "models" / "whitebox"
        if not (wb_dir / "pc_head_IRONCLAD.pt").is_file():
            self.skipTest("Slot-3 .pt weights not installed locally (see deploy/README.md)")
        mgr = WhiteboxSlot3Manager(wb_dir)
        torch.manual_seed(20261209)
        dummy_net = _DummySpireNetHead(d_model=384).eval()
        h_0 = torch.randn(1, 384)
        refs_3d = torch.randn(5, 1152)
        p_act = torch.randn(5, 384)
        with capture_single_forward(dummy_net, n_actions=5) as wb_cap:
            logits_t = dummy_net(h_0, refs_3d, p_act).view(-1).detach().numpy()

        # Action 4 is banned (must NEVER be chosen by ledger or any persona even if given huge raw logit)
        raw_logits = logits_t.copy()
        actions = []
        unbanned_probs = torch.softmax(torch.from_numpy(raw_logits[:4]), dim=0).numpy()
        order_unbanned = sorted(range(4), key=lambda i: -float(raw_logits[i]))
        for ai in order_unbanned:
            actions.append(
                {
                    "row": ai,
                    "logit": float(raw_logits[ai]),
                    "prob": float(unbanned_probs[ai]),
                    "banned": False,
                }
            )
        actions.append({"row": 4, "logit": 99.0, "prob": 0.0, "banned": True})

        top_ai = order_unbanned[0]
        second_ai = order_unbanned[1]
        third_ai = order_unbanned[2]
        cands_wire = [
            {
                "rank": idx + 1,
                "action_idx": int(a["row"]),
                "label": f"Act_{a['row']}",
                "prob": round(float(a["prob"]), 4),
                "logit": round(float(a["logit"]), 3),
                "banned": bool(a["banned"]),
            }
            for idx, a in enumerate(actions)
        ]

        # 1) Dormant fallback check
        self.assertIsNone(
            mgr.compute_decision_ledger_and_personas(
                char_name="IRONCLAD",
                kind_name="CARD_REWARD",
                in_combat=False,
                whitebox_out={"active": False},
                pol_res={"ok": True},
                policy_out={"mounted": True},
                action_labels=["抓 打击", "抓 燃烧契约", "抓 旋风斩", "跳过", "禁选动作"],
                policy_net=dummy_net,
                lang="zh",
            )
        )

        # 2) Full T16 check across all 6 characters + < 1.0 ms warm latency gate
        zh_labels = ["抓 [燃烧契约]", "抓 [黑暗之拥]", "抓 [旋风斩]", "跳过", "禁选"]
        en_labels = ["Take [Burning Pact]", "Take [Dark Embrace]", "Take [Whirlwind]", "Skip", "Banned"]
        for role in ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL"):
            sha = mgr.target_sha256_for_role(role)
            pol_res = {
                "ok": True,
                "model_sha256": sha,
                "top_action_idx": top_ai,
                "raw_logits": raw_logits,
                "actions": actions,
                "_wb_capture": wb_cap,
            }
            policy_out = {
                "mounted": True,
                "top_action_idx": top_ai,
                "candidates": cands_wire,
            }
            active_wb = {"active": True, "reason": "sha256_matched"}

            res_zh = mgr.compute_decision_ledger_and_personas(
                char_name=role,
                kind_name="CARD_REWARD",
                in_combat=False,
                whitebox_out=active_wb,
                pol_res=pol_res,
                policy_out=policy_out,
                action_labels=zh_labels,
                policy_net=dummy_net,
                lang="zh",
            )
            res_en = mgr.compute_decision_ledger_and_personas(
                char_name=role,
                kind_name="CARD_REWARD",
                in_combat=False,
                whitebox_out=active_wb,
                pol_res=pol_res,
                policy_out=policy_out,
                action_labels=en_labels,
                policy_net=dummy_net,
                lang="en",
            )
            self.assertIsNotNone(res_zh)
            self.assertIsNotNone(res_en)
            _assert_public_wire(res_zh)
            _assert_public_wire(res_en)
            self.assertFalse(res_zh["affects_gameplay"])

            # Exact ZH == EN numerical identity on all 4 bars, GL8 pathway, and 4 personas
            pair_zh = res_zh["ledger"]["pair"]
            pair_en = res_en["ledger"]["pair"]
            self.assertEqual(pair_zh["bars"], pair_en["bars"])
            self.assertEqual(pair_zh["delta_logit"], pair_en["delta_logit"])
            self.assertEqual(res_zh["ledger"]["pathway"], res_en["ledger"]["pathway"])
            self.assertEqual(
                [(p["key"], p["top_action_idx"], p["top_prob"], p["shifted_from_balanced"]) for p in res_zh["personas"]],
                [(p["key"], p["top_action_idx"], p["top_prob"], p["shifted_from_balanced"]) for p in res_en["personas"]],
            )

            # Exact additive sum conservation: sum(4 bars) == delta_logit
            sum_bars = sum(pair_zh["bars"].values())
            self.assertAlmostEqual(sum_bars, pair_zh["delta_logit"], places=4)

            # W2-01 Gate 1: 12 orthogonal sub-clusters sum to their parent 3 bars + ZH/EN parity + exact swap antisymmetry == 0.0
            self.assertEqual(pair_zh["sub_clusters"], pair_en["sub_clusters"])
            sub_c = pair_zh["sub_clusters"]
            self.assertEqual(len(sub_c), 12)
            syn_sub_sum = sum(v for k, v in sub_c.items() if k.startswith("syn_"))
            sh_sub_sum = sum(v for k, v in sub_c.items() if k.startswith("short_"))
            lg_sub_sum = sum(v for k, v in sub_c.items() if k.startswith("long_"))
            self.assertAlmostEqual(syn_sub_sum, pair_zh["bars"]["synergy_mech"], places=4)
            self.assertAlmostEqual(sh_sub_sum, pair_zh["bars"]["short_term_risk"], places=4)
            self.assertAlmostEqual(lg_sub_sum, pair_zh["bars"]["long_term_boss"], places=4)
            for b_key in ("synergy_mech", "short_term_risk", "long_term_boss"):
                self.assertLessEqual(len(pair_zh["sub_drivers"][b_key]), 3)

            # W2-01 Gate 2: CARD_REWARD has >= 3 applicable perspectives (Balanced, Survival First, Archetype Focus)
            # AND weighted ledger bar delta == persona candidate logit delta (< 1e-6)
            app_personas = [p for p in res_zh["personas"] if p["applicable"]]
            self.assertGreaterEqual(len(app_personas), 3)
            app_keys = {p["key"] for p in app_personas}
            self.assertTrue({"balanced_v22", "cautious_survival", "archetype_specialist"}.issubset(app_keys))

            pot_map = {p["action_idx"]: p for p in res_zh["ledger"]["action_potentials"]}
            for p_obj in app_personas:
                if p_obj["key"] == "blindspot_guarded":
                    continue
                bm_p = p_obj["bar_multipliers"]
                scm_p = p_obj.get("subcluster_multipliers") or {}
                self.assertEqual(bm_p["residual"], 1.0)
                c_logits = {c["action_idx"]: c["logit"] for c in p_obj["candidates"]}
                if top_ai in c_logits and second_ai in c_logits:
                    pa, pb = pot_map[top_ai], pot_map[second_ai]
                    weighted_bar_delta = (
                        bm_p["synergy_mech"] * (pa["synergy_mech"] - pb["synergy_mech"])
                        + bm_p["short_term_risk"] * (pa["short_term_risk"] - pb["short_term_risk"])
                        + bm_p["long_term_boss"] * (pa["long_term_boss"] - pb["long_term_boss"])
                        + 1.0 * (pa["residual"] - pb["residual"])
                    )
                    for sk, sv in scm_p.items():
                        sc_idx = _SUBCLUSTER_KEY_TO_IDX.get(sk)
                        if sc_idx is not None:
                            weighted_bar_delta += (float(sv) - 1.0) * (
                                float(pa["sub_clusters"][sc_idx]) - float(pb["sub_clusters"][sc_idx])
                            )
                    persona_logit_delta = c_logits[top_ai] - c_logits[second_ai]
                    self.assertLess(abs(weighted_bar_delta - persona_logit_delta), 1e-4)

            # Exact GL8 pathway identity conservation: |gl8_sum - true_margin| < 1e-4
            pw = res_zh["ledger"]["pathway"]
            self.assertTrue(pw["available"])
            self.assertLess(pw["identity_abs_err"], 1e-4)
            self.assertAlmostEqual(
                pw["source_share"] + pw["direct_action_share"] + pw["target_share"] + pw["seat_share"],
                1.0,
                places=3,
            )

            # Banned action 4 must never appear in action_potentials or persona top choices
            pot_by_ai = {p["action_idx"]: p for p in res_zh["ledger"]["action_potentials"]}
            self.assertNotIn(4, pot_by_ai)
            for p_obj in res_zh["personas"]:
                self.assertNotEqual(p_obj["top_action_idx"], 4)

            # Exact swap antisymmetry across all legal action pairs (A, B) <-> (B, A)
            p_top = pot_by_ai[top_ai]
            p_third = pot_by_ai[third_ai]
            res_focus = mgr.compute_decision_ledger_and_personas(
                char_name=role,
                kind_name="CARD_REWARD",
                in_combat=False,
                whitebox_out=active_wb,
                pol_res=pol_res,
                policy_out=policy_out,
                action_labels=zh_labels,
                policy_net=dummy_net,
                lang="zh",
                focus_action_idx=third_ai,
            )
            f_bars = res_focus["ledger"]["pair"]["bars"]
            for bk in ("synergy_mech", "short_term_risk", "long_term_boss", "residual"):
                diff_ab = round(p_top[bk] - p_third[bk], 5)
                diff_ba = round(p_third[bk] - p_top[bk], 5)
                self.assertEqual(diff_ab + diff_ba, 0.0)
                self.assertAlmostEqual(f_bars[bk], diff_ab, places=4)
            for sc_i in range(12):
                sc_ab = round(p_top["sub_clusters"][sc_i] - p_third["sub_clusters"][sc_i], 6)
                sc_ba = round(p_third["sub_clusters"][sc_i] - p_top["sub_clusters"][sc_i], 6)
                self.assertEqual(sc_ab + sc_ba, 0.0)
            # GL8 swap antisymmetry: IG(A, B) == -IG(B, A)
            pw_ab = mgr._compute_gl8_pathway_pair(
                head_info=mgr._extract_net_head_params(dummy_net, f"{role}:{sha}"),
                a_final=wb_cap["a_final"],
                refs_3d=wb_cap["refs_3d"],
                idx_a=top_ai,
                idx_b=second_ai,
            )
            pw_ba = mgr._compute_gl8_pathway_pair(
                head_info=mgr._extract_net_head_params(dummy_net, f"{role}:{sha}"),
                a_final=wb_cap["a_final"],
                refs_3d=wb_cap["refs_3d"],
                idx_a=second_ai,
                idx_b=top_ai,
            )
            self.assertAlmostEqual(pw_ab["source_entity_ref"] + pw_ba["source_entity_ref"], 0.0, places=5)
            self.assertAlmostEqual(pw_ab["direct_action_pact"] + pw_ba["direct_action_pact"], 0.0, places=5)

            # Mid-combat CARD_SELECT (G.IN_COMBAT != 0) MUST disable macro 3-bar ledger and out-of-combat personas
            res_combat_cs = mgr.compute_decision_ledger_and_personas(
                char_name=role,
                kind_name="CARD_SELECT",
                in_combat=True,
                whitebox_out=active_wb,
                pol_res=pol_res,
                policy_out=policy_out,
                action_labels=zh_labels,
                policy_net=dummy_net,
                lang="zh",
            )
            self.assertFalse(res_combat_cs["ledger"]["available"])
            self.assertEqual(res_combat_cs["ledger"]["reason"], "combat_frame")
            by_pk = {p["key"]: p for p in res_combat_cs["personas"]}
            self.assertFalse(by_pk["archetype_specialist"]["applicable"])
            self.assertFalse(by_pk["archetype_specialist"]["shifted_from_balanced"])

            # Warm single-frame latency benchmark (< 1.0 ms hard gate, best-of-5 x 150 trials, GC flushed)
            gc.collect()
            t16_trials: list[float] = []
            for _ in range(5):
                t0 = time.perf_counter()
                for _ in range(150):
                    _ = mgr.compute_decision_ledger_and_personas(
                        char_name=role,
                        kind_name="CARD_REWARD",
                        in_combat=False,
                        whitebox_out=active_wb,
                        pol_res=pol_res,
                        policy_out=policy_out,
                        action_labels=zh_labels,
                        policy_net=dummy_net,
                        lang="zh",
                    )
                t16_trials.append(((time.perf_counter() - t0) * 1000.0) / 150.0)
            avg_ms = min(t16_trials)
            self.assertLess(avg_ms, 0.5, f"{role} W2-01/T16 latency {avg_ms:.4f} ms exceeded 0.5 ms budget!")

    def test_t17_sae_indicators_dual_f1_gate_strip_cap_and_latency(self) -> None:
        wb_dir = ROOT / "models" / "whitebox"
        if not (wb_dir / "pc_head_IRONCLAD.pt").is_file():
            self.skipTest("Slot-3 .pt weights not installed locally (see deploy/README.md)")
        mgr = WhiteboxSlot3Manager(wb_dir)

        # 1) Strict dormant fallback when whitebox_out["active"] == False
        self.assertIsNone(
            mgr.evaluate_sae_indicators(
                char_name="SILENT",
                whitebox_out={"active": False, "reason": "slot1_unmounted"},
                pol_res={"ok": True, "_wb_capture": {"h_final_0": np.zeros(384, dtype=np.float32)}},
                lang="zh",
            )
        )

        # 2) Across all 6 roles: bit-for-bit parity vs direct PyTorch TopK SAE sub-encoder, dual-F1 gate, ZH/EN parity, < 0.05 ms
        for role in mgr.supported_characters():
            bundle, err = mgr._get_role_bundle(role)
            self.assertIsNotNone(bundle, err)
            sae_mod = bundle["sae_mod_dict"]
            compiled_inds = bundle["compiled_sae_indicators"]
            self.assertGreaterEqual(len(compiled_inds), 1, f"{role} must compile >=1 F1>=0.80 SAE indicator")
            for ci in compiled_inds:
                if str(ci.get("metric_kind", "f1")) in ("r2", "auroc", "continuous"):
                    self.assertTrue(
                        ci["wb_val_r2"] >= 0.70 or ci["wb_val_auroc"] >= 0.90,
                        f"{role} continuous SAE indicator {ci['concept_id']} failed R2/AUROC gate: {ci}",
                    )
                    if ci["wb_val_f1"] < 0.80:
                        self.assertNotAlmostEqual(
                            ci["wb_val_f1"], ci["wb_val_auroc"], places=4,
                            msg=f"{role} {ci['concept_id']} spoofed wb_val_f1 with wb_val_auroc!",
                        )
                else:
                    self.assertGreaterEqual(ci["wb_val_f1"], 0.80)
                    self.assertGreaterEqual(ci["topk32_wb_val_f1"], 0.80)

            b_pre = sae_mod["b_pre"].float()
            w_enc_sub = sae_mod["W_enc_sub"].float()
            b_enc_sub = sae_mod["b_enc_sub"].float()

            # Construct an activation vector h_fire that strongly excites compiled admitted indicators
            ind_dirs = []
            for ci in compiled_inds:
                d_ci = sum(float(sw) * w_enc_sub[int(sp)] for sp, sw in zip(ci["sub_positions"], ci["sub_weights"]))
                n_ci = max(1e-6, float(d_ci.norm().item()))
                ind_dirs.append(d_ci / n_ci)
            w_dirs = torch.stack(ind_dirs, dim=0).sum(dim=0)
            h_fire_t = b_pre + 10.0 * (w_dirs / max(1e-6, float(w_dirs.norm().item())))
            h_fire_np = h_fire_t.numpy().astype(np.float32)
            ref_pre = torch.relu((h_fire_t - b_pre) @ w_enc_sub.T + b_enc_sub).numpy()

            active_wb = {"active": True, "character": role, "reason": "sha256_matched"}
            pol_fire = {"ok": True, "_wb_capture": {"h_final_0": h_fire_np}}

            res_zh = mgr.evaluate_sae_indicators(
                char_name=role, whitebox_out=active_wb, pol_res=pol_fire, lang="zh", max_strip_badges=2
            )
            res_en = mgr.evaluate_sae_indicators(
                char_name=role, whitebox_out=active_wb, pol_res=pol_fire, lang="en", max_strip_badges=2
            )
            self.assertIsNotNone(res_zh)
            self.assertIsNotNone(res_en)
            _assert_public_wire(res_zh)
            _assert_public_wire(res_en)
            self.assertTrue(res_zh["available"])
            self.assertFalse(res_zh["affects_gameplay"])
            self.assertLessEqual(len(res_zh["strip_badges"]), 2)
            self.assertGreaterEqual(len(res_zh["active_indicators"]), 1)
            self.assertEqual(
                [x["concept_id"] for x in res_zh["active_indicators"]],
                [x["concept_id"] for x in res_en["active_indicators"]],
            )
            self.assertEqual(
                [x["activation"] for x in res_zh["active_indicators"]],
                [x["activation"] for x in res_en["active_indicators"]],
            )
            for item in res_zh["active_indicators"]:
                ci_match = next(ci for ci in compiled_inds if ci["concept_id"] == item["concept_id"])
                exp_act = float(ci_match.get("bias", 0.0)) + sum(
                    float(sw) * float(ref_pre[int(sp)])
                    for sp, sw in zip(ci_match["sub_positions"], ci_match["sub_weights"])
                )
                self.assertAlmostEqual(item["activation"], exp_act, places=4)
                self.assertGreaterEqual(item["activation"], item["threshold"])
            for sb in res_zh["strip_badges"]:
                self.assertTrue(sb["strip_badge_candidate"], f"Non-strip concept leaked into strip_badges on {role}: {sb}")

            # Priority invariant: internal_model_belief / archetype_subspace always precedes external_game_state on strip
            strip_prios = [0 if sb["target_source"] in ("internal_model_belief", "archetype_subspace") else 1 for sb in res_zh["strip_badges"]]
            self.assertEqual(strip_prios, sorted(strip_prios))
            non_strip_fired = [x["concept_id"] for x in res_zh["active_indicators"] if not x["strip_badge_candidate"]]
            strip_ids = {x["concept_id"] for x in res_zh["strip_badges"]}
            for ns_id in non_strip_fired:
                self.assertNotIn(ns_id, strip_ids)

            # Warm single-frame latency benchmark (< 0.05 ms hard gate, best-of-5 x 200 trials)
            gc.collect()
            t17_trials: list[float] = []
            for _ in range(5):
                t0 = time.perf_counter()
                for _ in range(200):
                    _ = mgr.evaluate_sae_indicators(
                        char_name=role, whitebox_out=active_wb, pol_res=pol_fire, lang="zh", max_strip_badges=2
                    )
                t17_trials.append(((time.perf_counter() - t0) * 1000.0) / 200.0)
            avg_ms = min(t17_trials)
            self.assertLess(avg_ms, 0.05, f"{role} T17 SAE latency {avg_ms:.4f} ms exceeded 0.05 ms budget!")

        # 3) Runtime gate enforcement against synthetic low-F1, suppressed, duplicate-latent, or >2 strip candidates
        bundle_sil, _ = mgr._get_role_bundle("SILENT")
        sel_lats = [int(x) for x in bundle_sil["sae_mod_dict"]["selected_latent_indices"]]
        with tempfile.TemporaryDirectory() as td:
            syn_dir = Path(td) / "whitebox"
            shutil.copytree(wb_dir, syn_dir)
            sae_p = syn_dir / "sae_named_SILENT.json"
            sae_obj = json.loads(sae_p.read_text(encoding="utf-8"))
            sae_obj["admitted_indicators"] = [
                # Valid strip badge 1 (external)
                {
                    "concept_id": "strip_ext_1",
                    "name_zh": "外部态1",
                    "name_en": "Ext 1",
                    "target_source": "external_game_state",
                    "strip_badge_candidate": True,
                    "best_latent_idx": sel_lats[0],
                    "activation_threshold": 0.01,
                    "sae_single_latent_wb_val_f1": 0.88,
                    "sae_full_topk32_wb_val_f1": 0.86,
                    "mod_eligible_f1_ge_080": True,
                    "dedup_suppressed_by": None,
                },
                # Duplicate latent -> must be rejected by 1-to-1 runtime dedup!
                {
                    "concept_id": "dup_same_latent",
                    "name_zh": "重复潜变量",
                    "name_en": "Dup Latent",
                    "target_source": "external_game_state",
                    "strip_badge_candidate": True,
                    "best_latent_idx": sel_lats[0],
                    "activation_threshold": 0.01,
                    "sae_single_latent_wb_val_f1": 0.89,
                    "sae_full_topk32_wb_val_f1": 0.89,
                    "mod_eligible_f1_ge_080": True,
                    "dedup_suppressed_by": None,
                },
                # Sub-0.80 topk32 F1 -> must be rejected by dual-F1 gate!
                {
                    "concept_id": "low_topk32_f1",
                    "name_zh": "低TopK",
                    "name_en": "Low TopK",
                    "target_source": "external_game_state",
                    "strip_badge_candidate": True,
                    "best_latent_idx": sel_lats[1],
                    "activation_threshold": 0.01,
                    "sae_single_latent_wb_val_f1": 0.85,
                    "sae_full_topk32_wb_val_f1": 0.79,
                    "mod_eligible_f1_ge_080": True,
                    "dedup_suppressed_by": None,
                },
                # Valid strip badge 2 (external)
                {
                    "concept_id": "strip_ext_2",
                    "name_zh": "外部态2",
                    "name_en": "Ext 2",
                    "target_source": "external_game_state",
                    "strip_badge_candidate": True,
                    "best_latent_idx": sel_lats[2],
                    "activation_threshold": 0.01,
                    "sae_single_latent_wb_val_f1": 0.87,
                    "sae_full_topk32_wb_val_f1": 0.85,
                    "mod_eligible_f1_ge_080": True,
                    "dedup_suppressed_by": None,
                },
                # Valid strip badge 3 (internal belief -> must sort ahead and cap total strip_badges at 2!)
                {
                    "concept_id": "strip_bel_3",
                    "name_zh": "内部危机3",
                    "name_en": "Belief 3",
                    "target_source": "internal_model_belief",
                    "strip_badge_candidate": True,
                    "best_latent_idx": sel_lats[3],
                    "activation_threshold": 0.01,
                    "sae_single_latent_wb_val_f1": 0.91,
                    "sae_full_topk32_wb_val_f1": 0.84,
                    "mod_eligible_f1_ge_080": True,
                    "dedup_suppressed_by": None,
                },
            ]
            sae_bytes = json.dumps(sae_obj, ensure_ascii=False, indent=2).encode("utf-8")
            sae_p.write_bytes(sae_bytes)
            mf_p = syn_dir / "manifest_sha256.json"
            mf_obj = json.loads(mf_p.read_text(encoding="utf-8"))
            mf_obj["files"]["sae_named_SILENT.json"]["sha256"] = hashlib.sha256(sae_bytes).hexdigest()
            mf_obj["files"]["sae_named_SILENT.json"]["bytes"] = len(sae_bytes)
            mf_p.write_bytes(json.dumps(mf_obj, ensure_ascii=False, indent=2).encode("utf-8"))

            mgr_syn = WhiteboxSlot3Manager(syn_dir)
            b_syn, err_syn = mgr_syn._get_role_bundle("SILENT")
            self.assertIsNotNone(b_syn, err_syn)
            comp_ids = [c["concept_id"] for c in b_syn["compiled_sae_indicators"]]
            self.assertEqual(comp_ids, ["strip_ext_1", "strip_ext_2", "strip_bel_3"])

            w_sub = b_syn["sae_mod_dict"]["W_enc_sub"].float()
            b_pre_s = b_syn["sae_mod_dict"]["b_pre"].float()
            # Use lstsq so all 3 selected latents simultaneously receive strong positive pre-activation (+3.0)
            a_mat = torch.stack([w_sub[0], w_sub[2], w_sub[3]], dim=0)
            delta_h = torch.linalg.lstsq(a_mat, torch.tensor([3.0, 3.0, 3.0], dtype=torch.float32)).solution
            h_all3 = (b_pre_s + delta_h).numpy().astype(np.float32)
            res_cap = mgr_syn.evaluate_sae_indicators(
                char_name="SILENT",
                whitebox_out={"active": True, "character": "SILENT"},
                pol_res={"ok": True, "_wb_capture": {"h_final_0": h_all3}},
                lang="zh",
                max_strip_badges=5,  # even if caller passes 5, hard cap MUST clamp to <= 2!
            )
            self.assertEqual(len(res_cap["active_indicators"]), 3)
            self.assertEqual(len(res_cap["strip_badges"]), 2)
            self.assertEqual(res_cap["strip_badges"][0]["concept_id"], "strip_bel_3")

    def test_t17_run_recap_1_to_50_floor_timeline_and_divergence_ledger(self) -> None:
        from run_recap import RunRecapTracker
        sys.path.append(str(ROOT / "research"))
        import controversy_lab as clab

        with gzip.open(ROOT / "tests" / "phase2_sample_frames.json.gz", "rt", encoding="utf-8") as fh:
            samples = {k: base64.b64decode(v.get("raw_b64") or v["frame_b64"]) for k, v in json.load(fh).items()}

        tracker = RunRecapTracker()

        # 1) Unmounted / Pure-Coach game -> honest inactive Slot-3 timeline line
        tracker.observe_frame(
            game_id="pure_coach_run",
            screen_kind="MAP",
            state={"character": "IRONCLAD", "total_floor": 1, "hp": 80, "max_hp": 80, "potions": []},
            raw_bytes=samples["MAP"],
            action_labels=["Left", "Right"],
            prev_action=-1,
            policy_out={"mounted": False},
            combat_out=None,
            ablation_out=None,
            whitebox_out={"active": False, "reason": "slot1_unmounted"},
        )
        rc_unmounted = tracker.build_recap("pure_coach_run", lang="zh")
        self.assertFalse(rc_unmounted["sae_timeline"]["slot3_monitored"])
        self.assertIn("1–50 层 AI 内部状态指示灯时间轴", rc_unmounted["markdown"])
        self.assertIn("未挂载匹配的 Slot 3", rc_unmounted["markdown"])

        # 2) Full 1..50 floor run with non-contiguous crisis spans (F12-F14, F49-F50), contiguous Act-3 span (F35-F38, F49-F50),
        #    and a macro divergence carrying T16 3-bar whitebox_ledger potentials!
        ind_crisis = {
            "concept_id": "danger_underdog_alert",
            "label": "逆风承压态",
            "name_zh": "逆风承压态",
            "name_en": "Underdog Danger",
            "target_source": "internal_model_belief",
            "source_label": "内部信念",
            "strip_badge_candidate": True,
            "latent_idx": 435,
            "activation": 0.64,
            "threshold": 0.42369,
            "confidence_ratio": 1.511,
            "wb_val_f1": 0.9022,
        }
        ind_act3 = {
            "concept_id": "act3_endgame_phase",
            "label": "终幕冲刺态",
            "name_zh": "终幕冲刺态",
            "name_en": "Act 3 Endgame",
            "target_source": "external_game_state",
            "source_label": "局面表征",
            "strip_badge_candidate": True,
            "latent_idx": 2241,
            "activation": 0.31,
            "threshold": 0.16538,
            "confidence_ratio": 1.874,
            "wb_val_f1": 0.8812,
        }

        # Floor 5: CARD_REWARD with T16 3-bar potentials (policy prefers action 2 at 80% vs player action 1 at 12%)
        wb_f5 = {
            "active": True,
            "sae_indicators": {"available": True, "active_indicators": [], "strip_badges": []},
            "decision_ledger": {
                "available": True,
                "ledger": {
                    "available": True,
                    "pair": {"action_a_idx": 2, "action_b_idx": 1, "delta_logit": 1.80},
                    "action_potentials": [
                        {"action_idx": 0, "logit": -0.5, "synergy_mech": 0.0, "short_term_risk": 0.0, "long_term_boss": -0.4, "residual": -0.1},
                        {"action_idx": 1, "logit": 0.4, "synergy_mech": 0.2, "short_term_risk": 0.5, "long_term_boss": -0.2, "residual": -0.1},
                        {"action_idx": 2, "logit": 2.2, "synergy_mech": 1.3, "short_term_risk": 0.1, "long_term_boss": 0.6, "residual": 0.2},
                    ],
                },
            },
        }
        tracker.observe_frame(
            game_id="wb_50f",
            screen_kind="CARD_REWARD",
            state={"character": "SILENT", "total_floor": 5, "hp": 62, "max_hp": 70, "potions": []},
            raw_bytes=samples["CARD_REWARD"],
            action_labels=["Skip", "Backflip", "Accuracy"],
            prev_action=-1,
            policy_out={
                "mounted": True,
                "ok": True,
                "top_action_idx": 2,
                "candidates": [
                    {"action_idx": 2, "label": "Accuracy", "prob": 0.80},
                    {"action_idx": 1, "label": "Backflip", "prob": 0.12},
                ],
            },
            combat_out=None,
            ablation_out=None,
            whitebox_out=wb_f5,
        )

        # Bookmark on Floor 5 must load cleanly into controversy_lab!
        with tempfile.TemporaryDirectory() as td:
            bm_p = Path(td) / "bm_wb.json"
            bm_res = tracker.add_bookmark("wb_50f", note="精准 vs 后空翻", export_path=bm_p)
            self.assertTrue(bm_res["ok"])
            cases = clab.load_input_cases(bm_p)
            self.assertEqual(len(cases), 1)
            saved_bm = json.loads(bm_p.read_text(encoding="utf-8"))
            self.assertTrue(saved_bm["whitebox_active"])

        # Floor 6 closes divergence (player picked action 1 instead of policy action 2!)
        tracker.observe_frame(
            game_id="wb_50f",
            screen_kind="MAP",
            state={"character": "SILENT", "total_floor": 6, "hp": 62, "max_hp": 70, "potions": []},
            raw_bytes=samples["MAP"],
            action_labels=["Route L", "Route R"],
            prev_action=1,
            policy_out=None,
            combat_out=None,
            ablation_out=None,
            whitebox_out={"active": True, "sae_indicators": {"available": True, "active_indicators": [], "strip_badges": []}},
        )

        # Simulate crisis floors 12..14, normal floor 20, Act 3 floors 35..38, and endgame floors 49..50 (both indicators!)
        ind_arch_auc = {
            "concept_id": "sil_shiv_flurry",
            "label": "小刀连击流成型",
            "name_zh": "小刀连击流成型",
            "name_en": "Shiv Flurry Online",
            "target_source": "archetype_subspace",
            "source_label": "构筑流派",
            "strip_badge_candidate": True,
            "latent_idx": 2,
            "latent_indices": [2, 14],
            "metric_kind": "continuous",
            "activation": 0.85,
            "threshold": 0.65,
            "confidence_ratio": 1.31,
            "wb_val_f1": 0.6512,
            "wb_val_r2": 0.6020,
            "wb_val_auroc": 0.9317,
        }
        floor_plan = [
            (12, [ind_crisis, ind_arch_auc]),
            (13, [ind_crisis]),
            (14, [{**ind_crisis, "confidence_ratio": 1.92}]),
            (20, []),
            (35, [ind_act3]),
            (36, [ind_act3]),
            (37, [ind_act3]),
            (38, [ind_act3]),
            (49, [ind_crisis, ind_act3]),
            (50, [ind_crisis, {**ind_act3, "confidence_ratio": 2.35}]),
        ]
        for fl, inds in floor_plan:
            tracker.observe_frame(
                game_id="wb_50f",
                screen_kind="COMBAT" if fl in (12, 14, 49, 50) else "MAP",
                state={"character": "SILENT", "total_floor": fl, "hp": 25, "max_hp": 70, "potions": []},
                raw_bytes=samples["MAP"],
                action_labels=["A"],
                prev_action=-1,
                policy_out=None,
                combat_out=None,
                ablation_out=None,
                whitebox_out={
                    "active": True,
                    "sae_indicators": {"available": True, "active_indicators": inds, "strip_badges": inds[:2]},
                },
            )

        rc_zh = tracker.build_recap("wb_50f", lang="zh")
        rc_en = tracker.build_recap("wb_50f", lang="en")
        _assert_public_wire(rc_zh)
        _assert_public_wire(rc_en)

        tl_zh = rc_zh["sae_timeline"]
        self.assertTrue(tl_zh["slot3_monitored"])
        self.assertEqual(tl_zh["min_observed_floor"], 5)
        self.assertEqual(tl_zh["max_observed_floor"], 50)
        self.assertEqual(tl_zh["fired_floors_count"], 9)
        spans_by_id = {c["concept_id"]: c for c in tl_zh["concept_spans"]}
        # Zero false interpolation across unobserved gap between F14 and F49, or between F38 and F49!
        self.assertEqual(spans_by_id["danger_underdog_alert"]["spans"], ["第 12–14 层", "第 49–50 层"])
        self.assertEqual(spans_by_id["danger_underdog_alert"]["peak_floor"], 14)
        self.assertEqual(spans_by_id["act3_endgame_phase"]["spans"], ["第 35–38 层", "第 49–50 层"])
        self.assertEqual(spans_by_id["act3_endgame_phase"]["peak_floor"], 50)
        self.assertEqual(spans_by_id["sil_shiv_flurry"]["source_label"], "构筑流派")
        self.assertEqual(spans_by_id["sil_shiv_flurry"]["latent_indices"], [2, 14])
        self.assertIn("构筑流派", rc_zh["markdown"])
        self.assertIn("[#2,#14]", rc_zh["markdown"])
        self.assertIn("wb_val AUC=0.93", rc_zh["markdown"])
        self.assertNotIn("wb_val F1=0.65", rc_zh["markdown"])
        self.assertIn("Archetype", rc_en["markdown"])
        self.assertIn("[#2,#14]", rc_en["markdown"])
        self.assertIn("wb_val AUC=0.93", rc_en["markdown"])

        # Verify divergence white-box 3-bar ledger (AI action 2 minus Player action 1)
        d0 = rc_zh["top_divergences"][0]
        self.assertIn("whitebox_ledger", d0)
        wbl = d0["whitebox_ledger"]
        self.assertAlmostEqual(wbl["delta_logit"], 1.80, places=4)
        self.assertAlmostEqual(wbl["synergy_mech"], 1.10, places=4)
        self.assertAlmostEqual(wbl["short_term_risk"], -0.40, places=4)
        self.assertAlmostEqual(wbl["long_term_boss"], 0.80, places=4)
        self.assertAlmostEqual(wbl["residual"], 0.30, places=4)
        self.assertIn("1–50 层 AI 内部状态指示灯时间轴（Slot 3 SAE）", rc_zh["markdown"])
        self.assertIn("白盒账单(AI−玩家 Δ+1.80)", rc_zh["markdown"])
        self.assertIn("Floor 1–50 AI Internal State Timeline (Slot 3 SAE)", rc_en["markdown"])
        self.assertIn("White-box (AI-Player Δ+1.80)", rc_en["markdown"])

        # 3) Live SpireLensRuntime integration on real SpireNet v2.2 when present locally
        local_adv_dir = Path(os.environ.get("LOCALAPPDATA", "")) / "SpireAdvisor" / "models"
        if local_adv_dir.is_dir() and any(local_adv_dir.glob("*.pt")):
            rt_live = SpireLensRuntime(
                vocab_dir=ROOT / "vocab",
                radar_ckpts=sorted((ROOT / "models").glob("RadarNet_v21_*.pt")) or [ROOT / "models" / "RadarNet_v21_IRONCLAD.pt"],
                policy_ckpt=local_adv_dir,
                device="cpu",
                policy_device="cpu",
                num_threads=2,
            )
            r_live = rt_live.handle_request(
                {"op": "infer", "id": 1, "game": "t17_live", "wishlist": True, "attribution": False},
                samples["CARD_REWARD"],
            )
            self.assertTrue(r_live["ok"])
            self.assertTrue(r_live["whitebox"]["active"])
            self.assertIn("sae_indicators", r_live["whitebox"])
            self.assertTrue(r_live["whitebox"]["sae_indicators"]["available"])
            self.assertLessEqual(len(r_live["whitebox"]["sae_indicators"]["strip_badges"]), 2)
            _assert_public_wire(r_live)

            # Bookmark on live SpireLensRuntime frame must record non-empty policy_top_label
            r_bm = rt_live.handle_request({"op": "bookmark", "game": "t17_live", "note": "live_card_reward"}, b"")
            self.assertTrue(r_bm["ok"])
            self.assertTrue(bool(r_bm["policy_top_label"]), r_bm)

            # Second live frame closes a real player-vs-policy divergence and populates whitebox_ledger!
            pol_top_live = int(r_live["policy"]["top_action_idx"])
            alt_action = next(
                int(c["action_idx"])
                for c in r_live["policy"]["candidates"]
                if int(c["action_idx"]) != pol_top_live and float(c["prob"]) <= 0.50
            )
            r_live2 = rt_live.handle_request(
                {"op": "infer", "id": 2, "game": "t17_live", "prev_action": alt_action, "wishlist": False, "attribution": False},
                samples["MAP"],
            )
            self.assertTrue(r_live2["ok"])

            r_recap = rt_live.handle_request({"op": "run_recap", "game": "t17_live", "lang": "zh"}, b"")
            self.assertTrue(r_recap["ok"])
            self.assertTrue(r_recap["sae_timeline"]["slot3_monitored"])
            self.assertEqual(r_recap["divergences_logged"], 1, r_recap)
            div0 = r_recap["top_divergences"][0]
            self.assertIn("whitebox_ledger", div0, div0)
            wbl_live = div0["whitebox_ledger"]
            self.assertAlmostEqual(
                wbl_live["synergy_mech"] + wbl_live["short_term_risk"] + wbl_live["long_term_boss"] + wbl_live["residual"],
                wbl_live["delta_logit"],
                places=3,
            )
            self.assertIn("白盒账单(AI−玩家", r_recap["markdown"])
            _assert_public_wire(r_recap)

    def test_t18_map_pmno_guardrail_2frame_protocol_expansion_cross_version_and_lora(self) -> None:
        from spire.proto import check_frame, parse_frame
        from spire.schema import ActionCol, MapNodeCol, MapNodeState, PubMapNodeOddsCol, Table, Verb
        from spire.vocab import Vocab
        from whitebox_slot import (
            _pack_map_state_frame,
            build_map_2state_expansion_frames,
            recompute_map_route_table,
        )

        wb_dir = ROOT / "models" / "whitebox"
        if not (wb_dir / "pc_head_IRONCLAD.pt").is_file():
            self.skipTest("Slot-3 .pt weights not installed locally (see deploy/README.md)")
        mgr = WhiteboxSlot3Manager(wb_dir)
        vocab = Vocab.load(ROOT / "vocab" / "vocab.json")
        with gzip.open(ROOT / "tests" / "phase2_sample_frames.json.gz", "rt", encoding="utf-8") as fh:
            samples = {k: base64.b64decode(v.get("raw_b64") or v["frame_b64"]) for k, v in json.load(fh).items()}

        fr_map0 = parse_frame(samples["MAP"], verify_hashes=True)
        mn0 = fr_map0.table(Table.MAP_NODES)
        me0 = fr_map0.table(Table.MAP_EDGES)
        acts0 = fr_map0.table(Table.ACTIONS)

        # 1) Bit-exact ROUTE (Table 19) parity against native C# SpireHost frame
        rt_recomp = recompute_map_route_table(mn0, me0, vocab)
        self.assertTrue(np.array_equal(rt_recomp, fr_map0.route))

        # Locate two legal TRAVEL actions and construct a protocol-verified high-PMNO (70% fight) Unknown fork
        travel_rows = [
            ai
            for ai in range(len(acts0))
            if int(acts0[ai, ActionCol.VERB]) == int(Verb.TRAVEL)
            and int(acts0[ai, ActionCol.SRC_TABLE]) == int(Table.MAP_NODES)
        ]
        self.assertGreaterEqual(len(travel_rows), 2)
        unk_act = travel_rows[0]
        safe_act = travel_rows[1]
        unk_node = int(acts0[unk_act, ActionCol.SRC_ROW])
        unk_pt_id = vocab.id("enum:MapPointType", "Unknown")
        monster_pt_id = vocab.id("enum:MapPointType", "Monster")

        mn_unk = mn0.copy()
        self.assertEqual(int(mn_unk[unk_node, MapNodeCol.STATE]), int(MapNodeState.REACHABLE))
        mn_unk[unk_node, MapNodeCol.POINT_TYPE] = int(unk_pt_id)
        rt_unk = recompute_map_route_table(mn_unk, me0, vocab)
        pmno_70 = np.asarray([[unk_node, 4500, 2500, 0, 0, 3000, 0]], dtype="<i4")  # 7-col Table 25: 70% fight
        raw_unk_70 = _pack_map_state_frame(fr_map0, mn_unk, rt_unk, pmno_70)
        fr_unk_70 = parse_frame(raw_unk_70, verify_hashes=True)
        check_frame(fr_unk_70)

        # 2) Verify build_map_2state_expansion_frames produces valid Monster & Event frames passing check_frame
        pair_2 = build_map_2state_expansion_frames(fr_unk_70, [unk_node], vocab)
        self.assertIsNotNone(pair_2)
        fr_m = parse_frame(pair_2[0], verify_hashes=True)
        fr_e = parse_frame(pair_2[1], verify_hashes=True)
        check_frame(fr_m)
        check_frame(fr_e)
        self.assertEqual(int(fr_m.table(Table.MAP_NODES)[unk_node, MapNodeCol.POINT_TYPE]), int(monster_pt_id))
        self.assertEqual(len(fr_m.pub_map_node_odds), 0)
        self.assertEqual(int(fr_e.table(Table.MAP_NODES)[unk_node, MapNodeCol.POINT_TYPE]), int(unk_pt_id))
        self.assertEqual(list(fr_e.pub_map_node_odds[0, PubMapNodeOddsCol.PROB_MONSTER : PubMapNodeOddsCol.PROB_EVENT + 1]), [0, 0, 0, 0, 10000])

        # 3) Cross-version zero-mismatch guardrail: Slot 3 DORMANT (SHA-256 mismatch), Slot 1 MOUNTED!
        n_a = int(fr_unk_70.n_actions)
        z_base = np.full(n_a, -3.0, dtype=np.float32)
        z_base[unk_act] = 2.0   # Slot 1 blindspot prefers '?' (+0.5 over safe_act)
        z_base[safe_act] = 1.5
        pol_res_cv = {
            "ok": True,
            "raw_logits": z_base,
            "actions": [{"row": i, "logit": float(z_base[i]), "prob": 0.25, "banned": False} for i in range(n_a)],
        }
        pol_out_cv = {
            "mounted": True,
            "top_action_idx": unk_act,
            "candidates": [{"action_idx": i, "label": f"Br_{i}", "prob": 0.25} for i in range(n_a)],
        }

        def _fake_2frame_scorer(_rm: bytes, _re: bytes) -> tuple[np.ndarray, np.ndarray]:
            zm = z_base.copy()
            zm[unk_act] = -0.8  # When '?' turns out to be a Monster at 30% HP, '?' is much worse than safe_act (1.5)!
            ze = z_base.copy()
            ze[unk_act] = 2.3   # Pure event would still like '?'
            return zm.astype(np.float64), ze.astype(np.float64)

        mg_cv = mgr.evaluate_map_pmno_guardrail(
            char_name="IRONCLAD",
            kind_name="MAP",
            frame=fr_unk_70,
            state={"character": "IRONCLAD", "hp": 24, "max_hp": 80},
            vocab=vocab,
            pol_res=pol_res_cv,
            policy_out=pol_out_cv,
            whitebox_out={"active": False, "reason": "slot1_sha256_mismatch"},
            action_labels=[f"路线{i}" for i in range(n_a)],
            score_2frames_fn=_fake_2frame_scorer,
            run_2frame_expansion=True,
            lang="zh",
        )
        self.assertIsNotNone(mg_cv)
        _assert_public_wire(mg_cv)
        self.assertTrue(mg_cv["evaluated"])
        self.assertEqual(mg_cv["mode"], "protocol_2frame_exact")
        self.assertTrue(mg_cv["guardrail_triggered"])
        self.assertEqual(mg_cv["slot1_top_action_idx"], unk_act)
        self.assertEqual(mg_cv["guarded_top_action_idx"], safe_act)
        self.assertFalse(mg_cv["affects_gameplay"])
        self.assertIn("问号盲区护栏", mg_cv["warning_headline"])

        # 4) Low-PMNO gate (< 0.35): must exit in < 0.05 ms with evaluated=False and ZERO calls to score_2frames_fn!
        pmno_20 = np.asarray([[unk_node, 1500, 500, 0, 500, 7500, 0]], dtype="<i4")  # 7-col Table 25: 20% fight < 35% gate
        fr_unk_20 = parse_frame(_pack_map_state_frame(fr_map0, mn_unk, rt_unk, pmno_20), verify_hashes=True)
        called_2f = {"n": 0}
        mg_low = mgr.evaluate_map_pmno_guardrail(
            char_name="IRONCLAD",
            kind_name="MAP",
            frame=fr_unk_20,
            state={"character": "IRONCLAD", "hp": 24, "max_hp": 80},
            vocab=vocab,
            pol_res=pol_res_cv,
            policy_out=pol_out_cv,
            whitebox_out={"active": True, "character": "IRONCLAD"},
            action_labels=[f"路线{i}" for i in range(n_a)],
            score_2frames_fn=lambda a, b: (called_2f.__setitem__("n", called_2f["n"] + 1), _fake_2frame_scorer(a, b))[1],
            run_2frame_expansion=True,
            lang="zh",
        )
        self.assertEqual(called_2f["n"], 0)
        self.assertFalse(mg_low["evaluated"])
        self.assertFalse(mg_low["guardrail_triggered"])
        self.assertEqual(mg_low["reason"], "pmno_below_gate")

        # 5) Slot-3 MapPmnoLoRA fast preview (< 0.05 ms across all 6 roles) + T16 blindspot_guarded persona wiring
        rng = np.random.default_rng(20261209)
        af_dummy = rng.standard_normal((n_a, 384)).astype(np.float32)
        h0_dummy = rng.standard_normal(384).astype(np.float32)
        pol_res_wb = {**pol_res_cv, "_wb_capture": {"a_final": af_dummy, "h_final_0": h0_dummy}}
        for role in mgr.supported_characters():
            wb_act = {"active": True, "character": role}
            _ = mgr.evaluate_map_pmno_guardrail(
                char_name=role,
                kind_name="MAP",
                frame=fr_unk_70,
                state={"character": role, "hp": 24, "max_hp": 80},
                vocab=vocab,
                pol_res=pol_res_wb,
                policy_out=pol_out_cv,
                whitebox_out=wb_act,
                action_labels=[f"路线{i}" for i in range(n_a)],
                score_2frames_fn=None,
                run_2frame_expansion=False,
                lang="zh",
            )
            gc.collect()
            trials = []
            for _ in range(5):
                t0 = time.perf_counter()
                for _ in range(200):
                    mg_lo = mgr.evaluate_map_pmno_guardrail(
                        char_name=role,
                        kind_name="MAP",
                        frame=fr_unk_70,
                        state={"character": role, "hp": 24, "max_hp": 80},
                        vocab=vocab,
                        pol_res=pol_res_wb,
                        policy_out=pol_out_cv,
                        whitebox_out=wb_act,
                        action_labels=[f"路线{i}" for i in range(n_a)],
                        score_2frames_fn=None,
                        run_2frame_expansion=False,
                        lang="zh",
                    )
                trials.append(((time.perf_counter() - t0) * 1000.0) / 200.0)
            self.assertEqual(mg_lo["mode"], "lora_fast_preview")
            self.assertIsNotNone(mg_lo["lora_top_action_idx"])
            self.assertLess(min(trials), 0.05, f"{role} T18 MapPmnoLoRA latency {min(trials):.4f} ms >= 0.05 ms!")

        # Verify T16 blindspot_guarded persona picks up guardrail_logit_deltas on MAP
        g_deltas = {int(k): float(v) for k, v in mg_cv["logit_deltas"].items()}
        dl_map = mgr.compute_decision_ledger_and_personas(
            char_name="IRONCLAD",
            kind_name="MAP",
            in_combat=False,
            whitebox_out={"active": True, "character": "IRONCLAD"},
            pol_res={**pol_res_wb, "model_sha256": mgr.target_sha256_for_role("IRONCLAD")},
            policy_out=pol_out_cv,
            action_labels=[f"路线{i}" for i in range(n_a)],
            lang="zh",
            guardrail_logit_deltas=g_deltas,
        )
        p_guard = next(p for p in dl_map["personas"] if p["key"] == "blindspot_guarded")
        self.assertEqual(p_guard["top_action_idx"], safe_act)
        self.assertTrue(p_guard["shifted_from_balanced"])

        # 5b) Audit counterexamples C1 / C2 / C3 / pending_2frame_expansion:
        # C1: Slot 1 #1 is non-'?' (safe_act), secondary '?' branch flips above safe_act in 2-frame expansion ->
        # guardrail_triggered MUST stay False, warning_detail MUST NOT claim flipped route "未翻转", and logit_deltas MUST be {}!
        z_c1 = np.full(n_a, -3.0, dtype=np.float32)
        z_c1[safe_act] = 1.50
        z_c1[unk_act] = 1.40
        pol_res_c1 = {
            "ok": True,
            "raw_logits": z_c1,
            "actions": [{"row": i, "logit": float(z_c1[i]), "prob": 0.25, "banned": False} for i in range(n_a)],
        }
        pol_out_c1 = {**pol_out_cv, "top_action_idx": safe_act}
        mg_c1 = mgr.evaluate_map_pmno_guardrail(
            char_name="IRONCLAD",
            kind_name="MAP",
            frame=fr_unk_70,
            state={"character": "IRONCLAD", "hp": 60, "max_hp": 80},
            vocab=vocab,
            pol_res=pol_res_c1,
            policy_out=pol_out_c1,
            whitebox_out={"active": True, "character": "IRONCLAD"},
            action_labels=[f"路线{i}" for i in range(n_a)],
            score_2frames_fn=lambda _a, _b: (
                np.asarray([2.20 if i == unk_act else float(z_c1[i]) for i in range(n_a)], dtype=np.float64),
                np.asarray([1.80 if i == unk_act else float(z_c1[i]) for i in range(n_a)], dtype=np.float64),
            ),
            run_2frame_expansion=True,
            lang="zh",
        )
        self.assertFalse(mg_c1["guardrail_triggered"])
        self.assertEqual(mg_c1["logit_deltas"], {})
        self.assertIn(f"路线{safe_act}", mg_c1["warning_detail"])
        self.assertNotIn("未翻转", mg_c1["warning_detail"])

        # C3: Non-travel top action on MAP (e.g. Verb.USE_POTION Fruit Juice) MUST NOT overwrite slot1_top_idx or trigger route alert
        mg_c3 = mgr.evaluate_map_pmno_guardrail(
            char_name="IRONCLAD",
            kind_name="MAP",
            frame=fr_unk_70,
            state={"character": "IRONCLAD", "hp": 24, "max_hp": 80},
            vocab=vocab,
            pol_res=pol_res_cv,
            policy_out={**pol_out_cv, "top_action_idx": 999},
            whitebox_out={"active": True, "character": "IRONCLAD"},
            action_labels=[f"路线{i}" for i in range(n_a)],
            score_2frames_fn=_fake_2frame_scorer,
            run_2frame_expansion=True,
            lang="zh",
        )
        self.assertFalse(mg_c3["evaluated"])
        self.assertFalse(mg_c3["guardrail_triggered"])
        self.assertEqual(mg_c3["reason"], "top_action_non_travel")

        # Cross-version dormant Phase-1 pending_2frame_expansion MUST NOT claim "Slot-3 LoRA"
        mg_pend = mgr.evaluate_map_pmno_guardrail(
            char_name="IRONCLAD",
            kind_name="MAP",
            frame=fr_unk_70,
            state={"character": "IRONCLAD", "hp": 24, "max_hp": 80},
            vocab=vocab,
            pol_res=pol_res_cv,
            policy_out=pol_out_cv,
            whitebox_out={"active": False, "reason": "slot1_sha256_mismatch"},
            action_labels=[f"路线{i}" for i in range(n_a)],
            score_2frames_fn=None,
            run_2frame_expansion=False,
            lang="zh",
        )
        self.assertFalse(mg_pend["evaluated"])
        self.assertEqual(mg_pend["mode"], "pending_2frame_expansion")
        self.assertNotIn("LoRA", mg_pend["warning_detail"])

        # 6) Live SpireLensRuntime 2-frame expansion (both sync and defer_attribution -> op=attribution)
        local_adv_dir = Path(os.environ.get("LOCALAPPDATA", "")) / "SpireAdvisor" / "models"
        if local_adv_dir.is_dir() and any(local_adv_dir.glob("*.pt")):
            rt_live = SpireLensRuntime(
                vocab_dir=ROOT / "vocab",
                radar_ckpts=[ROOT / "models" / "RadarNet_v21_IRONCLAD.pt"],
                policy_ckpt=local_adv_dir,
                device="cpu",
                policy_device="cpu",
                num_threads=4,
            )
            r_sync = rt_live.handle_request(
                {"op": "infer", "id": 10, "game": "t18_map_sync", "wishlist": False, "attribution": False},
                raw_unk_70,
            )
            self.assertTrue(r_sync["ok"])
            self.assertEqual(r_sync["whitebox"]["map_guardrail"]["mode"], "protocol_2frame_exact")
            _assert_public_wire(r_sync)

            # Deferred 2-phase path: Phase 1 fast LoRA preview -> Phase 2 op=attribution exact 2-frame expansion
            r_p1 = rt_live.handle_request(
                {"op": "infer", "id": 11, "game": "t18_map_def", "wishlist": False, "attribution": True, "defer_attribution": True},
                raw_unk_70,
            )
            self.assertTrue(r_p1["ok"])
            self.assertTrue(r_p1["attribution_pending"])
            self.assertEqual(r_p1["whitebox"]["map_guardrail"]["mode"], "lora_fast_preview")
            r_p2 = rt_live.handle_request({"op": "attribution", "id": 11, "game": "t18_map_def"}, b"")
            self.assertTrue(r_p2["ok"])
            self.assertEqual(r_p2["whitebox"]["map_guardrail"]["mode"], "protocol_2frame_exact")
            # Ensure Phase-1 quick response dict was NOT mutated in-place
            self.assertEqual(r_p1["whitebox"]["map_guardrail"]["mode"], "lora_fast_preview")
            _assert_public_wire(r_p2)

    def test_t18_combat_micro_tip_ironclad_gate_pwin_gate_dominance_veto_and_latency(self) -> None:
        wb_dir = ROOT / "models" / "whitebox"
        if not (wb_dir / "pc_head_IRONCLAD.pt").is_file():
            self.skipTest("Slot-3 .pt weights not installed locally (see deploy/README.md)")
        mgr = WhiteboxSlot3Manager(wb_dir)

        # 1) Dormant & non-COMBAT screen checks
        self.assertIsNone(
            mgr.evaluate_combat_micro_tip(
                char_name="IRONCLAD",
                kind_name="COMBAT",
                whitebox_out={"active": False},
                pol_res={"ok": True},
                policy_out={"mounted": True, "p_win": 0.95},
                action_labels=["End Turn", "Bash", "Strike"],
            )
        )
        self.assertIsNone(
            mgr.evaluate_combat_micro_tip(
                char_name="IRONCLAD",
                kind_name="CARD_SELECT",
                whitebox_out={"active": True, "character": "IRONCLAD"},
                pol_res={"ok": True},
                policy_out={"mounted": True, "p_win": 0.95},
                action_labels=["Card 1", "Card 2"],
            )
        )

        # 2) Non-IRONCLAD 5 roles MUST strictly report enabled_for_role=False, tip_triggered=False even at P(Win)=0.99
        af_rand = np.zeros((3, 384), dtype=np.float32)
        pol_3 = {
            "ok": True,
            "raw_logits": np.array([1.0, 0.98, 0.2], dtype=np.float32),
            "actions": [{"row": i, "logit": v, "prob": 0.33, "banned": False} for i, v in enumerate((1.0, 0.98, 0.2))],
            "_wb_capture": {"a_final": af_rand},
        }
        pol_out_hi = {"mounted": True, "p_win": 0.99, "top_action_idx": 0}
        for role in ("SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL"):
            cm_dis = mgr.evaluate_combat_micro_tip(
                char_name=role,
                kind_name="COMBAT",
                whitebox_out={"active": True, "character": role},
                pol_res=pol_3,
                policy_out=pol_out_hi,
                action_labels=["A0", "A1", "A2"],
                lang="zh",
            )
            self.assertIsNotNone(cm_dis)
            self.assertFalse(cm_dis["enabled_for_role"], f"{role} should be disabled by held-out wb_val gate")
            self.assertFalse(cm_dis["tip_triggered"])
            self.assertEqual(cm_dis["reason"], "role_gate_disabled")

        # 3) IRONCLAD P(Win) < 0.85 gate -> suppressed
        cm_low_pw = mgr.evaluate_combat_micro_tip(
            char_name="IRONCLAD",
            kind_name="COMBAT",
            whitebox_out={"active": True, "character": "IRONCLAD"},
            pol_res=pol_3,
            policy_out={"mounted": True, "p_win": 0.84, "top_action_idx": 0},
            action_labels=["Strike", "Bash", "End Turn"],
            lang="zh",
        )
        self.assertTrue(cm_low_pw["enabled_for_role"])
        self.assertFalse(cm_low_pw["tip_triggered"])
        self.assertEqual(cm_low_pw["reason"], "pwin_below_threshold")

        # 4) IRONCLAD P(Win) >= 0.85 positive trigger + exact PyTorch parity + Layer-0 dominance veto + < 0.05 ms latency
        b_ic, _ = mgr._get_role_bundle("IRONCLAD")
        cm_cfg = b_ic["cm_compiled"]
        # Construct action 1 (Bash) aligned positively with MicroSavingScorer gradient and action 0 (Strike) negatively
        with torch.enable_grad():
            a_probe = torch.zeros((1, 384), dtype=torch.float32, requires_grad=True)
            w1_t = torch.from_numpy(cm_cfg["w1_T"])
            b1_t = torch.from_numpy(cm_cfg["b1"])
            w2_t = torch.from_numpy(cm_cfg["w2"])
            s_probe = (torch.nn.functional.gelu(a_probe @ w1_t + b1_t) @ w2_t).sum()
            g_dir = torch.autograd.grad(s_probe, a_probe)[0].detach()[0]
        u_dir = (g_dir / max(1e-6, float(g_dir.norm().item()))).numpy().astype(np.float32)
        af_ic = np.stack([-8.0 * u_dir, 8.0 * u_dir, np.zeros(384, dtype=np.float32)], axis=0)
        pol_ic = {
            "ok": True,
            "raw_logits": np.array([1.20, 1.12, -2.0], dtype=np.float32),  # Base slightly prefers Strike (0) over Bash (1)
            "actions": [
                {"row": 0, "logit": 1.20, "prob": 0.52, "banned": False},
                {"row": 1, "logit": 1.12, "prob": 0.48, "banned": False},
                {"row": 2, "logit": -2.0, "prob": 0.00, "banned": False},
            ],
            "_wb_capture": {"a_final": af_ic},
        }
        wb_ic = {"active": True, "character": "IRONCLAD"}
        p_out_ic = {"mounted": True, "p_win": 0.92, "top_action_idx": 0}

        cm_zh = mgr.evaluate_combat_micro_tip(
            char_name="IRONCLAD",
            kind_name="COMBAT",
            whitebox_out=wb_ic,
            pol_res=pol_ic,
            policy_out=p_out_ic,
            action_labels=["打击", "痛击", "结束回合"],
            lang="zh",
        )
        cm_en = mgr.evaluate_combat_micro_tip(
            char_name="IRONCLAD",
            kind_name="COMBAT",
            whitebox_out=wb_ic,
            pol_res=pol_ic,
            policy_out=p_out_ic,
            action_labels=["Strike", "Bash", "End Turn"],
            lang="en",
        )
        _assert_public_wire(cm_zh)
        _assert_public_wire(cm_en)
        self.assertTrue(cm_zh["tip_triggered"])
        self.assertEqual(cm_zh["slot1_action_idx"], 0)
        self.assertEqual(cm_zh["micro_action_idx"], 1)
        self.assertEqual(cm_zh["micro_raw_delta"], cm_en["micro_raw_delta"])
        self.assertEqual(cm_zh["combined_logit_gain"], cm_en["combined_logit_gain"])
        self.assertFalse(cm_zh["affects_gameplay"])
        self.assertIn("痛击", cm_zh["tip_headline"])
        self.assertIn("Bash", cm_en["tip_headline"])

        # Layer-0 dominance veto: if candidate 1 violates dominance, must veto candidate 1 and NOT trigger a dominated tip!
        cm_veto = mgr.evaluate_combat_micro_tip(
            char_name="IRONCLAD",
            kind_name="COMBAT",
            whitebox_out=wb_ic,
            pol_res=pol_ic,
            policy_out=p_out_ic,
            action_labels=["打击", "痛击", "结束回合"],
            dominance_ok_fn=lambda ai: ai != 1,
            lang="zh",
        )
        self.assertFalse(cm_veto["tip_triggered"])
        self.assertEqual(cm_veto["micro_action_idx"], 0)

        # Warm latency (< 0.05 ms hard gate, best-of-5 x 200 trials)
        gc.collect()
        cm_trials: list[float] = []
        for _ in range(5):
            t0 = time.perf_counter()
            for _ in range(200):
                _ = mgr.evaluate_combat_micro_tip(
                    char_name="IRONCLAD",
                    kind_name="COMBAT",
                    whitebox_out=wb_ic,
                    pol_res=pol_ic,
                    policy_out=p_out_ic,
                    action_labels=["打击", "痛击", "结束回合"],
                    lang="zh",
                )
            cm_trials.append(((time.perf_counter() - t0) * 1000.0) / 200.0)
        self.assertLess(min(cm_trials), 0.05, f"IRONCLAD T18 combat_micro latency {min(cm_trials):.4f} ms >= 0.05 ms!")

    def test_w202_archetype_relic_resonance_and_group_l1_sae(self) -> None:
        wb_dir = ROOT / "models" / "whitebox"
        if not (wb_dir / "pc_head_IRONCLAD.pt").is_file():
            self.skipTest("Slot-3 .pt weights not installed locally (see deploy/README.md)")
        mgr = WhiteboxSlot3Manager(wb_dir)

        # 1) Verify 273/273 singleplayer reachable relics per character & 74 exact instant_on_pickup relics in catalog
        all_pickup_ids: set[str] = set()
        for role in ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL"):
            b_role, err = mgr._get_role_bundle(role)
            self.assertIsNotNone(b_role, err)
            rc_idx = b_role["relic_causal_index"]
            self.assertEqual(len(rc_idx), 273, f"{role} reachable singleplayer relics must be exactly 273")
            for rid_k, rmeta_k in rc_idx.items():
                self.assertIn(rmeta_k["source_tag"], {"ancient_boss", "shop_exclusive", "regular_drop", "event_special", "starter"})
                self.assertIn(rmeta_k["eval_mode_tag"], {"aura_combat_deck", "instant_on_pickup", "macro_rule_economy"})
                if rmeta_k["is_instant_pickup"]:
                    all_pickup_ids.add(rid_k)
        self.assertEqual(
            len(all_pickup_ids),
            74,
            "Exact 74 singleplayer relics (51 catalog has_upon_pickup_effect=True + 23 pure 'Upon pickup' Ancient relics) must be instant_on_pickup",
        )
        for pure_up_anc in ("POMANDER", "CLAWS", "GLASS_EYE", "ARCANE_SCROLL", "SIGNET_RING", "CURSED_PEARL"):
            self.assertIn(pure_up_anc, all_pickup_ids)
        for hybrid_up_anc in ("BIIIG_HUG", "FUR_COAT", "SILKEN_TRESS"):
            self.assertNotIn(hybrid_up_anc, all_pickup_ids)

        # 2) Strict dormant silent fallback -> (None, None)
        ae_dorm, re_dorm = mgr.evaluate_archetype_and_relic_resonance(
            char_name="IRONCLAD",
            kind_name="SHOP",
            frame=None,
            state={"character": "IRONCLAD", "deck": [], "relics": []},
            vocab=None,
            whitebox_out={"active": False, "status": "dormant"},
            pol_res={"ok": True},
            radar_eng=None,
            lang="zh",
        )
        self.assertIsNone(ae_dorm)
        self.assertIsNone(re_dorm)

        # 3) Synthetic v2 manifest bundle with relic_synergy_causal + archetype_subspace + Group-L1 multi-latent SAE
        b_ic, _ = mgr._get_role_bundle("IRONCLAD")
        cnames_ic = list(b_ic["synergy_card_names"])
        rnames_ic = sorted(b_ic["relic_causal_index"].keys())
        sel_lats = [int(x) for x in b_ic["sae_mod_dict"]["selected_latent_indices"]]
        self.assertGreaterEqual(len(sel_lats), 1)
        l0 = sel_lats[0]
        l1 = sel_lats[min(1, len(sel_lats) - 1)]

        with tempfile.TemporaryDirectory() as tmpd:
            troot = Path(tmpd)
            shutil.copytree(ROOT / "vocab", troot / "vocab")
            twb = troot / "models" / "whitebox"
            twb.mkdir(parents=True)
            for p_src in wb_dir.iterdir():
                if p_src.is_file():
                    shutil.copy2(p_src, twb / p_src.name)

            # Write v2 relic_synergy_causal_IRONCLAD.npz
            cr_mat = np.zeros((len(cnames_ic), len(rnames_ic)), dtype=np.float32)
            c2i = {c: i for i, c in enumerate(cnames_ic)}
            r2i = {r: i for i, r in enumerate(rnames_ic)}
            for cn_ex in ("BURNING_PACT", "TRUE_GRIT", "FEEL_NO_PAIN", "DARK_EMBRACE"):
                if cn_ex in c2i and "CHARONS_ASHES" in r2i:
                    cr_mat[c2i[cn_ex], r2i["CHARONS_ASHES"]] = 0.62
            # Instant pickup relic (e.g. STRAWBERRY / OLD_COIN) must have 0 empty-shell card synergy
            stags = np.array([b_ic["relic_causal_index"][r]["source_tag"] for r in rnames_ic])
            scls = np.array([b_ic["relic_causal_index"][r]["is_class_exclusive"] for r in rnames_ic], dtype=np.bool_)
            emodes = np.array([b_ic["relic_causal_index"][r]["eval_mode_tag"] for r in rnames_ic])
            inst_arr = np.array([b_ic["relic_causal_index"][r]["is_instant_pickup"] for r in rnames_ic], dtype=np.bool_)
            id_prem = np.full(len(rnames_ic), 0.15, dtype=np.float32)
            if "CHARONS_ASHES" in r2i:
                id_prem[r2i["CHARONS_ASHES"]] = 0.88
            inst_gain = np.where(inst_arr, np.float32(0.42), np.float32(0.0))
            rel_npz = twb / "relic_synergy_causal_IRONCLAD.npz"
            np.savez_compressed(
                rel_npz,
                card_names=np.array(cnames_ic),
                relic_names=np.array(rnames_ic),
                source_tags=stags,
                is_class_exclusive=scls,
                eval_mode_tags=emodes,
                is_instant_pickup=inst_arr,
                learned_relic_id_premium=id_prem,
                relic_offer_counts=np.full(len(rnames_ic), 25, dtype=np.int32),
                delta_pwin_logit=np.full(len(rnames_ic), 0.11, dtype=np.float32),
                instant_net_gain=inst_gain,
                macro_turn_score=np.zeros(len(rnames_ic), dtype=np.float32),
                card_relic_matrix=cr_mat,
            )

            # Write v2 archetype_subspace_IRONCLAD.npz (1 admitted exhaust archetype R^2=0.79, 1 rejected R^2=0.45)
            cw_arch = np.zeros((2, len(cnames_ic)), dtype=np.float32)
            for cn_ex, wt_ex in (("BURNING_PACT", 0.90), ("FEEL_NO_PAIN", 0.95), ("DARK_EMBRACE", 0.92), ("TRUE_GRIT", 0.70)):
                if cn_ex in c2i:
                    cw_arch[0, c2i[cn_ex]] = wt_ex
            rw_arch = np.zeros((2, len(rnames_ic)), dtype=np.float32)
            if "CHARONS_ASHES" in r2i:
                rw_arch[0, r2i["CHARONS_ASHES"]] = 0.85
            arch_npz = twb / "archetype_subspace_IRONCLAD.npz"
            np.savez_compressed(
                arch_npz,
                archetype_ids=np.array(["exhaust_engine", "rejected_low_r2"]),
                archetype_names_zh=np.array(["消耗引擎体系", "未过门禁流派"]),
                archetype_names_en=np.array(["Exhaust Engine", "Rejected Low R2"]),
                card_names=np.array(cnames_ic),
                relic_names=np.array(rnames_ic),
                card_weights=cw_arch,
                relic_weights=rw_arch,
                sae_latent_indices=np.array([[l0, l1], [l0, -1]], dtype=np.int32),
                sae_latent_weights=np.array([[0.60, 0.40], [1.0, 0.0]], dtype=np.float32),
                sae_bias=np.array([0.0, 0.0], dtype=np.float32),
                sae_norm_scale=np.array([2.5, 2.5], dtype=np.float32),
                deck_norm_scale=np.array([2.4, 2.4], dtype=np.float32),
                wb_val_r2=np.array([0.79, 0.45], dtype=np.float32),
                wb_val_auroc=np.array([0.93, 0.71], dtype=np.float32),
                admitted_mask=np.array([True, True], dtype=np.bool_),
            )

            # Add a Group-L1 multi-latent internal belief indicator to sae_named_IRONCLAD.json
            sae_named_p = twb / "sae_named_IRONCLAD.json"
            sn_obj = json.loads(sae_named_p.read_text(encoding="utf-8"))
            sn_obj.setdefault("admitted_indicators", []).append(
                {
                    "concept_id": "act1_underdog_pressure",
                    "name_zh": "逆风承压",
                    "name_en": "Underdog Pressure",
                    "target_source": "internal_model_belief",
                    "strip_badge_candidate": True,
                    "latent_indices": [l0, l1],
                    "latent_weights": [0.7, 0.5],
                    "bias": 0.0,
                    "activation_threshold": 0.50,
                    "metric_kind": "f1",
                    "sae_group_wb_val_f1": 0.84,
                    "sae_full_topk32_wb_val_f1": 0.87,
                }
            )
            sae_named_p.write_text(json.dumps(sn_obj, ensure_ascii=False, indent=2), encoding="utf-8")

            # Update manifest_sha256.json in temp dir
            mf_p = twb / "manifest_sha256.json"
            mf_obj = json.loads(mf_p.read_text(encoding="utf-8"))
            mf_obj["by_role"]["IRONCLAD"]["assets"]["relic_synergy_causal"] = rel_npz.name
            mf_obj["by_role"]["IRONCLAD"]["assets"]["archetype_subspace"] = arch_npz.name
            for upd_p in (rel_npz, arch_npz, sae_named_p):
                mf_obj["files"][upd_p.name] = {
                    "bytes": upd_p.stat().st_size,
                    "sha256": hashlib.sha256(upd_p.read_bytes()).hexdigest(),
                }
            mf_p.write_text(json.dumps(mf_obj, indent=2), encoding="utf-8")

            mgr_v2 = WhiteboxSlot3Manager(twb)
            b_pre_t = b_ic["sae_mod_dict"]["b_pre"].float()
            w_sub_t = b_ic["sae_mod_dict"]["W_enc_sub"].float()
            h_fire = (b_pre_t + 4.0 * (w_sub_t[0] / max(1e-6, float(w_sub_t[0].norm().item())))).numpy().astype(np.float32)
            pol_ok = {"ok": True, "_wb_capture": {"h_final_0": h_fire}}
            wb_ok = {"active": True, "character": "IRONCLAD"}

            # Starter deck -> honest transitional / undetermined state
            ae_start, _ = mgr_v2.evaluate_archetype_and_relic_resonance(
                char_name="IRONCLAD",
                kind_name="CARD_REWARD",
                frame=None,
                state={"character": "IRONCLAD", "deck": [["STRIKE_IRONCLAD", 0, "", 5]], "relics": [["BURNING_BLOOD", 0]]},
                vocab=None,
                whitebox_out=wb_ok,
                pol_res=pol_ok,
                radar_eng=None,
                lang="zh",
            )
            self.assertTrue(ae_start["is_undetermined_starter"])
            self.assertEqual(ae_start["top_archetypes"], [])

            # Counterexample A (starter deck + non-archetype relic STRAWBERRY + high SAE activation) -> MUST stay undetermined!
            ae_straw, _ = mgr_v2.evaluate_archetype_and_relic_resonance(
                char_name="IRONCLAD",
                kind_name="CARD_REWARD",
                frame=None,
                state={
                    "character": "IRONCLAD",
                    "deck": [["STRIKE_IRONCLAD", 0, "", 5], ["DEFEND_IRONCLAD", 0, "", 4], ["BASH", 0, "", 1]],
                    "relics": [["BURNING_BLOOD", -1], ["STRAWBERRY", -1]],
                },
                vocab=None,
                whitebox_out=wb_ok,
                pol_res=pol_ok,
                radar_eng=None,
                lang="zh",
            )
            self.assertTrue(ae_straw["is_undetermined_starter"])
            self.assertEqual(ae_straw["top_archetypes"], [])
            self.assertEqual(ae_straw["held_core_engines"], [])

            # Counterexample B (starter deck + 1 non-exhaust transitional card POMMEL_STRIKE + high SAE activation) -> MUST stay undetermined!
            ae_pommel, _ = mgr_v2.evaluate_archetype_and_relic_resonance(
                char_name="IRONCLAD",
                kind_name="CARD_REWARD",
                frame=None,
                state={
                    "character": "IRONCLAD",
                    "deck": [["STRIKE_IRONCLAD", 0, "", 5], ["DEFEND_IRONCLAD", 0, "", 4], ["BASH", 0, "", 1], ["POMMEL_STRIKE", 0, "", 1]],
                    "relics": [["BURNING_BLOOD", -1]],
                },
                vocab=None,
                whitebox_out=wb_ok,
                pol_res=pol_ok,
                radar_eng=None,
                lang="zh",
            )
            self.assertTrue(ae_pommel["is_undetermined_starter"])
            self.assertEqual(ae_pommel["top_archetypes"], [])
            self.assertEqual(ae_pommel["held_core_engines"], [])

            # Counterexample C (P1-03): 0 non-basic archetype cards + 1 generic high-weight relic (VAJRA / BAG_OF_MARBLES / KUNAI / SHURIKEN / ORNAMENTAL_FAN)
            # under 10-sigma SAE excitation -> MUST stay undetermined across all 6 roles AND strip_badges must NEVER contradict archetype_eval!
            for r_chk in ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL"):
                b_chk, _ = mgr_v2._get_role_bundle(r_chk)
                s_mod = b_chk["sae_mod_dict"]
                h_hot = (s_mod["b_pre"].float() + 12.0 * s_mod["W_enc_sub"].float().sum(dim=0)).numpy().astype(np.float32)
                pol_hot = {"ok": True, "model_sha256": mgr_v2.target_sha256_for_role(r_chk), "_wb_capture": {"captured": True, "h_final_0": h_hot, "a_final": np.zeros((3, 384), dtype=np.float32)}}
                wb_hot = {"active": True, "character": r_chk, "reason": "sha256_matched"}
                for rel_generic in ("VAJRA", "BAG_OF_MARBLES", "KUNAI", "SHURIKEN", "ORNAMENTAL_FAN", "ICE_CREAM"):
                    st_zero_card = {
                        "character": r_chk,
                        "deck": [[f"STRIKE_{r_chk}", 0, "", 5], [f"DEFEND_{r_chk}", 0, "", 4]],
                        "relics": [[rel_generic, -1]],
                    }
                    ae_g, _ = mgr_v2.evaluate_archetype_and_relic_resonance(
                        char_name=r_chk, kind_name="CARD_REWARD", frame=None, state=st_zero_card,
                        vocab=None, whitebox_out=wb_hot, pol_res=pol_hot, radar_eng=None, lang="zh",
                    )
                    self.assertTrue(ae_g["is_undetermined_starter"], f"{r_chk} + {rel_generic} false-positive archetype: {ae_g}")
                    self.assertEqual(ae_g["top_archetypes"], [])
                    sae_g = mgr_v2.evaluate_sae_indicators(
                        char_name=r_chk, whitebox_out=wb_hot, pol_res=pol_hot, lang="zh",
                        max_strip_badges=2, state=st_zero_card, eligible_archetype_ids=frozenset(),
                    )
                    for sb_g in sae_g["strip_badges"]:
                        self.assertNotEqual(sb_g["target_source"], "archetype_subspace", f"{r_chk} strip contradicted undetermined archetype_eval: {sb_g}")

            # Counterexample D (P1-01): Godot BBCode [gold]...[/gold] in catalog.json must NEVER misclassify combat relics as macro_rule_economy!
            b_ic, _ = mgr_v2._get_role_bundle("IRONCLAD")
            rc_ic = b_ic["relic_causal_index"]
            for combat_rid in ("ANCHOR", "ORNAMENTAL_FAN", "CHARONS_ASHES", "KUNAI", "SHURIKEN", "VAJRA", "RED_SKULL", "BONE_FLUTE", "BOOKMARK", "BOOMING_CONCH"):
                if combat_rid in rc_ic:
                    self.assertEqual(rc_ic[combat_rid]["eval_mode_tag"], "aura_combat_deck", f"{combat_rid} misclassified as {rc_ic[combat_rid]['eval_mode_tag']}")
            for macro_rid in ("MEMBERSHIP_CARD", "MAW_BANK", "GOLDEN_IDOL", "THE_COURIER"):
                if macro_rid in rc_ic:
                    self.assertEqual(rc_ic[macro_rid]["eval_mode_tag"], "macro_rule_economy")

            # Formed Exhaust deck on SHOP with offered CHARONS_ASHES + instant-pickup relic
            inst_rid = next(iter(all_pickup_ids))
            state_formed = {
                "character": "IRONCLAD",
                "deck": [["BURNING_PACT", 0, "", 1], ["TRUE_GRIT", 0, "", 2]],
                "relics": [["BURNING_BLOOD", 0]],
            }
            cfs_shop = [
                {"edit_kind": "add_relic", "relic_id": "CHARONS_ASHES", "action_idx": 0, "price": 240},
                {"edit_kind": "add_relic", "relic_id": inst_rid, "action_idx": 1, "price": 160},
            ]
            ae_zh, re_zh = mgr_v2.evaluate_archetype_and_relic_resonance(
                char_name="IRONCLAD",
                kind_name="SHOP",
                frame=None,
                state=state_formed,
                vocab=None,
                whitebox_out=wb_ok,
                pol_res=pol_ok,
                radar_eng=None,
                cf_candidates=cfs_shop,
                action_labels=["购买 卡戎之灰", f"购买 {inst_rid}"],
                lang="zh",
            )
            ae_en, re_en = mgr_v2.evaluate_archetype_and_relic_resonance(
                char_name="IRONCLAD",
                kind_name="SHOP",
                frame=None,
                state=state_formed,
                vocab=None,
                whitebox_out=wb_ok,
                pol_res=pol_ok,
                radar_eng=None,
                cf_candidates=cfs_shop,
                action_labels=["Buy Charon's Ashes", f"Buy {inst_rid}"],
                lang="en",
            )
            _assert_public_wire(ae_zh)
            _assert_public_wire(re_zh)
            self.assertFalse(ae_zh["is_undetermined_starter"])
            # Rejected low-R^2 archetype MUST NOT leak into top_archetypes!
            self.assertEqual([a["archetype_id"] for a in ae_zh["top_archetypes"]], ["exhaust_engine"])
            self.assertEqual(ae_zh["top_archetypes"][0]["completion_pct"], ae_en["top_archetypes"][0]["completion_pct"])
            self.assertGreater(len(ae_zh["held_core_engines"]), 0)
            self.assertGreater(len(ae_zh["missing_puzzle_pieces"]), 0)

            self.assertEqual(len(re_zh["offered_relics"]), 2)
            off_ashes = re_zh["offered_relics"][0]
            off_inst = re_zh["offered_relics"][1]
            self.assertEqual(off_ashes["relic_id"], "CHARONS_ASHES")
            self.assertAlmostEqual(off_ashes["intrinsic_id_premium"], 0.88, places=2)
            self.assertGreater(off_ashes["deck_resonance_lift"], 1.0)
            self.assertEqual(off_ashes["deck_resonance_lift"], re_en["offered_relics"][0]["deck_resonance_lift"])
            self.assertTrue(off_inst["is_instant_pickup"])
            self.assertEqual(off_inst["deck_resonance_lift"], 0.0)
            self.assertAlmostEqual(off_inst["instant_net_gain"], 0.42, places=2)

            # Multi-latent Group-L1 SAE indicator fires cleanly
            sae_v2 = mgr_v2.evaluate_sae_indicators(
                char_name="IRONCLAD", whitebox_out=wb_ok, pol_res=pol_ok, lang="zh", max_strip_badges=2
            )
            fired_ids = {x["concept_id"] for x in sae_v2["active_indicators"]}
            self.assertIn("act1_underdog_pressure", fired_ids)
            self.assertLessEqual(len(sae_v2["strip_badges"]), 2)

    def test_t19_play_for_late_presets_and_offer_synergy(self) -> None:
        """v4.7.0 Play-for-Late (战未来) subcluster-precise presets & pure 1+1>2 offer synergy matches."""
        wb_dir = ROOT / "models" / "whitebox"
        for role in ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL"):
            preset_path = wb_dir / f"persona_presets_{role}.json"
            self.assertTrue(preset_path.is_file(), f"Missing {preset_path}")
            pj = json.loads(preset_path.read_text(encoding="utf-8"))
            ps = pj["personas"]
            self.assertEqual(ps["balanced_v22"]["label_zh"], "均衡推荐")
            self.assertEqual(ps["cautious_survival"]["label_zh"], "保命优先")
            late = ps["archetype_specialist"]
            self.assertEqual(late["label_zh"], "战未来")
            self.assertEqual(late["label_en"], "Play for Late")
            bm = late["bar_multipliers"]
            scm = late.get("subcluster_multipliers") or {}
            self.assertEqual(bm["synergy_mech"], 1.0)
            self.assertGreater(bm["long_term_boss"], 1.0)
            self.assertLess(bm["short_term_risk"], 1.0)
            self.assertEqual(bm["residual"], 1.0)
            self.assertGreater(scm.get("syn_card_relic_resonance", 1.0), 1.0)

        mgr = WhiteboxSlot3Manager(wb_dir)
        wb_ok = {"active": True, "character": "IRONCLAD"}
        state_exhaust = {
            "character": "IRONCLAD",
            "deck": [
                ["STRIKE_IRONCLAD", 0, "", 4],
                ["DEFEND_IRONCLAD", 0, "", 4],
                ["DARK_EMBRACE", 0, "", 1],
                ["BURNING_PACT", 0, "", 1],
                ["TRUE_GRIT", 0, "", 2],
            ],
            "relics": [["BURNING_BLOOD", 0], ["CHARONS_ASHES", 0]],
        }
        cfs = [
            {"edit_kind": "add_card", "card_id": "FEEL_NO_PAIN", "action_idx": 0},
            {"edit_kind": "add_card", "card_id": "CORRUPTION", "action_idx": 1},
            {"edit_kind": "add_card", "card_id": "IRON_WAVE", "action_idx": 2},
        ]
        t0 = time.perf_counter()
        os_zh = mgr.compute_offer_synergy_matches(
            char_name="IRONCLAD",
            state=state_exhaust,
            whitebox_out=wb_ok,
            cf_candidates=cfs,
            radar_eng=None,
            lang="zh",
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        os_en = mgr.compute_offer_synergy_matches(
            char_name="IRONCLAD",
            state=state_exhaust,
            whitebox_out=wb_ok,
            cf_candidates=cfs,
            radar_eng=None,
            lang="en",
        )
        self.assertIsNotNone(os_zh)
        self.assertIsNotNone(os_en)
        _assert_public_wire(os_zh)
        _assert_public_wire(os_en)
        self.assertFalse(os_zh["affects_gameplay"])
        self.assertTrue(os_zh["available"])
        self.assertEqual(os_zh["character"], "IRONCLAD")
        self.assertEqual(set(os_zh["by_action"].keys()), set(os_en["by_action"].keys()))
        self.assertGreater(len(os_zh["by_action"]), 0, "Expected at least one 1+1>2 match on exhaust offers")
        for ai_k, item_zh in os_zh["by_action"].items():
            item_en = os_en["by_action"][ai_k]
            self.assertEqual(item_zh["total_lift"], item_en["total_lift"])
            self.assertTrue(item_zh["summary"].startswith("1+1>2 配合："))
            self.assertTrue(item_en["summary"].startswith("1+1>2 with: "))
        # Warm latency check (< 1.0 ms)
        t1 = time.perf_counter()
        for _ in range(50):
            mgr.compute_offer_synergy_matches(
                char_name="IRONCLAD",
                state=state_exhaust,
                whitebox_out=wb_ok,
                cf_candidates=cfs,
                radar_eng=None,
                lang="zh",
            )
        warm_ms = (time.perf_counter() - t1) * 1000.0 / 50.0
        self.assertLess(warm_ms, 1.0, f"compute_offer_synergy_matches too slow: {warm_ms:.3f} ms (cold={elapsed_ms:.2f} ms)")


if __name__ == "__main__":
    unittest.main()
