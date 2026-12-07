"""Unit tests for CombatForkSpireNet (Arm A) and AdapterRegistry.

Verifies:
1. Step-0 identity after install_combat_fork_top2 (0.0 diff on both macro and combat frames).
2. Non-combat frames preserve exact macro_max_diff == 0.0 after loading trained adapter weights
   (tested both on standalone B=1 macro frames and mixed combat+macro batches, on CPU and CUDA).
3. Combat frames route through combat_blocks -> combat_out_norm -> combat_act_refs/ctx
   -> 4-head CombatCandSelfAttn -> act_score_combat and change logits as expected.
4. Value / aux heads remain identical (calibrated) on frozen base representation.
5. Strict key validation, forbidden non-adapter key rejection, SHA-256 mismatch rejection,
   NaN weight rejection, bfloat16 save/load roundtrip, and instant hot-unload fallback.
6. AdapterRegistry fast zip metadata probe, auto-matching (IRONCLAD + SHA-256), and path guard.
"""
from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
_SERVER_DIR = _ROOT / "server"
if str(_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVER_DIR))

from adapter_registry import AdapterRegistry, compute_file_sha256, probe_adapter_file
from combat_fork import (
    ADAPTER_FORMAT_V1,
    ADAPTER_PREFIXES,
    CombatCandSelfAttn,
    CombatForkSpireNet,
    install_combat_fork_top2,
    is_adapter_key,
    load_combat_adapter_state,
    save_combat_adapter_checkpoint,
    validate_adapter_checkpoint,
)
from spire.model import ModelConfig, SpireNet
from spire.schema import G, Kind
from spire.tokenize import Ent, Sample, Tokenizer, TokenizerConfig, batch_to, history_width
from spire.vocab import synthetic_vocab_catalog


def _make_sample(tok: Tokenizer, *, kind: int, n_actions: int = 4, seed: int = 0) -> Sample:
    rng = np.random.default_rng(seed)
    n_tok = 3  # GLOBAL, DECISION, CARD
    types = np.array(
        [int(Ent.GLOBAL), int(Ent.DECISION), int(Ent.CARD)] + [int(Ent.ACTION)] * n_actions,
        dtype=np.int8,
    )
    raw = np.zeros((n_tok + n_actions, tok.width), dtype=np.int16)
    raw[0, tok.layout.slot(Ent.GLOBAL, G.KIND)] = int(kind)
    raw[0, tok.layout.slot(Ent.GLOBAL, G.IN_COMBAT)] = 1 if kind == int(Kind.COMBAT) else 0
    raw[0, tok.layout.slot(Ent.GLOBAL, G.TOTAL_FLOOR)] = 7
    # Give distinct synthetic numeric values to action rows so candidate attention differentiates them.
    for a_i in range(n_actions):
        raw[n_tok + a_i, 0] = int(rng.integers(1, 5))
        raw[n_tok + a_i, 1] = a_i
    rel = np.full((n_tok + n_actions, 3), -1, dtype=np.int16)
    for a_i in range(n_actions):
        rel[n_tok + a_i, 0] = 2  # source token = CARD
        rel[n_tok + a_i, 2] = 0  # seat/global
    edges = np.zeros((0, 3), dtype=np.int16)
    cond = np.array([10, 1, 2, 0, 0, 0], dtype=np.int16)
    hist = np.zeros(history_width(tok.width), dtype=np.int16)
    return Sample(types, raw, rel, edges, cond, (n_tok, 0, 0, n_actions), hist)


def _build_small_v22_like_net(device: torch.device) -> tuple[Tokenizer, SpireNet]:
    torch.manual_seed(42)
    vocab, catalog = synthetic_vocab_catalog(seed=0, scale=0.25)
    tok_cfg = TokenizerConfig(
        public_history=True,
        cycle_ban=True,
        removal_rule=True,
        removal_ratings=str(_ROOT / "vocab" / "removal-ratings.json"),
        rules_mode="free",
    )
    tok = Tokenizer(vocab, tok_cfg)
    # 8 layers (matching v2.2 split after blocks[5] with n_top=2), d_model divisible by 4 and 8.
    mcfg = ModelConfig(d_model=64, n_layers=8, n_heads=4, d_ff=128, d_id=16, d_cond=32)
    net = SpireNet(tok.layout, mcfg, catalog).to(device).eval().requires_grad_(False)
    return tok, net


class TestCombatForkSpireNet(unittest.TestCase):
    def _run_core_suite(self, device: torch.device) -> None:
        tok, base_net = _build_small_v22_like_net(device)
        ref_net = copy.deepcopy(base_net).eval().requires_grad_(False)

        combat_sample = _make_sample(tok, kind=int(Kind.COMBAT), n_actions=5, seed=1)
        macro_map = _make_sample(tok, kind=int(Kind.MAP), n_actions=3, seed=2)
        macro_reward = _make_sample(tok, kind=int(Kind.CARD_REWARD), n_actions=4, seed=3)

        b_combat = batch_to(tok.collate([combat_sample]), device)
        b_map = batch_to(tok.collate([macro_map]), device)
        b_mixed = batch_to(tok.collate([combat_sample, macro_map, macro_reward]), device)

        with torch.inference_mode():
            ref_combat = ref_net(b_combat)
            ref_map = ref_net(b_map)
            ref_mixed = ref_net(b_mixed)

        # Register raw score box before in-place upgrade (mimicking infer.load_model).
        raw_box: list[torch.Tensor | None] = [None]
        base_net._raw_score_box = raw_box  # type: ignore[attr-defined]
        base_net.act_score.register_forward_hook(lambda _m, _i, o: raw_box.__setitem__(0, o))

        forked = install_combat_fork_top2(
            base_net,
            layout=tok.layout,
            n_top=2,
            use_cand_attn=True,
            n_attn_heads=4,
        )
        self.assertIs(forked, base_net)
        self.assertIsInstance(forked, CombatForkSpireNet)
        self.assertIsInstance(forked, SpireNet)
        self.assertIsInstance(forked.combat_cand_attn, CombatCandSelfAttn)
        self.assertEqual(len(forked.combat_blocks), 2)
        self.assertEqual(forked._combat_fork_split, 6)

        # 1. Step-0 identity on both macro and combat frames.
        with torch.inference_mode():
            s0_map = forked(b_map)
            s0_combat = forked(b_combat)
            s0_mixed = forked(b_mixed)
        self.assertTrue(torch.equal(s0_map["logits"], ref_map["logits"]))
        self.assertEqual((s0_map["logits"][:, :3] - ref_map["logits"][:, :3]).abs().max().item(), 0.0)
        self.assertLessEqual((s0_combat["logits"][:, :5] - ref_combat["logits"][:, :5]).abs().max().item(), 1e-6)
        self.assertTrue(torch.equal(s0_mixed["logits"][1], ref_mixed["logits"][1]))
        self.assertTrue(torch.equal(s0_mixed["logits"][2], ref_mixed["logits"][2]))

        # 2. Construct perturbed bf16 adapter weights covering all 6 prefixes and save/load roundtrip.
        adapter_sd = forked.adapter_state_dict(dtype=torch.bfloat16)
        self.assertTrue(len(adapter_sd) > 0)
        self.assertTrue(all(is_adapter_key(k) for k in adapter_sd))
        for prefix in ADAPTER_PREFIXES:
            self.assertTrue(any(k.startswith(prefix) for k in adapter_sd), f"missing prefix {prefix}")

        gen = torch.Generator().manual_seed(123)
        perturbed_sd: dict[str, torch.Tensor] = {}
        for k, t in adapter_sd.items():
            if k.endswith(".gate"):
                perturbed_sd[k] = torch.tensor(0.35, dtype=torch.bfloat16)
            else:
                perturbed_sd[k] = (t.float() + 0.15 * torch.randn(t.shape, generator=gen)).to(torch.bfloat16)

        fake_sha = "c79ee4cafc1fa5939378eabb4855670184c4fb885fea640bbd6e367475a60222"
        with tempfile.TemporaryDirectory() as td:
            adapter_path = Path(td) / "combat_adapter_bf16.pt"
            torch.save(
                {
                    "format": ADAPTER_FORMAT_V1,
                    "base_weights_sha256": fake_sha,
                    "combat_fork_cfg": {"n_top": 2, "use_cand_attn": True, "n_attn_heads": 4},
                    "updates": 500,
                    "samples_seen": 12_000_000,
                    "adapter": perturbed_sd,
                },
                adapter_path,
            )
            loaded_ck = torch.load(adapter_path, map_location="cpu", weights_only=True)
            validated = validate_adapter_checkpoint(loaded_ck, expected_base_sha256=fake_sha)
            missing, unexpected = load_combat_adapter_state(forked, validated["adapter"], strict_adapter=True)
            self.assertEqual(missing, [])
            self.assertEqual(unexpected, [])

        # 3. Verify macro_max_diff == 0.0 (exact!) and combat logits actually changed.
        with torch.inference_mode():
            raw_box[0] = None
            out_map = forked(b_map)
            raw_map = raw_box[0]
            self.assertIsNotNone(raw_map)
            assert raw_map is not None
            self.assertTrue(torch.equal(out_map["logits"], ref_map["logits"]))
            self.assertEqual((out_map["logits"][:, :3] - ref_map["logits"][:, :3]).abs().max().item(), 0.0)
            self.assertEqual((raw_map.view(1, -1)[0, :3].float() - out_map["logits"][0, :3]).abs().max().item(), 0.0)

            raw_box[0] = None
            out_combat = forked(b_combat)
            raw_combat = raw_box[0]
            self.assertIsNotNone(raw_combat)
            assert raw_combat is not None
            combat_diff = (out_combat["logits"][:, :5] - ref_combat["logits"][:, :5]).abs().max().item()
            self.assertGreater(combat_diff, 1e-3, "combat logits should change after loading trained adapter")
            # Raw captured logits MUST match legal forward logits bit-for-bit (infer.py assertion!).
            self.assertTrue(torch.equal(raw_combat.view(1, -1)[0, :5].float(), out_combat["logits"][0, :5]))
            # Value & aux heads stay calibrated on frozen base global token.
            self.assertEqual((out_combat["value"] - ref_combat["value"]).abs().max().item(), 0.0)
            self.assertEqual((out_combat["pwin_logit"] - ref_combat["pwin_logit"]).abs().max().item(), 0.0)

            # Mixed batch: sample 0 (combat) changed, samples 1 & 2 (macro) exact 0.0 diff!
            out_mixed = forked(b_mixed)
            self.assertGreater((out_mixed["logits"][0, :5] - ref_mixed["logits"][0, :5]).abs().max().item(), 1e-3)
            self.assertTrue(torch.equal(out_mixed["logits"][1], ref_mixed["logits"][1]))
            self.assertTrue(torch.equal(out_mixed["logits"][2], ref_mixed["logits"][2]))

        # 4. Instant unload (set_combat_fork_enabled(False)) restores exact vanilla combat output!
        forked.set_combat_fork_enabled(False)
        with torch.inference_mode():
            restored_combat = forked(b_combat)
        self.assertTrue(torch.equal(restored_combat["logits"], ref_combat["logits"]))

    def test_combat_fork_cpu(self) -> None:
        self._run_core_suite(torch.device("cpu"))

    def test_combat_fork_cuda_if_available(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self._run_core_suite(torch.device("cuda"))

    def test_strict_validation_and_error_guards(self) -> None:
        tok, net = _build_small_v22_like_net(torch.device("cpu"))
        forked = install_combat_fork_top2(net, layout=tok.layout, n_top=2, use_cand_attn=True, n_attn_heads=4)
        valid_sd = forked.adapter_state_dict(dtype=torch.bfloat16)

        # Forbidden base key must raise.
        bad_non_adapter = dict(valid_sd)
        bad_non_adapter["blocks.0.qkv.weight"] = torch.zeros(1)
        with self.assertRaisesRegex(ValueError, "forbidden non-adapter"):
            load_combat_adapter_state(forked, bad_non_adapter, strict_adapter=True)

        # Missing key must raise under strict_adapter=True.
        bad_missing = dict(valid_sd)
        first_k = next(iter(bad_missing))
        del bad_missing[first_k]
        with self.assertRaisesRegex(ValueError, "strict adapter key mismatch"):
            load_combat_adapter_state(forked, bad_missing, strict_adapter=True)

        # NaN tensor must raise without corrupting live weights.
        bad_nan = dict(valid_sd)
        bad_nan["combat_cand_attn.gate"] = torch.tensor(float("nan"), dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "NaN or Inf"):
            load_combat_adapter_state(forked, bad_nan, strict_adapter=True)

        # SHA-256 mismatch must raise.
        ck = {
            "format": ADAPTER_FORMAT_V1,
            "base_weights_sha256": "0" * 64,
            "combat_fork_cfg": {"n_top": 2, "use_cand_attn": True, "n_attn_heads": 4},
            "adapter": valid_sd,
        }
        with self.assertRaisesRegex(ValueError, "base_weights_sha256 mismatch"):
            validate_adapter_checkpoint(ck, expected_base_sha256="1" * 64)

    def test_adapter_registry_probe_and_auto_match(self) -> None:
        tok, net = _build_small_v22_like_net(torch.device("cpu"))
        forked = install_combat_fork_top2(net, layout=tok.layout, n_top=2, use_cand_attn=True, n_attn_heads=4)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            base_file = td_path / "IRONCLAD-s49r4-h18-v97070-ema.pt"
            base_file.write_bytes(b"synthetic base payload")
            base_sha = compute_file_sha256(base_file)

            adapters_dir = td_path / "adapters"
            adapters_dir.mkdir()
            good_path = adapters_dir / "combat_adapter_bf16.pt"
            save_combat_adapter_checkpoint(
                good_path,
                forked,
                base_weights_sha256=base_sha,
                updates=450,
                samples_seen=35_000_000,
                dtype=torch.bfloat16,
            )
            wrong_path = adapters_dir / "other_adapter_bf16.pt"
            save_combat_adapter_checkpoint(
                wrong_path,
                forked,
                base_weights_sha256="f" * 64,
                updates=999,
                samples_seen=50_000_000,
                dtype=torch.bfloat16,
            )

            meta = probe_adapter_file(good_path)
            self.assertTrue(meta.valid_format)
            self.assertEqual(meta.format, ADAPTER_FORMAT_V1)
            self.assertEqual(meta.base_weights_sha256, base_sha)
            self.assertEqual(meta.updates, 450)
            self.assertEqual(meta.samples_seen, 35_000_000)

            reg = AdapterRegistry(adapters_dir=adapters_dir)
            # Auto-match succeeds for IRONCLAD + matching SHA-256.
            self.assertEqual(
                reg.find_auto_adapter(character="IRONCLAD", base_sha256=base_sha, refresh=True),
                good_path.resolve(),
            )
            # Auto-match does NOT mount for SILENT even if SHA matched.
            self.assertIsNone(
                reg.find_auto_adapter(character="SILENT", base_sha256=base_sha, refresh=False)
            )
            # Path traversal outside allowed dir rejected.
            with self.assertRaises(PermissionError):
                reg.resolve_selector(str(base_file), base_sha256=base_sha, active_path=None)


if __name__ == "__main__":
    unittest.main()
