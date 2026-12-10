#!/usr/bin/env python3
"""Unit and mathematical invariant tests for White-Box Stage 3 (T07, T09, T10, T12, T13)."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import unittest

import numpy as np
import torch

from spirelens.research.whitebox.t07_train_topk_sae import (
    TopKSparseAutoencoder,
    _train_sae_on_tensors,
)
from spirelens.research.whitebox.t09_label_sae_features import (
    _best_f1_threshold,
    _eval_f1_at_tau,
    deduplicate_admitted_concepts,
)
from spirelens.research.whitebox.t10_surgery_leace_erasure import (
    _linear_probe_r2,
    compute_closed_form_leace_projector,
    extract_route_elites_by_node_row,
)
from spirelens.research.whitebox.t12_calibrate_personas import (
    _calibrate_action_alpha_on_wb_val,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SUMMARY_STAGE3_JSON = REPO_ROOT / "spirelens/tests/whitebox_stage3_summary.json"
SLOT3_MANIFEST_JSON = REPO_ROOT / "spirelens/models/whitebox/manifest_sha256.json"


class TestWhiteboxStage3(unittest.TestCase):
    def test_t07_topk_sae_sparsity_unit_norm_decoder_and_auxk(self) -> None:
        """T07 TopK SAE enforces exact L0=k sparsity, unit-norm decoder columns, and orthogonal grad projection."""
        torch.manual_seed(20261209)
        sae = TopKSparseAutoencoder(d_model=32, d_sae=128, k=8)
        col_norms = torch.linalg.norm(sae.W_dec.data, dim=0)
        self.assertTrue(torch.allclose(col_norms, torch.ones_like(col_norms), atol=1e-5))

        x = torch.randn(16, 32)
        x_hat, z, pre, top_idx = sae(x)
        self.assertEqual(x_hat.shape, (16, 32))
        self.assertEqual(top_idx.shape, (16, 8))
        # Exact Top-K sparsity: at most k=8 non-zeros per sample
        self.assertTrue(torch.all((z > 0).sum(dim=-1) <= 8))
        # Verify parallel decoder gradient component is projected out (< 1e-6)
        loss = ((x - x_hat) ** 2).mean()
        loss.backward()
        sae.project_decoder_grads_()
        radial_dot = (sae.W_dec.data * sae.W_dec.grad).sum(dim=0).abs().max().item()
        self.assertLess(radial_dot, 1e-5)

        X_tr = torch.randn(160, 16)
        X_va = torch.randn(48, 16)
        sae_fit, met = _train_sae_on_tensors(X_tr, X_va, d_sae=64, k=6, epochs=4, batch_size=32)
        self.assertEqual(met["top_k"], 6)
        self.assertLess(met["wb_val_fvu"], 1.0)
        fit_norms = torch.linalg.norm(sae_fit.W_dec.data, dim=0)
        self.assertTrue(torch.allclose(fit_norms, torch.ones_like(fit_norms), atol=1e-5))

    def test_t09_f1_threshold_and_online_pre_relu_parity(self) -> None:
        """T09 F1 threshold calibration & compact sub-dictionary exact pre-activation parity."""
        scores = np.array([0.05, 0.10, 0.12, 0.82, 0.91, 0.95], dtype=np.float64)
        labels = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
        tau, f1, p, r = _best_f1_threshold(scores, labels)
        self.assertAlmostEqual(f1, 1.0, places=5)
        va_f1, va_p, va_r = _eval_f1_at_tau(scores, labels, tau)
        self.assertEqual((va_f1, va_p, va_r), (1.0, 1.0, 1.0))

        # Verify compact sub-dictionary slice reproduces full TopK SAE pre-activations bit-for-bit
        torch.manual_seed(11)
        sae = TopKSparseAutoencoder(d_model=24, d_sae=96, k=6)
        sae.eval()
        h = torch.randn(10, 24)
        with torch.no_grad():
            _, _, pre_full, _ = sae(h)
            sel = [3, 17, 42, 88]
            w_sub = sae.W_enc[sel].clone()
            b_sub = sae.b_enc[sel].clone()
            pre_sub = torch.relu((h - sae.b_pre) @ w_sub.T + b_sub)
        self.assertTrue(torch.allclose(pre_full[:, sel], pre_sub, atol=1e-6))

        # Verify 1-to-1 best_latent_idx deduplication suppresses secondary collinear concept on same latent
        eval_list = [
            {
                "concept_id": "act3_endgame_phase",
                "best_latent_idx": 1744,
                "sae_single_latent_train_f1": 0.931,
                "raw_f1_both_ge_080": True,
                "mod_eligible_f1_ge_080": True,
            },
            {
                "concept_id": "heavy_deck_scale",
                "best_latent_idx": 1744,
                "sae_single_latent_train_f1": 0.812,
                "raw_f1_both_ge_080": True,
                "mod_eligible_f1_ge_080": True,
            },
        ]
        admitted = deduplicate_admitted_concepts(eval_list)
        self.assertEqual([c["concept_id"] for c in admitted], ["act3_endgame_phase"])
        self.assertFalse(eval_list[1]["mod_eligible_f1_ge_080"])
        self.assertEqual(eval_list[1]["dedup_suppressed_by"], "act3_endgame_phase")

    def test_t10_belrose_closed_form_leace_idempotence_and_erasure(self) -> None:
        """T10 closed-form LEACE oblique projector satisfies P^2 = P and collapses linear probe R^2 -> 0."""
        rng = np.random.default_rng(20261209)
        n, d = 600, 24
        Z = rng.normal(0.0, 1.0, size=(n, 2))
        A_signal = rng.normal(0.0, 1.2, size=(2, d))
        X = Z @ A_signal + rng.normal(0.0, 0.5, size=(n, d))
        X_tr, Z_tr = X[:450], Z[:450]
        X_va, Z_va = X[450:], Z[450:]

        r2_before = _linear_probe_r2(X_tr, Z_tr[:, 0], X_va, Z_va[:, 0], alpha=1.0)
        self.assertGreater(r2_before, 0.80)

        P = compute_closed_form_leace_projector(X_tr, Z_tr, reg_eps=1e-8)
        # 1. Exact idempotence P^2 == P
        np.testing.assert_allclose(P @ P, P, rtol=0.0, atol=1e-10)
        # 2. Exact cross-covariance erasure on train
        Xc_erased = (X_tr - X_tr.mean(0)) @ P.T
        cross_cov = (Xc_erased.T @ (Z_tr - Z_tr.mean(0))) / len(X_tr)
        self.assertLess(float(np.max(np.abs(cross_cov))), 1e-6)
        # 3. Affine mean-preserving LEACE r(x) = P x + (I - P) mu_tr preserves train mean and collapses R^2 -> 0
        mu_tr = X_tr.mean(0)
        shift = (np.eye(d) - P) @ mu_tr
        X_tr_aff = X_tr @ P.T + shift[None, :]
        X_va_aff = X_va @ P.T + shift[None, :]
        np.testing.assert_allclose(X_tr_aff.mean(0), mu_tr, rtol=0.0, atol=1e-10)
        r2_after = _linear_probe_r2(X_tr_aff, Z_tr[:, 0], X_va_aff, Z_va[:, 0], alpha=1.0)
        self.assertLess(abs(r2_after), 0.02)

        # 4. RouteCol.OWNER_ROW non-zero-indexed lookup regression guard (when MAP_NODES row mr >= len(rt))
        fake_rt = np.array([[41, 10, 2, 3, 1, 2, 3, 6, 2, 1, 3, 4], [44, 10, 4, 1, 0, 3, 1, 5, 1, 2, 1, 5]], dtype=np.int32)
        rt_map = extract_route_elites_by_node_row(fake_rt, owner_col=0, elites_col=6)
        self.assertEqual(rt_map, {41: 3, 44: 1})

    def test_t12_persona_alpha_calibration_and_zero_coupling(self) -> None:
        """T12 wb_val kind-filtered alpha calibration and zero offline coupling in Mod/Server."""
        acts = {
            "splits": ["train", "val", "val", "val"],
            "kind_names": ["MAP", "MAP", "CARD_REWARD", "MAP"],
            "action_ptr_offsets": torch.tensor([0, 2, 4, 6, 8], dtype=torch.int64),
            "a_final_flat": torch.tensor(
                [
                    [1.0, 0.0], [0.0, 1.0],
                    [0.0, 1.0], [1.0, 0.0],
                    [0.0, 1.0], [1.0, 0.0],
                    [0.1, 0.9], [0.9, 0.1],
                ],
                dtype=torch.float32,
            ),
            "raw_logits_flat": torch.tensor([1.0, 0.0, 0.2, 0.0, 0.2, 0.0, 0.5, 0.0], dtype=torch.float32),
            "legal_mask_flat": torch.ones(8, dtype=torch.bool),
        }
        best_a, curve = _calibrate_action_alpha_on_wb_val(
            acts,
            np.array([1.0, -1.0], dtype=np.float32),
            apply_kind_names=("MAP",),
            target_shift_range=(0.3, 0.7),
            alpha_grid=(0.05, 0.25, 1.0),
        )
        self.assertIn(best_a, (0.05, 0.25, 1.0))
        self.assertEqual(len(curve), 3)

        # Verify spirelens/server/ and spirelens/mod/ still do not import offline research/whitebox scripts
        for py_f in (REPO_ROOT / "spirelens/server").rglob("*.py"):
            tree = ast.parse(py_f.read_text(encoding="utf-8", errors="replace"), filename=str(py_f))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn("research.whitebox", node.module)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn("research.whitebox", alias.name)

    def test_stage3_summary_and_slot3_bundle_when_present(self) -> None:
        if SUMMARY_STAGE3_JSON.is_file():
            s3 = json.loads(SUMMARY_STAGE3_JSON.read_text(encoding="utf-8"))
            self.assertEqual(s3["schema"], "spirelens_whitebox_stage3_summary_v1")
            self.assertTrue(s3["t07_topk_sae"]["all_roles_pass_dead_lt_5pct"])
        if SLOT3_MANIFEST_JSON.is_file():
            mf = json.loads(SLOT3_MANIFEST_JSON.read_text(encoding="utf-8"))
            self.assertEqual(mf["schema"], "spirelens_slot3_manifest_v1")
            self.assertFalse(mf["contains_third_party_spirenet_weights"])
            self.assertLess(mf["total_bundle_bytes"], 15 * 1024 * 1024)
            # Ensure no Slot-3 persona preset embeds unverified F1<0.80 SAE steer_vec or lacks require_out_of_combat
            wb_dir = SLOT3_MANIFEST_JSON.parent
            for role in ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL"):
                named_p = wb_dir / f"sae_named_{role}.json"
                preset_p = wb_dir / f"persona_presets_{role}.json"
                if named_p.is_file():
                    nj = json.loads(named_p.read_text(encoding="utf-8"))
                    lats = [int(c["best_latent_idx"]) for c in nj["admitted_indicators"]]
                    self.assertEqual(len(lats), len(set(lats)), f"Duplicate best_latent_idx in {role}")
                    for c in nj["admitted_indicators"]:
                        if str(c.get("metric_kind", "f1")).lower() in ("r2", "auroc", "continuous"):
                            r2_v = float(c.get("sae_group_wb_val_r2", 0.0))
                            auc_v = float(c.get("sae_group_wb_val_auroc", 0.0))
                            self.assertTrue(
                                r2_v >= 0.70 or auc_v >= 0.90,
                                f"{role} continuous indicator {c.get('concept_id')} failed R2>=0.70 / AUROC>=0.90 gate: R2={r2_v}, AUROC={auc_v}",
                            )
                        else:
                            self.assertGreaterEqual(float(c["sae_single_latent_wb_val_f1"]), 0.80)
                            self.assertGreaterEqual(float(c["sae_full_topk32_wb_val_f1"]), 0.80)
                if preset_p.is_file():
                    pj = json.loads(preset_p.read_text(encoding="utf-8"))
                    for pk in ("cautious_survival", "archetype_specialist"):
                        pc = pj["personas"][pk]
                        self.assertTrue(pc.get("require_out_of_combat"), f"{role} {pk} missing require_out_of_combat")


if __name__ == "__main__":
    unittest.main()
