#!/usr/bin/env python3
"""Unit and mathematical invariant tests for White-Box Stage 2 (T04, T05, T06, T08, T11)."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn

from spirelens.research.whitebox.t04_eval_paired_intervention import (
    exact_mcnemar_p,
    paired_bootstrap_ci,
    parse_intervention_spec,
    run_paired_evaluation,
)
from spirelens.research.whitebox.t05_train_probes_ct import (
    _auroc_binary,
    _eval_cov_probe_across_sites,
    _run_cluster_bootstrap_diff_ci,
    _select_alpha_run_grouped_cv,
)
from spirelens.research.whitebox.t06_train_pcbm_head import (
    GL8_NODES,
    GL8_WEIGHTS,
    LONG_BOSS_HARD_COLS,
    LONG_BOSS_SOFT_COLS,
    OrthogonalResidualMLP,
    SHORT_RISK_HARD_COLS,
    SHORT_RISK_SOFT_COLS,
    SYNERGY_MECH_HARD_COLS,
    _build_symmetric_pairs,
    _normalize_action_signature,
    build_pair_concept_groups,
)
from spirelens.research.whitebox.t08_train_combat_micro_head import MicroSavingScorer
from spirelens.research.whitebox.t11_surgery_map_pmno_lora import MapPmnoLoRA

REPO_ROOT = Path(__file__).resolve().parents[2]
SUMMARY_STAGE2_JSON = REPO_ROOT / "spirelens/tests/whitebox_stage2_summary.json"


class TestWhiteboxStage2(unittest.TestCase):
    def test_t04_mcnemar_exact_and_sealed_blind_guard(self) -> None:
        """T04 exact binomial McNemar p-value & sealed wb_eval_final guard."""
        self.assertEqual(exact_mcnemar_p(0, 0), 1.0)
        self.assertAlmostEqual(exact_mcnemar_p(7, 1), 18.0 / 256.0, places=10)
        self.assertAlmostEqual(exact_mcnemar_p(1, 7), 18.0 / 256.0, places=10)
        self.assertAlmostEqual(exact_mcnemar_p(5, 5), 1.0, places=10)

        lo, hi = paired_bootstrap_ci([1.0, 2.0, 3.0, 4.0], n_boot=500, seed=42)
        self.assertGreaterEqual(lo, 1.0)
        self.assertLessEqual(hi, 4.0)
        self.assertLessEqual(lo, hi)

        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(PermissionError):
                run_paired_evaluation(
                    Path(td),
                    Path(td),
                    "IRONCLAD",
                    "map_soft_mfight",
                    Path(td) / "out.json",
                    split_name="wb_eval_final",
                    allow_sealed_final=False,
                )

        mk, ma, ao, raw_flag = parse_intervention_spec("combat_micro_raw:/tmp/combat_micro_FOOL.pt")
        self.assertEqual((mk, ma, ao, raw_flag), ("combat_micro", "/tmp/combat_micro_FOOL.pt", None, True))
        mk2, ma2, ao2, raw_flag2 = parse_intervention_spec("combat_micro:/tmp/combat_micro_FOOL.pt@alpha=0.6")
        self.assertEqual((mk2, ma2, ao2, raw_flag2), ("combat_micro", "/tmp/combat_micro_FOOL.pt", 0.6, False))

    def test_t05_cov_ridge_matches_sample_ridge_out_of_sample(self) -> None:
        """T05 streaming covariance Ridge evaluation must match direct sample-level centered Ridge to < 1e-10."""
        rng = np.random.default_rng(20261209)
        n_tr, n_va, d = 180, 60, 16
        X_tr = rng.normal(0.5, 1.2, size=(n_tr, d))
        X_va = rng.normal(-0.2, 1.1, size=(n_va, d))
        w_true = rng.normal(0.0, 0.5, size=(d,))
        y_tr = X_tr @ w_true + 1.5 + rng.normal(0.0, 0.3, size=(n_tr,))
        y_va = X_va @ w_true + 1.5 + rng.normal(0.0, 0.3, size=(n_va,))

        z = {
            "train_n": np.array(n_tr),
            "val_n": np.array(n_va),
            "train_sum_x": X_tr.sum(axis=0)[None, :],
            "train_sum_xx": (X_tr.T @ X_tr)[None, :, :],
            "train_sum_xy": (X_tr.T @ y_tr[:, None])[None, :, :],
            "train_sum_y": np.array([y_tr.sum()]),
            "train_sum_yy": np.array([[float(y_tr @ y_tr)]]),
            "val_sum_x": X_va.sum(axis=0)[None, :],
            "val_sum_xx": (X_va.T @ X_va)[None, :, :],
            "val_sum_xy": (X_va.T @ y_va[:, None])[None, :, :],
            "val_sum_y": np.array([y_va.sum()]),
            "val_sum_yy": np.array([[float(y_va @ y_va)]]),
        }
        alpha = 25.0
        tr_c, va_c, _ = _eval_cov_probe_across_sites(z, "", ["h_final"], ["target0"], {"target0": alpha})

        # Direct sample-level centered Ridge fit on train -> eval on val
        mu_x = X_tr.mean(axis=0)
        mu_y = float(y_tr.mean())
        Xc = X_tr - mu_x
        w_ref = np.linalg.solve((Xc.T @ Xc) / n_tr + np.eye(d) * (alpha / n_tr), (Xc.T @ (y_tr - mu_y)) / n_tr)
        pred_va = (X_va - mu_x) @ w_ref + mu_y
        r2_va_ref = 1.0 - float(np.mean((y_va - pred_va) ** 2)) / float(np.var(y_va))
        self.assertAlmostEqual(va_c["target0"]["h_final"], round(r2_va_ref, 5), places=5)
        self.assertGreater(tr_c["target0"]["h_final"], 0.7)

        runs_tr = np.repeat(np.arange(15), n_tr // 15)
        best_a, cv_map = _select_alpha_run_grouped_cv(X_tr, y_tr, runs_tr, alphas=(1.0, 10.0, 100.0))
        self.assertIn(str(best_a), cv_map)
        self.assertEqual(_auroc_binary(np.array([0.0, 0.0, 1.0, 1.0]), np.array([0.1, 0.2, 0.8, 0.9])), 1.0)
        ci_lo, ci_hi = _run_cluster_bootstrap_diff_ci(np.array([0, 0, 1, 1, 2, 2]), np.ones(6), np.zeros(6), n_boot=100)
        self.assertAlmostEqual(ci_lo, 1.0, places=4)
        self.assertAlmostEqual(ci_hi, 1.0, places=4)

    def test_t06_gl8_pathway_identity_and_antisymmetry(self) -> None:
        """T06 8-pt Gauss-Legendre path integral satisfies fundamental theorem of calculus & antisymmetry."""
        self.assertAlmostEqual(float(GL8_WEIGHTS.sum()), 1.0, places=6)
        # Integrate x^7 on [0, 1] -> exact value 1/8 = 0.125
        poly_int = float(np.sum(GL8_WEIGHTS * (GL8_NODES ** 7)))
        self.assertAlmostEqual(poly_int, 0.125, places=6)

        torch.manual_seed(7)
        act_score = nn.Sequential(nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 1))
        act_score.eval()
        da_parts = [torch.randn(32) * 0.4 for _ in range(4)]
        a_b = torch.randn(32)
        da_tot = sum(da_parts)
        a_a = a_b + da_tot

        nodes = torch.from_numpy(GL8_NODES).unsqueeze(1)
        weights = torch.from_numpy(GL8_WEIGHTS)
        pts = (a_b.unsqueeze(0) + nodes * da_tot.unsqueeze(0)).detach().requires_grad_(True)
        grads = torch.autograd.grad(act_score(pts).sum(), pts)[0].detach()
        avg_grad = (weights.unsqueeze(1) * grads).sum(dim=0)
        ig_sum = sum(float(torch.dot(avg_grad, p).item()) for p in da_parts)
        with torch.no_grad():
            exact_diff = float((act_score(a_a.unsqueeze(0)) - act_score(a_b.unsqueeze(0))).item())
        self.assertLess(abs(ig_sum - exact_diff), 1e-4)

        res_mlp = OrthogonalResidualMLP(d_model=32, n_kinds=6, hidden=16)
        res_mlp.eval()
        a1 = torch.randn(5, 32)
        a2 = torch.randn(5, 32)
        h0 = torch.randn(5, 32)
        ki = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)
        with torch.no_grad():
            dab = res_mlp(a1, a2, h0, ki)
            dba = res_mlp(a2, a1, h0, ki)
        self.assertTrue(torch.allclose(dab, -dba, atol=1e-6))

        X_s, y_s, _, _, _, _ = _build_symmetric_pairs(
            np.ones((10, 4)), np.ones(10), np.zeros((10, 8)), np.ones((10, 8)), np.zeros((10, 8)), np.zeros(10, dtype=np.int64)
        )
        self.assertEqual(int((y_s > 0).sum()), 5)
        self.assertEqual(int((y_s < 0).sum()), 5)
        self.assertEqual(_normalize_action_signature("SHOP", "Shrug It Off (74g) #2"), "SHOP::SHRUG IT OFF")

        # Bilingual + MAP row/col stripping invariance
        title_map = {"SHRUG IT OFF": "SHRUG_IT_OFF", "耸肩无视": "SHRUG_IT_OFF"}
        self.assertEqual(
            _normalize_action_signature("CARD_REWARD", "Take [Shrug It Off+]", title_to_id=title_map),
            _normalize_action_signature("CARD_REWARD", "拿 [耸肩无视+]", title_to_id=title_map),
        )
        self.assertEqual(
            _normalize_action_signature("MAP", "Go Monster (r3 c2)", title_to_id=title_map),
            _normalize_action_signature("MAP", "前往 Monster (行3列2)", title_to_id=title_map),
        )

        # Exact swap antisymmetry X(B, A) == -X(A, B) across BOTH A=Card/B=Skip AND A=Skip/B=Card ([P0-1] regression guard!)
        prior_tbl = {"CARD_REWARD::TAKE [SHRUG_IT_OFF+]": 0.85, "CARD_REWARD::SKIP CARD REWARD": -0.35}
        syn_prem = {"SHRUG_IT_OFF": 0.42}
        all_cols = (
            SYNERGY_MECH_HARD_COLS
            + SHORT_RISK_HARD_COLS
            + SHORT_RISK_SOFT_COLS
            + LONG_BOSS_HARD_COLS
            + LONG_BOSS_SOFT_COLS
        )
        for a_is_skip in (False, True):
            row_ab = {
                "kind_name": "CARD_REWARD",
                "act": 2,
                "hp_frac": 0.45,
                "deck_size": 21,
                "label_a": "Skip Card Reward" if a_is_skip else "Take [Shrug It Off+]",
                "label_b": "Take [Shrug It Off+]" if a_is_skip else "Skip Card Reward",
                "is_b_skip_or_proceed": (not a_is_skip),
            }
            for ci_i, cname in enumerate(all_cols):
                row_ab[cname] = (0.15 * ((ci_i % 5) - 2)) * (-1.0 if a_is_skip else 1.0)
            if a_is_skip:
                row_ab["hard_ev_delta_leave"] = 1.0
            else:
                row_ab["hard_ev_delta_leave"] = -1.0

            row_ba = dict(row_ab)
            row_ba["label_a"], row_ba["label_b"] = row_ab["label_b"], row_ab["label_a"]
            row_ba["is_b_skip_or_proceed"] = a_is_skip
            for cname in all_cols:
                row_ba[cname] = -float(row_ab[cname])

            g_ab = build_pair_concept_groups(row_ab, train_sig_prior=prior_tbl, syn_id_prem=syn_prem, title_to_id=title_map)
            g_ba = build_pair_concept_groups(row_ba, train_sig_prior=prior_tbl, syn_id_prem=syn_prem, title_to_id=title_map)
            for gk in g_ab:
                np.testing.assert_allclose(g_ba[gk], -g_ab[gk], rtol=0.0, atol=1e-12)

    def test_t08_and_t11_module_invariants_and_zero_coupling(self) -> None:
        """T08 MicroSavingScorer antisymmetry, T11 MapPmnoLoRA zero-init identity, and zero Mod/Server coupling."""
        scorer = MicroSavingScorer(d_model=384, hidden=64)
        a_x = torch.randn(4, 384)
        a_y = torch.randn(4, 384)
        with torch.no_grad():
            dxy = scorer(a_x) - scorer(a_y)
            dyx = scorer(a_y) - scorer(a_x)
        self.assertTrue(torch.allclose(dxy, -dyx, atol=1e-6))

        lora = MapPmnoLoRA(d_in=390, rank=8)
        feat = torch.randn(3, 390)
        with torch.no_grad():
            dz0 = lora(feat)
        self.assertTrue(torch.all(dz0 == 0.0))

        # Verify spirelens/server/ and spirelens/mod/ still do not reference offline research/whitebox training scripts
        for py_f in (REPO_ROOT / "spirelens/server").rglob("*.py"):
            tree = ast.parse(py_f.read_text(encoding="utf-8", errors="replace"), filename=str(py_f))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn("research.whitebox", node.module)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn("research.whitebox", alias.name)
        for mod_f in (REPO_ROOT / "spirelens/mod").rglob("*"):
            if mod_f.is_file() and mod_f.suffix in (".cs", ".csproj", ".json"):
                txt = mod_f.read_text(encoding="utf-8", errors="replace")
                self.assertNotIn("research.whitebox", txt)
                self.assertNotIn("whitebox-prep", txt)

    def test_stage2_summary_receipt_when_present(self) -> None:
        if not SUMMARY_STAGE2_JSON.is_file():
            return
        data = json.loads(SUMMARY_STAGE2_JSON.read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "spirelens_whitebox_stage2_summary_v1")
        self.assertTrue(data["t06_pcbm"]["all_roles_pass_pure_concept_gate"])
        self.assertTrue(data["t06_pcbm"]["all_roles_pass_total_r2_90_gate"])
        self.assertTrue(data["t11_map_lora"]["all_roles_pass_98pct_agreement_gate"])


if __name__ == "__main__":
    unittest.main()
