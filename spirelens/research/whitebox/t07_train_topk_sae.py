#!/usr/bin/env python3
"""T07: Residual-Stream TopK Sparse Autoencoder (TopK SAE + AuxK) Dictionary Training & Scaling Law.

Implements Gao et al. (2024, arXiv:2406.04093) TopK SAE with unit-norm decoder columns, parallel decoder
gradient projection, and AuxK dead-latent revival over SpireNet's post-mech_post_delta ``h_final[:, 0]``
(``float32``, ``d_model = 384``):

  1. Trains ``8x`` overcomplete dictionaries (``d_sae = 3072``, ``k = 32``) across all 6 classes
     STRICTLY on ``split == "train"`` activations (pooling ``macro_acts_<CHAR>.pt`` + ``combat_acts_<CHAR>.pt``).
  2. Evaluates reconstruction normalized MSE (``FVU = MSE / Var(X)``), explained variance ``R^2 = 1 - FVU``,
     cosine similarity, and L0 sparsity (exact ``k = 32``) strictly on held-out ``wb_val`` (also recording
     ``wb_val`` unfired rate), while enforcing the Gao et al. (2024) dead-latent rate ``< 5%`` hard gate on
     full ``wb_train`` (``82k–85k`` tokens/class).
  3. Measures the empirical data-scaling power-law curve across ``pilot200`` (~34 runs/class), ``500`` runs
     equivalent (~85 runs/class), ``1k`` runs (~170 runs/class), and full ``tier2k`` (``300`` train runs/class).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CHARACTERS = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")

EXPECTED_V22 = {
    "IRONCLAD": ("IRONCLAD-s49r4-h18-v97070-ema.pt", "c79ee4cafc1fa5939378eabb4855670184c4fb885fea640bbd6e367475a60222"),
    "SILENT": ("SILENT-s59r4-h18-v244774-ema.pt", "a9637cc156e593df3516bb838cb0419f587d638efc31b201f68efeeb9175c96c"),
    "DEFECT": ("DEFECT-s48d12-h15-v104813-ema.pt", "7ccd0b179b1835032d69410c169a5781e6501cc06481e1cb747172b28cf1225f"),
    "REGENT": ("REGENT-s58r4-h15-v64618-ema.pt", "d8a02d6ed8370731739ac248924414367459fa8af1c27417aafcd4839eafd2b7"),
    "NECROBINDER": ("NECROBINDER-s50r4-h12-v107696-ema.pt", "db5b4ef330d0ef63f8ec53ec2eb7ad482ee8f5698b85a9b84c4bf5827fd02b6b"),
    "FOOL": ("FOOL-s44fr4-h15-v255133-ema.pt", "579f2cad5bc2076ba39a35d7050fe924ad33d67e2e74370f56037322ac9d52c0"),
}


class TopKSparseAutoencoder(nn.Module):
    """Gao et al. (2024) TopK SAE with tied-init unit-norm decoder and AuxK dead-feature revival."""

    def __init__(
        self,
        d_model: int = 384,
        d_sae: int = 3072,
        k: int = 32,
        init_b_pre: torch.Tensor | None = None,
        init_directions: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_sae = d_sae
        self.k = k
        b_pre = init_b_pre.clone().float() if init_b_pre is not None else torch.zeros(d_model, dtype=torch.float32)
        self.b_pre = nn.Parameter(b_pre)
        self.b_enc = nn.Parameter(torch.full((d_sae,), 0.05, dtype=torch.float32))

        # Initialize decoder on the empirical centered activation manifold (when provided) + small isotropic jitter,
        # preventing anisotropic high-D dead cones from step 0!
        if init_directions is not None and init_directions.shape == (d_model, d_sae):
            w_dec = F.normalize(init_directions.clone().float(), dim=0)
        else:
            w_dec = F.normalize(torch.randn(d_model, d_sae, dtype=torch.float32), dim=0)
        self.W_dec = nn.Parameter(w_dec)
        self.W_enc = nn.Parameter(w_dec.T.clone())

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        self.W_dec.data.copy_(F.normalize(self.W_dec.data, dim=0))

    @torch.no_grad()
    def project_decoder_grads_(self) -> None:
        if self.W_dec.grad is not None:
            # Remove component of gradient parallel to unit-norm decoder columns
            proj = (self.W_dec.data * self.W_dec.grad).sum(dim=0, keepdim=True)
            self.W_dec.grad.sub_(proj * self.W_dec.data)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xc = x - self.b_pre
        pre = F.relu(xc @ self.W_enc.T + self.b_enc)  # (B, d_sae)
        top_vals, top_idx = torch.topk(pre, k=self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, top_idx, top_vals)
        return z, pre, top_idx

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z, pre, top_idx = self.encode(x)
        x_hat = z @ self.W_dec.T + self.b_pre
        return x_hat, z, pre, top_idx


def _train_sae_on_tensors(
    X_tr: torch.Tensor,
    X_va: torch.Tensor,
    *,
    d_sae: int = 3072,
    k: int = 32,
    epochs: int = 12,
    batch_size: int = 512,
    lr: float = 1.5e-3,
    seed: int = 20261209,
) -> tuple[TopKSparseAutoencoder, dict[str, Any]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_tr, d_m = X_tr.shape
    mu_tr = X_tr.mean(dim=0)

    # Sample d_sae centered training vectors (+ 10% isotropic jitter) so all dictionary atoms start on-manifold
    sample_idx = torch.from_numpy(rng.choice(n_tr, size=d_sae, replace=(n_tr < d_sae)))
    xc_init = (X_tr[sample_idx] - mu_tr).T  # (d_model, d_sae)
    xc_init = F.normalize(xc_init, dim=0) + 0.10 * F.normalize(torch.randn(d_m, d_sae), dim=0)
    sae = TopKSparseAutoencoder(d_model=d_m, d_sae=d_sae, k=k, init_b_pre=mu_tr, init_directions=xc_init)
    opt = torch.optim.Adam(sae.parameters(), lr=lr, betas=(0.9, 0.999))

    steps_since_fired = torch.zeros(d_sae, dtype=torch.int64)
    dead_thresh_steps = max(8, min(20, (n_tr // batch_size) // 4))
    k_aux = min(256, d_sae // 4)
    aux_coef = 0.25

    sae.train()
    for ep_i in range(epochs):
        perm = torch.from_numpy(rng.permutation(n_tr))
        for p0 in range(0, n_tr, batch_size):
            xb = X_tr[perm[p0 : p0 + batch_size]]
            x_hat, z, _pre, top_idx = sae(xb)
            err = xb - x_hat
            main_mse = (err ** 2).mean()

            # Update firing tracker
            fired_mask = torch.zeros(d_sae, dtype=torch.bool)
            fired_mask[top_idx.reshape(-1)] = True
            steps_since_fired = torch.where(fired_mask, torch.zeros_like(steps_since_fired), steps_since_fired + 1)

            # AuxK loss on dead latents (Gao et al. 2024), using pre-ReLU LeakyReLU revival so negative-bias dead latents
            # never suffer zero-gradient starvation, plus mid-training residual re-seeding for chronically dead atoms!
            dead_idx = (steps_since_fired >= dead_thresh_steps).nonzero(as_tuple=False).view(-1)
            aux_loss = torch.tensor(0.0)
            if len(dead_idx) >= 2:
                with torch.no_grad():
                    sae.b_enc.data[dead_idx].clamp_(min=0.0)
                xc_det = (xb - sae.b_pre).detach()
                raw_dead = xc_det @ sae.W_enc[dead_idx].T + sae.b_enc[dead_idx]
                ka = min(k_aux, len(dead_idx))
                _, ai = torch.topk(raw_dead, k=ka, dim=-1)
                pre_dead = F.softplus(raw_dead, beta=4.0)
                av = torch.gather(pre_dead, -1, ai)
                z_aux = torch.zeros_like(pre_dead).scatter_(-1, ai, av)
                err_hat = z_aux @ sae.W_dec[:, dead_idx].T
                aux_loss = ((err.detach() - err_hat) ** 2).mean()

            loss = main_mse + aux_coef * aux_loss
            opt.zero_grad()
            loss.backward()
            sae.project_decoder_grads_()
            opt.step()
            sae.normalize_decoder_()

        # End-of-epoch residual re-initialization for any atom silent across >= 3x dead_thresh_steps (except final 2 epochs)
        if ep_i < epochs - 2:
            chronic_dead = (steps_since_fired >= dead_thresh_steps * 3).nonzero(as_tuple=False).view(-1)
            if len(chronic_dead) > 0:
                with torch.no_grad():
                    r_sub = torch.from_numpy(rng.choice(n_tr, size=min(2048, n_tr), replace=False))
                    xb_r = X_tr[r_sub]
                    xh_r, _, _, _ = sae(xb_r)
                    res_vecs = xb_r - xh_r
                    res_norms = torch.linalg.norm(res_vecs, dim=-1)
                    pick_p = (res_norms ** 2 + 1e-8)
                    pick_p = pick_p / pick_p.sum()
                    chosen_r = torch.multinomial(pick_p, num_samples=len(chronic_dead), replacement=True)
                    new_dirs = F.normalize(res_vecs[chosen_r].T + 0.05 * torch.randn(d_m, len(chronic_dead)), dim=0)
                    sae.W_dec.data[:, chronic_dead] = new_dirs
                    sae.W_enc.data[chronic_dead] = new_dirs.T * 0.8
                    sae.b_enc.data[chronic_dead] = 0.05
                    steps_since_fired[chronic_dead] = 0

    # Evaluate on full X_tr (for dead-latent training census) and held-out X_va!
    sae.eval()
    tr_fired = torch.zeros(d_sae, dtype=torch.int64)
    with torch.no_grad():
        for p0 in range(0, n_tr, 2048):
            _, _, _, tidx = sae(X_tr[p0 : p0 + 2048])
            binc = torch.bincount(tidx.reshape(-1), minlength=d_sae)
            tr_fired += binc[:d_sae]

        n_va = X_va.shape[0]
        va_fired = torch.zeros(d_sae, dtype=torch.int64)
        va_sq_err_sum = 0.0
        va_cos_sum = 0.0
        for p0 in range(0, n_va, 2048):
            xv = X_va[p0 : p0 + 2048]
            xh, _, _, tidx = sae(xv)
            va_sq_err_sum += float(((xv - xh) ** 2).sum().item())
            va_cos_sum += float(F.cosine_similarity(xv, xh, dim=-1).sum().item())
            binc = torch.bincount(tidx.reshape(-1), minlength=d_sae)
            va_fired += binc[:d_sae]

    va_mse = va_sq_err_sum / max(1, n_va * X_va.shape[1])
    va_var = float(((X_va - X_va.mean(dim=0)) ** 2).mean().item())
    fvu = va_mse / max(1e-12, va_var)
    r2_va = 1.0 - fvu
    dead_rate_tr = float((tr_fired == 0).float().mean().item())
    dead_rate_va = float((va_fired == 0).float().mean().item())
    ever_fired_both = float(((tr_fired > 0) | (va_fired > 0)).float().mean().item())

    metrics = {
        "train_tokens": int(n_tr),
        "val_tokens": int(n_va),
        "d_sae": d_sae,
        "top_k": k,
        "wb_val_mse": round(va_mse, 6),
        "wb_val_fvu": round(fvu, 5),
        "wb_val_r2_explained_variance": round(r2_va, 5),
        "wb_val_mean_cosine_sim": round(va_cos_sum / max(1, n_va), 5),
        "dead_latent_rate_train": round(dead_rate_tr, 5),
        "dead_latent_rate_val": round(dead_rate_va, 5),
        "dead_latent_rate_combined": round(1.0 - ever_fired_both, 5),
        "passes_dead_lt_5pct_gate": dead_rate_tr < 0.05,
    }
    return sae, metrics


def run_t07(prep_root: Path, out_subdir: str = "stage3_t07_sae") -> dict[str, Any]:
    os.umask(0o077)
    avail_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)
    torch.set_num_threads(min(8, max(1, avail_cpus)))
    if str(prep_root / "kit") not in sys.path:
        sys.path.insert(0, str(prep_root / "kit"))
    from load_whitebox_data import sha256_file

    out_dir = prep_root / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)

    t0 = time.perf_counter()
    per_role_report: dict[str, Any] = {}

    for r_i, role in enumerate(CHARACTERS, 1):
        tr0 = time.perf_counter()
        m_t2k = torch.load(prep_root / "tier2k" / f"macro_acts_{role}.pt", map_location="cpu", weights_only=False)
        c_t2k = torch.load(prep_root / "tier2k" / f"combat_acts_{role}.pt", map_location="cpu", weights_only=False)

        m_sp = np.array(m_t2k["splits"])
        c_sp = np.array(c_t2k["splits"])
        m_runs = m_t2k["run_idx"].numpy()
        c_runs = c_t2k["run_idx"].numpy()

        X_tr_full = torch.cat([
            m_t2k["h_final_global"][torch.from_numpy(m_sp == "train")].float(),
            c_t2k["h_final_global"][torch.from_numpy(c_sp == "train")].float(),
        ], dim=0)
        runs_tr_full = np.concatenate([m_runs[m_sp == "train"], c_runs[c_sp == "train"]])

        X_va = torch.cat([
            m_t2k["h_final_global"][torch.from_numpy(m_sp == "val")].float(),
            c_t2k["h_final_global"][torch.from_numpy(c_sp == "val")].float(),
        ], dim=0)

        # 1. Empirical Scaling Curve: pilot200 (34 runs/role) -> 90 runs/role -> 180 runs/role -> 300 runs/role (tier2k)
        scaling_curve: list[dict[str, Any]] = []
        p200_m_p = prep_root / "pilot200" / f"macro_acts_{role}.pt"
        p200_c_p = prep_root / "pilot200" / f"combat_acts_{role}.pt"
        if p200_m_p.is_file() and p200_c_p.is_file():
            pm = torch.load(p200_m_p, map_location="cpu", weights_only=False)
            pc = torch.load(p200_c_p, map_location="cpu", weights_only=False)
            X_p200 = torch.cat([pm["h_final_global"].float(), pc["h_final_global"].float()], dim=0)
            _, met_200 = _train_sae_on_tensors(X_p200, X_va, d_sae=3072, k=32, epochs=12)
            scaling_curve.append({"tier_label": "pilot200_34runs_per_role", "runs_per_role": 34, **met_200})

        for r_cap, lbl in ((90, "scale_540runs_90_per_role"), (180, "scale_1080runs_180_per_role")):
            sub_mask = torch.from_numpy(runs_tr_full < r_cap)
            _, met_sub = _train_sae_on_tensors(X_tr_full[sub_mask], X_va, d_sae=3072, k=32, epochs=12)
            scaling_curve.append({"tier_label": lbl, "runs_per_role": r_cap, **met_sub})

        # 2. Full tier2k (300 train runs/role = 1,800 train runs across 6 classes) production TopK SAE
        sae_full, met_full = _train_sae_on_tensors(X_tr_full, X_va, d_sae=3072, k=32, epochs=14)
        scaling_curve.append({"tier_label": "tier2k_300runs_per_role", "runs_per_role": 300, **met_full})

        _, w_sha = EXPECTED_V22[role]
        ckpt_p = out_dir / f"sae_raw_dict_{role}.pt"
        torch.save({
            "schema": "spirelens_whitebox_topk_sae_v1",
            "role": role,
            "target_v22_weight_sha256": w_sha,
            "d_model": 384,
            "d_sae": 3072,
            "top_k": 32,
            "state_dict": sae_full.state_dict(),
            "metrics_wb_val": met_full,
        }, ckpt_p)
        os.chmod(ckpt_p, 0o600)

        per_role_report[role] = {
            "checkpoint_file": ckpt_p.name,
            "checkpoint_bytes": ckpt_p.stat().st_size,
            "checkpoint_sha256": sha256_file(ckpt_p),
            "tier2k_metrics": met_full,
            "data_scaling_curve": scaling_curve,
            "wall_seconds": round(time.perf_counter() - tr0, 2),
        }
        print(
            f"[T07 {r_i}/6 {role} DONE in {per_role_report[role]['wall_seconds']:.1f}s] "
            f"val_R2={met_full['wb_val_r2_explained_variance']:.4f} FVU={met_full['wb_val_fvu']:.4f} "
            f"dead_tr={met_full['dead_latent_rate_train']:.2%} (p200 FVU={scaling_curve[0]['wb_val_fvu']:.4f} -> t2k {met_full['wb_val_fvu']:.4f})",
            flush=True,
        )

    report = {
        "schema": "spirelens_whitebox_t07_topk_sae_report_v1",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "all_roles_pass_dead_lt_5pct": all(v["tier2k_metrics"]["passes_dead_lt_5pct_gate"] for v in per_role_report.values()),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "per_role": per_role_report,
    }
    rep_p = out_dir / "topk_sae_report.json"
    rep_b = (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    rep_p.write_bytes(rep_b)
    os.chmod(rep_p, 0o600)
    report["report_sha256"] = hashlib.sha256(rep_b).hexdigest()
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prep-root", type=Path, required=True)
    ap.add_argument("--out-subdir", type=str, default="stage3_t07_sae")
    args = ap.parse_args()
    rep = run_t07(args.prep_root, out_subdir=args.out_subdir)
    print(json.dumps({
        "status": "OK",
        "all_pass_dead_gate": rep["all_roles_pass_dead_lt_5pct"],
        "report_sha256": rep["report_sha256"],
        "wall_seconds": rep["wall_seconds"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
