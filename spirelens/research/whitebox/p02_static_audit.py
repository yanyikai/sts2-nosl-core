#!/usr/bin/env python3
"""P02: Zero-rollout static gate/dead-channel census, vocab vs StaticPrior audit & v2.4-v2.2 weight diff.

Directly completes T01 + M1-c + the static half of T02 across all 6 SpireNet v2.2 checkpoints
(and IRONCLAD-v24-native-ema.pt when present), with zero modification to SpireLens mod/server.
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

EXPECTED_V22 = {
    "IRONCLAD": ("IRONCLAD-s49r4-h18-v97070-ema.pt", "c79ee4cafc1fa5939378eabb4855670184c4fb885fea640bbd6e367475a60222"),
    "SILENT": ("SILENT-s59r4-h18-v244774-ema.pt", "a9637cc156e593df3516bb838cb0419f587d638efc31b201f68efeeb9175c96c"),
    "DEFECT": ("DEFECT-s48d12-h15-v104813-ema.pt", "7ccd0b179b1835032d69410c169a5781e6501cc06481e1cb747172b28cf1225f"),
    "REGENT": ("REGENT-s58r4-h15-v64618-ema.pt", "d8a02d6ed8370731739ac248924414367459fa8af1c27417aafcd4839eafd2b7"),
    "NECROBINDER": ("NECROBINDER-s50r4-h12-v107696-ema.pt", "db5b4ef330d0ef63f8ec53ec2eb7ad482ee8f5698b85a9b84c4bf5827fd02b6b"),
    "FOOL": ("FOOL-s44fr4-h15-v255133-ema.pt", "579f2cad5bc2076ba39a35d7050fe924ad33d67e2e74370f56037322ac9d52c0"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _effective_rank_from_sv(sv: torch.Tensor) -> tuple[float, float, float, float]:
    """Return (energy_shannon_erank, top1_energy_share, l1_roy_vetterli_erank, stable_rank).

    - energy_shannon_erank: exp(H(p)) with p_i = sigma_i^2 / sum_j sigma_j^2 (Frobenius energy distribution)
    - l1_roy_vetterli_erank: exp(H(q)) with q_i = sigma_i / sum_j sigma_j (Roy & Vetterli 2007)
    - stable_rank: sum_j sigma_j^2 / sigma_1^2
    """
    svd = sv.double()
    e = svd ** 2
    tot_e = float(e.sum().item())
    if tot_e <= 0.0:
        return 0.0, 0.0, 0.0, 0.0
    p = (e / tot_e).clamp_min(1e-18)
    ent_e = -float((p * p.log()).sum().item())
    top1 = float((e[0] / tot_e).item())
    stable = float(tot_e / max(float(e[0].item()), 1e-18))

    tot_l1 = float(svd.sum().item())
    q = (svd / max(tot_l1, 1e-18)).clamp_min(1e-18)
    ent_l1 = -float((q * q.log()).sum().item())
    return round(math.exp(ent_e), 3), round(top1, 6), round(math.exp(ent_l1), 3), round(stable, 4)


def _extract_vocab_priors(
    net: Any,
    layout: Any,
    vocab: Any,
    catalog_raw: dict[str, Any],
    role: str,
    npz_out: Path,
) -> dict[str, Any]:
    """Compute learned ids.weight vs StaticPrior(catalog) vectors for cards & relics."""
    with torch.no_grad():
        learned_tbl = net.ids.weight.detach().float()  # (n_learned, d_id)
        static_tbl = net.static(learned_tbl).detach().float()  # (n_rows - n_learned, d_id)
        full_tbl = torch.cat([learned_tbl, static_tbl], dim=0)

    card_off, card_rows = layout.regions["card"]
    card_st_off, _, card_levels = layout.static["card"]
    relic_off, relic_rows = layout.regions["relic"]
    relic_st_off, _, relic_levels = layout.static["relic"]

    cat_cards = catalog_raw.get("categories", {}).get("card", {})
    cat_relics = catalog_raw.get("categories", {}).get("relic", {})
    role_pool_key = role.upper()

    card_names: list[str] = []
    card_vids: list[int] = []
    card_e_learned: list[np.ndarray] = []
    card_e_static_u0: list[np.ndarray] = []
    card_e_static_u1: list[np.ndarray] = []
    card_in_role_pool: list[bool] = []

    role_records: list[dict[str, Any]] = []

    for vid in range(1, card_rows):
        info_list = cat_cards.get(str(vid))
        if not info_list:
            continue
        info0 = info_list[0]
        cname = vocab.name("card", vid)
        if not cname or cname.startswith("<"):
            continue
        pool = str(info0.get("pool") or info0.get("character") or "").upper()
        rarity = str(info0.get("rarity") or "").upper()
        is_role = (role_pool_key in pool) and rarity not in ("ANCIENT", "CURSE", "STATUS", "SPECIAL", "TOKEN")

        el = full_tbl[card_off + vid].numpy()
        es0 = full_tbl[card_st_off + vid * card_levels + 0].numpy()
        es1 = full_tbl[card_st_off + vid * card_levels + min(1, card_levels - 1)].numpy()

        nl = float(np.linalg.norm(el))
        ns0 = float(np.linalg.norm(es0))
        cos0 = float(np.dot(el, es0) / max(nl * ns0, 1e-12)) if (nl > 0 and ns0 > 0) else 0.0
        ratio0 = float(nl / max(ns0, 1e-12)) if ns0 > 0 else 0.0

        card_names.append(cname)
        card_vids.append(vid)
        card_e_learned.append(el)
        card_e_static_u0.append(es0)
        card_e_static_u1.append(es1)
        card_in_role_pool.append(is_role)

        mp_c = str(info0.get("multiplayer_constraint", "None"))
        is_sp_collectible = (
            (pool == f"{role_pool_key}_CARD_POOL")
            and (rarity in ("COMMON", "UNCOMMON", "RARE"))
            and (mp_c in ("None", "SingleplayerOnly"))
        )
        if is_role:
            role_records.append({
                "card_id": cname,
                "vocab_id": vid,
                "rarity": rarity,
                "is_singleplayer_collectible": is_sp_collectible,
                "learned_l2": round(nl, 5),
                "static_u0_l2": round(ns0, 5),
                "norm_ratio_learned_over_static": round(ratio0, 5),
                "cosine_learned_vs_static": round(cos0, 5),
            })

    relic_names: list[str] = []
    relic_vids: list[int] = []
    relic_e_learned: list[np.ndarray] = []
    relic_e_static: list[np.ndarray] = []
    for vid in range(1, relic_rows):
        if str(vid) not in cat_relics:
            continue
        rname = vocab.name("relic", vid)
        if not rname or rname.startswith("<"):
            continue
        relic_names.append(rname)
        relic_vids.append(vid)
        relic_e_learned.append(full_tbl[relic_off + vid].numpy())
        relic_e_static.append(full_tbl[relic_st_off + vid * relic_levels].numpy())

    np.savez_compressed(
        npz_out,
        role=np.array(role),
        card_names=np.array(card_names),
        card_vids=np.array(card_vids, dtype=np.int32),
        card_in_role_pool=np.array(card_in_role_pool, dtype=np.bool_),
        card_e_learned=np.stack(card_e_learned).astype(np.float32),
        card_e_static_u0=np.stack(card_e_static_u0).astype(np.float32),
        card_e_static_u1=np.stack(card_e_static_u1).astype(np.float32),
        relic_names=np.array(relic_names),
        relic_vids=np.array(relic_vids, dtype=np.int32),
        relic_e_learned=np.stack(relic_e_learned).astype(np.float32),
        relic_e_static=np.stack(relic_e_static).astype(np.float32),
    )

    by_ratio = sorted(role_records, key=lambda r: -r["norm_ratio_learned_over_static"])
    by_low_cos = sorted(role_records, key=lambda r: r["cosine_learned_vs_static"])
    return {
        "npz_file": f"static_audit/{npz_out.name}",
        "npz_sha256": sha256_file(npz_out),
        "npz_bytes": npz_out.stat().st_size,
        "total_catalog_cards": len(card_names),
        "role_class_catalog_cards": len(role_records),
        "role_singleplayer_collectible_cards": sum(1 for r in role_records if r["is_singleplayer_collectible"]),
        "role_collectible_cards": len(role_records),
        "total_catalog_relics": len(relic_names),
        "mean_role_norm_ratio": round(float(np.mean([r["norm_ratio_learned_over_static"] for r in role_records])), 5) if role_records else 0.0,
        "mean_role_cosine": round(float(np.mean([r["cosine_learned_vs_static"] for r in role_records])), 5) if role_records else 0.0,
        "top10_highest_learned_override_ratio": by_ratio[:10],
        "top10_most_divergent_cosine_vs_static": by_low_cos[:10],
    }


def audit_weight_diff(v22_sd: dict[str, torch.Tensor], v24_path: Path) -> dict[str, Any]:
    """M1-c: Mechanistic weight-diff census between IRONCLAD v2.4 RLOO and v2.2 baseline."""
    v24_sha = sha256_file(v24_path)
    ckpt24 = torch.load(v24_path, map_location="cpu", weights_only=False)
    sd24 = ckpt24["ema"] if ("ema" in ckpt24 and isinstance(ckpt24["ema"], dict)) else ckpt24.get("state_dict", ckpt24)

    common_keys = sorted(set(v22_sd.keys()) & set(sd24.keys()))
    only_22 = sorted(set(v22_sd.keys()) - set(sd24.keys()))
    only_24 = sorted(set(sd24.keys()) - set(v22_sd.keys()))

    exact_frozen_keys: list[str] = []
    changed_records: list[dict[str, Any]] = []
    block_l2_sq: dict[str, float] = {}

    for k in common_keys:
        w0 = v22_sd[k].detach().float()
        w1 = sd24[k].detach().float()
        if w0.shape != w1.shape:
            continue
        dw = w1 - w0
        max_abs = float(dw.abs().max().item()) if dw.numel() else 0.0
        if max_abs == 0.0:
            exact_frozen_keys.append(k)
            continue
        frob = float(dw.norm().item())
        base_frob = float(w0.norm().item())
        rel = frob / max(base_frob, 1e-12)
        eff_rank, top1_share, l1_erank, stable_rk = (0.0, 0.0, 0.0, 0.0)
        if dw.ndim == 2 and min(dw.shape) >= 2 and min(dw.shape) <= 2048:
            sv = torch.linalg.svdvals(dw)
            eff_rank, top1_share, l1_erank, stable_rk = _effective_rank_from_sv(sv)

        top_group = k.split(".")[0]
        if k.startswith("blocks."):
            parts = k.split(".")
            top_group = f"blocks.{parts[1]}"
        block_l2_sq[top_group] = block_l2_sq.get(top_group, 0.0) + frob * frob

        changed_records.append({
            "param": k,
            "shape": list(w0.shape),
            "delta_frob": round(frob, 6),
            "base_frob": round(base_frob, 6),
            "rel_update": round(rel, 6),
            "max_abs_diff": round(max_abs, 6),
            "svd_effective_rank": eff_rank,
            "svd_energy_shannon_erank": eff_rank,
            "svd_roy_vetterli_l1_erank": l1_erank,
            "svd_stable_rank": stable_rk,
            "svd_top1_energy_share": top1_share,
        })

    changed_by_rel = sorted(changed_records, key=lambda r: -r["rel_update"])
    changed_by_frob = sorted(changed_records, key=lambda r: -r["delta_frob"])
    group_summary = [
        {"group": g, "delta_frob_total": round(math.sqrt(v), 6)}
        for g, v in sorted(block_l2_sq.items(), key=lambda kv: -kv[1])
    ]

    # Specifically inspect Attention Q/K/V/Proj in unfrozen top layers (blocks.6, blocks.7)
    top_layer_heads: dict[str, Any] = {}
    for l_idx in (6, 7):
        qkv_k = f"blocks.{l_idx}.qkv.weight"
        if qkv_k in v22_sd and qkv_k in sd24:
            dw_qkv = (sd24[qkv_k].float() - v22_sd[qkv_k].float())  # (3*d, d) = (1152, 384)
            d = dw_qkv.shape[1]
            n_heads = 8
            dh = d // n_heads
            dq, dk, dv = dw_qkv.chunk(3, dim=0)
            head_stats = []
            for h_i in range(n_heads):
                sl = slice(h_i * dh, (h_i + 1) * dh)
                hq = float(dq[sl].norm().item())
                hk = float(dk[sl].norm().item())
                hv = float(dv[sl].norm().item())
                head_stats.append({
                    "head": h_i,
                    "dQ_frob": round(hq, 5),
                    "dK_frob": round(hk, 5),
                    "dV_frob": round(hv, 5),
                    "total_frob": round(math.sqrt(hq * hq + hk * hk + hv * hv), 5),
                })
            head_stats.sort(key=lambda x: -x["total_frob"])
            top_layer_heads[f"block_{l_idx}"] = head_stats

    return {
        "v24_file": v24_path.name,
        "v24_sha256": v24_sha,
        "common_param_tensors": len(common_keys),
        "exact_zero_diff_frozen_tensors": len(exact_frozen_keys),
        "changed_tensors": len(changed_records),
        "only_in_v22": only_22,
        "only_in_v24": only_24,
        "bottom_6_blocks_strictly_frozen": all(
            any(ek == f"blocks.{b}.qkv.weight" for ek in exact_frozen_keys) for b in range(6)
        ),
        "group_delta_frob_ranking": group_summary,
        "unfrozen_attention_head_ranking": top_layer_heads,
        "top20_by_relative_update": changed_by_rel[:20],
        "top20_by_frobenius_norm": changed_by_frob[:20],
    }


def run_static_audit(
    server_dir: Path,
    vocab_dir: Path,
    weights_dir: Path,
    out_dir: Path,
    v24_ironclad_path: Path | None = None,
    public_summary_out: Path | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    os.umask(0o077)
    if str(server_dir) not in sys.path:
        sys.path.insert(0, str(server_dir))

    from infer import load_model
    from spire.tokenize import CALC_ENTS
    from spire.vocab import Vocab

    audit_dir = out_dir / "static_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    vocab = Vocab.load(vocab_dir / "vocab.json")
    catalog_raw = json.loads((vocab_dir / "catalog.json").read_text(encoding="utf-8"))

    per_role: dict[str, Any] = {}
    ironclad_sd: dict[str, torch.Tensor] | None = None

    for role, (fname, exp_sha) in EXPECTED_V22.items():
        pt_path = weights_dir / fname
        if not pt_path.is_file():
            raise FileNotFoundError(f"Missing v2.2 weight for {role}: {pt_path}")
        actual_sha = sha256_file(pt_path)
        if actual_sha != exp_sha:
            raise ValueError(f"SHA-256 mismatch for {fname}: got {actual_sha}, expected {exp_sha}")

        loaded = load_model(pt_path, vocab_dir=vocab_dir, device=torch.device("cpu"), weights="ema", rules_mode="free")
        net = loaded.net
        sd = net.state_dict()
        if role == "IRONCLAD":
            ironclad_sd = {k: v.detach().clone() for k, v in sd.items()}

        cfg_dict = net.config.to_dict()
        n_params = sum(int(v.numel()) for v in sd.values())

        # 1. Scalar gates
        gates: dict[str, Any] = {}
        if "forecast_gate" in sd:
            gates["forecast_gate"] = round(float(sd["forecast_gate"].item()), 6)
        if "ahead_gate" in sd:
            gates["ahead_gate"] = round(float(sd["ahead_gate"].item()), 6)
        if "mend_target_gate" in sd:
            gates["mend_target_gate"] = round(float(sd["mend_target_gate"].item()), 6)
        if "calc_gate" in sd:
            cg = sd["calc_gate"].detach().float().view(-1)
            gates["calc_gate"] = {
                CALC_ENTS[i].name: round(float(cg[i].item()), 6) for i in range(min(len(CALC_ENTS), cg.numel()))
            }

        # 2. Exact zero tensors & partial dead input/output columns
        exact_zero_tensors: list[dict[str, Any]] = []
        dead_input_cols: dict[str, dict[str, Any]] = {}
        dead_output_rows: dict[str, dict[str, Any]] = {}
        post_out_norm_residuals: dict[str, float] = {}

        for k, v in sd.items():
            vf = v.detach().float()
            fnorm = float(vf.norm().item())
            if any(tag in k for tag in ("global_post", "post_w", "g_post", "plan_post", "fc1_post", "post_out", "act_out")):
                post_out_norm_residuals[k] = round(fnorm, 6)
            if fnorm == 0.0:
                exact_zero_tensors.append({"param": k, "shape": list(vf.shape), "numel": int(vf.numel())})
                continue
            if vf.ndim == 2:
                col_norms = vf.norm(dim=0)
                zero_cols = torch.nonzero(col_norms == 0.0, as_tuple=False).view(-1).tolist()
                if 0 < len(zero_cols) < vf.shape[1]:
                    dead_input_cols[k] = {
                        "shape": list(vf.shape),
                        "n_dead_cols": len(zero_cols),
                        "dead_col_indices": zero_cols[:64],
                    }
                row_norms = vf.norm(dim=1)
                zero_rows = torch.nonzero(row_norms == 0.0, as_tuple=False).view(-1).tolist()
                if 0 < len(zero_rows) < vf.shape[0] and not k.endswith("ids.weight") and not k.endswith("_emb.weight"):
                    dead_output_rows[k] = {
                        "shape": list(vf.shape),
                        "n_dead_rows": len(zero_rows),
                        "dead_row_indices": zero_rows[:64],
                    }

        # Also check specific post-out_norm bypass modules in SpireNet._forward
        for mod_name in ("relic_mech", "class_mech", "tactical_mech", "fool_mech", "class_deck_mech",
                         "combat_tactical_v2", "pile_forecast_v1", "macro_obs_v1", "crystal_mech",
                         "crystal_mech_v2", "fool_control_v1"):
            sub = getattr(net, mod_name, None)
            if sub is not None:
                for pname, pval in sub.named_parameters():
                    if "post" in pname:
                        post_out_norm_residuals[f"{mod_name}.{pname}"] = round(float(pval.detach().float().norm().item()), 6)

        vocab_summary = _extract_vocab_priors(
            net, loaded.tok.layout, vocab, catalog_raw, role, audit_dir / f"vocab_priors_{role}.npz"
        )

        per_role[role] = {
            "weight_file": fname,
            "sha256": actual_sha,
            "n_params": n_params,
            "n_layers": int(net.config.n_layers),
            "d_model": int(net.config.d_model),
            "d_ff": int(net.config.d_ff),
            "d_id": int(net.config.d_id),
            "value_bins": int(net.config.value_bins),
            "char_experts": int(net.config.char_experts),
            "enabled_modules": sorted([k for k, val in cfg_dict.items() if val is True]),
            "gates": gates,
            "post_out_norm_bypass_weight_norms": post_out_norm_residuals,
            "exact_zero_tensors_count": len(exact_zero_tensors),
            "exact_zero_params_total": sum(x["numel"] for x in exact_zero_tensors),
            "exact_zero_tensors": exact_zero_tensors,
            "partial_dead_input_columns": dead_input_cols,
            "partial_dead_output_rows": dead_output_rows,
            "vocab_vs_static_prior": vocab_summary,
        }

    weight_diff_report: dict[str, Any] | None = None
    if v24_ironclad_path is not None and v24_ironclad_path.is_file() and ironclad_sd is not None:
        weight_diff_report = audit_weight_diff(ironclad_sd, v24_ironclad_path)
        diff_out = audit_dir / "ironclad_v24_v22_diff.json"
        diff_out.write_text(json.dumps(weight_diff_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    elapsed_s = round(time.time() - t0, 3)
    report = {
        "schema": "spirelens_whitebox_static_audit_v1",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "vocab_hash": int(vocab.hash),
        "roles_audited": list(EXPECTED_V22.keys()),
        "layer_counts_by_role": {r: per_role[r]["n_layers"] for r in EXPECTED_V22},
        "param_counts_by_role": {r: per_role[r]["n_params"] for r in EXPECTED_V22},
        "per_role": per_role,
        "ironclad_v24_vs_v22_weight_diff": weight_diff_report,
        "elapsed_seconds": elapsed_s,
    }

    dead_out = audit_dir / "dead_channels_v22.json"
    dead_bytes = (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    dead_out.write_bytes(dead_bytes)
    report["report_sha256"] = hashlib.sha256(dead_bytes).hexdigest()

    if public_summary_out is not None:
        public_summary_out.parent.mkdir(parents=True, exist_ok=True)
        public_summary_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server-dir", type=Path, required=True)
    ap.add_argument("--vocab-dir", type=Path, required=True)
    ap.add_argument("--weights-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--v24-ironclad", type=Path, default=None)
    ap.add_argument("--public-summary", type=Path, default=None)
    args = ap.parse_args()
    rep = run_static_audit(
        args.server_dir, args.vocab_dir, args.weights_dir, args.out_dir, args.v24_ironclad, args.public_summary
    )
    print(json.dumps({
        "status": "OK",
        "layer_counts": rep["layer_counts_by_role"],
        "param_counts": rep["param_counts_by_role"],
        "has_v24_diff": rep["ironclad_v24_vs_v22_weight_diff"] is not None,
        "report_sha256": rep["report_sha256"],
        "elapsed_seconds": rep["elapsed_seconds"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
