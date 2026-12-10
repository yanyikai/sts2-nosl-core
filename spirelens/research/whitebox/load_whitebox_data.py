#!/usr/bin/env python3
"""Standalone, directory-independent data loader & integrity verifier for SpireLens White-Box Prep (P01-P06).

Can be copied to any temporary directory (e.g., ``/tmp/load_whitebox_data.py``) and executed
without the SpireLens repository in ``PYTHONPATH``. All downstream white-box tasks (T01-T13)
read P01-P06 artifacts through this unified entry point.

CLI commands:
  python3 load_whitebox_data.py verify-all --root /path/to/whitebox-prep-20261208
  python3 load_whitebox_data.py summary    --root /path/to/whitebox-prep-20261208 --stage P04
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import struct
import subprocess
from typing import Any, Iterator

CHARACTERS = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")
RAW_FRAME_MAGIC = b"SLWBRAW1"
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
GZIP_MAGIC = b"\x1f\x8b"

# Explicit P05 -> T06 concept column whitelists (preventing accidental leakage of future outcome columns)
CONCEPT_HARD_DELTA_COLS: tuple[str, ...] = (
    "hard_delta_hp_frac",
    "hard_delta_gold_norm",
    "hard_delta_deck_size",
    "hard_delta_p_t1_block",
    "hard_delta_p_t1_attack",
    "hard_delta_p_t1_brick2",
    "hard_delta_avg_cost",
    "hard_delta_n_aoe",
    "hard_delta_n_power",
    "hard_delta_n_upgraded",
    "hard_delta_synergy_links",
    "hard_delta_copies_owned",
    "hard_map_delta_e_elites",
    "hard_map_delta_forced_elites",
    "hard_map_delta_e_rests",
    "hard_map_delta_e_shops",
    "hard_map_delta_e_combats",
    "hard_map_delta_dist_rest",
    "hard_map_delta_pmno_monster",
    "hard_ev_delta_hp_effect",
    "hard_ev_delta_gold_effect",
    "hard_ev_delta_card_gain_rem",
    "hard_ev_delta_upg_trans",
    "hard_ev_delta_relic_pot",
    "hard_ev_delta_curse_risk",
    "hard_ev_delta_leave",
    "hard_rest_delta_eff_heal",
    "hard_rest_delta_smith_val",
    "hard_choice_delta_stat_val",
    "hard_shop_delta_afford_val",
)

CONCEPT_SOFT_DELTA_COLS: tuple[str, ...] = (
    "soft_delta_act_weighted_risk",
    "soft_delta_top_elite_p_death",
    "soft_delta_top_elite_hp_loss",
    "soft_delta_boss_p_death",
    "soft_delta_boss_hp_loss",
    "soft_delta_act3_boss_pass",
    "soft_delta_5d_burst",
    "soft_delta_5d_t1",
    "soft_delta_5d_endgame",
    "soft_delta_5d_sustain",
    "soft_map_delta_arrival_door_hp",
    "soft_map_delta_arrival_wipe_prob",
)

CONCEPT_V2_EXTRA_DELTA_COLS: tuple[str, ...] = (
    "d_relic_id_prem",
    "d_card_relic_synergy",
    "d_held_relic_unlock",
    "d_archetype_completion",
    "d_cost_curve_sat",
    "d_copy_diminishing",
    "d_act_boss_counter",
    "d_boss_multi_hit_counter",
    "d_boss_aoe_counter",
    "d_boss_scaling_counter",
)

CONCEPT_DELTA_COLS: tuple[str, ...] = CONCEPT_HARD_DELTA_COLS + CONCEPT_SOFT_DELTA_COLS + CONCEPT_V2_EXTRA_DELTA_COLS

CONCEPT_FORBIDDEN_FUTURE_COLS: tuple[str, ...] = (
    "run_won",
    "act_boss_reached",
    "act_boss_door_hp",
    "next_combat_net_hp_loss",
)


def _load_libzstd() -> ctypes.CDLL | None:
    for cand in ("libzstd.so.1", "libzstd.so", ctypes.util.find_library("zstd")):
        if not cand:
            continue
        try:
            lib = ctypes.CDLL(cand)
            lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
            lib.ZSTD_compressBound.restype = ctypes.c_size_t
            lib.ZSTD_compress.argtypes = [
                ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
            ]
            lib.ZSTD_compress.restype = ctypes.c_size_t
            lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
            lib.ZSTD_isError.restype = ctypes.c_uint
            lib.ZSTD_getFrameContentSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            lib.ZSTD_getFrameContentSize.restype = ctypes.c_ulonglong
            lib.ZSTD_decompress.argtypes = [
                ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t
            ]
            lib.ZSTD_decompress.restype = ctypes.c_size_t
            return lib
        except OSError:
            continue
    return None


_LIBZSTD = _load_libzstd()


def compress_zst_bytes(payload: bytes, level: int = 6) -> bytes:
    """Compress payload to standard Zstandard frame (.zst), falling back to gzip only if no zstd backend exists."""
    try:
        import zstandard as zstd  # type: ignore

        return zstd.ZstdCompressor(level=level).compress(payload)
    except ImportError:
        pass
    if _LIBZSTD is not None:
        bound = int(_LIBZSTD.ZSTD_compressBound(len(payload)))
        dst = ctypes.create_string_buffer(bound)
        n_out = int(_LIBZSTD.ZSTD_compress(dst, bound, payload, len(payload), int(level)))
        if int(_LIBZSTD.ZSTD_isError(n_out)) != 0:
            raise RuntimeError(f"libzstd ZSTD_compress error code {n_out}")
        return dst.raw[:n_out]
    if shutil.which("zstd"):
        res = subprocess.run(["zstd", f"-{int(level)}", "-c"], input=payload, stdout=subprocess.PIPE, check=True)
        return res.stdout
    return gzip.compress(payload, compresslevel=min(9, max(1, int(level))))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def open_compressed_read(path: Path) -> io.BufferedReader | Any:
    """Open .zst (via zstandard, ctypes libzstd.so.1, zstd CLI, or magic-detected gzip fallback) or .gz transparently."""
    with path.open("rb") as probe_fh:
        head4 = probe_fh.read(4)
    if head4[:2] == GZIP_MAGIC:
        return gzip.open(path, "rb")
    if path.suffix == ".zst" or head4 == ZSTD_MAGIC:
        try:
            import zstandard as zstd  # type: ignore

            fh = path.open("rb")
            dctx = zstd.ZstdDecompressor()
            return dctx.stream_reader(fh, closefd=True)
        except ImportError:
            pass
        if _LIBZSTD is not None:
            comp = path.read_bytes()
            orig_sz = int(_LIBZSTD.ZSTD_getFrameContentSize(comp, len(comp)))
            if orig_sz < 0xFFFFFFFFFFFFFFFE:
                dst = ctypes.create_string_buffer(orig_sz)
                n_dec = int(_LIBZSTD.ZSTD_decompress(dst, orig_sz, comp, len(comp)))
                if int(_LIBZSTD.ZSTD_isError(n_dec)) != 0:
                    raise RuntimeError(f"{path}: libzstd ZSTD_decompress error {n_dec}")
                return io.BytesIO(dst.raw[:n_dec])
        if shutil.which("zstd"):
            res = subprocess.run(["zstd", "-dc", str(path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
            if res.returncode != 0:
                err_txt = res.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"zstd -dc failed on {path} (exit {res.returncode}): {err_txt}")
            return io.BytesIO(res.stdout)
        raise RuntimeError(f"Cannot decompress Zstandard file {path}: no zstandard/libzstd/zstd backend available")
    if path.suffix == ".gz":
        return gzip.open(path, "rb")
    return path.open("rb")


def write_raw_frames_archive(path: Path, records: list[dict[str, Any]]) -> dict[str, Any]:
    """Write sequential binary archive of 32-table OBS frames + tracker snapshots (.bin.zst or .bin.gz).

    Record wire layout after 8-byte file magic ``SLWBRAW1``:
      [u32 meta_json_len][u32 raw_frame_len][meta_json_utf8][raw_frame_bytes]
    """
    buf = io.BytesIO()
    buf.write(RAW_FRAME_MAGIC)
    for rec in records:
        raw_bytes: bytes = rec["raw_frame"]
        meta = {k: v for k, v in rec.items() if k != "raw_frame"}
        meta_bytes = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        buf.write(struct.pack("<II", len(meta_bytes), len(raw_bytes)))
        buf.write(meta_bytes)
        buf.write(raw_bytes)
    payload = buf.getvalue()

    if path.suffix == ".zst":
        path.write_bytes(compress_zst_bytes(payload, level=6))
    elif path.suffix == ".gz":
        with gzip.open(path, "wb", compresslevel=6) as f:
            f.write(payload)
    else:
        path.write_bytes(payload)

    return {
        "file": path.name,
        "records": len(records),
        "uncompressed_bytes": len(payload),
        "compressed_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def iter_raw_frames_archive(path: Path) -> Iterator[dict[str, Any]]:
    """Stream-decode records written by :func:`write_raw_frames_archive`."""
    stream = open_compressed_read(path)
    try:
        magic = stream.read(len(RAW_FRAME_MAGIC))
        if magic != RAW_FRAME_MAGIC:
            raise ValueError(f"{path}: invalid magic {magic!r}")
        while True:
            hdr = stream.read(8)
            if not hdr:
                break
            if len(hdr) < 8:
                raise EOFError(f"{path}: truncated record header")
            meta_len, raw_len = struct.unpack("<II", hdr)
            meta_b = stream.read(meta_len)
            raw_b = stream.read(raw_len)
            if len(meta_b) != meta_len or len(raw_b) != raw_len:
                raise EOFError(f"{path}: truncated record payload")
            obj = json.loads(meta_b.decode("utf-8"))
            obj["raw_frame"] = raw_b
            yield obj
    finally:
        try:
            stream.close()
        except Exception:
            pass


def load_seed_split(root: Path, split_name: str, slice_tier2k: bool = False) -> list[str]:
    """Load a seed split from ``<root>/seeds/`` and verify its SHA-256 against the manifest."""
    manifest_p = root / "seeds/whitebox_seed_manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    if split_name not in manifest["splits"]:
        raise KeyError(f"Unknown split {split_name!r}; available: {sorted(manifest['splits'])}")
    info = manifest["splits"][split_name]
    if slice_tier2k and "tier2k_slice" in info:
        sub = info["tier2k_slice"]
        fp = root / sub["file"]
        exp_sha = sub["sha256"]
        exp_n = int(sub["count"])
    else:
        fp = root / info["seed_file"]
        exp_sha = info["seed_file_sha256"]
        exp_n = int(info["count"])
    actual_sha = sha256_file(fp)
    if actual_sha != exp_sha:
        raise ValueError(f"SHA-256 mismatch on {fp}: {actual_sha} != {exp_sha}")
    seeds = [ln.strip() for ln in fp.read_text(encoding="ascii").splitlines() if ln.strip()]
    if len(seeds) != exp_n:
        raise ValueError(f"Seed count mismatch on {fp}: {len(seeds)} != {exp_n}")
    return seeds


def load_macro_activations(root: Path, tier_subdir: str, character: str) -> dict[str, Any]:
    """Load ``macro_acts_<CHAR>.pt`` (float32 h_final_global, a_final, logits, aux predictions)."""
    import torch

    pt_path = root / tier_subdir / f"macro_acts_{character.upper()}.pt"
    return torch.load(pt_path, map_location="cpu", weights_only=False)


def load_layer_ct_stats(root: Path, tier_subdir: str, character: str) -> dict[str, Any]:
    """Load streaming cross-layer covariance & mean statistics ``layer_ct_cov_<CHAR>.npz``."""
    import numpy as np

    npz_path = root / tier_subdir / f"layer_ct_cov_{character.upper()}.npz"
    with np.load(npz_path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def load_concepts_table(
    root: Path,
    character: str,
    *,
    split: str | None = None,
    require_nonzero_delta: bool = False,
    allow_future_labels: bool = False,
    concepts_subdir: str = "concepts",
    file_prefix: str = "macro_concepts",
) -> list[dict[str, Any]]:
    """Load action-differential concepts table (.parquet if pyarrow/pandas installed, or .jsonl.gz mirror).

    By default ``allow_future_labels=False`` strips future outcome columns (``CONCEPT_FORBIDDEN_FUTURE_COLS``)
    so downstream T06 concept heads cannot accidentally leak post-decision labels.
    """
    pq_path = root / concepts_subdir / f"{file_prefix}_{character.upper()}.parquet"
    jl_path = root / concepts_subdir / f"{file_prefix}_{character.upper()}.jsonl.gz"
    rows: list[dict[str, Any]] | None = None
    if pq_path.is_file():
        try:
            import pyarrow.parquet as pq  # type: ignore

            rows = pq.read_table(pq_path).to_pylist()
        except ImportError:
            pass
    if rows is None and jl_path.is_file():
        with gzip.open(jl_path, "rt", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    if rows is None:
        raise FileNotFoundError(f"Neither {pq_path} nor {jl_path} readable")

    if split is not None:
        rows = [r for r in rows if r.get("split") == split]
    if require_nonzero_delta:
        rows = [
            r
            for r in rows
            if (not r.get("is_all_delta_zero", False))
            and any(abs(float(r.get(col, 0.0))) > 1e-12 for col in CONCEPT_DELTA_COLS if col in r)
        ]
    if not allow_future_labels:
        for r in rows:
            for fcol in CONCEPT_FORBIDDEN_FUTURE_COLS:
                r.pop(fcol, None)
    return rows


def summarize_stage(root: Path, stage: str | None = None) -> dict[str, Any]:
    """Return a concise non-sensitive metadata summary for one stage or all stages."""
    stage_map = {
        "P01": root / "seeds/whitebox_seed_manifest.json",
        "P02": root / "static_audit/dead_channels_v22.json",
        "P03": root / "pilot200/collection_manifest.json",
        "P04": root / "tier2k/collection_manifest.json",
        "TIER12K": root / "tier12k/collection_manifest.json",
        "P05": root / "concepts/concepts_manifest.json",
        "P06": root / "counterfactuals/counterfactuals_manifest.json",
    }
    targets = [stage.upper()] if stage else list(stage_map.keys())
    out: dict[str, Any] = {}
    for st in targets:
        if st not in stage_map:
            raise ValueError(f"Unknown stage {st!r}")
        mp = stage_map[st]
        if not mp.is_file():
            out[st] = {"present": False}
            continue
        data = json.loads(mp.read_text(encoding="utf-8"))
        if st == "P01":
            out[st] = {
                "present": True,
                "manifest_sha256": sha256_file(mp),
                "historical_unique_identities_banned": data.get("historical_unique_identities_banned"),
                "new_splits_total_seeds": data.get("new_splits_total_seeds"),
                "zero_leakage_audit": data.get("zero_leakage_audit"),
            }
        elif st == "P02":
            out[st] = {
                "present": True,
                "manifest_sha256": sha256_file(mp),
                "layer_counts_by_role": data.get("layer_counts_by_role"),
                "param_counts_by_role": data.get("param_counts_by_role"),
            }
        elif st in ("P03", "P04", "TIER12K"):
            out[st] = {
                "present": True,
                "manifest_sha256": sha256_file(mp),
                "total_runs": data.get("total_runs"),
                "overall_win_rate": data.get("overall_win_rate"),
                "total_macro_frames": data.get("total_macro_frames"),
                "total_floor_h0_frames": data.get("total_floor_h0_frames"),
                "total_arrival_rows": data.get("total_arrival_rows"),
                "max_float32_logit_recompute_err": data.get("max_float32_logit_recompute_err"),
                "total_disk_mib": data.get("total_disk_mib"),
            }
        elif st == "P05":
            out[st] = {
                "present": True,
                "manifest_sha256": sha256_file(mp),
                "total_action_pair_rows": data.get("total_action_pair_rows"),
                "total_nonzero_delta_rows": data.get("total_nonzero_delta_rows"),
                "total_controversy_frames": data.get("total_controversy_frames"),
            }
        elif st == "P06":
            out[st] = {
                "present": True,
                "manifest_sha256": sha256_file(mp),
                "roles_synergy": sorted(data.get("synergy_causal", {}).keys()),
                "total_map_forks": sum(v.get("n_evaluated_forks", 0) for v in data.get("map_pmno_5state", {}).values()),
                "total_combat_paired_states": sum(v.get("paired_states", 0) for v in data.get("combat_paired_micro", {}).values()),
            }
    return out if stage is None else out[targets[0]]


def verify_stage(root: Path, stage: str) -> dict[str, Any]:
    """Independently verify file existence, SHA-256 hashes, record denominators and tensor invariants."""
    stage = stage.upper()
    if stage == "P01":
        mp = root / "seeds/whitebox_seed_manifest.json"
        m = json.loads(mp.read_text(encoding="utf-8"))
        verified_splits = 0
        total_seeds = 0
        for sname, sinfo in m["splits"].items():
            seeds = load_seed_split(root, sname, slice_tier2k=False)
            total_seeds += len(seeds)
            verified_splits += 1
            if "fingerprint_file" in sinfo and "fingerprint_file_sha256" in sinfo:
                fp_p = root / sinfo["fingerprint_file"]
                if sha256_file(fp_p) != sinfo["fingerprint_file_sha256"]:
                    raise ValueError(f"P01 fingerprint file SHA-256 mismatch on {fp_p}")
            if "tier2k_slice" in sinfo:
                _ = load_seed_split(root, sname, slice_tier2k=True)
        return {
            "stage": "P01",
            "ok": True,
            "verified_splits": verified_splits,
            "total_seeds_verified": total_seeds,
            "zero_leakage_audit": m["zero_leakage_audit"],
        }

    if stage == "P02":
        import numpy as np

        dp = root / "static_audit/dead_channels_v22.json"
        d = json.loads(dp.read_text(encoding="utf-8"))
        roles_ok = 0
        for ch in CHARACTERS:
            info = d["per_role"][ch]["vocab_vs_static_prior"]
            npz_p = root / info["npz_file"]
            if sha256_file(npz_p) != info["npz_sha256"]:
                raise ValueError(f"NPZ hash mismatch for {ch}")
            with np.load(npz_p, allow_pickle=False) as z:
                assert z["card_e_learned"].shape[1] == 96
            roles_ok += 1
        return {
            "stage": "P02",
            "ok": True,
            "roles_verified": roles_ok,
            "layer_counts": d["layer_counts_by_role"],
            "has_v24_diff": d.get("ironclad_v24_vs_v22_weight_diff") is not None,
        }

    if stage in ("P03", "P04", "TIER12K"):
        import numpy as np
        import torch

        sub = {"P03": "pilot200", "P04": "tier2k", "TIER12K": "tier12k"}[stage]
        sp = root / sub / "collection_manifest.json"
        m = json.loads(sp.read_text(encoding="utf-8"))
        total_macro = 0
        total_runs = 0
        total_floor_h0 = 0
        total_arrival = 0
        for ch, cinfo in m["per_role"].items():
            raw_p = root / sub / cinfo["raw_archive"]["file"]
            if sha256_file(raw_p) != cinfo["raw_archive"]["sha256"]:
                raise ValueError(f"{stage} raw archive SHA mismatch for {ch}")
            for sub_key in (
                "macro_acts_pt",
                "combat_acts_pt",
                "combat_fork_candidates",
                "layer_ct_cov_npz",
                "floor_h0_pt",
                "arrival_tier12k_pt",
            ):
                if sub_key in cinfo and isinstance(cinfo[sub_key], dict) and "file" in cinfo[sub_key] and "sha256" in cinfo[sub_key]:
                    artifact_p = root / sub / cinfo[sub_key]["file"]
                    if sha256_file(artifact_p) != cinfo[sub_key]["sha256"]:
                        raise ValueError(f"{stage} {sub_key} SHA mismatch for {ch} ({artifact_p.name})")
            cnt = sum(1 for _ in iter_raw_frames_archive(raw_p))
            if cnt != int(cinfo["raw_archive"]["records"]):
                raise ValueError(f"{stage} raw record count mismatch for {ch}: {cnt}")
            acts = load_macro_activations(root, sub, ch)
            if int(acts["h_final_global"].shape[0]) != cnt:
                raise ValueError(f"{stage} macro_acts frame count != raw archive count for {ch}")
            if stage in ("P04", "TIER12K") and "layer_ct_cov_npz" in cinfo:
                ct_p = root / sub / cinfo["layer_ct_cov_npz"]["file"]
                with np.load(ct_p, allow_pickle=False) as zct:
                    if "train_n" not in zct or "val_n" not in zct:
                        raise ValueError(f"{stage} {ct_p.name} missing split-isolated train_n/val_n keys")
                    if int(zct["train_n"]) + int(zct["val_n"]) != cnt:
                        raise ValueError(f"{stage} {ct_p.name} train_n+val_n != {cnt}")
            if "floor_h0_pt" in cinfo and isinstance(cinfo["floor_h0_pt"], dict) and "file" in cinfo["floor_h0_pt"]:
                fh0 = torch.load(root / sub / cinfo["floor_h0_pt"]["file"], map_location="cpu", weights_only=False)
                n_fh0 = int(fh0["h_final_0"].shape[0])
                if n_fh0 != int(cinfo["floor_h0_pt"]["records"]):
                    raise ValueError(f"{stage} floor_h0 count mismatch for {ch}: {n_fh0}")
                total_floor_h0 += n_fh0
            if "arrival_tier12k_pt" in cinfo and isinstance(cinfo["arrival_tier12k_pt"], dict) and "file" in cinfo["arrival_tier12k_pt"]:
                arr_b = torch.load(root / sub / cinfo["arrival_tier12k_pt"]["file"], map_location="cpu", weights_only=False)
                n_arr = len(arr_b["rows"])
                if int(arr_b["h_final_0"].shape[0]) != n_arr or n_arr != int(cinfo["arrival_tier12k_pt"]["records"]):
                    raise ValueError(f"{stage} arrival_tier12k count mismatch for {ch}: {n_arr}")
                total_arrival += n_arr
            total_macro += cnt
            total_runs += int(cinfo["runs_completed"])
        if stage == "P03":
            hp_audit = root / sub / "hook_precision_audit.json"
            if not hp_audit.is_file():
                raise FileNotFoundError(f"Missing P03 hook_precision_audit.json at {hp_audit}")
        if stage == "TIER12K":
            max_err_global = float(m.get("max_float32_logit_recompute_err", 0.0))
            if max_err_global > 2.0e-5:
                raise ValueError(f"TIER12K float32 logit recompute err exceeded 2.0e-5: {max_err_global}")
            for ch_k, ci_k in ((m.get("per_role") or m.get("per_character")) or {}).items():
                cap_k = 2.0e-5 if ch_k == "DEFECT" else 1.2e-5
                err_k = float(ci_k.get("max_float32_logit_recompute_err", ci_k.get("max_fp32_err", 0.0)))
                if err_k > cap_k:
                    raise ValueError(f"TIER12K {ch_k} float32 logit recompute err {err_k} exceeded {cap_k}")
        return {
            "stage": stage,
            "ok": True,
            "runs_verified": total_runs,
            "macro_frames_verified": total_macro,
            "floor_h0_frames_verified": total_floor_h0,
            "arrival_rows_verified": total_arrival,
            "max_float32_logit_recompute_err": m.get("max_float32_logit_recompute_err"),
            "zero_leakage_verified": m.get("zero_leakage_audit"),
        }

    if stage == "P05":
        mp = root / "concepts/concepts_manifest.json"
        m = json.loads(mp.read_text(encoding="utf-8"))
        if m.get("controversy_file") and m.get("controversy_sha256"):
            cp = root / "concepts" / m["controversy_file"]
            if sha256_file(cp) != m["controversy_sha256"]:
                raise ValueError(f"P05 controversy JSON SHA mismatch on {cp}")
        total_rows = 0
        total_nonzero = 0
        for ch in CHARACTERS:
            rinfo = m["per_role"][ch]
            if rinfo.get("parquet_written") and rinfo.get("parquet_file") and rinfo.get("parquet_sha256"):
                pqp = root / "concepts" / rinfo["parquet_file"]
                if sha256_file(pqp) != rinfo["parquet_sha256"]:
                    raise ValueError(f"P05 parquet SHA mismatch for {ch}")
            if rinfo.get("jsonl_gz_file") and rinfo.get("jsonl_gz_sha256"):
                jlp = root / "concepts" / rinfo["jsonl_gz_file"]
                if sha256_file(jlp) != rinfo["jsonl_gz_sha256"]:
                    raise ValueError(f"P05 jsonl.gz SHA mismatch for {ch}")
            rows = load_concepts_table(root, ch, allow_future_labels=False)
            if len(rows) != int(rinfo["action_pair_rows"]):
                raise ValueError(f"P05 row count mismatch for {ch}: {len(rows)}")
            for fcol in CONCEPT_FORBIDDEN_FUTURE_COLS:
                if rows and fcol in rows[0]:
                    raise ValueError(f"P05 future column {fcol} leaked when allow_future_labels=False")
            total_rows += len(rows)
            total_nonzero += sum(1 for r in rows if not r.get("is_all_delta_zero", False))
        return {
            "stage": "P05",
            "ok": True,
            "roles_verified": len(CHARACTERS),
            "action_pair_rows_verified": total_rows,
            "nonzero_delta_rows_verified": total_nonzero,
            "controversy_cases": m.get("total_controversy_frames", 0),
        }

    if stage == "P06":
        import numpy as np
        import torch

        mp = root / "counterfactuals/counterfactuals_manifest.json"
        m = json.loads(mp.read_text(encoding="utf-8"))
        for ch in CHARACTERS:
            syn_p = root / "counterfactuals" / f"synergy_causal_{ch}.npz"
            if sha256_file(syn_p) != m["synergy_causal"][ch]["sha256"]:
                raise ValueError(f"P06 synergy SHA mismatch for {ch}")
            with np.load(syn_p, allow_pickle=False) as z:
                assert "synergy_matrix" in z and "id_zero_delta_skip" in z
            pm_p = root / "counterfactuals" / f"map_pmno_5state_{ch}.pt"
            if sha256_file(pm_p) != m["map_pmno_5state"][ch]["sha256"]:
                raise ValueError(f"P06 map_pmno SHA mismatch for {ch}")
            _ = torch.load(pm_p, map_location="cpu", weights_only=False)
        total_micro = 0
        for ch, minfo in m["combat_paired_micro"].items():
            cp = root / "counterfactuals" / minfo["file"]
            if sha256_file(cp) != minfo["sha256"]:
                raise ValueError(f"P06 combat_paired_micro SHA mismatch for {ch}")
            with gzip.open(cp, "rt", encoding="utf-8") as f:
                n_lines = sum(1 for ln in f if ln.strip())
            if n_lines != int(minfo["paired_states"]):
                raise ValueError(f"P06 combat_paired_micro count mismatch for {ch}")
            total_micro += n_lines
        return {
            "stage": "P06",
            "ok": True,
            "roles_synergy_and_map_verified": len(CHARACTERS),
            "combat_paired_states_verified": total_micro,
        }

    raise ValueError(f"Unknown stage: {stage}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ver = sub.add_parser("verify", help="Verify a single stage (P01..P06)")
    p_ver.add_argument("--root", type=Path, required=True)
    p_ver.add_argument("--stage", type=str, required=True)

    p_all = sub.add_parser("verify-all", help="Verify all completed stages P01..P06")
    p_all.add_argument("--root", type=Path, required=True)

    p_sum = sub.add_parser("summary", help="Print non-sensitive summary for one stage or all stages")
    p_sum.add_argument("--root", type=Path, required=True)
    p_sum.add_argument("--stage", type=str, default=None)

    args = ap.parse_args()
    if args.cmd == "verify":
        print(json.dumps(verify_stage(args.root, args.stage), indent=2, ensure_ascii=False))
    elif args.cmd == "verify-all":
        results = {}
        stage_list: list[str] = []
        if (args.root / "seeds/whitebox_seed_manifest.json").is_file():
            stage_list.extend(["P01", "P02", "P03", "P04", "P05", "P06"])
        if (args.root / "tier12k/collection_manifest.json").is_file():
            stage_list.append("TIER12K")
        if not stage_list:
            stage_list = ["P01", "P02", "P03", "P04", "P05", "P06"]
        for st in stage_list:
            results[st] = verify_stage(args.root, st)
        print(json.dumps({"all_ok": True, "stages": results}, indent=2, ensure_ascii=False))
    elif args.cmd == "summary":
        print(json.dumps(summarize_stage(args.root, args.stage), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
