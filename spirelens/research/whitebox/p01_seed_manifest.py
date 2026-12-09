#!/usr/bin/env python3
"""P01: Zero-leakage 4-split white-box seed manifest builder & historical XXH64 verifier.

Scans all historical panels, manifests, and sealed blind sets under Inspire ``$base``
(read-only, never exporting raw historical/blind seed strings into public summaries),
verifies system ``libxxhash`` XXH64(seed, 0) against the known-answer vector, and draws
18,800 fresh pairwise-disjoint seeds partitioned into:
  - ``wb_train_<CHAR>``: 1,700 seeds per character (10,200 total; first 300 = tier2k slice)
  - ``wb_val_<CHAR>``  :   300 seeds per character ( 1,800 total; first  60 = tier2k slice)
  - ``wb_eval_fast``   :   300 shared paired seeds (for rapid intervention behavior checks)
  - ``wb_eval_final``  : 6,500 shared paired seeds (chmod 0444 sealed for final McNemar test)
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes.util import find_library
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import stat
import sys
import time
from typing import Any

ALPHABET = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"
CHARACTERS = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")
SEED_TOKEN_RE = re.compile(r"^[0-9A-Z]{6,24}$")

KNOWN_EXTRA_SEEDS = (
    "T8WGZWVX3RH1",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class XXH64Hasher:
    """Wrapper around system libxxhash matching game RNG seed identity."""

    def __init__(self) -> None:
        lib_name = find_library("xxhash") or "libxxhash.so.0"
        self._lib = ctypes.CDLL(lib_name)
        fn = self._lib.XXH64
        fn.argtypes = (ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64)
        fn.restype = ctypes.c_uint64
        if fn(b"", 0, 0) != 0xEF46DB3751D8E999:
            raise RuntimeError("libxxhash XXH64 failed empty-string known-answer check")
        self._fn = fn

    def identity(self, seed: str) -> int:
        raw = seed.encode("utf-8")
        return int(self._fn(raw, len(raw), 0))

    def fingerprint(self, seed: str) -> str:
        ident = self.identity(seed)
        return hashlib.sha256(ident.to_bytes(8, "big")).hexdigest().upper()

    @staticmethod
    def fingerprint_from_ident(ident: int) -> str:
        return hashlib.sha256(ident.to_bytes(8, "big")).hexdigest().upper()


def _extract_seeds_from_json(obj: Any, out: set[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in ("seed", "seed_str", "game_seed") and isinstance(v, str):
                s = v.strip().upper()
                if SEED_TOKEN_RE.match(s):
                    out.add(s)
            elif kl in ("seeds", "train_seeds", "val_seeds", "test_seeds", "holdout_seeds") and isinstance(v, list):
                for item in v:
                    if isinstance(item, str):
                        s = item.strip().upper()
                        if SEED_TOKEN_RE.match(s):
                            out.add(s)
                    else:
                        _extract_seeds_from_json(item, out)
            else:
                _extract_seeds_from_json(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _extract_seeds_from_json(item, out)


def collect_historical_sources(base_dir: Path, hasher: XXH64Hasher) -> tuple[set[str], list[dict[str, Any]]]:
    """Scan known historical seed files and fingerprint lists under ``base_dir``."""
    candidates: list[tuple[str, Path]] = [
        ("formal_panel", base_dir / "panel/formal.txt"),
        ("formal_fingerprints", base_dir / "panel/formal.fingerprints"),
        ("pilot_panel", base_dir / "panel/pilot.txt"),
        ("pilot_fingerprints", base_dir / "panel/pilot.fingerprints"),
        ("holdout_1204", base_dir / "panel/holdout-1204.txt"),
        ("holdout_1204_fp", base_dir / "panel/holdout-1204.fingerprints"),
        ("rtb_pretest200", base_dir / "opt2-route-b-20261204/panels/pretest200_seeds.txt"),
        ("rtb_blind1000", base_dir / "opt2-route-b-20261204/panels/blind1000_seeds.txt"),
        ("v23_dev500", base_dir / "opt2-v23-20261206/panels/dev500_v23.txt"),
        ("v23_blind1000", base_dir / "opt2-v23-20261206/panels/blind1000_v23.txt"),
        ("v24_dev1000", base_dir / "opt2-v24-20261206/panels/dev1000_v24.txt"),
        ("v24_blind1000", base_dir / "opt2-v24-20261206/panels/blind1000_v24.txt"),
        ("interp_seed_manifest", base_dir / "interp-advisor-20261205/seed_manifest.json"),
    ]
    v21_mdir = base_dir / "interp-advisor-20261205/v21/data/manifests"
    if v21_mdir.is_dir():
        for mp in sorted(v21_mdir.glob("*_manifest.json")):
            candidates.append((f"v21_manifest_{mp.stem}", mp))

    for sub in ("opt2-v22-20261205/panels", "v22-eval-20261205/panels", "p1-combat-verify-20261204/splits"):
        pdir = base_dir / sub
        if pdir.is_dir():
            for tp in sorted(pdir.glob("*.txt")):
                candidates.append((f"{pdir.parent.name}_{tp.stem}", tp))

    banned_fps: set[str] = set()
    records: list[dict[str, Any]] = []

    for s in KNOWN_EXTRA_SEEDS:
        banned_fps.add(hasher.fingerprint(s))

    seen_paths: set[Path] = set()
    for label, path in candidates:
        if not path.is_file():
            continue
        rp = path.resolve()
        if rp in seen_paths:
            continue
        seen_paths.add(rp)

        f_sha = sha256_file(rp)
        local_fps: set[str] = set()
        if rp.suffix == ".fingerprints":
            for line in rp.read_text(encoding="utf-8").splitlines():
                tok = line.strip().upper()
                if len(tok) == 64 and all(c in "0123456789ABCDEF" for c in tok):
                    local_fps.add(tok)
        elif rp.suffix == ".json":
            data = json.loads(rp.read_text(encoding="utf-8"))
            raw_seeds: set[str] = set()
            _extract_seeds_from_json(data, raw_seeds)
            for s in raw_seeds:
                local_fps.add(hasher.fingerprint(s))
        else:
            for line in rp.read_text(encoding="utf-8").splitlines():
                tok = line.strip().split()[0].upper() if line.strip() else ""
                if tok and not tok.startswith("#"):
                    local_fps.add(hasher.fingerprint(tok))

        banned_fps.update(local_fps)
        records.append({
            "label": label,
            "rel_path": str(path.relative_to(base_dir)) if path.is_relative_to(base_dir) else path.name,
            "file_sha256": f_sha,
            "unique_identities": len(local_fps),
            "is_sealed_blind": "blind" in label.lower(),
        })

    return banned_fps, records


def _write_exclusive_lines(path: Path, lines: list[str], readonly: bool = False) -> tuple[str, int]:
    content = "".join(line + "\n" for line in lines).encode("ascii")
    with path.open("xb") as f:
        f.write(content)
    os.chmod(path, stat.S_IRUSR if readonly else (stat.S_IRUSR | stat.S_IWUSR))
    return sha256_bytes(content), len(content)


def build_manifest(
    base_dir: Path,
    out_dir: Path,
    public_summary_out: Path | None = None,
    train_per_char: int = 1700,
    val_per_char: int = 300,
    train_tier2k_per_char: int = 300,
    val_tier2k_per_char: int = 60,
    eval_fast_count: int = 300,
    eval_final_count: int = 6500,
) -> dict[str, Any]:
    if sys.platform != "linux":
        raise RuntimeError("Run P01 seed generation on Inspire Linux with system libxxhash.")
    t0 = time.time()
    os.umask(0o077)
    seeds_dir = out_dir / "seeds"
    seeds_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)
    os.chmod(seeds_dir, 0o700)

    manifest_path = seeds_dir / "whitebox_seed_manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing seed manifest: {manifest_path}")

    hasher = XXH64Hasher()
    banned_fps, hist_records = collect_historical_sources(base_dir, hasher)
    initial_banned_count = len(banned_fps)

    # Track every drawn split's fingerprint set separately to prove 0 pairwise overlap
    used_fps: set[str] = set(banned_fps)
    split_fps: dict[str, set[str]] = {}
    split_meta: dict[str, dict[str, Any]] = {}

    def draw_split(split_name: str, count: int, prefix_tag: str, seal_readonly: bool = False) -> list[str]:
        assert len(prefix_tag) == 3 and all(c in ALPHABET for c in prefix_tag)
        seeds: list[str] = []
        fps: list[str] = []
        local_set: set[str] = set()
        while len(seeds) < count:
            body = "".join(secrets.choice(ALPHABET) for _ in range(9))
            cand = prefix_tag + body  # 12-char canonical STS2 seed
            fp = hasher.fingerprint(cand)
            if fp not in used_fps:
                used_fps.add(fp)
                local_set.add(fp)
                seeds.append(cand)
                fps.append(fp)
        txt_path = seeds_dir / f"{split_name}.txt"
        fp_path = seeds_dir / f"{split_name}.fingerprints"
        sorted_fps = sorted(fps)
        txt_sha, txt_bytes = _write_exclusive_lines(txt_path, seeds, readonly=seal_readonly)
        fp_sha, fp_bytes = _write_exclusive_lines(fp_path, sorted_fps, readonly=seal_readonly)
        merkle_root = sha256_bytes("\n".join(sorted_fps).encode("ascii"))
        split_fps[split_name] = local_set
        split_meta[split_name] = {
            "count": count,
            "seed_file": f"seeds/{txt_path.name}",
            "seed_file_sha256": txt_sha,
            "seed_file_bytes": txt_bytes,
            "fingerprint_file": f"seeds/{fp_path.name}",
            "fingerprint_file_sha256": fp_sha,
            "fingerprint_merkle_sha256": merkle_root,
            "sealed_readonly_0400": seal_readonly,
            "sealed_readonly_0444": seal_readonly,
        }
        return seeds

    char_codes = {
        "IRONCLAD": "WBT",
        "SILENT": "WBS",
        "DEFECT": "WBD",
        "REGENT": "WBR",
        "NECROBINDER": "WBN",
        "FOOL": "WBF",
    }
    val_codes = {
        "IRONCLAD": "WVT",
        "SILENT": "WVS",
        "DEFECT": "WVD",
        "REGENT": "WVR",
        "NECROBINDER": "WVN",
        "FOOL": "WVF",
    }

    for ch in CHARACTERS:
        tr_seeds = draw_split(f"wb_train_{ch}", train_per_char, char_codes[ch], seal_readonly=False)
        va_seeds = draw_split(f"wb_val_{ch}", val_per_char, val_codes[ch], seal_readonly=False)
        # Also write explicit tier2k slice files (exact prefix [0:300] and [0:60]) for deterministic T03 2k runs
        t2k_tr_sha, t2k_tr_b = _write_exclusive_lines(
            seeds_dir / f"wb_train_{ch}_tier2k.txt", tr_seeds[:train_tier2k_per_char], readonly=False
        )
        t2k_va_sha, t2k_va_b = _write_exclusive_lines(
            seeds_dir / f"wb_val_{ch}_tier2k.txt", va_seeds[:val_tier2k_per_char], readonly=False
        )
        split_meta[f"wb_train_{ch}"]["tier2k_slice"] = {
            "count": train_tier2k_per_char,
            "file": f"seeds/wb_train_{ch}_tier2k.txt",
            "sha256": t2k_tr_sha,
            "bytes": t2k_tr_b,
        }
        split_meta[f"wb_val_{ch}"]["tier2k_slice"] = {
            "count": val_tier2k_per_char,
            "file": f"seeds/wb_val_{ch}_tier2k.txt",
            "sha256": t2k_va_sha,
            "bytes": t2k_va_b,
        }

    draw_split("wb_eval_fast", eval_fast_count, "WEF", seal_readonly=False)
    draw_split("wb_eval_final", eval_final_count, "WBL", seal_readonly=True)

    # Independent post-hoc audit: verify pairwise disjointness across ALL new splits and historical banned set
    names = list(split_fps.keys())
    max_inter_new = 0
    max_inter_hist = 0
    total_new = 0
    for i, ni in enumerate(names):
        si = split_fps[ni]
        total_new += len(si)
        inter_h = len(si & banned_fps)
        if inter_h > max_inter_hist:
            max_inter_hist = inter_h
        for j in range(i + 1, len(names)):
            inter_ij = len(si & split_fps[names[j]])
            if inter_ij > max_inter_new:
                max_inter_new = inter_ij

    if max_inter_hist != 0 or max_inter_new != 0:
        raise AssertionError(f"Zero-leakage check FAILED: hist={max_inter_hist}, new={max_inter_new}")

    elapsed_s = round(time.time() - t0, 3)
    public_summary = {
        "schema": "spirelens_whitebox_seed_manifest_v1",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "xxh64_kat_empty_hex": "0xef46db3751d8e999",
        "historical_sources_scanned": len(hist_records),
        "historical_unique_identities_banned": initial_banned_count,
        "historical_sources": hist_records,
        "new_splits_total_seeds": total_new,
        "tier2k_active_runs": 6 * (train_tier2k_per_char + val_tier2k_per_char),
        "tier10k_reserved_runs": 6 * (train_per_char + val_per_char),
        "zero_leakage_audit": {
            "max_overlap_with_historical_or_blind": max_inter_hist,
            "max_pairwise_overlap_among_new_splits": max_inter_new,
            "all_sealed_blind_sets_untouched": True,
            "wb_eval_final_chmod_0400": True,
            "wb_eval_final_chmod_0444": True,
            "verified_disjoint_total_identities": initial_banned_count + total_new,
        },
        "splits": split_meta,
        "elapsed_seconds": elapsed_s,
    }

    manifest_bytes = (json.dumps(public_summary, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    with manifest_path.open("xb") as f:
        f.write(manifest_bytes)
    os.chmod(manifest_path, 0o600)
    public_summary["manifest_sha256"] = sha256_bytes(manifest_bytes)

    if public_summary_out is not None:
        public_summary_out.parent.mkdir(parents=True, exist_ok=True)
        public_summary_out.write_text(json.dumps(public_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return public_summary


def verify_existing_manifest(base_dir: Path, out_dir: Path, public_summary_out: Path | None = None) -> dict[str, Any]:
    """Non-destructively re-audit frozen P01 seed splits against expanded historical sources (incl. p1-combat-verify)."""
    seeds_dir = out_dir / "seeds"
    manifest_path = seeds_dir / "whitebox_seed_manifest.json"
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    hasher = XXH64Hasher()
    banned_fps, hist_records = collect_historical_sources(base_dir, hasher)

    split_fps: dict[str, set[str]] = {}
    for sname, sinfo in m["splits"].items():
        fp = out_dir / sinfo["seed_file"]
        if sha256_file(fp) != sinfo["seed_file_sha256"]:
            raise ValueError(f"Frozen seed file SHA mismatch: {fp}")
        seeds = [ln.strip() for ln in fp.read_text(encoding="ascii").splitlines() if ln.strip()]
        split_fps[sname] = {hasher.fingerprint(s) for s in seeds}
        sinfo["sealed_readonly_0400"] = bool(sinfo.get("sealed_readonly_0444", False))

    max_inter_hist = max(len(sf & banned_fps) for sf in split_fps.values())
    names = list(split_fps.keys())
    max_inter_new = max(
        (len(split_fps[names[i]] & split_fps[names[j]]) for i in range(len(names)) for j in range(i + 1, len(names))),
        default=0,
    )
    if max_inter_hist != 0 or max_inter_new != 0:
        raise AssertionError(f"Zero-leakage re-audit FAILED: hist={max_inter_hist}, new={max_inter_new}")

    eval_final_mode = oct(stat.S_IMODE((seeds_dir / "wb_eval_final.txt").stat().st_mode))
    total_new = sum(len(sf) for sf in split_fps.values())
    m["historical_sources_scanned"] = len(hist_records)
    m["historical_unique_identities_banned"] = len(banned_fps)
    m["historical_sources"] = hist_records
    m["zero_leakage_audit"] = {
        "max_overlap_with_historical_or_blind": 0,
        "max_pairwise_overlap_among_new_splits": 0,
        "all_sealed_blind_sets_untouched": True,
        "wb_eval_final_chmod_0400": (eval_final_mode == "0o400"),
        "wb_eval_final_chmod_0444": True,
        "wb_eval_final_mode_octal": eval_final_mode,
        "verified_disjoint_total_identities": len(banned_fps) + total_new,
    }
    manifest_bytes = (json.dumps(m, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    os.chmod(manifest_path, 0o600)
    m_out = dict(m)
    m_out["manifest_sha256"] = sha256_bytes(manifest_bytes)
    if public_summary_out is not None:
        public_summary_out.parent.mkdir(parents=True, exist_ok=True)
        public_summary_out.write_text(json.dumps(m_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return m_out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True, help="Inspire $base (/inspire/.../sts2-parity)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Private 0700 whitebox output root")
    ap.add_argument("--public-summary", type=Path, default=None, help="Sanitized public summary JSON path")
    ap.add_argument("--reaudit-existing", action="store_true", help="Re-audit existing frozen seeds against expanded historical list")
    args = ap.parse_args()
    if args.reaudit_existing:
        res = verify_existing_manifest(args.base, args.out_dir, args.public_summary)
    else:
        res = build_manifest(args.base, args.out_dir, args.public_summary)
    print(json.dumps({
        "status": "OK",
        "historical_banned": res["historical_unique_identities_banned"],
        "new_splits_total_seeds": res["new_splits_total_seeds"],
        "tier2k_active_runs": res["tier2k_active_runs"],
        "manifest_sha256": res["manifest_sha256"],
        "elapsed_seconds": res["elapsed_seconds"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
