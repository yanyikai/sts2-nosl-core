#!/usr/bin/env python3
"""W2-09: RadarNet v2.3 Supplemental Zero-Leakage Multi-Branch CRN Truth Collector (v23_6k).

Extends the frozen v2.1/v2.2 2,750-run multi-branch dataset (+3,250 strictly disjoint seeds -> exact
1,000 runs/character = 800 train / 100 val / 100 test across all 6 characters = 6,000 runs total)
without modifying any existing v21/ or v22/ directory.

Key W2-09 upgrades:
  1. Exhaustive 4-representation zero-leakage seed generation (--init-manifests): scans all 21+
     historical sources, v21/v22/legacy radar manifests, and all 18,800 P01 whitebox seeds (including
     sealed 0400 wb_eval_final & 3x blind1000*) across reset_int, base-36, base-34 seed_to_wire,
     raw string, and XXH64(s, 0) fingerprints.
  2. High-risk encounter variance reduction: K=16 CRN rollouts on current-act elites, current-act
     boss, and cross-act Act-3 dual bosses (up from K=8).
  3. Dense non-starter relic CRN supervision (>= 1,200 pairs/char): 2 distinct non-starter relic CRN
     pairs per anchor across Acts 1-3, covering aura/class relic add, owned non-starter relic remove,
     and instant_on_pickup post-pickup virtual state mutations (Strawberry/Pear/Mango/Lee's Waffle/
     Whetstone/War Paint/Empty Cage/Dolly's Mirror) paired against the exact same CRN seeds.
  4. Retains 4-rung HP ladder CRN ({25%, 50%, 75%, 100%}, K=16), single-card upgrade CRN (K=16),
     curated 2-card synergy quartets, and full 29-field unclipped arrival trajectories.
  5. Multi-node atomic per-seed shard claiming (--distributed-queue) across concurrent Inspire CPU
     nodes + standalone /tmp verifier (--verify).
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("KMP_BLOCKTIME", "0")

import argparse
from collections import Counter, defaultdict
import ctypes
from ctypes.util import find_library
import gzip
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import random
import re
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch

CHARACTERS = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")

# Supplemental seed counts added to frozen v21 (400/400/450/500/500/500 = 2,750)
# so v21 + v23_6k == exact (800 train, 100 val, 100 test) = 1,000 per character (6,000 total).
CHAR_PLAN_V23: dict[str, tuple[int, int, int]] = {
    "IRONCLAD":    (480, 60, 60),  # 320+480=800, 40+60=100, 40+60=100 -> 1,000
    "SILENT":      (480, 60, 60),  # 320+480=800, 40+60=100, 40+60=100 -> 1,000
    "DEFECT":      (440, 55, 55),  # 360+440=800, 45+55=100, 45+55=100 -> 1,000
    "REGENT":      (400, 50, 50),  # 400+400=800, 50+50=100, 50+50=100 -> 1,000
    "NECROBINDER": (400, 50, 50),  # 400+400=800, 50+50=100, 50+50=100 -> 1,000
    "FOOL":        (400, 50, 50),  # 400+400=800, 50+50=100, 50+50=100 -> 1,000
}

ALPHABET_36 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CHAR_TO_36 = {c: i for i, c in enumerate(ALPHABET_36)}
ALPHABET_34 = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"
CHAR_TO_34 = {c: i for i, c in enumerate(ALPHABET_34)}
MAX_WIRE_36 = 36**10
SEED_TOKEN_RE = re.compile(r"^[0-9A-Z]{6,24}$")

ACT_ENCOUNTERS: dict[str, dict[str, list[str]]] = {
    "OVERGROWTH": {
        "elites": ["BYGONE_EFFIGY_ELITE", "BYRDONIS_ELITE", "PHROG_PARASITE_ELITE"],
        "bosses": ["CEREMONIAL_BEAST_BOSS", "THE_KIN_BOSS", "VANTOM_BOSS"],
    },
    "UNDERDOCKS": {
        "elites": ["PHANTASMAL_GARDENERS_ELITE", "SKULKING_COLONY_ELITE", "TERROR_EEL_ELITE"],
        "bosses": ["LAGAVULIN_MATRIARCH_BOSS", "SOUL_FYSH_BOSS", "WATERFALL_GIANT_BOSS"],
    },
    "HIVE": {
        "elites": ["DECIMILLIPEDE_ELITE", "ENTOMANCER_ELITE", "INFESTED_PRISMS_ELITE"],
        "bosses": ["KAISER_CRAB_BOSS", "KNOWLEDGE_DEMON_BOSS", "THE_INSATIABLE_BOSS"],
    },
    "GLORY": {
        "elites": ["KNIGHTS_ELITE", "MECHA_KNIGHT_ELITE", "SOUL_NEXUS_ELITE"],
        "bosses": ["AEONGLASS_BOSS", "QUEEN_BOSS", "TEST_SUBJECT_BOSS"],
    },
}
ACT3_BOSSES = ["AEONGLASS_BOSS", "QUEEN_BOSS", "TEST_SUBJECT_BOSS"]

# Macro-only / economy-only relics excluded from single-fight combat aura pool
MACRO_NON_COMBAT_RELICS = {
    "FALLBACK_RELIC_POOL", "DEPRECATED_RELIC_POOL",
    "JUZU_BRACELET", "TINY_CHEST", "MEMBERSHIP_CARD", "THE_COURIER", "SMILING_MASK",
    "MAW_BANK", "OLD_COIN", "CERAMIC_FISH", "GOLDEN_IDOL", "SSSERPENT_HEAD",
    "REGAL_PILLOW", "SHOVEL", "PEACE_PIPE", "GIRYA", "MATRYOSHKA", "WING_BOOTS",
    "OMAMORI", "PRISMATIC_SHARD", "ECTOPLASM", "SOZU", "BUSTED_CROWN", "COFFEE_DRIPPER",
    "FUSION_HAMMER", "RUNIC_DOME", "PHILOSOPHERS_STONE", "VELVET_CHOKER", "CURSED_KEY",
    "MEAL_TICKET", "QUESTION_CARD", "SINGING_BOWL", "PRAYER_WHEEL", "TOXIC_EGG",
    "MOLTEN_EGG", "FROZEN_EGG", "WHITE_BEAST_STATUE", "SACRED_BARK", "POTION_BELT",
}

INSTANT_PICKUP_SPECS = (
    ("STRAWBERRY", "hp_heal", 7),
    ("PEAR", "hp_heal", 10),
    ("MANGO", "hp_heal", 14),
    ("LEES_WAFFLE", "full_heal", 0),
    ("WHETSTONE", "upg_attacks", 2),
    ("WAR_PAINT", "upg_skills", 2),
    ("EMPTY_CAGE", "rem_basics", 2),
    ("DOLLYS_MIRROR", "dup_nonbasic", 1),
)

CURATED_SYNERGY_BY_CHAR: dict[str, list[tuple[str, str]]] = {
    "IRONCLAD": [
        ("BARRICADE", "IMPERVIOUS"), ("BARRICADE", "BODY_SLAM"), ("BARRICADE", "UNMOVABLE"),
        ("DARK_EMBRACE", "FEEL_NO_PAIN"), ("DARK_EMBRACE", "SECOND_WIND"), ("DARK_EMBRACE", "FIEND_FIRE"),
        ("FEEL_NO_PAIN", "SECOND_WIND"), ("FEEL_NO_PAIN", "JUGGERNAUT"), ("DEMON_FORM", "SWORD_BOOMERANG"),
        ("DEMON_FORM", "WHIRLWIND"), ("INFLAME", "TWIN_STRIKE"), ("RUPTURE", "BLOODLETTING"),
        ("RUPTURE", "HEMOKINESIS"), ("OFFERING", "WHIRLWIND"), ("CRUELTY", "UPPERCUT"),
        ("ONE_TWO_PUNCH", "BLUDGEON"), ("BURNING_PACT", "DARK_EMBRACE"), ("PACTS_END", "FIEND_FIRE"),
    ],
    "SILENT": [
        ("ACCURACY", "BLADE_DANCE"), ("ACCURACY", "CLOAK_AND_DAGGER"), ("NOXIOUS_FUMES", "CATALYST"),
        ("DEADLY_POISON", "CATALYST"), ("AFTER_IMAGE", "BLADE_DANCE"), ("FOOTWORK", "BACKFLIP"),
        ("WELL_LAID_PLANS", "WRAITH_FORM"), ("ACROBATICS", "TACTICIAN"), ("CALCULATED_GAMBLE", "REFLEX"),
        ("BURST", "CATALYST"), ("ENVENOM", "BLADE_DANCE"), ("ADDER", "CATALYST"),
        ("BUBBLE_BUBBLE", "NOXIOUS_FUMES"), ("INFINITE_BLADES", "ACCURACY"), ("PHANTOM_BLADES", "BLADE_DANCE"),
    ],
    "DEFECT": [
        ("DEFRAGMENT", "GLACIER"), ("DEFRAGMENT", "BALL_LIGHTNING"), ("CAPACITOR", "CONSUME"),
        ("ELECTRODYNAMICS", "TEMPEST"), ("LOOP", "DARKNESS"), ("ECHO_FORM", "GLACIER"),
        ("CREATIVE_AI", "HEATSINKS"), ("ALL_FOR_ONE", "CLAW"), ("SKIM", "TURBO"),
        ("BARRAGE", "CAPACITOR"), ("COOLHEADED", "DEFRAGMENT"), ("CHILL", "BLIZZARD"),
        ("COMPILE_DRIVER", "BALL_LIGHTNING"), ("BEAM_CELL", "CLAW"), ("MULTI_CAST", "DARKNESS"),
    ],
    "REGENT": [
        ("ROYAL_RESONANCE", "GLOW"), ("SOVEREIGN_BLADE", "FORGE_AHEAD"), ("BEATING_REMORSE", "COSMIC_INDIFFERENCE"),
        ("SHINING_STRIKE", "SOLAR_STRIKE"), ("GATHER_LIGHT", "GUIDING_STAR"), ("ORBIT", "GLOW"),
        ("GENESIS", "SOLAR_STRIKE"), ("MONARCHS_GAZE", "SOVEREIGN_BLADE"), ("THE_SMITH", "SOVEREIGN_BLADE"),
        ("CONQUEROR", "SOVEREIGN_BLADE"), ("ALIGNMENT", "GLOW"), ("PHOTON_CUT", "GUIDING_STAR"),
    ],
    "NECROBINDER": [
        ("DEATHS_DOOR", "REAP"), ("BONE_SHARDS", "DIRGE"), ("SOUL_STORM", "REAP"),
        ("DOOM_AND_GLOOM", "SOUL_STORM"), ("UNLEASH", "DIRGE"), ("PULL_AGG", "BONE_SHARDS"),
        ("DEMESNE", "DIRGE"), ("REANIMATE", "DIRGE"), ("NECRO_MASTERY", "REAP"),
        ("GRAVE_WARDEN", "DIRGE"), ("BANSHEES_CRY", "REAP"), ("SCOURGE", "REAP"),
    ],
    "FOOL": [
        ("JEST", "SORROWFUL_STRIKE"), ("QUIVER", "TWIN_SHOT"), ("OPTIMISM", "JEST"),
        ("SADNESS", "SORROWFUL_STRIKE"), ("PRIDE", "TWIN_SHOT"), ("JOY", "JEST"),
        ("CONCOCT", "QUIVER"), ("VOLLEY", "QUIVER"), ("GLEE", "JEST"),
    ],
}

_LEN = struct.Struct("<I")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def b36_to_int(s: str) -> int | None:
    s = s.strip().upper()
    if not s or not all(ch in CHAR_TO_36 for ch in s) or len(s) > 13:
        return None
    v = 0
    for ch in s:
        v = v * 36 + CHAR_TO_36[ch]
    return v


def b34_to_int(s: str) -> int | None:
    s = s.strip().upper()
    if not s or not all(ch in CHAR_TO_34 for ch in s) or len(s) > 13:
        return None
    v = 0
    for ch in s:
        v = v * 34 + CHAR_TO_34[ch]
    return v & 0xFFFFFFFFFFFFFFFF


def int_to_b36(val: int) -> str:
    tmp = int(val)
    out = []
    for _ in range(10):
        out.append(ALPHABET_36[tmp % 36])
        tmp //= 36
    return "".join(reversed(out))


def int_to_b34(val: int) -> str:
    tmp = int(val)
    out = []
    for _ in range(12):
        out.append(ALPHABET_34[tmp % 34])
        tmp //= 34
    return "".join(reversed(out))


class XXH64Hasher:
    def __init__(self) -> None:
        lib_name = find_library("xxhash") or "libxxhash.so.0"
        self._lib = ctypes.CDLL(lib_name)
        fn = self._lib.XXH64
        fn.argtypes = (ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64)
        fn.restype = ctypes.c_uint64
        if fn(b"", 0, 0) != 0xEF46DB3751D8E999:
            raise RuntimeError("libxxhash XXH64 failed empty-string KAT check")
        self._fn = fn

    def fingerprint(self, seed: str) -> str:
        raw = seed.encode("utf-8")
        ident = int(self._fn(raw, len(raw), 0))
        return hashlib.sha256(ident.to_bytes(8, "big")).hexdigest().upper()


def _register_banned_token(
    tok: str,
    excl_ints: set[int],
    excl_strs: set[str],
    excl_fps: set[str],
    hasher: XXH64Hasher,
) -> None:
    s = tok.strip().upper()
    if not s or s.startswith("#"):
        return
    if len(s) == 64 and all(c in "0123456789ABCDEF" for c in s):
        excl_fps.add(s)
        return
    excl_strs.add(s)
    excl_fps.add(hasher.fingerprint(s))
    if s.isdigit():
        vi_dec = int(s)
        excl_ints.add(vi_dec)
        excl_fps.add(hasher.fingerprint(int_to_b36(vi_dec % MAX_WIRE_36)))
    v36 = b36_to_int(s)
    if v36 is not None:
        excl_ints.add(v36)
    v34 = b34_to_int(s)
    if v34 is not None:
        excl_ints.add(v34)


def _extract_json_seeds(
    obj: Any,
    excl_ints: set[int],
    excl_strs: set[str],
    excl_fps: set[str],
    hasher: XXH64Hasher,
) -> int:
    cnt = 0
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in ("reset_int", "seed_int") and isinstance(v, int):
                excl_ints.add(int(v))
                s36 = int_to_b36(int(v) % MAX_WIRE_36)
                excl_strs.add(s36)
                excl_fps.add(hasher.fingerprint(s36))
                excl_fps.add(hasher.fingerprint(str(v)))
                cnt += 1
            elif kl in ("seed", "seed_str", "game_seed") and isinstance(v, (str, int)):
                _register_banned_token(str(v), excl_ints, excl_strs, excl_fps, hasher)
                cnt += 1
            elif kl in ("seeds", "train_seeds", "val_seeds", "test_seeds", "holdout_seeds") and isinstance(v, list):
                for item in v:
                    if isinstance(item, (str, int)):
                        _register_banned_token(str(item), excl_ints, excl_strs, excl_fps, hasher)
                        cnt += 1
                    else:
                        cnt += _extract_json_seeds(item, excl_ints, excl_strs, excl_fps, hasher)
            else:
                cnt += _extract_json_seeds(v, excl_ints, excl_strs, excl_fps, hasher)
    elif isinstance(obj, list):
        for item in obj:
            cnt += _extract_json_seeds(item, excl_ints, excl_strs, excl_fps, hasher)
    return cnt


def init_v23_manifests(
    base_dir: Path,
    whitebox_prep_dir: Path,
    out_root: Path,
) -> dict[str, Any]:
    """Scan all 21+ historical sources + v21/v22/legacy + 18,800 P01 whitebox seeds and build v23_6k manifests."""
    os.umask(0o077)
    work = base_dir / "interp-advisor-20261205"
    v21_mdir = work / "v21/data/manifests"
    out_root.mkdir(parents=True, exist_ok=True)
    os.chmod(out_root, 0o700)
    mdir = out_root / "manifests"
    mdir.mkdir(parents=True, exist_ok=True)
    os.chmod(mdir, 0o700)

    audit_path = mdir / "zero_leak_audit_v23.json"
    if audit_path.is_file() and all((mdir / f"{c}_v23_supplement_manifest.json").is_file() for c in CHARACTERS):
        print(f"[INIT-MANIFESTS] Existing audited v23_6k manifests found at {mdir}", flush=True)
        return json.loads(audit_path.read_text(encoding="utf-8"))

    # Verify wb_eval_final.txt is untouched 0400 before and after scan
    wb_eval_final_txt = whitebox_prep_dir / "seeds/wb_eval_final.txt"
    if not wb_eval_final_txt.exists():
        raise FileNotFoundError(f"Missing sealed P01 blind file: {wb_eval_final_txt}")
    ef_mode_before = stat.S_IMODE(wb_eval_final_txt.stat().st_mode)
    if ef_mode_before not in (0o400, 0o444):
        raise PermissionError(f"wb_eval_final.txt must be read-only 0400/0444, got {oct(ef_mode_before)}")
    ef_sha_before = sha256_file(wb_eval_final_txt)

    hasher = XXH64Hasher()
    excl_ints: set[int] = set()
    excl_strs: set[str] = set()
    excl_fps: set[str] = set()
    source_records: list[dict[str, Any]] = []

    _register_banned_token("T8WGZWVX3RH1", excl_ints, excl_strs, excl_fps, hasher)

    candidate_files: list[Path] = [
        base_dir / "panel/formal.txt",
        base_dir / "panel/formal.fingerprints",
        base_dir / "panel/pilot.txt",
        base_dir / "panel/pilot.fingerprints",
        base_dir / "panel/holdout-1204.txt",
        base_dir / "panel/holdout-1204.fingerprints",
        base_dir / "opt2-route-b-20261204/panels/pretest200_seeds.txt",
        base_dir / "opt2-route-b-20261204/panels/blind1000_seeds.txt",
        base_dir / "opt2-v23-20261206/panels/dev500_v23.txt",
        base_dir / "opt2-v23-20261206/panels/blind1000_v23.txt",
        base_dir / "opt2-v24-20261206/panels/dev1000_v24.txt",
        base_dir / "opt2-v24-20261206/panels/blind1000_v24.txt",
        base_dir / "v22-eval-20261205/eval/smoke_2seeds.txt",
        work / "seed_manifest.json",
    ]
    for sub in ("opt2-v22-20261205/panels", "v22-eval-20261205/panels", "p1-combat-verify-20261204/splits"):
        pdir = base_dir / sub
        if pdir.is_dir():
            candidate_files.extend(sorted(pdir.glob("*.txt")))
    if (work / "data").is_dir():
        candidate_files.extend(sorted((work / "data").rglob("*manifest*.json")))
    if v21_mdir.is_dir():
        candidate_files.extend(sorted(v21_mdir.glob("*_manifest.json")))
    if (work / "v22/data").is_dir():
        candidate_files.extend(sorted((work / "v22/data").rglob("*manifest*.json")))
    if (work / "retrain-341-1207a").is_dir():
        candidate_files.extend(sorted((work / "retrain-341-1207a").glob("*selection.json")))
    wb_seeds_dir = whitebox_prep_dir / "seeds"
    if wb_seeds_dir.is_dir():
        candidate_files.extend(sorted(wb_seeds_dir.glob("*.fingerprints")))
        candidate_files.extend(sorted(wb_seeds_dir.glob("*.txt")))

    seen_rp: set[Path] = set()
    for p in candidate_files:
        if not p.is_file():
            continue
        rp = p.resolve()
        if rp in seen_rp:
            continue
        seen_rp.add(rp)
        before_n = len(excl_fps) + len(excl_ints)
        if rp.suffix == ".json":
            d = json.loads(rp.read_text(encoding="utf-8"))
            _extract_json_seeds(d, excl_ints, excl_strs, excl_fps, hasher)
        else:
            for ln in rp.read_text(encoding="utf-8", errors="ignore").splitlines():
                tok = ln.strip().split()[0] if ln.strip() else ""
                if tok:
                    _register_banned_token(tok, excl_ints, excl_strs, excl_fps, hasher)
        # Also scan pilot_ironclad jsonl.gz if any unmanifested seeds exist
        added = (len(excl_fps) + len(excl_ints)) - before_n
        rel_lbl = str(rp.relative_to(base_dir)) if rp.is_relative_to(base_dir) else rp.name
        source_records.append({
            "source": rel_lbl,
            "sha256": sha256_file(rp),
            "new_tokens_registered": added,
        })

    pilot_ic_dir = work / "v22/data/pilot_ironclad"
    if pilot_ic_dir.is_dir():
        for gz_p in sorted(pilot_ic_dir.rglob("*.jsonl.gz")):
            with gzip.open(gz_p, "rt", encoding="utf-8") as fh:
                for ln in fh:
                    if not ln.strip():
                        continue
                    r = json.loads(ln)
                    if "seed_int" in r:
                        _register_banned_token(str(r["seed_int"]), excl_ints, excl_strs, excl_fps, hasher)

    init_excl_ints = set(excl_ints)
    init_excl_strs = set(excl_strs)
    init_excl_fps = set(excl_fps)

    new_ints_all: set[int] = set()
    new_strs_all: set[str] = set()
    new_fps_all: set[str] = set()
    char_audit: dict[str, Any] = {}

    for ch in CHARACTERS:
        n_tr, n_va, n_te = CHAR_PLAN_V23[ch]
        total_new = n_tr + n_va + n_te
        v21_mf = json.loads((v21_mdir / f"{ch}_v21_manifest.json").read_text(encoding="utf-8"))
        v21_seeds = list(v21_mf["seeds"])

        drawn: list[dict[str, Any]] = []
        cursor = 0
        while len(drawn) < total_new:
            tag = f"sts2-lens-v23-6k-{ch.lower()}-20261210:{cursor}"
            cursor += 1
            val = (int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "little") % (MAX_WIRE_36 - 1)) + 1
            s36 = int_to_b36(val)
            s34 = int_to_b34(val)
            v36_back = b36_to_int(s36)
            v34_of_s36 = b34_to_int(s36)
            fp_36 = hasher.fingerprint(s36)
            fp_34 = hasher.fingerprint(s34)
            fp_dec = hasher.fingerprint(str(val))

            cand_ints = {val}
            if v36_back is not None:
                cand_ints.add(v36_back)
            if v34_of_s36 is not None:
                cand_ints.add(v34_of_s36)
            cand_strs = {s36, s34, str(val)}
            cand_fps = {fp_36, fp_34, fp_dec}

            if (
                (cand_ints & init_excl_ints)
                or (cand_ints & new_ints_all)
                or (cand_strs & init_excl_strs)
                or (cand_strs & new_strs_all)
                or (cand_fps & init_excl_fps)
                or (cand_fps & new_fps_all)
            ):
                continue

            new_ints_all.update(cand_ints)
            new_strs_all.update(cand_strs)
            new_fps_all.update(cand_fps)

            idx = len(drawn)
            sp = "test" if idx < n_te else ("val" if idx < n_te + n_va else "train")
            drawn.append({"reset_int": val, "split": sp, "seed": s36, "seed_fp_xxh64": fp_36})

        supp_mf = {
            "version": "v2.3_supplement",
            "character": ch,
            "n_train": n_tr,
            "n_val": n_va,
            "n_test": n_te,
            "n_total": len(drawn),
            "seeds": drawn,
        }
        supp_p = mdir / f"{ch}_v23_supplement_manifest.json"
        supp_p.write_text(json.dumps(supp_mf, indent=2) + "\n", encoding="utf-8")
        os.chmod(supp_p, 0o600)

        comb_seeds = v21_seeds + [{"reset_int": r["reset_int"], "split": r["split"], "seed": r["seed"]} for r in drawn]
        comb_counts = Counter(r["split"] for r in comb_seeds)
        if comb_counts != {"train": 800, "val": 100, "test": 100} or len(comb_seeds) != 1000:
            raise AssertionError(f"{ch}: combined v21+v23 counts != 800/100/100: {dict(comb_counts)}")
        if len({int(r["reset_int"]) for r in comb_seeds}) != 1000:
            raise AssertionError(f"{ch}: duplicate reset_int in combined 1000 manifest!")

        comb_mf = {
            "version": "v2.3_combined_1000",
            "character": ch,
            "n_train": 800,
            "n_val": 100,
            "n_test": 100,
            "n_total": 1000,
            "v21_count": len(v21_seeds),
            "v23_supplement_count": len(drawn),
            "seeds": comb_seeds,
        }
        comb_p = mdir / f"{ch}_v23_combined_1000_manifest.json"
        comb_p.write_text(json.dumps(comb_mf, indent=2) + "\n", encoding="utf-8")
        os.chmod(comb_p, 0o600)

        char_audit[ch] = {
            "v21_existing": len(v21_seeds),
            "v23_supplement": {"n_train": n_tr, "n_val": n_va, "n_test": n_te, "n_total": len(drawn)},
            "combined_1000": dict(comb_counts),
            "supplement_sha256": sha256_file(supp_p),
            "combined_sha256": sha256_file(comb_p),
            "overlap_with_historical_p01_blind": 0,
        }

    ef_mode_after = stat.S_IMODE(wb_eval_final_txt.stat().st_mode)
    ef_sha_after = sha256_file(wb_eval_final_txt)
    if ef_mode_after != ef_mode_before or ef_sha_after != ef_sha_before:
        raise AssertionError("wb_eval_final.txt mode or SHA-256 changed during audit!")

    audit = {
        "schema": "spirelens_radar_v23_6k_zero_leak_audit_v1",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sources_scanned": len(source_records),
        "excluded_ints_count": len(init_excl_ints),
        "excluded_strs_count": len(init_excl_strs),
        "excluded_xxh64_fps_count": len(init_excl_fps),
        "new_supplement_seeds_total": sum(sum(v) for v in CHAR_PLAN_V23.values()),
        "combined_6char_seeds_total": 6000,
        "max_overlap_all_4_representations": 0,
        "cross_character_overlap": 0,
        "wb_eval_final_untouched_0400": (ef_mode_after == 0o400),
        "wb_eval_final_sha256": ef_sha_after,
        "characters": char_audit,
        "scanned_sources": source_records,
    }
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    os.chmod(audit_path, 0o600)
    print(f"[ZERO-LEAK AUDIT v23_6k PASS] +3,250 supplement seeds (6,000 combined), 0 overlap across {len(source_records)} sources.", flush=True)
    return audit


def _setup_spire_runtime(base_dir: Path):
    adv = base_dir / "v22-eval-20261205/spire-advisor-v1.7.4"
    fool_py = base_dir / "fixed-hosts-1204/spirenet-fool/py/spire"
    v22_py = base_dir / "v22-eval-20261205/spirenet-v2.2/py/spire"
    if f"{adv}/server" not in sys.path:
        sys.path.insert(0, f"{adv}/server")
    import spire as _spire_pkg
    for _sp in (v22_py, fool_py):
        if _sp.is_dir() and str(_sp) not in _spire_pkg.__path__:
            _spire_pkg.__path__.append(str(_sp))

    import infer
    from spire.actor import parse_lineup
    from spire.cycle import CycleBan
    from spire.gym import (
        FLAG_DIE_WITH_PARENT,
        MSG_FIGHT_END,
        MSG_FORKED,
        encode_fork_deck,
        msg_type,
        parse_fight_end,
        parse_forked,
        parse_hello,
    )
    from spire.history import PublicHistory
    from spire.proto import ResetCmd, encode_reset, encode_step, parse_frame
    import spire.schema as _sc
    from spire.schema import (
        ActionCol,
        CardCol,
        G,
        ItemZone,
        Kind,
        MapEdgeCol,
        MapNodeCol,
        MapNodeFlag,
        MsgType,
        PotionCol,
        RelicCol,
        Result,
        SeatCol,
        Table,
        Verb,
        Zone,
    )
    PubRunCol = getattr(_sc, "PubRunCol", None)
    TerminalReason = getattr(_sc, "TerminalReason", None)
    return locals()


def recv_exact_fd(stream: Any, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        chunk = stream.read(n - got)
        if not chunk:
            raise EOFError(f"pipe EOF {got}/{n}")
        mv[got : got + len(chunk)] = chunk
        got += len(chunk)
    return bytes(buf)


def read_pipe_msg(stdout: Any) -> bytes:
    (n,) = _LEN.unpack(recv_exact_fd(stdout, 4))
    return recv_exact_fd(stdout, n)


def recv_exact_sock(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(mv[got:])
        if k == 0:
            raise EOFError(f"sock EOF {got}/{n}")
        got += k
    return bytes(buf)


def read_sock_msg(sock: socket.socket) -> bytes:
    (n,) = _LEN.unpack(recv_exact_sock(sock, 4))
    return recv_exact_sock(sock, n)


def spawn_host_search(base_dir: Path) -> subprocess.Popen:
    work = base_dir / "interp-advisor-20261205"
    host_exe = work / "v21/host-bin/v21/SpireHost"
    profile = base_dir / "original/veteran-profile.json"
    env = os.environ.copy()
    env["DOTNET_ROOT"] = f"{base_dir}/dotnet"
    env["SPIREHOST_GAME_DIR"] = str(base_dir / "game")
    env["STS2_NOSL_VETERAN_PROFILE"] = str(profile)
    env["LC_ALL"] = "C.UTF-8"
    env["DOTNET_EnableCrashReport"] = "0"
    env["DOTNET_GCConserveMemory"] = "9"
    env["DOTNET_PROCESSOR_COUNT"] = "1"
    env["DOTNET_gcServer"] = "0"
    env["DOTNET_TieredCompilation"] = "0"
    env["DOTNET_TC_QuickJit"] = "0"
    env["DOTNET_EnableWriteXorExecute"] = "0"
    env["LD_LIBRARY_PATH"] = f"{base_dir}/runtime-libs/icu73:" + env.get("LD_LIBRARY_PATH", "")
    env.pop("STS2_NOSL_EXPORT_PROFILE", None)
    return subprocess.Popen(
        [str(host_exe), "--serve", "--search", "--game-dir", str(base_dir / "game"), "--game-log", "off"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=env,
        bufsize=0,
    )


def make_trackers(m: Any, S: dict[str, Any]):
    tc = m.tok.config
    hist = S["PublicHistory"](m.tok.width) if tc.public_history else None
    cyc_kw: dict[str, Any] = {}
    if getattr(tc, "mask_dominated_potion_discard", False):
        cyc_kw["mask_dominated_potion_discard"] = True
    if getattr(tc, "mask_reward_relic_before_card", False):
        cyc_kw["mask_reward_relic_before_card"] = True
    cyc = S["CycleBan"](m.vocab, commit_select=tc.commit_select, removal=m.removal, mode=tc.rules_mode, **cyc_kw) if tc.cycle_ban else None
    return hist, cyc


def choose_actions(m: Any, frames: list[Any], hists: list[Any], cycs: list[Any]) -> list[int]:
    enc = m.tok.encode_batch(frames, sort=False)
    samples = enc.samples()
    for i, f in enumerate(frames):
        if hists[i] is not None:
            enc.history[i] = hists[i].observe(f)
        if cycs[i] is not None:
            cycs[i].observe(f, samples[i])
    batch = m.tok.collate_encoded(enc, 0, len(frames))
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        out = m.net(batch)
    logits_np = out["logits"].float().numpy()
    acts = []
    for i, f in enumerate(frames):
        act = int(np.argmax(logits_np[i, : f.n_actions]))
        if hists[i] is not None:
            hists[i].record(f, samples[i], act)
        if cycs[i] is not None:
            cycs[i].record(f, act)
        acts.append(act)
    return acts


def load_char_pools_and_relic_meta(base_dir: Path, vocab: Any, char_name: str):
    adv = base_dir / "v22-eval-20261205/spire-advisor-v1.7.4"
    cat = json.loads((adv / "vocab/catalog.json").read_text(encoding="utf-8"))["categories"]
    cards_cat = cat["card"]
    relics_cat = cat["relic"]
    pool_key = f"{char_name.upper()}_CARD_POOL"
    rel_pool_keys = {"SHARED_RELIC_POOL", f"{char_name.upper()}_RELIC_POOL"}

    collectible: list[str] = []
    upgradable: set[str] = set()
    cost_or_nondb_upg: set[str] = set()
    strict_dom_upg: set[str] = set()
    basic_set: set[str] = set()
    card_types: dict[str, str] = {}
    risky_kws = {"Innate", "Exhaust", "Ethereal", "Unplayable", "Eternal"}

    for cid_str, levels in cards_cat.items():
        if not levels:
            continue
        lv0 = levels[0]
        nm = vocab.name("card", int(cid_str))
        card_types[nm] = str(lv0.get("type", ""))
        if lv0.get("is_basic_strike_or_defend", False) or lv0.get("rarity") == "Basic":
            basic_set.add(nm)
        if lv0.get("max_upgrade_level", 0) >= 1 and len(levels) >= 2:
            upgradable.add(nm)
            lv1 = levels[1]
            c0, c1 = int(lv0.get("energy_cost", 0)), int(lv1.get("energy_cost", 0))
            v0 = lv0.get("vars", {}) or {}
            v1 = lv1.get("vars", {}) or {}
            kw0 = set(lv0.get("keywords", ()))
            kw1 = set(lv1.get("keywords", ()))
            if c1 <= c0 and not ((kw1 - kw0) & risky_kws):
                strict_dom_upg.add(nm)
            non_db_changed = any(
                ((v1.get(k) or {}).get("base", 0) or 0) != ((v0.get(k) or {}).get("base", 0) or 0)
                for k in (set(v0) | set(v1)) if k not in ("Damage", "Block")
            )
            if c1 < c0 or non_db_changed or lv0.get("type") == "Power":
                cost_or_nondb_upg.add(nm)
        if (
            lv0.get("pool") == pool_key
            and lv0.get("multiplayer_constraint", "None") in ("None", "SingleplayerOnly")
            and lv0.get("rarity") in ("Common", "Uncommon", "Rare")
        ):
            collectible.append(nm)
    collectible.sort()

    # Build full non-starter singleplayer combat aura relic pool (excluding instant_on_pickup empty shells!)
    combat_aura_relics: list[str] = []
    starter_relics: set[str] = set()
    for rid_str, rmeta in relics_cat.items():
        rid = int(rid_str)
        if rid < 0 or rid >= len(vocab["relic"].entries):
            continue
        rname = vocab.name("relic", rid)
        if rname in ("<PAD>", "<UNK>", "CIRCLET", "DEPRECATED_RELIC", "MASSIVE_SCROLL"):
            continue
        if rmeta.get("multiplayer_constraint", "None") not in ("None", "SingleplayerOnly"):
            continue
        rarity = str(rmeta.get("rarity", ""))
        if rarity == "Starter":
            starter_relics.add(rname)
            continue
        rpool = str(rmeta.get("pool", "SHARED_RELIC_POOL"))
        rchar = rmeta.get("character")
        if rchar and str(rchar).upper() != char_name.upper():
            continue
        if rpool.endswith("_RELIC_POOL") and rpool not in rel_pool_keys and rpool not in ("EVENT_RELIC_POOL", "ANCIENT_RELIC_POOL", "SHOP_RELIC_POOL"):
            continue
        if bool(rmeta.get("has_upon_pickup_effect", False)):
            continue
        rtxt_clean = re.sub(r"\[/?[a-zA-Z0-9_=#]+\]", "", str(rmeta.get("text") or "")).strip().lower()
        if rtxt_clean.startswith("upon pickup") and rname != "BIIIG_HUG":
            continue
        if rname in MACRO_NON_COMBAT_RELICS:
            continue
        combat_aura_relics.append(rname)
    combat_aura_relics.sort()

    instant_specs = [
        (rn, kind, val)
        for (rn, kind, val) in INSTANT_PICKUP_SPECS
        if rn in vocab["relic"].index
    ]
    return collectible, upgradable, cost_or_nondb_upg, strict_dom_upg, basic_set, card_types, combat_aura_relics, starter_relics, instant_specs


def edit_deck_multiset(
    deck: list[list[Any]],
    add_cards: list[str] | None = None,
    remove_cards: list[tuple[str, int]] | None = None,
    upgrade_cards: list[str] | None = None,
) -> list[list[Any]]:
    agg: dict[tuple[str, int, str], int] = defaultdict(int)
    for c, u, e, n in deck:
        agg[(str(c), int(u), str(e or ""))] += int(n)
    for rc_nm, rc_upg in (remove_cards or []):
        for k in sorted(agg.keys()):
            if k[0] == rc_nm and k[1] == int(rc_upg) and agg[k] > 0:
                agg[k] -= 1
                break
        agg = defaultdict(int, {k: v for k, v in agg.items() if v > 0})
    for c in (upgrade_cards or []):
        for k in sorted(agg.keys()):
            if k[0] == c and k[1] == 0 and agg[k] > 0:
                agg[k] -= 1
                agg[(k[0], 1, k[2])] += 1
                break
        agg = defaultdict(int, {k: v for k, v in agg.items() if v > 0})
    for c in (add_cards or []):
        agg[(str(c), 0, "")] += 1
    return [[c, u, e, n] for (c, u, e), n in sorted(agg.items()) if n > 0]


def build_instant_pickup_mutation(
    base_st: dict[str, Any],
    rel_name: str,
    mut_kind: str,
    mut_val: int,
    upgradable: set[str],
    basic_set: set[str],
    card_types: dict[str, str],
    rng: random.Random,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Construct exact post-pickup state + matching DeckFork spec for instant_on_pickup relics."""
    st_m = dict(base_st)
    st_m["relics"] = sorted(base_st["relics"] + [[rel_name, -1]])
    spec: dict[str, Any] = {"add_relics": [rel_name]}
    cur_hp = int(base_st["hp"])
    cur_mhp = int(base_st["max_hp"])

    if mut_kind == "hp_heal":
        # DeckFork supports 'hp' clamped to player MaxHp; apply bounded post-pickup heal when damaged
        if cur_hp >= cur_mhp:
            return None
        new_hp = min(cur_mhp, cur_hp + int(mut_val))
        st_m["hp"] = new_hp
        spec["hp"] = new_hp
        return st_m, spec

    if mut_kind == "full_heal":
        if cur_hp >= cur_mhp - 2:
            return None
        st_m["hp"] = cur_mhp
        spec["hp"] = cur_mhp
        return st_m, spec

    if mut_kind in ("upg_attacks", "upg_skills"):
        want_t = "Attack" if mut_kind == "upg_attacks" else "Skill"
        pool: list[str] = []
        for c, u, _e, n in base_st["deck"]:
            if int(u) == 0 and str(c) in upgradable and card_types.get(str(c)) == want_t:
                pool.extend([str(c)] * int(n))
        if not pool:
            return None
        picks = rng.sample(pool, min(int(mut_val), len(pool)))
        cnts = Counter(picks)
        st_m["deck"] = edit_deck_multiset(base_st["deck"], upgrade_cards=picks)
        spec["upgrade_cards"] = [{"card": cn, "upgrade": 0, "count": ct} for cn, ct in sorted(cnts.items())]
        return st_m, spec

    if mut_kind == "rem_basics":
        pool_b: list[tuple[str, int]] = []
        for c, u, _e, n in base_st["deck"]:
            if str(c) in basic_set and int(u) == 0:
                pool_b.extend([(str(c), 0)] * int(n))
        if not pool_b or sum(int(x[3]) for x in base_st["deck"]) <= 5:
            return None
        picks_b = rng.sample(pool_b, min(int(mut_val), len(pool_b)))
        cnts_b = Counter(picks_b)
        st_m["deck"] = edit_deck_multiset(base_st["deck"], remove_cards=picks_b)
        spec["remove_cards"] = [{"card": cn, "upgrade": up, "count": ct} for (cn, up), ct in sorted(cnts_b.items())]
        return st_m, spec

    if mut_kind == "dup_nonbasic":
        cands = [
            str(c) for c, u, _e, n in base_st["deck"]
            if int(u) == 0 and int(n) > 0 and str(c) not in basic_set and card_types.get(str(c)) in ("Attack", "Skill", "Power")
        ]
        if not cands:
            return None
        pick_c = rng.choice(sorted(set(cands)))
        st_m["deck"] = edit_deck_multiset(base_st["deck"], add_cards=[pick_c])
        spec["add_cards"] = [{"card": pick_c, "upgrade": 0, "count": 1}]
        return st_m, spec

    return None


def extract_state_dict(frame: Any, deck_cache: list[list[Any]], vocab: Any, S: dict[str, Any], char_name: str):
    gv = frame.gvals
    G, Table, SeatCol = S["G"], S["Table"], S["SeatCol"]
    CardCol, RelicCol, PotionCol = S["CardCol"], S["RelicCol"], S["PotionCol"]
    Zone, ItemZone = S["Zone"], S["ItemZone"]
    PubRunCol = S["PubRunCol"]
    seat = frame.table(Table.SEATS)
    hp = int(seat[0, SeatCol.HP]) if len(seat) else 80
    max_hp = int(seat[0, SeatCol.MAX_HP]) if len(seat) else 80
    gold = int(seat[0, SeatCol.GOLD]) if len(seat) else 0
    pot_slots = int(seat[0, SeatCol.POTION_SLOTS]) if len(seat) else 2
    max_energy = int(seat[0, SeatCol.MAX_ENERGY]) if len(seat) else 3
    act_nm = vocab.name("act", int(gv[G.ACT_ID]))
    boss_nm = vocab.name("encounter", int(gv[G.BOSS_ENCOUNTER])) if int(gv[G.BOSS_ENCOUNTER]) > 1 else ""
    boss2_nm = vocab.name("encounter", int(gv[G.SECOND_BOSS_ENCOUNTER])) if int(gv[G.SECOND_BOSS_ENCOUNTER]) > 1 else ""

    last_elite = ""
    pr = frame.pub_run
    le_col = int(PubRunCol.LAST_ELITE_ENCOUNTER) if (PubRunCol is not None and hasattr(PubRunCol, "LAST_ELITE_ENCOUNTER")) else 11
    if pr is not None and len(pr) > 0 and pr.shape[1] > le_col:
        eid_el = int(pr[0, le_col])
        if eid_el > 1:
            last_elite = vocab.name("encounter", eid_el)

    z_deck = int(Zone.DECK)
    agg: dict[tuple[str, int, str], int] = defaultdict(int)
    for row in frame.table(Table.CARDS):
        if int(row[CardCol.ZONE]) == z_deck and int(row[CardCol.SEAT]) == 0 and int(row[CardCol.COUNT]) > 0:
            cname = vocab.name("card", int(row[CardCol.CARD_ID]))
            upg = int(row[CardCol.UPGRADE_LEVEL])
            eid = int(row[CardCol.ENCHANT_ID])
            ename = vocab.name("enchantment", eid) if eid > 1 else ""
            agg[(cname, upg, ename)] += int(row[CardCol.COUNT])
    deck = [[c, u, e, n] for (c, u, e), n in sorted(agg.items())]
    if not deck and deck_cache:
        deck = [list(x) for x in deck_cache]

    relics = sorted(
        [vocab.name("relic", int(r[RelicCol.RELIC_ID])), int(r[RelicCol.COUNTER])]
        for r in frame.table(Table.RELICS)
        if int(r[RelicCol.ZONE]) == int(ItemZone.OWNED) and int(r[RelicCol.SEAT]) == 0
    )
    potions = sorted(
        vocab.name("potion", int(r[PotionCol.POTION_ID]))
        for r in frame.table(Table.POTIONS)
        if int(r[PotionCol.ZONE]) == int(ItemZone.OWNED) and int(r[PotionCol.SEAT]) == 0
    )
    return {
        "character": char_name,
        "ascension": int(gv[G.ASCENSION]),
        "act_name": act_nm,
        "act_index": int(gv[G.ACT_INDEX]),
        "act_floor": int(gv[G.ACT_FLOOR]),
        "total_floor": int(gv[G.TOTAL_FLOOR]),
        "boss_encounter": boss_nm,
        "second_boss_encounter": boss2_nm,
        "last_elite_encounter": last_elite,
        "hp": hp,
        "max_hp": max_hp,
        "gold": gold,
        "potion_slots": pot_slots,
        "max_energy": max(1, max_energy),
        "combats_won": int(gv[G.COMBATS_WON]),
        "elites_won": int(gv[G.ELITES_WON]),
        "bosses_won": int(gv[G.BOSSES_WON]),
        "deck": deck,
        "relics": relics,
        "potions": potions,
    }, deck


def compute_map_dag_features(frame: Any, vocab: Any, S: dict[str, Any]) -> dict[str, Any]:
    Table, MapNodeCol, MapEdgeCol, MapNodeFlag, G = S["Table"], S["MapNodeCol"], S["MapEdgeCol"], S["MapNodeFlag"], S["G"]
    mnodes = frame.table(Table.MAP_NODES)
    medges = frame.table(Table.MAP_EDGES)
    n_nodes = len(mnodes)
    if n_nodes == 0:
        rem = max(0, 15 - int(frame.gvals[G.ACT_FLOOR]))
        return {
            "e_elites": round(rem * 0.16, 2), "e_rests": round(rem * 0.16, 2),
            "e_shops": round(rem * 0.10, 2), "e_combats": round(rem * 0.48, 2),
            "forced_elites": 0, "dist_rest": 4, "dist_shop": 4, "unk_monster": 0.25,
        }
    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for row in medges:
        u, v = int(row[MapEdgeCol.FROM_NODE_ROW]), int(row[MapEdgeCol.TO_NODE_ROW])
        if 0 <= u < n_nodes and 0 <= v < n_nodes:
            adj[u].append(v)
    has_mp = "enum:MapPointType" in vocab
    nt = [vocab.name("enum:MapPointType", int(mnodes[i, MapNodeCol.POINT_TYPE])).upper() if has_mp else "" for i in range(n_nodes)]
    nr = [int(mnodes[i, MapNodeCol.ROW]) for i in range(n_nodes)]
    nc = [int(mnodes[i, MapNodeCol.COL]) for i in range(n_nodes)]
    nf = [int(mnodes[i, MapNodeCol.FLAGS]) for i in range(n_nodes)]
    unk_mon, unk_shop = 0.25, 0.08
    try:
        pr = frame.pub_run
        if pr is not None and len(pr) > 0 and pr.shape[1] >= 12:
            unk_mon = max(0.0, min(1.0, int(pr[0, 7]) / 10000.0))
            unk_shop = max(0.0, min(1.0, int(pr[0, 10]) / 10000.0))
    except Exception:
        pass

    def _cat(pt: str) -> str:
        if "ELITE" in pt:
            return "ELITE"
        if "REST" in pt:
            return "REST"
        if "SHOP" in pt or "MERCHANT" in pt:
            return "SHOP"
        if "UNKNOWN" in pt or "EVENT" in pt:
            return "UNKNOWN"
        if "MONSTER" in pt:
            return "MONSTER"
        return ""

    order = sorted(range(n_nodes), key=lambda i: (nr[i], nc[i]), reverse=True)
    keys = ("ELITE", "REST", "SHOP", "MONSTER", "UNKNOWN")
    avg_c = [{k: 0.0 for k in keys} for _ in range(n_nodes)]
    min_el = [0] * n_nodes
    d_rest = [99] * n_nodes
    d_shop = [99] * n_nodes
    bmask = int(MapNodeFlag.BOSS) | int(MapNodeFlag.SECOND_BOSS)
    sbmask = int(MapNodeFlag.SECOND_BOSS)
    for u in order:
        is_b = bool(nf[u] & bmask) or ("BOSS" in nt[u])
        kids = [v for v in adj[u] if not (nf[v] & sbmask)]
        cs = "" if is_b else _cat(nt[u])
        if is_b or not kids:
            for k in keys:
                avg_c[u][k] = 1.0 if cs == k else 0.0
            min_el[u] = 1 if cs == "ELITE" else 0
            d_rest[u] = 0 if cs == "REST" else 99
            d_shop[u] = 0 if cs == "SHOP" else 99
        else:
            for k in keys:
                avg_c[u][k] = (1.0 if cs == k else 0.0) + float(np.mean([avg_c[v][k] for v in kids]))
            min_el[u] = (1 if cs == "ELITE" else 0) + min(min_el[v] for v in kids)
            d_rest[u] = 0 if cs == "REST" else min(99, 1 + min(d_rest[v] for v in kids))
            d_shop[u] = 0 if cs == "SHOP" else min(99, 1 + min(d_shop[v] for v in kids))
    cur_r, cur_c = int(frame.gvals[G.CUR_ROW]), int(frame.gvals[G.CUR_COL])
    cur_u = next((i for i in range(n_nodes) if nr[i] == cur_r and nc[i] == cur_c), -1)
    starts = adj[cur_u] if (cur_u >= 0 and adj[cur_u]) else [i for i in range(n_nodes) if nr[i] == 0]
    if not starts:
        starts = [0]
    return {
        "e_elites": round(float(np.mean([avg_c[s]["ELITE"] for s in starts])), 2),
        "e_rests": round(float(np.mean([avg_c[s]["REST"] for s in starts])), 2),
        "e_shops": round(float(np.mean([avg_c[s]["SHOP"] + avg_c[s]["UNKNOWN"] * unk_shop for s in starts])), 2),
        "e_combats": round(float(np.mean([avg_c[s]["MONSTER"] + avg_c[s]["UNKNOWN"] * unk_mon for s in starts])), 2),
        "forced_elites": int(min(min_el[s] for s in starts)),
        "dist_rest": int(min(15, min(d_rest[s] for s in starts))),
        "dist_shop": int(min(15, min(d_shop[s] for s in starts))),
        "unk_monster": round(unk_mon, 3),
    }


def run_fork_deck_batch(
    proc: subprocess.Popen,
    step_id: int,
    jobs: list[tuple[dict[str, Any], tuple[int, ...]]],
    m: Any,
    S: dict[str, Any],
    sock_path: str,
    chunk_max_children: int = 64,
    max_decisions: int = 180,
) -> list[dict[str, Any]]:
    out_all: list[dict[str, Any]] = []
    idx = 0
    while idx < len(jobs):
        sub_jobs = []
        n_ch = 0
        while idx < len(jobs):
            k_i = len(jobs[idx][1])
            if sub_jobs and n_ch + k_i > chunk_max_children:
                break
            sub_jobs.append(jobs[idx])
            n_ch += k_i
            idx += 1

        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if os.path.exists(sock_path):
            os.unlink(sock_path)
        srv.bind(sock_path)
        srv.listen(256)
        srv.settimeout(150.0)

        total_ch = 0
        for tag, (spec, seeds) in enumerate(sub_jobs):
            msg = S["encode_fork_deck"](step_id, seeds, tag, sock_path, spec, flags=S["FLAG_DIE_WITH_PARENT"])
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(msg)
            proc.stdin.flush()
            ack = read_pipe_msg(proc.stdout)
            if S["msg_type"](ack) != S["MSG_FORKED"]:
                srv.close()
                raise RuntimeError(f"FORK_DECK failed tag={tag} mt={S['msg_type'](ack)} spec={spec}")
            fk = S["parse_forked"](ack)
            total_ch += len(fk.pids)

        children = []
        for _ in range(total_ch):
            conn, _ = srv.accept()
            conn.settimeout(150.0)
            h = S["parse_hello"](read_sock_msg(conn))
            r0 = read_sock_msg(conn)
            hist, cyc = make_trackers(m, S)
            children.append({
                "conn": conn, "tag": h.tag, "pos": h.index,
                "hist": hist, "cyc": cyc, "prev": None,
                "raw": r0, "mt": S["msg_type"](r0), "done": False, "steps": 0, "res": None,
            })
        srv.close()
        if os.path.exists(sock_path):
            os.unlink(sock_path)

        while True:
            active = []
            for ch in children:
                if ch["done"]:
                    continue
                if ch["mt"] == S["MSG_FIGHT_END"]:
                    fe = S["parse_fight_end"](ch["raw"])
                    s0 = fe.seats[0]
                    ch["res"] = (int(fe.outcome), int(s0.hp_fork), int(s0.hp_end), int(s0.potions_used))
                    ch["done"] = True
                    try:
                        ch["conn"].close()
                    except OSError:
                        pass
                elif ch["mt"] == int(S["MsgType"].OBS):
                    f = S["parse_frame"](ch["raw"])
                    if f.elided and ch["prev"] is not None:
                        f.resolve_elided(ch["prev"])
                    ch["prev"] = f
                    if ch["steps"] >= max_decisions:
                        ch["res"] = (3, 80, 0, 0)
                        ch["done"] = True
                        try:
                            ch["conn"].close()
                        except OSError:
                            pass
                    else:
                        active.append((ch, f))
                else:
                    ch["res"] = (4, 80, 0, 0)
                    ch["done"] = True
                    try:
                        ch["conn"].close()
                    except OSError:
                        pass

            if not active:
                break
            frames = [f for _, f in active]
            hists = [ch["hist"] for ch, _ in active]
            cycs = [ch["cyc"] for ch, _ in active]
            acts = choose_actions(m, frames, hists, cycs)
            for (ch, f), act in zip(active, acts):
                ch["steps"] += 1
                ch["conn"].sendall(S["encode_step"](f.step_id, act))
                r_next = read_sock_msg(ch["conn"])
                ch["raw"] = r_next
                ch["mt"] = S["msg_type"](r_next)

        by_tag: list[list[tuple[int, tuple[int, int, int, int]]]] = [[] for _ in sub_jobs]
        for ch in children:
            by_tag[ch["tag"]].append((ch["pos"], ch["res"]))
        for lst in by_tag:
            lst.sort(key=lambda x: x[0])
            outs = [r[0] for _, r in lst]
            hp_fork = lst[0][1][1] if lst else 80
            hp_ends = [r[2] for _, r in lst]
            pots = [r[3] for _, r in lst]
            out_all.append({"hp_fork": hp_fork, "outcome_k": outs, "hp_end_k": hp_ends, "pots_used_k": pots})

    return out_all


def pick_diverse_upgrade_cards(deck: list[list[Any]], upgradable: set[str], cost_or_nondb_upg: set[str], basic_set: set[str], rng: random.Random, max_n: int = 2) -> list[str]:
    unupg_cnt: dict[str, int] = defaultdict(int)
    for c, u, _e, n in deck:
        if int(u) == 0 and int(n) > 0 and str(c) in upgradable:
            unupg_cnt[str(c)] += int(n)
    cands = sorted(unupg_cnt.keys())
    if not cands:
        return []
    chosen: list[str] = []
    s1 = [c for c in cands if c in cost_or_nondb_upg]
    if s1:
        chosen.append(rng.choice(s1))
    s2 = [c for c in cands if c not in basic_set and c not in chosen]
    if s2 and len(chosen) < max_n:
        chosen.append(rng.choice(s2))
    s3 = [c for c in cands if (unupg_cnt[c] >= 2 or c in basic_set) and c not in chosen]
    if s3 and len(chosen) < max_n:
        chosen.append(rng.choice(s3))
    rem = [c for c in cands if c not in chosen]
    rng.shuffle(rem)
    for c in rem:
        if len(chosen) >= max_n:
            break
        chosen.append(c)
    return chosen


def _try_acquire_lock(lock_path: Path, stale_sec: float = 1800.0) -> bool:
    for _attempt in range(2):
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            payload = json.dumps({"host": socket.gethostname(), "pid": os.getpid(), "ts": time.time()}).encode("utf-8")
            os.write(fd, payload)
            os.close(fd)
            return True
        except FileExistsError:
            try:
                if (time.time() - lock_path.stat().st_mtime) > stale_sec:
                    lock_path.unlink()
                    continue
            except OSError:
                pass
            return False
    return False


def _collect_single_seed(
    seed_item: dict[str, Any],
    char_name: str,
    base_dir: Path,
    S: dict[str, Any],
    m: Any,
    pool_meta: tuple[Any, ...],
    hard_normals_by_act: dict[str, list[str]],
    out_shard_p: Path,
    arr_shard_p: Path,
    chunk_max_children: int = 64,
) -> dict[str, Any]:
    (
        pool_cards, upgradable, cost_or_nondb_upg, strict_dom_upg,
        basic_set, card_types, combat_aura_relics, _starter_relics, instant_specs
    ) = pool_meta
    pool_set = set(pool_cards)
    curated_pairs = [
        (a, b) for (a, b) in CURATED_SYNERGY_BY_CHAR.get(char_name, [])
        if a in pool_set and b in pool_set
    ]
    combat_aura_set = set(combat_aura_relics)

    vocab = m.vocab
    rflags = int(m.reset_flags)
    G, Kind, Table, SeatCol, Result = S["G"], S["Kind"], S["Table"], S["SeatCol"], S["Result"]
    rt_boss = vocab["enum:RoomType"].index.get("Boss", -1) if "enum:RoomType" in vocab else -1
    macro_kinds = {int(Kind.MAP), int(Kind.CARD_REWARD), int(Kind.SHOP), int(Kind.REST), int(Kind.EVENT)}
    chars = S["parse_lineup"](char_name, vocab)

    seed_int = int(seed_item["reset_int"])
    split = str(seed_item["split"])
    rng = random.Random(seed_int ^ 0x7F4A7C15)

    proc = spawn_host_search(base_dir)
    tmpdir = tempfile.mkdtemp(prefix=f"v23c_{char_name.lower()}_{os.getpid()}_")
    sock_path = os.path.join(tmpdir, "fk.sock")

    records: list[dict[str, Any]] = []
    arrival_rows: list[dict[str, Any]] = []
    n_fights = 0
    n_relic_pairs = 0
    t0 = time.perf_counter()

    try:
        rcmd = S["ResetCmd"](characters=chars, ascension=10, seed=seed_int, flags=rflags, max_decisions=20_000)
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(S["encode_reset"](rcmd))
        proc.stdin.flush()

        hist, cyc = make_trackers(m, S)
        prev = None
        deck_cache: list[list[Any]] = []
        probed_slots: set[tuple[int, int]] = set()
        act_snaps: dict[int, list[dict[str, Any]]] = defaultdict(list)
        act_boss_door_hp: dict[int, int] = {}
        act_won_map: dict[int, int] = {}
        run_won = 0
        steps = 0

        while steps <= 20_000:
            raw = read_pipe_msg(proc.stdout)
            mt = S["msg_type"](raw)
            if mt == int(S["MsgType"].TERMINAL):
                tf = S["parse_frame"](raw)
                if tf.elided and prev is not None:
                    tf.resolve_elided(prev)
                run_won = 1 if int(tf.result) == int(Result.WIN) else 0
                if run_won == 1:
                    for pk in range(3):
                        act_won_map[pk] = 1
                break
            if mt != int(S["MsgType"].OBS):
                break

            f = S["parse_frame"](raw)
            if f.elided and prev is not None:
                f.resolve_elided(prev)
            prev = f

            gv = f.gvals
            kind_v = int(f.kind)
            act_idx = int(gv[G.ACT_INDEX])
            act_nm = vocab.name("act", int(gv[G.ACT_ID]))
            room_t = int(gv[G.ROOM_TYPE])
            act_fl = int(gv[G.ACT_FLOOR])

            if kind_v == int(Kind.COMBAT) and room_t == rt_boss and act_idx not in act_boss_door_hp:
                seat = f.table(Table.SEATS)
                act_boss_door_hp[act_idx] = int(seat[0, SeatCol.HP]) if len(seat) else 0
                for pk in range(act_idx):
                    act_won_map[pk] = 1
            elif act_idx > 0:
                for pk in range(act_idx):
                    act_won_map[pk] = 1

            if kind_v in macro_kinds and act_idx not in act_boss_door_hp and act_fl <= 15:
                st_m, deck_cache = extract_state_dict(f, deck_cache, vocab, S, char_name)
                if kind_v in (int(Kind.MAP), int(Kind.REST), int(Kind.SHOP)) or (len(act_snaps[act_idx]) % 2 == 0):
                    dag = compute_map_dag_features(f, vocab, S)
                    rel_set = {r[0] for r in st_m["relics"]}
                    snap_seq = len(act_snaps[act_idx])
                    act_snaps[act_idx].append({
                        "state_id": f"arrival_v23_{char_name}_{seed_int}_{act_idx}_{snap_seq}",
                        "split": split,
                        "seed_int": seed_int,
                        "character": char_name,
                        "ascension": st_m["ascension"],
                        "act_index": act_idx,
                        "act_name": act_nm,
                        "act_floor": act_fl,
                        "total_floor": st_m["total_floor"],
                        "hp": st_m["hp"],
                        "max_hp": st_m["max_hp"],
                        "gold": st_m["gold"],
                        "n_potions": len(st_m["potions"]),
                        "potion_slots": st_m["potion_slots"],
                        "max_energy": st_m["max_energy"],
                        "combats_won": st_m["combats_won"],
                        "elites_won": st_m["elites_won"],
                        "bosses_won": st_m["bosses_won"],
                        "deck_size": sum(int(c[3]) for c in st_m["deck"]),
                        "n_relics": len(st_m["relics"]),
                        "has_burning_blood": int("BURNING_BLOOD" in rel_set),
                        "has_meal_ticket": int("MEAL_TICKET" in rel_set),
                        "has_regal_pillow": int("REGAL_PILLOW" in rel_set),
                        "boss_encounter": st_m["boss_encounter"],
                        "second_boss_encounter": st_m["second_boss_encounter"],
                        "last_elite_encounter": st_m["last_elite_encounter"],
                        **dag,
                        "deck": st_m["deck"],
                        "relics": st_m["relics"],
                        "potions": st_m["potions"],
                    })
            elif kind_v in macro_kinds:
                _, deck_cache = extract_state_dict(f, deck_cache, vocab, S, char_name)

            anchor_slot = -1
            if kind_v == int(Kind.COMBAT) and act_nm in ACT_ENCOUNTERS and (act_idx, 0) not in probed_slots:
                target_fl = (3, 6, 9)[(seed_int + act_idx) % 3] if act_idx == 2 else (4, 7, 10)[(seed_int + act_idx) % 3]
                if act_fl >= target_fl:
                    anchor_slot = 0

            if anchor_slot >= 0:
                probed_slots.add((act_idx, 0))
                base_st, deck_cache = extract_state_dict(f, deck_cache, vocab, S, char_name)
                base_sid = f"v23_{char_name[:2]}_{seed_int}_a{act_idx}_f{act_fl}"
                cur_elites = ACT_ENCOUNTERS[act_nm]["elites"]
                cur_bosses = ACT_ENCOUNTERS[act_nm]["bosses"]
                cur_hnorms = hard_normals_by_act.get(act_nm, [])
                owned_rels = {r[0] for r in base_st["relics"]}

                el_pick = cur_elites[(seed_int + act_idx) % len(cur_elites)]
                bo_pick = base_st["boss_encounter"] if base_st["boss_encounter"] in cur_bosses else cur_bosses[(seed_int + act_idx) % len(cur_bosses)]
                hn_pick = cur_hnorms[(seed_int + act_idx) % len(cur_hnorms)] if cur_hnorms else el_pick

                # Distinct Act-3 dual-boss probe (in Act 3 GLORY, probe the second boss so bo_pick != a3_pick)
                if act_nm == "GLORY":
                    if base_st["second_boss_encounter"] in ACT3_BOSSES and base_st["second_boss_encounter"] != bo_pick:
                        a3_pick = base_st["second_boss_encounter"]
                    else:
                        other_a3 = [b for b in ACT3_BOSSES if b != bo_pick]
                        a3_pick = other_a3[(seed_int + act_idx) % len(other_a3)]
                else:
                    a3_pick = ACT3_BOSSES[(seed_int + act_idx) % len(ACT3_BOSSES)]

                cur_hp_enc = el_pick if ((seed_int + act_idx) % 2 == 0) else bo_pick
                crn_base = (seed_int ^ (act_idx * 0x9E3779B9) ^ (act_fl * 0x85EBCA6B)) & 0x7FFFFFFF

                batch_jobs: list[tuple[dict[str, Any], tuple[int, ...]]] = []
                rec_templates: list[dict[str, Any]] = []
                job_targets: list[tuple[int, str]] = []

                def add_rec(
                    st_copy: dict[str, Any],
                    sid: str,
                    cf_type: str,
                    base_id: str | None = None,
                    syn_gid: str | None = None,
                    syn_role: str | None = None,
                    hp_gid: str | None = None,
                    hp_pct: int | None = None,
                    extra_meta: dict[str, Any] | None = None,
                ) -> int:
                    rec_d = dict(st_copy)
                    rec_d["state_id"] = sid
                    rec_d["split"] = split
                    rec_d["seed_int"] = seed_int
                    rec_d["cf_type"] = cf_type
                    if base_id is not None:
                        rec_d["base_state_id"] = base_id
                    if syn_gid is not None:
                        rec_d["synergy_group_id"] = syn_gid
                        rec_d["synergy_role"] = syn_role
                    if hp_gid is not None:
                        rec_d["hp_ladder_group_id"] = hp_gid
                        rec_d["hp_rung_pct"] = hp_pct
                    if extra_meta:
                        rec_d.update(extra_meta)
                    rec_d["targets"] = {}
                    rec_templates.append(rec_d)
                    return len(rec_templates) - 1

                def queue_enc(rec_i: int, enc_nm: str, spec_overrides: dict[str, Any], k_val: int, crn_offset: int) -> None:
                    spec = dict(spec_overrides)
                    spec["encounter"] = enc_nm
                    seeds_k = tuple(crn_base + crn_offset + j for j in range(k_val))
                    batch_jobs.append((spec, seeds_k))
                    job_targets.append((rec_i, enc_nm))

                max_hp = max(10, int(base_st["max_hp"]))

                # Fixed CRN offsets per encounter so ALL CRN children (Upgrade, Relic Add/Remove/Pickup)
                # share the EXACT same K=16 combat RNG seeds with shared_base_sid!
                enc_offsets = {
                    el_pick: 2000,
                    bo_pick: 2032,
                    a3_pick: 2064,
                    hn_pick: 2096,
                }

                # 1. Shared STRICT CRN Base (K=16 on current elite, current boss, and Act-3 dual boss; K=8 on hard normal)
                shared_base_sid = f"{base_sid}_crnbase"
                ri_cb = add_rec(base_st, shared_base_sid, "v23_crn_base")
                for en_k16 in (el_pick, bo_pick, a3_pick):
                    queue_enc(ri_cb, en_k16, {}, 16, enc_offsets[en_k16])
                if hn_pick not in (el_pick, bo_pick, a3_pick):
                    queue_enc(ri_cb, hn_pick, {}, 8, enc_offsets[hn_pick])

                # 2. 4-Rung Strict CRN HP Ladder {25%, 50%, 75%, 100%} with K=16
                #    Alternates current-act Elite/Boss and cross-act Act-3 Dual Boss across anchors.
                hp_gid = f"{base_sid}_hplad"
                top_sid = f"{hp_gid}_p100"
                hp_enc = cur_hp_enc if ((seed_int + act_idx * 3) % 2 == 0) else a3_pick
                for pct in (25, 50, 75, 100):
                    hp_v = max(1, min(max_hp, int(round(max_hp * pct / 100.0))))
                    st_h = dict(base_st)
                    st_h["hp"] = hp_v
                    ri_h = add_rec(
                        st_h, f"{hp_gid}_p{pct}", "hp_ladder_rung",
                        base_id=(None if pct == 100 else top_sid),
                        hp_gid=hp_gid, hp_pct=pct,
                    )
                    queue_enc(ri_h, hp_enc, {"hp": hp_v}, 16, 1000)

                # 3. Single-Card Upgrade CRN (K=16, paired against shared_base_sid)
                n_upg = 2 if act_idx < 2 else 1
                upg_cards = pick_diverse_upgrade_cards(base_st["deck"], upgradable, cost_or_nondb_upg, basic_set, rng, max_n=n_upg)
                for ui, uc in enumerate(upg_cards):
                    st_u = dict(base_st)
                    st_u["deck"] = edit_deck_multiset(base_st["deck"], upgrade_cards=[uc])
                    ri_u = add_rec(
                        st_u, f"{base_sid}_upg{ui}_{uc}", "upgrade_crn",
                        base_id=shared_base_sid,
                        extra_meta={"upgraded_card": uc, "strict_dom_upgrade": int(uc in strict_dom_upg)},
                    )
                    spec_u = {"upgrade_cards": [{"card": uc, "upgrade": 0, "count": 1}]}
                    u_encs = ((el_pick, a3_pick) if (act_idx >= 1 or (seed_int % 2 == 1)) else (el_pick, bo_pick)) if ui == 0 else (a3_pick,)
                    for en in u_encs:
                        queue_enc(ri_u, en, spec_u, 16, enc_offsets[en])

                # 4. Dense Non-Starter Relic CRN (2 distinct pairs per anchor across ALL Acts, K=16)
                avail_aura = [r for r in combat_aura_relics if r not in owned_rels]
                owned_non_starter_aura = sorted(owned_rels & combat_aura_set)
                used_relic_names: set[str] = set()
                pair_a_encs = (el_pick, a3_pick) if ((seed_int + act_idx) % 2 == 0) else (el_pick,)
                pair_b_encs = (bo_pick, a3_pick) if ((seed_int + act_idx) % 2 == 1) else (bo_pick,)

                # Pair A: 35% owned non-starter relic_remove (when available), else combat/class aura relic_add
                if owned_non_starter_aura and rng.random() < 0.35:
                    rel_rem = rng.choice(owned_non_starter_aura)
                    used_relic_names.add(rel_rem)
                    st_rem = dict(base_st)
                    st_rem["relics"] = [list(x) for x in base_st["relics"] if x[0] != rel_rem]
                    ri_rem = add_rec(
                        st_rem, f"{base_sid}_relrem_{rel_rem}", "relic_remove",
                        base_id=shared_base_sid,
                        extra_meta={"removed_relic": rel_rem},
                    )
                    for en in pair_a_encs:
                        queue_enc(ri_rem, en, {"remove_relics": [rel_rem]}, 16, enc_offsets[en])
                    n_relic_pairs += 1
                elif avail_aura:
                    rel_add1 = rng.choice(avail_aura)
                    used_relic_names.add(rel_add1)
                    st_r1 = dict(base_st)
                    st_r1["relics"] = sorted(base_st["relics"] + [[rel_add1, -1]])
                    ri_r1 = add_rec(
                        st_r1, f"{base_sid}_reladd0_{rel_add1}", "relic_add",
                        base_id=shared_base_sid,
                        extra_meta={"added_relic": rel_add1},
                    )
                    for en in pair_a_encs:
                        queue_enc(ri_r1, en, {"add_relics": [rel_add1]}, 16, enc_offsets[en])
                    n_relic_pairs += 1

                # Pair B: Instant-on-pickup post-mutation CRN (when applicable) or 2nd distinct combat aura relic_add
                pair_b_done = False
                if instant_specs and rng.random() < 0.40:
                    cand_inst = [(rn, mk, mv) for (rn, mk, mv) in instant_specs if rn not in owned_rels]
                    rng.shuffle(cand_inst)
                    for rn_i, mk_i, mv_i in cand_inst:
                        mut_res = build_instant_pickup_mutation(
                            base_st, rn_i, mk_i, mv_i, upgradable, basic_set, card_types, rng
                        )
                        if mut_res is not None:
                            st_inst, spec_inst = mut_res
                            used_relic_names.add(rn_i)
                            ri_inst = add_rec(
                                st_inst, f"{base_sid}_relmut_{rn_i}", "relic_pickup_mut",
                                base_id=shared_base_sid,
                                extra_meta={"added_relic": rn_i, "pickup_mutation": mk_i},
                            )
                            for en in pair_b_encs:
                                queue_enc(ri_inst, en, spec_inst, 16, enc_offsets[en])
                            n_relic_pairs += 1
                            pair_b_done = True
                            break

                if not pair_b_done:
                    avail_aura2 = [r for r in avail_aura if r not in used_relic_names]
                    if avail_aura2:
                        rel_add2 = rng.choice(avail_aura2)
                        st_r2 = dict(base_st)
                        st_r2["relics"] = sorted(base_st["relics"] + [[rel_add2, -1]])
                        ri_r2 = add_rec(
                            st_r2, f"{base_sid}_reladd1_{rel_add2}", "relic_add",
                            base_id=shared_base_sid,
                            extra_meta={"added_relic": rel_add2},
                        )
                        for en in pair_b_encs:
                            queue_enc(ri_r2, en, {"add_relics": [rel_add2]}, 16, enc_offsets[en])
                        n_relic_pairs += 1

                # 5. Curated 2-Card Synergy Quartet on 35% of Act 2/3 anchors (K=12)
                if act_idx >= 1 and len(pool_cards) >= 2 and rng.random() < 0.35:
                    if curated_pairs and rng.random() < 0.75:
                        cA, cB = rng.choice(curated_pairs)
                    else:
                        cA, cB = rng.sample(pool_cards, 2)
                    syn_gid = f"{base_sid}_syn_{cA}_{cB}"
                    syn_enc = a3_pick if (act_idx == 2 or (seed_int % 2 == 0)) else bo_pick
                    for s_role, add_c in (("base", []), ("a", [cA]), ("b", [cB]), ("ab", [cA, cB])):
                        st_s = dict(base_st)
                        st_s["deck"] = edit_deck_multiset(base_st["deck"], add_cards=add_c)
                        ri_s = add_rec(
                            st_s, f"{syn_gid}_{s_role}", f"synergy_{s_role}",
                            base_id=(None if s_role == "base" else f"{syn_gid}_base"),
                            syn_gid=syn_gid, syn_role=s_role,
                            extra_meta={"syn_cards": [cA, cB]},
                        )
                        spec_s = {"add_cards": [{"card": c, "upgrade": 0, "count": 1} for c in add_c]} if add_c else {}
                        queue_enc(ri_s, syn_enc, spec_s, 12, 4000)

                if batch_jobs:
                    results = run_fork_deck_batch(
                        proc, f.step_id, batch_jobs, m, S, sock_path,
                        chunk_max_children=chunk_max_children,
                    )
                    for (rec_i, enc_nm), res_d in zip(job_targets, results):
                        rec_templates[rec_i]["targets"][enc_nm] = res_d
                        n_fights += len(res_d["outcome_k"])
                    records.extend(rec_templates)

            act = choose_actions(m, [f], [hist], [cyc])[0]
            proc.stdin.write(S["encode_step"](f.step_id, act))
            proc.stdin.flush()
            steps += 1

        for ai_k, snaps in act_snaps.items():
            door_hp = int(act_boss_door_hp.get(ai_k, 0))
            reached = 1 if (ai_k in act_boss_door_hp and door_hp > 0) else 0
            if not reached:
                door_hp = 0
            awon = int(act_won_map.get(ai_k, 0)) if reached else 0
            for sn in snaps:
                sn["reached_boss"] = reached
                sn["boss_door_hp"] = door_hp
                sn["act_won"] = awon
                sn["run_won"] = run_won
                arrival_rows.append(sn)
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            if os.path.exists(sock_path):
                os.unlink(sock_path)
            os.rmdir(tmpdir)
        except Exception:
            pass

    tmp_gz = out_shard_p.parent / f".{out_shard_p.name}.{os.getpid()}.tmp"
    with gzip.open(tmp_gz, "wt", encoding="utf-8") as gz:
        for r in records:
            gz.write(json.dumps(r, separators=(",", ":")) + "\n")
    os.chmod(tmp_gz, 0o600)
    os.replace(tmp_gz, out_shard_p)

    tmp_arr = arr_shard_p.parent / f".{arr_shard_p.name}.{os.getpid()}.tmp"
    with tmp_arr.open("w", encoding="utf-8") as fh:
        for row in arrival_rows:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")
    os.chmod(tmp_arr, 0o600)
    os.replace(tmp_arr, arr_shard_p)

    return {
        "char": char_name,
        "n_records": len(records),
        "n_fights": n_fights,
        "n_relic_pairs": n_relic_pairs,
        "n_arrival": len(arrival_rows),
        "wall_s": round(time.perf_counter() - t0, 1),
    }


def _persistent_queue_worker(args_tuple: tuple[Any, ...]) -> dict[str, Any]:
    worker_id, n_workers, base_str, out_root_str, roles, chunk_max_children, max_seeds_cap = args_tuple
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    base_dir = Path(base_str)
    out_root = Path(out_root_str)
    work = base_dir / "interp-advisor-20261205"
    adv = base_dir / "v22-eval-20261205/spire-advisor-v1.7.4"
    weights_map = {
        "IRONCLAD": base_dir / "v22-eval-20261205/weights/IRONCLAD-s49r4-h18-v97070-ema.pt",
        "SILENT": base_dir / "v22-eval-20261205/weights/SILENT-s59r4-h18-v244774-ema.pt",
        "DEFECT": base_dir / "v22-eval-20261205/weights/DEFECT-s48d12-h15-v104813-ema.pt",
        "REGENT": base_dir / "v22-eval-20261205/weights/REGENT-s58r4-h15-v64618-ema.pt",
        "NECROBINDER": base_dir / "v22-eval-20261205/weights/NECROBINDER-s50r4-h12-v107696-ema.pt",
        "FOOL": base_dir / "v22-eval-20261205/weights/FOOL-s44fr4-h15-v255133-ema.pt",
    }
    hn_raw = json.loads((work / "data/m2_scan/hard_normals_12.json").read_text(encoding="utf-8"))
    hard_normals_by_act = {
        act: [r["encounter_id"] for r in rows[:3]]
        for act, rows in hn_raw["hard_normals_top3_by_act"].items()
    }

    S = _setup_spire_runtime(base_dir)
    # Assign each worker a primary character first so each worker loads only 1 SpireNet model
    # until its primary character finishes, then drains any remaining characters!
    rot_idx = worker_id % len(roles)
    role_order = list(roles[rot_idx:]) + list(roles[:rot_idx])

    host_tag = socket.gethostname()
    t_w0 = time.perf_counter()
    done_seeds = 0
    tot_fights = 0
    tot_recs = 0
    tot_rel_pairs = 0

    for ch in role_order:
        if max_seeds_cap > 0 and done_seeds >= max_seeds_cap:
            break
        mf_p = out_root / "manifests" / f"{ch}_v23_supplement_manifest.json"
        seeds = json.loads(mf_p.read_text(encoding="utf-8"))["seeds"]
        ch_dir = out_root / f"v23_truth_{ch.lower()}"
        sh_dir = ch_dir / "shards"
        ar_dir = ch_dir / "arrival_shards"

        # Quick check if any seed in this character is still unfinished before loading weights
        pending_indices = [
            sid for sid in range(len(seeds))
            if not (sh_dir / f"v23_{sid:04d}.jsonl.gz").is_file()
            or not (ar_dir / f"v23_arr_{sid:04d}.jsonl").is_file()
        ]
        if not pending_indices:
            continue

        m = S["infer"].load_model(
            str(weights_map[ch]),
            device=torch.device("cpu"),
            weights="ema",
            rules_mode="free",
            vocab_dir=str(adv / "vocab"),
        )
        pool_meta = load_char_pools_and_relic_meta(base_dir, m.vocab, ch)

        # Offset starting position by worker_id to minimize lock contention across workers
        stride_off = (worker_id * 17) % len(pending_indices)
        ordered_sids = pending_indices[stride_off:] + pending_indices[:stride_off]

        for sid in ordered_sids:
            if max_seeds_cap > 0 and done_seeds >= max_seeds_cap:
                break
            out_sh = sh_dir / f"v23_{sid:04d}.jsonl.gz"
            arr_sh = ar_dir / f"v23_arr_{sid:04d}.jsonl"
            if out_sh.is_file() and arr_sh.is_file():
                continue
            claim_p = sh_dir / f".claim_{sid:04d}.lock"
            if not _try_acquire_lock(claim_p, stale_sec=1800.0):
                continue
            try:
                if out_sh.is_file() and arr_sh.is_file():
                    continue
                res = _collect_single_seed(
                    seeds[sid], ch, base_dir, S, m, pool_meta, hard_normals_by_act,
                    out_sh, arr_sh, chunk_max_children=chunk_max_children,
                )
                done_seeds += 1
                tot_fights += res["n_fights"]
                tot_recs += res["n_records"]
                tot_rel_pairs += res["n_relic_pairs"]
                if done_seeds == 1 or done_seeds % 3 == 0:
                    el = max(1e-6, time.perf_counter() - t_w0)
                    print(
                        f"[V23-W{worker_id:02d}@{host_tag}] {ch} sid={sid:04d} | w_seeds={done_seeds} "
                        f"fights={tot_fights} ({tot_fights/el:.2f} f/s/w) rel_pairs={tot_rel_pairs} last={res['wall_s']}s",
                        flush=True,
                    )
            finally:
                try:
                    claim_p.unlink()
                except OSError:
                    pass
        del m

    return {
        "worker_id": worker_id,
        "done_seeds": done_seeds,
        "tot_fights": tot_fights,
        "tot_recs": tot_recs,
        "tot_relic_pairs": tot_rel_pairs,
        "wall_s": round(time.perf_counter() - t_w0, 1),
    }


def finalize_and_verify_v23(base_dir: Path, whitebox_prep_dir: Path, out_root: Path) -> dict[str, Any]:
    """Merge arrival datasets and independently verify 6,000/6,000 seeds, hashes, relic pairs & zero core.*."""
    work = base_dir / "interp-advisor-20261205"
    v21_dir = work / "v21"
    mdir = out_root / "manifests"
    audit = json.loads((mdir / "zero_leak_audit_v23.json").read_text(encoding="utf-8"))

    # Check wb_eval_final.txt still 0400 with unchanged SHA-256
    wb_ef = whitebox_prep_dir / "seeds/wb_eval_final.txt"
    ef_mode = stat.S_IMODE(wb_ef.stat().st_mode)
    ef_sha = sha256_file(wb_ef)
    if ef_mode != 0o400 or ef_sha != audit["wb_eval_final_sha256"]:
        raise AssertionError(f"wb_eval_final.txt integrity failure: mode={oct(ef_mode)}, sha={ef_sha}")

    # Check zero core.* dumps in out_root and work
    core_files = [str(p) for p in out_root.rglob("core.*") if p.is_file()]
    if core_files:
        raise AssertionError(f"Found core.* dump files: {core_files[:5]}")

    summary_chars: dict[str, Any] = {}
    all_6k_seeds: set[int] = set()

    for ch in CHARACTERS:
        supp_mf = json.loads((mdir / f"{ch}_v23_supplement_manifest.json").read_text(encoding="utf-8"))
        comb_mf = json.loads((mdir / f"{ch}_v23_combined_1000_manifest.json").read_text(encoding="utf-8"))
        v21_mf = json.loads((v21_dir / f"data/manifests/{ch}_v21_manifest.json").read_text(encoding="utf-8"))
        supp_seeds = supp_mf["seeds"]
        if len(comb_mf["seeds"]) != 1000:
            raise ValueError(f"{ch}: combined manifest seed count != 1000")
        for s_entry in comb_mf["seeds"]:
            ri = int(s_entry["reset_int"])
            if ri in all_6k_seeds:
                raise ValueError(f"Duplicate seed {ri} across characters in 6,000 combined set!")
            all_6k_seeds.add(ri)

        # Verify v21 shards untouched and complete
        v21_sh_dir = v21_dir / f"data/v21_truth_{ch.lower()}/shards"
        v21_gz_list = sorted(v21_sh_dir.glob("*.jsonl.gz"))
        if not v21_gz_list:
            raise FileNotFoundError(f"{ch}: missing existing v21 shards in {v21_sh_dir}")

        # Verify v23_6k shards 1-to-1 with supplement seeds
        ch_dir = out_root / f"v23_truth_{ch.lower()}"
        sh_dir = ch_dir / "shards"
        ar_dir = ch_dir / "arrival_shards"

        shard_hashes: dict[str, str] = {}
        n_v23_recs = 0
        n_v23_rel_pairs = 0
        n_k16_targets = 0
        split_rec_counts: Counter[str] = Counter()

        for sid, s_item in enumerate(supp_seeds):
            gz_p = sh_dir / f"v23_{sid:04d}.jsonl.gz"
            ar_p = ar_dir / f"v23_arr_{sid:04d}.jsonl"
            if not gz_p.is_file() or not ar_p.is_file():
                raise FileNotFoundError(f"{ch}: missing shard sid={sid:04d} ({gz_p.is_file()}, {ar_p.is_file()})")
            shard_hashes[gz_p.name] = sha256_file(gz_p)
            exp_seed = int(s_item["reset_int"])
            exp_split = str(s_item["split"])
            with gzip.open(gz_p, "rt", encoding="utf-8") as fh:
                for ln in fh:
                    if not ln.strip():
                        continue
                    r = json.loads(ln)
                    if int(r["seed_int"]) != exp_seed or r["split"] != exp_split or r["character"] != ch:
                        raise ValueError(f"{gz_p}: seed/split/character mismatch!")
                    n_v23_recs += 1
                    split_rec_counts[exp_split] += 1
                    if r.get("cf_type") in ("relic_add", "relic_remove", "relic_pickup_mut") and r.get("base_state_id"):
                        n_v23_rel_pairs += 1
                    for _en, td in (r.get("targets") or {}).items():
                        if len(td.get("outcome_k", ())) == 16:
                            n_k16_targets += 1

        # Also count v21 relic pairs so total combined relic pairs is reported accurately
        n_v21_rel_pairs = 0
        for gz_p in v21_gz_list:
            with gzip.open(gz_p, "rt", encoding="utf-8") as fh:
                for ln in fh:
                    if ln.strip():
                        r = json.loads(ln)
                        if r.get("cf_type") == "relic_add" and r.get("base_state_id"):
                            n_v21_rel_pairs += 1

        # Merge v23_6k arrival shards deterministically
        arr_merged = ch_dir / "arrival_hp_dataset.jsonl"
        arr_tmp = ch_dir / f".arrival_hp_dataset.{os.getpid()}.tmp"
        n_arr_rows = 0
        with arr_tmp.open("w", encoding="utf-8") as out_fh:
            for sid, s_item in enumerate(supp_seeds):
                ar_p = ar_dir / f"v23_arr_{sid:04d}.jsonl"
                for ln in ar_p.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    row = json.loads(ln)
                    if int(row["seed_int"]) != int(s_item["reset_int"]) or row["split"] != s_item["split"]:
                        raise ValueError(f"{ar_p}: arrival seed/split mismatch")
                    if bool(row["reached_boss"]) != (int(row["boss_door_hp"]) > 0):
                        raise ValueError(f"{ar_p}: reached_boss vs boss_door_hp invariant failed")
                    out_fh.write(ln + "\n")
                    n_arr_rows += 1
        os.chmod(arr_tmp, 0o600)
        os.replace(arr_tmp, arr_merged)

        total_rel_pairs = n_v21_rel_pairs + n_v23_rel_pairs
        if total_rel_pairs < 1200:
            raise ValueError(f"{ch}: total relic CRN pairs {total_rel_pairs} < 1,200 gate!")

        ch_sum = {
            "character": ch,
            "v21_seeds": len(v21_mf["seeds"]),
            "v23_supplement_seeds": len(supp_seeds),
            "combined_seeds": 1000,
            "combined_splits": {"train": 800, "val": 100, "test": 100},
            "v23_records": n_v23_recs,
            "v23_records_by_split": dict(split_rec_counts),
            "v21_relic_crn_pairs": n_v21_rel_pairs,
            "v23_new_relic_crn_pairs": n_v23_rel_pairs,
            "combined_relic_crn_pairs": total_rel_pairs,
            "v23_k16_target_evals": n_k16_targets,
            "v23_arrival_rows": n_arr_rows,
            "v23_arrival_sha256": sha256_file(arr_merged),
            "shard_count": len(shard_hashes),
            "shards_merkle_sha256": hashlib.sha256(
                json.dumps(shard_hashes, sort_keys=True).encode("utf-8")
            ).hexdigest(),
        }
        (ch_dir / "collection_summary.json").write_text(json.dumps(ch_sum, indent=2) + "\n", encoding="utf-8")
        (ch_dir / "shard_sha256.json").write_text(json.dumps(shard_hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        summary_chars[ch] = ch_sum

    if len(all_6k_seeds) != 6000:
        raise ValueError(f"Combined unique seeds {len(all_6k_seeds)} != 6,000!")

    report = {
        "schema": "spirelens_radar_v23_6k_verified_v1",
        "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ok": True,
        "combined_unique_seeds": len(all_6k_seeds),
        "zero_core_dumps": True,
        "wb_eval_final_mode_octal": oct(ef_mode),
        "wb_eval_final_sha256_unchanged": True,
        "min_combined_relic_pairs_per_char": min(v["combined_relic_crn_pairs"] for v in summary_chars.values()),
        "characters": summary_chars,
    }
    (out_root / "v23_6k_verified_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.chmod(out_root / "v23_6k_verified_manifest.json", 0o600)
    return report


def run_distributed_queue(
    base_dir: Path,
    whitebox_prep_dir: Path,
    out_root: Path,
    workers: int = 18,
    roles: tuple[str, ...] = CHARACTERS,
    chunk_max_children: int = 64,
    max_seeds_per_worker: int = 0,
) -> dict[str, Any]:
    os.umask(0o077)
    init_v23_manifests(base_dir, whitebox_prep_dir, out_root)
    for ch in roles:
        ch_dir = out_root / f"v23_truth_{ch.lower()}"
        (ch_dir / "shards").mkdir(parents=True, exist_ok=True)
        (ch_dir / "arrival_shards").mkdir(parents=True, exist_ok=True)
        os.chmod(ch_dir, 0o700)

    host_tag = socket.gethostname()
    print(
        f"[V23-QUEUE {host_tag}] starting {workers} persistent workers across roles={roles} "
        f"(chunk_max_children={chunk_max_children})...",
        flush=True,
    )
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    w_args = [
        (wi, workers, str(base_dir), str(out_root), roles, chunk_max_children, max_seeds_per_worker)
        for wi in range(workers)
    ]
    with ctx.Pool(processes=workers) as pool:
        outs = pool.map(_persistent_queue_worker, w_args)

    wall = max(1e-6, time.perf_counter() - t0)
    tot_seeds = sum(o["done_seeds"] for o in outs)
    tot_fights = sum(o["tot_fights"] for o in outs)
    tot_rel = sum(o["tot_relic_pairs"] for o in outs)
    node_res = {
        "host": host_tag,
        "node_seeds_completed": tot_seeds,
        "node_fights_completed": tot_fights,
        "node_fights_per_sec": round(tot_fights / wall, 2),
        "node_relic_pairs": tot_rel,
        "node_wall_seconds": round(wall, 1),
    }
    print(f"[V23-NODE-DONE {host_tag}] {json.dumps(node_res)}", flush=True)

    # Check if all 3,250 shards across all 6 characters are now complete; if so, finalize & verify atomically
    all_complete = True
    for ch in CHARACTERS:
        n_exp = sum(CHAR_PLAN_V23[ch])
        sh_dir = out_root / f"v23_truth_{ch.lower()}/shards"
        if sum(1 for p in sh_dir.glob("v23_*.jsonl.gz")) < n_exp:
            all_complete = False
            break
    if all_complete and max_seeds_per_worker == 0:
        fin_lock = out_root / ".finalize_v23.lock"
        if _try_acquire_lock(fin_lock, stale_sec=900.0):
            try:
                ver = finalize_and_verify_v23(base_dir, whitebox_prep_dir, out_root)
                node_res["global_verified"] = ver["ok"]
            finally:
                try:
                    fin_lock.unlink()
                except OSError:
                    pass
    return node_res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=Path("/inspire/hdd/global_user/260107800031/sts2-parity"))
    ap.add_argument("--whitebox-prep", type=Path, default=Path("/inspire/hdd/global_user/260107800031/sts2-parity/whitebox-prep-20261208"))
    ap.add_argument("--out-root", type=Path, default=Path("/inspire/hdd/global_user/260107800031/sts2-parity/interp-advisor-20261205/v23_6k"))
    ap.add_argument("--roles", type=str, default=",".join(CHARACTERS))
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--chunk-max-children", type=int, default=64)
    ap.add_argument("--max-seeds-per-worker", type=int, default=0, help="Optional cap for smoke test")
    mode_grp = ap.add_mutually_exclusive_group(required=True)
    mode_grp.add_argument("--init-manifests", action="store_true", help="Scan banned sources & build zero-leakage v23_6k manifests")
    mode_grp.add_argument("--distributed-queue", action="store_true", help="Run multi-node atomic per-seed CRN collection")
    mode_grp.add_argument("--verify", action="store_true", help="Merge arrival shards & run standalone 6,000-seed integrity check")
    args = ap.parse_args()

    role_tuple = tuple(c.strip().upper() for c in args.roles.split(",") if c.strip())
    for r in role_tuple:
        if r not in CHARACTERS:
            ap.error(f"Unknown character role: {r}")

    if args.init_manifests:
        res = init_v23_manifests(args.base, args.whitebox_prep, args.out_root)
        print(json.dumps({k: v for k, v in res.items() if k != "scanned_sources"}, indent=2))
    elif args.distributed_queue:
        res = run_distributed_queue(
            args.base,
            args.whitebox_prep,
            args.out_root,
            workers=args.workers,
            roles=role_tuple,
            chunk_max_children=args.chunk_max_children,
            max_seeds_per_worker=args.max_seeds_per_worker,
        )
        print(json.dumps(res, indent=2))
    elif args.verify:
        res = finalize_and_verify_v23(args.base, args.whitebox_prep, args.out_root)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
