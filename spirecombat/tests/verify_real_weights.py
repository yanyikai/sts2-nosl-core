"""Offline verification tool for real SpireNet v2.2 IRONCLAD + Arm A / Arm B fine-tuned weights.

Usage:
    # Verify Arm A side-car adapter against real v2.2 IRONCLAD base weights:
    python -B spirecombat/tests/verify_real_weights.py ^
        --base-ckpt path/to/IRONCLAD-s49r4-h18-v97070-ema.pt ^
        --adapter path/to/combat_adapter_bf16.pt ^
        --device auto

    # Verify Arm B native EMA fine-tuned weights:
    python -B spirecombat/tests/verify_real_weights.py ^
        --base-ckpt path/to/native_v22_advisor_ema.pt ^
        --device auto
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
_SERVER_DIR = _ROOT / "server"
_VOCAB_DIR = _ROOT / "vocab"
if str(_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVER_DIR))

from infer import AdvisorEngine, apply_combat_adapter, load_model, resolve_device, unload_combat_adapter
from protocol import encode_response
from spire import schema as S
from spire.vocab import Catalog, Vocab
from test_server_e2e import V22_RESET_FLAGS, _pack_v22_obs_frame

EXPECTED_V22_IRONCLAD_SHA256 = "c79ee4cafc1fa5939378eabb4855670184c4fb885fea640bbd6e367475a60222"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify real SpireNet v2.2 base + Arm A / Arm B weights")
    ap.add_argument("--base-ckpt", type=Path, required=True, help="path to v2.2 base or Arm B native_v22_advisor_ema.pt")
    ap.add_argument("--adapter", type=Path, default=None, help="optional path to Arm A combat_adapter_bf16.pt")
    ap.add_argument("--device", default="auto", help="auto|cuda|cpu")
    ap.add_argument("--rules-mode", default="free", choices=("ckpt", "free", "mask", "teach"))
    ap.add_argument("--vocab-dir", type=Path, default=_VOCAB_DIR)
    ap.add_argument("--bench-iters", type=int, default=20)
    args = ap.parse_args(argv)

    dev = resolve_device(args.device)
    print(f"[1/4] Loading checkpoint {args.base_ckpt} on {dev} ...")
    t0 = time.perf_counter()
    loaded = load_model(args.base_ckpt, device=dev, weights="ema", rules_mode=args.rules_mode, vocab_dir=args.vocab_dir)
    print(
        f"  Loaded in {time.perf_counter() - t0:.2f}s | char={loaded.effective_character} "
        f"| version={loaded.version} | reset_flags={loaded.reset_flags} "
        f"| mode={loaded.combat_adapter_mode}"
    )
    print(f"  SHA-256 = {loaded.ckpt_sha256}")
    if args.adapter is not None and loaded.ckpt_sha256 == EXPECTED_V22_IRONCLAD_SHA256:
        print("  Base SHA-256 matches official v2.2 IRONCLAD v97070 exactly.")
    if loaded.reset_flags != V22_RESET_FLAGS:
        print(f"  WARNING: reset_flags={loaded.reset_flags} (expected {V22_RESET_FLAGS} for v2.2 IRONCLAD)")

    vocab = loaded.vocab
    catalog = loaded.catalog or Catalog.load(args.vocab_dir / "catalog.json", vocab)
    combat_frame = _pack_v22_obs_frame(
        vocab=vocab, catalog=catalog, episode_id=1, step_id=1, kind=int(S.Kind.COMBAT), in_combat=True, n_actions=6
    )
    macro_frame = _pack_v22_obs_frame(
        vocab=vocab, catalog=catalog, episode_id=1, step_id=2, kind=int(S.Kind.MAP), in_combat=False, n_actions=3
    )

    engine = AdvisorEngine.from_loaded_model(loaded, ux_guard=False, selected_adapter="none")
    print("[2/4] Running base forward on synthetic v2.2 combat & macro frames ...")
    base_c = engine.infer(req_id=1, game="verify", frame_bytes=combat_frame, peek=True)
    base_m = engine.infer(req_id=2, game="verify", frame_bytes=macro_frame, peek=True)
    encode_response(base_c)
    encode_response(base_m)
    print(
        f"  Base combat: pwin={base_c['pwin']:.4f}, infer_ms={base_c['infer_ms']:.2f}, top_row={base_c['actions'][0]['row']}"
    )
    print(
        f"  Base macro : pwin={base_m['pwin']:.4f}, infer_ms={base_m['infer_ms']:.2f}, top_row={base_m['actions'][0]['row']}"
    )

    if args.adapter is not None:
        print(f"[3/4] Mounting Arm A combat adapter {args.adapter} (strict_adapter=True) ...")
        apply_combat_adapter(loaded, args.adapter, strict_adapter=True)
        arm_c = engine.infer(req_id=3, game="verify", frame_bytes=combat_frame, peek=True)
        arm_m = engine.infer(req_id=4, game="verify", frame_bytes=macro_frame, peek=True)
        encode_response(arm_c)
        encode_response(arm_m)

        m_base_l = {a["row"]: a["logit"] for a in base_m["actions"]}
        m_arm_l = {a["row"]: a["logit"] for a in arm_m["actions"]}
        macro_max_diff = max(abs(m_base_l[r] - m_arm_l[r]) for r in m_base_l)

        c_base_l = {a["row"]: a["logit"] for a in base_c["actions"]}
        c_arm_l = {a["row"]: a["logit"] for a in arm_c["actions"]}
        combat_max_diff = max(abs(c_base_l[r] - c_arm_l[r]) for r in c_base_l)

        print(f"  macro_max_diff  = {macro_max_diff:.12g} (must be 0.0)")
        print(f"  combat_max_diff = {combat_max_diff:.6f}")
        if macro_max_diff != 0.0:
            print("  FAIL: macro_max_diff != 0.0!")
            return 2

        # Verify instant unload restores base combat logits exactly.
        unload_combat_adapter(loaded)
        reverted_c = engine.infer(req_id=5, game="verify", frame_bytes=combat_frame, peek=True)
        c_rev_l = {a["row"]: a["logit"] for a in reverted_c["actions"]}
        revert_diff = max(abs(c_base_l[r] - c_rev_l[r]) for r in c_base_l)
        print(f"  unload_revert_diff = {revert_diff:.12g} (must be 0.0)")
        if revert_diff != 0.0:
            print("  FAIL: unload_revert_diff != 0.0!")
            return 3
        apply_combat_adapter(loaded, args.adapter, strict_adapter=True)
    else:
        print("[3/4] No Arm A adapter passed; verifying native checkpoint mode directly.")

    print(f"[4/4] Timing {args.bench_iters} single-frame combat inferences on {loaded.device} ...")
    times = []
    for i in range(args.bench_iters):
        r = engine.infer(req_id=100 + i, game="bench", frame_bytes=combat_frame, peek=True)
        times.append(float(r["infer_ms"]))
    arr = np.array(times, dtype=np.float64)
    print(f"  Latency: median={np.median(arr):.2f} ms, p95={np.percentile(arr, 95):.2f} ms, max={arr.max():.2f} ms")
    print("PASS: all real-weight checks succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
