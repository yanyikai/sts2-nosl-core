#!/usr/bin/env python3
"""Strict zero-side-effect Python runtime verifier for SpireLens.

Shared by start_server.ps1 (Windows) and start_server.sh (macOS / Linux) to avoid
shell quoting pitfalls (especially Windows PowerShell 5.1 double-quote stripping).

Modes:
  - ready : 64-bit Python >= 3.10, real non-namespace torch >= 2.2.0 & numpy >= 1.24.0,
            torch.load(weights_only=...) support, and actual numpy -> torch.from_numpy ->
            nn.MultiheadAttention forward pass (catches missing VC++ DLLs / ABI breakage).
  - base  : 64-bit Python 3.10-3.13 with stdlib venv & ssl (eligible to create isolated venv).
  - pip   : 64-bit Python >= 3.10 (or 3.10-3.13 with --wheel-range) with ssl & pip.
  - torch : Real non-namespace torch importable.
"""
from __future__ import annotations

import argparse
import inspect
import platform
import re
import struct
import sys


def _parse_ver(raw: str) -> tuple[int, int, int]:
    nums = [int(x) for x in re.findall(r"\d+", str(raw))[:3]]
    while len(nums) < 3:
        nums.append(0)
    return (nums[0], nums[1], nums[2])


def _arch_ok() -> bool:
    if struct.calcsize("P") != 8:
        return False
    sys_name = platform.system().lower()
    mach = platform.machine().lower()
    if sys_name.startswith("win"):
        return mach in ("amd64", "x86_64")
    return True


def check_base() -> int:
    if not _arch_ok():
        return 11
    if not ((3, 10) <= sys.version_info[:2] <= (3, 13)):
        return 13
    try:
        import ssl  # noqa: F401
        import venv  # noqa: F401
    except Exception:
        return 14
    print(f"py={sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}|exe={sys.executable}")
    return 0


def check_pip(wheel_range: bool) -> int:
    if not _arch_ok():
        return 11
    v = sys.version_info[:2]
    if wheel_range:
        if not ((3, 10) <= v <= (3, 13)):
            return 13
    elif v < (3, 10):
        return 13
    try:
        import pip  # noqa: F401
        import ssl  # noqa: F401
    except Exception:
        return 14
    return 0


def check_torch_only() -> int:
    try:
        import torch
        if not getattr(torch, "__file__", None):
            return 14
        if _parse_ver(getattr(torch, "__version__", "0")) < (2, 2, 0):
            return 15
    except Exception:
        return 14
    return 0


def check_ready() -> int:
    if not _arch_ok():
        return 11
    if sys.version_info < (3, 10):
        return 13
    try:
        import numpy as np
        import torch
    except Exception:
        return 14
    if not getattr(np, "__file__", None) or not getattr(torch, "__file__", None):
        return 14
    if _parse_ver(getattr(torch, "__version__", "0")) < (2, 2, 0):
        return 15
    if _parse_ver(getattr(np, "__version__", "0")) < (1, 24, 0):
        return 15
    if "weights_only" not in inspect.signature(torch.load).parameters:
        return 16
    try:
        x = torch.from_numpy(np.zeros((1, 4, 16), dtype=np.float32))
        mha = torch.nn.MultiheadAttention(16, 2, batch_first=True).eval()
        with torch.inference_mode():
            y, _ = mha(x, x, x, need_weights=False)
        if tuple(y.shape) != (1, 4, 16) or not bool(torch.isfinite(y).all()):
            return 17
    except Exception:
        return 18
    print(
        f"py={sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        f"|torch={torch.__version__}|numpy={np.__version__}|exe={sys.executable}"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("ready", "base", "pip", "torch"), default="ready")
    ap.add_argument("--wheel-range", action="store_true")
    args = ap.parse_args()
    if args.mode == "base":
        return check_base()
    if args.mode == "pip":
        return check_pip(args.wheel_range)
    if args.mode == "torch":
        return check_torch_only()
    return check_ready()


if __name__ == "__main__":
    raise SystemExit(main())
