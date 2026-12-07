"""Adapter directory discovery, lightweight zip metadata probe, and SHA-256 caching.

Supports hot-watching ``adapters/`` directories without loading tensors during scans,
strict path allow-listing, and SHA-256 matching against the loaded SpireNet base model.
"""
from __future__ import annotations

import hashlib
import os
import pickletools
import re
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from combat_fork import ADAPTER_FORMAT_V1

_NAT_SPLIT_RE = re.compile(r"(\d+)")
_SHA256_CACHE: dict[tuple[str, int, int], str] = {}
_ADAPTER_PROBE_CACHE: dict[tuple[str, int, int], "AdapterMeta"] = {}
_MAX_PKL_PROBE_BYTES = 4 * 1024 * 1024
_FAILED_ADAPTER_COOLDOWN_S = 30.0


def _natural_sort_key(path: Path) -> tuple[Any, ...]:
    parts = _NAT_SPLIT_RE.split(path.name.lower())
    return tuple((0, int(p)) if p.isdigit() else (1, p) for p in parts)


def _file_stat_sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def compute_file_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of ``path``, cached by ``(resolved, mtime_ns, size)``."""
    rp = Path(path).resolve()
    sig = _file_stat_sig(rp)
    key = (str(rp), sig[0], sig[1]) if sig is not None else None
    if key is not None and key in _SHA256_CACHE:
        return _SHA256_CACHE[key]
    h = hashlib.sha256()
    with rp.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest().lower()
    if key is not None:
        _SHA256_CACHE[key] = digest
    return digest


def default_adapters_dirs(repo_dir: Path) -> list[Path]:
    """Return default adapter directories: per-user data dir first, then repo-local ``adapters/``."""
    dirs: list[Path] = []
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            dirs.append(Path(local_app) / "SpireCombat" / "adapters")
            dirs.append(Path(local_app) / "SpireAdvisor" / "adapters")
    elif sys.platform == "darwin":
        home = Path.home()
        dirs.append(home / "Library" / "Application Support" / "SpireCombat" / "adapters")
        dirs.append(home / "Library" / "Application Support" / "SpireAdvisor" / "adapters")
    else:
        xdg = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
        dirs.append(xdg / "SpireCombat" / "adapters")
        dirs.append(xdg / "SpireAdvisor" / "adapters")
    dirs.append(repo_dir / "adapters")
    out: list[Path] = []
    seen: set[Path] = set()
    for d in dirs:
        try:
            rp = d.resolve()
        except OSError:
            rp = d
        if rp not in seen:
            seen.add(rp)
            out.append(d)
    return out


@dataclass(frozen=True)
class AdapterMeta:
    path: Path
    format: str | None
    base_weights_sha256: str | None
    updates: int | None
    samples_seen: int | None
    valid_format: bool
    probe_error: str | None = None


def probe_adapter_file(path: Path) -> AdapterMeta:
    """Fast, zero-tensor metadata probe reading only ``data.pkl`` inside a PyTorch zip file (~1 ms)."""
    rp = Path(path).resolve()
    sig = _file_stat_sig(rp)
    key = (str(rp), sig[0], sig[1]) if sig is not None else None
    if key is not None and key in _ADAPTER_PROBE_CACHE:
        return _ADAPTER_PROBE_CACHE[key]

    fmt: str | None = None
    base_sha: str | None = None
    updates: int | None = None
    samples_seen: int | None = None
    probe_error: str | None = None

    try:
        if zipfile.is_zipfile(rp):
            with zipfile.ZipFile(rp, "r") as zf:
                pkl_info = next((zi for zi in zf.infolist() if zi.filename.endswith("data.pkl")), None)
                if pkl_info is not None and 0 < pkl_info.file_size <= _MAX_PKL_PROBE_BYTES:
                    raw = zf.read(pkl_info.filename)
                    prev_key: str | None = None
                    for op, arg, _pos in pickletools.genops(raw):
                        name = op.name
                        if name in (
                            "SHORT_BINUNICODE",
                            "BINUNICODE",
                            "BINUNICODE8",
                            "UNICODE",
                            "SHORT_BINSTRING",
                            "BINSTRING",
                            "STRING",
                        ):
                            s = arg if isinstance(arg, str) else arg.decode("utf-8", "ignore")
                            if prev_key == "format" and fmt is None:
                                fmt = s
                                prev_key = None
                            elif prev_key == "base_weights_sha256" and base_sha is None:
                                base_sha = s.strip().lower()
                                prev_key = None
                            else:
                                prev_key = s
                        elif name in ("BININT", "BININT1", "BININT2", "LONG1", "LONG4", "INT", "LONG"):
                            if prev_key == "updates" and updates is None:
                                updates = int(arg)
                            elif prev_key == "samples_seen" and samples_seen is None:
                                samples_seen = int(arg)
                            prev_key = None
                        elif name not in ("MEMOIZE", "BINPUT", "LONG_BINPUT", "PUT"):
                            prev_key = None
    except Exception as e:
        probe_error = f"{type(e).__name__}: {e}"

    meta = AdapterMeta(
        path=rp,
        format=fmt,
        base_weights_sha256=base_sha if (base_sha and len(base_sha) == 64) else None,
        updates=updates,
        samples_seen=samples_seen,
        valid_format=(fmt == ADAPTER_FORMAT_V1 and base_sha is not None and len(base_sha) == 64),
        probe_error=probe_error,
    )
    if key is not None:
        _ADAPTER_PROBE_CACHE[key] = meta
    return meta


class AdapterRegistry:
    """Manages discovery, hot-rescanning, allow-listed resolution, and auto-matching of adapters."""

    def __init__(
        self,
        adapters_dir: Path | None = None,
        extra_adapters_dirs: Sequence[Path] = (),
        *,
        explicit_adapter_path: Path | None = None,
    ) -> None:
        self.adapters_dir: Path | None = Path(adapters_dir).resolve() if adapters_dir is not None else None
        self.extra_adapters_dirs: tuple[Path, ...] = tuple(
            Path(d).resolve() for d in extra_adapters_dirs if d is not None
        )
        self._explicit_dir: Path | None = (
            Path(explicit_adapter_path).resolve().parent
            if explicit_adapter_path is not None
            else None
        )
        self._last_scan_ts: float = 0.0
        self._last_dir_sig: Any = None
        self._cached_files: list[Path] = []
        self._failed: dict[Path, float] = {}
        self._failed_sigs: dict[Path, tuple[int, int] | None] = {}

    def search_dirs(self) -> list[Path]:
        dirs: list[Path] = []
        if self.adapters_dir is not None:
            dirs.append(self.adapters_dir)
        dirs.extend(self.extra_adapters_dirs)
        out: list[Path] = []
        seen: set[Path] = set()
        for d in dirs:
            rp = d.resolve()
            if rp not in seen:
                seen.add(rp)
                out.append(rp)
        return out

    def allowed_dirs(self) -> list[Path]:
        dirs = self.search_dirs()
        if self._explicit_dir is not None:
            ed = self._explicit_dir.resolve()
            if ed not in dirs:
                dirs.append(ed)
        return dirs

    def is_path_allowed(self, rp: Path) -> bool:
        if rp.suffix.lower() != ".pt":
            return False
        for d in self.allowed_dirs():
            if rp != d and rp.is_relative_to(d):
                return True
        return False

    def _dir_signature(self) -> tuple[tuple[str, int, tuple[tuple[str, int, int], ...]], ...] | None:
        dirs = self.search_dirs()
        if not dirs:
            return None
        out: list[tuple[str, int, tuple[tuple[str, int, int], ...]]] = []
        any_exist = False
        for d in dirs:
            if not d.is_dir():
                continue
            any_exist = True
            try:
                dir_mtime = d.stat().st_mtime_ns
                entries: list[tuple[str, int, int]] = []
                for p in sorted(d.glob("*.pt"), key=_natural_sort_key):
                    try:
                        st = p.stat()
                        if p.is_file():
                            entries.append((p.name, st.st_mtime_ns, st.st_size))
                    except OSError:
                        continue
                out.append((str(d), dir_mtime, tuple(entries)))
            except OSError:
                continue
        return tuple(out) if any_exist else None

    def active_failed(self) -> set[Path]:
        now = time.monotonic()
        active: set[Path] = set()
        for fp, until in list(self._failed.items()):
            cur_sig = _file_stat_sig(fp)
            if cur_sig != self._failed_sigs.get(fp) or now >= until:
                self._failed.pop(fp, None)
                self._failed_sigs.pop(fp, None)
            else:
                active.add(fp)
        return active

    def mark_failed(self, path: Path, *, cooldown_s: float = _FAILED_ADAPTER_COOLDOWN_S) -> None:
        rp = Path(path).resolve()
        self._failed[rp] = time.monotonic() + cooldown_s
        self._failed_sigs[rp] = _file_stat_sig(rp)

    def clear_failed(self, path: Path | None = None) -> None:
        if path is None:
            self._failed.clear()
            self._failed_sigs.clear()
        else:
            rp = Path(path).resolve()
            self._failed.pop(rp, None)
            self._failed_sigs.pop(rp, None)

    def scan(self, *, force: bool = False, min_interval: float = 2.0) -> list[Path]:
        now = time.monotonic()
        if not force and (now - self._last_scan_ts) < min_interval:
            return list(self._cached_files)
        self._last_scan_ts = now
        sig = self._dir_signature()
        if not force and sig == self._last_dir_sig:
            return list(self._cached_files)
        self._last_dir_sig = sig
        found: list[Path] = []
        seen: set[Path] = set()
        for d in self.search_dirs():
            if not d.is_dir():
                continue
            for p in sorted(d.glob("*.pt"), key=_natural_sort_key):
                if p.is_file():
                    rp = p.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        found.append(rp)
        self._cached_files = found
        return list(found)

    def list_entries(
        self,
        *,
        base_sha256: str | None,
        active_path: Path | None,
        refresh: bool = False,
    ) -> list[tuple[Path, dict[str, Any]]]:
        if refresh:
            self.clear_failed()
        paths = self.scan(force=refresh)
        active_rp = active_path.resolve() if active_path is not None else None
        if active_rp is not None and active_rp.is_file() and active_rp not in paths:
            paths.append(active_rp)

        allowed = self.allowed_dirs()
        failed_set = self.active_failed()
        name_counts: dict[str, int] = {}
        for rp in paths:
            k = rp.name.lower()
            name_counts[k] = name_counts.get(k, 0) + 1

        def _safe_id(rp: Path) -> str:
            if name_counts.get(rp.name.lower(), 0) <= 1:
                return rp.name
            for idx, d in enumerate(allowed):
                if rp != d and rp.is_relative_to(d):
                    return f"{idx}/{rp.name}"
            return rp.name

        norm_base = base_sha256.strip().lower() if base_sha256 else None
        entries: list[tuple[Path, dict[str, Any]]] = []
        for rp in paths:
            meta = probe_adapter_file(rp)
            compatible = bool(
                meta.valid_format
                and norm_base is not None
                and meta.base_weights_sha256 == norm_base
            )
            entries.append(
                (
                    rp,
                    {
                        "id": _safe_id(rp),
                        "file": rp.name,
                        "stem": rp.stem,
                        "format": meta.format,
                        "base_weights_sha256": meta.base_weights_sha256,
                        "updates": meta.updates,
                        "samples_seen": meta.samples_seen,
                        "compatible": compatible,
                        "active": active_rp == rp,
                        "failed": rp in failed_set,
                    },
                )
            )
        entries.sort(key=lambda pair: (not pair[1]["compatible"], _natural_sort_key(Path(pair[1]["file"])), pair[1]["id"]))
        return entries

    def find_auto_adapter(
        self,
        *,
        character: str | None,
        base_sha256: str | None,
        refresh: bool = False,
    ) -> Path | None:
        """Select the best compatible adapter when ``selected_adapter == 'auto'``.

        Per spec: automatically mounts only when character is ``IRONCLAD`` and the adapter's
        ``base_weights_sha256`` matches the currently loaded base checkpoint.
        """
        if (character or "").upper() != "IRONCLAD" or not base_sha256:
            return None
        failed_set = self.active_failed()
        norm_base = base_sha256.strip().lower()
        matches: list[tuple[int, float, Path]] = []
        for rp in self.scan(force=refresh):
            if rp in failed_set or not rp.is_file():
                continue
            meta = probe_adapter_file(rp)
            if meta.valid_format and meta.base_weights_sha256 == norm_base:
                mtime = rp.stat().st_mtime if rp.is_file() else 0.0
                matches.append((meta.updates or 0, mtime, rp))
        if not matches:
            return None
        matches.sort(key=lambda item: (item[0], item[1], _natural_sort_key(item[2])), reverse=True)
        return matches[0][2]

    def resolve_selector(
        self,
        selector: str | Path,
        *,
        base_sha256: str | None,
        active_path: Path | None,
        refresh: bool = True,
    ) -> tuple[Path, str]:
        """Resolve an adapter selector strictly inside allowed adapter directories."""
        sel = str(selector).strip()
        if not sel or "\x00" in sel:
            raise ValueError(f"invalid adapter selector: {selector!r}")
        entries = self.list_entries(base_sha256=base_sha256, active_path=active_path, refresh=refresh)
        sel_low = sel.lower()
        for rp, info in entries:
            if info["id"] == sel or info["file"] == sel or info["stem"] == sel:
                return rp, str(info["id"])
        for rp, info in entries:
            if info["id"].lower() == sel_low or info["file"].lower() == sel_low or info["stem"].lower() == sel_low:
                return rp, str(info["id"])

        cand = Path(sel)
        if cand.is_absolute():
            rp = cand.resolve()
            if not self.is_path_allowed(rp):
                raise PermissionError(f"adapter path outside allowed adapters directories: {cand.name!r}")
            if not rp.is_file():
                raise FileNotFoundError(f"adapter checkpoint not found: {cand.name!r}")
            return rp, rp.name

        if "/" in sel or "\\" in sel or ".." in cand.parts:
            for base_dir in self.allowed_dirs():
                rp = (base_dir / cand).resolve()
                if self.is_path_allowed(rp) and rp.is_file():
                    return rp, rp.name
            raise PermissionError(f"adapter path outside allowed adapters directories: {cand.name!r}")

        raise FileNotFoundError(f"adapter checkpoint not found: {sel!r}")
