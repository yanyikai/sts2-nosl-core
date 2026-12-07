"""Strict NoSL referee bridge to the local original-DLL Sts2Headless host.

Only this module holds the real run seed. It starts Sts2Headless.dll with
STS2_REFEREE=1 (public allow-list projection, sorted draw pile, hidden enemy
AI internals stripped) and enforces sequential action execution without reloads.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time
from typing import Any


VERSION = "v0.114.0"
DEFAULT_DOTNET_REL = Path("runs/engine-deploy/dotnet-win/dotnet.exe")
DEFAULT_HOST_REL = Path("runs/instinct-20261203/player-host/bin-1ms/Sts2Headless.dll")
DEFAULT_SEEDS_REL = Path("runs/baseline-20261203/seeds.txt")
DEFAULT_RL_PANEL_REL = Path("docs/ironclad-four-policy-pairs.csv")

# Environment variables that could expose hidden info or diagnostics; always stripped.
FORBIDDEN_ENV_KEYS = (
    "STS2_AUDIT_OPENER",
    "STS2_REFEREE_DIAG",
    "STS2_CRYSTAL_SPHERE_REVEAL",
    "STS2_REVEAL_DRAW_ORDER",
)

# Fields that must NEVER appear in any observation passed to a policy/LLM.
FORBIDDEN_OBS_KEYS = {
    "rng",
    "seed",
    "move_state",
    "ai",
    "base_damage",
    "draw_pile_top",
    "draw_pile_bottom",
}


def resolve_repo_root(start: Path | None = None) -> Path:
    cur = (start or Path(__file__)).resolve()
    for parent in [cur, *cur.parents]:
        if (parent / "examples" / "llm_eval" / "referee_host.py").is_file():
            return parent
    return Path.cwd().resolve()


def resolve_default_dotnet(root: Path) -> Path:
    candidate = root / DEFAULT_DOTNET_REL
    if candidate.exists():
        return candidate
    return Path("dotnet")


def resolve_default_host(root: Path) -> Path:
    return (root / DEFAULT_HOST_REL).resolve()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scan_forbidden_keys(obj: Any, prefix: str = "") -> list[str]:
    """Recursively verify that no hidden-state key exists in a referee payload."""
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else str(k)
            if k in FORBIDDEN_OBS_KEYS:
                hits.append(path)
            # draw_pile[].index is also explicitly forbidden by RefereeView.
            if k == "index" and prefix.endswith("draw_pile[]"):
                hits.append(path)
            hits.extend(scan_forbidden_keys(v, path))
    elif isinstance(obj, list):
        item_prefix = f"{prefix}[]"
        for item in obj:
            hits.extend(scan_forbidden_keys(item, item_prefix))
    return hits


class RefereeHostSession:
    """Single-run strict NoSL transport wrapping Sts2Headless.dll."""

    def __init__(
        self,
        *,
        dotnet_path: Path,
        host_dll: Path,
        character: str = "IRONCLAD",
        ascension: int = 10,
        private_seed: str,
        game_version: str = VERSION,
        read_timeout_s: float = 90.0,
    ) -> None:
        self.dotnet_path = Path(dotnet_path)
        self.host_dll = Path(host_dll)
        self.character = character.upper()
        self.ascension = int(ascension)
        self._private_seed = str(private_seed)
        self.game_version = game_version
        self.read_timeout_s = float(read_timeout_s)

        self.started = False
        self.closed = False
        self.seq = 0
        self.terminal_won: bool | None = None
        self.last_decision: str | None = None
        self.wire_counts: Counter[str] = Counter()
        self.action_hash = hashlib.sha256()
        self.host_seconds = 0.0
        self.stderr_errors: list[str] = []
        self.ready_info: dict[str, Any] | None = None

        self._stdout_queue: queue.Queue[dict[str, Any] | None] = queue.Queue()
        env = os.environ.copy()
        for key in FORBIDDEN_ENV_KEYS:
            env.pop(key, None)
        env["STS2_REFEREE"] = "1"
        env["STS2_GAME_VERSION"] = self.game_version

        self._proc = subprocess.Popen(
            [str(self.dotnet_path), str(self.host_dll)],
            cwd=str(self.host_dll.parent),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self._out_thread = threading.Thread(target=self._pump_stdout, daemon=True)
        self._err_thread = threading.Thread(target=self._pump_stderr, daemon=True)
        self._out_thread.start()
        self._err_thread.start()

    def _pump_stdout(self) -> None:
        assert self._proc.stdout is not None
        try:
            for raw in self._proc.stdout:
                stripped = raw.lstrip()
                if stripped.startswith("{"):
                    try:
                        self._stdout_queue.put(json.loads(stripped))
                    except json.JSONDecodeError:
                        self.stderr_errors.append(f"bad_stdout_json: {stripped[:180]}")
        finally:
            self._stdout_queue.put(None)

    def _pump_stderr(self) -> None:
        assert self._proc.stderr is not None
        for line in self._proc.stderr:
            text = line.strip()
            if any(tag in text for tag in ("[ERROR]", "Exception", "[REFEREE] error")):
                self.stderr_errors.append(text[:240])

    def _read_message(self) -> dict[str, Any]:
        try:
            msg = self._stdout_queue.get(timeout=self.read_timeout_s)
        except queue.Empty as exc:
            raise RuntimeError("host_response_timeout") from exc
        if msg is None:
            err_tail = "; ".join(self.stderr_errors[-3:])
            raise RuntimeError(f"headless_host_exited: {err_tail}")
        return msg

    def handshake(self) -> dict[str, Any]:
        ready = self._read_message()
        if (
            ready.get("type") != "ready"
            or ready.get("game_version") != self.game_version
            or ready.get("referee") is not True
            or ready.get("keyed_rng") is not False
        ):
            raise RuntimeError(f"invalid_referee_handshake: {ready}")
        self.ready_info = ready
        return ready

    def _send(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self._proc.stdin is not None
        t0 = time.monotonic()
        self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()
        obs = self._read_message()
        self.host_seconds += time.monotonic() - t0

        msg_type = obs.get("type")
        if msg_type == "error":
            raise RuntimeError(f"referee_rejected_action: {obs.get('code', 'unknown')}")
        if msg_type not in {"decision", "game_over", "run_complete"}:
            raise RuntimeError(f"unexpected_referee_message: {msg_type}")

        leaks = scan_forbidden_keys(obs)
        if leaks:
            raise RuntimeError(f"nosl_visibility_violation: {leaks[:5]}")

        self.seq += 1
        decision = obs.get("decision") or msg_type
        self.last_decision = decision
        self.wire_counts[decision] += 1

        if decision == "game_over" or msg_type in ("game_over", "run_complete"):
            won = obs.get("victory") if "victory" in obs else obs.get("player_won")
            if not isinstance(won, bool):
                raise RuntimeError("terminal_missing_victory_flag")
            self.terminal_won = won
        return obs

    def start_run(self) -> dict[str, Any]:
        if self.started:
            raise RuntimeError("nosl_violation: start_run called more than once")
        if self.ready_info is None:
            self.handshake()
        self.started = True
        return self._send(
            {
                "cmd": "start_run",
                "character": self.character,
                "ascension": self.ascension,
                "seed": self._private_seed,
                "interactive_potion_swap": True,
            }
        )

    def step(self, action: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self.started:
            raise RuntimeError("step called before start_run")
        if self.terminal_won is not None:
            raise RuntimeError("step called after run already terminated")
        cmd: dict[str, Any] = {"cmd": "action", "action": action, "args": args or {}}
        self.action_hash.update(json.dumps(cmd, sort_keys=True).encode("utf-8") + b"\n")
        return self._send(cmd)

    def is_done(self, obs: dict[str, Any]) -> bool:
        return (
            self.terminal_won is not None
            or obs.get("decision") == "game_over"
            or obs.get("type") in ("game_over", "run_complete")
        )

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            if self._proc.poll() is None:
                self._proc.kill()
            self._proc.wait(timeout=10)
        except Exception:
            pass
        try:
            self._out_thread.join(timeout=2)
            self._err_thread.join(timeout=2)
        except Exception:
            pass

    def __enter__(self) -> "RefereeHostSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
