"""Time a fresh original-game host with the resident SpireNet Ironclad A10 EMA."""

from collections.abc import Callable
import json
import os
from pathlib import Path
import sys
from time import perf_counter


def make_original(base: Path, policy=None) -> Callable[[str], dict]:
    if sys.platform != "linux":
        raise RuntimeError("Run this timing experiment on Inspire Linux")
    base = base.resolve(strict=True)
    source = base / "original/spirenet-2.1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(source / "py"))
    from spire.actor import EpisodeJob, parse_lineup
    from spire.host import HostConfig, HostProcess
    from spire.schema import G, ResetFlag, TerminalReason
    from spire_baseline import GAME_SHA256, MARKER, RELEASE_MANIFEST_SHA256, verify_hash
    from sts2_timing.policy import make_policy

    manifest = source / "models/manifest.json"
    verify_hash(manifest, RELEASE_MANIFEST_SHA256)
    model = next(m for m in json.loads(manifest.read_bytes())["models"] if m["character"] == "IRONCLAD")
    verify_hash(source / "host/game/sts2.dll", GAME_SHA256)
    binary = source / "host/out/bin/SpireHost/release"
    if MARKER.encode("ascii") not in (binary / "SpireHost.Obs.dll").read_bytes():
        raise ValueError("Original host is missing the NoSL observation marker")
    audit = source / "host/out/nosl-audit"
    for name in ("encoder-audit.json", "observation-leak-test.json"):
        if json.loads((audit / name).read_bytes()).get("ok") is not True:
            raise ValueError(f"Original host failed {name}")
    profile = source.parent / "veteran-profile.json"
    verify_hash(profile, (audit / "veteran-profile.sha256").read_text().strip())

    if policy is None:
        policy = make_policy(base)
    flags = int(model["reset_flags"])
    recorded_flags = policy.extra.get("actor_reset_flags")
    if flags & int(ResetFlag.HIDDEN) or (recorded_flags is not None and int(recorded_flags) != flags):
        raise ValueError("Checkpoint reset flags disagree with the release manifest")
    characters = parse_lineup("IRONCLAD", policy.vocab)
    env = dict(os.environ, SPIREHOST_GAME_DIR=str(source / "host/game"),
               DOTNET_ROOT=str(base / "dotnet"), STS2_NOSL_VETERAN_PROFILE=str(profile), LC_ALL="C.UTF-8")
    env.pop("STS2_NOSL_EXPORT_PROFILE", None)
    config = HostConfig(command=(str(base / "dotnet/dotnet"), str(binary / "SpireHost.dll"), "--serve"),
                        cwd=str(source / "py"), env=env, transport="stdio", log_path=os.devnull,
                        expected_hashes=(policy.vocab.hash, int(policy.extra["catalog_hash"])), max_restarts=0,
                        start_timeout=90, reset_timeout=90, step_timeout=90)

    def play(seed: str) -> dict:
        reset = EpisodeJob(characters, "IRONCLAD", 10, seed).reset_cmd(flags, max_decisions=20_000)
        policy.reset()
        start = perf_counter()
        with HostProcess(config) as host:
            frame = host.reset_with(reset)
            first_decision_s = perf_counter() - start
            while not frame.is_terminal:
                if frame.hd_rows >= 0 or frame.gvals[G.N_SEATS] != 1 or frame.gvals[G.ASCENSION] != 10:
                    raise ValueError("Expected a visible single-player A10 observation")
                if frame.step_id >= 20_000:
                    raise RuntimeError("Original host reached the 20,000-decision cap")
                slot = policy.choose(frame)
                if not 0 <= slot < frame.n_actions:
                    raise ValueError(f"Model selected an illegal action at decision {frame.step_id}")
                tick = perf_counter()
                frame = host.step(slot)
                if hasattr(policy, "engine_step_s"):
                    policy.engine_step_s += perf_counter() - tick
            seconds = perf_counter() - start
            reason = TerminalReason(frame.gvals[G.TERMINAL_REASON])
            outcome = {TerminalReason.WIN: "win", TerminalReason.DEATH: "loss"}.get(reason)
            if outcome is None or not frame.step_id:
                raise RuntimeError(f"Original host stopped at decision {frame.step_id}: {reason.name}")
            return dict(seconds=seconds, first_decision_s=first_decision_s, steps=int(frame.step_id),
                        outcome=outcome, floor=int(frame.gvals[G.TOTAL_FLOOR]))

    return play
