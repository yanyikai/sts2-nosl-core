"""Time one cold sts2-sim host per game with a resident, greedy SpireNet policy."""

from collections.abc import Callable
import json
import os
from pathlib import Path
from select import select
import subprocess
import sys
from time import perf_counter


def make_simulator(base: Path, policy=None, host=None) -> Callable[[str], dict]:
    """Load the frozen Ironclad A10 EMA once outside the per-game timer."""
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Run this timing experiment on Inspire Linux")
    base = base.resolve(strict=True)
    dotnet = (base / "dotnet/dotnet").resolve(strict=True)
    host = Path(host or os.environ.get("STS2_TIMING_PROBE", base / "build/tag/PolicyProbe.dll")).resolve(strict=True)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from sts2_sim_policy_probe.spirenet_policy import PublicFrame
    from sts2_timing.policy import make_policy

    if policy is None:
        policy = make_policy(base)
    from spire import schema
    from spire.proto import parse_frame
    from spire.synth import FrameBuilder

    def play(seed: str) -> dict:
        steps = 0
        first_decision_s = None
        sent = None
        policy.reset()
        start = perf_counter()
        with subprocess.Popen([dotnet, host, seed, "IRONCLAD"], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, encoding="utf-8", bufsize=1) as proc:
            try:
                while True:
                    # The probe emits exactly one JSON line, then waits for our reply.
                    if not select([proc.stdout], [], [], 90)[0]:
                        raise TimeoutError(f"Timed out waiting for simulator frame {steps}")
                    line = proc.stdout.readline()
                    received = perf_counter() - start
                    if sent is not None and hasattr(policy, "engine_step_s"):
                        policy.engine_step_s += perf_counter() - sent
                    if not line:
                        raise RuntimeError(f"Simulator exited before settlement at decision {steps}")
                    frame = json.loads(line)
                    if frame["type"] == "terminal":
                        outcomes = {"Victory": "win", "PlayerDefeated": "loss"}
                        if not steps or frame["outcome"] not in outcomes:
                            raise RuntimeError(f"Unexpected simulator termination: {frame['outcome']}")
                        if proc.wait(timeout=15) != 0:
                            raise RuntimeError(f"Simulator failed after settlement (exit {proc.returncode})")
                        return dict(seconds=received, steps=steps, outcome=outcomes[frame["outcome"]],
                                    floor=frame["floor"], first_decision_s=first_decision_s)
                    if frame["type"] != "decision" or frame["seq"] != steps:
                        raise ValueError(f"Unexpected simulator frame at decision {steps}")
                    if steps >= 20_000:
                        raise RuntimeError("Simulator reached the 20,000-decision cap")
                    if frame["detail"]["character"] != "IRONCLAD" or frame["obs"]["ascensionLevel"] != 10:
                        raise ValueError("Simulator frame is not Ironclad A10")
                    if not steps:
                        first_decision_s = received
                    # Event menus keep locked positions in the visible options list.
                    if frame["screen"] == "Event":
                        obs = frame["obs"]
                        choices = obs["candidates"]
                        visible = frame["detail"]["context"]
                        enabled = [i for i, row in enumerate(choices) if obs["legalActionMask"][row["slotIndex"]]]
                        if len(enabled) != len(choices):
                            if not enabled or not visible or len(choices) != len(visible):
                                raise ValueError("Cannot map enabled event options to display rows")
                            obs["candidates"] = [choices[i] for i in enabled]
                            frame["detail"]["context"] = [visible[i] for i in enabled]
                    projection = PublicFrame(schema, FrameBuilder(), policy.vocab, policy.extra, policy.cards)
                    packed, slots = projection.encode(frame)
                    model_frame = parse_frame(packed)
                    if hasattr(policy, "projection_s"):
                        policy.projection_s += perf_counter() - start - received
                    slot = slots[policy.choose(model_frame)]
                    if slot not in {row["slotIndex"] for row in frame["obs"]["candidates"]} or not frame["obs"]["legalActionMask"][slot]:
                        raise ValueError(f"Model selected an illegal action at decision {steps}")
                    sent = perf_counter()
                    proc.stdin.write(json.dumps({"seq": steps, "slot": int(slot)}) + "\n")
                    proc.stdin.flush()
                    steps += 1
            finally:
                if proc.poll() is None:
                    proc.kill()

    return play
