"""Play Ironclad A10 using the frozen Instinct net and a public-view original-DLL host."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import logging
import os
from pathlib import Path
import queue
import random
import subprocess
import sys
import threading
import time


VERSION = "v0.114.0"
WEIGHT_HASH = "7a120410a90221e0889a787ece486af4aff3b87907b2fb5b7eade9ad14779a29"
PANEL_HASH = "31f1f3ffd315bedd9c0ca08090bd6bb997d755fd377216bba40a14ca9a0fc988"
POLICY = None
SETTINGS = {}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, record):
    with path.open("x", encoding="utf-8") as out:
        out.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        out.flush()
        os.fsync(out.fileno())


class RefereeTransport:
    """Only this transport receives the panel seed. Expose the author's referee API."""

    def __init__(self, private_seed):
        self.private_seed = private_seed
        self.seq = 0
        self.started = False
        self.terminal = None
        self.last_decision = None
        self.counts = Counter()
        self.action_hash = hashlib.sha256()
        self.host_seconds = 0.0
        self.world_errors = []
        self.responses = queue.Queue()
        env = os.environ.copy()
        for key in ("STS2_AUDIT_OPENER", "STS2_REFEREE_DIAG", "STS2_CRYSTAL_SPHERE_REVEAL",
                    "STS2_REVEAL_DRAW_ORDER"):
            env.pop(key, None)
        env.update(STS2_REFEREE="1", STS2_GAME_VERSION=VERSION)
        self.proc = subprocess.Popen(
            [str(SETTINGS["dotnet"]), str(SETTINGS["host"])],
            cwd=str(SETTINGS["host"].parent), env=env, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
            errors="replace", bufsize=1,
        )
        self.out_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self.err_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self.out_thread.start()
        self.err_thread.start()

    def _read_stdout(self):
        try:
            for raw in self.proc.stdout:
                if raw.lstrip().startswith("{"):
                    self.responses.put(json.loads(raw))
        finally:
            self.responses.put(None)

    def _read_stderr(self):
        from sts2_client import is_world_error_line
        for line in self.proc.stderr:
            if is_world_error_line(line):
                self.world_errors.append(line.strip()[:240])

    def read(self):
        try:
            response = self.responses.get(timeout=90)
        except queue.Empty as exc:
            raise RuntimeError("host_response_timeout") from exc
        if response is None:
            raise RuntimeError("headless_host_exited")
        return response

    def info(self):
        ready = self.read()
        if (ready.get("type") != "ready" or ready.get("game_version") != VERSION
                or ready.get("referee") is not True or ready.get("keyed_rng") is not False):
            raise ValueError("Expected original RNG and public referee mode")
        return ready

    def send(self, message):
        before = time.monotonic()
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()
        obs = self.read()
        self.host_seconds += time.monotonic() - before
        if obs.get("type") == "error":
            raise RuntimeError("referee_rejected_action: " + str(obs.get("message", ""))[:220])
        if obs.get("type") not in {"decision", "game_over", "run_complete"}:
            raise RuntimeError("unexpected_referee_message: " + str(obs.get("type")))
        self.seq += 1
        self.last_decision = obs.get("decision")
        self.counts[self.last_decision or obs["type"]] += 1
        done = self.last_decision == "game_over" or obs["type"] in ("run_complete", "game_over")
        if done:
            self.terminal = obs.get("victory") if "victory" in obs else obs.get("player_won")
            if not isinstance(self.terminal, bool):
                raise ValueError("Terminal message has no explicit win flag")
        return [{"episode_id": "local", "seq": self.seq, "status": "done" if done else "running",
                 "observation": obs}]

    def start(self, character, ascension):
        if self.started or character != "Ironclad" or ascension != 10:
            raise RuntimeError("Refused to restart or change the run configuration")
        self.started = True
        return self.send({"cmd": "start_run", "character": "IRONCLAD", "ascension": 10,
                          "seed": self.private_seed, "interactive_potion_swap": True})

    def step(self, actions):
        [action] = actions
        if action["seq"] != self.seq:
            raise RuntimeError("Refused a duplicate or out-of-order action")
        command = {"cmd": "action", "action": action["action"], "args": action.get("args", {})}
        self.action_hash.update(json.dumps(command, sort_keys=True).encode("utf-8") + b"\n")
        return self.send(command)

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait(timeout=10)
        self.err_thread.join(timeout=5)


def refuse_search(*args, **kwargs):
    raise RuntimeError("policy_unavailable: an untrained fallback would be required")


def initialize(config):
    global POLICY, SETTINGS
    SETTINGS = config
    os.environ["STS2_GAME_VERSION"] = VERSION
    os.environ["STS2_MIRROR_OBSERVE"] = "1"
    os.environ["STS2_CRYSTAL_SPHERE_INTERACTIVE"] = "1"
    sys.path.insert(0, str(config["native"]))
    sys.path.insert(0, str(config["source"] / "sts2-pycli/python"))
    import headless_eval
    import realgame_instinct
    from bench_agents.instinct_policy import InstinctPolicy
    realgame_instinct.WEIGHTS_RELPATH = config["weights"]
    POLICY = InstinctPolicy("Ironclad", 10, VERSION)
    if not POLICY.adv.available:
        raise RuntimeError("Failed to load Instinct weights")
    # The upstream driver can delegate an unsupported move to MCTS or a second
    # policy. Neither has a role in this evaluation, including in-fight card selects.
    headless_eval.pick_combat_action_headless = refuse_search
    headless_eval.pick_noncombat_action_ppo = refuse_search
    headless_eval.CombatMirror.search_choice_picks = refuse_search
    logging.basicConfig(level=logging.ERROR)


def play(job):
    from bench_agents.referee_game import RefereeGame
    import headless_eval
    from sts2_hint.recommender import RecommendConfig

    index, private_seed = job
    base = {"panel_index": index, "seed": private_seed, "character": "IRONCLAD", "ascension": 10}
    path = SETTINGS["out"]
    write_json(path / "started" / f"{index:04d}.json", base)
    transport = None
    now = time.monotonic()
    row = dict(base, result="error")
    try:
        transport = RefereeTransport(private_seed)
        game = RefereeGame(transport)
        POLICY.new_run()
        config = RecommendConfig(character="Ironclad", hidden_info="beliefdraw", seed=0)
        # The upstream driver's seed is a constant, independent of the private
        # panel. Only RefereeTransport.start passes the real value to the DLL.
        outcome = headless_eval.play_one_headless_session(
            random.Random(0), run_index=index, character="Ironclad", seed=0,
            ascension=10, instinct=POLICY, game=game, shadow=False, mcts_cfg=config,
            ppo_policies=None, sims_regular=0, sims_boss=0, max_steps=20000, max_run_seconds=1800,
        )
        row.update(act=outcome.act, floor=outcome.floor, decisions=outcome.decisions,
                   driver_result=outcome.result, unsupported=dict(POLICY.unavailable),
                   fallbacks=outcome.fallback_count)
        if (outcome.result in ("victory", "defeat") and isinstance(transport.terminal, bool)
                and outcome.won == transport.terminal and not outcome.fallback_count):
            row["result"] = "win" if transport.terminal else "loss"
        else:
            row["error"] = outcome.error or outcome.result
    except Exception as error:
        row["error"] = str(error)
    finally:
        if transport is not None:
            transport.close()
            row["last_decision"] = transport.last_decision
            row["actions_sha256"] = transport.action_hash.hexdigest()
            row["host_seconds"] = round(transport.host_seconds, 3)
            row["wire_decisions"] = dict(transport.counts)
            if transport.world_errors:
                row.update(result="host_error", host_errors=transport.world_errors[:3])
    row["seconds"] = round(time.monotonic() - now, 3)
    write_json(path / "episodes" / f"{index:04d}.json", row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "native", "host", "dotnet", "weights", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--debug-seeds", nargs="+")
    group.add_argument("--panel", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    config = {k: getattr(args, k).resolve() for k in ("source", "native", "host", "dotnet", "weights", "out")}
    if sha256(config["weights"]) != WEIGHT_HASH:
        raise ValueError("Incorrect frozen Instinct checkpoint")
    if args.panel and sha256(args.panel) != PANEL_HASH:
        raise ValueError("Incorrect frozen Ironclad panel")
    seeds = args.panel.read_text(encoding="utf-8").splitlines() if args.panel else args.debug_seeds
    if len(set(seeds)) != len(seeds) or (args.panel and len(seeds) != 1000):
        raise ValueError("Invalid or repeated panel seeds")
    out = config["out"]
    out.mkdir(parents=True, exist_ok=False)
    (out / "started").mkdir()
    (out / "episodes").mkdir()
    write_json(out / "config.json", dict(model="Instinct", game_version=VERSION,
               source_commit="7d6d9e97d5a21e307c4afcd0b2d3eca1c4fecbbb",
               weight_sha256=WEIGHT_HASH, host_sha256=sha256(config["host"]),
               native_sha256=sha256(config["native"] / "sts2_rs.pyd"),
               profile_sha256=sha256(config["host"].parent / "veteran-profile.json"),
               runner_sha256=sha256(Path(__file__)),
               panel_sha256=PANEL_HASH if args.panel else None, workers=args.workers))
    with (out / "episodes.jsonl").open("x", encoding="utf-8") as results:
        with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(config,)) as pool:
            for row in pool.map(play, enumerate(seeds)):
                results.write(json.dumps(row, ensure_ascii=False) + "\n")
                results.flush()
                print(row["panel_index"], row["result"], row.get("error", ""), flush=True)


if __name__ == "__main__":
    main()
