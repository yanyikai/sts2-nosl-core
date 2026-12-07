"""Time a resident SpireNet S49 training actor on new private Ironclad A10 games."""

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys
import time


class FreshGames:
    exhausted = False

    def __init__(self, base, ledger, lineup):
        from sts2_timing.fresh_panel import ALPHABET, native_identity

        self.alphabet = ALPHABET
        self.identity = native_identity()
        self.ledger = ledger
        self.lineup = lineup
        self.claims = base / "efficiency-1203/timing-identity-claims"
        self.claims.mkdir(parents=True, exist_ok=True)
        self.excluded = set()
        files = list((base / "panel").glob("*.txt"))
        for archive in (base / "timing-ironclad-24", base / "efficiency-1203"):
            for name in ("panel.txt", "warmup.txt"):
                files.extend(archive.rglob(name))
        for path in files:
            for seed in path.read_text(encoding="utf-8-sig").splitlines():
                if seed.strip() and not seed.startswith("old"):
                    self.excluded.add(self.identity(seed.strip()))

    def next_job(self, env_id):
        from spire.actor import EpisodeJob

        while True:
            seed = "A" + "".join(secrets.choice(self.alphabet) for _ in range(11))
            identity = self.identity(seed)
            if identity in self.excluded:
                continue
            digest = hashlib.sha256(identity.to_bytes(8, "big")).hexdigest()
            try:
                (self.claims / digest).mkdir()
            except FileExistsError:
                continue
            self.ledger.write(json.dumps(dict(env=env_id, seed=seed, identity_sha256=digest)) + "\n")
            self.ledger.flush()
            return EpisodeJob(self.lineup, "IRONCLAD", 10, seed)


def host_config(base, source, policy):
    from spire.host import HostConfig
    from spire_baseline import GAME_SHA256, MARKER, verify_hash

    binary = source / "host/out/bin/SpireHost/release"
    audit = source / "host/out/nosl-audit"
    profile = source.parent / "veteran-profile.json"
    verify_hash(source / "host/game/sts2.dll", GAME_SHA256)
    verify_hash(profile, (audit / "veteran-profile.sha256").read_text().strip())
    if MARKER.encode("ascii") not in (binary / "SpireHost.Obs.dll").read_bytes():
        raise ValueError("Missing NoSL observation marker")
    for name in ("encoder-audit.json", "observation-leak-test.json"):
        if json.loads((audit / name).read_bytes()).get("ok") is not True:
            raise ValueError(f"Original host failed {name}")
    env = dict(os.environ, SPIREHOST_GAME_DIR=str(source / "host/game"), DOTNET_ROOT=str(base / "dotnet"),
               STS2_NOSL_VETERAN_PROFILE=str(profile), LC_ALL="C.UTF-8", DOTNET_PROCESSOR_COUNT="1")
    env.pop("STS2_NOSL_EXPORT_PROFILE", None)
    return HostConfig(command=(str(base / "dotnet/dotnet"), str(binary / "SpireHost.dll"), "--serve"),
                      cwd=str(source / "py"), env=env, transport="stdio", log_path=os.devnull,
                      expected_hashes=(policy.vocab.hash, int(policy.extra["catalog_hash"])),
                      max_restarts=0, start_timeout=90, reset_timeout=90, step_timeout=90)


def measure(args, env_count, policy, actor_policy, config, host, reset_flags):
    from spire.actor import Actor, ActorConfig, parse_lineup
    from spire.host import HostProcess
    from spire.rewards import RewardConfig, RoomIds
    from spire.rollout import RolloutConfig, RolloutStore
    from spire.schema import G, Kind

    screens = Counter()
    live_envs = set()
    failures = []

    def decision(env_id, frame, row):
        if (frame.hd_rows >= 0 or frame.gvals[G.N_SEATS] != 1 or frame.gvals[G.ASCENSION] != 10
                or not 0 <= row < frame.n_actions):
            raise ValueError("Unexpected hidden, non-A10 or illegal decision")
        live_envs.add(env_id)
        screens[Kind(int(frame.gvals[G.KIND])).name] += 1

    def ended(episode):
        if episode.result not in ("win", "loss", "shutdown"):
            failures.append(episode.result)

    rollout = RolloutStore(lambda _: None, RoomIds.from_vocab(policy.vocab),
                           config=RolloutConfig(**config["rollout"]),
                           rewards=RewardConfig(**dict(config["rewards"], gamma=config["ppo"]["gae"]["gamma"])),
                           beh_temp=True, record_prog=True)
    actor_config = ActorConfig(mode="train", reset_flags=reset_flags, max_episode_decisions=20_000,
                               max_batch=config["actor"]["max_batch"], min_group=config["actor"]["min_group"],
                               max_wait_ms=config["actor"]["max_wait_ms"], max_inflight=2,
                               report_interval=float("inf"))
    with ExitStack() as stack:
        ledger = stack.enter_context((args.out / f"dispatched-{env_count}.jsonl").open("x", encoding="ascii"))
        games = FreshGames(args.base, ledger, parse_lineup("IRONCLAD", policy.vocab))
        start = time.monotonic()
        hosts = [stack.enter_context(HostProcess(host)) for _ in range(env_count)]
        actor = Actor(hosts, actor_policy, policy.tokenizer, games, actor_config, store=rollout,
                      on_decision=decision, on_episode=ended)
        warm_start = None
        measured_start = None
        graph_count_start = 0
        report = None

        def window():
            nonlocal warm_start, measured_start, graph_count_start, report
            now = time.monotonic()
            if failures:
                raise RuntimeError(f"Host terminated abnormally: {failures}")
            if warm_start is None:
                if len(live_envs) == env_count:
                    warm_start = now
                elif now - start > 180 + 10 * env_count:
                    raise TimeoutError("Not all original hosts produced their first real decision")
            elif measured_start is None:
                if now - warm_start >= args.warmup_seconds:
                    actor.take_report()
                    screens.clear()
                    if actor_policy.runner is not None:
                        graph_count_start = len(actor_policy.runner.graphs)
                    measured_start = time.monotonic()
            elif now - measured_start >= args.seconds:
                report = actor.take_report()
                if actor_policy.runner is not None:
                    report["graph_count_start"] = graph_count_start
                    report["graph_count_end"] = len(actor_policy.runner.graphs)
                return True
            return False

        actor.run(stop=window)
        if report is None or not report["decisions"] or sum(screens.values()) != report["decisions"]:
            raise RuntimeError("No complete steady-state decision window")
        if failures or report["envs_alive"] != env_count:
            raise RuntimeError(f"Unexpected host termination during measurement: {failures}")
        report.update(decisions_per_second=report["decisions"] / report["seconds"],
                      startup_until_all_active_s=warm_start - start, warmup_s=measured_start - warm_start,
                      screens=dict(screens), env_count=env_count)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New private directory")
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--envs", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--warmup-seconds", type=float, default=8)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--cuda-graphs", action="store_true", help="Enable the upstream CUDA graph runner")
    args = parser.parse_args()
    if sys.platform != "linux" or min(args.envs) < 1 or len(set(args.envs)) != len(args.envs):
        parser.error("Use distinct positive host counts on Inspire Linux")
    if min(args.warmup_seconds, args.seconds) <= 0 or (args.cuda_graphs and args.device != "cuda"):
        parser.error("Invalid timing or CUDA graph settings")
    os.umask(0o077)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    args.base = args.base.resolve(strict=True)
    source = args.base / "original/spirenet-2.1"
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(source / "py")]
    import torch
    from spire.actor import TorchPolicy
    from spire.schema import ResetFlag
    from sts2_timing.policy import make_policy

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA-enabled PyTorch and a visible GPU are required")
    policy = make_policy(args.base)
    host = host_config(args.base, source, policy)
    config = json.loads((source / "py/configs/runs/S49-ironclad-19m-kick-v01140.json").read_bytes())
    manifest = json.loads((source / "models/manifest.json").read_bytes())
    model = next(m for m in manifest["models"] if m["character"] == "IRONCLAD")
    flags = int(model["reset_flags"])
    if flags & int(ResetFlag.HIDDEN) or int(policy.extra.get("actor_reset_flags", flags)) != flags:
        raise ValueError("Incompatible observation flags for the Ironclad checkpoint")
    ppo = config["ppo"]
    net = policy.actor.net.to(args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    metadata = dict(device=args.device, torch_version=str(torch.__version__), torch_threads=torch.get_num_threads(),
                    gpu=torch.cuda.get_device_name(0) if args.device == "cuda" else None, cuda_graphs=args.cuda_graphs,
                    cpu_affinity=sorted(os.sched_getaffinity(0)), weights=model["file"], sha256=model["sha256"],
                    actor_mode="sample", plan="free", reset_flags=flags, rollout_store=True,
                    learner=False, seed_source="exclusive XXH64 identity claim before each RESET")
    with (args.out / "metadata.json").open("x") as out:
        json.dump(metadata, out, indent=2)
    for count in args.envs:
        actor_policy = TorchPolicy(net, policy.tokenizer, mode="sample", version=policy.actor.version,
                                   use_graphs=args.cuda_graphs, combat_temperature=ppo["combat_temperature"],
                                   exploration_by_kind=tuple(map(tuple, ppo["exploration_by_kind"])),
                                   exploration_choice_uniform=ppo["exploration_choice_uniform"])
        report = measure(args, count, policy, actor_policy, config, host, flags)
        with (args.out / f"actor-{count}.json").open("x") as out:
            json.dump(report, out, indent=2)
        print(json.dumps(dict(envs=count, decisions=report["decisions"], seconds=report["seconds"],
                              decisions_per_second=report["decisions_per_second"])), flush=True)


if __name__ == "__main__":
    main()
