"""Run one released v2.1 SpireNet character EMA on a private, ordered seed list."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter

from spire_baseline_host import GAME_SHA256, MARKER


RELEASE_MANIFEST_SHA256 = "d9cf422fbe83d9ba0c4fb5eb88ba74dc43cec5da2631919802b2f7436ff02254"
CHARACTERS = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")
GAME_SEED = re.compile(r"[0123456789ABCDEFGHJKLMNPQRSTUVWXYZ]{12}")
NATURAL_TERMINAL_REASONS = {"win": 1, "loss": 2}


def verify_hash(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{path} SHA256 {actual}, expected {expected}")


def evaluate_with_ledger(arguments, ledger, audit=None):
    from spire import habit_eval

    # The released panel evaluator calls on_job just before a host receives its RESET.
    # Persist dispatch first so even a process crash leaves a conservative no-replay record.
    original = habit_eval.HabitOverride
    host_proxy = habit_eval._TerminalRecorderHostProxy
    load_policy = habit_eval.load_policy_net
    model_load_s = []
    dispatched = set()

    class JournaledHabits(original):
        def on_job(self, env_id, job):
            if job is not None:
                if job.seed in dispatched:
                    raise RuntimeError(f"Refusing to dispatch the same seed twice. Inspect {ledger.name}")
                dispatched.add(job.seed)
                record = {"seed_id": job.seed_id, "seed": job.seed, "env": env_id}
                if audit:
                    record.update(panel_index=audit.offset + int(job.seed_id), character=job.lineup, ascension=job.ascension)
                ledger.write(json.dumps(record) + "\n")
                ledger.flush()
                os.fsync(ledger.fileno())
            if audit:
                audit.start(env_id, job)
            super().on_job(env_id, job)

    habit_eval.HabitOverride = JournaledHabits
    if audit:
        habit_eval._TerminalRecorderHostProxy = audit.wrap_hosts(host_proxy)
        if audit.timed:
            def timed_load(*args, **kwargs):
                start = perf_counter()
                result = load_policy(*args, **kwargs)
                model_load_s.append(perf_counter() - start)
                return result
            habit_eval.load_policy_net = timed_load
    try:
        status = habit_eval.main(arguments)
        if status:
            raise RuntimeError(f"SpireNet evaluation returned {status}")
    finally:
        habit_eval.HabitOverride = original
        habit_eval._TerminalRecorderHostProxy = host_proxy
        habit_eval.load_policy_net = load_policy
        if audit:
            audit.close()
            if audit.timed:
                (Path(ledger.name).parent / "model-timing.json").write_text(json.dumps(dict(load_policy_s=model_load_s))+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Prepared upstream SpireNet v2.1 tree")
    parser.add_argument("--weights", required=True, type=Path, help="Official v2.1 EMA file for the requested character")
    parser.add_argument("--character", type=str.upper, choices=CHARACTERS, default="IRONCLAD")
    parser.add_argument("--seeds", required=True, type=Path, help="One 12-character game seed per line (UTF-8)")
    parser.add_argument("--out", required=True, type=Path, help="New private output directory")
    parser.add_argument("--envs", type=int, choices=range(1, 17), default=16, metavar="1..16")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--dotnet-root", type=Path, help="Directory of the .NET 9 runtime used to build SpireHost")
    parser.add_argument("--public-traces", type=Path, help="Root for per-index compressed visible decision traces")
    parser.add_argument("--wire-traces", type=Path, help="Private root for the original audited binary observation stream")
    parser.add_argument("--panel-index-offset", type=int, default=0, help="Zero-based starting index of a contiguous shard")
    parser.add_argument("--shadow-host", type=Path, help="Built independent PolicyProbe.dll for a synchronous comparison")
    parser.add_argument("--shadow-dotnet", type=Path, help="dotnet executable for the independent simulator")
    parser.add_argument("--timings", action="store_true", help="Record per-episode projection, trace and shadow wall time")
    args = parser.parse_args()
    if args.panel_index_offset < 0 or ((args.shadow_host or args.wire_traces) and not args.public_traces):
        parser.error("Shadow comparison requires --public-traces; the panel index offset must be nonnegative")
    trace_root = args.public_traces.resolve() if args.public_traces else None
    wire_root = args.wire_traces.resolve() if args.wire_traces else None
    shadow_host = args.shadow_host.resolve(strict=True) if args.shadow_host else None
    shadow_dotnet = args.shadow_dotnet.resolve(strict=True) if args.shadow_dotnet else "dotnet"

    source = args.source.resolve(strict=True)
    weights = args.weights.resolve(strict=True)
    manifest = source / "models/manifest.json"
    verify_hash(manifest, RELEASE_MANIFEST_SHA256)
    models = json.loads(manifest.read_text(encoding="utf-8"))["models"]
    model = next(item for item in models if item["character"] == args.character)
    verify_hash(weights, model["sha256"])
    verify_hash(source / "host/game/sts2.dll", GAME_SHA256)
    obs = source / "host/out/bin/SpireHost/release/SpireHost.Obs.dll"
    if MARKER.encode("ascii") not in obs.read_bytes():
        raise ValueError(f"{obs} was not built with the strict NoSL forecast encoding")
    audit = source / "host/out/nosl-audit"
    for name in ("encoder-audit.json", "observation-leak-test.json"):
        report = json.loads((audit / name).read_text(encoding="utf-8-sig"))
        if report.get("ok") is not True:
            raise ValueError(f"Failed observation audit: {audit / name}")
    if args.character != "IRONCLAD":
        flags_report = json.loads((audit / f"observation-flags-{model['reset_flags']}.json").read_text(encoding="utf-8-sig"))
        if not flags_report.get("ok") or flags_report["nosl_reset_flags"] != model["reset_flags"]:
            raise ValueError("The observation audit does not cover this checkpoint's flags")
    profile = source.parent / "veteran-profile.json"
    profile_digest = (audit / "veteran-profile.sha256").read_text().strip()
    verify_hash(profile, profile_digest)
    os.environ["STS2_NOSL_VETERAN_PROFILE"] = str(profile)
    os.environ.pop("STS2_NOSL_EXPORT_PROFILE", None)
    seed_bytes = args.seeds.read_bytes()
    seeds = seed_bytes.decode("utf-8-sig").splitlines()
    if not seeds or any(not GAME_SEED.fullmatch(s) for s in seeds):
        raise ValueError("Seed file must contain a canonical game seed on every line")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate seeds in evaluation panel")

    py_dir = source / "py"
    host_config = "configs/real_host.toml" if os.name == "nt" else "configs/hosts/linux.toml"
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    panel_name = f"paired-{args.character.lower()}-a10"
    panel = {"name": panel_name, "seeds": seeds, "lineups": [args.character], "ascensions": [10],
             "generator": {"input_sha256": hashlib.sha256(seed_bytes).hexdigest()}}
    panel_file = output / "panel.json"
    panel_file.write_text(json.dumps(panel, indent=1) + "\n", encoding="utf-8")
    arguments = [
        "--checkpoint", str(weights),
        "--host-config", host_config, "--panel", str(panel_file), "--habit", "baseline",
        "--commit-select", "on", "--removal-rule", "configs/removal-ratings.json",
        "--rules-mode", "free", "--weights", "ema", "--device", args.device,
        "--envs", str(args.envs), "--max-episode-decisions", "20000",
        "--round-budget-s", "inf",  # Upstream's wall clock budget otherwise interrupts live games after ten hours.
        "--gamelog-games", "0", "--out", str(output),
    ]
    if args.character == "FOOL":
        arguments.extend(["--plan-fixed", "0", "--plans-file", "configs/fool_ban_melody_v01140.json"])
    if args.dotnet_root:
        sdk = args.dotnet_root.resolve(strict=True)
        os.environ["DOTNET_ROOT"] = os.environ["DOTNET_ROOT_X64"] = str(sdk)
        os.environ["PATH"] = str(sdk) + os.pathsep + os.environ["PATH"]
    sys.path.insert(0, str(py_dir))
    audit = None
    if trace_root:
        from functools import partial
        from spire.vocab import Vocab
        from sts2_lockstep.original import OriginalAudit

        shadow_factory = None
        if shadow_host:
            from sts2_lockstep.shadow import ShadowSession
            shadow_factory = partial(ShadowSession, shadow_dotnet, shadow_host)
        audit = OriginalAudit(Vocab.load(source / "host/vocab/vocab.json"), trace_root, args.panel_index_offset,
                              shadow_factory, timings=args.timings, wire_root=wire_root, reset_flags=model["reset_flags"])
    os.chdir(py_dir)
    dispatch_file = output / "dispatched.jsonl"
    with dispatch_file.open("x", encoding="utf-8") as ledger:
        evaluate_with_ledger(arguments, ledger, audit)

    # episodes.jsonl also retains technical failures that happened before any action.
    run_summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if run_summary["info"]["version"] != model["version"] or run_summary["info"]["reset_flags"] != model["reset_flags"]:
        raise RuntimeError("Evaluation used a different checkpoint version or observation protocol")
    episode_file = output / panel_name / f"v{model['version']}-baseline.episodes.jsonl"
    rows = [json.loads(line) for line in episode_file.read_text(encoding="utf-8").splitlines()]
    assigned = [json.loads(line) for line in dispatch_file.read_text(encoding="utf-8").splitlines()]
    if [(int(row["seed_id"]), row["seed"]) for row in assigned] != list(enumerate(seeds)):
        raise RuntimeError(f"Seed dispatch differs from input. Inspect {dispatch_file}")
    if Counter(row["seed"] for row in rows) != Counter(seeds):
        raise RuntimeError(f"Seed coverage differs from input. Inspect {episode_file}")
    for row in rows:
        if row["lineup"] != args.character or row["ascension"] != 10 or seeds[int(row["seed_id"])] != row["seed"]:
            raise RuntimeError(f"Episode did not match its panel row in {episode_file}")
        expected_reason = NATURAL_TERMINAL_REASONS.get(row["result"])
        if expected_reason is not None and row["terminal_reason"] != expected_reason:
            raise RuntimeError(f"Episode result does not match the host's terminal reason in {episode_file}")
    print(f"Verified {len(rows)} unique seeds. Results: {dict(Counter(row['result'] for row in rows))}")


if __name__ == "__main__":
    main()
