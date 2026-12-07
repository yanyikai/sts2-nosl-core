"""Freeze a Linux diagnostic build and replay completed original wires without launching the game."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import as_completed, ProcessPoolExecutor
from contextlib import ExitStack
import errno
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import sys
import tempfile
import time
import zlib

if __package__:
    from .compare import replay_one, verified_dispatch
    from .network_claim import claim
    from .replay_panel import digest
    from .reproject import project_wire
    from .run_panel import FLAGS, ROLES, load_panel
else:
    from compare import replay_one, verified_dispatch
    from network_claim import claim
    from replay_panel import digest
    from reproject import project_wire
    from run_panel import FLAGS, ROLES, load_panel

HERE = Path(__file__).resolve().parent
SCRIPTS = ("diagnose_panel.py", "network_claim.py", "replay_panel.py", "run_panel.py", "reproject.py", "wire.py", "original_frame.py",
           "original.py", "compare.py", "shadow.py", "protocol.py", "grouped_select.py", "sim_frame.py", "smith_dialog.py")


def dump(path, value):
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")


def environment(base):
    return {"python": sys.version, "numpy": version("numpy"), "zlib": zlib.ZLIB_RUNTIME_VERSION,
            "dotnet_launcher_sha256": digest(base / "dotnet/dotnet")}


def freeze(args, base):
    host = args.host.resolve(strict=True)
    files = {Path("examples/sts2_lockstep") / name: HERE / name for name in SCRIPTS}
    if args.sim_frame:
        files[Path("examples/sts2_lockstep/sim_frame.py")] = args.sim_frame.resolve(strict=True)
    for path in args.module:
        source = path.resolve(strict=True)
        if source.suffix != ".py" or not source.stem.isidentifier():
            raise ValueError("Additional comparator dependencies must be named Python modules")
        files[Path("examples/sts2_lockstep") / source.name] = source
    for role, reader, vocab in (
            ("standard", base / "original/spirenet-2.1/py", base / "original/spirenet-2.1/host/vocab/vocab.json"),
            ("fool", base / "src/spire-advisor-1.7.2/server", base / "src/spire-advisor-1.7.2/vocab/vocab.json")):
        folder = Path("reader") / role
        files[folder / "vocab.json"] = vocab
        for name in ("__init__.py", "proto.py", "schema.py", "vocab.py"):
            files[folder / "spire" / name] = reader / "spire" / name
    for name in ("PolicyProbe.dll", "Sts2Sim.Core.dll", "System.IO.Hashing.dll", "PolicyProbe.runtimeconfig.json", "PolicyProbe.deps.json"):
        files[Path("probe") / name] = host.parent / name
    store = base / "diagnostics/builds"
    store.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=store) as scratch:
        folder = Path(scratch) / "snapshot"
        hashes = {}
        for relative, source in sorted(files.items()):
            dest = folder / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
            hashes[relative.as_posix()] = digest(dest)
            if hashes[relative.as_posix()] != digest(source):
                raise ValueError(f"Input changed during freeze: {relative}")
        if host.name != "PolicyProbe.dll" or (hashes["probe/PolicyProbe.dll"], hashes["probe/Sts2Sim.Core.dll"]) != (args.host_sha, args.core_sha):
            raise ValueError("Published simulator build does not match its announced SHA-256")
        dump(folder / "manifest.json", {"schema": 1, "files": hashes, "runtime": environment(base)})
        identity = digest(folder / "manifest.json")
        target = store / identity
        try:
            folder.rename(target)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY): raise
        check_build(target, base)
    print(identity)


def check_build(folder, base):
    manifest = folder / "manifest.json"
    if digest(manifest) != folder.name:
        raise ValueError("Invalid diagnostic snapshot identity")
    meta = json.loads(manifest.read_bytes())
    if meta["runtime"] != environment(base):
        raise ValueError("Python/NumPy/zlib or .NET launcher no longer matches the frozen runtime")
    for name, sha in meta["files"].items():
        if digest(folder / name) != sha:
            raise ValueError(f"Changed frozen diagnostic dependency: {name}")
    return {name: meta["files"]["probe/" + name] for name in ("PolicyProbe.dll", "Sts2Sim.Core.dll")}


def validate(bundle, identity, assemblies):
    row = json.loads((bundle / "receipt.json").read_bytes())
    if any(row.get(k) != v for k, v in identity.items()):
        raise ValueError("Saved diagnostic receipt disagrees with the registered episode or wire")
    if digest(bundle / "projected.jsonl.gz") != row["trace_sha256"] or digest(bundle / "replay.json") != row["report_sha256"]:
        raise ValueError("A published diagnosis has changed")
    report = json.loads((bundle / "replay.json").read_bytes())
    if (report["mode"], report["character"], report["panel_index"], report["original_trace_sha256"], report["simulator_assemblies_sha256"]) != (
            "replay", row["character"], row["panel_index"], row["trace_sha256"], assemblies):
        raise ValueError("Replay provenance does not match the wire projection or simulator")
    first = report["first_difference"]
    detail = (first.get("first_field") or {}).get("path") or first.get("path") or first.get("screen") or ""
    if first["status"] == "candidate_difference":
        def verbs(field):
            return ",".join(sorted({action[0] for action, count in first[field]})) or "none"
        detail = f"original={verbs('original_only')} sim={verbs('simulator_only')}"
    elif first["status"] == "screen_difference":
        detail = f"{first['original']} -> {first['simulator']}"
    return (row["character"], first["status"], report["matched_original_steps"],
            detail, row["original_decisions"], row["original_final_type"])


def diagnose(job):
    base, snapshot, panel_sha, role, index, seed, assemblies = job
    root = base / "formal" / panel_sha
    wire = root / "wire" / role / f"{index:06}.wire.gz"
    directory = base / "diagnostics/results" / panel_sha / snapshot.name / role
    directory.mkdir(parents=True, exist_ok=True)
    bundle = directory / f"{index:06}"
    with ExitStack() as stack:
        claimed = stack.enter_context(claim(directory / ".claims" / f"{index:06}", bundle))
        identity = {"character": role, "panel_index": index, "panel_sha256": panel_sha, "build_sha256": snapshot.name,
                    "wire_sha256": digest(wire)}
        if bundle.exists():
            return validate(bundle, identity, assemblies)
        if not claimed: raise RuntimeError("Published bundle disappeared while waiting")
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=directory, prefix=f".{index:06}.work-")))
        stage = scratch / "bundle"
        stage.mkdir()
        reader = snapshot / "reader" / ("fool" if role == "FOOL" else "standard")
        trace = stage / "projected.jsonl.gz"
        stats = project_wire(reader, reader / "vocab.json", wire, trace,
                             {"character": role, "panel_index": index, "reset_flags": FLAGS[role]})
        sha = digest(trace)
        report = stage / "replay.json"
        replay_one(trace, seed, index, role, base / "dotnet/dotnet", snapshot / "probe/PolicyProbe.dll", report, reference_sha256=sha)
        if digest(wire) != identity["wire_sha256"]:
            raise ValueError("Finalized original wire changed during projection")
        dump(stage / "receipt.json", dict(identity, **stats, trace_sha256=sha, report_sha256=digest(report)))
        result = validate(stage, identity, assemblies)
        stage.rename(bundle)
        return result


def summary(rows):
    by_role = defaultdict(list)
    for role, *row in rows:
        by_role[role].append(row)
    result = {}
    for name, data in sorted(by_role.items()):
        lengths = [r[1] for r in data]
        result[name] = {"n": len(data), "steps_min": min(lengths), "steps_median": statistics.median(lengths),
                        "steps_max": max(lengths), "statuses": dict(Counter(r[0] for r in data)),
                        "first_fields_or_screens": dict(Counter(r[2] for r in data if r[2])),
                        "original_final_types": dict(Counter(r[4] for r in data))}
    return result


def unfinished_cohort(base, panel_sha, snapshot, previous, identities):
    """Verify the complete earlier denominator, then select its nonmatching original wires."""
    import hashlib
    if not re.fullmatch(r"[0-9a-f]{64}", previous) or previous == snapshot.name:
        raise ValueError("Supply a distinct first-pass diagnostic build SHA")
    old = base / "diagnostics/builds" / previous
    manifest = old / "manifest.json"
    if digest(manifest) != previous: raise ValueError("Changed first-pass build manifest")
    parent_files = json.loads(manifest.read_bytes())["files"]
    assemblies = {n:parent_files["probe/" + n] for n in ("PolicyProbe.dll", "Sts2Sim.Core.dll")}
    parent = base / "diagnostics/results" / panel_sha / previous
    selected, entries = [], []
    for role, index in identities:
        bundle = parent / role / f"{index:06}"
        wire = base / "formal" / panel_sha / "wire" / role / f"{index:06}.wire.gz"
        identity = {"character":role, "panel_index":index, "panel_sha256":panel_sha,
                    "build_sha256":previous, "wire_sha256":digest(wire)}
        status = validate(bundle, identity, assemblies)[1]
        entries.append([role, index, status, digest(bundle / "replay.json")])
        if status != "matched_terminal": selected.append((role, index))
    cohort = {"parent_build":previous, "new_build":snapshot.name, "panel":panel_sha,
              "original_count":len(identities), "selected_count":len(selected), "prior_reports":entries}
    raw = json.dumps(cohort, separators=(",", ":"), sort_keys=True).encode() + b"\n"
    cohort_sha = hashlib.sha256(raw).hexdigest()
    directory = base / "diagnostics/results" / panel_sha / snapshot.name / "cohorts"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (cohort_sha + ".json")
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        try: os.link(tmp, path)
        except FileExistsError: pass
        if path.read_bytes() != raw: raise ValueError("Changed selection cohort manifest")
    finally:
        tmp.unlink()
    print(json.dumps({"cohort_sha256":cohort_sha,"parent_build":previous,"parent_n":len(identities),
                      "selected_n":len(selected),"skipped_matched_terminals":len(identities)-len(selected)}), flush=True)
    return selected


def run(args, base):
    snapshot = HERE.parents[1]
    if snapshot.parent != base / "diagnostics/builds":
        raise ValueError("Invoke the saved snapshot's examples/sts2_lockstep/diagnose_panel.py")
    assemblies = check_build(snapshot, base)
    panel = load_panel(base / "panel/formal.txt", args.panel_sha)
    root = base / "formal" / args.panel_sha
    wanted = [(role, i) for i in range(args.begin, args.end) for role in args.roles]
    if not 0 <= args.begin < args.end <= len(panel) or args.workers < 1 or len(set(args.roles)) != len(args.roles) or args.poll < 1:
        raise ValueError("Invalid role collection, index range, worker count or poll interval")
    if args.unmatched_from:
        wanted = unfinished_cohort(base, args.panel_sha, snapshot, args.unmatched_from, wanted)
    if args.cohort_only:
        if not args.unmatched_from: raise ValueError("--cohort-only requires --unmatched-from")
        return
    started = time.monotonic()
    rows = {}
    failures = Counter()
    while True:
        jobs = {False: [], True: []}
        awaiting_original = 0
        workers = int(args.workers_file.read_text().strip()) if args.workers_file else args.workers
        if not 1 <= workers <= args.workers:
            raise ValueError("Worker setting must be positive and within the configured maximum")
        for attempt in range(3):
            try:
                registered = {r: verified_dispatch(sorted((root / "shards" / r).glob("*/result/dispatched.jsonl")), panel, r) for r in args.roles}
                break
            except json.JSONDecodeError:
                if attempt == 2: raise
                time.sleep(1)
        for r, i in wanted:
            if (r, i) in rows or failures[(r, i)] >= 3: continue
            if (i not in registered[r] or not (root / "wire" / r / f"{i:06}.wire.gz").is_file()
                    or not (root / "traces" / r / f"{i:06}.jsonl.gz").is_file()):
                awaiting_original += 1
                continue
            jobs[r == "FOOL"].append((base, snapshot, args.panel_sha, r, i, panel[i], assemblies))
        backlog = False
        for work in jobs.values():
            if not work: continue
            if args.follow and len(work) > workers * 8:
                backlog = True
                work = work[:workers * 8]
            # Each pool uses just one author reader. Python must never reuse a five-role
            # spire.schema module while decoding the newer 32-table Fool frames.
            with ProcessPoolExecutor(max_workers=workers) as pool:
                tasks = {pool.submit(diagnose, job):job for job in work}
                for task in as_completed(tasks):
                    job = tasks[task]
                    identity = job[3], job[4]
                    try:
                        rows[identity] = task.result()
                        failures.pop(identity, None)
                    except Exception as error:
                        failures[identity] += 1
                        print(json.dumps({"character":job[3], "panel_index":job[4], "failed_attempt":failures[identity],
                                          "error":str(error).replace(job[5], "[redacted]")[:300]}), flush=True)
                        continue
                    if len(rows) % 50 == 0:
                        print(json.dumps({"verified":len(rows),"requested":len(wanted),
                                          "wall_s":round(time.monotonic()-started, 3)}), flush=True)
        if any(jobs.values()) or not args.follow:
            print(json.dumps({"build": snapshot.name, "requested": len(wanted), "verified": len(rows),
                              "awaiting_original": awaiting_original, "failed": len(failures),
                              "ready_backlog": len(wanted) - len(rows) - len(failures) - awaiting_original,
                              "wall_s": round(time.monotonic()-started, 3),
                              "roles": summary(rows.values())}, sort_keys=True), flush=True)
        if not args.follow or len(rows) + sum(n >= 3 for n in failures.values()) == len(wanted): break
        if not backlog: time.sleep(args.poll)
    if failures:
        raise SystemExit(f"{len(failures)} requested diagnoses could not be verified; their bundles were not published")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    make = modes.add_parser("freeze")
    make.add_argument("--host", type=Path, required=True)
    make.add_argument("--host-sha", required=True)
    make.add_argument("--core-sha", required=True)
    make.add_argument("--sim-frame", type=Path, help="Matching final simulator frame projector")
    make.add_argument("--module", action="append", default=[], type=Path,
                      help="Use this exact revision of a comparator module, including optional dependencies; repeat as needed")
    replay = modes.add_parser("run")
    replay.add_argument("--panel-sha", required=True)
    replay.add_argument("--roles", nargs="+", choices=ROLES, default=ROLES)
    replay.add_argument("--begin", type=int, default=0)
    replay.add_argument("--end", type=int, default=1000)
    replay.add_argument("--workers", type=int, default=2)
    replay.add_argument("--workers-file", type=Path, help="Optional private integer file reread between waves, up to --workers")
    replay.add_argument("--follow", action="store_true", help="Wait until every requested original is complete")
    replay.add_argument("--unmatched-from", help="Require the previous complete range and replay only its nonmatching episodes")
    replay.add_argument("--cohort-only", action="store_true", help="Verify and record the earlier denominator without running a new replay")
    replay.add_argument("--poll", type=int, default=30)
    for mode in (make, replay): mode.add_argument("--base", type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != "linux": parser.error("Run on the private Linux system that holds the original wires")
    os.umask(0o077)
    (freeze if args.mode == "freeze" else run)(args, args.base.resolve(strict=True))
