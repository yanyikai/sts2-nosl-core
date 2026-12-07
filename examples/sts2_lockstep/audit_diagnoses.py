"""Independently regenerate private, previously published replay bundles from a fixed identity list."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import tempfile


def verify_one(job):
    base, snapshot, panel, role, index, seed, dlls = job
    from compare import replay_one
    from diagnose_panel import FLAGS, validate
    from replay_panel import digest
    from reproject import project_wire

    suffix = f"{index:06}"
    wire = base / "formal" / panel / "wire" / role / (suffix + ".wire.gz")
    bundle = base / "diagnostics/results" / panel / snapshot.name / role / suffix
    identity = dict(character=role, panel_index=index, panel_sha256=panel, build_sha256=snapshot.name,
                    wire_sha256=digest(wire))
    validate(bundle, identity, dlls)
    original = json.loads((bundle / "receipt.json").read_bytes())
    reader = snapshot / "reader" / ("fool" if role == "FOOL" else "standard")
    with tempfile.TemporaryDirectory(dir=base / "diagnostics") as tmp:
        trace, report = Path(tmp) / "trace.jsonl.gz", Path(tmp) / "replay.json"
        header = dict(character=role, panel_index=index, reset_flags=FLAGS[role])
        project_wire(reader, reader / "vocab.json", wire, trace, header)
        trace_sha = digest(trace)
        replay_one(trace, seed, index, role, base / "dotnet/dotnet", snapshot / "probe/PolicyProbe.dll",
                   report, reference_sha256=trace_sha)
        independent = json.loads(report.read_bytes())
        prior = json.loads((bundle / "replay.json").read_bytes())
        return dict(character=role, panel_index=index, wire_sha256=identity["wire_sha256"],
                    projected_sha256=trace_sha, reference_report_sha256=original["report_sha256"],
                    independent_report_sha256=digest(report), projection_equal=trace_sha == original["trace_sha256"],
                    report_equal=independent == prior)


def audit(args):
    base = args.base.resolve(strict=True)
    scope = json.loads(args.scope.read_bytes())
    panel, build = scope["panel"], scope["build"]
    if not all(isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)
               for s in (panel, build)):
        raise ValueError("Invalid scope identity")
    snapshot = base / "diagnostics/builds" / build
    sys.path.insert(0, str(snapshot / "examples/sts2_lockstep"))
    from compare import verified_dispatch
    from diagnose_panel import check_build
    from replay_panel import digest
    from run_panel import ROLES, load_panel

    seeds = load_panel(base / "panel/formal.txt", panel)
    dlls = check_build(snapshot, base)
    pairs = [tuple(pair) for pair in scope["rows"]]
    if not pairs or len(pairs) != len(set(pairs)) or args.workers < 1:
        raise ValueError("A nonempty unique identity list and positive worker limit are required")
    if any(role not in ROLES or type(i) is not int or not 0 <= i < len(seeds) for role, i in pairs):
        raise ValueError("Invalid role or panel index")
    for role in {r for r, _ in pairs}:
        ledger = base / "formal" / panel / "shards" / role
        registered = verified_dispatch(sorted(ledger.glob("*/result/dispatched.jsonl")), seeds, role)
        if any(index not in registered for r, index in pairs if r == role):
            raise ValueError("Requested original identity is absent from the dispatch ledger")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    out = args.out.with_suffix(args.out.suffix + ".partial")
    matched = 0
    with out.open("x", encoding="utf-8") as stream:
        def write(record):
            print(json.dumps(record, sort_keys=True, separators=(",", ":")), file=stream, flush=True)
        write(dict(type="header", panel_sha256=panel, build_sha256=build, scope_sha256=digest(args.scope),
                   audit_script_sha256=digest(Path(__file__)), requested=len(pairs)))
        # The two readers have modules with the same name and different wire contracts.
        for fool in (False, True):
            jobs = [(base, snapshot, panel, role, index, seeds[index], dlls)
                    for role, index in pairs if (role == "FOOL") == fool]
            if not jobs: continue
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for result in pool.map(verify_one, jobs):
                    matched += result["projection_equal"] and result["report_equal"]
                    write(result)
        write(dict(type="finish", checked=len(pairs), matched=matched))
        os.fsync(stream.fileno())
    # An audit is separate evidence. Never replace an earlier publication.
    os.link(out, args.out)
    out.unlink()
    print(json.dumps(dict(checked=len(pairs), matched=matched, audit_sha256=digest(args.out))))
    if matched != len(pairs):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--scope", type=Path, required=True, help="Private JSON {panel, build, rows:[[character,index], ...]}")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True, help="New audit JSONL, separate from the official receipts")
    if not sys.platform.startswith("linux"):
        parser.error("Run inside the private Linux environment holding the archived wires")
    os.umask(0o077)
    audit(parser.parse_args())
