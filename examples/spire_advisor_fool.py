"""Single-worker original v0.114.0 Fool evaluation with SpireAdvisor's v1.7.2 reader and EMA."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace
from time import perf_counter

from prepare_spire_advisor_fool import FLAGS, READER, RECORD, WEIGHTS, reader_hash
from spire_baseline import GAME_SEED, verify_hash
from spire_baseline_host import GAME_SHA256, sha
from sts2_lockstep.original import OriginalAudit


def check(source, advisor, weights):
    verify_hash(weights, WEIGHTS)
    verify_hash(source / "host/game/sts2.dll", GAME_SHA256)
    if reader_hash(advisor) != READER:
        raise ValueError("Unrecognized SpireAdvisor reader")
    audit = source / RECORD.parent
    for path, expected in json.loads((source / RECORD).read_text()).items():
        if sha((source / path).read_text(encoding="utf-8-sig")) != expected:
            raise ValueError(f"Source differs from prepared Fool host: {path}")
    files = json.loads((audit / "advisor-audited-binaries.json").read_text())
    if set(files) != {"SpireHost.dll", "SpireHost.Obs.dll"}:
        raise ValueError("Missing audited host binaries")
    for name, expected in files.items():
        verify_hash(source / "host/out/bin/SpireHost/release" / name, expected)
    for path in ("encoder-audit.json", "observation-leak-test.json", f"observation-flags-{FLAGS}.json"):
        report = json.loads((audit / path).read_text(encoding="utf-8-sig"))
        if report.get("ok") is not True or ("flags-" in path and report.get("nosl_reset_flags") != FLAGS):
            raise ValueError(f"Observation audit did not pass for {path}")
    profile = source.parent / "veteran-profile.json"
    verify_hash(profile, (audit / "veteran-profile.sha256").read_text().strip())
    return profile


def seed_word(seed):
    alphabet = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"
    number = 0
    for char in seed:
        number = number * len(alphabet) + alphabet.index(char)
    return number


def play(args, source, model, advisor, audit, job, profile, errfile):
    from spire import proto, schema
    from sts2_lockstep.original_frame import project

    model_id = model.vocab.id("character", "FOOL")
    cmd = proto.ResetCmd((model_id,), 10, seed_word(job.seed), flags=FLAGS, max_decisions=20000)
    directory = source / "host/out/bin/SpireHost/release"
    env = dict(os.environ, SPIREHOST_GAME_DIR=str(source / "host/game"), STS2_NOSL_VETERAN_PROFILE=str(profile))
    env.pop("STS2_NOSL_EXPORT_PROFILE", None)
    advisor.reset_game("original")
    previous = -1
    host_wait_s = advisor_s = author_encode_s = author_forward_s = 0.
    message = proto.encode_reset(cmd)
    original = subprocess.Popen([args.dotnet, directory / "SpireHost.dll", "--serve"], cwd=directory, env=env,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errfile)
    try:
        for seq in range(20001):
            # Budget only a single headless-engine reply; audit / model time is outside it.
            signal.alarm(120)
            start = perf_counter()
            try:
                proto.write_message(original.stdin, message)
                payload = proto.read_message(original.stdout)
            finally:
                signal.alarm(0)
            host_wait_s += perf_counter() - start
            if payload is None:
                raise EOFError("Original Fool host closed the protocol")
            native = proto.parse_frame(payload, verify_hashes=True)
            if (native.is_error or native.step_id != seq or native.hd_rows >= 0
                    or int(native.header[schema.H.N_TABLES]) != 32 or native.vocab_hash != model.vocab.hash
                    or native.catalog_hash != model.catalog.hash or int(native.gvals[schema.G.ASCENSION]) != 10
                    or int(native.table(schema.Table.SEATS)[0, schema.SeatCol.CHARACTER_ID]) != model_id):
                raise ValueError("Unexpected original frame, table count, vocabulary, or catalog")
            if native.is_terminal:
                terminal = project(native, model.vocab)
                audit.terminal(0, native)
                return dict(result=terminal.get("public", {}).get("outcome", "interrupted"),
                            reason=int(native.gvals[schema.G.TERMINAL_REASON]), floor=int(native.gvals[schema.G.TOTAL_FLOOR]),
                            act=int(native.gvals[schema.G.ACT_INDEX])+1, decisions=seq, host_wait_s=host_wait_s,
                            advisor_call_s=advisor_s, author_encode_s=author_encode_s, author_infer_s=author_forward_s)
            start = perf_counter()
            response = advisor.infer(req_id=seq, game="original", frame_bytes=bytes(payload), prev_action=previous)
            advisor_s += perf_counter() - start
            if (not response["ok"] or response["character_mismatch"] or response["reset_flags"] != FLAGS
                    or response["version"] != 255133 or response["actions"][0]["banned"]):
                raise ValueError("Author reader did not produce a valid Fool recommendation")
            previous = int(response["actions"][0]["row"])
            author_encode_s += response["encode_ms"] / 1000
            author_forward_s += response["infer_ms"] / 1000
            if not 0 <= previous < native.n_actions:
                raise ValueError("Author recommended a row outside the original legal actions")
            audit.before_action(0, native, previous)
            message = proto.encode_step(seq, previous)
        raise ValueError("Original host exceeded its decision cap")
    finally:
        original.kill()
        original.wait()
        original.stdin.close()
        original.stdout.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "advisor", "weights", "seeds", "out", "public-traces"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dotnet", default="dotnet")
    parser.add_argument("--shadow-host", type=Path)
    parser.add_argument("--wire-traces", type=Path)
    parser.add_argument("--timings", action="store_true")
    parser.add_argument("--panel-index-offset", type=int, default=0)
    args = parser.parse_args()
    if sys.platform != "linux" or args.panel_index_offset < 0:
        parser.error("Run on the assigned Linux host with a nonnegative shard offset")
    source, author, weights = (p.resolve(strict=True) for p in (args.source, args.advisor, args.weights))
    profile = check(source, author, weights)
    seeds = args.seeds.read_text(encoding="utf-8-sig").splitlines()
    if not seeds or len(set(seeds)) != len(seeds) or any(not GAME_SEED.fullmatch(s) for s in seeds):
        raise ValueError("Expected unique canonical private panel seeds")
    sys.path.insert(0, str(author / "server"))
    from infer import AdvisorEngine, load_model, resolve_device
    start = perf_counter()
    model = load_model(weights, device=resolve_device(args.device), weights="ema", rules_mode="free",
                       vocab_dir=author / "vocab")
    load_and_warmup_s = perf_counter() - start
    if (model.version != 255133 or model.effective_character != "FOOL" or model.net.fool_control_v1 is None
            or model.reset_flags != FLAGS or model.expected_n_tables != 32 or model.catalog is None):
        raise ValueError("Fool EMA architecture, version, or observation contract differs")
    engine = AdvisorEngine.from_loaded_model(model, ux_guard=False, allow_auto_switch=False)
    shadow_factory = None
    if args.shadow_host:
        from functools import partial
        from sts2_lockstep.shadow import ShadowSession
        shadow_factory = partial(ShadowSession, args.dotnet, args.shadow_host.resolve(strict=True))
    audit = OriginalAudit(model.vocab, args.public_traces.resolve(), args.panel_index_offset,
                          shadow_factory, timings=args.timings, wire_root=args.wire_traces, reset_flags=FLAGS)
    args.out.mkdir(parents=True, exist_ok=False)
    config = dict(character="FOOL", ascension=10, version=model.version, reset_flags=FLAGS, n_tables=32,
                  weights_sha256=WEIGHTS, advisor_reader_sha256=READER, rules="free", ux_guard=False, device=args.device,
                  panel_sha256=hashlib.sha256(args.seeds.read_bytes()).hexdigest(), offset=args.panel_index_offset,
                  load_and_warmup_s=load_and_warmup_s)
    (args.out / "config.json").write_text(json.dumps(config, indent=2)+"\n")

    def timeout(signum, frame):
        raise TimeoutError("Timeout waiting for original Fool host")

    signal.signal(signal.SIGALRM, timeout)
    with (args.out / "dispatched.jsonl").open("x") as ledger, (args.out / "episodes.jsonl").open("x") as episodes:
        try:
            for pos, seed in enumerate(seeds):
                index = args.panel_index_offset + pos
                record = dict(panel_index=index, seed=seed, character="FOOL", ascension=10)
                ledger.write(json.dumps(record)+"\n")
                ledger.flush()
                os.fsync(ledger.fileno())
                job = SimpleNamespace(lineup="FOOL", seed_id=pos, seed=seed)
                audit.start(0, job)
                with (args.out / f"{index:06d}.stderr").open("xb") as errfile:
                    try:
                        result = play(args, source, model, engine, audit, job, profile, errfile)
                    except Exception as error:
                        audit.interrupt(0, type(error).__name__)
                        episodes.write(json.dumps(dict(record, result="host_error", reason=type(error).__name__))+"\n")
                        episodes.flush()
                        os.fsync(episodes.fileno())
                        raise  # Never dispatch another seed after a new failure until inspected.
                episodes.write(json.dumps(dict(record, **result))+"\n")
                episodes.flush()
                os.fsync(episodes.fileno())
        finally:
            audit.close()


if __name__ == "__main__":
    main()
