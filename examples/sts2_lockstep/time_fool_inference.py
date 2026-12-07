"""Measure the released Fool EMA on saved visible frames; neither game engine is started."""
import argparse
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter

from wire import ACTION, records

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "wire"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--threads", type=int, required=True)
    p.add_argument("--count", default=160, type=int)
    p.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    args = p.parse_args()
    if sys.platform != "linux" or args.threads < 1 or args.count <= 20:
        p.error("Use Inspire Linux, one or more threads, and more than 20 recorded decisions")
    import torch
    torch.set_num_threads(args.threads)
    src = args.base / "src/spire-advisor-1.7.2"
    sys.path.insert(0, str(src / "server"))
    from infer import AdvisorEngine, load_model, resolve_device
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from spire_baseline import verify_hash
    from assets import FOOL, FOOL_SHA256
    pt = args.base / "weights" / FOOL
    verify_hash(pt, FOOL_SHA256)
    model = load_model(pt, device=resolve_device(args.device), weights="ema",
                       rules_mode="free", vocab_dir=src/"vocab")
    advisor = AdvisorEngine.from_loaded_model(model, ux_guard=False, allow_auto_switch=False)
    stream = records(args.wire)
    header = next(stream)
    if header["character"] != "FOOL" or header["reset_flags"] != model.reset_flags or model.version != 255133:
        raise ValueError("The saved wire does not match the selected checkpoint")
    advisor.reset_game("sample")
    times, previous, mismatches = [], -1, 0
    for kind, seq, recorded, payload in stream:
        if kind != ACTION or seq >= args.count:
            break
        start = perf_counter()
        prediction = advisor.infer(req_id=seq, game="sample", frame_bytes=payload, prev_action=previous)
        if args.device == "cuda":
            torch.cuda.synchronize()
        elapsed = perf_counter() - start
        if not prediction["ok"]:
            raise ValueError("Checkpoint inference failed")
        mismatches += int(prediction["actions"][0]["row"] != recorded)
        previous = recorded
        if seq >= 20:  # Warm up on the same prefix in every condition.
            times.append(elapsed)
    if len(times) != args.count-20:
        raise ValueError("Insufficient decisions in this trace for the requested sample")
    print(json.dumps(dict(device=args.device, threads=torch.get_num_threads(), warmup=20, measured=len(times),
                          torch_version=torch.__version__, mean_ms=1000*statistics.mean(times),
                          median_ms=1000*statistics.median(times), action_differences=mismatches)))
