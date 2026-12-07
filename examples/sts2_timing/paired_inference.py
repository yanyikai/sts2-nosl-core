"""Compare actor inference on identical, previously recorded Ironclad decisions on Inspire."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter

EXAMPLES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXAMPLES))


def run(args):
    import numpy as np
    import torch
    from sts2_timing.policy import make_policy
    from sts2_lockstep.wire import ACTION, records

    policy = make_policy(args.base)
    from spire.actor import TorchPolicy
    from spire.proto import parse_frame

    torch.set_num_threads(1)
    steps = args.warmup + args.count
    samples, legal, recorded = [], [], []
    data = records(args.input)
    header = next(data)
    if header["character"] != "IRONCLAD" or header["reset_flags"] != 15131:
        raise ValueError("Expected the v2.1 Ironclad public observation format")
    previous = None
    for kind, seq, row, payload in itertools.islice(data, steps):
        frame = parse_frame(payload)
        if kind != ACTION or frame.hd_rows >= 0 or seq != len(samples):
            break
        if frame.elided:
            if previous is None:
                raise ValueError("First observed frame omitted public tables")
            frame.resolve_elided(previous)
        previous = frame
        encoded = policy.tokenizer.encode_batch([frame], sort=True)
        if policy.history is not None:
            encoded.history[0] = policy.history.observe(frame)
        sample = encoded.sample(0)
        policy.cycle.observe(frame, sample)
        if not 0 <= row < frame.n_actions or row in policy.cycle.active_bans:
            raise ValueError("Recorded action is unavailable")
        samples.append(sample)
        legal.append(frame.n_actions)
        recorded.append(row)
        if policy.history is not None:
            policy.history.record(frame, sample, row)
        policy.cycle.record(frame, row)
    if len(samples) != steps:
        raise ValueError(f"Need {steps} decisions in the selected archive, got {len(samples)}")

    # Using the recorded actions above preserves the real public history under every test condition.
    outcomes = []
    for device in args.devices:
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        net = policy.actor.net.to(device)
        actor = TorchPolicy(net, policy.tokenizer, mode="greedy", version=41954, use_graphs=False)
        legal_array = np.asarray(legal, dtype=np.int64)
        for batch in args.batches:
            def predict(start, end):
                predictions = []
                for idx in range(start, end, batch):
                    handle = actor.launch(samples[idx:idx+batch], legal_array[idx:idx+batch])
                    predictions.extend(actor.finish(handle).actions.tolist())
                return predictions

            predict(0, args.warmup)
            times = []
            diffs = []
            for _ in range(args.repeats):
                if device == "cuda":
                    torch.cuda.synchronize()
                start = perf_counter()
                preds = predict(args.warmup, steps)
                if device == "cuda":
                    torch.cuda.synchronize()
                times.append(perf_counter() - start)
                diffs.append(sum(a != b for a, b in zip(preds, recorded[args.warmup:], strict=True)))
            outcomes.append(dict(device=device, batch=batch, seconds=times, decisions_per_s=args.count/statistics.median(times),
                                 action_differences=diffs))
    with args.input.open("rb") as raw:
        digest = hashlib.file_digest(raw, "sha256").hexdigest()
    return dict(input_name=args.input.name, input_sha256=digest, torch=torch.__version__,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                python=platform.python_version(), threads=1, count=args.count, warmup=args.warmup,
                model_version=41954, cuda_graphs=False, results=outcomes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--devices", nargs="+", choices=["cpu", "cuda"], default=["cpu","cuda"])
    p.add_argument("--batches", type=int, nargs="+", default=[1,8])
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--warmup", type=int, default=16)
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    if sys.platform != "linux" or min(a.warmup,a.count,a.repeats,*a.batches) < 1 or any(
            a.warmup % n or a.count % n for n in a.batches):
        p.error("Use Inspire Linux, positive counts and complete batches")
    result = run(a)
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result),flush=True)
