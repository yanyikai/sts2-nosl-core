"""Time production SpireNet PPO updates on a private recorded Ironclad greedy trajectory."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter


def archived_frames(path):
    from spire.proto import parse_frame
    from sts2_lockstep.wire import ACTION, INTERRUPTED, MAGIC, records
    from sts2_timing.measured_policy import observations

    with gzip.open(path, "rb") as stream:
        signature = stream.readline(32)
    if signature != MAGIC:
        yield from observations(path)
        return
    stream = records(path)
    head = next(stream)
    if (head["character"], head["reset_flags"]) != ("IRONCLAD", 15131):
        raise ValueError("Expected SpireNet S49 Ironclad public wire")
    for kind, step, slot, payload in stream:
        if kind == INTERRUPTED:
            return
        frame = parse_frame(payload, verify_hashes=True)
        if frame.step_id != step or frame.is_terminal != (kind != ACTION):
            raise ValueError("Wire record and frame disagree")
        yield frame, slot if kind == ACTION else None


def prepare(path, policy, limit, micro_batch, reward_config):
    import torch
    from spire.rewards import RoomIds, frame_facts
    from spire.rollout import RolloutStore
    from spire.schema import G, SeatCol, Table
    from spire.tokenize import batch_to

    tok = policy.tokenizer
    net = policy.actor.net.to("cuda").eval()
    rows, terminal = [], None
    prev = None
    ascension = None
    character = tok.vocab.id("character", "IRONCLAD")
    for frame, slot in archived_frames(path):
        if frame.is_error or frame.hd_rows >= 0 or frame.vocab_hash != tok.vocab.hash:
            raise ValueError("Frame contains hidden data, an error, or a mismatched vocabulary")
        if frame.elided:
            if prev is None:
                raise ValueError("Initial observation has elided tables")
            frame.resolve_elided(prev)
        prev = frame
        facts = frame_facts(frame)
        if facts.overflow:
            raise ValueError("Overflow in recorded trajectory")
        if slot is None:
            terminal = facts
            break
        seats = frame.table(Table.SEATS)
        if (len(seats) != 1 or int(seats[0, SeatCol.CHARACTER_ID]) != character
                or not frame.is_obs or not 0 <= slot < frame.n_actions):
            raise ValueError("Expected a valid, single-seat Ironclad decision")
        if ascension is None:
            ascension = int(frame.gvals[G.ASCENSION])
        sample = tok.encode(frame)
        if policy.history is not None:
            sample.history[:] = policy.history.observe(frame)
        policy.cycle.observe(frame, sample)
        if slot in policy.cycle.active_bans:
            raise ValueError("Recorded action is banned under the S49 public replay configuration")
        if policy.history is not None:
            policy.history.record(frame, sample, slot)
        policy.cycle.record(frame, slot)
        rows.append((facts, slot, sample))
        if len(rows) == limit + 1:
            break
    n = len(rows) if terminal is not None else len(rows) - 1
    if n < 1:
        raise ValueError("At least one decision and its successor are required")
    values = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(rows), micro_batch):
            samples = [sample for _, _, sample in rows[i:i + micro_batch]]
            values.extend(net(batch_to(tok.collate(samples), "cuda"))["value"].float().cpu().tolist())
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Nonfinite S49 value during preparation")
    segs = []
    store = RolloutStore(segs.append, RoomIds.from_vocab(tok.vocab), rewards=reward_config)
    store.begin_episode(0, [character], ascension)
    # The recorder used deterministic greedy actions: log P_behavior(recorded action) = log(1).
    # The probe's fresh optimizer and the offline segments both start at local version zero.
    for i, (facts, slot, sample) in enumerate(rows[:n]):
        if not store.add_step(0, facts, sample, slot, 0., values[i], 0):
            raise ValueError("Dropped trajectory")
    if terminal is None:
        store.truncate_episode(0, rows[n][0], values[n], rows[n][2])
    else:
        store.end_episode(0, terminal)
    if sum(map(len, segs)) != n:
        raise ValueError("RolloutStore rejected one or more decisions")
    return segs, terminal is not None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True, help="Private root containing original/ and weights/")
    p.add_argument("--input", type=Path, required=True, help="One greedy Ironclad .wire.gz or timing .bin.gz")
    p.add_argument("--out", type=Path, required=True, help="New output JSON")
    p.add_argument("--samples", type=int, default=512)
    p.add_argument("--minibatch", type=int, default=128)
    p.add_argument("--micro-batch", type=int, default=64)
    p.add_argument("--micro-tokens", type=int, default=8192)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--seconds", type=float, default=45, help="Soft wall budget checked between measured updates")
    a = p.parse_args()
    if min(a.samples, a.minibatch, a.micro_batch, a.micro_tokens, a.reps, a.seconds) <= 0:
        p.error("Counts and wall budget must be positive")
    if a.out.exists():
        p.error("Output already exists")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from sts2_timing.policy import make_policy
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A bf16-capable CUDA GPU is required")
    torch.manual_seed(0)
    torch.set_num_threads(1)
    start = perf_counter()
    policy = make_policy(a.base)
    from spire.learner import Learner, PPOConfig
    from spire.rewards import RewardConfig
    from spire.rollout import GAEConfig

    # Retain the S49 GAE, value-head and loss scales. Use fixed-size, one-epoch PPO passes
    # with standard softmax and a fresh optimizer, independent of the online training pipeline.
    cfg = PPOConfig(epochs=1, minibatch=a.minibatch, micro_batch=a.micro_batch, micro_tokens=a.micro_tokens,
                    gae=GAEConfig(gamma=1., lam=.99, macro_micro=True, lam_macro=.99, lam_micro=.99,
                                  stitch_segments=True), aux_win=.25, ent_coef=.0028, lr=3e-5,
                    weight_decay=.0001, ema_decay=.9985)
    segments, terminal = prepare(a.input, policy, a.samples, a.micro_batch, RewardConfig(gamma=cfg.gae.gamma))
    tok = policy.tokenizer
    learner = Learner(policy.actor.net, tok, cfg, device="cuda", size_fn=lambda s: tok.config.bucket(s.n_tokens),
                      fast=True, graphs=False, compile_model=False)
    samples = sum(map(len, segments))
    torch.cuda.synchronize()
    setup_s = perf_counter() - start
    rows = []
    for i in range(a.reps + 1):
        torch.cuda.reset_peak_memory_stats()
        tick = perf_counter()
        metrics = learner.update(segments)
        torch.cuda.synchronize()
        dt = perf_counter() - tick
        if (metrics["nonfinite_skipped"] or metrics["illegal_chosen"] or metrics["early_stop"]
                or metrics["samples"] != samples or metrics["epochs_done"] != 1.
                or not math.isfinite(metrics["loss_pi"])):
            raise RuntimeError("Incomplete or invalid PPO update: " + str(
                {k: metrics[k] for k in ("nonfinite_skipped", "illegal_chosen", "early_stop", "samples", "loss_pi")}))
        row = dict(warmup=i == 0, seconds=dt, decisions_per_s=samples / dt,
                   peak_cuda_mib=torch.cuda.max_memory_allocated() / 2**20,
                   **{k: metrics[k] for k in ("samples", "minibatches", "micro_batches", "fast_path", "loss_pi",
                                              "nonfinite_skipped", "illegal_chosen", "time_train", "time_prep")})
        rows.append(row)
        print(json.dumps(row), flush=True)
        if i and perf_counter() - start >= a.seconds:
            break
    timed = rows[1:]
    with a.input.open("rb") as stream:
        input_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    result = dict(benchmark="offline greedy replay, production Learner.update, fresh AdamW, fixed batch",
                  input_sha256=input_sha, checkpoint="IRONCLAD-S49-v41954-ema", device=torch.cuda.get_device_name(),
                  torch=torch.__version__, cuda=torch.version.cuda, mode="bf16 eager, no graphs or compile",
                  samples=samples, segments=len(segments), terminal_present=terminal,
                  win_labels=sum(int(s.win_mask.sum()) for s in segments),
                  hp_labels=sum(int(s.hp_mask.sum()) for s in segments), minibatch=a.minibatch,
                  micro_batch=a.micro_batch, micro_tokens=a.micro_tokens, setup_seconds=setup_s,
                  measured_reps=len(timed), decisions_per_s=samples * len(timed) / sum(r["seconds"] for r in timed),
                  updates=rows)
    with a.out.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
