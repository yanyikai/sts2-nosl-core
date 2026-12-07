"""Production Route B Stage 2 Single-H200 Online PPO Trainer (Stage 2a smoke / 2b-1 / 2b-2).

Uses directly verified H200 optimal topology:
  - 4 actor processes x 32 envs = 128 patched original v0.114.0 hosts
  - Actor: TorchPolicy(use_graphs=True, compile_model=False), FileWeightSource
  - Learner: P0CombatLearner(fast=True, graphs=True, compile_model=False, micro_tokens=131072,
             bag_atomic=True, epochs=2, target_kl=0.015), Preparer pipelining
  - Modes:
      * freeze_bot6: freeze embeddings + blocks[0..5] (4.80M / 24.7% trainable), lr=6e-5
      * freeze_bot4: freeze embeddings + blocks[0..3] (8.55M / 44.0% trainable), lr=4e-5
      * full_kl:     full 19.4M trainable + post-PPO non-combat KL anchor to frozen S49, lr=8e-6
  - Built-in safeguards:
      * Excludes ALL pretest200 / blind1000 / historical seeds from training
      * 300s stall watchdog (prevents idle GPU credit burn)
      * --max-minutes hard wall-clock budget cap
      * Atomic latest.pt + milestone checkpointing every --ckpt-interval-s
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import shutil
import sys
import threading
import time
from typing import Any

import numpy as np
import torch

ALPHABET = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"


def canonical_seed(s: str) -> str:
    return s.upper().replace("O", "0").replace("I", "1").strip()


def load_excluded_seeds(work_dir: Path, base: Path) -> set[str]:
    excl: set[str] = set()
    for p in (
        work_dir / "panels/pretest200_seeds.txt",
        work_dir / "panels/blind1000_seeds.txt",
        base / "panel/formal.txt",
        base / "panel/holdout-1204.txt",
    ):
        if p.exists():
            for line in p.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
                s = line.strip()
                if s and not s.startswith("#"):
                    excl.add(canonical_seed(s))
    return excl


def setup_spire_base(base: Path, source: Path, device: str = "cuda"):
    os.chdir(source / "py")
    if str(source / "py") not in sys.path:
        sys.path.insert(0, str(source / "py"))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from spire.evalpanel import load_policy_net
    from spire.host import HostConfig
    vocab_path = source / "host/out/bin/SpireHost/release/vocab/vocab.json"
    catalog_path = source / "host/out/bin/SpireHost/release/vocab/catalog.json"
    weights_path = base / "weights/IRONCLAD-S49-v41954-ema.pt"
    net, tok, version, extra = load_policy_net(
        weights_path, device=device, weights="ema", vocab_path=vocab_path, catalog_path=catalog_path
    )
    ratings = source / "py/configs/removal-ratings.json"
    tok.config = replace(tok.config, commit_select=True, removal_rule=True, removal_ratings=str(ratings), rules_mode="free")
    net.rules_mode = "free"
    manifest = json.loads((source / "models/manifest.json").read_text(encoding="utf-8"))
    reset_flags = int(next(m for m in manifest["models"] if m["character"] == "IRONCLAD")["reset_flags"])
    profile = base / "original/veteran-profile.json"
    env = dict(
        os.environ,
        SPIREHOST_GAME_DIR=str(source / "host/game"),
        DOTNET_ROOT=str(base / "dotnet"),
        STS2_NOSL_VETERAN_PROFILE=str(profile),
        LC_ALL="C.UTF-8",
        DOTNET_PROCESSOR_COUNT="1",
        DOTNET_EnableCrashReport="0",
    )
    env.pop("STS2_NOSL_EXPORT_PROFILE", None)
    host_cfg = HostConfig(
        command=(str(base / "dotnet/dotnet"), str(source / "host/out/bin/SpireHost/release/SpireHost.dll"), "--serve"),
        cwd=str(source / "py"),
        env=env,
        transport="stdio",
        log_path=os.devnull,
        expected_hashes=(tok.vocab.hash, int(extra["catalog_hash"])),
        max_restarts=5,
        start_timeout=120,
        reset_timeout=90,
        step_timeout=90,
    )
    s49_cfg = json.loads((source / "py/configs/runs/S49-ironclad-19m-kick-v01140.json").read_bytes())
    return net, tok, version, extra, reset_flags, host_cfg, s49_cfg


def _actor_proc(slot, base_s, source_s, work_s, envs, shm_spec, tx_conn, weight_dir_s, stop_ev, run_seed):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    base, source, work = Path(base_s), Path(source_s), Path(work_s)
    net, tok, version, extra, reset_flags, host_cfg, s49_cfg = setup_spire_base(base, source, device="cuda")
    from spire.actor import Actor, ActorConfig, EpisodeJob, TorchPolicy, parse_lineup
    from spire.host import HostProcess
    from spire.ipc import ShmRing
    from spire.learner import FileWeightSource
    from spire.rewards import RewardConfig, RoomIds
    from spire.rollout import RolloutConfig, RolloutStore
    from spire.sysutil import cuda_blocking_sync

    cuda_blocking_sync()
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    chars = parse_lineup("IRONCLAD", tok.vocab)
    excl = load_excluded_seeds(work, base)

    class DisjointTrainSeeds:
        exhausted = False

        def __init__(self, rs: int):
            self.rng = random.Random(rs)

        def next_job(self, env_id: int):
            while True:
                s = canonical_seed("T2" + f"{slot:01d}" + "".join(self.rng.choice(ALPHABET) for _ in range(9)))
                if s not in excl:
                    return EpisodeJob(chars, "IRONCLAD", 10, s)

    ring = ShmRing.attach(shm_spec, tx_conn)
    wsrc = FileWeightSource(Path(weight_dir_s))
    pol = TorchPolicy(
        net,
        tok,
        mode="sample",
        use_graphs=True,
        compile_model=False,
        weights=wsrc,
        poll_interval=0.5,
        seed=run_seed + slot * 1009,
        combat_temperature=s49_cfg["ppo"]["combat_temperature"],
        exploration_by_kind=tuple((int(k), float(v)) for k, v in s49_cfg["ppo"]["exploration_by_kind"]),
        exploration_choice_uniform=bool(s49_cfg["ppo"]["exploration_choice_uniform"]),
    )
    pol.wait_for_weights(90.0)
    store = RolloutStore(
        ring.put,
        RoomIds.from_vocab(tok.vocab),
        config=RolloutConfig(**s49_cfg["rollout"]),
        rewards=RewardConfig(**dict(s49_cfg["rewards"], gamma=s49_cfg["ppo"]["gae"]["gamma"])),
        beh_temp=True,
        beh_max_prob=True,
        record_prog=True,
    )
    acfg = ActorConfig(
        mode="train",
        reset_flags=reset_flags,
        max_episode_decisions=20_000,
        max_batch=min(64, max(16, envs)),
        min_group=min(64, max(16, envs)),
        max_wait_ms=0.3,
        max_inflight=2,
        report_interval=float("inf"),
        env_id_base=slot * envs,
    )
    hosts = [HostProcess(host_cfg) for _ in range(envs)]
    try:
        actor = Actor(hosts, pol, tok, DisjointTrainSeeds(run_seed * 17 + slot * 97), acfg, store=store)
        actor.run(stop=lambda: stop_ev.is_set())
    finally:
        pol.close()
        for h in hosts:
            try:
                h.close()
            except Exception:
                pass
        ring.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--mode", choices=("freeze_bot6", "freeze_bot4", "full_kl"), default="freeze_bot6")
    ap.add_argument("--resume-ckpt", type=Path, default=None)
    ap.add_argument("--target-samples", type=int, default=3_500_000)
    ap.add_argument("--max-minutes", type=float, default=30.0)
    ap.add_argument("--iter-samples", type=int, default=77824)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.0, help="0 = mode default (6e-5 bot6, 4e-5 bot4, 8e-6 full_kl)")
    ap.add_argument("--tie-beta", type=float, default=0.10)
    ap.add_argument("--tie-clip", type=float, default=0.10)
    ap.add_argument("--tie-c-pot", type=float, default=0.30)
    ap.add_argument("--tie-p-gate", type=float, default=0.90)
    ap.add_argument("--no-tie-center", action="store_true")
    ap.add_argument("--macro-kl", type=float, default=0.05)
    ap.add_argument("--combat-kl", type=float, default=0.003)
    ap.add_argument("--n-actors", type=int, default=4)
    ap.add_argument("--envs-per-actor", type=int, default=32)
    ap.add_argument("--ckpt-interval-s", type=float, default=1200.0)
    ap.add_argument("--milestone-every", type=int, default=200)
    ap.add_argument("--watchdog-s", type=float, default=300.0)
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args()

    kit_dir = Path(__file__).resolve().parent
    if str(kit_dir) not in sys.path:
        sys.path.insert(0, str(kit_dir))

    source = args.base / "fixed-hosts-1204/spirenet-five"
    run_dir = args.work / "runs" / args.run_name
    ckpt_dir = run_dir / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    wdir = Path(f"/tmp/rtb_weights_{args.run_name}_{os.getpid()}")
    shutil.rmtree(wdir, ignore_errors=True)
    wdir.mkdir(parents=True, exist_ok=True)

    net, tok, version, extra, reset_flags, host_cfg, s49_cfg = setup_spire_base(args.base, source, device="cuda")
    # Load frozen S49 anchor_net (always stays pristine S49-v41954-ema!)
    from spire.evalpanel import load_policy_net
    from spire.ipc import ShmRing
    from spire.kickstart import KickstartConfig
    from spire.learner import FileWeightPublisher, PPOConfig
    from spire.rollout import GAEConfig, SegmentRing
    from spire.schema import Kind
    from spire.sysutil import cuda_blocking_sync
    from spire.train import Preparer

    from p0_learner import P0CombatLearner, P0Config, apply_freeze

    cuda_blocking_sync()
    vocab_path = source / "host/out/bin/SpireHost/release/vocab/vocab.json"
    catalog_path = source / "host/out/bin/SpireHost/release/vocab/catalog.json"
    anchor_net, _, _, _ = load_policy_net(
        args.base / "weights/IRONCLAD-S49-v41954-ema.pt",
        device="cuda",
        weights="ema",
        vocab_path=vocab_path,
        catalog_path=catalog_path,
    )
    anchor_net.rules_mode = "free"
    anchor_net.eval().requires_grad_(False)

    keep_top = 2 if args.mode == "freeze_bot6" else (4 if args.mode == "freeze_bot4" else None)
    lr = args.lr if args.lr > 0 else (6e-5 if args.mode == "freeze_bot6" else (4e-5 if args.mode == "freeze_bot4" else 8e-6))
    use_macro_kl = args.mode == "full_kl" and args.macro_kl > 0.0

    net.bag_atomic = True
    param_info = apply_freeze(net, keep_top)
    p0_cfg = P0Config(
        enabled=True,
        split_adv_norm=True,
        ent_decay_enabled=True,
        tie_enabled=True,
        tie_p_gate=args.tie_p_gate,
        tie_beta=args.tie_beta,
        tie_clip=args.tie_clip,
        tie_c_pot=args.tie_c_pot,
        tie_center=not args.no_tie_center,
        keep_top_blocks=keep_top,
        strict_asserts=True,
    )

    ppo = s49_cfg["ppo"]
    # Keep MicroStepper's kickstart OFF so async copy_stream pipeline=True & allow_lookahead=True stay at full ~2,000 samples/s;
    # P0CombatLearner applies fast exact post-PPO KL(pi_S49 || pi_student) anchor on non-combat steps ONLY!
    kick_cfg = KickstartConfig()
    cfg = PPOConfig(
        epochs=args.epochs,
        minibatch=8192,
        micro_batch=4096,
        micro_tokens=131072,
        clip=ppo["clip"],
        adv_norm=True,
        ent_coef=ppo["ent_coef"],
        ent_coef_by_kind=tuple((int(k), float(v)) for k, v in ppo["ent_coef_by_kind"]),
        ent_coef_seat_scaled=bool(ppo["ent_coef_seat_scaled"]),
        exploration_by_kind=tuple((int(k), float(v)) for k, v in ppo["exploration_by_kind"]),
        exploration_choice_uniform=bool(ppo["exploration_choice_uniform"]),
        uniform_kl_by_kind=tuple((int(k), float(v)) for k, v in ppo["uniform_kl_by_kind"]),
        vf_coef=ppo["vf_coef"],
        aux_win=ppo["aux_win"],
        aux_floors=ppo["aux_floors"],
        aux_hp=ppo["aux_hp"],
        lr=lr,
        weight_decay=ppo["weight_decay"],
        ema_decay=ppo["ema_decay"],
        bf16=True,
        target_kl=0.015,
        kl_lr_target=0.004,
        combat_temperature=ppo["combat_temperature"],
        gae=GAEConfig(**ppo["gae"]),
        shaping_end_scale=ppo["shaping_end_scale"],
        shaping_fade_updates=ppo["shaping_fade_updates"],
        kickstart=kick_cfg,
    )
    pub = FileWeightPublisher(wdir)
    learner = P0CombatLearner(
        net,
        tok,
        cfg,
        device="cuda",
        size_fn=lambda s: tok.config.bucket(s.n_tokens),
        publisher=pub,
        fast=True,
        graphs=True,
        compile_model=False,
        teacher=None,
        teacher_sha256="",
        acting_weights="ema",
        confident_keep=0.2,
        confident_tau=0.9,
        confident_exempt_kinds=(
            int(Kind.MAP),
            int(Kind.COMBAT),
            int(Kind.CARD_SELECT),
            int(Kind.CARD_REWARD),
            int(Kind.EVENT),
            int(Kind.SHOP),
            int(Kind.REST),
        ),
        p0_cfg=p0_cfg,
        anchor_net=anchor_net,
        macro_kl_coef=args.macro_kl if use_macro_kl else 0.0,
        combat_kl_coef=args.combat_kl if use_macro_kl else 0.0,
    )

    # Resume weights if provided (strict load of model+ema; preserve fresh freeze opt if param groups differ)
    if args.resume_ckpt is not None and args.resume_ckpt.exists():
        ck = torch.load(args.resume_ckpt, map_location="cuda", weights_only=True)
        if "model" in ck and "ema" in ck:
            learner.model.load_state_dict(ck["model"])
            learner.ema.load_state_dict(ck["ema"])
            if "counters" in ck:
                learner.samples_seen = int(ck["counters"].get("samples_seen", 0))
                learner.updates = int(ck["counters"].get("updates", 0))
                learner.version = int(ck["counters"].get("version", 0))
            print(f"Resumed weights from {args.resume_ckpt} (updates={learner.updates}, samples={learner.samples_seen})", flush=True)
        else:
            print(f"Loaded EMA-only init from {args.resume_ckpt}", flush=True)

    ckpt_extra = dict(extra)
    ckpt_extra["tokenizer"] = tok.config.to_dict() if hasattr(tok.config, "to_dict") else extra.get("tokenizer", {})
    ckpt_extra["route_b_mode"] = args.mode
    ckpt_extra["p0_cfg"] = asdict(p0_cfg)
    (run_dir / "run_config.json").write_text(
        json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "param_info": param_info, "p0_cfg": asdict(p0_cfg)}, indent=2),
        encoding="utf-8",
    )

    learner.publish()
    start_samples = learner.samples_seen
    target_end_samples = start_samples + args.target_samples

    ctx = mp.get_context("spawn")
    stop_ev = ctx.Event()
    seg_ring = SegmentRing(1 << 20)
    owners, rx_rings, procs = [], [], []
    for s in range(args.n_actors):
        owner, spec = ShmRing.create(128 << 20)
        rx, tx = ctx.Pipe(duplex=False)
        owners.append(owner)
        rx_rings.append((ShmRing.attach(spec, rx), rx))
        p = ctx.Process(
            target=_actor_proc,
            args=(s, str(args.base), str(source), str(args.work), args.envs_per_actor, spec, tx, str(wdir), stop_ev, args.seed),
        )
        p.start()
        tx.close()
        procs.append(p)

    recv_stop = threading.Event()

    def recv_loop():
        from multiprocessing.connection import wait
        conns = {rx: ring for ring, rx in rx_rings}
        while not recv_stop.is_set():
            if not conns:
                time.sleep(0.05)
                continue
            ready = wait(list(conns.keys()), timeout=0.05)
            for c in ready:
                try:
                    msg = c.recv()
                    seg = conns[c].get(msg)
                    seg_ring.put(seg)
                except EOFError:
                    conns.pop(c, None)
                except Exception:
                    pass

    rt = threading.Thread(target=recv_loop, daemon=True)
    rt.start()

    pipe = Preparer(learner, seg_ring, args.iter_samples, max_staleness=32)
    metrics_path = run_dir / "metrics.jsonl"
    t0 = time.monotonic()
    last_ckpt_t = t0
    u1_t: float | None = None
    u1_s: int | None = None
    history: list[dict[str, Any]] = []
    stop_reason = "completed"

    print(
        f"START {args.run_name}: mode={args.mode} lr={lr} epochs={args.epochs} "
        f"params={param_info['trainable_params']:,} ({param_info['trainable_pct']}%) "
        f"target_new_samples={args.target_samples:,} max_min={args.max_minutes}",
        flush=True,
    )

    try:
        while learner.samples_seen < target_end_samples:
            elapsed = time.monotonic() - t0
            if elapsed >= args.max_minutes * 60.0:
                stop_reason = "max_minutes"
                break
            tw0 = time.perf_counter()
            handover = pipe.get(args.watchdog_s)
            if handover is None:
                stop_reason = f"watchdog_timeout_{int(args.watchdog_s)}s"
                print(f"WATCHDOG TRIGGERED after {args.watchdog_s}s with no batch! Stopping cleanly.", flush=True)
                break
            wait_s = time.perf_counter() - tw0
            tu0 = time.perf_counter()
            m = learner.update_prepared(handover.prepared)
            torch.cuda.synchronize()
            upd_s = time.perf_counter() - tu0
            pipe.done()

            now = time.monotonic() - t0
            if u1_t is None:
                u1_t = now
                u1_s = learner.samples_seen
                r_steady = 0.0
            else:
                r_steady = (learner.samples_seen - u1_s) / max(now - u1_t, 1e-6)

            rec = {
                "kind": "train",
                "updates": learner.updates,
                "samples_seen": learner.samples_seen,
                "new_samples": learner.samples_seen - start_samples,
                "elapsed": round(now, 2),
                "r_steady": round(r_steady, 1),
                "wait_s": round(wait_s, 3),
                "upd_s": round(upd_s, 3),
                "train_s": round(float(m.get("time_train", 0.0)), 3),
                "prep_s": round(float(m.get("time_prep", 0.0)), 3),
                "epochs_done": round(float(m.get("epochs_done", 0.0)), 2),
                "early_stop": bool(m.get("early_stop", False)),
                "kl": round(float(m.get("approx_kl", 0.0)), 5),
                "loss_pi": round(float(m.get("loss_pi", 0.0)), 5),
                "loss_v": round(float(m.get("loss_v", 0.0)), 5),
                "nonfinite": int(m.get("nonfinite_skipped", 0)),
                "illegal": int(m.get("illegal_chosen", 0)),
                **{k: round(float(v), 5) if isinstance(v, float) else v for k, v in m.items() if k.startswith(("p0_", "kick_"))},
            }
            history.append(rec)
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")
            if learner.updates <= 5 or learner.updates % 5 == 0:
                print(json.dumps(rec), flush=True)

            if time.monotonic() - last_ckpt_t >= args.ckpt_interval_s:
                learner.save(ckpt_dir / "latest.pt", extra=ckpt_extra)
                last_ckpt_t = time.monotonic()
            if args.milestone_every > 0 and learner.updates % args.milestone_every == 0:
                learner.save(ckpt_dir / f"u{learner.updates:06d}.pt", extra=ckpt_extra)
    finally:
        learner.save(ckpt_dir / "latest.pt", extra=ckpt_extra)
        pipe.close()
        stop_ev.set()
        recv_stop.set()
        rt.join(timeout=5)
        for p in procs:
            p.join(timeout=15)
            if p.is_alive():
                p.terminate()
        for r, c in rx_rings:
            try:
                r.close()
                c.close()
            except Exception:
                pass
        for o in owners:
            try:
                o.close()
                o.unlink()
            except Exception:
                pass
        shutil.rmtree(wdir, ignore_errors=True)

    wall_s = time.monotonic() - t0
    steady_rows = history[1:] if len(history) >= 2 else history
    final_r = (history[-1]["samples_seen"] - history[0]["samples_seen"]) / max(history[-1]["elapsed"] - history[0]["elapsed"], 1e-6) if len(history) >= 2 else 0.0
    summary = {
        "run_name": args.run_name,
        "mode": args.mode,
        "stop_reason": stop_reason,
        "wall_s": round(wall_s, 1),
        "est_credits": round(wall_s / 3600.0, 3),
        "updates_this_run": len(history),
        "total_updates": learner.updates,
        "new_samples": learner.samples_seen - start_samples,
        "total_samples_seen": learner.samples_seen,
        "steady_r_samples_per_s": round(final_r, 1),
        "mean_kl": round(float(np.mean([r["kl"] for r in steady_rows])), 5) if steady_rows else 0.0,
        "mean_epochs_done": round(float(np.mean([r["epochs_done"] for r in steady_rows])), 2) if steady_rows else 0.0,
        "early_stop_frac": round(float(np.mean([1.0 if r["early_stop"] else 0.0 for r in steady_rows])), 3) if steady_rows else 0.0,
        "nonfinite_total": sum(r["nonfinite"] for r in history),
        "illegal_total": sum(r["illegal"] for r in history),
        "mean_p0_gated_frac": round(float(np.mean([r.get("p0_gated_frac", 0.0) for r in steady_rows])), 4) if steady_rows else 0.0,
        "mean_p0_anchor_ms": round(float(np.mean([r.get("p0_anchor_ms", 0.0) for r in steady_rows])), 2) if steady_rows else 0.0,
        "mean_p0_adv_combat_norm_std": round(float(np.mean([r.get("p0_adv_combat_norm_std", 0.0) for r in steady_rows])), 4) if steady_rows else 0.0,
        "mean_p0_adv_macro_norm_std": round(float(np.mean([r.get("p0_adv_macro_norm_std", 0.0) for r in steady_rows])), 4) if steady_rows else 0.0,
        "mean_p0_ent_highp": round(float(np.mean([r.get("p0_ent_combat_highp", 0.0) for r in steady_rows])), 6) if steady_rows else 0.0,
        "latest_ckpt": str(ckpt_dir / "latest.pt"),
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nRUN SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
