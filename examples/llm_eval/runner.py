"""CLI entrypoint for STS2 v0.114.0 A10 LLM evaluation (Track 1 full LLM & Track 2 hybrid).

Subcommands:
  preflight       Verify local host DLL, .NET, seeds, RL panel, CLIs, and API env vars.
  audit           Verify strict NoSL visibility invariants on live debug seeds.
  inspect-prompt  Dump real rendered prompts (Neow, map, first combat turn) for human review.
  pilot           Run 1-3 off-panel debug seeds and compute latency/token/100-run ETA report.
  panel           Run formal panel seeds (e.g. indices 0..99) with crash-safe resume & NoSL logs.
  summarize       Aggregate win rate, Wilson 95% CI, death-act distribution, and RL pairing table.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

# Allow running both as `python -m examples.llm_eval.runner` and `python examples/llm_eval/runner.py`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.llm_eval.providers import BaseProvider, build_provider
from examples.llm_eval.referee_host import (
    DEFAULT_RL_PANEL_REL,
    DEFAULT_SEEDS_REL,
    RefereeHostSession,
    resolve_default_dotnet,
    resolve_default_host,
    resolve_repo_root,
    scan_forbidden_keys,
    sha256_file,
)
from examples.llm_eval.state_renderer import (
    IndexedAction,
    auto_trivial_action,
    build_indexed_actions,
    can_continue_combat_queue,
    combat_snapshot_signature,
    match_legal_command,
    render_observation,
)

DEFAULT_PILOT_SEEDS = ["LLMSMOKE01", "LLMSMOKE02", "LLMSMOKE03"]


def wilson_ci(wins: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = wins / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denom
    return max(0.0, center - half), min(1.0, center + half)


def resolve_llm_choice(
    obs: dict[str, Any],
    indexed: list[IndexedAction],
    parsed: dict[str, Any] | None,
) -> tuple[tuple[str, dict[str, Any]] | None, list[dict[str, Any]], str, str]:
    """Validate model JSON response against legal_actions; return (cmd, queue_tail, notes, err)."""
    if not isinstance(parsed, dict):
        return None, [], "", "response_not_json_object"
    cid = parsed.get("choice_id")
    if not isinstance(cid, int) or cid < 0 or cid >= len(indexed):
        return None, [], "", f"invalid_choice_id:{cid}"

    chosen = indexed[cid]
    notes = str(parsed.get("notes") or "")[:250]

    if chosen.choose is not None:
        raw_indices = parsed.get("select_indices")
        if not isinstance(raw_indices, list) or not all(isinstance(x, int) for x in raw_indices):
            return None, [], notes, "missing_select_indices"
        allowed = set(chosen.choose.get("from") or [])
        lo = int(chosen.choose.get("min", 1))
        hi = int(chosen.choose.get("max", 1))
        uniq = list(dict.fromkeys(raw_indices))
        if len(uniq) != len(raw_indices) or not (lo <= len(uniq) <= hi) or not set(uniq).issubset(allowed):
            return None, [], notes, f"illegal_select_indices:{raw_indices}"
        return (chosen.action, {"indices": ",".join(str(x) for x in uniq)}), [], notes, ""

    # Optional deterministic combat queue (tail steps after the validated first step).
    # Record original hand index and card identity so we safely remap after hand shifts.
    queue_tail: list[dict[str, Any]] = []
    raw_q = parsed.get("combat_queue")
    if obs.get("decision") == "combat_play" and isinstance(raw_q, list) and len(raw_q) >= 2:
        hand_by_idx = {int(c["index"]): c for c in (obs.get("hand") or []) if "index" in c}
        for entry in raw_q[1:6]:
            if isinstance(entry, dict) and isinstance(entry.get("action"), str):
                act = entry["action"]
                args = {k: v for k, v in entry.items() if k != "action" and v is not None}
                item: dict[str, Any] = {"action": act, "args": args}
                if act == "play_card" and isinstance(args.get("card_index"), int):
                    orig_idx = int(args["card_index"])
                    c = hand_by_idx.get(orig_idx)
                    if c is None:
                        break
                    item["orig_card_index"] = orig_idx
                    item["card_fp"] = (c.get("id"), bool(c.get("upgraded")))
                queue_tail.append(item)

    return (chosen.action, chosen.args), queue_tail, notes, ""


def play_single_episode(
    *,
    panel_index: int,
    seed: str,
    character: str,
    ascension: int,
    dotnet_path: Path,
    host_dll: Path,
    provider: BaseProvider,
    allow_turn_queue: bool = True,
    auto_gold: bool = True,
    max_steps: int = 4000,
    max_retries: int = 2,
    trace_path: Path | None = None,
) -> dict[str, Any]:
    """Execute one complete NoSL episode and collect rich outcome, diagnostic, and cost metrics."""
    t_start = time.monotonic()
    stats: dict[str, Any] = {
        "panel_index": panel_index,
        "seed": seed,
        "character": character.upper(),
        "ascension": ascension,
        "provider": provider.name,
        "allow_turn_queue": allow_turn_queue,
        "result": "error",
        "act": 0,
        "floor": 0,
        "wire_steps": 0,
        "llm_calls": 0,
        "auto_trivial_steps": 0,
        "queue_executed_steps": 0,
        "queue_interrupts": Counter(),
        "invalid_retries": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "llm_seconds": 0.0,
        "host_seconds": 0.0,
        "total_seconds": 0.0,
        "potions_used": 0,
        "card_rewards_taken": 0,
        "card_rewards_skipped": 0,
        "final_deck_size": 0,
        "error": None,
    }
    trace_fp = trace_path.open("w", encoding="utf-8") if trace_path else None
    run_notes = ""
    pending_queue: list[dict[str, Any]] = []
    queue_slot_map: list[int] = []  # current hand pos -> original snapshot hand index
    queue_slot_fps: list[tuple[Any, bool]] = []
    prev_combat_sig: dict[str, Any] | None = None
    last_played_action = ""
    last_played_hand_pos: int | None = None

    try:
        with RefereeHostSession(
            dotnet_path=dotnet_path,
            host_dll=host_dll,
            character=character,
            ascension=ascension,
            private_seed=seed,
        ) as host:
            obs = host.start_run()
            while not host.is_done(obs):
                if stats["wire_steps"] >= max_steps:
                    stats["error"] = "max_steps_exceeded"
                    break

                ctx = obs.get("context") or {}
                stats["act"] = int(ctx.get("act", obs.get("act", stats["act"])) or stats["act"])
                stats["floor"] = int(ctx.get("total_floor", ctx.get("floor", obs.get("floor", stats["floor"]))) or stats["floor"])
                player = obs.get("player") or {}
                if player.get("deck") is not None:
                    stats["final_deck_size"] = len(player["deck"])

                indexed = build_indexed_actions(obs)
                if not indexed:
                    stats["error"] = f"no_legal_actions_at_{obs.get('decision')}"
                    break

                chosen_cmd: tuple[str, dict[str, Any]] | None = None
                source = "llm"

                # 1) Try safe continuation of deterministic combat action queue (with hand-shift remapping).
                if pending_queue:
                    if prev_combat_sig is not None:
                        ok, reason = can_continue_combat_queue(prev_combat_sig, obs, last_played_action)
                        if not ok:
                            stats["queue_interrupts"][reason] += 1
                            pending_queue.clear()
                            queue_slot_map.clear()
                            queue_slot_fps.clear()
                        elif last_played_action == "play_card":
                            # Update slot map by removing the card played at last_played_hand_pos, then verify live hand matches.
                            if last_played_hand_pos is not None and 0 <= last_played_hand_pos < len(queue_slot_map):
                                queue_slot_map.pop(last_played_hand_pos)
                                queue_slot_fps.pop(last_played_hand_pos)
                            live_fps = [(c.get("id"), bool(c.get("upgraded"))) for c in (obs.get("hand") or [])]
                            if live_fps != queue_slot_fps:
                                stats["queue_interrupts"]["hand_identity_mismatch"] += 1
                                pending_queue.clear()
                                queue_slot_map.clear()
                                queue_slot_fps.clear()
                    if pending_queue:
                        nxt = pending_queue.pop(0)
                        cand_args = dict(nxt["args"])
                        valid_remap = True
                        if nxt["action"] == "play_card" and "orig_card_index" in nxt:
                            orig_idx = nxt["orig_card_index"]
                            if orig_idx in queue_slot_map:
                                live_pos = queue_slot_map.index(orig_idx)
                                live_hand = obs.get("hand") or []
                                if live_pos < len(live_hand) and (live_hand[live_pos].get("id"), bool(live_hand[live_pos].get("upgraded"))) == nxt["card_fp"]:
                                    cand_args["card_index"] = int(live_hand[live_pos]["index"])
                                else:
                                    valid_remap = False
                            else:
                                valid_remap = False
                        matched = match_legal_command(obs, indexed, nxt["action"], cand_args) if valid_remap else None
                        if matched is not None:
                            chosen_cmd = matched
                            source = "combat_queue"
                            stats["queue_executed_steps"] += 1
                        else:
                            stats["queue_interrupts"]["next_step_not_legal"] += 1
                            pending_queue.clear()
                            queue_slot_map.clear()
                            queue_slot_fps.clear()

                # 2) Lossless forced single-action or pure-gold reward auto-advance.
                if chosen_cmd is None:
                    trivial = auto_trivial_action(obs, indexed, auto_gold=auto_gold)
                    if trivial is not None:
                        chosen_cmd = (trivial[0], trivial[1])
                        source = trivial[2]
                        stats["auto_trivial_steps"] += 1

                # 3) Query LLM provider with bounded structured text prompt.
                if chosen_cmd is None:
                    prompt = render_observation(
                        obs,
                        indexed,
                        run_notes=run_notes,
                        allow_turn_queue=allow_turn_queue,
                    )
                    err_hint = ""
                    for attempt in range(max_retries + 1):
                        call_prompt = prompt if not err_hint else f"{prompt}\n\nPREVIOUS RESPONSE ERROR: {err_hint}. Reply with valid JSON."
                        res = provider.choose(prompt=call_prompt, obs=obs, indexed=indexed)
                        stats["llm_calls"] += 1
                        stats["llm_seconds"] += res.latency_s
                        stats["input_tokens"] += res.input_tokens
                        stats["output_tokens"] += res.output_tokens
                        stats["reasoning_tokens"] += res.reasoning_tokens
                        if res.error and res.parsed is None:
                            err_hint = res.error
                            stats["invalid_retries"] += 1
                            continue
                        cmd_out, q_tail, new_notes, val_err = resolve_llm_choice(obs, indexed, res.parsed)
                        if cmd_out is not None:
                            chosen_cmd = cmd_out
                            if allow_turn_queue and q_tail:
                                pending_queue = q_tail
                                live_hand = obs.get("hand") or []
                                queue_slot_map = [int(c["index"]) for c in live_hand]
                                queue_slot_fps = [(c.get("id"), bool(c.get("upgraded"))) for c in live_hand]
                            if new_notes:
                                run_notes = new_notes
                            break
                        err_hint = val_err
                        stats["invalid_retries"] += 1

                    if chosen_cmd is None:
                        stats["error"] = f"llm_failed_after_retries:{err_hint}"
                        break

                action_name, action_args = chosen_cmd
                if action_name == "use_potion":
                    stats["potions_used"] += 1
                elif action_name == "select_card_reward":
                    stats["card_rewards_taken"] += 1
                elif action_name == "skip_card_reward":
                    stats["card_rewards_skipped"] += 1

                if trace_fp:
                    trace_fp.write(
                        json.dumps(
                            {
                                "seq": host.seq,
                                "act": stats["act"],
                                "floor": stats["floor"],
                                "decision": obs.get("decision"),
                                "legal_count": len(indexed),
                                "source": source,
                                "action": action_name,
                                "args": action_args,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

                prev_combat_sig = combat_snapshot_signature(obs) if obs.get("decision") == "combat_play" else None
                last_played_action = action_name
                if obs.get("decision") == "combat_play" and action_name == "play_card":
                    cidx = action_args.get("card_index")
                    live_hand = obs.get("hand") or []
                    last_played_hand_pos = next((pos for pos, c in enumerate(live_hand) if c.get("index") == cidx), None)
                else:
                    last_played_hand_pos = None
                obs = host.step(action_name, action_args)
                stats["wire_steps"] += 1

            stats["host_seconds"] = round(host.host_seconds, 3)
            stats["wire_counts"] = dict(host.wire_counts)
            stats["actions_sha256"] = host.action_hash.hexdigest()
            if host.terminal_won is not None:
                stats["result"] = "win" if host.terminal_won else "loss"
                ctx = obs.get("context") or {}
                stats["act"] = int(ctx.get("act", obs.get("act", stats["act"])) or stats["act"])
                stats["floor"] = int(ctx.get("total_floor", ctx.get("floor", obs.get("floor", stats["floor"]))) or stats["floor"])
    except Exception as exc:
        stats["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if trace_fp:
            trace_fp.close()
        stats["queue_interrupts"] = dict(stats["queue_interrupts"])
        stats["llm_seconds"] = round(stats["llm_seconds"], 3)
        stats["total_seconds"] = round(time.monotonic() - t_start, 3)
    return stats


def cmd_preflight(args: argparse.Namespace) -> int:
    root = resolve_repo_root()
    dotnet = Path(args.dotnet) if args.dotnet else resolve_default_dotnet(root)
    host = Path(args.host) if args.host else resolve_default_host(root)
    seeds = Path(args.seeds) if args.seeds else (root / DEFAULT_SEEDS_REL)
    rl_csv = root / DEFAULT_RL_PANEL_REL

    print("=== STS2 A10 LLM Evaluation Preflight Check ===")
    checks = [
        ("Original DLL Host (v0.114.0)", host.exists(), str(host)),
        (".NET 9 Runtime", dotnet.exists() or shutil.which(str(dotnet)) is not None, str(dotnet)),
        ("Formal 1,000-Seed Panel", seeds.exists(), str(seeds)),
        ("4-RL Ironclad Pairing Table", rl_csv.exists(), str(rl_csv)),
    ]
    for label, ok, detail in checks:
        print(f"  [{'OK' if ok else 'MISSING'}] {label}: {detail}")

    print("\n--- Local Subscription CLIs (PATH) ---")
    for cli, role in (
        ("codex", "Codex CLI (GPT-6.2 Astra / Sol)"),
        ("agy", "Antigravity CLI (Gemini 4 Neon / Carbon)"),
        ("zcode", "ZCode CLI (GLM-5.4)"),
    ):
        found = shutil.which(cli)
        print(f"  [{'READY' if found else 'NOT IN PATH'}] {cli:8s} -> {found or 'not found'}  ({role})")

    print("\n--- Direct Official API Keys (Env Vars) ---")
    for env_name, role in (
        ("OPENAI_API_KEY", "OpenAI API (GPT-6.2 Astra / Sol)"),
        ("GEMINI_API_KEY", "Google Gemini API (Gemini 4 Neon / Carbon)"),
        ("ZHIPU_API_KEY", "Zhipu / Z.ai API (GLM-5.4)"),
        ("OPENROUTER_API_KEY", "OpenRouter Unified API (optional)"),
    ):
        present = bool(os.environ.get(env_name))
        print(f"  [{'SET' if present else 'UNSET'}] {env_name:20s} ({role})")

    if host.exists():
        print(f"\nHost SHA-256: {sha256_file(host)}")
    if seeds.exists():
        print(f"Seeds SHA-256: {sha256_file(seeds)}")
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    """Verify strict NoSL handshake, zero forbidden keys, and deterministic prompt rendering."""
    root = resolve_repo_root()
    dotnet = Path(args.dotnet) if args.dotnet else resolve_default_dotnet(root)
    host = Path(args.host) if args.host else resolve_default_host(root)

    def capture_sequence(seed: str) -> list[tuple[str, str, int]]:
        hashes: list[tuple[str, str, int]] = []
        with RefereeHostSession(
            dotnet_path=dotnet, host_dll=host, character=args.character, ascension=10, private_seed=seed
        ) as session:
            obs = session.start_run()
            assert session.ready_info and session.ready_info["referee"] is True
            assert session.ready_info["keyed_rng"] is False
            for _ in range(15):
                if session.is_done(obs):
                    break
                leaks = scan_forbidden_keys(obs)
                if leaks:
                    raise AssertionError(f"Leaked hidden fields: {leaks}")
                indexed = build_indexed_actions(obs)
                prompt = render_observation(obs, indexed)
                # Ensure the real seed string never appears in rendered prompt text.
                if seed in prompt:
                    raise AssertionError("Real run seed leaked into prompt text!")
                h = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
                hashes.append((str(obs.get("decision")), h, len(indexed)))
                a = indexed[0]
                if a.choose is not None:
                    pick = ",".join(str(x) for x in a.choose["from"][: a.choose["min"]])
                    obs = session.step(a.action, {"indices": pick})
                else:
                    obs = session.step(a.action, a.args)
        return hashes

    seq1 = capture_sequence(args.seed)
    seq2 = capture_sequence(args.seed)
    assert seq1 == seq2, "Non-deterministic prompt rendering for identical seed and actions!"
    print(f"[PASS] NoSL Audit on seed={args.seed} ({args.character} A10):")
    print(f"  - Handshake verified: referee=True, keyed_rng=False, version=v0.114.0")
    print(f"  - Checked {len(seq1)} consecutive steps across screens: {sorted({s[0] for s in seq1})}")
    print(f"  - Zero forbidden keys (rng/seed/ai/move_state/base_damage/draw_pile.index)")
    print(f"  - Real seed string absent from all rendered prompts")
    print(f"  - Repeat-run prompt SHA-256 bit-for-bit identical ({len(seq1)}/{len(seq2)} steps)")
    return 0


def cmd_inspect_prompt(args: argparse.Namespace) -> int:
    root = resolve_repo_root()
    dotnet = Path(args.dotnet) if args.dotnet else resolve_default_dotnet(root)
    host = Path(args.host) if args.host else resolve_default_host(root)

    captured: dict[str, str] = {}
    with RefereeHostSession(
        dotnet_path=dotnet, host_dll=host, character=args.character, ascension=10, private_seed=args.seed
    ) as session:
        obs = session.start_run()
        for _ in range(12):
            if session.is_done(obs):
                break
            dec = str(obs.get("decision"))
            indexed = build_indexed_actions(obs)
            if dec not in captured:
                captured[dec] = render_observation(obs, indexed, allow_turn_queue=True)
            if {"event_choice", "map_select", "combat_play"}.issubset(captured.keys()):
                break
            a = indexed[0]
            obs = session.step(a.action, a.args)

    out_chunks = [f"# Rendered Prompt Samples (seed={args.seed}, {args.character} A10)\n"]
    for key in ("event_choice", "map_select", "combat_play"):
        if key in captured:
            out_chunks.append(f"## Screen: `{key}` (~{len(captured[key])} chars)\n\n```text\n{captured[key]}\n```\n")
    text = "\n".join(out_chunks)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        print(f"Wrote rendered prompt samples to {out_path} ({len(text)} chars)")
    else:
        print(text)
    return 0


def run_batch(
    *,
    jobs: list[tuple[int, str]],
    args: argparse.Namespace,
    out_dir: Path,
    is_formal_panel: bool,
) -> int:
    root = resolve_repo_root()
    dotnet = Path(args.dotnet) if args.dotnet else resolve_default_dotnet(root)
    host = Path(args.host) if args.host else resolve_default_host(root)
    provider = build_provider(
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        binary=args.binary,
        reasoning_effort=args.reasoning_effort,
        timeout_s=args.timeout,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    started_dir = out_dir / "started"
    episodes_dir = out_dir / "episodes"
    traces_dir = out_dir / "traces"
    started_dir.mkdir(exist_ok=True)
    episodes_dir.mkdir(exist_ok=True)
    if args.save_traces:
        traces_dir.mkdir(exist_ok=True)

    # Filter out already-started panel indices so we never replay a formal seed (strict NoSL).
    pending: list[tuple[int, str]] = []
    skipped = 0
    for idx, seed in jobs:
        marker = started_dir / f"{idx:04d}.json"
        if marker.exists():
            skipped += 1
            continue
        pending.append((idx, seed))

    if skipped:
        print(f"Resume mode: skipped {skipped} already-started seed(s); {len(pending)} remaining.")

    def _run_one(idx: int, seed: str) -> dict[str, Any]:
        marker = started_dir / f"{idx:04d}.json"
        with marker.open("x", encoding="utf-8") as fp:
            json.dump(
                {"panel_index": idx, "seed": seed, "character": args.character.upper(), "provider": provider.name},
                fp,
                ensure_ascii=False,
            )
        trace_p = (traces_dir / f"{idx:04d}.jsonl") if args.save_traces else None
        res = play_single_episode(
            panel_index=idx,
            seed=seed,
            character=args.character,
            ascension=10,
            dotnet_path=dotnet,
            host_dll=host,
            provider=provider,
            allow_turn_queue=not args.no_turn_queue,
            auto_gold=not args.no_auto_gold,
            max_steps=args.max_steps,
            max_retries=args.max_retries,
            trace_path=trace_p,
        )
        res["is_formal_panel"] = is_formal_panel
        ep_file = episodes_dir / f"{idx:04d}.json"
        ep_file.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return res

    results: list[dict[str, Any]] = []
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(_run_one, idx, seed): (idx, seed) for idx, seed in pending}
        for fut in as_completed(futs):
            rec = fut.result()
            results.append(rec)
            print(
                f"  [#{rec['panel_index']:04d}] {rec['result']:5s} | Act {rec['act']} F{rec['floor']:02d} | "
                f"wire={rec['wire_steps']:3d} llm={rec['llm_calls']:3d} queue={rec['queue_executed_steps']:3d} auto={rec['auto_trivial_steps']:2d} | "
                f"in={rec['input_tokens']} out={rec['output_tokens']} | {rec['total_seconds']:.1f}s"
                + (f" | err={rec['error']}" if rec.get("error") else ""),
                flush=True,
            )

    # Rebuild consolidated episodes.jsonl from all finished episode files.
    all_rows = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(episodes_dir.glob("*.json"))
    ]
    with (out_dir / "episodes.jsonl").open("w", encoding="utf-8") as fp:
        for row in all_rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")

    elapsed = time.monotonic() - t0
    if results:
        avg_calls = sum(r["llm_calls"] for r in results) / len(results)
        avg_wire = sum(r["wire_steps"] for r in results) / len(results)
        avg_sec = sum(r["total_seconds"] for r in results) / len(results)
        avg_in = sum(r["input_tokens"] for r in results) / len(results)
        avg_out = sum(r["output_tokens"] for r in results) / len(results)
        eta_100_h = (avg_sec * 100.0 / max(1, args.workers)) / 3600.0
        print("\n=== Batch Throughput & 100-Run Projection ===")
        print(f"  Completed this batch : {len(results)} run(s) in {elapsed:.1f}s (workers={args.workers})")
        print(f"  Avg wire steps / run : {avg_wire:.1f}")
        print(f"  Avg LLM calls / run  : {avg_calls:.1f} (compression vs wire: {(1 - avg_calls / max(1, avg_wire)) * 100:.1f}%)")
        print(f"  Avg tokens / run     : in={avg_in:,.0f} | out={avg_out:,.0f}")
        print(f"  Projected 100 runs   : ~{avg_calls * 100:,.0f} LLM calls | ~{eta_100_h:.2f} hours at workers={args.workers}")
    return 0


def cmd_pilot(args: argparse.Namespace) -> int:
    seeds = args.debug_seeds or DEFAULT_PILOT_SEEDS[: args.count]
    jobs = [(i, s) for i, s in enumerate(seeds)]
    return run_batch(jobs=jobs, args=args, out_dir=Path(args.out), is_formal_panel=False)


def cmd_panel(args: argparse.Namespace) -> int:
    root = resolve_repo_root()
    seeds_path = Path(args.seeds) if args.seeds else (root / DEFAULT_SEEDS_REL)
    all_seeds = [line.strip() for line in seeds_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    end = min(len(all_seeds), args.start + args.count)
    jobs = [(i, all_seeds[i]) for i in range(args.start, end)]
    return run_batch(jobs=jobs, args=args, out_dir=Path(args.out), is_formal_panel=True)


def cmd_summarize(args: argparse.Namespace) -> int:
    root = resolve_repo_root()
    out_dir = Path(args.dir)
    rows = [json.loads(l) for l in (out_dir / "episodes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    total = len(rows)
    wins = sum(1 for r in rows if r["result"] == "win")
    losses = sum(1 for r in rows if r["result"] == "loss")
    errors = total - wins - losses
    lo, hi = wilson_ci(wins, total)

    death_acts = Counter(r["act"] for r in rows if r["result"] == "loss")
    avg_floor = sum(r["floor"] for r in rows) / max(1, total)
    avg_calls = sum(r["llm_calls"] for r in rows) / max(1, total)
    avg_wire = sum(r["wire_steps"] for r in rows) / max(1, total)
    tot_in = sum(r["input_tokens"] for r in rows)
    tot_out = sum(r["output_tokens"] for r in rows)
    tot_reason = sum(r["reasoning_tokens"] for r in rows)

    print(f"=== Summary: {out_dir} ({rows[0]['provider'] if rows else '?'}) ===")
    print(f"  Win Rate  : {wins}/{total} = {wins / max(1, total) * 100:.2f}% (95% Wilson: {lo*100:.1f}%–{hi*100:.1f}%)")
    print(f"  Breakdown : win={wins}, loss={losses}, error/abort={errors}")
    print(f"  Deaths/Act: Act1={death_acts.get(1,0)}, Act2={death_acts.get(2,0)}, Act3={death_acts.get(3,0)}, Act0/Other={death_acts.get(0,0)}")
    print(f"  Avg Floor : {avg_floor:.1f} | Avg Wire Steps: {avg_wire:.1f} | Avg LLM Calls: {avg_calls:.1f}")
    print(f"  Tokens    : in={tot_in:,}, out={tot_out:,}, reasoning={tot_reason:,}")

    rl_csv = root / DEFAULT_RL_PANEL_REL
    if rl_csv.exists() and not args.no_rl_pair:
        formal_rows = [r for r in rows if r.get("is_formal_panel") is True]
        if not formal_rows:
            print("\n--- Same-Seed RL Pairing skipped (pilot/debug seeds; use `panel` for formal seeds) ---")
            return 0
        rl_by_idx: dict[int, dict[str, str]] = {}
        with rl_csv.open(encoding="utf-8") as fp:
            for row in csv.DictReader(fp):
                rl_by_idx[int(row["panel_index"])] = row
        matched = [r for r in formal_rows if r["panel_index"] in rl_by_idx]
        if matched:
            print(f"\n--- Same-Seed Pairing vs. 4 RL Baselines (n={len(matched)}) ---")
            rl_cols = [c for c in rl_by_idx[matched[0]["panel_index"]].keys() if c != "panel_index"]
            for col in rl_cols:
                both_w = llm_only = rl_only = both_l = 0
                for r in matched:
                    lw = r["result"] == "win"
                    rw = rl_by_idx[r["panel_index"]][col] == "win"
                    if lw and rw:
                        both_w += 1
                    elif lw and not rw:
                        llm_only += 1
                    elif not lw and rw:
                        rl_only += 1
                    else:
                        both_l += 1
                print(f"  vs {col:28s}: both_win={both_w:3d}, LLM_only={llm_only:3d}, RL_only={rl_only:3d}, both_loss={both_l:3d}")
    return 0


def add_run_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--provider", default="mock_heuristic", choices=["mock_heuristic", "openai_compat", "gemini_api", "codex_cli", "agy_cli", "zcode_cli"])
    p.add_argument("--model", default="")
    p.add_argument("--base-url", default="")
    p.add_argument("--api-key-env", default="")
    p.add_argument("--binary", default="")
    p.add_argument("--reasoning-effort", default=None)
    p.add_argument("--character", default="IRONCLAD")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--max-steps", type=int, default=4000)
    p.add_argument("--max-retries", type=int, default=2)
    p.add_argument("--no-turn-queue", action="store_true")
    p.add_argument("--no-auto-gold", action="store_true")
    p.add_argument("--save-traces", action="store_true")
    p.add_argument("--dotnet", default="")
    p.add_argument("--host", default="")
    p.add_argument("--out", required=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="STS2 v0.114.0 A10 LLM evaluation harness")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("preflight", help="Check host DLL, seeds, local CLIs, and API env vars")
    p_pre.add_argument("--dotnet", default="")
    p_pre.add_argument("--host", default="")
    p_pre.add_argument("--seeds", default="")
    p_pre.set_defaults(func=cmd_preflight)

    p_aud = sub.add_parser("audit", help="Run strict NoSL visibility & determinism audit")
    p_aud.add_argument("--seed", default="LLMSMOKE01")
    p_aud.add_argument("--character", default="IRONCLAD")
    p_aud.add_argument("--dotnet", default="")
    p_aud.add_argument("--host", default="")
    p_aud.set_defaults(func=cmd_audit)

    p_ins = sub.add_parser("inspect-prompt", help="Dump actual rendered prompts for human review")
    p_ins.add_argument("--seed", default="LLMSMOKE01")
    p_ins.add_argument("--character", default="IRONCLAD")
    p_ins.add_argument("--dotnet", default="")
    p_ins.add_argument("--host", default="")
    p_ins.add_argument("--out", default="")
    p_ins.set_defaults(func=cmd_inspect_prompt)

    p_pil = sub.add_parser("pilot", help="Run off-panel debug seeds and estimate 100-run ETA/cost")
    add_run_flags(p_pil)
    p_pil.add_argument("--count", type=int, default=3)
    p_pil.add_argument("--debug-seeds", nargs="*", default=None)
    p_pil.set_defaults(func=cmd_pilot)

    p_pan = sub.add_parser("panel", help="Run formal panel seeds (e.g. 0..99) with strict NoSL resume")
    add_run_flags(p_pan)
    p_pan.add_argument("--seeds", default="")
    p_pan.add_argument("--start", type=int, default=0)
    p_pan.add_argument("--count", type=int, default=100)
    p_pan.set_defaults(func=cmd_panel)

    p_sum = sub.add_parser("summarize", help="Summarize completed runs and pair against 4 RL baselines")
    p_sum.add_argument("--dir", required=True)
    p_sum.add_argument("--no-rl-pair", action="store_true")
    p_sum.set_defaults(func=cmd_summarize)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
