"""Antigravity native `run_workflow` runner for STS2 v0.114.0 A10 NoSL evaluation.

Drives the local original-DLL Sts2Headless.dll (STS2_REFEREE=1) directly from Python
and invokes Antigravity's built-in `agent()` primitive (inheriting the current model,
e.g. Gemini 4 Neon) with bounded per-combat / per-macro-window sessions to avoid
context rot while maintaining tactical continuity within each fight.
"""

from collections import Counter
import json
from pathlib import Path
import sys
import time

# Allow importing examples.llm_eval from workspace root inside run_workflow.
ROOT = Path(WORKSPACES[0]).resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.llm_eval.referee_host import (
    RefereeHostSession,
    resolve_default_dotnet,
    resolve_default_host,
)
from examples.llm_eval.runner import resolve_llm_choice
from examples.llm_eval.state_renderer import (
    auto_trivial_action,
    build_indexed_actions,
    can_continue_combat_queue,
    combat_snapshot_signature,
    match_legal_command,
    render_observation,
)

DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "choice_id": {"type": "integer", "description": "Index from LEGAL ACTIONS for the immediate next action."},
        "select_indices": {
            "type": "array",
            "items": {"type": "integer"},
            "description": "Required ONLY when choice_id refers to select_cards.",
        },
        "combat_queue": {
            "type": "array",
            "description": "Optional 1-6 deterministic combat_play steps starting with choice_id, using CURRENT hand indices.",
            "items": {
                "type": "object",
                "properties": {
                    "action": {"type": "string"},
                    "card_index": {"type": "integer"},
                    "target_index": {"type": "integer"},
                    "potion_index": {"type": "integer"},
                },
                "required": ["action"],
            },
        },
        "reason": {"type": "string", "description": "Short tactical rationale (<=120 chars)."},
        "notes": {"type": "string", "description": "Optional bounded run strategy note (<=200 chars)."},
    },
    "required": ["choice_id", "reason"],
}

cfg = dict(args or {})
SEED = str(cfg.get("seed", "LLMSMOKE01"))
PANEL_INDEX = int(cfg.get("panel_index", 0))
IS_FORMAL = bool(cfg.get("is_formal_panel", False))
CHARACTER = str(cfg.get("character", "IRONCLAD")).upper()
MODEL_TIER = str(cfg.get("model", "inherit"))
TYPE_NAME = str(cfg.get("type_name", "sts2_a10_player"))
MAX_LLM_CALLS = int(cfg.get("max_llm_calls", 350))
MAX_STEPS = int(cfg.get("max_steps", 4000))
MAX_RETRIES = int(cfg.get("max_retries", 2))
ALLOW_QUEUE = bool(cfg.get("allow_turn_queue", True))
AUTO_GOLD = bool(cfg.get("auto_gold", True))
MAX_TURNS_PER_AGENT = int(cfg.get("max_turns_per_agent", 12))
OUT_DIR = Path(cfg.get("out_dir", str(ROOT / "runs/llm-eval-pilot/antigravity-smoke"))).resolve()

OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / "episodes").mkdir(exist_ok=True)
(OUT_DIR / "traces").mkdir(exist_ok=True)

dotnet_path = resolve_default_dotnet(ROOT)
host_dll = resolve_default_host(ROOT)

phase(f"STS2 A10 {CHARACTER} ({SEED})")
log(f"Booting strict-NoSL v0.114.0 host | seed={SEED} | type={TYPE_NAME} | model={MODEL_TIER} | max_llm_calls={MAX_LLM_CALLS}")

t_start = time.monotonic()
stats = {
    "panel_index": PANEL_INDEX,
    "seed": SEED,
    "is_formal_panel": IS_FORMAL,
    "character": CHARACTER,
    "ascension": 10,
    "provider": f"antigravity_workflow:{TYPE_NAME}:{MODEL_TIER}",
    "allow_turn_queue": ALLOW_QUEUE,
    "result": "error",
    "act": 0,
    "floor": 0,
    "wire_steps": 0,
    "llm_calls": 0,
    "agent_sessions": 0,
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

trace_path = OUT_DIR / "traces" / f"{PANEL_INDEX:04d}.jsonl"
progress_path = OUT_DIR / "progress.jsonl"
run_notes = ""
pending_queue = []
queue_slot_map = []
queue_slot_fps = []
prev_combat_sig = None
last_played_action = ""
last_played_hand_pos = None

active_agent = None
active_agent_key = None
active_agent_turns = 0


def get_session_agent(obs_dict):
    """Keep a bounded agent per combat encounter or per 12 macro decisions to prevent context rot."""
    global active_agent, active_agent_key, active_agent_turns
    dec = str(obs_dict.get("decision", ""))
    ctx = obs_dict.get("context") or {}
    floor = ctx.get("total_floor", ctx.get("floor", obs_dict.get("floor", 0)))
    if dec == "combat_play":
        key = f"combat_F{floor}_{obs_dict.get('encounter_id', '')}"
    else:
        key = f"macro_A{ctx.get('act', obs_dict.get('act', 0))}"

    if active_agent is None or active_agent_key != key or active_agent_turns >= MAX_TURNS_PER_AGENT:
        if active_agent is not None:
            del active_agent
        stats["agent_sessions"] += 1
        role = f"STS2 {key} #{stats['agent_sessions']}"
        active_agent = agent(
            "You are playing Slay the Spire 2 A10 (Ironclad) strictly from visible observations. "
            "CRITICAL: NEVER call read_file, run_command, search_web, or any other tool except `finish`. "
            "Keep your internal reasoning concise and math-focused, use `combat_queue` (1-6 deterministic steps using CURRENT hand indices) whenever safe in combat_play, and immediately call `finish` with the JSON decision.",
            role=role,
            type_name=TYPE_NAME,
            model=MODEL_TIER,
        )
        active_agent_key = key
        active_agent_turns = 0
    active_agent_turns += 1
    return active_agent


with trace_path.open("w", encoding="utf-8") as trace_fp, progress_path.open("w", encoding="utf-8") as prog_fp:
    try:
        with RefereeHostSession(
            dotnet_path=dotnet_path,
            host_dll=host_dll,
            character=CHARACTER,
            ascension=10,
            private_seed=SEED,
        ) as host:
            obs = host.start_run()
            while not host.is_done(obs):
                if stats["wire_steps"] >= MAX_STEPS:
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

                chosen_cmd = None
                source = "llm"
                reason_txt = ""

                # 1) Shift-safe combat queue continuation
                if pending_queue:
                    if prev_combat_sig is not None:
                        ok, reason = can_continue_combat_queue(prev_combat_sig, obs, last_played_action)
                        if not ok:
                            stats["queue_interrupts"][reason] += 1
                            pending_queue.clear()
                            queue_slot_map.clear()
                            queue_slot_fps.clear()
                        elif last_played_action == "play_card":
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

                # 2) Lossless forced single-action or pure-gold reward
                if chosen_cmd is None:
                    trivial = auto_trivial_action(obs, indexed, auto_gold=AUTO_GOLD)
                    if trivial is not None:
                        chosen_cmd = (trivial[0], trivial[1])
                        source = trivial[2]
                        stats["auto_trivial_steps"] += 1

                # 3) Query native Antigravity agent
                if chosen_cmd is None:
                    if stats["llm_calls"] >= MAX_LLM_CALLS:
                        stats["result"] = "call_limit_reached"
                        stats["error"] = f"reached_max_llm_calls:{MAX_LLM_CALLS}"
                        break

                    prompt = render_observation(
                        obs,
                        indexed,
                        run_notes=run_notes,
                        allow_turn_queue=ALLOW_QUEUE,
                    )
                    err_hint = ""
                    for attempt in range(MAX_RETRIES + 1):
                        call_prompt = prompt if not err_hint else f"{prompt}\n\nPREVIOUS CHOICE WAS INVALID ({err_hint}). Pick a valid legal choice_id now."
                        ag = get_session_agent(obs)
                        t_llm = time.monotonic()
                        try:
                            parsed = await ag(call_prompt, schema=DECISION_SCHEMA)
                        except Exception as exc:
                            parsed = None
                            err_hint = f"agent_error:{exc}"
                        dt = time.monotonic() - t_llm
                        stats["llm_calls"] += 1
                        stats["llm_seconds"] += dt

                        if parsed is None:
                            stats["invalid_retries"] += 1
                            continue
                        cmd_out, q_tail, new_notes, val_err = resolve_llm_choice(obs, indexed, parsed)
                        if cmd_out is not None:
                            chosen_cmd = cmd_out
                            reason_txt = str(parsed.get("reason") or "")[:120]
                            if ALLOW_QUEUE and q_tail:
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

                rec_line = {
                    "seq": host.seq,
                    "act": stats["act"],
                    "floor": stats["floor"],
                    "hp": player.get("hp"),
                    "max_hp": player.get("max_hp"),
                    "decision": obs.get("decision"),
                    "legal_count": len(indexed),
                    "source": source,
                    "action": action_name,
                    "args": action_args,
                    "reason": reason_txt,
                }
                trace_fp.write(json.dumps(rec_line, ensure_ascii=False) + "\n")
                trace_fp.flush()

                if source == "llm" and (stats["llm_calls"] <= 5 or stats["llm_calls"] % 10 == 0):
                    avg_dt = stats["llm_seconds"] / max(1, stats["llm_calls"])
                    msg = (
                        f"call #{stats['llm_calls']} | A{stats['act']} F{stats['floor']:02d} "
                        f"HP {player.get('hp','?')}/{player.get('max_hp','?')} | {obs.get('decision')} -> "
                        f"{action_name} {action_args} | avg={avg_dt:.2f}s/call | wire={stats['wire_steps']} q={stats['queue_executed_steps']} | {reason_txt}"
                    )
                    log(msg)
                    prog_fp.write(json.dumps({"call": stats["llm_calls"], "avg_s": round(avg_dt, 2), **rec_line}, ensure_ascii=False) + "\n")
                    prog_fp.flush()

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
        if active_agent is not None:
            del active_agent
        stats["queue_interrupts"] = dict(stats["queue_interrupts"])
        stats["llm_seconds"] = round(stats["llm_seconds"], 3)
        stats["total_seconds"] = round(time.monotonic() - t_start, 3)

ep_file = OUT_DIR / "episodes" / f"{PANEL_INDEX:04d}.json"
ep_file.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
with (OUT_DIR / "episodes.jsonl").open("w", encoding="utf-8") as fp:
    fp.write(json.dumps(stats, ensure_ascii=False) + "\n")

avg_call_s = stats["llm_seconds"] / max(1, stats["llm_calls"])
compression = (1.0 - stats["llm_calls"] / max(1, stats["wire_steps"])) * 100.0 if stats["wire_steps"] else 0.0
summary = (
    f"DONE seed={SEED} | result={stats['result']} | Act {stats['act']} F{stats['floor']} | "
    f"wire={stats['wire_steps']} llm={stats['llm_calls']} queue={stats['queue_executed_steps']} auto={stats['auto_trivial_steps']} "
    f"(compression={compression:.1f}%) | avg={avg_call_s:.2f}s/call | total={stats['total_seconds']:.1f}s | err={stats['error']}"
)
log(summary)
print(summary)
