#!/usr/bin/env python3
"""Standalone loader, integrity validator, and combat fine-tuning extractor for SpireTrace recordings.

Zero third-party dependencies for reading, auditing, and summarizing `.jsonl.gz` / `.jsonl.tmp` files.
Optionally decodes `obs_frame_b64` binary SpireNet v2.2 public observation frames when `spire/structured_obs.py`
is available on PYTHONPATH.

Example usage:
    python load_spiretrace.py inspect path/to/run.jsonl.gz
    python load_spiretrace.py export-combat path/to/runs_dir --out combat_samples.jsonl --nosl-only --character IRONCLAD
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple


def iter_records(path: Path) -> Iterator[Dict[str, Any]]:
    """Yield JSON records from a `.jsonl.gz`, `.jsonl`, or `.jsonl.tmp` SpireTrace file."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                yield json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc


def load_run(path: Path) -> Dict[str, Any]:
    """Load one SpireTrace file and join every combat decision with its combat_end outcome."""
    run_start: Optional[Dict[str, Any]] = None
    run_end: Optional[Dict[str, Any]] = None
    combats: Dict[int, Dict[str, Any]] = {}
    decisions: List[Dict[str, Any]] = []
    queued_busy: List[Dict[str, Any]] = []

    for rec in iter_records(path):
        rtype = rec.get("type")
        if rtype == "run_start":
            run_start = rec
        elif rtype == "run_end":
            run_end = rec
        elif rtype == "combat_start":
            cid = int(rec.get("combat_id", 0))
            combats[cid] = {"start": rec, "end": None}
        elif rtype == "combat_end":
            cid = int(rec.get("combat_id", 0))
            combats.setdefault(cid, {"start": None, "end": None})["end"] = rec
        elif rtype == "decision":
            decisions.append(rec)
        elif rtype == "queued_during_busy":
            queued_busy.append(rec)

    # Attach combat_outcome summary onto each in-combat decision for direct imitation/RL weighting.
    for d in decisions:
        if d.get("in_combat"):
            cid = int(d.get("combat_id", 0))
            end = combats.get(cid, {}).get("end")
            if end is not None:
                d["combat_outcome"] = {
                    "outcome": end.get("outcome"),
                    "survived": end.get("survived"),
                    "hp_before": end.get("hp_before"),
                    "hp_after": end.get("hp_after"),
                    "hp_delta": end.get("hp_delta"),
                    "potions_net_delta": end.get("potions_net_delta"),
                    "turns_taken": end.get("turns_taken"),
                    "reloads_during_combat": end.get("reloads_during_combat"),
                }

    return {
        "path": str(path),
        "run_start": run_start,
        "run_end": run_end,
        "combats": combats,
        "decisions": decisions,
        "queued_during_busy": queued_busy,
    }


def validate_run(run: Dict[str, Any]) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Audit a loaded SpireTrace run for schema integrity, action matching, and strict NoSL purity."""
    issues: List[str] = []
    start = run["run_start"]
    end = run["run_end"]
    decisions = run["decisions"]

    if start is None:
        issues.append("missing run_start header")
    elif start.get("schema") != "spiretrace.v1":
        issues.append(f"unexpected schema: {start.get('schema')}")

    total = len(decisions)
    combat_total = 0
    combat_matched = 0
    combat_binary_ok = 0
    macro_total = 0
    macro_matched = 0
    max_reloads = int(start.get("num_reloads_at_start", 0)) if start else 0
    if end and end.get("total_reloads") is not None:
        max_reloads = max(max_reloads, int(end.get("total_reloads", 0)))
    for cobj in run["combats"].values():
        ce = cobj.get("end")
        if ce and ce.get("reloads_during_combat") is not None:
            max_reloads = max(max_reloads, int(ce.get("reloads_during_combat", 0)))
        if ce and str(ce.get("outcome", "")).upper() in ("WIN", "VICTORY") and ce.get("survived") is False:
            issues.append(f"combat {ce.get('combat_id')}: victory combat marked survived=False")

    draw_order_violations = 0
    out_of_range_choices = 0
    legal_len_mismatches = 0

    for d in decisions:
        n_legal = int(d.get("n_legal", 0))
        chosen = int(d.get("chosen_index", -1))
        reloads = int(d.get("num_reloads", 0))
        if reloads > max_reloads:
            max_reloads = reloads
        if chosen >= n_legal or chosen < -1:
            out_of_range_choices += 1
        legal_actions = d.get("legal_actions")
        if isinstance(legal_actions, list) and len(legal_actions) != n_legal:
            legal_len_mismatches += 1

        if d.get("in_combat"):
            combat_total += 1
            if 0 <= chosen < n_legal:
                combat_matched += 1
            b64 = d.get("obs_frame_b64")
            if isinstance(b64, str) and len(b64) > 0:
                raw = base64.b64decode(b64)
                if len(raw) == int(d.get("obs_frame_bytes", len(raw))) and len(raw) >= 64:
                    combat_binary_ok += 1
                else:
                    issues.append(f"step {d.get('step')}: obs_frame_b64 length mismatch")

            snap = d.get("combat_snapshot") or {}
            dp = snap.get("draw_pile_public") or []
            keys = [(c.get("id", ""), int(c.get("upg", 0)), c.get("enchant", "")) for c in dp]
            if keys != sorted(keys):
                draw_order_violations += 1
        else:
            macro_total += 1
            if 0 <= chosen < n_legal:
                macro_matched += 1

    if out_of_range_choices > 0:
        issues.append(f"{out_of_range_choices} decisions have chosen_index out of range [-1, n_legal)")
    if legal_len_mismatches > 0:
        issues.append(f"{legal_len_mismatches} decisions have len(legal_actions) != n_legal")
    if draw_order_violations > 0:
        issues.append(f"{draw_order_violations} combat snapshots have non-canonical draw_pile_public order")

    gameplay_mods = []
    if start:
        for m in start.get("loaded_mods") or []:
            if m.get("affects_gameplay"):
                gameplay_mods.append(m.get("id", "?"))

    game_mode = str(start.get("game_mode", "Standard")) if start else "UNKNOWN"
    is_custom_game = bool(start.get("is_custom_game", False)) if start else False
    is_standard_mode = (game_mode.lower() == "standard") and (not is_custom_game)
    outcome = end.get("outcome") if end else "PARTIAL"
    started_at_act = int(start.get("started_at_act", 1)) if start else 1
    started_at_floor = int(start.get("started_at_floor", 0)) if start else 0
    is_complete_run = (
        outcome in ("WIN", "LOSS", "ABANDON")
        and started_at_act == 1
        and started_at_floor <= 1
    )
    is_strict_nosl = (max_reloads == 0) and (len(gameplay_mods) == 0) and is_standard_mode

    summary = {
        "recorder_version": start.get("recorder_version") if start else None,
        "character": start.get("character") if start else "UNKNOWN",
        "ascension": start.get("ascension") if start else None,
        "game_version": start.get("game_version") if start else None,
        "game_mode": game_mode,
        "is_custom_game": is_custom_game,
        "seed": start.get("seed") if start else None,
        "run_start_time": start.get("run_start_time") if start else None,
        "started_at_act": started_at_act,
        "started_at_floor": started_at_floor,
        "outcome": outcome,
        "floor_reached": end.get("floor_reached") if end else (decisions[-1].get("floor") if decisions else 0),
        "max_reloads": max_reloads,
        "is_standard_mode": is_standard_mode,
        "is_complete_run": is_complete_run,
        "is_strict_nosl": is_strict_nosl,
        "is_complete_strict_nosl": is_strict_nosl and is_complete_run,
        "gameplay_mods": gameplay_mods,
        "total_decisions": total,
        "combat_decisions": combat_total,
        "combat_matched": combat_matched,
        "combat_match_rate": (combat_matched / combat_total) if combat_total else 1.0,
        "combat_binary_ok": combat_binary_ok,
        "macro_decisions": macro_total,
        "macro_matched": macro_matched,
        "queued_during_busy": len(run["queued_during_busy"]),
        "combats_completed": sum(1 for c in run["combats"].values() if c["end"] is not None),
    }
    return len(issues) == 0, issues, summary


def find_reloaded_run_keys(validated_runs: List[Tuple[Path, Dict[str, Any], bool, List[str], Dict[str, Any]]]) -> set[Tuple[str, Any]]:
    """Detect runs that were reloaded (SL'd) across split trace files in the same batch.

    A player who quits mid-run (creating an `EXIT_r0` file) and then continues (creating `r1+`)
    leaves an `r0` prefix file whose standalone `max_reloads == 0`. Keying by `(seed, run_start_time)`
    (falling back to `(seed, None)` for v1.0.0 traces without `run_start_time`) catches and taints
    all prefix segments of any reloaded run in the batch.
    """
    by_seed_all: Dict[str, List[Dict[str, Any]]] = {}
    tainted: set[Tuple[str, Any]] = set()
    for _, _, _, _, sm in validated_runs:
        seed = sm.get("seed")
        if not seed:
            continue
        by_seed_all.setdefault(seed, []).append(sm)
        if int(sm.get("max_reloads", 0)) > 0:
            tainted.add((seed, sm.get("run_start_time")))
            tainted.add((seed, None))
    for seed, summaries in by_seed_all.items():
        if len(summaries) <= 1:
            continue
        # If multiple segments share the same (seed, run_start_time) with any incomplete/EXIT or mid-floor start, taint it.
        by_start: Dict[Any, List[Dict[str, Any]]] = {}
        for sm in summaries:
            by_start.setdefault(sm.get("run_start_time"), []).append(sm)
        for rst, group in by_start.items():
            if len(group) > 1 and any(
                int(g.get("max_reloads", 0)) > 0
                or int(g.get("started_at_floor", 0)) > 1
                or g.get("outcome") in ("EXIT", "PARTIAL", "interrupted")
                for g in group
            ):
                tainted.add((seed, rst))
    return tainted


def is_tainted_by_batch(summary: Dict[str, Any], tainted_keys: set[Tuple[str, Any]]) -> bool:
    seed = summary.get("seed")
    if not seed:
        return False
    rst = summary.get("run_start_time")
    return (seed, rst) in tainted_keys or (rst is None and (seed, None) in tainted_keys)


def iter_combat_training_samples(
    paths: List[Path],
    character: Optional[str] = None,
    nosl_only: bool = True,
    require_binary: bool = True,
    require_n_legal_gt_1: bool = True,
    complete_only: bool = False,
) -> Iterator[Dict[str, Any]]:
    """Yield clean `(obs_frame_b64, chosen_index, n_legal, combat_outcome, ...)` combat fine-tuning samples."""
    loaded: List[Tuple[Path, Dict[str, Any], bool, List[str], Dict[str, Any]]] = []
    for path in paths:
        run = load_run(path)
        ok, issues, summary = validate_run(run)
        loaded.append((path, run, ok, issues, summary))
    tainted_keys = find_reloaded_run_keys(loaded) if nosl_only else set()

    for path, run, ok, _, summary in loaded:
        if not ok:
            continue
        if nosl_only and (not summary["is_strict_nosl"] or is_tainted_by_batch(summary, tainted_keys)):
            continue
        if complete_only and not summary["is_complete_run"]:
            continue
        if character and summary["character"].upper() != character.upper():
            continue

        start = run["run_start"] or {}
        end = run["run_end"] or {}
        for d in run["decisions"]:
            if not d.get("in_combat"):
                continue
            chosen = int(d.get("chosen_index", -1))
            n_legal = int(d.get("n_legal", 0))
            if chosen < 0 or chosen >= n_legal:
                continue
            if require_n_legal_gt_1 and n_legal <= 1:
                continue
            if require_binary and not d.get("obs_frame_b64"):
                continue
            yield {
                "source_file": path.name,
                "run_id": d.get("run_id"),
                "seed": start.get("seed"),
                "game_version": start.get("game_version"),
                "character": start.get("character"),
                "ascension": start.get("ascension"),
                "encoder_reset_flags": start.get("encoder_reset_flags"),
                "run_outcome": end.get("outcome", "PARTIAL"),
                "step": d.get("step"),
                "combat_id": d.get("combat_id"),
                "kind": d.get("kind"),
                "act": d.get("act"),
                "floor": d.get("floor"),
                "encounter_id": d.get("encounter_id"),
                "combat_round": d.get("combat_round"),
                "think_ms": d.get("think_ms"),
                "n_legal": n_legal,
                "prev_action": d.get("prev_action"),
                "chosen_index": chosen,
                "chosen_verb": d.get("chosen_verb"),
                "chosen_label": d.get("chosen_label"),
                "obs_frame_b64": d.get("obs_frame_b64"),
                "obs_frame_bytes": d.get("obs_frame_bytes"),
                "combat_outcome": d.get("combat_outcome"),
                "combat_snapshot": d.get("combat_snapshot"),
                "legal_actions": d.get("legal_actions"),
            }


def collect_trace_files(target: Path) -> List[Path]:
    if target.is_file():
        return [target]
    files = sorted(
        list(target.glob("*.jsonl.gz"))
        + list(target.glob("*.jsonl"))
        + list(target.glob("*.jsonl.tmp"))
    )
    return files


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect and export SpireTrace offline combat recordings.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Validate and summarize trace file(s)")
    p_ins.add_argument("target", type=Path, help="Path to a .jsonl.gz file or runs directory")

    p_exp = sub.add_parser("export-combat", help="Export filtered combat imitation samples to JSONL")
    p_exp.add_argument("target", type=Path, help="Path to a .jsonl.gz file or runs directory")
    p_exp.add_argument("--out", type=Path, required=True, help="Output .jsonl path")
    p_exp.add_argument("--character", type=str, default=None, help="Filter character (e.g. IRONCLAD)")
    p_exp.add_argument("--allow-sl", action="store_true", help="Include runs with reloads > 0 or gameplay mods")
    p_exp.add_argument("--complete-only", action="store_true", help="Only export completed runs (started Act 1 F0/1, ended WIN/LOSS/ABANDON)")
    p_exp.add_argument("--include-forced", action="store_true", help="Include n_legal == 1 forced decisions")

    args = parser.parse_args(argv)
    files = collect_trace_files(args.target)
    if not files:
        print(f"No SpireTrace files found at: {args.target}", file=sys.stderr)
        return 1

    if args.cmd == "inspect":
        any_fail = False
        loaded = []
        for fp in files:
            run = load_run(fp)
            ok, issues, summary = validate_run(run)
            loaded.append((fp, run, ok, issues, summary))
        tainted_keys = find_reloaded_run_keys(loaded)
        for fp, _, ok, issues, summary in loaded:
            summary["seed_reloaded_in_batch"] = is_tainted_by_batch(summary, tainted_keys)
            if summary["seed_reloaded_in_batch"]:
                summary["is_strict_nosl_in_batch"] = False
            else:
                summary["is_strict_nosl_in_batch"] = summary["is_strict_nosl"]
            status = "PASS" if ok else "FAIL"
            if not ok:
                any_fail = True
            print(f"[{status}] {fp.name}")
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            if issues:
                for iss in issues:
                    print(f"  ISSUE: {iss}")
        return 1 if any_fail else 0

    if args.cmd == "export-combat":
        count = 0
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as out_f:
            for sample in iter_combat_training_samples(
                files,
                character=args.character,
                nosl_only=not args.allow_sl,
                require_binary=True,
                require_n_legal_gt_1=not args.include_forced,
                complete_only=args.complete_only,
            ):
                out_f.write(json.dumps(sample, ensure_ascii=False) + "\n")
                count += 1
        print(f"Exported {count} combat imitation samples -> {args.out}")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
