#!/usr/bin/env python3
"""Unit & integration tests for SpireTrace trace schema, NoSL guards, and SpireNet binary frame decoding."""

from __future__ import annotations

import base64
import gzip
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "tools"))
import load_spiretrace as loader  # noqa: E402


def load_real_steam_combat_frame_b64() -> tuple[str, int, int]:
    """Pull one real Steam v0.114.0 combat binary frame from spirelens test fixtures if available."""
    fixture = REPO / "spirelens" / "tests" / "phase2_sample_frames.json.gz"
    if fixture.exists():
        with gzip.open(fixture, "rt", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("COMBAT"), dict):
            item = data["COMBAT"]
            b64 = item.get("raw_b64") or item.get("frame_b64") or item.get("b64")
            if b64:
                raw = base64.b64decode(b64)
                return b64, len(raw), int(item.get("n_legal", 3))
    # Fallback minimal valid-length synthetic payload
    raw = b"\x00" * 128
    return base64.b64encode(raw).decode("ascii"), len(raw), 3


def write_gz_jsonl(path: Path, records: list[dict]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def test_clean_nosl_run_and_export() -> None:
    frame_b64, frame_len, n_legal = load_real_steam_combat_frame_b64()
    if n_legal < 2:
        n_legal = 2

    records = [
        {
            "type": "run_start",
            "schema": "spiretrace.v1",
            "recorder_version": "1.0.1",
            "game_version": "v0.114.0",
            "game_mode": "Standard",
            "is_custom_game": False,
            "character": "IRONCLAD",
            "ascension": 10,
            "seed": "TESTSEED01",
            "run_start_time": 1765000000,
            "started_at_act": 1,
            "started_at_floor": 0,
            "num_reloads_at_start": 0,
            "encoder_reset_flags": 134216475,
            "loaded_mods": [
                {"id": "SpireTrace", "version": "1.0.0", "source": "SteamWorkshop", "affects_gameplay": False}
            ],
        },
        {
            "type": "combat_start",
            "combat_id": 1,
            "act": 1,
            "floor": 1,
            "room_type": "Monster",
            "encounter_id": "JAW_WORM",
            "monster_ids": ["JAW_WORM"],
            "hp_before": 80,
            "max_hp_before": 80,
            "potions_before": [],
            "num_reloads": 0,
        },
        {
            "type": "decision",
            "run_id": "r1",
            "step": 1,
            "combat_id": 1,
            "in_combat": True,
            "kind": "Combat",
            "act": 1,
            "floor": 1,
            "room_type": "Monster",
            "encounter_id": "JAW_WORM",
            "combat_round": 1,
            "num_reloads": 0,
            "think_ms": 1420,
            "n_legal": n_legal,
            "prev_action": -1,
            "chosen_index": 0,
            "chosen_verb": "PlayCard",
            "chosen_label": "痛击 -> 颚虫",
            "match_source": "input_live",
            "obs_frame_bytes": frame_len,
            "obs_frame_b64": frame_b64,
            "legal_actions": [{"index": i, "verb": "PlayCard"} for i in range(n_legal)],
            "combat_snapshot": {
                "draw_pile_public": [
                    {"id": "BASH", "upg": 0},
                    {"id": "DEFEND_IRONCLAD", "upg": 0},
                    {"id": "STRIKE_IRONCLAD", "upg": 0},
                ]
            },
        },
        {
            "type": "combat_end",
            "combat_id": 1,
            "outcome": "victory",
            "survived": True,
            "turns_taken": 3,
            "hp_before": 80,
            "hp_after": 74,
            "hp_delta": -6,
            "potions_net_delta": 0,
            "reloads_during_combat": 0,
            "combat_steps": 1,
            "combat_matched": 1,
        },
        {
            "type": "run_end",
            "outcome": "WIN",
            "act_reached": 3,
            "floor_reached": 51,
            "total_reloads": 0,
            "total_steps": 1,
            "combat_steps": 1,
            "matched_steps": 1,
            "unmatched_steps": 0,
        },
    ]

    with tempfile.TemporaryDirectory() as td:
        gz_path = Path(td) / "clean_run.jsonl.gz"
        write_gz_jsonl(gz_path, records)

        run = loader.load_run(gz_path)
        ok, issues, summary = loader.validate_run(run)
        assert ok, f"Expected clean run to pass, got issues={issues}"
        assert summary["is_strict_nosl"] is True
        assert summary["combat_match_rate"] == 1.0
        assert summary["combat_binary_ok"] == 1

        # Verify combat_outcome was joined onto the combat decision
        d0 = run["decisions"][0]
        assert d0["combat_outcome"]["hp_delta"] == -6
        assert d0["combat_outcome"]["survived"] is True

        samples = list(loader.iter_combat_training_samples([gz_path], character="IRONCLAD", nosl_only=True))
        assert len(samples) == 1
        assert samples[0]["chosen_index"] == 0
        assert samples[0]["combat_outcome"]["hp_delta"] == -6

        # Verify real binary SpireHost frame decodes cleanly via spire.proto.parse_frame
        spire_server = REPO / "spirelens" / "server"
        if (spire_server / "spire" / "proto.py").exists() and frame_len > 128:
            sys.path.insert(0, str(spire_server))
            from spire.proto import parse_frame  # type: ignore

            raw_bytes = base64.b64decode(samples[0]["obs_frame_b64"])
            decoded = parse_frame(raw_bytes)
            assert decoded is not None and decoded.n_actions >= 1
            print(f"[PASS] Real Steam v0.114.0 binary frame decoded via spire.proto.parse_frame ({frame_len} B, n_actions={decoded.n_actions})")


def test_negative_guards() -> None:
    # 1) Non-canonical draw_pile_public order must be flagged as a leak violation
    bad_order = [
        {"type": "run_start", "schema": "spiretrace.v1", "character": "IRONCLAD", "num_reloads_at_start": 0, "loaded_mods": []},
        {
            "type": "decision",
            "step": 1,
            "in_combat": True,
            "n_legal": 2,
            "chosen_index": 0,
            "num_reloads": 0,
            "combat_snapshot": {
                "draw_pile_public": [
                    {"id": "STRIKE_IRONCLAD", "upg": 0},
                    {"id": "BASH", "upg": 0},
                ]
            },
        },
    ]
    # 2) Reloaded run must be flagged as is_strict_nosl=False and excluded by nosl_only=True
    sl_run = [
        {"type": "run_start", "schema": "spiretrace.v1", "character": "IRONCLAD", "num_reloads_at_start": 1, "loaded_mods": []},
        {
            "type": "decision",
            "step": 1,
            "in_combat": True,
            "n_legal": 2,
            "chosen_index": 0,
            "num_reloads": 1,
            "obs_frame_bytes": 128,
            "obs_frame_b64": base64.b64encode(b"\x00" * 128).decode("ascii"),
            "combat_snapshot": {"draw_pile_public": [{"id": "BASH", "upg": 0}]},
        },
    ]

    # 3) Custom game mode must NOT be marked strict NoSL
    custom_run = [
        {
            "type": "run_start",
            "schema": "spiretrace.v1",
            "character": "IRONCLAD",
            "game_mode": "Custom",
            "is_custom_game": True,
            "seed": "CUSTOM01",
            "run_start_time": 1765000100,
            "num_reloads_at_start": 0,
            "loaded_mods": [],
        },
        {
            "type": "decision",
            "step": 1,
            "in_combat": True,
            "n_legal": 2,
            "chosen_index": 0,
            "num_reloads": 0,
            "obs_frame_bytes": 128,
            "obs_frame_b64": base64.b64encode(b"\x00" * 128).decode("ascii"),
            "legal_actions": [{"index": 0}, {"index": 1}],
            "combat_snapshot": {"draw_pile_public": [{"id": "BASH", "upg": 0}]},
        },
    ]
    # 4) Split-file SL taint: prefix EXIT_r0 + continuation r1 sharing same (seed, run_start_time)
    prefix_r0 = [
        {
            "type": "run_start",
            "schema": "spiretrace.v1",
            "character": "IRONCLAD",
            "game_mode": "Standard",
            "is_custom_game": False,
            "seed": "SLSEED99",
            "run_start_time": 1765000200,
            "started_at_act": 1,
            "started_at_floor": 0,
            "num_reloads_at_start": 0,
            "loaded_mods": [],
        },
        {
            "type": "decision",
            "step": 1,
            "in_combat": True,
            "combat_id": 1,
            "n_legal": 2,
            "chosen_index": 0,
            "num_reloads": 0,
            "obs_frame_bytes": 128,
            "obs_frame_b64": base64.b64encode(b"\x00" * 128).decode("ascii"),
            "legal_actions": [{"index": 0}, {"index": 1}],
            "combat_snapshot": {"draw_pile_public": [{"id": "BASH", "upg": 0}]},
        },
        {
            "type": "combat_end",
            "combat_id": 1,
            "outcome": "interrupted",
            "survived": None,
            "hp_before": 80,
            "hp_after": None,
            "hp_delta": None,
            "potions_before": ["FIRE_POTION"],
            "potions_after": None,
            "potions_net_delta": None,
            "reloads_during_combat": 0,
        },
        {"type": "run_end", "outcome": "EXIT", "floor_reached": 4, "total_reloads": 0},
    ]
    cont_r1 = [
        {
            "type": "run_start",
            "schema": "spiretrace.v1",
            "character": "IRONCLAD",
            "game_mode": "Standard",
            "is_custom_game": False,
            "seed": "SLSEED99",
            "run_start_time": 1765000200,
            "started_at_act": 1,
            "started_at_floor": 4,
            "num_reloads_at_start": 1,
            "loaded_mods": [],
        },
        {"type": "run_end", "outcome": "WIN", "floor_reached": 51, "total_reloads": 1},
    ]
    # 5) Regression guard: victory combat marked survived=False must fail validation
    bad_boss_combat = [
        {"type": "run_start", "schema": "spiretrace.v1", "character": "IRONCLAD", "num_reloads_at_start": 0, "loaded_mods": []},
        {"type": "combat_end", "combat_id": 1, "outcome": "WIN", "survived": False, "reloads_during_combat": 0},
    ]

    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "bad_order.jsonl.gz"
        p2 = Path(td) / "sl_run.jsonl.gz"
        p3 = Path(td) / "custom_run.jsonl.gz"
        p4 = Path(td) / "prefix_r0.jsonl.gz"
        p5 = Path(td) / "cont_r1.jsonl.gz"
        p6 = Path(td) / "bad_boss.jsonl.gz"
        write_gz_jsonl(p1, bad_order)
        write_gz_jsonl(p2, sl_run)
        write_gz_jsonl(p3, custom_run)
        write_gz_jsonl(p4, prefix_r0)
        write_gz_jsonl(p5, cont_r1)
        write_gz_jsonl(p6, bad_boss_combat)

        ok1, issues1, _ = loader.validate_run(loader.load_run(p1))
        assert not ok1 and any("non-canonical draw_pile_public" in i for i in issues1)

        ok2, _, sum2 = loader.validate_run(loader.load_run(p2))
        assert ok2 and sum2["is_strict_nosl"] is False
        assert list(loader.iter_combat_training_samples([p2], nosl_only=True)) == []
        assert len(list(loader.iter_combat_training_samples([p2], nosl_only=False))) == 1

        ok3, _, sum3 = loader.validate_run(loader.load_run(p3))
        assert ok3 and sum3["is_standard_mode"] is False and sum3["is_strict_nosl"] is False
        assert list(loader.iter_combat_training_samples([p3], nosl_only=True)) == []

        # Batch SL taint must reject prefix_r0 even though its standalone max_reloads == 0
        assert list(loader.iter_combat_training_samples([p4, p5], nosl_only=True)) == []
        assert len(list(loader.iter_combat_training_samples([p4, p5], nosl_only=False))) == 1
        # Standalone prefix_r0 is also rejected by complete_only=True
        assert list(loader.iter_combat_training_samples([p4], nosl_only=True, complete_only=True)) == []

        ok6, issues6, _ = loader.validate_run(loader.load_run(p6))
        assert not ok6 and any("survived=False" in i for i in issues6)

    print("[PASS] Negative guards (draw-order leak, SL reload, custom mode, split-file SL taint, victory-survived) passed.")


def main() -> int:
    test_clean_nosl_run_and_export()
    test_negative_guards()
    print("ALL_LOADER_TESTS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
