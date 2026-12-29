#!/usr/bin/env python3
"""Standalone Dual-Slot TCP Server for SpireLens (127.0.0.1:47820).

Two completely decoupled mounting slots:
  - Slot 1 (OPTIONAL, hot-swappable): Any SpireNet main decision policy (v2.2 / future v2.3 /
    Mainline A fine-tuned weights) OR empty = Pure-Coach Mode!
  - Slot 2 (INDEPENDENT): From-scratch RadarNet v2.3 + dual-mode ArrivalHPHead v2.3 weight(s) predicting 36-encounter risk,
    7-head quantiles/expected remaining HP, ΔRadar counterfactuals, and character Wishlist without touching Slot 1's hidden layers.
  - Layer 0 (ZERO WEIGHT): Exact hypergeometric draw math, Option-A combat dominance alerts,
    and black-box minimal legal perturbation attribution on Slot 1.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import socket
import select
import socketserver
import sys
import threading
from weakref import WeakKeyDictionary
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

SERVER_DIR = Path(__file__).resolve().parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from advisor_explain import (
    build_policy_audit,
    canonical_frame_fingerprint,
    collect_rule_reasons,
    compute_action_gaps,
    extract_action_identities,
    room_key_of,
)
from attribution import run_minimal_perturbation_attribution, shop_price_thresholds
from ablation_engine import build_attribution_from_ablation, run_combat_ablation, run_screen_ablation
from choice_explainer import build_choice_explanations
from run_recap import RunRecapTracker
from reward_comparison import build_advisor_choice_views, build_reward_comparison
from pick_history import accuracy_history
from decision_view import upgrade_targets, visible_combat
from wish_preview import build_wish_preview
from policy_flips import verify_reward_flips
from deck_radar_5d import (
    build_deck_radar_5d_payload,
    build_deck_radar_5d_preview,
    load_thresholds_table,
)
from exact_mechanics import check_combat_dominance, compare_deck_mechanics
from frame_extractor import (
    describe_actions_and_virtual_states,
    extract_combat_dominance_snapshot,
    extract_public_state,
    legal_event_options,
    resolve_analysis_state,
)
from protocol import WireError, decode_request, encode_response, read_message, write_message
from radar_engine import IndependentRadarEngine, normalize_lang, prediction_frame, state_key
from spire.proto import Frame, parse_frame
from spire.schema import G, Kind, OptionCol, OptionKind, PotionCol, Table
from spire.vocab import Vocab
from route_history import with_route_history
from whitebox_slot import WhiteboxSlot3Manager, capture_single_forward
from v2_analytics import (
    evaluate_delayed_events,
    evaluate_map_routes,
    evaluate_outs_synergy_and_5d,
    evaluate_potion_plans,
    evaluate_rest_reconciliation,
    evaluate_shop_and_relics,
)


class OptionalPolicySlot:
    """Thread-safe wrapper around Slot-1 SpireNet policy via AdvisorEngine.

    Supports EITHER:
      - A single explicit .pt checkpoint file (eagerly loaded; exact manual mode), OR
      - A models directory (e.g. SpireAdvisor's models_dir) with lazy per-character
        auto-discovery & automatic switching across all 6 characters.
    """

    def __init__(
        self,
        policy_source: str | Path,
        vocab_dir: str | Path,
        device: str = "auto",
        weights: str = "ema",
    ):
        import infer as spire_infer

        self._infer = spire_infer
        self.vocab_dir = Path(vocab_dir)
        self.device_spec = str(device or "auto")
        self.weights = weights
        self.source_path = Path(policy_source)
        self.models_dir: Path | None = None
        self.auto_switch: bool = False
        self.char_ckpts: dict[str, Path] = {}
        self.engine: Any = None
        self._explicit_ckpt: Path | None = None
        self._sha256_cache: dict[tuple[str, int, int], str] = {}
        self._wb_capture_cache: dict[tuple[str, int, int, str], dict[str, Any]] = {}

        if self.source_path.is_dir():
            self.models_dir = self.source_path.resolve()
            self.auto_switch = True
            self.char_ckpts = spire_infer.discover_character_ckpts(self.models_dir)
            if not self.char_ckpts:
                cands = spire_infer.candidate_ckpts(self.models_dir)
                if not cands:
                    raise FileNotFoundError(f"No SpireNet .pt checkpoints found in directory: {self.models_dir}")
                self._explicit_ckpt = cands[0].resolve()
        elif self.source_path.is_file():
            self._explicit_ckpt = self.source_path.resolve()
            self.engine = spire_infer.AdvisorEngine(
                self._explicit_ckpt,
                device=self.device_spec,
                weights=self.weights,
                rules_mode="free",
                vocab_dir=self.vocab_dir,
                ux_guard=True,
                allow_auto_switch=False,
            )
            ch = self.engine.model.effective_character
            if ch:
                self.char_ckpts[ch] = self._explicit_ckpt
        else:
            raise FileNotFoundError(f"Policy checkpoint/dir not found: {self.source_path}")

    @property
    def ckpt_path(self) -> str:
        return self.active_ckpt_str()

    def active_ckpt_str(self) -> str:
        if self.engine is not None:
            return str(self.engine.model.ckpt_path)
        if self._explicit_ckpt is not None:
            return str(self._explicit_ckpt)
        if self.models_dir is not None:
            return str(self.models_dir)
        return str(self.source_path)

    def active_device_str(self) -> str:
        if self.engine is not None:
            return str(self.engine.model.device)
        return self.device_spec

    def available_characters(self) -> list[str]:
        if self.engine is not None and self.engine.char_ckpts:
            return sorted(self.engine.char_ckpts.keys())
        return sorted(self.char_ckpts.keys())

    def _ensure_engine_for_char(self, char_name: str) -> Any | None:
        ch = (char_name or "").upper()
        if self.engine is not None:
            if self.auto_switch:
                self.engine.refresh_character_ckpts(force=False)
                self.char_ckpts = dict(self.engine.char_ckpts)
                if ch and ch not in self.engine.char_ckpts and self.engine.model.effective_character != ch:
                    return None
            return self.engine

        # Lazy first-time load from discovered directory: pick exact character checkpoint!
        target: Path | None = None
        if self.models_dir is not None:
            self.char_ckpts = self._infer.discover_character_ckpts(self.models_dir)
            if ch and ch in self.char_ckpts:
                target = self.char_ckpts[ch]
            elif not ch and self.char_ckpts:
                target = self.char_ckpts.get("IRONCLAD") or next(iter(self.char_ckpts.values()))
            elif self._explicit_ckpt is not None and self._explicit_ckpt.is_file():
                target = self._explicit_ckpt
            else:
                return None
        elif self._explicit_ckpt is not None:
            target = self._explicit_ckpt

        if target is None or not target.is_file():
            return None

        self.engine = self._infer.AdvisorEngine(
            target,
            device=self.device_spec,
            weights=self.weights,
            rules_mode="free",
            vocab_dir=self.vocab_dir,
            ux_guard=True,
            models_dir=self.models_dir,
            char_ckpts=self.char_ckpts if self.char_ckpts else None,
            allow_auto_switch=self.auto_switch,
        )
        print(
            f"[SpireLens] Slot-1 mounted {self.engine.model.ckpt_path.name} "
            f"(char={self.engine.model.effective_character}, device={self.engine.model.device}, "
            f"auto_chars={sorted(self.engine.char_ckpts.keys())})",
            flush=True,
        )
        return self.engine

    def ckpt_sha256(self, path: Path | None = None) -> str:
        target = path
        if target is None and self.engine is not None:
            target = self.engine.model.ckpt_path
        if target is None:
            target = self._explicit_ckpt
        if target is None or not target.is_file():
            return ""
        try:
            st = target.stat()
        except OSError:
            return ""
        key = (str(target.resolve()), int(st.st_mtime_ns), int(st.st_size))
        cached = self._sha256_cache.get(key)
        if cached is not None:
            return cached
        h = hashlib.sha256()
        with target.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        digest = h.hexdigest()
        if len(self._sha256_cache) >= 64:
            self._sha256_cache.pop(next(iter(self._sha256_cache)), None)
        self._sha256_cache[key] = digest
        return digest

    def reset_game(self, game_id: str) -> None:
        for k in [k for k in self._wb_capture_cache if k[0] == game_id]:
            self._wb_capture_cache.pop(k, None)
        if self.engine is not None:
            try:
                self.engine.reset_game(game_id)
            except Exception:
                pass

    @torch.inference_mode()
    def infer_single(
        self,
        game_id: str,
        frame_bytes: bytes,
        frame: Frame,
        char_name: str,
        req_id: int = 1,
        prev_action: int = -1,
        peek: bool = False,
    ) -> dict[str, Any] | None:
        eng = self._ensure_engine_for_char(char_name)
        if eng is None:
            return None

        if not frame.elided and frame_bytes:
            if self.auto_switch:
                with eng.lock:
                    try:
                        eng._maybe_auto_switch(frame)
                    except Exception:
                        pass
            with capture_single_forward(eng.model.net, n_actions=int(frame.n_actions)) as wb_cap:
                resp = eng.infer(
                    req_id=req_id,
                    game=game_id,
                    frame_bytes=frame_bytes,
                    prev_action=prev_action,
                    peek=peek,
                )
            if not resp.get("ok"):
                return {"ok": False, "error": str(resp.get("error", "policy_infer_failed"))}
            if self.auto_switch and resp.get("character_mismatch"):
                return {"ok": False, "error": "character_mismatch", "character": char_name}

            model_sha = self.ckpt_sha256(eng.model.ckpt_path)
            wb_key = (game_id, int(frame.episode_id), int(frame.step_id), model_sha)
            if wb_cap.get("captured"):
                if len(self._wb_capture_cache) >= 32:
                    self._wb_capture_cache.pop(next(iter(self._wb_capture_cache)), None)
                self._wb_capture_cache[wb_key] = dict(wb_cap)
            elif wb_key in self._wb_capture_cache:
                wb_cap = dict(self._wb_capture_cache[wb_key])

            n_act = int(frame.n_actions)
            logits_arr = np.full(n_act, -1e9, dtype=np.float32)
            raw_logits_arr = np.full(n_act, np.nan, dtype=np.float32)
            actions = resp.get("actions") or []
            for a in actions:
                ai = int(a["row"])
                if 0 <= ai < n_act:
                    raw_z = float(a["logit"])
                    raw_logits_arr[ai] = raw_z
                    logits_arr[ai] = -1e9 if a.get("banned") else raw_z
            top_row = int(actions[0]["row"]) if actions else 0
            return {
                "ok": True,
                "p_win": float(resp.get("pwin", resp.get("p_win", 0.5))),
                "top_action_idx": top_row,
                "raw_top_row": int(resp.get("raw_top_row", top_row)),
                "post_cycle_top_row": int(resp.get("post_cycle_top_row", top_row)),
                "final_top_row": int(resp.get("final_top_row", top_row)),
                "_reward_origin": getattr(eng.games.get(game_id), "reward_origin", None),
                "_wb_capture": dict(wb_cap),
                "actions": actions,
                "logits": logits_arr,
                "raw_logits": raw_logits_arr,
                "status": dict(resp.get("status") or {}),
                "precision": str(resp.get("precision", "float32")),
                "public_history": bool(resp.get("public_history", False)),
                "cycle_ban": bool(resp.get("cycle_ban", False)),
                "rules_mode": str(resp.get("rules_mode", "free")),
                "ux_guard_enabled": bool(resp.get("ux_guard_enabled", eng.ux_guard_enabled)),
                "ux_guard_event": resp.get("ux_guard_event"),
                "ux_guard_reason": resp.get("ux_guard_reason"),
                "ux_guard_orig_row": resp.get("ux_guard_orig_row"),
                "trackers_reset": bool(resp.get("trackers_reset", False)),
                "prev_action_status": str(resp.get("prev_action_status", "none")),
                "model_file": str(resp.get("model_file", eng.model.ckpt_path.name)),
                "model_sha256": model_sha,
                "model_version": resp.get("version"),
                "reset_flags": int(resp.get("reset_flags", getattr(eng.model, "reset_flags", 0))),
                "model_character": resp.get("model_character"),
                "device": str(eng.model.device),
                "infer_ms": float(resp.get("infer_ms", 0.0)),
                "encode_ms": float(resp.get("encode_ms", 0.0)),
            }

        # Fallback path for elided frames resolved in memory
        with eng.lock:
            if self.auto_switch:
                try:
                    eng._maybe_auto_switch(frame)
                except Exception:
                    pass
            m = eng.model
            enc = m.tok.encode_batch([frame], sort=False)
            batch = m.tok.collate_encoded(enc, 0, 1)
            dev = m.device
            dev_batch = self._infer.batch_to(batch, dev, non_blocking=False)
            use_bf16 = (dev.type == "cuda" and torch.cuda.is_bf16_supported())
            m.raw_score_box[0] = None
            with capture_single_forward(m.net, n_actions=int(frame.n_actions)) as wb_cap:
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = m.net(dev_batch)
            m.raw_score_box[0] = None
        n_act = int(frame.n_actions)
        l_sub = out["logits"][0, :n_act].float().cpu().numpy()
        l_shift = l_sub - float(np.max(l_sub))
        probs = np.exp(l_shift)
        probs = probs / float(np.sum(probs))
        order = np.argsort(l_sub)[::-1]
        z_max = float(np.max(l_sub))
        actions = [
            {
                "row": int(ai),
                "prob": float(probs[int(ai)]),
                "logit": float(l_sub[int(ai)]),
                "delta_logit": float(l_sub[int(ai)] - z_max),
                "banned": False,
            }
            for ai in order
        ]
        pwin = float(torch.sigmoid(out["pwin_logit"][0].float()).cpu().item()) if "pwin_logit" in out else 0.5
        return {
            "ok": True,
            "p_win": pwin,
            "top_action_idx": int(order[0]),
            "raw_top_row": int(order[0]),
            "post_cycle_top_row": int(order[0]),
            "final_top_row": int(order[0]),
            "_wb_capture": dict(wb_cap),
            "actions": actions,
            "logits": l_sub,
            "raw_logits": l_sub,
            "status": {},
            "precision": "bfloat16_autocast" if use_bf16 else "float32",
            "public_history": bool(m.tok.config.public_history),
            "cycle_ban": bool(m.tok.config.cycle_ban),
            "rules_mode": str(m.tok.config.rules_mode),
            "ux_guard_enabled": False,
            "trackers_reset": True,
            "prev_action_status": "elided_fallback",
            "model_file": m.ckpt_path.name,
            "model_sha256": self.ckpt_sha256(m.ckpt_path),
            "model_version": getattr(m, "version", None),
            "reset_flags": int(getattr(m, "reset_flags", 0)),
            "model_character": m.effective_character,
            "device": str(dev),
        }

    @torch.inference_mode()
    def score_frames_batch(self, frames: list[Frame]) -> tuple[np.ndarray, np.ndarray]:
        """Stateless batched scoring for model-agnostic black-box minimal perturbation attribution."""
        if self.engine is None:
            raise RuntimeError("Slot-1 policy engine not initialized")
        m = self.engine.model
        enc = m.tok.encode_batch(frames, sort=False)
        batch = m.tok.collate_encoded(enc, 0, len(frames))
        dev = m.device
        dev_batch = self._infer.batch_to(batch, dev, non_blocking=False)
        use_bf16 = (dev.type == "cuda" and torch.cuda.is_bf16_supported())
        m.raw_score_box[0] = None
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = m.net(dev_batch)
        m.raw_score_box[0] = None
        logits = out["logits"].float().cpu().numpy()
        pwin = torch.sigmoid(out["pwin_logit"].float()).cpu().numpy() if "pwin_logit" in out else np.full(len(frames), 0.5)
        return logits, pwin

    @torch.inference_mode()
    def score_2frames_isolated(
        self,
        game_id: str,
        raw_a: bytes,
        raw_b: bytes,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Isolated 2-frame shadow policy scoring preserving PublicHistory & CycleBan with zero live tracker mutation."""
        eng = self.engine
        if eng is None:
            return None
        with eng.lock:
            live = eng.games.get(game_id)
            if live is not None:
                origin = getattr(live, "frame_origin", None) or getattr(live, "reward_origin", None)
                if origin is not None:
                    h_src, c_src, ep_src = origin
                else:
                    h_src, c_src = live.history, live.cycle
                    ep_src = eng.ux_guard._ep.get(game_id)
                shadow = self._infer.AdvisorEngine.from_loaded_model(eng.model, ux_guard=eng.ux_guard_enabled)
                shadow.games[game_id] = self._infer.GameTrackers(
                    history=h_src.fork() if h_src is not None else None,
                    cycle=c_src.fork() if c_src is not None else None,
                )
                if ep_src is not None:
                    shadow.ux_guard._ep[game_id] = ep_src.clone()
                out_a = shadow.infer(req_id=1, game=game_id, frame_bytes=raw_a, peek=True)
                out_b = shadow.infer(req_id=2, game=game_id, frame_bytes=raw_b, peek=True)
                if out_a.get("ok") and out_b.get("ok"):
                    fa = parse_frame(raw_a, verify_hashes=False)
                    fb = parse_frame(raw_b, verify_hashes=False)
                    za = np.full(int(fa.n_actions), np.nan, dtype=np.float64)
                    zb = np.full(int(fb.n_actions), np.nan, dtype=np.float64)
                    for row in out_a.get("actions") or ():
                        ri = int(row["row"])
                        if 0 <= ri < len(za):
                            za[ri] = -1e9 if row.get("banned") else float(row["logit"])
                    for row in out_b.get("actions") or ():
                        ri = int(row["row"])
                        if 0 <= ri < len(zb):
                            zb[ri] = -1e9 if row.get("banned") else float(row["logit"])
                    return za, zb
            fa = parse_frame(raw_a, verify_hashes=False)
            fb = parse_frame(raw_b, verify_hashes=False)
            logits_2, _ = self.score_frames_batch([fa, fb])
            return (
                logits_2[0, : int(fa.n_actions)].astype(np.float64),
                logits_2[1, : int(fb.n_actions)].astype(np.float64),
            )


ALL_CHARACTERS = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")


def _infer_ckpt_character(ckpt_paths: list[Path]) -> str:
    for p in ckpt_paths:
        up = p.name.upper()
        for ch in ALL_CHARACTERS:
            if ch in up:
                return ch
    return "IRONCLAD"


class SpireLensRuntime:
    """Thread-safe coordinator holding Slot 1 (optional policy), Slot 2 (per-character RadarNet), and Layer 0."""

    def __init__(
        self,
        vocab_dir: Path,
        radar_ckpts: list[Path],
        policy_ckpt: Path | None = None,
        device: str = "cpu",
        policy_device: str = "auto",
        num_threads: int = 4,
    ):
        self.lock = threading.Lock()
        self.vocab_dir = vocab_dir
        self.device = device
        self.policy_device = policy_device
        self.num_threads = num_threads
        self.vocab = Vocab.load(vocab_dir / "vocab.json")
        self.models_dir = radar_ckpts[0].parent if radar_ckpts else (SERVER_DIR.parent / "models")
        self._char_ckpt_map: dict[str, list[Path]] = self._discover_character_ckpts(radar_ckpts)
        self._default_radar_char: str = _infer_ckpt_character(radar_ckpts)
        # Prefer v2.0 Ironclad checkpoint if present and default was v1.2/v1.1
        init_ckpts = self._char_ckpt_map.get(self._default_radar_char, radar_ckpts)
        self.radar = IndependentRadarEngine(
            ckpt_paths=init_ckpts,
            vocab_json=vocab_dir / "vocab.json",
            catalog_json=vocab_dir / "catalog.json",
            loc_json=vocab_dir / "fair-localization-eng.json",
            device=device,
            num_threads=num_threads,
        )
        self._radar_engines: dict[str, IndependentRadarEngine] = {self._default_radar_char: self.radar}
        self._native_loc_header: dict[str, Any] | None = None
        self.policy: OptionalPolicySlot | None = None
        if policy_ckpt is not None and (policy_ckpt.is_file() or policy_ckpt.is_dir()):
            try:
                self.policy = OptionalPolicySlot(policy_ckpt, vocab_dir, device=policy_device)
            except Exception as exc:
                print(
                    f"[SpireLens] Warning: Slot-1 policy mount skipped ({policy_ckpt}): {type(exc).__name__}: {exc}; staying in Pure-Coach Mode.",
                    flush=True,
                )
                self.policy = None
        self._deck_cache: dict[str, list[list[Any]]] = {}
        self._prev_frame: dict[str, Frame] = {}
        self._last_room: dict[str, tuple[int, ...]] = {}
        self._pot_plan_cache: tuple[str, dict[str, Any]] | None = None
        self._map_cache: tuple[tuple, dict[str, Any] | None, tuple | None] | None = None
        self._pending_attr = WeakKeyDictionary()  # one ticket per live TCP worker
        self._attr_cache = None
        self._map_guardrail_cache: tuple[tuple[Any, ...], dict[str, Any]] | None = None
        self._outs_cache: tuple[tuple, dict[str, Any]] | None = None
        self._recap = RunRecapTracker()
        self._last_infer_ctx: dict[str, dict[str, Any]] = {}
        self.whitebox = WhiteboxSlot3Manager(self.models_dir / "whitebox")
        self._thresholds_5d: dict[str, Any] = self._load_thresholds_5d()
        self.ui_lang: str = "zh"

    def _load_thresholds_5d(self) -> dict[str, Any]:
        cand = self.models_dir / "deck_radar_5d_thresholds.json"
        if not cand.is_file():
            cand = SERVER_DIR.parent / "models" / "deck_radar_5d_thresholds.json"
        return load_thresholds_table(cand)

    def _discover_character_ckpts(self, fallback_ckpts: list[Path]) -> dict[str, list[Path]]:
        found: dict[str, list[Path]] = {}
        if self.models_dir.is_dir():
            for ch in ALL_CHARACTERS:
                for cand_name in (
                    f"RadarNet_v21_{ch}.pt",
                    f"RadarNet_v21_{ch}_best.pt",
                    f"RadarNet_v20_{ch}.pt",
                    f"RadarNet_v20_{ch}_best.pt",
                ):
                    p = self.models_dir / cand_name
                    if p.is_file():
                        found[ch] = [p]
                        break
        # Keep explicit fallback for its inferred character if no v2.0 weight exists yet
        fb_ch = _infer_ckpt_character(fallback_ckpts)
        if fb_ch not in found and fallback_ckpts:
            found[fb_ch] = list(fallback_ckpts)
        return found

    def _select_radar_for_char(self, char_name: str) -> tuple[IndependentRadarEngine, bool]:
        ch = (char_name or "IRONCLAD").upper()
        if ch in self._radar_engines:
            return self._radar_engines[ch], True
        if ch in self._char_ckpt_map:
            eng = IndependentRadarEngine(
                ckpt_paths=self._char_ckpt_map[ch],
                vocab_json=self.vocab_dir / "vocab.json",
                catalog_json=self.vocab_dir / "catalog.json",
                loc_json=self.vocab_dir / "fair-localization-eng.json",
                device=self.device,
                num_threads=self.num_threads,
            )
            if self._native_loc_header is not None:
                eng.update_native_loc(self.radar.native_game_lang, self._native_loc_header)
            self._radar_engines[ch] = eng
            return eng, True
        return self.radar, (ch == self._default_radar_char)

    def slot_info(self) -> dict[str, Any]:
        return {
            "mode": "dual_slot" if self.policy is not None else "pure_coach",
            "slot1_policy": self.policy.active_ckpt_str() if self.policy is not None else None,
            "slot1_policy_dir": str(self.policy.models_dir) if (self.policy is not None and self.policy.models_dir is not None) else None,
            "slot1_characters": self.policy.available_characters() if self.policy is not None else [],
            "slot1_device": self.policy.active_device_str() if self.policy is not None else None,
            "slot2_radar": [m["path"] for m in self.radar.ckpt_meta],
            "radar_versions": [m.get("version") for m in self.radar.ckpt_meta],
            "arrival_version": self.radar.arrival_version,
            "radar_ensemble_size": len(self.radar.models),
            "calibrated_characters": sorted(self._char_ckpt_map.keys()),
            "slot3_whitebox": self.whitebox.slot_status(self.policy),
            "vocab_hash": hex(self.vocab.hash & 0xFFFFFFFF),
            "ui_lang": self.ui_lang,
            "native_game_lang": self.radar.native_game_lang,
        }

    def handle_request(self, header: dict[str, Any], frame_bytes: bytes, *, cancelled=None) -> dict[str, Any]:
        op = str(header.get("op", ""))
        with self.lock:
            owner = threading.current_thread()
            if op in {"sync_loc", "set_lang", "reload_policy", "reload_radar"}:
                self._pending_attr.clear()
                self._attr_cache = None
            elif op == "reset":
                game = str(header.get("game", "default"))
                for worker, pending in list(self._pending_attr.items()):
                    if pending[0][0] == game:
                        del self._pending_attr[worker]
                self._attr_cache = None
            if op == "attribution":
                ticket = (str(header.get("game", "default")), int(header.get("id", 0)))
                pending = self._pending_attr.get(owner)
                if pending is None or pending[0] != ticket:
                    return {"ok": False, "op": op, "error": "Expired attribution request"}
                _, first, compute, model = self._pending_attr.pop(owner)
                if self.policy is None or self.policy.engine.model is not model:
                    return {"ok": False, "op": op, "error": "Policy changed during attribution"}
                start = time.perf_counter()
                updates = dict(compute(cancelled) or {})
                wb_override = updates.pop("_whitebox_override", None)
                elapsed = round((time.perf_counter() - start) * 1000, 2)
                self._recap.update_last_ablation(ticket[0], updates.get("ablation"))
                merged_resp = {
                    **first,
                    "attribution_pending": False,
                    "attribution_ms": elapsed,
                    "latency_ms": round(first["latency_ms"] + elapsed, 2),
                    "rationale": {**first["rationale"], **updates},
                }
                if isinstance(wb_override, dict):
                    merged_resp["whitebox"] = wb_override
                return merged_resp
            if op == "cancel_attribution":
                # Ordered on the same stream after a superseded analysis; no global state.
                return {"ok": True, "op": op}
            if op == "combat_ablation":
                gid = str(header.get("game", "default"))
                lang = normalize_lang(str(header.get("lang", self.ui_lang)))
                ctx = self._last_infer_ctx.get(gid)
                if self.policy is None or self.policy.engine is None:
                    return {"ok": False, "op": op, "error": "Slot-1 policy not mounted"}
                if frame_bytes:
                    c_raw = bytes(frame_bytes)
                    c_frame = parse_frame(c_raw, verify_hashes=True)
                    c_raw_state, _ = extract_public_state(c_frame, self.vocab)
                    c_state = resolve_analysis_state(c_raw_state)
                    c_char = str(c_state.get("character") or "IRONCLAD").upper()
                    c_radar, _ = self._select_radar_for_char(c_char)
                    c_pol = self.policy.infer_single(gid, c_raw, c_frame, c_char)
                    c_labels, _ = describe_actions_and_virtual_states(c_frame, c_state, self.vocab, c_radar, lang=lang)
                elif ctx is not None and ctx.get("screen_kind") == "COMBAT":
                    c_raw = ctx["raw_bytes"]
                    c_pol = ctx["pol_res"]
                    c_labels = ctx["action_labels"]
                    c_radar = ctx["radar_eng"]
                else:
                    return {"ok": False, "op": op, "error": "No active COMBAT frame for combat_ablation"}
                rep = run_combat_ablation(
                    self.policy,
                    gid,
                    c_raw,
                    c_pol,
                    c_labels,
                    relic_label_fn=lambda rid: c_radar.relic_label(rid, lang=lang),
                    monster_label_fn=lambda mid: c_radar.monster_label(mid, lang=lang),
                    lang=lang,
                    time_limit=float(header.get("time_limit", 4.0)),
                    cancelled=cancelled,
                )
                return {"ok": True, "op": op, "game": gid, "ablation": rep}
            if op == "bookmark":
                gid = str(header.get("game", "default"))
                note = str(header.get("note", ""))
                exp_str = str(header.get("export_path", "")).strip()
                exp_p = Path(exp_str) if exp_str else None
                res = self._recap.add_bookmark(gid, note=note, export_path=exp_p)
                return {**res, "op": op, "game": gid}
            if op == "run_recap":
                gid = str(header.get("game", "default"))
                lang = normalize_lang(str(header.get("lang", self.ui_lang)))
                res = self._recap.build_recap(gid, lang=lang)
                return {**res, "op": op}
            if op == "hello":
                return {"ok": True, "server": "SpireLens", "version": "4.7.0", "slots": self.slot_info(), "cancel_attribution": True}

            if op == "sync_loc":
                game_lang = str(header.get("game_lang", header.get("lang", "")))
                if "ui_lang" in header:
                    self.ui_lang = normalize_lang(str(header["ui_lang"]))
                self._native_loc_header = dict(header)
                counts = {}
                for eng in self._radar_engines.values():
                    counts = eng.update_native_loc(game_lang, header)
                self._pot_plan_cache = None
                self._map_cache = None
                self._map_guardrail_cache = None
                self._outs_cache = None
                return {
                    "ok": True,
                    "op": "sync_loc",
                    "game_lang": self.radar.native_game_lang,
                    "ui_lang": self.ui_lang,
                    "counts": counts,
                }

            if op == "set_lang":
                self.ui_lang = normalize_lang(str(header.get("lang", header.get("ui_lang", "zh"))))
                return {"ok": True, "op": "set_lang", "ui_lang": self.ui_lang}

            if op == "reset":
                gid = str(header.get("game", "default"))
                self._deck_cache.pop(gid, None)
                self._prev_frame.pop(gid, None)
                self._last_room.pop(gid, None)
                self._last_infer_ctx.pop(gid, None)
                self._recap.reset_game(gid)
                for eng in self._radar_engines.values():
                    eng.clear_caches()
                self._pot_plan_cache = None
                self._map_cache = None
                self._map_guardrail_cache = None
                self._outs_cache = None
                if self.policy is not None:
                    self.policy.reset_game(gid)
                return {"ok": True, "op": "reset", "game": gid}

            if op == "reload_policy":
                ckpt_str = str(header.get("ckpt", "")).strip()
                if not ckpt_str:
                    self.policy = None
                else:
                    p = Path(ckpt_str)
                    if not (p.is_file() or p.is_dir()):
                        return {"ok": False, "error": f"Policy checkpoint/dir not found: {p}"}
                    self.policy = OptionalPolicySlot(p, self.vocab_dir, device=self.policy_device)
                self._map_guardrail_cache = None
                return {"ok": True, "op": "reload_policy", "slots": self.slot_info()}

            if op == "reload_radar":
                paths = [Path(s.strip()) for s in str(header.get("ckpts", "")).split(",") if s.strip()]
                if not paths or not all(p.is_file() for p in paths):
                    return {"ok": False, "error": f"Invalid radar checkpoint paths: {paths}"}
                self.models_dir = paths[0].parent
                self._char_ckpt_map = self._discover_character_ckpts(paths)
                self._default_radar_char = _infer_ckpt_character(paths)
                self.radar = IndependentRadarEngine(
                    ckpt_paths=paths,
                    vocab_json=self.vocab_dir / "vocab.json",
                    catalog_json=self.vocab_dir / "catalog.json",
                    loc_json=self.vocab_dir / "fair-localization-eng.json",
                    device=self.device,
                    num_threads=self.num_threads,
                )
                if self._native_loc_header is not None:
                    saved_lang = str(self._native_loc_header.get("game_lang", self._native_loc_header.get("lang", "")))
                    self.radar.update_native_loc(saved_lang, self._native_loc_header)
                self._radar_engines = {self._default_radar_char: self.radar}
                self._pot_plan_cache = None
                self._map_cache = None
                self._map_guardrail_cache = None
                self._outs_cache = None
                self.whitebox = WhiteboxSlot3Manager(self.models_dir / "whitebox")
                self._thresholds_5d = self._load_thresholds_5d()
                return {"ok": True, "op": "reload_radar", "slots": self.slot_info()}

            if op == "infer":
                # A newer decision supersedes an unfinished explanation. Never
                # advance policy history a second time to compute attribution.
                self._pending_attr.pop(owner, None)
                with prediction_frame():
                    return self._handle_infer(header, frame_bytes)

            return {"ok": False, "error": f"Unknown op: {op}"}

    def _handle_infer(self, header: dict[str, Any], frame_bytes: bytes) -> dict[str, Any]:
        t0 = time.perf_counter()
        req_id = int(header.get("id", 0))
        gid = str(header.get("game", "default"))
        include_wishlist = bool(header.get("wishlist", True))
        include_attribution = bool(header.get("attribution", True))
        lang = normalize_lang(str(header.get("lang", self.ui_lang)))
        self.ui_lang = lang
        is_en = (lang == "en")

        if not frame_bytes:
            return {"ok": False, "id": req_id, "error": "Empty OBS frame"}

        frame = parse_frame(frame_bytes)
        if frame.elided:
            if gid not in self._prev_frame:
                return {"ok": False, "id": req_id, "error": "Full frame required after reset"}
            frame.resolve_elided(self._prev_frame[gid])
        self._prev_frame[gid] = frame

        raw_state, new_deck = extract_public_state(frame, self.vocab, self._deck_cache.get(gid))
        if (raw_state["ascension"] != 10 or len(frame.table(Table.SEATS)) != 1
                or self.vocab.name("enum:GameMode", int(frame.gvals[G.GAME_MODE])) != "Standard"):
            return {"ok": False, "id": req_id, "game": gid, "error":
                    "Standard solo A10 only" if is_en else "仅支持单人标准 A10"}
        self._deck_cache[gid] = new_deck
        # Shift Slot-2 analysis forward to Next Act (HIVE/GLORY) right after defeating Act 1/2 Boss,
        # while keeping raw binary frame untouched for Slot-1 SpireNet v2.2 inference!
        state = resolve_analysis_state(raw_state)

        char_name = str(state.get("character", "IRONCLAD") or "IRONCLAD").upper()
        radar_eng, char_calibrated = self._select_radar_for_char(char_name)

        kind_val = int(frame.kind)
        kind_name = Kind(kind_val).name if kind_val in Kind._value2member_map_ else str(kind_val)
        is_combat_turn = (kind_val == int(Kind.COMBAT))
        is_combat = is_combat_turn or (int(frame.gvals[G.IN_COMBAT]) != 0)

        # 1. Slot 2 (Independent RadarNet): Encounter Radar + 4D Weaknesses + Always-on Act-3 Boss A+
        radar_out = radar_eng.evaluate_radar(
            state,
            include_endgame_pot_scan=(not is_combat),
            lang=lang,
            return_sweep=True,
        )
        base_hp_sweep = radar_out.pop("_hp_sweep", None)
        nopot_preds = radar_out.pop("_nopot_preds", None)
        radar_out["character"] = char_name
        radar_out["character_calibrated"] = char_calibrated
        if not char_calibrated:
            radar_out["character_note"] = (
                f"Uncalibrated character ({char_name}): showing {self._default_radar_char} fallback weight; exact mechanics & DAG stay exact."
                if is_en
                else f"当前职业 ({char_name}) 未挂载专属校准权重：暂时回退至 {self._default_radar_char} 权重，精确机制与地图推演仍精确有效。"
            )

        # 1b. Layer 0 (Zero-Weight Unified 6-Character 5D Deck Radar & Monster Threshold Overlay)
        deck_radar_5d_out = build_deck_radar_5d_payload(
            state,
            radar_out,
            radar_eng.builder.card_levels_by_name,
            lang=lang,
            thresholds_table=self._thresholds_5d,
        )

        # Precompute wishlist on REST screens so Smith hover preview targets the exact top_upgrade[0]
        wishlist_out = None
        preferred_smith_card: dict[str, Any] | None = None
        if include_wishlist and not is_combat and kind_val == int(Kind.REST):
            wishlist_out = radar_eng.compute_wishlist(state, top_k=5, lang=lang)
            top_upgs = wishlist_out.get("top_upgrade") or []
            if top_upgs:
                preferred_smith_card = top_upgs[0]

        action_labels, cf_candidates = describe_actions_and_virtual_states(
            frame,
            state,
            self.vocab,
            radar_eng,
            lang=lang,
            preferred_smith_card=preferred_smith_card,
        )

        # 2. Slot 1 (Optional Main Policy): Candidates, Audit & P(Win)
        frame_fp = canonical_frame_fingerprint(frame_bytes)
        cur_room = room_key_of(frame)
        is_fresh_room = (self._last_room.get(gid) != cur_room)
        self._last_room[gid] = cur_room
        prev_action_in = int(header.get("prev_action", -1))
        reconnected = bool(header.get("reconnected", False))
        client_tracking = str(header.get("action_tracking", ""))
        ext_advisor = header.get("external_advisor")
        if reconnected and not is_fresh_room and self.policy is not None:
            self.policy.reset_game(gid)
            prev_action_in = -1
        action_identities = extract_action_identities(frame, self.vocab, action_labels)

        policy_out: dict[str, Any]
        pol_res: dict[str, Any] | None = None
        top_action_idx = -1
        base_logits: np.ndarray | None = None
        policy_active_for_attr = False
        policy_conflict = False
        policy_audit: dict[str, Any] | None = None
        if self.policy is not None and frame.n_actions > 0:
            try:
                pol_res = self.policy.infer_single(
                    gid,
                    frame_bytes if -1 not in frame.rows else b"",
                    frame,
                    char_name,
                    req_id=req_id,
                    prev_action=prev_action_in,
                    peek=bool(header.get("peek", False)),
                )
            except Exception as exc:
                pol_res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

            if pol_res is not None and pol_res.get("ok"):
                base_logits = pol_res["logits"]
                top_action_idx = int(pol_res["top_action_idx"])
                pwin = float(pol_res["p_win"])
                rule_reasons = collect_rule_reasons(pol_res, en=is_en)
                policy_audit = build_policy_audit(
                    pol_res,
                    frame_bytes,
                    frame,
                    self.vocab,
                    action_identities,
                    external_advisor=ext_advisor,
                    client_action_tracking=client_tracking,
                    is_fresh_room=is_fresh_room,
                    reconnected=reconnected,
                    en=is_en,
                )
                policy_gaps = compute_action_gaps(
                    pol_res["actions"],
                    action_identities,
                    top_action_idx=top_action_idx,
                    rule_reasons=rule_reasons,
                    en=is_en,
                )
                cands = []
                for rank_i, a in enumerate(pol_res["actions"][:16], start=1):
                    ai_int = int(a["row"])
                    rinfo = rule_reasons.get(ai_int) or {}
                    cands.append({
                        "rank": rank_i,
                        "action_idx": ai_int,
                        "label": action_labels[ai_int] if ai_int < len(action_labels) else (f"Action#{ai_int}" if is_en else f"动作#{ai_int}"),
                        "prob": round(float(a["prob"]), 4),
                        "logit": round(float(a["logit"]), 3),
                        "raw_logit": round(float(a["logit"]), 5),
                        "delta_logit": round(float(a.get("delta_logit", 0.0)), 3),
                        "banned": bool(a.get("banned", False)),
                        "ban_code": rinfo.get("code", ""),
                        "ban_reason": rinfo.get("text", ""),
                    })
                policy_out = {
                    "mounted": True,
                    "p_win": round(pwin, 4),
                    "top_action_idx": top_action_idx,
                    "model_file": pol_res.get("model_file", ""),
                    "model_character": pol_res.get("model_character"),
                    "device": pol_res.get("device", ""),
                    "candidates": cands,
                    "audit": policy_audit,
                    "gaps": policy_gaps,
                }
                policy_conflict = bool(policy_audit.get("external_conflict", False))
                policy_active_for_attr = not policy_conflict
            else:
                err_txt = pol_res.get("error", "") if isinstance(pol_res, dict) else "missing_character_weight"
                policy_out = {
                    "mounted": False,
                    "mode": "pure_coach",
                    "p_win": None,
                    "top_action_idx": -1,
                    "candidates": [],
                    "note": (
                        f"No matching Slot-1 SpireNet weight for {char_name} ({err_txt}); running Pure-Coach RadarNet."
                        if is_en
                        else f"未找到 {char_name} 对应的 Slot-1 策略权重（{err_txt}），当前自动使用独立 RadarNet 纯教练模式。"
                    ),
                }
        else:
            policy_out = {
                "mounted": False,
                "mode": "pure_coach",
                "p_win": None,
                "top_action_idx": -1,
                "candidates": [],
                "note": (
                    "Pure-Coach Mode (Slot 1 unmounted): advice comes from independent RadarNet & exact mechanics."
                    if is_en
                    else "纯教练模式（未挂载主策略槽位），直接基于独立 RadarNet 与精确机制提供教学分析。"
                ),
            }

        # Evaluate Slot-3 Whitebox gate up front so ArrivalHPHead v2.3 can fuse h_final[:, 0] when Slot 1 + Slot 3 are active.
        whitebox_out = self.whitebox.evaluate_frame(
            char_name=char_name,
            kind_name=kind_name,
            frame=frame,
            state=state,
            pol_res=pol_res,
            policy_out=policy_out,
            radar_out=radar_out,
            radar_eng=radar_eng,
            lang=lang,
        )
        wb_h_final_0: np.ndarray | None = None
        if whitebox_out.get("active") and not policy_conflict and isinstance(pol_res, dict):
            raw_h0 = (pol_res.get("_wb_capture") or {}).get("h_final_0")
            if isinstance(raw_h0, np.ndarray):
                wb_h_final_0 = raw_h0

        # 3. Decision Rationale (3 strictly labeled evidence layers)
        mech_bullets: list[str] = []
        cf_results: list[dict[str, Any]] = []
        if not is_combat and cf_candidates:
            cf_results = radar_eng.evaluate_counterfactuals(
                state,
                cf_candidates,
                lang=lang,
                precomputed_base_sweep=base_hp_sweep,
            )
            cand_by_key = {str(c.get("key", "")): c for c in cf_candidates if c.get("key")}
            base_deck = state.get("deck") or []
            base_relics = state.get("relics") or []
            for cf in cf_results:
                ckey = str(cf.get("key", ""))
                cand_match = cand_by_key.get(ckey)
                if cand_match is not None and isinstance(cand_match.get("state"), dict):
                    cst = cand_match["state"]
                    c_deck = cst.get("deck") or []
                    c_relics = cst.get("relics") or []
                    if c_deck != base_deck or c_relics != base_relics:
                        cf["deck_radar_5d_after"] = build_deck_radar_5d_preview(
                            deck_radar_5d_out,
                            char_name,
                            c_deck,
                            c_relics,
                            radar_eng.builder.card_levels_by_name,
                            lang=lang,
                        )
            for cand_item in cf_candidates[:3]:
                if cand_item["edit_kind"] in ("add_card", "remove_card", "upgrade_card"):
                    comp = compare_deck_mechanics(
                        state["deck"], cand_item["state"]["deck"], state["relics"],
                        radar_eng.builder, label=cand_item["label"], max_energy=state["max_energy"], lang=lang,
                    )
                    mech_bullets.extend(comp["bullets"][:1])
        else:
            dm = radar_out["deck_mechanics"]
            mech_bullets.append(
                (
                    f"[Exact Mech] Deck {dm['deck_size']} cards (avg cost {dm['avg_cost']:.2f}, cycle {dm['cycle_turns']}t), "
                    f"T1 block {dm['p_t1_block']*100:.0f}% / AoE {dm['p_t1_aoe']*100:.0f}% / brick {dm['p_t1_brick2']*100:.0f}%"
                )
                if is_en
                else (
                    f"[精确机制] 卡组 {dm['deck_size']} 张（均费 {dm['avg_cost']:.2f}，轮转 {dm['cycle_turns']} 回合），"
                    f"首手抽格挡 {dm['p_t1_block']*100:.0f}% / 群攻 {dm['p_t1_aoe']*100:.0f}% / 卡手 {dm['p_t1_brick2']*100:.0f}%"
                )
            )

        # Black-box minimal legal perturbation attribution on non-combat macro screens
        deferred = None
        is_reward = kind_val == int(Kind.CARD_REWARD) and not is_combat
        if policy_conflict:
            conflict_msg = (policy_audit or {}).get("alignment_note") or (
                "External Advisor top choice conflicts with local recompute; stopped generating reasons."
                if is_en else "外部 Advisor 与本地复算首选冲突，已停止为外部推荐生成理由。"
            )
            flips = {"status": "conflict", "reason": (policy_audit or {}).get("alignment_reason", "external_top_conflict"),
                     "candidates": [], "nearest": None, "summary": conflict_msg, "details": ""}
        else:
            flips = {"status": "unavailable", "candidates": [], "summary":
                     ("Policy verification unavailable" if is_en else "当前无法复核改选条件")
                     if policy_active_for_attr else ("Policy not mounted" if is_en else "未挂载策略，仅比较机制与对局")}
        ablation_out: dict[str, Any] | None = None
        if include_attribution and not is_combat and not policy_conflict and frame.n_actions >= 2 and -1 not in frame.rows:
            prio_cids = [str(c.get("card_id", "")) for c in cf_candidates if c.get("card_id")]
            cache_key = (
                (gid, lang, self.policy.active_ckpt_str(), frame_bytes, base_logits.tobytes(),
                 tuple(action_labels), tuple(prio_cids))
                if policy_active_for_attr and not is_reward else None
            )

            def compute_attribution(cancelled=None):
                updates: dict[str, Any] = {}
                shared_cache: dict[Any, Any] = {}
                is_peek = bool(header.get("peek", False))
                is_shop_screen = (kind_val == int(Kind.SHOP))

                if is_reward and policy_active_for_attr:
                    try:
                        updates["policy_flips"] = verify_reward_flips(
                            self.policy,
                            gid,
                            frame_bytes,
                            pol_res,
                            action_labels,
                            lang=lang,
                            peek=is_peek,
                            cancelled=cancelled,
                            card_label=lambda cid, level: radar_eng.card_label(cid, level, lang=lang),
                            enc_label=lambda eid: radar_eng.enc_label(eid, lang=lang),
                            relic_label=lambda rid: radar_eng.relic_label(rid, lang=lang),
                            vocab_dir=self.vocab_dir,
                            shared_raw_cache=shared_cache,
                        )
                    except Exception as exc:
                        print(f"[SpireLens] Reward check failed: {type(exc).__name__}", file=sys.stderr)
                        updates["policy_flips"] = {
                            "status": "unavailable",
                            "candidates": [],
                            "summary": "Verification failed" if is_en else "本帧未通过改选复核",
                        }

                abl: dict[str, Any] | None = None
                if policy_active_for_attr and not is_peek:
                    try:
                        abl = run_screen_ablation(
                            kind_val,
                            self.policy,
                            gid,
                            frame_bytes,
                            pol_res,
                            action_labels,
                            vocab_dir=self.vocab_dir,
                            card_label_fn=lambda cid, level=0: radar_eng.card_label(cid, level, lang=lang),
                            relic_label_fn=lambda rid: radar_eng.relic_label(rid, lang=lang),
                            potion_label_fn=lambda pid: radar_eng.potion_label(pid, lang=lang),
                            enc_label_fn=lambda eid: radar_eng.enc_label(eid, lang=lang),
                            lang=lang,
                            time_limit=None,
                            cancelled=cancelled,
                            shared_raw_cache=shared_cache,
                        )
                        if abl is not None:
                            updates["ablation"] = abl
                    except Exception as exc:
                        print(f"[SpireLens] Screen ablation failed ({kind_name}): {type(exc).__name__}", file=sys.stderr)

                # Unify model_attribution from verified shadow ablation in 0 extra forwards on non-SHOP screens;
                # keep SHOP fixed_shop_actions & Pure-Coach / fallback paths intact!
                if policy_active_for_attr and not is_shop_screen and abl is not None and abl.get("status") == "verified":
                    result = build_attribution_from_ablation(abl, action_labels, lang=lang)
                else:
                    result = run_minimal_perturbation_attribution(
                        frame_bytes,
                        frame,
                        base_logits if base_logits is not None else np.zeros(frame.n_actions),
                        action_labels,
                        self.vocab,
                        self.policy if policy_active_for_attr else None,
                        card_title_fn=lambda cid: radar_eng.card_label(cid, 0, lang=lang),
                        enc_title_fn=lambda eid: radar_eng.enc_label(eid, lang=lang),
                        relic_title_fn=lambda rid: radar_eng.relic_label(rid, lang=lang),
                        potion_title_fn=lambda pid: radar_eng.potion_label(pid, lang=lang),
                        card_meta_by_name=radar_eng.builder.card_meta_by_name,
                        priority_card_ids=prio_cids,
                        lang=lang,
                    )
                updates["model_attribution"] = result
                if cache_key is not None:
                    self._attr_cache = (cache_key, result, updates.get("ablation"))
                return updates

            if cache_key is not None and self._attr_cache is not None and self._attr_cache[0] == cache_key:
                attr_out = self._attr_cache[1]
                ablation_out = self._attr_cache[2] if len(self._attr_cache) > 2 else None
            elif policy_active_for_attr and header.get("defer_attribution", False):
                deferred = compute_attribution
                flips = {"status": "pending", "candidates": [], "summary":
                         "Not yet verified (checking switches…)" if is_en else "尚未验证（正在复核改选条件…）"}
                ablation_out = {"status": "pending", "screen_kind": kind_name, "verdict_kind": "pending",
                                "boundaries": [], "probes": [], "combo_flips": [],
                                "summary": "Running counterfactual ablation…" if is_en else "正在执行全自动消融…",
                                "bullets": []}
                attr_out = {"mode": "pending", "verified_flips": [], "top_drivers": [],
                            "bullets": ["Computing attribution…" if is_en else "正在计算模型归因…"]}
            else:
                updates = compute_attribution()
                attr_out = updates["model_attribution"]
                flips = updates.get("policy_flips", flips)
                ablation_out = updates.get("ablation")
        else:
            attr_out = {
                "mode": "conflict" if policy_conflict else ("combat_skipped" if is_combat else "pure_coach"),
                "verified_flips": [],
                "top_drivers": [],
                "bullets": (
                    [flips["summary"]]
                    if policy_conflict
                    else (
                        [
                            "[Attribution] Skipped during combat; showing zero-weight exact mechanics & dominance alerts only."
                            if is_en
                            else "[模型归因] 战斗帧不跑局外扰动，仅展示零权重精确机制与数学支配警示。"
                        ]
                        if is_combat
                        else [
                            "[Attribution] Pure-Coach Mode (Slot 1 unmounted)."
                            if is_en
                            else "[模型归因] 当前为纯教练模式（未挂载主策略槽位）。"
                        ]
                    )
                ),
            }

        if policy_active_for_attr and not is_combat and (not include_attribution or frame.n_actions < 2):
            attr_out.update(mode="single_action" if frame.n_actions < 2 else "disabled", bullets=[])

        elif policy_active_for_attr and not is_combat and -1 in frame.rows:
            # Perturbation helpers edit raw payload offsets. A resolved view of
            # elided rows does not add those bytes back to the wire payload.
            attr_out.update(mode="unavailable", bullets=[
                "Attribution requires a full frame" if is_en else "完整观测帧到达后可计算归因"
            ])

        rationale_out = {
            "exact_mechanics": mech_bullets,
            "counterfactuals": cf_results,
            "model_attribution": attr_out,
        }
        if ablation_out is not None:
            rationale_out["ablation"] = ablation_out

        # 4. Wishlist (non-combat macro screens only, cached automatically for < 3ms repeat hits)
        if include_wishlist and not is_combat:
            if wishlist_out is None:
                wishlist_out = radar_eng.compute_wishlist(state, top_k=5, lang=lang)
            wishlist_wire = {k: v for k, v in wishlist_out.items() if k not in ("all_pool_delta_risk", "all_pool_delta_act3")}
        else:
            wishlist_out = None
            wishlist_wire = None

        # 5. SpireLens v2.0 Analytics (Potion-Plan Matrix, Map DAG DP, Shop Knapsack & Relic Dual Ledger,
        #    Live Outs + 2nd-Order Synergy + 5D Deck Scores, Delayed Events, Rest Reconciliation)
        include_v2 = bool(header.get("v2", True))
        v2_out: dict[str, Any] = {}
        if include_v2:
            # Extract offered potions on SHOP / REWARD screens for full-belt swap recommendations
            offered_pots: list[str] = []
            if kind_val in (int(Kind.SHOP), int(Kind.REWARD)):
                opts_t = frame.table(Table.OPTIONS)
                pots_t = frame.table(Table.POTIONS)
                for oi in range(len(opts_t)):
                    okind = int(opts_t[oi, OptionCol.KIND])
                    if okind in (int(OptionKind.SHOP_ENTRY), int(OptionKind.REWARD_ITEM)):
                        if int(opts_t[oi, OptionCol.REF_TABLE]) == int(Table.POTIONS):
                            pr = int(opts_t[oi, OptionCol.REF_ROW])
                            if 0 <= pr < len(pots_t):
                                offered_pots.append(self.vocab.name("potion", int(pots_t[pr, PotionCol.POTION_ID])))

            # 5a. Conditional Potion-Plan Loss Matrix (cached by state key)
            pp_key = state_key(state, lang, radar_eng.native_game_lang, offered_pots)
            if self._pot_plan_cache is not None and self._pot_plan_cache[0] == pp_key:
                potion_plans = self._pot_plan_cache[1]
            else:
                potion_plans = evaluate_potion_plans(
                    state,
                    radar_out,
                    radar_eng,
                    lang=lang,
                    offered_potions=offered_pots,
                    precomputed_base_sweep=base_hp_sweep,
                    precomputed_nopot_preds=nopot_preds,
                    return_nopot_preds=(nopot_preds is None),
                )
                pp_nopot = potion_plans.pop("_nopot_preds", None)
                if nopot_preds is None and pp_nopot is not None:
                    nopot_preds = pp_nopot
                self._pot_plan_cache = (pp_key, potion_plans)
            v2_out["potion_plans"] = potion_plans

            if not is_combat:
                # Cache the actual resolved graph and legal travel actions, not
                # directory hashes (elided tables may refer to a previous frame).
                h0_cache_bytes = np.ascontiguousarray(wb_h_final_0, dtype=np.float32).tobytes() if wb_h_final_0 is not None else None
                map_key = (
                    pp_key, kind_val, include_wishlist, int(frame.gvals[G.CUR_ROW]), int(frame.gvals[G.CUR_COL]),
                    frame.table(Table.MAP_NODES).tobytes(), frame.table(Table.MAP_EDGES).tobytes(),
                    frame.table(Table.ACTIONS).tobytes(),
                    frame.pub_run.tobytes() if frame.pub_run is not None else None,
                    h0_cache_bytes,
                )
                map_door_sweep = None
                if self._map_cache is not None and self._map_cache[0] == map_key:
                    _, map_routes, map_door_sweep = self._map_cache
                else:
                    map_routes = evaluate_map_routes(
                        frame,
                        state,
                        radar_out,
                        potion_plans,
                        wishlist_out,
                        self.vocab,
                        radar_eng,
                        lang=lang,
                        precomputed_base_sweep=base_hp_sweep,
                        precomputed_nopot_preds=nopot_preds,
                        return_hp_sweep=(kind_val in (int(Kind.MAP), int(Kind.REST))),
                        h_final_0=wb_h_final_0,
                    )
                    if map_routes is not None:
                        map_door_sweep = map_routes.pop("_door_hp_sweep", None)
                    self._map_cache = (map_key, map_routes, map_door_sweep)
                if kind_val == int(Kind.MAP) and map_routes:
                    map_routes = with_route_history(frame, state, map_routes, lang, self.vocab)
                v2_out["map_routes"] = map_routes

                if kind_val == int(Kind.SHOP):
                    v2_out["shop"] = evaluate_shop_and_relics(
                        frame, state, radar_out, map_routes, self.vocab, radar_eng, lang=lang
                    )
                    if v2_out["shop"]:
                        v2_out["shop"]["price_thresholds"] = shop_price_thresholds(
                            frame, state, self.vocab, radar_eng, lang=lang)
                if kind_val == int(Kind.EVENT):
                    v2_out["delayed_event"] = evaluate_delayed_events(
                        frame,
                        state,
                        radar_out,
                        map_routes,
                        self.vocab,
                        radar_eng,
                        lang=lang,
                        precomputed_base_sweep=base_hp_sweep,
                    )
                if kind_val == int(Kind.REST):
                    v2_out["rest"] = evaluate_rest_reconciliation(
                        frame,
                        state,
                        radar_out,
                        wishlist_out,
                        radar_eng,
                        lang=lang,
                        vocab=self.vocab,
                        precomputed_base_sweep=base_hp_sweep,
                        precomputed_hp_sweep_map=map_door_sweep,
                    )

                outs_key = (map_key, state_key({}, cf_candidates))
                if self._outs_cache is not None and self._outs_cache[0] == outs_key:
                    v2_out["outs_5d"] = self._outs_cache[1]
                else:
                    outs_5d = evaluate_outs_synergy_and_5d(
                        state, radar_out, wishlist_out, cf_candidates, map_routes, radar_eng, lang=lang
                    )
                    self._outs_cache = (outs_key, outs_5d)
                    v2_out["outs_5d"] = outs_5d

                # 5b. Full-Dynamic Multi-Panel Linking across ALL 4 tabs!
                # Attach wishlist_rank, synergy_preview, shop_item_meta, potion_plans_after onto cf_results
                pool_dr = wishlist_out.get("all_pool_delta_risk", {}) if wishlist_out else {}
                sorted_pool = sorted(pool_dr.items(), key=lambda kv: kv[1]) if pool_dr else []
                rank_map = {cid: idx + 1 for idx, (cid, _) in enumerate(sorted_pool)}
                spec_by_key = {
                    s.get("key", ""): s for s in (v2_out.get("outs_5d") or {}).get("speculative_synergy", [])
                }
                shop_by_key: dict[str, dict[str, Any]] = {}
                if v2_out.get("shop"):
                    for it in v2_out["shop"].get("items", []):
                        ikey = str(it.get("key", ""))
                        if ikey:
                            shop_by_key[ikey] = it

                for cf in cf_results:
                    ckey = str(cf.get("key", ""))
                    if cf.get("edit_kind") == "add_card":
                        cid_raw = str(cf.get("card_id", ""))
                        if not cid_raw:
                            cid_raw = ckey.removeprefix("pick_").removeprefix("shop_")
                            if "_" in cid_raw and cid_raw.rsplit("_", 1)[1].isdigit():
                                cid_raw = cid_raw.rsplit("_", 1)[0]
                        if cid_raw in rank_map:
                            cf["wishlist_rank"] = rank_map[cid_raw]
                            cf["wishlist_pool_size"] = len(rank_map)
                    if ckey in spec_by_key:
                        cf["synergy_preview"] = spec_by_key[ckey]
                    if ckey in shop_by_key:
                        cf["shop_item_meta"] = shop_by_key[ckey]
                    if cf.get("edit_kind") == "add_potion" and len(cf_candidates) <= 18:
                        # Preview updated conditional potion-plan matrix when hovering an offered potion!
                        cand_match = next((c for c in cf_candidates if c.get("key") == ckey), None)
                        if cand_match is not None:
                            cf["potion_plans_after"] = evaluate_potion_plans(
                                cand_match["state"], radar_out, radar_eng, lang=lang, offered_potions=[]
                            )

                # On MAP screens, add map_r{row}_c{col} counterfactual entries at each branch's projected Boss door HP,
                # keeping current-act Elites & Hard Normals at CURRENT HP (so hovering a floor-2 map branch updates
                # Boss door-HP & Act-3 preview cleanly without distorting current-floor Elite lethality!).
                if kind_val == int(Kind.MAP) and map_routes and map_routes.get("branches"):
                    map_cands = []
                    for br in map_routes["branches"]:
                        door_hp = max(1, min(int(state["max_hp"]), int(round(float(br["expected_boss_door_hp"])))))
                        st_br = dict(state)
                        st_br["hp"] = door_hp
                        map_cands.append({
                            "action_idx": br["action_idx"],
                            "key": f"map_r{br['node_row']}_c{br['node_col']}",
                            "label": br["label"],
                            "edit_kind": "map_route",
                            "state": st_br,
                            "_branch": br,
                        })
                    if map_cands:
                        map_cfs = radar_eng.evaluate_counterfactuals(
                            state,
                            map_cands,
                            lang=lang,
                            precomputed_base_sweep=base_hp_sweep,
                            precomputed_hp_sweep_map=map_door_sweep,
                        )
                        for mc, raw_c in zip(map_cfs, map_cands):
                            br_meta = raw_c["_branch"]
                            mc["map_branch"] = br_meta
                            # Provide rich comparative route summary for Tab 2 Rationale
                            led_f = (br_meta.get("hp_ledger") or {}).get("formula_str", "")
                            win = br_meta.get("boss_pass_at_door_hp")
                            boss_note = "" if win is None else (
                                f", single Boss at door HP {win:.0%}" if is_en else f"，门前血量直打单个 Boss 通过 {win:.0%}")
                            mc["summary"] = (
                                f"[Counterfactual] {br_meta['label']} ({br_meta.get('archetype', '')}): "
                                f"Door {br_meta['expected_boss_door_hp']:.0f} HP (empty start {br_meta['expected_boss_door_hp_nopot']:.0f}), "
                                f"Wipe {br_meta['route_wipe_prob']*100:.0f}%{boss_note}"
                                + (f" | {led_f}" if led_f else "")
                                if is_en
                                else f"[反事实后果] {br_meta['label']}（{br_meta.get('archetype', '')}）："
                                f"门前 {br_meta['expected_boss_door_hp']:.0f} HP（空药带开局 {br_meta['expected_boss_door_hp_nopot']:.0f}），"
                                f"暴毙 {br_meta['route_wipe_prob']*100:.0f}%{boss_note}"
                                + (f"｜账本 {led_f}" if led_f else "")
                            )
                        cf_results.extend(map_cfs)
                        rationale_out["counterfactuals"] = cf_results
                    # Feed [Exact Mech] route structure bullets into Tab 2 Rationale on MAP screens!
                    for cb in map_routes.get("comparison_bullets") or []:
                        if cb.startswith(("[精确机制]", "[Exact Mech]")):
                            rationale_out["exact_mechanics"].insert(0, cb)

                # On EVENT screens with a known delayed-return event, map event_opt_{pos} using Table.OPTIONS OptionCol.POS
                # so hover keys stay aligned with HoverDetector.cs (btn.Index) even when earlier options are locked/disabled!
                if kind_val == int(Kind.EVENT) and v2_out.get("delayed_event"):
                    de = v2_out["delayed_event"]
                    del_idx = de.get("delayed_option_idx")
                    existing_keys = {c.get("key") for c in cf_results}
                    for ai_ev, pos_ev, _ in legal_event_options(frame):
                        act_lbl = action_labels[ai_ev]
                        ek = f"event_opt_{pos_ev}"
                        if ek not in existing_keys:
                            existing_keys.add(ek)
                            is_del_opt = (del_idx is not None and int(pos_ev) == int(del_idx))
                            ev_parts: list[str] = []
                            if is_del_opt:
                                ev_parts.extend(de.get("stage1_bullets") or [])
                                if de.get("reachability_note"):
                                    ev_parts.append(str(de["reachability_note"]))
                                ev_parts.extend(de.get("stage2_bullets") or [])
                            if de.get("ai_explanation"):
                                ev_parts.append(str(de["ai_explanation"]))
                            plain_ev = " ".join(p for p in ev_parts if p).strip()
                            cf_results.append({
                                "action_idx": ai_ev,
                                "key": ek,
                                "label": act_lbl,
                                "edit_kind": "delayed_event_option",
                                "is_delayed_option": is_del_opt,
                                "delta_weighted_risk": 0.0,
                                "delta_act3_pass": float(de.get("payoff_act3_delta") or 0.0) if is_del_opt else 0.0,
                                "delayed_event": de,
                                "risk_breakdown": {"plain_explain": plain_ev},
                                "summary": plain_ev or de.get("ai_explanation", ""),
                            })
                    rationale_out["counterfactuals"] = cf_results

        for cf in cf_results:
            if cf.get("card_id"):
                cf["display_name"] = radar_eng.card_label(cf["card_id"], int(cf.get("upgrade", 0)), lang=lang)
        if is_reward:
            choices = build_choice_explanations(state, radar_out, cf_results, radar_eng, lang,
                policy_out, frame=frame, vocab=self.vocab, action_labels=action_labels)
            choices.sort(key=lambda row: (row.get("kind") != "take",
                         row.get("offer_pos", -1) if row.get("offer_pos", -1) >= 0 else row["action_idx"],
                         row["action_idx"]))
            # Match by native action, not card id: identical offers can be separate actions.
            rationale_out["choices"] = choices
            if policy_conflict:
                rationale_out["policy_conflict"] = {
                    "conflict": True,
                    "reason": (policy_audit or {}).get("alignment_reason", "external_top_conflict"),
                    "message": (policy_audit or {}).get("alignment_note", ""),
                    "local_top_action_idx": top_action_idx,
                    "external_top_action_idx": (policy_audit or {}).get("external_top_action_idx"),
                }
            else:
                for choice in choices:
                    pair = build_reward_comparison(state, choices, radar_eng, lang, policy_out,
                                                   focus_action=choice["action_idx"])
                    if pair:
                        choice["comparison"] = pair
                default = build_reward_comparison(state, choices, radar_eng, lang, policy_out)
                if default:
                    rationale_out["comparison"] = default
            history = accuracy_history(state, choices, lang)
            if history:
                rationale_out["pick_history"] = history
            if include_wishlist:
                rationale_out["wish_preview"] = build_wish_preview(
                    state, radar_out, choices, cf_results, radar_eng, header.get("wish_pool"), lang)
            rationale_out["policy_flips"] = flips
            rationale_out["advisor_view"] = build_advisor_choice_views(
                state, choices, radar_eng, lang, policy_out, flips, pick_history=history
            )
            if deferred is not None:
                _orig_deferred = deferred

                def _deferred_with_view(cancelled=None):
                    upd = _orig_deferred(cancelled)
                    if "policy_flips" in upd:
                        upd["advisor_view"] = build_advisor_choice_views(
                            state, choices, radar_eng, lang, policy_out, upd["policy_flips"], pick_history=history
                        )
                    return upd

                deferred = _deferred_with_view

        if not is_combat:
            rationale_out["divergence_explain"] = build_divergence_explanation(
                kind_name=kind_name,
                state=state,
                policy_out=policy_out,
                cf_results=cf_results,
                radar_out=radar_out,
                v2_out=v2_out,
                choices=rationale_out.get("choices"),
                lang=lang,
            )

        # 6. Option-A Zero-Weight Combat Dominance Alerts (normal combat turn screens only)
        alerts_out: list[dict[str, Any]] = []
        if is_combat_turn:
            snap = extract_combat_dominance_snapshot(frame, self.vocab, radar_eng.builder, top_action_idx)
            alerts_out = check_combat_dominance(
                snap,
                lang=lang,
                card_name_fn=lambda cid: radar_eng.card_label(cid, 0, lang=lang),
                potion_name_fn=lambda pid: radar_eng.potion_label(pid, lang=lang),
            )

        policy_sig = (
            f"{policy_out.get('model_file', '')}:{(policy_audit or {}).get('model_sha256', '')[:12]}"
            if policy_out.get("mounted")
            else "unmounted"
        )
        pol_net = (
            self.policy.engine.model.net
            if (self.policy is not None and self.policy.engine is not None and getattr(self.policy.engine, "model", None) is not None)
            else None
        )

        # T18-A: Cross-version Map '?' PMNO Blindspot Guardrail (2-frame exact protocol expansion + Slot-3 LoRA)
        guard_deltas: dict[int, float] = {}
        wb_mg: dict[str, Any] | None = None
        if kind_name == "MAP" and policy_out.get("mounted") and not policy_conflict:
            mg_cache_key = (gid, policy_sig, frame_fp, lang)
            if self._map_guardrail_cache is not None and self._map_guardrail_cache[0] == mg_cache_key:
                wb_mg = dict(self._map_guardrail_cache[1])
            else:
                defer_2f = bool(deferred is not None and header.get("defer_attribution", False))
                wb_mg = self.whitebox.evaluate_map_pmno_guardrail(
                    char_name=char_name,
                    kind_name=kind_name,
                    frame=frame,
                    state=state,
                    vocab=self.vocab,
                    pol_res=pol_res,
                    policy_out=policy_out,
                    whitebox_out=whitebox_out,
                    action_labels=action_labels,
                    score_2frames_fn=(
                        (lambda ra, rb: self.policy.score_2frames_isolated(gid, ra, rb))
                        if self.policy is not None
                        else None
                    ),
                    run_2frame_expansion=(not defer_2f),
                    lang=lang,
                )
                if wb_mg is not None and wb_mg.get("mode") == "protocol_2frame_exact":
                    self._map_guardrail_cache = (mg_cache_key, dict(wb_mg))
                elif (
                    wb_mg is not None
                    and defer_2f
                    and float(wb_mg.get("max_unknown_p_fight", 0.0)) >= float(wb_mg.get("gate_pmno_min", 0.35))
                    and self.policy is not None
                ):
                    _orig_def_mg = deferred
                    _wb_snap = dict(whitebox_out)

                    def _deferred_with_map_guardrail(cancelled=None):
                        upd = dict(_orig_def_mg(cancelled) or {})
                        if cancelled is not None and cancelled():
                            return upd
                        mg_full = self.whitebox.evaluate_map_pmno_guardrail(
                            char_name=char_name,
                            kind_name=kind_name,
                            frame=frame,
                            state=state,
                            vocab=self.vocab,
                            pol_res=pol_res,
                            policy_out=policy_out,
                            whitebox_out=_wb_snap,
                            action_labels=action_labels,
                            score_2frames_fn=(
                                (lambda ra, rb: self.policy.score_2frames_isolated(gid, ra, rb))
                                if self.policy is not None
                                else None
                            ),
                            run_2frame_expansion=True,
                            lang=lang,
                        )
                        if mg_full is not None:
                            if mg_full.get("mode") == "protocol_2frame_exact":
                                self._map_guardrail_cache = (mg_cache_key, dict(mg_full))
                            upd["map_guardrail"] = mg_full
                            wb_next = {**whitebox_out, "map_guardrail": mg_full}
                            if wb_next.get("active"):
                                g_del_2f = (
                                    {int(k): float(v) for k, v in (mg_full.get("logit_deltas") or {}).items()}
                                    if mg_full.get("guardrail_triggered")
                                    else None
                                )
                                dl_2f = self.whitebox.compute_decision_ledger_and_personas(
                                    char_name=char_name,
                                    kind_name=kind_name,
                                    in_combat=False,
                                    whitebox_out=wb_next,
                                    pol_res=pol_res,
                                    policy_out=policy_out,
                                    action_labels=action_labels,
                                    policy_net=pol_net,
                                    lang=lang,
                                    guardrail_logit_deltas=g_del_2f,
                                )
                                if dl_2f is not None:
                                    wb_next["decision_ledger"] = dl_2f
                                    upd["whitebox_ledger"] = dl_2f
                            upd["_whitebox_override"] = wb_next
                        return upd

                    deferred = _deferred_with_map_guardrail
            if wb_mg is not None:
                whitebox_out["map_guardrail"] = wb_mg
                rationale_out["map_guardrail"] = wb_mg
                if wb_mg.get("guardrail_triggered"):
                    guard_deltas = {int(k): float(v) for k, v in (wb_mg.get("logit_deltas") or {}).items()}

        if whitebox_out.get("active"):
            # T18-B: De-confounded High-P(Win) Combat Micro HP-Saving Tip (strictly gated on COMBAT + P(Win)>=0.85 + IRONCLAD)
            if is_combat_turn and kind_name == "COMBAT":
                def _dom_clean(cand_ai: int) -> bool:
                    try:
                        c_snap = extract_combat_dominance_snapshot(frame, self.vocab, radar_eng.builder, int(cand_ai))
                        if not c_snap.get("top_action"):
                            return False
                        c_alerts = check_combat_dominance(c_snap, lang="en")
                        return len(c_alerts) == 0
                    except Exception:
                        return True

                wb_cm = self.whitebox.evaluate_combat_micro_tip(
                    char_name=char_name,
                    kind_name=kind_name,
                    whitebox_out=whitebox_out,
                    pol_res=pol_res,
                    policy_out=policy_out,
                    action_labels=action_labels,
                    dominance_ok_fn=_dom_clean,
                    lang=lang,
                )
                if wb_cm is not None:
                    whitebox_out["combat_micro_tip"] = wb_cm
                    rationale_out["combat_micro_tip"] = wb_cm
                    if wb_cm.get("tip_triggered"):
                        guard_deltas = {int(k): float(v) for k, v in (wb_cm.get("logit_deltas") or {}).items()}

            wb_ledger = self.whitebox.compute_decision_ledger_and_personas(
                char_name=char_name,
                kind_name=kind_name,
                in_combat=bool(is_combat or int(frame.gvals[G.IN_COMBAT]) != 0),
                whitebox_out=whitebox_out,
                pol_res=pol_res,
                policy_out=policy_out,
                action_labels=action_labels,
                policy_net=pol_net,
                lang=lang,
                guardrail_logit_deltas=guard_deltas or None,
            )
            if wb_ledger is not None:
                whitebox_out["decision_ledger"] = wb_ledger
                rationale_out["whitebox_ledger"] = wb_ledger
            wb_arch, wb_relic = self.whitebox.evaluate_archetype_and_relic_resonance(
                char_name=char_name,
                kind_name=kind_name,
                frame=frame,
                state=state,
                vocab=self.vocab,
                whitebox_out=whitebox_out,
                pol_res=pol_res,
                radar_eng=radar_eng,
                cf_candidates=cf_candidates,
                action_labels=action_labels,
                lang=lang,
            )
            if wb_arch is not None:
                whitebox_out["archetype_eval"] = wb_arch
            if wb_relic is not None:
                whitebox_out["relic_eval"] = wb_relic
            if not is_combat and cf_candidates:
                wb_offer_syn = self.whitebox.compute_offer_synergy_matches(
                    char_name=char_name,
                    state=state,
                    whitebox_out=whitebox_out,
                    cf_candidates=cf_candidates,
                    radar_eng=radar_eng,
                    lang=lang,
                    max_partners=3,
                )
                if wb_offer_syn is not None:
                    whitebox_out["offer_synergy"] = wb_offer_syn
            elig_arch_ids = (
                frozenset(
                    str(a.get("archetype_id"))
                    for a in (wb_arch.get("top_archetypes") or ())
                    if isinstance(a, dict) and a.get("archetype_id")
                )
                if (isinstance(wb_arch, dict) and not wb_arch.get("is_undetermined_starter"))
                else frozenset()
            )
            wb_sae = self.whitebox.evaluate_sae_indicators(
                char_name=char_name,
                whitebox_out=whitebox_out,
                pol_res=pol_res,
                lang=lang,
                max_strip_badges=2,
                state=state,
                eligible_archetype_ids=elig_arch_ids if wb_arch is not None else None,
            )
            if wb_sae is not None:
                whitebox_out["sae_indicators"] = wb_sae
            if wishlist_wire is not None:
                wb_puzzle = self.whitebox.compute_wishlist_synergy_puzzle(
                    char_name=char_name,
                    state=state,
                    whitebox_out=whitebox_out,
                    radar_eng=radar_eng,
                    lang=lang,
                    top_k=3,
                )
                if wb_puzzle is not None:
                    wishlist_wire["whitebox_puzzle"] = wb_puzzle
                    whitebox_out["wishlist_puzzle"] = wb_puzzle
                if wb_arch is not None:
                    wishlist_wire["whitebox_archetype"] = wb_arch
                if wb_relic is not None:
                    wishlist_wire["whitebox_relic_eval"] = wb_relic
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        response = {
            "ok": True,
            "id": req_id,
            "game": gid,
            "lang": lang,
            "screen_kind": kind_name,
            "binding": {
                "game": gid,
                "id": req_id,
                "screen_kind": kind_name,
                "frame_fingerprint": frame_fp,
                "policy_signature": policy_sig,
                "action_count": int(frame.n_actions),
                "action_keys": [it["semantic_key"] for it in action_identities],
            },
            "combat": visible_combat(frame, self.vocab, radar_eng, lang, raw_state) if is_combat_turn else None,
            "wish_upgrades": upgrade_targets(radar_eng, state, v2_out.get("rest"), lang),
            "slots": self.slot_info(),
            "policy": policy_out,
            "radar": radar_out,
            "deck_radar_5d": deck_radar_5d_out,
            "rationale": rationale_out,
            "wishlist": wishlist_wire,
            "v2": v2_out,
            "whitebox": whitebox_out,
            "alerts": alerts_out,
            "latency_ms": lat_ms,
            "attribution_pending": deferred is not None,
        }
        if deferred is not None:
            self._pending_attr[threading.current_thread()] = ((gid, req_id), response, deferred, self.policy.engine.model)
        self._last_infer_ctx[gid] = {
            "screen_kind": kind_name,
            "raw_bytes": bytes(frame_bytes) if frame_bytes else b"",
            "pol_res": pol_res,
            "action_labels": list(action_labels),
            "radar_eng": radar_eng,
        }
        try:
            self._recap.observe_frame(
                game_id=gid,
                screen_kind=kind_name,
                state=raw_state,
                raw_bytes=bytes(frame_bytes) if frame_bytes else b"",
                action_labels=action_labels,
                prev_action=int(header.get("prev_action", -1)),
                policy_out=policy_out,
                combat_out=response.get("combat"),
                ablation_out=rationale_out.get("ablation"),
                radar_summary=radar_out.get("player_summary"),
                whitebox_out=whitebox_out,
            )
        except Exception:
            pass
        return response


def build_divergence_explanation(
    kind_name: str,
    state: dict[str, Any],
    policy_out: dict[str, Any],
    cf_results: list[dict[str, Any]],
    radar_out: dict[str, Any],
    v2_out: dict[str, Any],
    lang: str = "zh",
    choices: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Compare the local policy action against the reference, without inferring motives.

    Strictly evidence-grounded: only cites verified deltas (act Δ breakdown, Act-3 pass Δ, 2nd-order synergy lamp,
    macro/delayed ledger, exact turn-1 draw math, or route DP stats) present in the current frame.
    """
    is_en = normalize_lang(lang) == "en"
    act_floor = int(state.get("act_floor", 1))
    w_el_pct = 35 if act_floor >= 12 else 60
    w_bo_pct = 100 - w_el_pct
    formula_note = (
        f"Δ Act Eq.Loss = weighted change across current-act Elites ({w_el_pct}%) + Act Boss ({w_bo_pct}%) "
        f"[death=100, survival=avg HP lost]. Negative means lower modeled loss."
        if is_en
        else f"本幕综合风险分变化按精英 {w_el_pct}% 与 Boss {w_bo_pct}% 加权，死亡计 100 分，生还计损血"
        f"（暴毙按100分计，存活按均掉血计）；负值越低代表眼前越稳、省血/降暴毙越多，正值表示预计战损增加。"
    )

    mounted = bool(policy_out.get("mounted"))
    pol_cands = policy_out.get("candidates") or []
    pol_top = pol_cands[0] if (mounted and pol_cands) else None

    # ---- Case 1: MAP route comparison (Policy Top-1 branch vs Route DP recommended branch) ----
    if kind_name == "MAP":
        mr = (v2_out or {}).get("map_routes") or {}
        branches = mr.get("branches") or []
        if not branches:
            return None
        rec_key = str(mr.get("recommended_branch_key", ""))
        dp_br = next((b for b in branches if b.get("is_recommended") or str(b.get("key", "")) == rec_key), branches[0])
        if pol_top is not None:
            top_ai = int(pol_top.get("action_idx", -1))
            pol_br = next((b for b in branches if int(b.get("action_idx", -2)) == top_ai), None)
            if pol_br is not None:
                p1 = float(pol_top.get("prob", 0.0)) * 100.0
                if pol_br is dp_br or str(pol_br.get("key", "")) == str(dp_br.get("key", "")):
                    return {
                        "status": "aligned",
                        "diverged": False,
                        "headline": (
                            f"Aligned: Whole-run policy ({p1:.0f}%) & Route DP both pick {pol_br.get('label', '')}"
                            if is_en
                            else f"✓ 一致推荐：整局主策略（{p1:.0f}%）与路线 DP 均选 {pol_br.get('label', '')}"
                        ),
                        "detail": (
                            f"Door {pol_br.get('expected_boss_door_hp', 0):.0f} HP, wipe {float(pol_br.get('route_wipe_prob', 0))*100:.0f}%. "
                            f"Matching choices do not establish a win-rate gain."
                            if is_en
                            else f"门前期望 {pol_br.get('expected_boss_door_hp', 0):.0f} 血、道中翻车 {float(pol_br.get('route_wipe_prob', 0))*100:.0f}%；两者选路一致，不能据此推断胜率提升。"
                        ),
                        "formula_note": formula_note,
                    }
                hp_p = float(pol_br.get("expected_boss_door_hp", 0.0))
                hp_d = float(dp_br.get("expected_boss_door_hp", 0.0))
                wp_p = float(pol_br.get("route_wipe_prob", 0.0)) * 100.0
                wp_d = float(dp_br.get("route_wipe_prob", 0.0)) * 100.0
                el_p = (pol_br.get("elites_range") or [0, 0])[1]
                el_d = (dp_br.get("elites_range") or [0, 0])[1]
                reasons: list[str] = []
                if el_p > el_d:
                    reasons.append(
                        f"The policy route allows up to {el_p} elites vs {el_d} on the DP route. Actual encounters can differ."
                        if is_en
                        else f"策略路线最多可打 {el_p} 个精英，路线 DP 最多 {el_d} 个。实际要看后续分叉。"
                    )
                elif hp_d > hp_p + 4.0 or wp_d + 3.0 < wp_p:
                    reasons.append(
                        f"Route DP prioritizes safer Boss-door HP ({hp_d:.0f} HP / {wp_d:.0f}% wipe vs {hp_p:.0f} HP / {wp_p:.0f}%)"
                        if is_en
                        else f"路线 DP 更偏稳妥保血（门前 {hp_d:.0f} 血/翻车 {wp_d:.0f}% vs {hp_p:.0f} 血/翻车 {wp_p:.0f}%）"
                    )
                if not reasons:
                    reasons.append(
                        f"The route model compares HP and wipe risk. The reason for the policy choice is unknown."
                        if is_en
                        else "路线 DP 侧重本幕门前血量与道中翻车率。当前对照不足以解释策略为何选另一条路。"
                    )
                return {
                    "status": "diverged",
                    "diverged": True,
                    "headline": (
                        f"Why different? Policy {pol_br.get('label', '')} ({p1:.0f}%) vs Route DP {dp_br.get('label', '')}"
                        if is_en
                        else f"⇄ 为什么推荐不同？主策略选 {pol_br.get('label', '')}({p1:.0f}%) vs 路线 DP 选 {dp_br.get('label', '')}"
                    ),
                    "detail": (" · " if is_en else "；").join(reasons),
                    "formula_note": formula_note,
                }
        return {
            "status": "pure_coach_scope",
            "diverged": False,
            "headline": (
                "Route DP vs SpireAdvisor scope"
                if is_en
                else "ℹ 路线推荐口径说明（与 SpireAdvisor 对比）"
            ),
            "detail": (
                "Route DP ranks branches by Boss-door HP and wipe risk with the current deck. No matched policy route."
                if is_en
                else "路线 DP 按当前牌组的门前血量与翻车率排序。当前没有可核对的策略路线。"
            ),
            "formula_note": formula_note,
        }

    # ---- Case 2: Card Reward / Card Select / Shop / Rest / Event ----
    non_map_cfs = [c for c in (cf_results or []) if c.get("edit_kind") not in ("map_route", "noop", "delayed_event_option")]
    if not non_map_cfs:
        return None

    # Only compare genuinely scored edits. Do not silently give unmodeled
    # options, duplicate card actions or incomparable upgrade levels a zero.
    non_map_cfs = [c for c in non_map_cfs if not c.get("model_level_capped")
                   and isinstance(c.get("delta_weighted_risk"), (int, float))
                   and np.isfinite(c["delta_weighted_risk"])]
    if not non_map_cfs:
        return None
    radar_best = min(non_map_cfs, key=lambda c: c["delta_weighted_risk"])
    dr_r = float(radar_best.get("delta_weighted_risk", 0.0))
    rad_lbl = str(radar_best.get("label", ""))

    def _cf_a3_delta_pp(c: dict[str, Any]) -> float:
        a3 = c.get("act3_endgame_after")
        if isinstance(a3, dict) and a3.get("delta_mean_pass_cur") is not None:
            return float(a3["delta_mean_pass_cur"]) * 100.0
        if c.get("delta_act3_pass") is not None:
            return float(c["delta_act3_pass"]) * 100.0
        return 0.0

    def _cf_breakdown_short(c: dict[str, Any]) -> str:
        rb = c.get("risk_breakdown")
        if not isinstance(rb, dict):
            return ""
        de = float(rb.get("delta_elite_risk", 0.0))
        db = float(rb.get("delta_boss_risk", 0.0))
        return f"El {de:+.1f}/Boss {db:+.1f}" if is_en else f"精英{de:+.1f}/Boss{db:+.1f}"

    a3_best = max(non_map_cfs, key=_cf_a3_delta_pp)
    da3_best = _cf_a3_delta_pp(a3_best)
    da3_r = _cf_a3_delta_pp(radar_best)
    if pol_top is not None:
        ai = int(pol_top.get("action_idx", -1))
        label = str(pol_top.get("label", ""))
        match = next((c for c in non_map_cfs if int(c.get("action_idx", -2)) == ai), None)
        choice = next((row for row in choices or [] if row["action_idx"] == ai), None)
        if match is None and choice and choice.get("cf_key"):
            match = next((c for c in non_map_cfs if c.get("key") == choice["cf_key"]), None)
        skipped = bool(choice and choice["kind"] == "skip")
        aligned = match is not None and match["delta_weighted_risk"] == dr_r
        headline = (f"Policy: {label} · lowest modeled loss: {rad_lbl}" if is_en
                    else f"策略选「{label}」 · 已估计选项中「{rad_lbl}」短线损失最低")
        if skipped:
            detail = ("Skipping keeps the deck unchanged. The least costly modeled pick only compares immediate fights. "
                      "This cannot establish a long-term preference." if is_en else
                      "跳过保留原牌组。风险分最低只比较拿牌后的当前对局，无法据此判断整局收益。")
        elif match is None:
            detail = ("No comparable combat estimate for the policy choice. Its motive is unknown."
                      if is_en else "策略所选动作没有可比的单战估计，无法据此推断选它的动机。")
        else:
            gap = float(match["delta_weighted_risk"]) - dr_r
            diff = _cf_a3_delta_pp(match) - da3_r
            detail = (f"Difference in immediate loss: {gap:+.1f}. This does not establish run win rates."
                      if is_en else f"当前风险分相差 {gap:+.1f}。动作概率只表示策略偏好，长期胜率差异未确认。")
            if abs(diff) >= 2:
                detail += (f" Act 3 direct fight pass difference: {diff:+.1f} pp."
                           if is_en else f" 用当前牌组直打三层 Boss 的通过率估计相差 {diff:+.1f} 个百分点。")
        return {"status": "aligned" if aligned else ("unmodeled" if match is None else "diverged"),
                "diverged": not aligned and (match is not None or (kind_name == "CARD_REWARD" and dr_r < -1.0 and skipped)),
                "headline": headline, "detail": detail, "formula_note": formula_note}

    split = a3_best is not radar_best and da3_best - da3_r >= 3.0
    other = str(a3_best.get("label", ""))
    headline = (("Different fights favor different choices" if is_en else "两组对局的优势选项不同")
                if split else ("Short-term comparison only" if is_en else "仅比较当前战斗压力"))
    detail = ((f"This act: {rad_lbl}. Act 3 direct combat: {other}. " if is_en
               else f"本幕直打偏向「{rad_lbl}」，三层直打偏向「{other}」。") if split else "")
    detail += ("SpireAdvisor preferences cannot be inferred without the policy." if is_en
               else "未挂载策略，无法据此推断 SpireAdvisor 会选哪项。")
    return {"status": "horizon_split" if split else "pure_coach_scope", "diverged": split,
            "headline": headline, "detail": detail, "formula_note": formula_note}


class _ThreadedTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def _make_handler(runtime: SpireLensRuntime):
    class _Handler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            sock: socket.socket = self.request
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            while True:
                try:
                    raw = read_message(sock)
                    if raw is None:
                        break
                    hdr, fbytes = decode_request(raw)
                    # The client queues an in-band cancellation only when a newer
                    # decision supersedes the old one. Do not consume the next packet.
                    cancelled = (lambda: bool(select.select([sock], [], [], 0)[0])) if hdr.get("op") == "attribution" else None
                    resp = runtime.handle_request(hdr, fbytes, cancelled=cancelled)
                except WireError as exc:
                    resp = {"ok": False, "error": f"WireError: {exc}"}
                    try:
                        write_message(sock, encode_response(resp))
                    except Exception:
                        pass
                    break
                except Exception as exc:
                    resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                write_message(sock, encode_response(resp))

    return _Handler


def _start_parent_watchdog(parent_pid: int) -> None:
    """Daemon thread that exits immediately if the launching game process terminates."""
    if parent_pid <= 0:
        return

    def _is_alive_win(pid: int) -> bool:
        import ctypes
        SYNCHRONIZE = 0x00100000
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        h = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not h:
            return False
        try:
            exit_code = ctypes.c_ulong(0)
            ok = ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(exit_code))
            return bool(ok and exit_code.value == 259)  # STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(h)

    def _is_alive_posix(pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    check = _is_alive_win if os.name == "nt" else _is_alive_posix

    def _loop() -> None:
        while True:
            time.sleep(2.0)
            if not check(parent_pid):
                print(f"[SpireLens] Parent pid={parent_pid} exited; shutting down cleanly.", flush=True)
                os._exit(0)

    threading.Thread(target=_loop, daemon=True, name="parent-watchdog").start()


def main():
    ap = argparse.ArgumentParser(description="SpireLens Standalone Dual-Slot Interpretability Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=47820)
    ap.add_argument("--vocab-dir", default=str(SERVER_DIR.parent / "vocab"))
    default_radar = SERVER_DIR.parent / "models" / "RadarNet_v21_IRONCLAD.pt"
    if not default_radar.is_file():
        default_radar = SERVER_DIR.parent / "models" / "RadarNet_v20_IRONCLAD.pt"
    if not default_radar.is_file():
        default_radar = SERVER_DIR.parent / "models" / "RadarNet_v12_best.pt"
    if not default_radar.is_file():
        default_radar = SERVER_DIR.parent / "models" / "RadarNet_v11_best.pt"
    ap.add_argument(
        "--radar-weights",
        default=str(default_radar),
        help="Comma-separated path(s) to independent RadarNet checkpoint(s) (Slot 2).",
    )
    ap.add_argument(
        "--policy-weights",
        default="",
        help="Optional path to Slot-1 SpireNet checkpoint file or models directory (omit for Pure-Coach Mode).",
    )
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--policy-device", default="auto", help="Device for optional Slot-1 policy (default: auto = cuda if available else cpu).")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--parent-pid", type=int, default=0)
    args = ap.parse_args()

    _start_parent_watchdog(args.parent_pid)
    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(args.threads))

    radar_paths = [Path(p.strip()) for p in args.radar_weights.split(",") if p.strip()]
    policy_path = Path(args.policy_weights) if args.policy_weights.strip() else None

    runtime = SpireLensRuntime(
        vocab_dir=Path(args.vocab_dir),
        radar_ckpts=radar_paths,
        policy_ckpt=policy_path,
        device=args.device,
        policy_device=args.policy_device,
        num_threads=args.threads,
    )
    with _ThreadedTCPServer((args.host, args.port), _make_handler(runtime)) as srv:
        print("[SL_STAGE] READY", flush=True)
        print(f"[SpireLens] Ready on {args.host}:{args.port} | {runtime.slot_info()}", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            print("[SpireLens] Shutting down cleanly.", flush=True)


if __name__ == "__main__":
    main()
