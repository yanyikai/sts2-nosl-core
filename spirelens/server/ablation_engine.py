"""Unified schema-validated counterfactual ablation engine across all STS2 decision screens.

Architecture:
  1. VerifiedReplayScorer: replays every mutated frame through an isolated shadow
     AdvisorEngine (PublicHistory + CycleBan + UXGuard), verifies baseline exactness
     (<= 1e-4 logit diff), uses sort=False batching (no cross-bucket swap), and
     single-frame verifies every reported policy flip or continuous boundary.
  2. binary_search_threshold: adaptive O(log N) discrete boundary search for HP,
     Gold, Shop Price, Event VARS, and Combat incoming damage / enemy HP.
  3. evaluate_probes_with_beam2: orthogonal single-factor probes with optional
     equal-deck-size neutral controls (delta_net = delta_probe - delta_ctrl) plus
     Beam-2 minimal 2-factor combination search when single factors stay locked.
  4. Screen-specific drivers (CardReward, Shop, Event, Map, Rest, CardSelect, Combat)
     share one uniform, honest output schema distinguishing:
       - flipped_single: verified single-condition flip
       - flipped_combo: verified minimal 2-condition flip
       - no_flip_observed: no switch seen in the sampled conditions
       - unavailable: no usable intervention or an unverified switch
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from advisor_explain import extract_action_identities
from frame_mutator import (
    add_deck_cards,
    add_owned_potion,
    clear_owned_potions,
    exclude_card_select_action,
    load_card_catalog,
    mutate_boss_encounter,
    mutate_combat_state,
    mutate_map_node_type,
    mutate_max_energy,
    mutate_option_var,
    mutate_seat_gold,
    mutate_seat_hp,
    rebuild_shop_legality,
    remove_deck_card_by_id,
    remove_deck_cards,
    remove_relic_by_id,
    remove_relic_row,
    replace_basic_deck_cards,
    replace_deck_cards,
    simulate_shop_purchase,
    upgrade_card_row,
)
from radar_engine import ACT_ENCOUNTERS, ENCOUNTER_ZH
from spire.proto import Frame, parse_frame
from spire.schema import (
    ActionCol,
    CardCol,
    CreatureCol,
    CreatureKind,
    G,
    IntentCol,
    ItemZone,
    Kind,
    MapEdgeCol,
    MapNodeCol,
    N_TABLES,
    OptionCol,
    OptionFlag,
    OptionKind,
    PotionCol,
    RelicCol,
    SeatCol,
    Table,
    VarCol,
    Verb,
    Zone,
)

log = logging.getLogger("spirelens.ablation")

_BATCH_CHUNK = 64
_DEFAULT_TIME_LIMIT = 7.5
_DEFAULT_CPU_TIME_LIMIT = 9.0
_MAX_VERIFY_FLIPS = 6
_MAX_STAGE2_ESCALATE = 3


def default_time_limit_for_slot(slot: Any, *, is_shop: bool = False) -> float:
    """Return device-aware ablation time budget so both CUDA and pure CPU complete 100% exhaustive pool+deck scans."""
    eng = getattr(slot, "engine", None)
    dev_type = getattr(getattr(getattr(eng, "model", None), "device", None), "type", "cpu")
    if str(dev_type).lower() == "cuda":
        return 13.5 if is_shop else _DEFAULT_TIME_LIMIT
    return 14.0 if is_shop else _DEFAULT_CPU_TIME_LIMIT

# High-frequency archetype anchor cards per character & mechanism tag (verified against v0.114.0 catalog)
ARCHETYPE_ANCHORS: dict[str, dict[str, list[str]]] = {
    "IRONCLAD": {
        "exhaust": ["TRUE_GRIT", "BURNING_PACT", "FEEL_NO_PAIN"],
        "strength": ["INFLAME", "DEMON_FORM", "RUPTURE"],
        "block": ["SHRUG_IT_OFF", "FLAME_BARRIER", "IMPERVIOUS"],
        "attack": ["POMMEL_STRIKE", "ANGER", "UPPERCUT"],
        "vuln": ["BASH", "UPPERCUT", "SHOCKWAVE"],
        "draw": ["POMMEL_STRIKE", "BATTLE_TRANCE", "SHRUG_IT_OFF"],
        "control": ["STRIKE_IRONCLAD", "DEFEND_IRONCLAD"],
    },
    "SILENT": {
        "shiv": ["CLOAK_AND_DAGGER", "BLADE_DANCE", "INFINITE_BLADES"],
        "poison": ["DEADLY_POISON", "POISONED_STAB", "NOXIOUS_FUMES"],
        "discard": ["ACROBATICS", "PREPARED", "DAGGER_THROW"],
        "block": ["BACKFLIP", "FOOTWORK", "PIERCING_WAIL"],
        "attack": ["POISONED_STAB", "DAGGER_THROW", "SLICE"],
        "draw": ["ACROBATICS", "BACKFLIP", "PREPARED"],
        "control": ["STRIKE_SILENT", "DEFEND_SILENT"],
    },
    "DEFECT": {
        "frost": ["COOLHEADED", "COLD_SNAP", "GLACIER"],
        "lightning": ["BALL_LIGHTNING", "ZAP", "TEMPEST"],
        "focus": ["DEFRAGMENT", "CAPACITOR", "LOOP"],
        "block": ["CHARGE_BATTERY", "COOLHEADED", "GLACIER"],
        "attack": ["COLD_SNAP", "BALL_LIGHTNING", "COMPILE_DRIVER"],
        "draw": ["COOLHEADED", "COMPILE_DRIVER", "SKIM"],
        "control": ["STRIKE_DEFECT", "DEFEND_DEFECT"],
    },
    "REGENT": {
        "stars": ["GATHER_LIGHT", "PHOTON_CUT", "GLIMMER"],
        "forge": ["VENERATE", "KNOW_THY_PLACE", "PHOTON_CUT"],
        "block": ["CLOAK_OF_STARS", "GLITTERSTREAM", "GATHER_LIGHT"],
        "attack": ["COLLISION_COURSE", "PHOTON_CUT", "GAMMA_BLAST"],
        "draw": ["GLIMMER", "PHOTON_CUT", "COSMIC_INDIFFERENCE"],
        "control": ["STRIKE_REGENT", "DEFEND_REGENT"],
    },
    "NECROBINDER": {
        "doom": ["PUTREFY", "REAP", "DEATHS_DOOR"],
        "osty": ["DEFY", "BODYGUARD", "UNLEASH"],
        "block": ["DEFY", "GRAVE_WARDEN", "AFTERLIFE"],
        "attack": ["GRAVEBLAST", "REAP", "INVOKE"],
        "draw": ["INVOKE", "DANSE_MACABRE", "DELAY"],
        "control": ["STRIKE_NECROBINDER", "DEFEND_NECROBINDER"],
    },
    "FOOL": {
        "ki": ["KI_WHIP", "KI_CHANT", "KI_REST"],
        "cho": ["CHO_LIMBS", "CHO_KI", "CHO_READY"],
        "block": ["KI_REST", "DEEP_STRETCH", "CHO_READY"],
        "attack": ["KI_WHIP", "CHO_LIMBS", "KI_HOP"],
        "draw": ["DEEP_STRETCH", "KI_CHANT", "CHO_KI"],
        "control": ["STRIKE_FOOL", "DEFEND_FOOL"],
    },
}

DEFAULT_COMBAT_POTIONS = ("BLOCK_POTION", "FIRE_POTION", "STRENGTH_POTION")

STARTER_RELICS = frozenset({
    "BURNING_BLOOD",
    "RING_OF_THE_SNAKE",
    "CRACKED_CORE",
    "DIVINE_RIGHT",
    "BOUND_PHYLACTERY",
    "BOUNCING_CAP",
})

STARTER_NON_STRIKE_CARDS = frozenset({
    "BASH",
    "NEUTRALIZE",
    "SURVIVOR",
    "ZAP",
    "DUALCAST",
    "FALLING_STAR",
    "VENERATE",
    "BODYGUARD",
    "UNLEASH",
    "FOOLISH_SHOT",
})

UNREMOVABLE_CARDS = frozenset({
    "ASCENDERS_BANE",
    "CURSE_OF_THE_BELL",
    "ENTHRALLED",
    "FOLLY",
    "FORBIDDEN_GRIMOIRE",
    "GREED",
    "BAD_LUCK",
})

_ETERNAL_KEYWORD_BIT = 1 << 6
_DOSE_ESCALATE_LOGIT = -0.08


def frame_cache_key(frame: Frame) -> tuple[Any, ...]:
    """Exact tokenizer-invariant content key across all 16 v1 tables + public/calc trailers."""
    return (
        frame.gvals,
        tuple(bytes(frame.table(t)) for t in range(N_TABLES)),
        bytes(frame.struct_refs) if frame.sr_rows >= 0 and frame.struct_refs is not None else None,
        frame.pub_hash,
        frame.c5_hash,
        frame.c6_hash,
        frame.fc_hash,
        frame.cc_hash,
    )


@dataclass
class ScoredFrame:
    raw_bytes: bytes
    frame: Frame
    raw_logits: np.ndarray          # shape (n_actions,)
    probs: np.ndarray               # shape (n_actions,)
    banned: set[int]
    ranked: list[tuple[int, float]] # [(row, prob), ...] unbanned sorted desc
    identities: list[dict[str, Any]]
    key_to_row: dict[str, int]
    row_to_key: dict[int, str]

    @property
    def top_row(self) -> int:
        return self.ranked[0][0] if self.ranked else 0

    @property
    def top_key(self) -> str:
        return self.row_to_key.get(self.top_row, "")

    @property
    def top_prob(self) -> float:
        return self.ranked[0][1] if self.ranked else 0.0


@dataclass
class ProbeCoverage:
    """Per request. A forward may score multiple points or recheck a previous point."""
    numeric_points: int = 0
    combinations: int = 0
    failed: int = 0
    unresolved: int = 0


class VerifiedReplayScorer:
    """Isolated shadow-session policy scorer with exact baseline verification and sort=False batching."""

    def __init__(
        self,
        slot: Any,
        game_id: str,
        base_bytes: bytes,
        pol_res: dict[str, Any] | None,
        *,
        time_limit: float = _DEFAULT_TIME_LIMIT,
        cancelled: Callable[[], bool] | None = None,
        shared_raw_cache: dict[Any, Any] | None = None,
    ) -> None:
        self.slot = slot
        self.game_id = game_id
        self.base_bytes = bytes(base_bytes)
        self.pol_res = pol_res
        self.cancelled = cancelled
        self.deadline = time.monotonic() + max(0.2, float(time_limit))
        self.n_forwards = 0
        self.n_cache_hits = 0
        self.coverage = ProbeCoverage()
        self.scan_stats: dict[str, int] = {
            "pool_cards_tested": 0,
            "deck_removes_tested": 0,
            "verified_add_flips": 0,
            "verified_remove_flips": 0,
            "batch_flip_candidates": 0,
            "unverified_extra_flips": 0,
        }
        self.replay_max_prob_err = 0.0
        self.replay_max_logit_err = 0.0
        self.ready = False
        self.unavailable_reason = ""

        self._engine = getattr(slot, "engine", None)
        self._lock = getattr(self._engine, "lock", None)
        self._shadow = None
        self._history = None
        self._cycle = None
        self._episode = None
        self._use_batched = False
        self._pending_shared_cache: dict[Any, Any] = shared_raw_cache if shared_raw_cache is not None else {}
        self._shared_cache: dict[Any, Any] | None = None
        self.vocab = None
        self.base_scored: ScoredFrame | None = None

    def check_budget(self) -> None:
        if time.monotonic() >= self.deadline or (self.cancelled is not None and self.cancelled()):
            raise TimeoutError("ablation_timeout")

    def open(self) -> bool:
        """Clone live session state and verify exact baseline reproduction. Must be called under engine.lock."""
        if self.slot is None or self._engine is None:
            self.unavailable_reason = "no_policy"
            return False
        if not self.pol_res or not self.pol_res.get("ok"):
            self.unavailable_reason = "no_committed_policy"
            return False
        live = self._engine.games.get(self.game_id)
        if live is None or live.pending_frame is None or live.last_response is None:
            self.unavailable_reason = "stale"
            return False
        if bytes(live.pending_frame.payload) != self.base_bytes:
            self.unavailable_reason = "stale"
            return False
        if self.pol_res.get("model_file") and self._engine.model.ckpt_path.name != self.pol_res.get("model_file"):
            self.unavailable_reason = "stale"
            return False

        self.vocab = self._engine.model.vocab
        origin = getattr(live, "frame_origin", None) or getattr(live, "reward_origin", None)
        if origin is not None:
            history, cycle, episode = origin
        else:
            history = live.history.fork() if live.history is not None else None
            cycle = live.cycle.fork() if live.cycle is not None else None
            ep = self._engine.ux_guard._ep.get(self.game_id)
            episode = ep.clone() if ep is not None else None

        self._history = history.fork() if history is not None else None
        self._cycle = cycle.fork() if cycle is not None else None
        self._episode = episode.clone() if episode is not None else None

        self._shadow = self.slot._infer.AdvisorEngine.from_loaded_model(
            self._engine.model,
            ux_guard=self._engine.ux_guard_enabled,
        )
        self._shadow.games[self.game_id] = self.slot._infer.GameTrackers(
            history=self._history.fork() if self._history is not None else None,
            cycle=self._cycle.fork() if self._cycle is not None else None,
        )
        if self._episode is not None:
            self._shadow.ux_guard._ep[self.game_id] = self._episode.clone()

        m = self._engine.model
        self._use_batched = (not m.tok.config.public_history)

        base_scored = self.score_single(self.base_bytes)
        self.base_scored = base_scored

        # Verify exact reproduction against live response
        live_acts = live.last_response.get("actions") or []
        if len(live_acts) != len(base_scored.raw_logits):
            self.unavailable_reason = "not_reproduced"
            return False
        live_by_row = {int(a["row"]): a for a in live_acts}
        max_p_err = 0.0
        max_l_err = 0.0
        for r in range(len(base_scored.raw_logits)):
            la = live_by_row.get(r)
            if la is None:
                self.unavailable_reason = "not_reproduced"
                return False
            if bool(la.get("banned")) != (r in base_scored.banned):
                self.unavailable_reason = "not_reproduced"
                return False
            max_p_err = max(max_p_err, abs(float(la["prob"]) - float(base_scored.probs[r])))
            if not la.get("banned") and math.isfinite(float(la.get("logit", 0.0))) and math.isfinite(float(base_scored.raw_logits[r])):
                max_l_err = max(max_l_err, abs(float(la["logit"]) - float(base_scored.raw_logits[r])))
        if max_p_err > 1e-4 or max_l_err > 1e-2:
            self.unavailable_reason = "not_reproduced"
            return False
        self.replay_max_prob_err = max_p_err
        self.replay_max_logit_err = max_l_err

        # Self-check batched scorer parity on CPU (reuse verification if already checked on same game+ckpt)
        batch_sig = (self.game_id, m.ckpt_path.name)
        if self._use_batched:
            if self._pending_shared_cache is not None and self._pending_shared_cache.get("__batched_verified__") == batch_sig:
                pass
            else:
                try:
                    tb = self.score_batch([self.base_bytes, self.base_bytes])[0]
                    b_perr = float(np.max(np.abs(tb.probs - base_scored.probs)))
                    tol = 1e-2 if m.device.type == "cuda" else 1e-4
                    if b_perr > tol or tb.banned != base_scored.banned:
                        self._use_batched = False
                    elif self._pending_shared_cache is not None:
                        self._pending_shared_cache["__batched_verified__"] = batch_sig
                except Exception:
                    self._use_batched = False

        if self._pending_shared_cache is not None:
            self._shared_cache = self._pending_shared_cache
            b_ckey = frame_cache_key(base_scored.frame)
            self._shared_cache[b_ckey] = {
                "raw_logits": base_scored.raw_logits.copy(),
                "probs": base_scored.probs.copy(),
                "banned": set(base_scored.banned),
                "single_verified": True,
            }

        self.ready = True
        return True

    def _build_scored(self, raw_bytes: bytes, frame: Frame, raw_logits: np.ndarray, probs: np.ndarray, banned: set[int]) -> ScoredFrame:
        ids = extract_action_identities(frame, self.vocab)
        key_to_row: dict[str, int] = {}
        row_to_key: dict[int, str] = {}
        for it in ids:
            r = int(it["row"])
            sk = str(it["semantic_key"])
            row_to_key[r] = sk
            key_to_row.setdefault(sk, r)
        ranked = [
            (r, float(probs[r]))
            for r in range(len(probs))
            if r not in banned
        ]
        ranked.sort(key=lambda x: (-x[1], -float(raw_logits[x[0]]), x[0]))
        return ScoredFrame(
            raw_bytes=raw_bytes,
            frame=frame,
            raw_logits=raw_logits,
            probs=probs,
            banned=banned,
            ranked=ranked,
            identities=ids,
            key_to_row=key_to_row,
            row_to_key=row_to_key,
        )

    def score_single(self, raw_bytes: bytes) -> ScoredFrame:
        self.check_budget()
        frame = parse_frame(raw_bytes, verify_hashes=True)
        ckey = frame_cache_key(frame) if self._shared_cache is not None else None
        if ckey is not None and self._shared_cache is not None:
            cached = self._shared_cache.get(ckey)
            if isinstance(cached, dict) and cached.get("single_verified") and len(cached["raw_logits"]) == int(frame.n_actions):
                self.n_cache_hits += 1
                return self._build_scored(
                    raw_bytes,
                    frame,
                    cached["raw_logits"].copy(),
                    cached["probs"].copy(),
                    set(cached["banned"]),
                )
        out = self._shadow.infer(req_id=1, game=self.game_id, frame_bytes=raw_bytes, peek=True)
        self.n_forwards += 1
        if not out.get("ok"):
            raise ValueError(f"shadow infer failed: {out.get('error')}")
        n_a = int(frame.n_actions)
        raw_logits = np.full(n_a, -np.inf, dtype=np.float64)
        probs = np.zeros(n_a, dtype=np.float64)
        banned: set[int] = set()
        for a in out.get("actions") or []:
            r = int(a["row"])
            if 0 <= r < n_a:
                raw_logits[r] = float(a.get("logit", -np.inf))
                probs[r] = float(a.get("prob", 0.0))
                if a.get("banned"):
                    banned.add(r)
        if ckey is not None and self._shared_cache is not None:
            self._shared_cache[ckey] = {
                "raw_logits": raw_logits.copy(),
                "probs": probs.copy(),
                "banned": set(banned),
                "single_verified": True,
            }
        return self._build_scored(raw_bytes, frame, raw_logits, probs, banned)

    def score_batch(self, raw_list: list[bytes]) -> list[ScoredFrame]:
        if not raw_list:
            return []
        if not self._use_batched:
            return [self.score_single(b) for b in raw_list]

        # Check shared cache first so already-evaluated frames take 0 forwards!
        results_by_pos: list[ScoredFrame | None] = [None] * len(raw_list)
        uncached_pos: list[int] = []
        uncached_raw: list[bytes] = []
        uncached_frames: list[Frame] = []
        uncached_keys: list[Any] = []

        for idx, rb in enumerate(raw_list):
            f_i = parse_frame(rb, verify_hashes=True)
            ckey = frame_cache_key(f_i) if self._shared_cache is not None else None
            if ckey is not None and self._shared_cache is not None:
                cached = self._shared_cache.get(ckey)
                if isinstance(cached, dict) and len(cached["raw_logits"]) == int(f_i.n_actions):
                    self.n_cache_hits += 1
                    results_by_pos[idx] = self._build_scored(
                        rb,
                        f_i,
                        cached["raw_logits"].copy(),
                        cached["probs"].copy(),
                        set(cached["banned"]),
                    )
                    continue
            uncached_pos.append(idx)
            uncached_raw.append(rb)
            uncached_frames.append(f_i)
            uncached_keys.append(ckey)

        if not uncached_raw:
            return [sc for sc in results_by_pos if sc is not None]
        if len(uncached_raw) == 1 and self._shared_cache is not None:
            # Single uncached frame: score_single gives single_verified=True for the same 1 forward!
            results_by_pos[uncached_pos[0]] = self.score_single(uncached_raw[0])
            return [sc for sc in results_by_pos if sc is not None]
        if len(uncached_raw) == 1 and len(raw_list) == 1:
            return [self.score_single(uncached_raw[0])]

        import torch

        m = self._engine.model
        for start in range(0, len(uncached_raw), _BATCH_CHUNK):
            self.check_budget()
            c_pos = uncached_pos[start : start + _BATCH_CHUNK]
            chunk = uncached_raw[start : start + _BATCH_CHUNK]
            parsed = uncached_frames[start : start + _BATCH_CHUNK]
            c_keys = uncached_keys[start : start + _BATCH_CHUNK]
            # CRITICAL: sort=False prevents cross-bucket sample permutation!
            enc = m.tok.encode_batch(parsed, sort=False)
            if enc.order is not None:
                raise RuntimeError("encode_batch(sort=False) unexpectedly reordered batch")
            samples = enc.samples()
            per_cyc_bans: list[set[int]] = []
            for f_i, s_i in zip(parsed, samples):
                if self._cycle is not None:
                    c_fork = self._cycle.fork()
                    c_fork.observe(f_i, s_i)
                    per_cyc_bans.append(set(c_fork.active_bans))
                else:
                    per_cyc_bans.append(set())
            batch = m.tok.collate_encoded(enc, 0, len(parsed))
            dev_batch = self.slot._infer.batch_to(batch, m.device, non_blocking=False)
            bf16_fn = getattr(self.slot._infer, "_bf16_autocast_enabled", None)
            use_bf16 = bool(bf16_fn(m.device)) if callable(bf16_fn) else (m.device.type == "cuda" and torch.cuda.is_bf16_supported())
            m.raw_score_box[0] = None
            with torch.inference_mode(), torch.autocast(m.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                net_out = m.net(dev_batch)
                raw_score_t = m.raw_score_box[0]
            m.raw_score_box[0] = None
            self.n_forwards += len(parsed)

            B = len(parsed)
            logits_b = net_out["logits"].float().cpu().numpy()
            raw_b = raw_score_t.view(B, -1).float().cpu().numpy() if raw_score_t is not None else logits_b
            for idx_i, (out_pos, rb, f_i, ck_i) in enumerate(zip(c_pos, chunk, parsed, c_keys)):
                n_a = int(f_i.n_actions)
                ml = logits_b[idx_i, :n_a].copy()
                rl = np.asarray(raw_b[idx_i, :n_a], dtype=np.float64)
                for cbi in per_cyc_bans[idx_i]:
                    if 0 <= cbi < n_a:
                        ml[cbi] = -np.inf
                leg = np.isfinite(ml)
                zm_base = np.where(leg, ml, -np.inf)
                orig_a = int(np.argmax(zm_base))
                if self._shadow.ux_guard_enabled:
                    ux_r = self._shadow.ux_guard.evaluate(self.game_id, f_i, zm_base, orig_action=orig_a, peek=True, observe=False)
                else:
                    ux_r = self.slot._infer.UXGuardDecision(chosen=orig_a, orig_action=orig_a, event=None)
                eff = leg.copy()
                for bi in ux_r.extra_banned:
                    if 0 <= bi < n_a:
                        eff[bi] = False
                zm = np.where(eff, ml, -np.inf)
                if getattr(ux_r, "event", None) == "poison_lethal" and 0 <= int(ux_r.chosen) < n_a:
                    probs = np.zeros(n_a, dtype=np.float64)
                    probs[int(ux_r.chosen)] = 1.0
                else:
                    z_max = float(zm.max()) if bool(eff.any()) else 0.0
                    e = np.where(eff, np.exp(zm - z_max), 0.0)
                    s_e = float(e.sum())
                    probs = e / s_e if s_e > 0 else np.zeros(n_a, dtype=np.float64)
                banned = {r for r in range(n_a) if not bool(eff[r])}
                if ck_i is not None and self._shared_cache is not None:
                    prev_sv = bool((self._shared_cache.get(ck_i) or {}).get("single_verified", False))
                    self._shared_cache[ck_i] = {
                        "raw_logits": rl.copy(),
                        "probs": probs.copy(),
                        "banned": set(banned),
                        "single_verified": prev_sv,
                    }
                results_by_pos[out_pos] = self._build_scored(rb, f_i, rl, probs, banned)
        return [sc for sc in results_by_pos if sc is not None]


def compare_to_baseline(
    base: ScoredFrame,
    mut: ScoredFrame,
    *,
    a_key: str,
    b_key: str | None,
    action_labels: list[str],
    mut_label_fn: Callable[[ScoredFrame, int], str] | None = None,
) -> dict[str, Any]:
    """Compare a mutated ScoredFrame against baseline by canonical semantic_key."""
    base_a_row = base.key_to_row.get(a_key, base.top_row)
    base_b_row = base.key_to_row.get(b_key, -1) if b_key else -1
    mut_a_row = mut.key_to_row.get(a_key, -1)
    mut_b_row = mut.key_to_row.get(b_key, -1) if b_key else -1

    mut_top_row = mut.top_row
    mut_top_key = mut.top_key
    flipped = (mut_top_key != a_key)
    flipped_to_b = bool(b_key and mut_top_key == b_key and flipped)

    base_base_idx = base.key_to_row.get(mut_top_key, -1)
    if 0 <= base_base_idx < len(action_labels):
        new_top_label = action_labels[base_base_idx]
    elif mut_label_fn is not None:
        new_top_label = mut_label_fn(mut, mut_top_row)
    else:
        new_top_label = mut_top_key

    base_d_ab: float | None = None
    mut_d_ab: float | None = None
    delta_d_ab: float | None = None
    if 0 <= base_a_row < len(base.raw_logits) and 0 <= base_b_row < len(base.raw_logits):
        za0 = float(base.raw_logits[base_a_row])
        zb0 = float(base.raw_logits[base_b_row])
        if math.isfinite(za0) and math.isfinite(zb0):
            base_d_ab = za0 - zb0
            if 0 <= mut_a_row < len(mut.raw_logits) and 0 <= mut_b_row < len(mut.raw_logits):
                za1 = float(mut.raw_logits[mut_a_row])
                zb1 = float(mut.raw_logits[mut_b_row])
                if math.isfinite(za1) and math.isfinite(zb1):
                    mut_d_ab = za1 - zb1
                    delta_d_ab = mut_d_ab - base_d_ab

    # Fallback margin shift vs new top if B absent (e.g. newly affordable Shop item!)
    if delta_d_ab is None and 0 <= mut_a_row < len(mut.raw_logits):
        za1 = float(mut.raw_logits[mut_a_row])
        zt1 = float(mut.raw_logits[mut_top_row])
        if math.isfinite(za1) and math.isfinite(zt1):
            mut_d_ab = za1 - zt1

    if flipped_to_b:
        outcome = "switched_to_b"
    elif flipped:
        outcome = "switched_to_other"
    elif delta_d_ab is not None and delta_d_ab <= -0.10:
        outcome = "closed_gap_no_switch"
    else:
        outcome = "unchanged_or_widened"

    return {
        "flipped": flipped,
        "flipped_to_b": flipped_to_b,
        "outcome": outcome,
        "new_top_key": mut_top_key,
        "new_top_base_idx": base_base_idx,
        "new_top_label": new_top_label,
        "new_top_prob": round(float(mut.top_prob), 4),
        "d_a_b_base": round(base_d_ab, 4) if base_d_ab is not None else None,
        "d_a_b_after": round(mut_d_ab, 4) if mut_d_ab is not None else None,
        "delta_d_a_b": round(delta_d_ab, 4) if delta_d_ab is not None else None,
    }


def binary_search_threshold(
    scorer: VerifiedReplayScorer,
    mutate_fn: Callable[[int], bytes],
    cur_val: int,
    lo: int,
    hi: int,
    *,
    a_key: str,
    action_labels: list[str],
    direction: str = "both",
    mut_label_fn: Callable[[ScoredFrame, int], str] | None = None,
) -> list[dict[str, Any]]:
    """Find a pair of adjacent, individually verified values on each side.

    Tests downward [lo, cur_val) and/or upward (cur_val, hi]. Also probes quartiles when
    the domain is large. A decision can switch back outside the reported pair.
    """
    coverage = scorer.coverage
    cache: dict[int, ScoredFrame] = {int(cur_val): scorer.base_scored}  # type: ignore[dict-item]
    invalid: set[int] = set()

    def eval_vals(vals: list[int]) -> None:
        todo = [v for v in vals if v not in cache and v not in invalid and lo <= v <= hi]
        if not todo:
            return
        raws = []
        valid_vals = []
        for v in todo:
            try:
                raw = mutate_fn(v)
                if raw is None or raw == scorer.base_bytes:
                    invalid.add(v)
                    continue
                raws.append(raw)
                valid_vals.append(v)
            except TimeoutError:
                raise
            except Exception:
                invalid.add(v)
                coverage.failed += 1
                log.debug("Skipping invalid numeric probe %s", v, exc_info=True)
        if not raws:
            return
        scored = scorer.score_batch(raws)
        for v, sc in zip(valid_vals, scored, strict=True):
            if not sc.top_key or not sc.ranked:
                invalid.add(v)
                coverage.failed += 1
                continue
            cache[v] = sc
            coverage.numeric_points += 1

    def _search_segment(keep_v: int, flip_v: int, side: str) -> dict[str, Any] | None:
        # Invariant: cache[keep_v].top_key == a_key and cache[flip_v].top_key != a_key
        k_v, f_v = keep_v, flip_v
        while abs(f_v - k_v) > 1:
            gap = abs(f_v - k_v)
            step_dir = 1 if f_v > k_v else -1
            if gap <= 4:
                probes_mid = [k_v + step_dir * m for m in range(1, gap)]
            else:
                # 4-way batched quartile bisection cuts sequential B=1 launches in half while keeping <= 20 total forwards!
                probes_mid = list(dict.fromkeys([
                    k_v + step_dir * max(1, gap // 4),
                    k_v + step_dir * max(1, gap // 2),
                    k_v + step_dir * max(1, (3 * gap) // 4),
                ]))
                probes_mid = [v for v in probes_mid if min(k_v, f_v) < v < max(k_v, f_v)]
            eval_vals(probes_mid)
            narrowed = False
            for v in probes_mid:
                if v not in cache:
                    return None
                if cache[v].top_key != a_key:
                    f_v = v
                    narrowed = True
                    break
                k_v = v
                narrowed = True
            if not narrowed:
                return None
        # Single-frame verify both sides of exact adjacent boundary!
        try:
            sc_flip = scorer.score_single(mutate_fn(f_v))
            sc_keep = scorer.score_single(mutate_fn(k_v)) if k_v != cur_val else scorer.base_scored
        except TimeoutError:
            raise
        except Exception:
            log.debug("Failed to verify numeric probe pair", exc_info=True)
            return None
        if (not sc_flip.ranked or sc_flip.top_key != cache[f_v].top_key
                or sc_keep is None or not sc_keep.ranked or sc_keep.top_key != a_key):
            return None
        base_idx = scorer.base_scored.key_to_row.get(sc_flip.top_key, -1) if scorer.base_scored else -1
        if 0 <= base_idx < len(action_labels):
            lbl = action_labels[base_idx]
        elif mut_label_fn is not None:
            lbl = mut_label_fn(sc_flip, sc_flip.top_row)
        else:
            lbl = sc_flip.top_key
        return {
            "direction": side,  # Side of current, never an assertion about a whole interval.
            "scope": "adjacent_pair",
            "threshold": int(f_v),
            "adjacent_keep": int(k_v),
            "current": int(cur_val),
            "new_top_key": sc_flip.top_key,
            "new_top_base_idx": base_idx,
            "new_top_label": lbl,
            "new_top_prob": round(float(sc_flip.top_prob), 4),
        }

    found: list[dict[str, Any]] = []
    # Batch initial probe grid (endpoints + quartiles on both sides) in ONE single batched forward!
    init_pts: list[int] = []
    down_pts: list[int] = []
    up_pts: list[int] = []
    if direction in ("both", "lower") and lo < cur_val:
        span = cur_val - lo
        down_pts = sorted({lo, lo + span // 4, lo + span // 2, lo + (3 * span) // 4}, reverse=True)
        if span <= 8:
            down_pts = list(range(cur_val - 1, lo - 1, -1))
        down_pts = [v for v in down_pts if lo <= v <= hi and v < cur_val]
        init_pts.extend(down_pts)
    if direction in ("both", "higher") and hi > cur_val:
        span = hi - cur_val
        up_pts = sorted({cur_val + max(1, span // 4), cur_val + max(1, span // 2), cur_val + max(1, (3 * span) // 4), hi})
        if span <= 8:
            up_pts = list(range(cur_val + 1, hi + 1))
        up_pts = [v for v in up_pts if lo <= v <= hi and cur_val < v]
        init_pts.extend(up_pts)
    eval_vals(sorted(set(init_pts)))

    for side, points in (("lower", down_pts), ("higher", up_pts)):
        prev_keep = cur_val
        for v in points:
            if v in cache and cache[v].top_key != a_key:
                coverage.unresolved += 1
                res = _search_segment(prev_keep, v, side)
                if res is not None:
                    coverage.unresolved -= 1
                    found.append(res)
                else:
                    coverage.failed += 1
                break
            if v in cache:
                prev_keep = v

    return found


def evaluate_probes_with_beam2(
    scorer: VerifiedReplayScorer,
    probe_specs: list[dict[str, Any]],
    *,
    a_key: str,
    b_key: str | None,
    action_labels: list[str],
    max_combo_k: int = 4,
    mut_label_fn: Callable[[ScoredFrame, int], str] | None = None,
    has_prior_single_flip: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate orthogonal single-factor probes (with 1->2 adaptive dose ladder & neutral controls) + Beam-2 search."""
    assert scorer.base_scored is not None
    base = scorer.base_scored
    if not probe_specs:
        return [], []

    raw_results: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    spec_by_id: dict[str, dict[str, Any]] = {}

    def _est_after_margin(sc: ScoredFrame) -> float:
        base_a_row = base.key_to_row.get(a_key, base.top_row)
        base_b_row = base.key_to_row.get(b_key, -1) if b_key else -1
        mut_a_row = sc.key_to_row.get(a_key, -1)
        mut_b_row = sc.key_to_row.get(b_key, -1) if b_key else -1
        if (
            0 <= base_a_row < len(base.raw_logits)
            and 0 <= base_b_row < len(base.raw_logits)
            and 0 <= mut_a_row < len(sc.raw_logits)
            and 0 <= mut_b_row < len(sc.raw_logits)
        ):
            za1 = float(sc.raw_logits[mut_a_row])
            zb1 = float(sc.raw_logits[mut_b_row])
            if math.isfinite(za1) and math.isfinite(zb1):
                return za1 - zb1
        if 0 <= mut_a_row < len(sc.raw_logits) and 0 <= sc.top_row < len(sc.raw_logits):
            za1 = float(sc.raw_logits[mut_a_row])
            zt1 = float(sc.raw_logits[sc.top_row])
            if math.isfinite(za1) and math.isfinite(zt1):
                return za1 - zt1
        return 0.0

    def _order_flip_candidates(
        cands: list[tuple[dict[str, Any], bytes, ScoredFrame]],
    ) -> list[tuple[dict[str, Any], bytes, ScoredFrame]]:
        if len(cands) <= _MAX_VERIFY_FLIPS:
            return cands
        ranked_cands = sorted(
            cands,
            key=lambda item: (
                0 if (b_key and item[2].top_key == b_key) else 1,
                _est_after_margin(item[2]),
                -float(item[2].top_prob),
                str(item[0].get("id", "")),
            ),
        )
        # Guarantee diverse representation across structural, deck_remove, and pool add/replace flips first!
        structural = [x for x in ranked_cands if not x[0].get("is_pool_scan") and x[0].get("group") != "deck_remove"]
        removals = [x for x in ranked_cands if x[0].get("group") == "deck_remove"]
        pool_adds = [x for x in ranked_cands if x[0].get("is_pool_scan")]
        picked: list[tuple[dict[str, Any], bytes, ScoredFrame]] = []
        picked_ids: set[str] = set()
        for bucket, quota in ((structural, 2), (removals, 3), (pool_adds, _MAX_VERIFY_FLIPS)):
            taken = 0
            for item in bucket:
                sid = str(item[0].get("id", ""))
                if sid not in picked_ids:
                    picked.append(item)
                    picked_ids.add(sid)
                    taken += 1
                    if taken >= quota:
                        break
        for item in ranked_cands:
            sid = str(item[0].get("id", ""))
            if sid not in picked_ids:
                picked.append(item)
                picked_ids.add(sid)
        return picked

    def _emit_entry(
        sp: dict[str, Any],
        sc: ScoredFrame,
        *,
        batch_flip_unverified: bool = False,
        control_explained: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        cmp = compare_to_baseline(
            base, sc, a_key=a_key, b_key=b_key, action_labels=action_labels, mut_label_fn=mut_label_fn
        )
        if batch_flip_unverified:
            cmp = dict(cmp)
            cmp["flipped"] = False
            cmp["flipped_to_b"] = False
            cmp["batch_flip_unverified"] = True
        elif control_explained:
            cmp = dict(cmp)
            cmp["raw_flipped"] = bool(cmp.get("flipped", False))
            cmp["flipped"] = False
            cmp["flipped_to_b"] = False
            cmp["control_explained"] = True
        entry: dict[str, Any] = {
            "id": sp["id"],
            "group": sp.get("group", "state"),
            "label": sp["label"],
            "control_id": sp.get("control_id"),
            "is_control": bool(sp.get("is_control", False)),
            **({"dose": int(sp["dose"])} if sp.get("dose") is not None else {}),
            **cmp,
        }
        raw_results.append(entry)
        by_id[sp["id"]] = entry
        spec_by_id[sp["id"]] = sp
        return sp, entry

    def _dec_scan_stat(sp: dict[str, Any], count_scan_stats: bool) -> None:
        if not count_scan_stats or sp.get("is_control"):
            return
        if sp.get("is_pool_scan") and scorer.scan_stats["pool_cards_tested"] > 0:
            scorer.scan_stats["pool_cards_tested"] -= 1
        elif (sp.get("is_deck_remove_scan") or sp.get("group") == "deck_remove") and scorer.scan_stats["deck_removes_tested"] > 0:
            scorer.scan_stats["deck_removes_tested"] -= 1

    def _score_spec_batch(specs: list[dict[str, Any]], *, count_scan_stats: bool = False) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        built: list[tuple[dict[str, Any], bytes]] = []
        for sp in specs:
            try:
                payload = sp["payload"] if "payload" in sp else sp["apply"](scorer.base_bytes)
                if payload is not None and payload != scorer.base_bytes:
                    built.append((sp, payload))
            except TimeoutError:
                raise
            except Exception:
                scorer.coverage.failed += 1
                log.debug("Skipping invalid ablation probe %s", sp.get("id"), exc_info=True)
                continue
        if not built:
            return []
        scored_list = scorer.score_batch([b for _, b in built])
        stage_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        flip_cands: list[tuple[dict[str, Any], bytes, ScoredFrame]] = []

        # Step A: Evaluate & single-frame (B=1) verify control probes (and basic-removal baseline) first.
        basic_rm_ids = {
            str(sp.get("control_id"))
            for sp, _ in built
            if sp.get("control_id") and str(sp.get("control_id")).startswith("ctrl_") is False
        }
        non_control_items: list[tuple[dict[str, Any], bytes, ScoredFrame]] = []
        for (sp, payload), sc in zip(built, scored_list, strict=True):
            if not sc.ranked or not sc.top_key:
                scorer.coverage.failed += 1
                continue
            if bool(sp.get("is_control", False)):
                sc_ctrl = sc
                if sc.top_key != a_key:
                    try:
                        v_ctrl = scorer.score_single(payload)
                        if v_ctrl.ranked and v_ctrl.top_key:
                            sc_ctrl = v_ctrl
                    except TimeoutError:
                        raise
                    except Exception:
                        pass
                stage_pairs.append(_emit_entry(sp, sc_ctrl))
            elif sp["id"] in basic_rm_ids:
                # Score & B=1-verify basic-card removal before pool cards so anc_nm == ctrl_nm only deducts B=1-verified removal flips.
                if count_scan_stats:
                    if sp.get("is_deck_remove_scan") or sp.get("group") == "deck_remove":
                        scorer.scan_stats["deck_removes_tested"] += 1
                if sc.top_key != a_key:
                    if count_scan_stats:
                        scorer.scan_stats["batch_flip_candidates"] += 1
                    try:
                        v_rm = scorer.score_single(payload)
                    except TimeoutError:
                        raise
                    except Exception:
                        scorer.coverage.failed += 1
                        _dec_scan_stat(sp, count_scan_stats)
                        continue
                    if not v_rm.ranked or not v_rm.top_key:
                        scorer.coverage.failed += 1
                        _dec_scan_stat(sp, count_scan_stats)
                        continue
                    if v_rm.top_key != a_key:
                        if count_scan_stats and (sp.get("is_deck_remove_scan") or sp.get("group") == "deck_remove"):
                            scorer.scan_stats["verified_remove_flips"] += 1
                    stage_pairs.append(_emit_entry(sp, v_rm))
                else:
                    stage_pairs.append(_emit_entry(sp, sc))
            else:
                non_control_items.append((sp, payload, sc))

        # Step B: Partition non-control probes, suppressing zero-net-effect flips already caused by a flipping neutral control.
        for sp, payload, sc in non_control_items:
            if count_scan_stats:
                if sp.get("is_pool_scan"):
                    scorer.scan_stats["pool_cards_tested"] += 1
                elif sp.get("is_deck_remove_scan") or sp.get("group") == "deck_remove":
                    scorer.scan_stats["deck_removes_tested"] += 1
            if sc.top_key != a_key:
                ctrl_id = sp.get("control_id")
                ctrl_entry = by_id.get(ctrl_id) if ctrl_id else None
                if ctrl_entry is not None and ctrl_entry.get("flipped") and sc.top_key == ctrl_entry.get("new_top_key"):
                    cmp_cand = compare_to_baseline(
                        base, sc, a_key=a_key, b_key=b_key, action_labels=action_labels, mut_label_fn=mut_label_fn
                    )
                    d_cand = cmp_cand.get("delta_d_a_b")
                    d_ctrl = ctrl_entry.get("delta_d_a_b")
                    if d_cand is not None and d_ctrl is not None and (float(d_cand) - float(d_ctrl)) >= -0.05:
                        # The neutral control swap already flipped to the same target with >= equal pull:
                        # record honestly in probes without falsely attributing the flip to this unrelated pool card.
                        stage_pairs.append(_emit_entry(sp, sc, control_explained=True))
                        continue
                flip_cands.append((sp, payload, sc))
            else:
                stage_pairs.append(_emit_entry(sp, sc))

        if flip_cands:
            if count_scan_stats:
                scorer.scan_stats["batch_flip_candidates"] += len(flip_cands)
            ordered_flips = _order_flip_candidates(flip_cands)
            verified_flips_here = 0
            for idx_f, (sp, payload, sc) in enumerate(ordered_flips):
                if verified_flips_here >= _MAX_VERIFY_FLIPS:
                    # Emit into probes with flipped=False & batch_flip_unverified=True so coverage.tested reconciles 100%.
                    if count_scan_stats:
                        scorer.scan_stats["unverified_extra_flips"] += 1
                    stage_pairs.append(_emit_entry(sp, sc, batch_flip_unverified=True))
                    continue
                scorer.coverage.unresolved += 1
                try:
                    verified = scorer.score_single(payload)
                except TimeoutError:
                    rem_unverified = len(ordered_flips) - idx_f
                    scorer.coverage.failed += rem_unverified
                    for rem_sp, _, _ in ordered_flips[idx_f:]:
                        _dec_scan_stat(rem_sp, count_scan_stats)
                    if verified_flips_here > 0:
                        scorer.coverage.unresolved -= 1
                    break
                except Exception:
                    scorer.coverage.failed += 1
                    _dec_scan_stat(sp, count_scan_stats)
                    if verified_flips_here > 0:
                        scorer.coverage.unresolved -= 1
                    log.debug("Failed to verify probe %s", sp["id"], exc_info=True)
                    continue
                if not verified.ranked:
                    scorer.coverage.failed += 1
                    _dec_scan_stat(sp, count_scan_stats)
                    if verified_flips_here > 0:
                        scorer.coverage.unresolved -= 1
                    continue
                if verified.top_key != sc.top_key:
                    both_fin = np.isfinite(verified.raw_logits) & np.isfinite(sc.raw_logits)
                    max_ldiff = (
                        float(np.max(np.abs(verified.raw_logits[both_fin] - sc.raw_logits[both_fin])))
                        if bool(both_fin.any())
                        else float("inf")
                    )
                    if max_ldiff > 0.25:
                        scorer.coverage.failed += 1
                        _dec_scan_stat(sp, count_scan_stats)
                        if verified_flips_here > 0:
                            scorer.coverage.unresolved -= 1
                        continue
                    if verified.top_key == a_key:
                        # Exact B=1 single-frame truth kept baseline within normal bfloat16 1-2 ULP batch rounding.
                        scorer.coverage.unresolved -= 1
                        stage_pairs.append(_emit_entry(sp, verified))
                        continue
                # Double-check net effect vs flipping control on exact B=1 score as well.
                ctrl_id = sp.get("control_id")
                ctrl_entry = by_id.get(ctrl_id) if ctrl_id else None
                if ctrl_entry is not None and ctrl_entry.get("flipped") and verified.top_key == ctrl_entry.get("new_top_key"):
                    cmp_v = compare_to_baseline(
                        base, verified, a_key=a_key, b_key=b_key, action_labels=action_labels, mut_label_fn=mut_label_fn
                    )
                    dv_cand = cmp_v.get("delta_d_a_b")
                    dv_ctrl = ctrl_entry.get("delta_d_a_b")
                    if dv_cand is not None and dv_ctrl is not None and (float(dv_cand) - float(dv_ctrl)) >= -0.05:
                        scorer.coverage.unresolved -= 1
                        stage_pairs.append(_emit_entry(sp, verified, control_explained=True))
                        continue
                scorer.coverage.unresolved -= 1
                verified_flips_here += 1
                if count_scan_stats:
                    if sp.get("is_pool_scan"):
                        scorer.scan_stats["verified_add_flips"] += 1
                    elif sp.get("is_deck_remove_scan") or sp.get("group") == "deck_remove":
                        scorer.scan_stats["verified_remove_flips"] += 1
                stage_pairs.append(_emit_entry(sp, verified))
            # If earlier candidates failed verification after >=1 flip already verified, clear lingering unresolved count
            if verified_flips_here > 0 and scorer.coverage.unresolved > 0:
                scorer.coverage.unresolved = 0

        return stage_pairs

    def _update_control_net_deltas(entries: list[dict[str, Any]]) -> None:
        for entry in entries:
            cid = entry.get("control_id")
            if cid and cid in by_id and entry["delta_d_a_b"] is not None and by_id[cid]["delta_d_a_b"] is not None:
                entry["delta_net"] = round(float(entry["delta_d_a_b"]) - float(by_id[cid]["delta_d_a_b"]), 4)
            else:
                entry["delta_net"] = None

    # Stage 1: Evaluate primary (1-card exhaustive pool + full deck removal + single-factor) probes
    try:
        stage1_pairs = _score_spec_batch(probe_specs, count_scan_stats=True)
    except TimeoutError:
        untested_n = max(
            1,
            sum(1 for s in probe_specs if not s.get("is_control"))
            - sum(1 for r in raw_results if not r.get("is_control")),
        )
        scorer.coverage.failed += untested_n
        scorer.stage1_incomplete = True  # type: ignore[attr-defined]
        _update_control_net_deltas(raw_results)
        return raw_results, []
    if not stage1_pairs:
        return [], []
    _update_control_net_deltas(raw_results)

    # Stage 2: Bounded Adaptive 1 -> 2 Card Dose Escalation (strictly last-resort fallback!)
    # Only escalate to 2-card probes when ZERO single-condition boundaries AND ZERO Stage-1 probes flipped.
    any_stage1_flip = has_prior_single_flip or any(r["flipped"] and not r["is_control"] for r in raw_results)
    promising_stage2: list[tuple[float, dict[str, Any]]] = []
    if not any_stage1_flip:
        for sp, entry in stage1_pairs:
            esc = sp.get("escalate_spec")
            if not isinstance(esc, dict) or entry["flipped"] or entry["is_control"]:
                continue
            d_raw = entry.get("delta_d_a_b")
            d_net = entry.get("delta_net")
            best_d = min(
                [float(x) for x in (d_raw, d_net) if x is not None],
                default=0.0,
            )
            if best_d <= _DOSE_ESCALATE_LOGIT:
                promising_stage2.append((best_d, sp))

    promising_stage2.sort(key=lambda item: item[0])
    stage2_specs: list[dict[str, Any]] = []
    seen_stage2_ids: set[str] = set(by_id.keys())
    for _, sp in promising_stage2[:_MAX_STAGE2_ESCALATE]:
        esc = sp["escalate_spec"]
        esc_ctrl = sp.get("escalate_control_spec")
        if isinstance(esc_ctrl, dict) and esc_ctrl["id"] not in seen_stage2_ids:
            seen_stage2_ids.add(esc_ctrl["id"])
            stage2_specs.append(esc_ctrl)
        if esc["id"] not in seen_stage2_ids:
            seen_stage2_ids.add(esc["id"])
            stage2_specs.append(esc)

    if stage2_specs:
        try:
            _score_spec_batch(stage2_specs, count_scan_stats=False)
            _update_control_net_deltas(raw_results)
        except TimeoutError:
            scorer.coverage.failed += 1

    # Collect composable single-dose (dose <= 1) non-flipping candidates for Beam-2
    # (strictly exclude dose >= 2 so Beam-2 tests genuine 1x A + 1x B 2-factor combos, never 4-card 2x A + 2x B!)
    best_by_root: dict[str, tuple[float, dict[str, Any]]] = {}
    for entry in raw_results:
        sp = spec_by_id.get(entry["id"])
        if (
            sp is None
            or entry["flipped"]
            or entry["is_control"]
            or int(entry.get("dose") or sp.get("dose") or 1) >= 2
            or not callable(sp.get("apply"))
            or entry["delta_d_a_b"] is None
            or float(entry["delta_d_a_b"]) >= -0.15
        ):
            continue
        root_key = str(sp.get("anchor_root") or sp["id"])
        val = float(entry["delta_d_a_b"])
        prev = best_by_root.get(root_key)
        if prev is None or val < prev[0]:
            best_by_root[root_key] = (val, sp)
    composable_candidates: list[tuple[float, dict[str, Any]]] = list(best_by_root.values())

    # Beam-2 Minimal 2-Factor Combination Search (only when no boundary and no discrete probe flipped #1)
    any_single_flip = has_prior_single_flip or any(r["flipped"] and not r["is_control"] for r in raw_results)
    combo_flips: list[dict[str, Any]] = []
    if not any_single_flip and len(composable_candidates) >= 2:
        composable_candidates.sort(key=lambda x: x[0])
        # Pick top-K from distinct groups when possible for diverse combinations
        picked: list[dict[str, Any]] = []
        seen_groups: set[str] = set()
        for _, sp in composable_candidates:
            g = str(sp.get("group", ""))
            if g not in seen_groups or len(picked) < 2:
                picked.append(sp)
                seen_groups.add(g)
            if len(picked) >= max_combo_k:
                break
        pair_jobs: list[tuple[dict[str, Any], dict[str, Any], bytes]] = []
        for i in range(len(picked)):
            for j in range(i + 1, len(picked)):
                s1, s2 = picked[i], picked[j]
                if s1.get("group") == s2.get("group") and s1.get("group") in ("boss", "energy", "hp"):
                    continue
                if s1.get("anchor_root") and s1.get("anchor_root") == s2.get("anchor_root"):
                    continue
                try:
                    mid_b = s1["apply"](scorer.base_bytes)
                    if mid_b is None:
                        continue
                    comb_b = s2["apply"](mid_b)
                    if comb_b is not None and comb_b != scorer.base_bytes:
                        pair_jobs.append((s1, s2, comb_b))
                except TimeoutError:
                    raise
                except Exception:
                    scorer.coverage.failed += 1
                    log.debug("Skipping invalid pair %s + %s", s1["id"], s2["id"], exc_info=True)
                    continue
                if len(pair_jobs) >= 6:
                    break
            if len(pair_jobs) >= 6:
                break
        if pair_jobs:
            try:
                pair_scored = scorer.score_batch([b for _, _, b in pair_jobs])
                for (s1, s2, comb_b), psc in zip(pair_jobs, pair_scored, strict=True):
                    if not psc.ranked or not psc.top_key:
                        scorer.coverage.failed += 1
                        continue
                    if psc.top_key != a_key:
                        scorer.coverage.unresolved += 1
                        verified = scorer.score_single(comb_b)
                        if not verified.ranked or verified.top_key != psc.top_key:
                            scorer.coverage.failed += 1
                            continue
                        scorer.coverage.unresolved -= 1
                        cmp2 = compare_to_baseline(
                            base, verified, a_key=a_key, b_key=b_key, action_labels=action_labels, mut_label_fn=mut_label_fn
                        )
                        combo_flips.append({
                            "id": f"{s1['id']}+{s2['id']}",
                            "factors": [s1["id"], s2["id"]],
                            "labels": [s1["label"], s2["label"]],
                            **cmp2,
                        })
                    scorer.coverage.combinations += 1
            except TimeoutError:
                scorer.coverage.failed += 1

    # Order probes cleanly: verified 1-card/1-factor flips strictly ahead of 2-card fallback flips,
    # then strongest gap-closers (1-card before 2-card), then controls.
    def _probe_rank_key(r: dict[str, Any]) -> tuple[int, int, int, int, float, float, str]:
        if r.get("is_control"):
            return (3, 1, 1, 1, 0.0, 0.0, str(r.get("id", "")))
        dose_tier = 1 if int(r.get("dose") or 1) >= 2 else 0
        d_eff = r.get("delta_net") if r.get("delta_net") is not None else r.get("delta_d_a_b")
        d_val = float(d_eff) if isinstance(d_eff, (int, float)) and math.isfinite(float(d_eff)) else 0.0
        grp = str(r.get("group", ""))
        grp_prio = 0 if grp not in ("deck_synergy", "deck_power") else 1
        if r.get("flipped"):
            return (
                0,
                dose_tier,
                0 if r.get("flipped_to_b") else 1,
                grp_prio,
                d_val,
                -float(r.get("new_top_prob") or 0.0),
                str(r.get("id", "")),
            )
        return (
            1,
            dose_tier,
            1,
            grp_prio,
            float(r.get("delta_d_a_b") if r.get("delta_d_a_b") is not None else 999.0),
            d_val,
            str(r.get("id", "")),
        )

    raw_results.sort(key=_probe_rank_key)
    return raw_results, combo_flips


def detect_card_tags(card_info: dict[str, Any], card_name: str) -> list[str]:
    """Infer mechanism tags strictly from v0.114.0 catalog.json card metadata (all 6 classes)."""
    tags: list[str] = []
    vars_d = card_info.get("vars") or {}
    var_keys = {str(k) for k in vars_d.keys()}
    kws = {str(k) for k in (card_info.get("keywords") or ())}
    ctype = str(card_info.get("type", "")).upper()
    nm = card_name.upper()

    if "PoisonPower" in var_keys or "POISON" in nm or "TOXIN" in nm:
        tags.append("poison")
    if "Shivs" in var_keys or "SHIV" in nm or nm in ("ACCURACY", "CLOAK_AND_DAGGER", "BLADE_DANCE", "INFINITE_BLADES", "HIDDEN_DAGGERS", "FAN_OF_KNIVES", "STORM_OF_STEEL"):
        tags.append("shiv")
    if "StrengthPower" in var_keys or "STRENGTH" in nm or "INFLAME" in nm:
        tags.append("strength")
    if "Exhaust" in kws or "EXHAUST" in nm or nm in ("FEEL_NO_PAIN", "DARK_EMBRACE", "CORRUPTION", "FIEND_FIRE", "ASHEN_STRIKE", "SECOND_WIND", "TRUE_GRIT"):
        tags.append("exhaust")
    if "VulnerablePower" in var_keys or "BASH" in nm or "UPPERCUT" in nm:
        tags.append("vuln")
    if "FocusPower" in var_keys or "FOCUS" in nm or "DEFRAGMENT" in nm or "BIASED_COGNITION" in nm:
        tags.append("focus")
    if "Frost" in var_keys or "FROST" in nm or "COOLHEADED" in nm or "GLACIER" in nm or "COLD_SNAP" in nm:
        tags.append("frost")
    if "Lightning" in var_keys or "LIGHTNING" in nm or "ZAP" in nm or "ELECTRODYNAMICS" in nm:
        tags.append("lightning")
    if "Stars" in var_keys or int(card_info.get("star_cost", -1)) >= 0 or "STAR" in nm:
        tags.append("stars")
    if "FORGE" in nm or "SOVEREIGN" in nm:
        tags.append("forge")
    if "DoomPower" in var_keys or "DOOM" in nm:
        tags.append("doom")
    if "OSTY" in nm or "SOUL" in nm or "GRAVE" in nm:
        tags.append("osty")
    if nm.startswith("KI_") or "KI" in var_keys:
        tags.append("ki")
    if nm.startswith("CHO_"):
        tags.append("cho")
    if "Cards" in var_keys or "DRAW" in nm or "ACROBATICS" in nm or "PREPARED" in nm:
        tags.append("draw")
    if "Discard" in var_keys or "DISCARD" in nm or "TACTICIAN" in nm or "REFLEX" in nm:
        tags.append("discard")
    if "Block" in var_keys or ctype == "SKILL":
        tags.append("block")
    if "Damage" in var_keys or ctype == "ATTACK":
        tags.append("attack")
    return list(dict.fromkeys(tags))


def find_replaceable_basic_row(frame: Frame, vocab: Any, *, min_count: int = 1) -> tuple[int, str] | None:
    """Find a plain level-0 basic Strike/Defend row in Zone.DECK safe for equal-deck-size replacement."""
    from frame_mutator import _card_has_unsafe_metadata

    cards = frame.table(Table.CARDS)
    for pref in ("STRIKE", "DEFEND"):
        for r_i in range(len(cards)):
            c = cards[r_i]
            if (
                int(c[CardCol.ZONE]) == int(Zone.DECK)
                and int(c[CardCol.SEAT]) == 0
                and int(c[CardCol.POS]) == -1
                and int(c[CardCol.UPGRADE_LEVEL]) == 0
                and int(c[CardCol.COUNT]) >= min_count
                and not _card_has_unsafe_metadata(frame, r_i)
            ):
                nm = vocab.name("card", int(c[CardCol.CARD_ID]))
                if nm.startswith(pref):
                    return r_i, nm
    return None


def count_replaceable_basics(
    frame: Frame,
    vocab: Any,
    *,
    exclude_card_names: set[str] | frozenset[str] = frozenset(),
) -> tuple[int, str]:
    """Count total plain level-0 basic Strike/Defend copies safe for equal-deck-size replacement."""
    from frame_mutator import _card_has_unsafe_metadata, card_referenced_rows, is_eternal_card_row

    cards = frame.table(Table.CARDS)
    referenced = card_referenced_rows(frame)
    total = 0
    primary_nm = ""
    seen_rows: set[int] = set()
    for pref in ("STRIKE", "DEFEND"):
        for r_i in range(len(cards)):
            if r_i in seen_rows:
                continue
            c = cards[r_i]
            if (
                int(c[CardCol.ZONE]) == int(Zone.DECK)
                and int(c[CardCol.SEAT]) == 0
                and int(c[CardCol.POS]) == -1
                and int(c[CardCol.UPGRADE_LEVEL]) == 0
                and not is_eternal_card_row(c)
                and not _card_has_unsafe_metadata(frame, r_i)
            ):
                nm = vocab.name("card", int(c[CardCol.CARD_ID]))
                if nm in exclude_card_names:
                    continue
                if nm.startswith(pref):
                    avail = int(c[CardCol.COUNT]) - (1 if r_i in referenced else 0)
                    if avail > 0:
                        seen_rows.add(r_i)
                        total += avail
                        if not primary_nm:
                            primary_nm = nm
    return total, primary_nm


def prioritize_owned_relics(
    frame: Frame,
    vocab: Any,
    *,
    max_relics: int = 3,
) -> list[tuple[int, int, str]]:
    """Return owned seat-0 relics [(row_idx, relic_id, relic_name)] prioritizing non-starter relics first."""
    rt = frame.table(Table.RELICS)
    cands: list[tuple[int, int, int, int, str]] = []
    seen_ids: set[int] = set()
    for i in range(len(rt)):
        if int(rt[i, RelicCol.ZONE]) == int(ItemZone.OWNED) and int(rt[i, RelicCol.SEAT]) == 0:
            rid = int(rt[i, RelicCol.RELIC_ID])
            if rid <= 1 or rid in seen_ids:
                continue
            seen_ids.add(rid)
            rnm = vocab.name("relic", rid)
            is_starter = 1 if rnm in STARTER_RELICS else 0
            pos = int(rt[i, RelicCol.POS])
            cands.append((is_starter, pos if pos >= 0 else i, i, rid, rnm))
    cands.sort(key=lambda x: (x[0], x[1]))
    return [(row_i, rid, rnm) for _, _, row_i, rid, rnm in cands[:max_relics]]


def prioritize_deck_cards_for_ablation(
    frame: Frame,
    vocab: Any,
    catalog_cards: dict[str, list[dict[str, Any]]] | None,
    *,
    target_tags: list[str] | tuple[str, ...] = (),
    only_unupgraded: bool = False,
    require_safe_remove: bool = True,
    max_cards: int = 3,
) -> list[tuple[int, int, str, int]]:
    """Prioritize high-impact Zone.DECK cards [(row_idx, card_id, card_name, upgrade_level)] for ablation.

    Ranks cards matching target mechanism tags, Rare/Ancient/Power/Upgraded cards above filler Commons,
    while skipping basic Strike/Defend starters and Eternal/unremovable curses.
    """
    from frame_mutator import card_referenced_rows

    cards = frame.table(Table.CARDS)
    referenced_rows = card_referenced_rows(frame)
    generic_tags = {"attack", "block", "draw"}
    spec_targets = {t for t in target_tags if t not in generic_tags}
    gen_targets = {t for t in target_tags if t in generic_tags}

    scored: list[tuple[int, int, int, str, int]] = []
    seen_variants: set[tuple[int, int, int]] = set()
    for ri in range(len(cards)):
        c = cards[ri]
        if int(c[CardCol.ZONE]) != int(Zone.DECK) or int(c[CardCol.SEAT]) != 0 or int(c[CardCol.POS]) != -1:
            continue
        cnt = int(c[CardCol.COUNT])
        if cnt <= 0:
            continue
        if require_safe_remove and cnt == 1 and ri in referenced_rows:
            continue
        if int(c[CardCol.KEYWORD_BITS]) & _ETERNAL_KEYWORD_BIT:
            continue
        cid = int(c[CardCol.CARD_ID])
        if cid <= 1:
            continue
        nm = vocab.name("card", cid)
        if nm.startswith(("STRIKE", "DEFEND")) or nm in UNREMOVABLE_CARDS:
            continue
        upg = int(c[CardCol.UPGRADE_LEVEL])
        if only_unupgraded and upg != 0:
            continue
        info = _catalog_card_info(catalog_cards, vocab, nm)
        if only_unupgraded and info and int(info.get("max_upgrade_level", 1)) < 1:
            continue
        ench = int(c[CardCol.ENCHANT_ID])
        vkey = (cid, upg, ench)
        if vkey in seen_variants:
            continue
        seen_variants.add(vkey)

        score = 50
        ctags = set(detect_card_tags(info, nm))
        if spec_targets & ctags:
            score -= 28
        elif gen_targets & ctags:
            score -= 8

        rarity = str(info.get("rarity", "")).upper()
        ctype = str(info.get("type", "")).upper()
        if rarity in ("RARE", "ANCIENT"):
            score -= 20
        elif rarity == "UNCOMMON":
            score -= 10
        elif rarity in ("BASIC", "STARTER") or nm in STARTER_NON_STRIKE_CARDS:
            score += 22

        if ctype == "POWER":
            score -= 12
        elif ctype in ("CURSE", "STATUS"):
            score += 14

        if upg >= 1:
            score -= 8
        if int(c[CardCol.ENCHANT_ID]) != 0:
            score -= 6

        scored.append((score, ri, cid, nm, upg))

    scored.sort(key=lambda x: (x[0], x[1]))
    return [(ri, cid, nm, upg) for _, ri, cid, nm, upg in scored[:max_cards]]


def list_character_singleplayer_pool(
    vocab: Any,
    catalog_cards: dict[str, list[dict[str, Any]]] | None,
    char_name: str,
) -> list[str]:
    """Return 100% of single-player cards in ``<CHAR>_CARD_POOL`` (strictly excluding Colorless & MultiplayerOnly)."""
    if not catalog_cards:
        return []
    target_pool = f"{char_name.strip().upper()}_CARD_POOL"
    names: list[str] = []
    for cid_str, levels in catalog_cards.items():
        if not levels:
            continue
        info0 = next((e for e in levels if int(e.get("level", -1)) == 0), levels[0])
        if str(info0.get("pool", "")) != target_pool:
            continue
        if str(info0.get("multiplayer_constraint", "")) == "MultiplayerOnly":
            continue
        cid = int(cid_str)
        if cid <= 1:
            continue
        nm = vocab.name("card", cid)
        if nm and nm != "MAD_SCIENCE":
            names.append(nm)
    names.sort()
    return names


def list_all_removable_deck_cards(
    frame: Frame,
    vocab: Any,
) -> list[tuple[int, int, str, int, int]]:
    """Return every distinct legally removable Zone.DECK row ``(row_idx, card_id, card_name, upgrade_level, enchant_id)``.

    Includes basic Strikes/Defends, starter cards, all drafted cards, upgraded cards, enchanted cards,
    and removable curses/statuses; excludes only Eternal (bit 1<<6), UNREMOVABLE_CARDS, multi-variant
    MAD_SCIENCE rows, and COUNT==1 rows actively referenced by ACTIONS / OPTIONS / LINK_ROW.
    """
    from frame_mutator import card_referenced_rows
    from spire.schema import PubCardRowExtraCol

    cards = frame.table(Table.CARDS)
    referenced_rows = card_referenced_rows(frame)
    pce = frame.pub_card_row_extra
    pce_rows = (
        {int(pce[i, PubCardRowExtraCol.OWNER_CARD_ROW]) for i in range(len(pce))}
        if pce is not None and len(pce) > 0
        else set()
    )
    out: list[tuple[int, int, str, int, int]] = []
    seen_keys: set[tuple[int, int, int]] = set()
    for ri in range(len(cards)):
        c = cards[ri]
        if int(c[CardCol.ZONE]) != int(Zone.DECK) or int(c[CardCol.SEAT]) != 0 or int(c[CardCol.POS]) != -1:
            continue
        cnt = int(c[CardCol.COUNT])
        if cnt <= 0:
            continue
        if cnt == 1 and ri in referenced_rows:
            continue
        if cnt > 1 and ri in pce_rows:
            continue
        if int(c[CardCol.KEYWORD_BITS]) & _ETERNAL_KEYWORD_BIT:
            continue
        cid = int(c[CardCol.CARD_ID])
        if cid <= 1:
            continue
        nm = vocab.name("card", cid)
        if nm in UNREMOVABLE_CARDS:
            continue
        upg = int(c[CardCol.UPGRADE_LEVEL])
        ench = int(c[CardCol.ENCHANT_ID])
        ukey = (cid, upg, ench)
        if ukey in seen_keys:
            continue
        seen_keys.add(ukey)
        out.append((ri, cid, nm, upg, ench))
    return out


def build_exhaustive_pool_and_deck_probes(
    frame: Frame,
    vocab: Any,
    catalog_cards: dict[str, list[dict[str, Any]]] | None,
    *,
    char_name: str,
    add_group: str = "deck_synergy",
    id_prefix: str = "deck",
    lang: str = "zh",
    card_label_fn: Callable[[str, int], str] | None = None,
    force_add_only: bool = False,
    wrap_shop_legality: bool = False,
) -> list[dict[str, Any]]:
    """Scheme B: 100% character single-player card pool 1-card swap/add (no Colorless) + 100% current-deck 1-card removal."""
    en = (lang or "").lower().startswith("en")
    specs: list[dict[str, Any]] = []

    def _maybe_wrap_shop(fn: Callable[[bytes], bytes | None]) -> Callable[[bytes], bytes | None]:
        if not wrap_shop_legality:
            return fn
        return lambda b, orig=fn: (rebuild_shop_legality(res, vocab) if (res := orig(b)) is not None else None)

    # Part 1: 100% single-player character card pool (<CHAR>_CARD_POOL only, excluding Colorless & MultiplayerOnly)
    if catalog_cards:
        pool_cards = list_character_singleplayer_pool(vocab, catalog_cards, char_name)
        n_basics, basic_nm = (0, "") if force_add_only else count_replaceable_basics(frame, vocab)
        ctrl_candidates = ARCHETYPE_ANCHORS.get(char_name, {}).get("control") or []

        if n_basics >= 1 and basic_nm:
            basic_disp = _card_disp(basic_nm, card_label_fn, 0)
            ctrl_nm = next((c for c in ctrl_candidates if c != basic_nm and _catalog_has_card(catalog_cards, vocab, c)), None)
            ctrl1_id: str | None = None
            ctrl2_spec: dict[str, Any] | None = None
            if ctrl_nm is not None:
                ctrl1_id = f"ctrl_{id_prefix}_rep1"
                ctrl_disp = _card_disp(ctrl_nm, card_label_fn, 0)
                specs.append({
                    "id": ctrl1_id,
                    "group": "control",
                    "dose": 1,
                    "label": f"[Control] 1x {basic_disp} -> 1x {ctrl_disp}" if en else f"[中性对照] 1张{basic_disp} → 1张{ctrl_disp}",
                    "is_control": True,
                    "apply": _maybe_wrap_shop(lambda b, an=ctrl_nm: replace_basic_deck_cards(b, vocab, catalog_cards, an, count=1)),
                })
                if n_basics >= 2:
                    ctrl2_spec = {
                        "id": f"ctrl_{id_prefix}_rep2",
                        "group": "control",
                        "dose": 2,
                        "label": f"[Control] 2x {basic_disp} -> 2x {ctrl_disp}" if en else f"[中性对照] 2张{basic_disp} → 2张{ctrl_disp}",
                        "is_control": True,
                        "apply": _maybe_wrap_shop(lambda b, an=ctrl_nm: replace_basic_deck_cards(b, vocab, catalog_cards, an, count=2)),
                    }

            alt_basics, alt_basic_nm = count_replaceable_basics(
                frame, vocab, exclude_card_names=frozenset({basic_nm})
            )
            for anc_nm in pool_cards:
                anc_disp = _card_disp(anc_nm, card_label_fn, 0)
                root = f"{id_prefix}_{anc_nm.lower()}"
                if anc_nm == basic_nm:
                    # Test 100% of <CHAR>_CARD_POOL including STRIKE_<CHAR>: swap 1x DEFEND -> 1x STRIKE if available, else +1x STRIKE.
                    if alt_basics >= 1 and alt_basic_nm:
                        alt_disp = _card_disp(alt_basic_nm, card_label_fn, 0)
                        excl_set = frozenset({anc_nm})
                        esc_alt: dict[str, Any] | None = None
                        if alt_basics >= 2:
                            esc_alt = {
                                "id": f"{id_prefix}_rep2_pool_{anc_nm.lower()}",
                                "group": add_group,
                                "dose": 2,
                                "is_pool_scan": True,
                                "anchor_root": root,
                                "label": (
                                    f"Deck already has 2x [{anc_disp}] (replacing 2x {alt_disp})"
                                    if en else f"卡组多 2 张 [{anc_disp}]（替换 2 张{alt_disp}）"
                                ),
                                "control_id": None,
                                "apply": _maybe_wrap_shop(
                                    lambda b, an=anc_nm, ex=excl_set: replace_basic_deck_cards(
                                        b, vocab, catalog_cards, an, count=2, exclude_card_names=ex
                                    )
                                ),
                            }
                        specs.append({
                            "id": f"{id_prefix}_rep1_pool_{anc_nm.lower()}",
                            "group": add_group,
                            "dose": 1,
                            "is_pool_scan": True,
                            "anchor_root": root,
                            "label": (
                                f"Deck already has 1x [{anc_disp}] (replacing 1x {alt_disp})"
                                if en else f"卡组多 1 张 [{anc_disp}]（替换 1 张{alt_disp}）"
                            ),
                            "control_id": None,
                            "apply": _maybe_wrap_shop(
                                lambda b, an=anc_nm, ex=excl_set: replace_basic_deck_cards(
                                    b, vocab, catalog_cards, an, count=1, exclude_card_names=ex
                                )
                            ),
                            "escalate_spec": esc_alt,
                            "escalate_control_spec": None,
                        })
                    else:
                        esc_add = {
                            "id": f"{id_prefix}_add2_pool_{anc_nm.lower()}",
                            "group": add_group,
                            "dose": 2,
                            "is_pool_scan": True,
                            "anchor_root": root,
                            "label": f"Deck gains 2x [{anc_disp}]" if en else f"卡组补 2 张 [{anc_disp}]",
                            "control_id": None,
                            "apply": _maybe_wrap_shop(lambda b, an=anc_nm: add_deck_cards(b, vocab, catalog_cards, [(an, 0, 2)])),
                        }
                        specs.append({
                            "id": f"{id_prefix}_add1_pool_{anc_nm.lower()}",
                            "group": add_group,
                            "dose": 1,
                            "is_pool_scan": True,
                            "anchor_root": root,
                            "label": f"Deck gains 1x [{anc_disp}]" if en else f"卡组补 1 张 [{anc_disp}]",
                            "control_id": None,
                            "apply": _maybe_wrap_shop(lambda b, an=anc_nm: add_deck_cards(b, vocab, catalog_cards, [(an, 0, 1)])),
                            "escalate_spec": esc_add,
                            "escalate_control_spec": None,
                        })
                    continue
                basic_rm_ctrl_id = f"{id_prefix}_rm_{basic_nm.lower()}"
                use_ctrl1 = basic_rm_ctrl_id if anc_nm == ctrl_nm else ctrl1_id
                use_ctrl2 = None if (ctrl2_spec is None or anc_nm == ctrl_nm) else ctrl2_spec["id"]
                esc_spec: dict[str, Any] | None = None
                if n_basics >= 2:
                    esc_spec = {
                        "id": f"{id_prefix}_rep2_pool_{anc_nm.lower()}",
                        "group": add_group,
                        "dose": 2,
                        "is_pool_scan": True,
                        "anchor_root": root,
                        "label": (
                            f"Deck already has 2x [{anc_disp}] (replacing 2 basics)"
                            if en else f"卡组已有 2 张 [{anc_disp}]（等牌数替换 2 张基础牌）"
                        ),
                        "control_id": use_ctrl2,
                        "apply": _maybe_wrap_shop(lambda b, an=anc_nm: replace_basic_deck_cards(b, vocab, catalog_cards, an, count=2)),
                    }
                specs.append({
                    "id": f"{id_prefix}_rep1_pool_{anc_nm.lower()}",
                    "group": add_group,
                    "dose": 1,
                    "is_pool_scan": True,
                    "anchor_root": root,
                    "label": (
                        f"Deck already has 1x [{anc_disp}] (replacing 1x {basic_disp})"
                        if en else f"卡组已有 1 张 [{anc_disp}]（替换 1 张{basic_disp}）"
                    ),
                    "control_id": use_ctrl1,
                    "apply": _maybe_wrap_shop(lambda b, an=anc_nm: replace_basic_deck_cards(b, vocab, catalog_cards, an, count=1)),
                    "escalate_spec": esc_spec,
                    "escalate_control_spec": ctrl2_spec if use_ctrl2 is not None else None,
                })
        else:
            ctrl_nm = next((c for c in ctrl_candidates if _catalog_has_card(catalog_cards, vocab, c)), None)
            ctrl1_id = None
            ctrl2_spec = None
            if ctrl_nm is not None:
                ctrl1_id = f"ctrl_{id_prefix}_add1"
                ctrl_disp = _card_disp(ctrl_nm, card_label_fn, 0)
                specs.append({
                    "id": ctrl1_id,
                    "group": "control",
                    "dose": 1,
                    "label": f"[Control] +1x {ctrl_disp}" if en else f"[中性对照] +1张{ctrl_disp}",
                    "is_control": True,
                    "apply": _maybe_wrap_shop(lambda b, an=ctrl_nm: add_deck_cards(b, vocab, catalog_cards, [(an, 0, 1)])),
                })
                ctrl2_spec = {
                    "id": f"ctrl_{id_prefix}_add2",
                    "group": "control",
                    "dose": 2,
                    "label": f"[Control] +2x {ctrl_disp}" if en else f"[中性对照] +2张{ctrl_disp}",
                    "is_control": True,
                    "apply": _maybe_wrap_shop(lambda b, an=ctrl_nm: add_deck_cards(b, vocab, catalog_cards, [(an, 0, 2)])),
                }
            for anc_nm in pool_cards:
                anc_disp = _card_disp(anc_nm, card_label_fn, 0)
                root = f"{id_prefix}_{anc_nm.lower()}"
                basic_rm_ctrl_id = f"{id_prefix}_rm_{basic_nm.lower()}"
                use_ctrl1 = basic_rm_ctrl_id if anc_nm == ctrl_nm else ctrl1_id
                use_ctrl2 = None if (ctrl2_spec is None or anc_nm == ctrl_nm) else ctrl2_spec["id"]
                esc_spec = {
                    "id": f"{id_prefix}_add2_pool_{anc_nm.lower()}",
                    "group": add_group,
                    "dose": 2,
                    "is_pool_scan": True,
                    "anchor_root": root,
                    "label": f"Deck gains 2x [{anc_disp}]" if en else f"卡组补 2 张 [{anc_disp}]",
                    "control_id": use_ctrl2,
                    "apply": _maybe_wrap_shop(lambda b, an=anc_nm: add_deck_cards(b, vocab, catalog_cards, [(an, 0, 2)])),
                }
                specs.append({
                    "id": f"{id_prefix}_add1_pool_{anc_nm.lower()}",
                    "group": add_group,
                    "dose": 1,
                    "is_pool_scan": True,
                    "anchor_root": root,
                    "label": f"Deck gains 1x [{anc_disp}]" if en else f"卡组补 1 张 [{anc_disp}]",
                    "control_id": use_ctrl1,
                    "apply": _maybe_wrap_shop(lambda b, an=anc_nm: add_deck_cards(b, vocab, catalog_cards, [(an, 0, 1)])),
                    "escalate_spec": esc_spec,
                    "escalate_control_spec": ctrl2_spec if use_ctrl2 is not None else None,
                })

    # Part 2: 100% exhaustive 1-card removal across every legally removable card row in current Zone.DECK
    for _, cid_rm, nm, upg, ench in list_all_removable_deck_cards(frame, vocab):
        disp = _card_disp(nm, card_label_fn, upg)
        if ench > 1 and "enchantment" in getattr(vocab, "categories", {}):
            enm = vocab.name("enchantment", ench)
            disp = f"{disp} ({enm})"
        rm_suffix = f"{nm.lower()}_u{upg}_e{ench}" if (upg > 0 or ench > 0) else nm.lower()
        specs.append({
            "id": f"{id_prefix}_rm_{rm_suffix}",
            "group": "deck_remove",
            "is_deck_remove_scan": True,
            "label": f"Remove 1x [{disp}] from deck" if en else f"移出卡组中 1 张 [{disp}]",
            "apply": _maybe_wrap_shop(
                lambda b, cv=cid_rm, ul=upg, ei=ench: remove_deck_card_by_id(
                    b, cv, count=1, upgrade_level=ul, enchant_id=ei
                )
            ),
        })

    return specs


def build_deck_anchor_ladder_specs(
    frame: Frame,
    vocab: Any,
    catalog_cards: dict[str, list[dict[str, Any]]],
    *,
    char_name: str,
    anchors: list[tuple[str, str]],
    group: str,
    id_prefix: str,
    lang: str = "zh",
    card_label_fn: Callable[[str, int], str] | None = None,
    force_add_only: bool = False,
) -> list[dict[str, Any]]:
    """Build 1->2 card adaptive dose-ladder specs with equal-deck-size basic replacement and neutral controls.

    Stage 1 always tests 1 card (minimal perturbation). Only non-flipping Stage-1 anchors that narrow the
    logit gap by >= 0.08 escalate to 2 cards in Stage 2 inside evaluate_probes_with_beam2.
    """
    en = (lang or "").lower().startswith("en")
    specs: list[dict[str, Any]] = []
    if not anchors:
        return specs

    n_basics, basic_nm = (0, "") if force_add_only else count_replaceable_basics(frame, vocab)
    ctrl_candidates = ARCHETYPE_ANCHORS.get(char_name, {}).get("control") or []

    if n_basics >= 1 and basic_nm:
        basic_disp = _card_disp(basic_nm, card_label_fn, 0)
        ctrl_nm = next((c for c in ctrl_candidates if c != basic_nm and _catalog_has_card(catalog_cards, vocab, c)), None)
        ctrl1_id: str | None = None
        ctrl2_spec: dict[str, Any] | None = None
        if ctrl_nm is not None:
            ctrl1_id = f"ctrl_{id_prefix}_rep1"
            ctrl_disp = _card_disp(ctrl_nm, card_label_fn, 0)
            specs.append({
                "id": ctrl1_id,
                "group": "control",
                "dose": 1,
                "label": f"[Control] 1x {basic_disp} -> 1x {ctrl_disp}" if en else f"[中性对照] 1张{basic_disp} → 1张{ctrl_disp}",
                "is_control": True,
                "apply": lambda b, an=ctrl_nm: replace_basic_deck_cards(b, vocab, catalog_cards, an, count=1),
            })
            if n_basics >= 2:
                ctrl2_spec = {
                    "id": f"ctrl_{id_prefix}_rep2",
                    "group": "control",
                    "dose": 2,
                    "label": f"[Control] 2x {basic_disp} -> 2x {ctrl_disp}" if en else f"[中性对照] 2张{basic_disp} → 2张{ctrl_disp}",
                    "is_control": True,
                    "apply": lambda b, an=ctrl_nm: replace_basic_deck_cards(b, vocab, catalog_cards, an, count=2),
                }

        for tag, anc_nm in anchors:
            anc_disp = _card_disp(anc_nm, card_label_fn, 0)
            root = f"{id_prefix}_{anc_nm.lower()}"
            esc_spec: dict[str, Any] | None = None
            if n_basics >= 2:
                esc_spec = {
                    "id": f"{id_prefix}_rep2_{tag}_{anc_nm.lower()}",
                    "group": group,
                    "dose": 2,
                    "anchor_root": root,
                    "label": (
                        f"Deck already has 2x [{anc_disp}] (replacing 2 basics)"
                        if en else f"卡组已有 2 张 [{anc_disp}]（等牌数替换 2 张基础牌）"
                    ),
                    "control_id": ctrl2_spec["id"] if ctrl2_spec is not None else None,
                    "apply": lambda b, an=anc_nm: replace_basic_deck_cards(b, vocab, catalog_cards, an, count=2),
                }
            specs.append({
                "id": f"{id_prefix}_rep1_{tag}_{anc_nm.lower()}",
                "group": group,
                "dose": 1,
                "anchor_root": root,
                "label": (
                    f"Deck already has 1x [{anc_disp}] (replacing 1x {basic_disp})"
                    if en else f"卡组已有 1 张 [{anc_disp}]（替换 1 张{basic_disp}）"
                ),
                "control_id": ctrl1_id,
                "apply": lambda b, an=anc_nm: replace_basic_deck_cards(b, vocab, catalog_cards, an, count=1),
                "escalate_spec": esc_spec,
                "escalate_control_spec": ctrl2_spec,
            })
    else:
        ctrl_nm = next((c for c in ctrl_candidates if _catalog_has_card(catalog_cards, vocab, c)), None)
        ctrl1_id = None
        ctrl2_spec = None
        if ctrl_nm is not None:
            ctrl1_id = f"ctrl_{id_prefix}_add1"
            ctrl_disp = _card_disp(ctrl_nm, card_label_fn, 0)
            specs.append({
                "id": ctrl1_id,
                "group": "control",
                "dose": 1,
                "label": f"[Control] +1x {ctrl_disp}" if en else f"[中性对照] +1张{ctrl_disp}",
                "is_control": True,
                "apply": lambda b, an=ctrl_nm: add_deck_cards(b, vocab, catalog_cards, [(an, 0, 1)]),
            })
            ctrl2_spec = {
                "id": f"ctrl_{id_prefix}_add2",
                "group": "control",
                "dose": 2,
                "label": f"[Control] +2x {ctrl_disp}" if en else f"[中性对照] +2张{ctrl_disp}",
                "is_control": True,
                "apply": lambda b, an=ctrl_nm: add_deck_cards(b, vocab, catalog_cards, [(an, 0, 2)]),
            }
        for tag, anc_nm in anchors:
            anc_disp = _card_disp(anc_nm, card_label_fn, 0)
            root = f"{id_prefix}_{anc_nm.lower()}"
            esc_spec = {
                "id": f"{id_prefix}_add2_{tag}_{anc_nm.lower()}",
                "group": group,
                "dose": 2,
                "anchor_root": root,
                "label": f"Deck gains 2x [{anc_disp}]" if en else f"卡组补 2 张 [{anc_disp}]",
                "control_id": ctrl2_spec["id"] if ctrl2_spec is not None else None,
                "apply": lambda b, an=anc_nm: add_deck_cards(b, vocab, catalog_cards, [(an, 0, 2)]),
            }
            specs.append({
                "id": f"{id_prefix}_add1_{tag}_{anc_nm.lower()}",
                "group": group,
                "dose": 1,
                "anchor_root": root,
                "label": f"Deck gains 1x [{anc_disp}]" if en else f"卡组补 1 张 [{anc_disp}]",
                "control_id": ctrl1_id,
                "apply": lambda b, an=anc_nm: add_deck_cards(b, vocab, catalog_cards, [(an, 0, 1)]),
                "escalate_spec": esc_spec,
                "escalate_control_spec": ctrl2_spec,
            })

    return specs


def build_common_state_probes(
    frame: Frame,
    vocab: Any,
    *,
    lang: str = "zh",
    include_energy: bool = True,
    include_boss: bool = True,
    include_relics: bool = True,
    include_potions: bool = True,
    max_relics: int = 2,
    relic_label_fn: Callable[[str], str] | None = None,
    enc_label_fn: Callable[[str], str] | None = None,
) -> list[dict[str, Any]]:
    """Build reusable schema-valid state probes (Energy, Boss swap, clean Relic removal, Potion clear/add)."""
    en = (lang or "").lower().startswith("en")
    specs: list[dict[str, Any]] = []
    seats = frame.table(Table.SEATS)
    if len(seats) == 0:
        return specs

    # 1. Max Energy +1
    if include_energy:
        cur_e = int(seats[0, SeatCol.MAX_ENERGY])
        if 1 <= cur_e < 6:
            specs.append({
                "id": "energy_plus_1",
                "group": "energy",
                "label": f"Max energy {cur_e} -> {cur_e + 1}" if en else f"基础能量上限 {cur_e} → {cur_e + 1}",
                "apply": lambda b, ne=cur_e + 1: mutate_max_energy(b, ne),
            })

    # 2. Act Boss swap (other 2 bosses of current act)
    if include_boss:
        act_nm = vocab.name("act", int(frame.gvals[G.ACT_ID]))
        cur_boss_id = int(frame.gvals[G.BOSS_ENCOUNTER])
        cur_boss_nm = vocab.name("encounter", cur_boss_id) if cur_boss_id > 1 else ""
        if act_nm in ACT_ENCOUNTERS and cur_boss_nm in ACT_ENCOUNTERS[act_nm]["bosses"]:
            for alt_b in ACT_ENCOUNTERS[act_nm]["bosses"]:
                if alt_b != cur_boss_nm:
                    b_disp = enc_label_fn(alt_b) if callable(enc_label_fn) else ENCOUNTER_ZH.get(alt_b, alt_b)
                    specs.append({
                        "id": f"boss_{alt_b.lower()}",
                        "group": "boss",
                        "label": f"Act Boss -> {b_disp}" if en else f"本幕 Boss 换为 {b_disp}",
                        "apply": lambda b, bn=alt_b: mutate_boss_encounter(b, vocab, bn),
                    })

    # 3. Clean Relic removal (zero phantom ZONE=0 rows, prioritizing non-starter build/combat relics!)
    if include_relics:
        for _, rid, rnm in prioritize_owned_relics(frame, vocab, max_relics=max_relics):
            rdisp = relic_label_fn(rnm) if callable(relic_label_fn) else rnm
            specs.append({
                "id": f"rm_relic_{rnm.lower()}",
                "group": "relic",
                "label": f"Without relic [{rdisp}]" if en else f"移除遗物 [{rdisp}]",
                "apply": lambda b, tid=int(rid): remove_relic_by_id(b, tid),
            })

    # 4. Potion belt toggle (clear if carrying, or add strong combat potion if empty slot)
    if include_potions:
        pots = frame.table(Table.POTIONS)
        owned_pots = [
            i for i in range(len(pots))
            if int(pots[i, PotionCol.ZONE]) == int(ItemZone.OWNED) and int(pots[i, PotionCol.SEAT]) == 0
        ]
        n_slots = int(seats[0, SeatCol.POTION_SLOTS])
        if owned_pots:
            specs.append({
                "id": "clear_potions",
                "group": "potion",
                "label": "Empty potion belt (0 potions)" if en else "清空腰带药水（0 瓶药水）",
                "apply": lambda b: clear_owned_potions(b),
            })
        if len(owned_pots) < n_slots:
            for pname in DEFAULT_COMBAT_POTIONS:
                if vocab.id("potion", pname) > 1:
                    p_disp = "Block Potion" if (en and pname == "BLOCK_POTION") else ("格挡药水" if pname == "BLOCK_POTION" else pname)
                    specs.append({
                        "id": f"add_potion_{pname.lower()}",
                        "group": "potion",
                        "label": f"Add [{p_disp}] to belt" if en else f"腰带补充 1 瓶 [{p_disp}]",
                        "apply": lambda b, pn=pname: add_owned_potion(b, vocab, pn),
                    })
                    break

    return specs


def build_unified_ablation_report(
    *,
    screen_kind: str,
    scorer: VerifiedReplayScorer,
    action_labels: list[str],
    focus_idx: int | None,
    boundaries: list[dict[str, Any]],
    probes: list[dict[str, Any]],
    combo_flips: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
    lang: str = "zh",
    t0: float | None = None,
) -> dict[str, Any]:
    """Assemble standardized, honest player-readable ablation output shared across all screens."""
    en = (lang or "").lower().startswith("en")
    base = scorer.base_scored
    assert base is not None
    top_idx = base.top_row
    top_lbl = action_labels[top_idx] if top_idx < len(action_labels) else base.top_key
    ru_idx = base.ranked[1][0] if len(base.ranked) >= 2 else None
    ru_lbl = action_labels[ru_idx] if (ru_idx is not None and ru_idx < len(action_labels)) else ""
    focus_row = focus_idx if (focus_idx is not None and focus_idx != top_idx) else ru_idx
    focus_lbl = action_labels[focus_row] if (focus_row is not None and focus_row < len(action_labels)) else ""

    margin = None
    if focus_row is not None and 0 <= focus_row < len(base.raw_logits):
        za = float(base.raw_logits[top_idx])
        zb = float(base.raw_logits[focus_row])
        if math.isfinite(za) and math.isfinite(zb):
            margin = round(za - zb, 4)

    all_probe_flips = [p for p in probes if p.get("flipped") and not p.get("is_control")]
    dose1_flips = [p for p in all_probe_flips if int(p.get("dose") or 1) <= 1]
    dose2_flips = [p for p in all_probe_flips if int(p.get("dose") or 1) >= 2]
    ctrl_flips = [p for p in probes if p.get("flipped") and p.get("is_control")]
    has_single = bool(boundaries or dose1_flips)
    has_combo = bool(combo_flips or dose2_flips)
    counts = scorer.coverage
    stage1_incomplete = bool(getattr(scorer, "stage1_incomplete", False))
    tested = counts.numeric_points + sum(not p.get("is_control") for p in probes) + counts.combinations
    if has_single:
        verdict_kind = "flipped_single"
    elif has_combo:
        verdict_kind = "flipped_combo"
    elif not tested or counts.unresolved or stage1_incomplete:
        verdict_kind = "unavailable"
    else:
        verdict_kind = "no_flip_observed"

    bullets_zh: list[str] = []
    bullets_en: list[str] = []

    for bd in boundaries:
        dim = bd.get("dim", "hp")
        th, keep = bd["threshold"], bd["adjacent_keep"]
        nl = bd["new_top_label"]
        zh, english, unit = {
            "hp": ("血量", "HP", " HP"),
            "gold": ("金币", "Gold", "G"),
            "price": (f"[{bd.get('item_label', nl)}] 价格", f"Price of [{bd.get('item_label', nl)}]", "G"),
            "var_cost": (f"{bd.get('option_label', '')} {bd.get('var_label', '代价')}".strip(),
                         f"{bd.get('option_label', '')} {bd.get('var_label', 'Cost')}".strip(), ""),
            "intent_dmg": ("敌方来伤", "Incoming damage", ""),
        }.get(dim, (dim, dim, ""))
        bullets_zh.append(f"{zh}为 {th}{unit} 时改选 [{nl}]，为 {keep}{unit} 时仍选 [{top_lbl}]")
        bullets_en.append(f"{english} at {th}{unit} switches to [{nl}]. At {keep}{unit} it keeps [{top_lbl}].")

    for sf in dose1_flips[:4]:
        bullets_zh.append(f"若「{sf['label']}」→ 策略改选 [{sf['new_top_label']}]")
        bullets_en.append(f"If [{sf['label']}] -> switches to [{sf['new_top_label']}]")

    if not has_single:
        for sf in dose2_flips[:4]:
            bullets_zh.append(f"单张卡均未改选，双卡回退：若「{sf['label']}」→ 策略改选 [{sf['new_top_label']}]")
            bullets_en.append(f"No 1-card flip; 2-card fallback: if [{sf['label']}] -> switches to [{sf['new_top_label']}]")

        for cf in combo_flips[:2]:
            joined = " + ".join(cf["labels"])
            bullets_zh.append(f"两项分别测试时首选不变，组合「{joined}」→ 改选 [{cf['new_top_label']}]")
            bullets_en.append(f"Two-factor combination [{joined}] -> switches to [{cf['new_top_label']}]")

    non_flips = [
        p for p in probes
        if not p["flipped"] and not p.get("is_control") and p.get("delta_d_a_b") is not None and p["delta_d_a_b"] < -0.10
    ]
    non_flips.sort(key=lambda x: float(x["delta_d_a_b"]))
    if verdict_kind == "unavailable":
        if counts.unresolved:
            bullets_zh.append("发现可能改选的条件，未能完成复核。")
            bullets_en.append("A possible switch could not be verified.")
        elif stage1_incomplete:
            bullets_zh.append("探测超时中断（全池/牌组扫描未完成），当前无法确认无改选结论。")
            bullets_en.append("Ablation scan timed out before completion; cannot confirm absence of switches.")
        else:
            bullets_zh.append("没有完成有效的条件测试，无法判断何时改选。")
            bullets_en.append("No usable intervention was tested. Switching conditions are unknown.")
    elif verdict_kind == "no_flip_observed":
        bullets_zh.append(f"已测条件下仍选 [{top_lbl}]，其他条件可能改选。")
        bullets_en.append(f"[{top_lbl}] stayed first in the tested cases. Other conditions are unknown.")
        if ctrl_flips and "label" in ctrl_flips[0] and "new_top_label" in ctrl_flips[0]:
            cf0 = ctrl_flips[0]
            bullets_zh.append(f"注：{cf0['label']} 自身已触发改选 [{cf0['new_top_label']}]，无单一池卡提供超额净效应。")
            bullets_en.append(f"Note: {cf0['label']} alone switched to [{cf0['new_top_label']}]; no pool card added extra net pull.")
        if non_flips:
            best_nf = non_flips[0]
            bullets_zh.append(f"已测条件中「{best_nf['label']}」最能缩小分差（{best_nf['delta_d_a_b']:+.2f} logit）。")
            bullets_en.append(f"[{best_nf['label']}] narrowed the gap most ({best_nf['delta_d_a_b']:+.2f} logit).")
    if counts.failed:
        bullets_zh.append("部分探测或复核未完成。")
        bullets_en.append("Some probes or verification steps did not complete.")

    extra_out: dict[str, Any] = dict(extra or {})
    st = scorer.scan_stats
    if st["pool_cards_tested"] > 0 or st["deck_removes_tested"] > 0:
        extra_out["exhaustive_scan"] = {
            "pool_cards_tested": int(st["pool_cards_tested"]),
            "deck_removes_tested": int(st["deck_removes_tested"]),
            "verified_add_flips": int(st["verified_add_flips"]),
            "verified_remove_flips": int(st["verified_remove_flips"]),
            "verified_dose2_fallback_flips": len(dose2_flips),
            "batch_flip_candidates": int(st["batch_flip_candidates"]),
            "unverified_extra_flips": int(st["unverified_extra_flips"]),
            "colorless_included": False,
        }
        if st["unverified_extra_flips"] > 0:
            bullets_zh.append(
                f"全池初筛另有 {st['unverified_extra_flips']} 项候选跨过改选线（为控制延迟，已单帧精确复核前 {_MAX_VERIFY_FLIPS} 项代表性翻转）。"
            )
            bullets_en.append(
                f"Batch scan flagged {st['unverified_extra_flips']} additional switch candidates "
                f"(top {_MAX_VERIFY_FLIPS} representative flips single-frame verified within budget)."
            )

    summary_zh = bullets_zh[0] if bullets_zh else f"当前首选 [{top_lbl}]"
    summary_en = bullets_en[0] if bullets_en else f"Current top pick: [{top_lbl}]"
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2) if t0 is not None else 0.0

    unavail_reason = (
        "unverified_switch"
        if counts.unresolved
        else ("timeout_incomplete" if stage1_incomplete else "no_valid_probes")
    )
    return {
        "status": "unavailable" if verdict_kind == "unavailable" else "verified",
        **({"reason": unavail_reason} if verdict_kind == "unavailable" else {}),
        "coverage": {"tested": tested, "failed": counts.failed, "unresolved": counts.unresolved,
                     "numeric_points": counts.numeric_points, "combinations": counts.combinations},
        "screen_kind": screen_kind,
        "verdict_kind": verdict_kind,
        "baseline": {
            "top_action_idx": top_idx,
            "top_key": base.top_key,
            "top_label": top_lbl,
            "top_prob": round(float(base.top_prob), 4),
            "focus_action_idx": focus_row,
            "focus_label": focus_lbl,
            "margin_logit": margin,
            "replay_max_prob_err": round(scorer.replay_max_prob_err, 7),
            "replay_max_logit_err": round(scorer.replay_max_logit_err, 6),
        },
        "boundaries": boundaries,
        "probes": probes,
        "combo_flips": combo_flips,
        "strongest_closers": non_flips[:3],
        "extra": extra_out,
        "summary": summary_en if en else summary_zh,
        "summary_zh": summary_zh,
        "summary_en": summary_en,
        "bullets": bullets_en if en else bullets_zh,
        "bullets_zh": bullets_zh,
        "bullets_en": bullets_en,
        "n_forwards": scorer.n_forwards,
        "n_cache_hits": scorer.n_cache_hits,
        "elapsed_ms": elapsed_ms,
    }


def build_attribution_from_ablation(
    abl: dict[str, Any],
    action_labels: list[str],
    *,
    lang: str = "zh",
) -> dict[str, Any]:
    """Synthesize wire-compatible ``rationale.model_attribution`` from a verified ablation report in 0 extra forwards."""
    is_en = (lang or "zh").strip().lower().startswith("en")
    base = abl.get("baseline") or {}
    top1_idx = int(base.get("top_action_idx", 0))
    top1_lbl = str(base.get("top_label") or (action_labels[top1_idx] if 0 <= top1_idx < len(action_labels) else f"#{top1_idx}"))
    focus_raw = base.get("focus_action_idx")
    top2_idx = int(focus_raw) if isinstance(focus_raw, int) and focus_raw >= 0 else (1 if top1_idx == 0 else 0)
    top2_lbl = str(base.get("focus_label") or (action_labels[top2_idx] if 0 <= top2_idx < len(action_labels) else f"#{top2_idx}"))
    raw_margin = base.get("margin_logit")
    base_margin = round(float(raw_margin), 3) if isinstance(raw_margin, (int, float)) and math.isfinite(float(raw_margin)) else 0.0

    drivers: list[dict[str, Any]] = []
    verified_flips: list[dict[str, Any]] = []

    for bd in abl.get("boundaries") or []:
        new_idx = int(bd.get("new_top_base_idx", -1))
        new_lbl = str(bd.get("new_top_label", ""))
        dim = str(bd.get("dim", "hp"))
        th = bd.get("threshold")
        cond = f"{dim}={th}"
        rec = {
            "perturbation": f"boundary_{dim}_{th}",
            "condition_zh": cond,
            "flipped": True,
            "new_top_idx": new_idx,
            "new_top_label": new_lbl,
            "base_margin": base_margin,
            "new_margin": round(-0.01, 3),
            "delta_margin": round(-base_margin - 0.01, 3),
        }
        verified_flips.append(rec)

    for p in abl.get("probes") or []:
        if p.get("is_control"):
            continue
        dm = p.get("delta_d_a_b")
        d_val = float(dm) if isinstance(dm, (int, float)) and math.isfinite(float(dm)) else 0.0
        na = p.get("d_a_b_after")
        n_val = float(na) if isinstance(na, (int, float)) and math.isfinite(float(na)) else (base_margin + d_val)
        rec = {
            "perturbation": str(p.get("id", "probe")),
            "condition_zh": str(p.get("label", "")),
            "flipped": bool(p.get("flipped", False)),
            "new_top_idx": int(p.get("new_top_base_idx", -1)),
            "new_top_label": str(p.get("new_top_label", "")),
            "base_margin": base_margin,
            "new_margin": round(n_val, 3),
            "delta_margin": round(d_val, 3),
        }
        drivers.append(rec)
        if rec["flipped"]:
            verified_flips.append(rec)

    drivers.sort(key=lambda x: abs(float(x["delta_margin"])), reverse=True)
    bullets = list((abl.get("bullets_en") if is_en else abl.get("bullets_zh")) or abl.get("bullets") or [])[:3]
    if not bullets:
        bullets = [
            f"Verified shadow-session replay on [{top1_lbl}] vs [{top2_lbl}]."
            if is_en else f"已在影子策略会话中完成 [{top1_lbl}] 与 [{top2_lbl}] 的单帧校验消融。"
        ]

    return {
        "mode": "isolated_scores",
        "source": "unified_ablation",
        "top1_idx": top1_idx,
        "top1_label": top1_lbl,
        "top2_idx": top2_idx,
        "top2_label": top2_lbl,
        "base_margin": base_margin,
        "n_tested": int((abl.get("coverage") or {}).get("tested", len(drivers))),
        "verified_flips": verified_flips,
        "isolated_rank_changes": verified_flips,
        "top_drivers": drivers[:3],
        "bullets": bullets,
    }


def unavailable_ablation(screen_kind: str, reason: str, lang: str = "zh") -> dict[str, Any]:
    en = (lang or "").lower().startswith("en")
    msg = (
        f"Ablation unavailable ({reason})."
        if en
        else f"当前局面暂无法完成全自动消融（{reason}）。"
    )
    return {
        "status": "unavailable",
        "screen_kind": screen_kind,
        "reason": reason,
        "verdict_kind": "unavailable",
        "boundaries": [],
        "probes": [],
        "combo_flips": [],
        "summary": msg,
        "bullets": [],
    }


def _resolve_catalog_cards(slot: Any, vocab_dir: Path | None, catalog_cards: dict[str, list[dict[str, Any]]] | None) -> dict[str, list[dict[str, Any]]] | None:
    if catalog_cards is not None:
        return catalog_cards
    vdir = vocab_dir or getattr(slot, "vocab_dir", None)
    if vdir is None:
        eng = getattr(slot, "engine", None)
        if eng is not None and getattr(eng.model, "vocab_path", None) is not None:
            vdir = eng.model.vocab_path.parent
    if vdir is not None and (Path(vdir) / "catalog.json").is_file():
        try:
            return load_card_catalog(Path(vdir))
        except Exception:
            return None
    return None


def _card_disp(name: str, card_label_fn: Callable[[str, int], str] | None, upg: int = 0) -> str:
    if callable(card_label_fn):
        try:
            return card_label_fn(name, upg)
        except TypeError:
            return card_label_fn(name)  # type: ignore[misc]
    return f"{name}+" if upg > 0 else name


def _catalog_has_card(catalog_cards: dict[str, list[dict[str, Any]]] | None, vocab: Any, card_name: str) -> bool:
    cid = vocab.id("card", card_name)
    if cid <= 1:
        return False
    if catalog_cards is None:
        return True
    return str(cid) in catalog_cards


def _catalog_card_info(catalog_cards: dict[str, list[dict[str, Any]]] | None, vocab: Any, card_name: str) -> dict[str, Any]:
    if catalog_cards is None:
        return {}
    cid = vocab.id("card", card_name)
    if cid <= 1:
        return {}
    rows = catalog_cards.get(str(cid))
    return rows[0] if rows else {}


def _pick_mechanism_anchors_for_offers(
    frame: Frame,
    vocab: Any,
    catalog_cards: dict[str, list[dict[str, Any]]] | None,
    *,
    max_anchors: int = 3,
) -> tuple[str, list[tuple[str, str]], list[str]]:
    """Infer character name, top mechanism anchor cards [(tag, card_name)], and offered card names for ALL 6 classes."""
    seats = frame.table(Table.SEATS)
    char_name = vocab.name("character", int(seats[0, SeatCol.CHARACTER_ID])).upper() if len(seats) > 0 else "IRONCLAD"
    char_anchors = ARCHETYPE_ANCHORS.get(char_name) or ARCHETYPE_ANCHORS["IRONCLAD"]

    cards = frame.table(Table.CARDS)
    offered_names: list[str] = []
    detected_tags: list[str] = []
    for i in range(len(cards)):
        if int(cards[i, CardCol.ZONE]) == int(Zone.OFFER) and int(cards[i, CardCol.SEAT]) == 0:
            nm = vocab.name("card", int(cards[i, CardCol.CARD_ID]))
            offered_names.append(nm)
            info = _catalog_card_info(catalog_cards, vocab, nm)
            detected_tags.extend(detect_card_tags(info, nm))

    # Prioritize class-specific synergy tags before generic attack/block/draw
    generic_tags = {"attack", "block", "draw"}
    ordered_tags = [t for t in dict.fromkeys(detected_tags) if t not in generic_tags]
    ordered_tags.extend([t for t in dict.fromkeys(detected_tags) if t in generic_tags])
    # Always ensure at least 2 diverse mechanism anchors for this class
    for fallback_tag in char_anchors.keys():
        if fallback_tag != "control" and fallback_tag not in ordered_tags:
            ordered_tags.append(fallback_tag)

    picked: list[tuple[str, str]] = []
    seen_cards: set[str] = set()
    for tag in ordered_tags:
        cands = char_anchors.get(tag) or []
        chosen = None
        for cname in cands:
            if cname in seen_cards:
                continue
            if not _catalog_has_card(catalog_cards, vocab, cname):
                continue
            chosen = cname
            break
        if chosen is not None:
            picked.append((tag, chosen))
            seen_cards.add(chosen)
        if len(picked) >= max_anchors:
            break
    return char_name, picked, offered_names


def build_card_reward_probes(
    frame: Frame,
    vocab: Any,
    catalog_cards: dict[str, list[dict[str, Any]]] | None,
    *,
    top_row: int,
    focus_row: int | None,
    lang: str = "zh",
    card_label_fn: Callable[[str, int], str] | None = None,
    relic_label_fn: Callable[[str], str] | None = None,
    enc_label_fn: Callable[[str], str] | None = None,
) -> list[dict[str, Any]]:
    """Build orthogonal all-6-class CARD_REWARD ablation probes with 100% character pool + 100% current-deck removals."""
    en = (lang or "").lower().startswith("en")
    specs: list[dict[str, Any]] = []
    seats = frame.table(Table.SEATS)
    char_name = vocab.name("character", int(seats[0, SeatCol.CHARACTER_ID])).upper() if len(seats) > 0 else "IRONCLAD"

    if catalog_cards:
        # Upgrade runner-up / alternative OFFER card B (never upgrade top A so a_key stays invariant!)
        actions = frame.table(Table.ACTIONS)
        cards = frame.table(Table.CARDS)
        cand_rows = [r for r in ([focus_row] if focus_row is not None else []) if r != top_row]
        for ai in range(len(actions)):
            if ai != top_row and ai not in cand_rows and int(actions[ai, ActionCol.VERB]) == int(Verb.PICK_OFFER_CARD):
                cand_rows.append(ai)
        upg_added = 0
        for ai in cand_rows:
            if upg_added >= 2:
                break
            if 0 <= ai < len(actions) and int(actions[ai, ActionCol.VERB]) == int(Verb.PICK_OFFER_CARD):
                crow = int(actions[ai, ActionCol.SRC_ROW])
                if 0 <= crow < len(cards) and int(cards[crow, CardCol.UPGRADE_LEVEL]) == 0:
                    cnm = vocab.name("card", int(cards[crow, CardCol.CARD_ID]))
                    cpos = int(cards[crow, CardCol.POS])
                    cdisp = _card_disp(cnm, card_label_fn, 0)

                    def _apply_upg_offer(b: bytes, target_nm: str = cnm, target_pos: int = cpos) -> bytes | None:
                        fc = parse_frame(b, verify_hashes=True)
                        ct = fc.table(Table.CARDS)
                        tid = vocab.id("card", target_nm)
                        for ri in range(len(ct)):
                            if (
                                int(ct[ri, CardCol.ZONE]) == int(Zone.OFFER)
                                and int(ct[ri, CardCol.CARD_ID]) == tid
                                and int(ct[ri, CardCol.POS]) == target_pos
                                and int(ct[ri, CardCol.UPGRADE_LEVEL]) == 0
                            ):
                                return upgrade_card_row(b, vocab, catalog_cards, ri)
                        return None

                    specs.append({
                        "id": f"offer_upgrade_{cnm.lower()}_{cpos}",
                        "group": "offer_upgrade",
                        "label": f"Offered [{cdisp}] comes pre-upgraded (+)" if en else f"候选 [{cdisp}] 自带升级（+）",
                        "apply": _apply_upg_offer,
                    })
                    upg_added += 1

    # Shared state probes (Energy +1, Boss swap, prioritized non-starter Relic removal, Potion clear/add)
    specs.extend(
        build_common_state_probes(
            frame,
            vocab,
            lang=lang,
            include_energy=True,
            include_boss=True,
            include_relics=True,
            include_potions=True,
            max_relics=3,
            relic_label_fn=relic_label_fn,
            enc_label_fn=enc_label_fn,
        )
    )

    # Scheme B: 100% character single-player pool 1-card swap/add (no Colorless) + 100% current-deck 1-card removal
    specs.extend(
        build_exhaustive_pool_and_deck_probes(
            frame,
            vocab,
            catalog_cards,
            char_name=char_name,
            add_group="deck_synergy",
            id_prefix="deck",
            lang=lang,
            card_label_fn=card_label_fn,
        )
    )
    return specs


def run_card_reward_ablation(
    slot: Any,
    game_id: str,
    raw_bytes: bytes,
    pol_res: dict[str, Any] | None,
    action_labels: list[str],
    *,
    vocab_dir: Path | None = None,
    catalog_cards: dict[str, list[dict[str, Any]]] | None = None,
    focus_action_idx: int | None = None,
    card_label_fn: Callable[[str, int], str] | None = None,
    relic_label_fn: Callable[[str], str] | None = None,
    enc_label_fn: Callable[[str], str] | None = None,
    lang: str = "zh",
    time_limit: float = 4.0,
    cancelled: Callable[[], bool] | None = None,
    shared_raw_cache: dict[Any, Any] | None = None,
) -> dict[str, Any]:
    """Run full-auto all-6-class CARD_REWARD counterfactual ablation with HP binary boundary + Beam-2."""
    t0 = time.perf_counter()
    eng = getattr(slot, "engine", None)
    if eng is None or not pol_res or not pol_res.get("ok") or not raw_bytes:
        return unavailable_ablation("CARD_REWARD", "no_policy", lang=lang)
    cat = _resolve_catalog_cards(slot, vocab_dir, catalog_cards)
    scorer = VerifiedReplayScorer(
        slot, game_id, raw_bytes, pol_res, time_limit=time_limit, cancelled=cancelled, shared_raw_cache=shared_raw_cache
    )
    try:
        with eng.lock:
            if not scorer.open():
                return unavailable_ablation("CARD_REWARD", scorer.unavailable_reason or "unavailable", lang=lang)
            assert scorer.base_scored is not None
            base = scorer.base_scored
            frame = base.frame
            if frame.kind != Kind.CARD_REWARD or len(base.ranked) < 2:
                return unavailable_ablation("CARD_REWARD", "unsupported_screen", lang=lang)

            a_key = base.top_key
            focus_row = focus_action_idx if (focus_action_idx is not None and focus_action_idx != base.top_row) else base.ranked[1][0]
            b_key = base.row_to_key.get(focus_row)

            # 1. Sampled O(log N) HP binary boundary search
            boundaries: list[dict[str, Any]] = []
            seats = frame.table(Table.SEATS)
            if len(seats) > 0:
                cur_hp = int(seats[0, SeatCol.HP])
                max_hp = int(seats[0, SeatCol.MAX_HP])
                if 1 <= cur_hp <= max_hp <= 512 and max_hp > 1:
                    try:
                        hp_bounds = binary_search_threshold(
                            scorer,
                            lambda h: mutate_seat_hp(raw_bytes, h),
                            cur_hp,
                            1,
                            max_hp,
                            a_key=a_key,
                            action_labels=action_labels,
                        )
                        for bd in hp_bounds:
                            bd["dim"] = "hp"
                            boundaries.append(bd)
                    except TimeoutError:
                        scorer.coverage.failed += 1

            # 2. Orthogonal all-6-class probes + neutral controls + Beam-2 combo search
            probe_specs = build_card_reward_probes(
                frame,
                scorer.vocab,
                cat,
                top_row=base.top_row,
                focus_row=focus_row,
                lang=lang,
                card_label_fn=card_label_fn,
                relic_label_fn=relic_label_fn,
                enc_label_fn=enc_label_fn,
            )
            probes: list[dict[str, Any]] = []
            combo_flips: list[dict[str, Any]] = []
            try:
                probes, combo_flips = evaluate_probes_with_beam2(
                    scorer,
                    probe_specs,
                    a_key=a_key,
                    b_key=b_key,
                    action_labels=action_labels,
                    mut_label_fn=lambda sc, r: _label_mutated_action(sc, r, scorer.vocab, card_label_fn, lang=lang),
                    has_prior_single_flip=bool(boundaries),
                )
            except TimeoutError:
                scorer.coverage.failed += 1

            return build_unified_ablation_report(
                screen_kind="CARD_REWARD",
                scorer=scorer,
                action_labels=action_labels,
                focus_idx=focus_row,
                boundaries=boundaries,
                probes=probes,
                combo_flips=combo_flips,
                lang=lang,
                t0=t0,
            )
    except Exception as exc:
        log.warning("CARD_REWARD ablation failed: %s: %s", type(exc).__name__, exc)
        return unavailable_ablation("CARD_REWARD", f"error:{type(exc).__name__}", lang=lang)


def _label_shop_option(
    frame: Frame,
    opt_idx: int,
    vocab: Any,
    *,
    card_label_fn: Callable[[str, int], str] | None = None,
    relic_label_fn: Callable[[str], str] | None = None,
    potion_label_fn: Callable[[str], str] | None = None,
    lang: str = "zh",
    include_price: bool = False,
) -> str:
    en = (lang or "").lower().startswith("en")
    opts = frame.table(Table.OPTIONS)
    if not (0 <= opt_idx < len(opts)):
        return f"#{opt_idx}"
    rt = int(opts[opt_idx, OptionCol.REF_TABLE])
    rr = int(opts[opt_idx, OptionCol.REF_ROW])
    price = int(opts[opt_idx, OptionCol.PRICE])
    name = ""
    if rt == int(Table.CARDS):
        cards = frame.table(Table.CARDS)
        if 0 <= rr < len(cards):
            nm = vocab.name("card", int(cards[rr, CardCol.CARD_ID]))
            upg = int(cards[rr, CardCol.UPGRADE_LEVEL])
            name = _card_disp(nm, card_label_fn, upg)
    elif rt == int(Table.RELICS):
        rels = frame.table(Table.RELICS)
        if 0 <= rr < len(rels):
            nm = vocab.name("relic", int(rels[rr, RelicCol.RELIC_ID]))
            name = relic_label_fn(nm) if callable(relic_label_fn) else nm
    elif rt == int(Table.POTIONS):
        pots = frame.table(Table.POTIONS)
        if 0 <= rr < len(pots):
            nm = vocab.name("potion", int(pots[rr, PotionCol.POTION_ID]))
            name = potion_label_fn(nm) if callable(potion_label_fn) else nm
    elif rt < 0 and rr < 0:
        name = "Remove Card" if en else "删牌服务"
    if not name:
        name = f"Option #{opt_idx}"
    return f"{name} ({price}G)" if (include_price and price >= 0) else name


def _label_mutated_action(
    sc: ScoredFrame,
    row: int,
    vocab: Any,
    card_label_fn: Callable[[str, int], str] | None = None,
    *,
    relic_label_fn: Callable[[str], str] | None = None,
    potion_label_fn: Callable[[str], str] | None = None,
    lang: str = "zh",
) -> str:
    """Human-readable label for a mutated action row whose semantic_key wasn't in baseline (e.g. upgraded offer or unlocked shop item)."""
    actions = sc.frame.table(Table.ACTIONS)
    if not (0 <= row < len(actions)):
        return sc.row_to_key.get(row, f"#{row}")
    verb = int(actions[row, ActionCol.VERB])
    src_t = int(actions[row, ActionCol.SRC_TABLE])
    src_r = int(actions[row, ActionCol.SRC_ROW])
    if verb == int(Verb.PICK_OFFER_CARD) and src_t == int(Table.CARDS):
        cards = sc.frame.table(Table.CARDS)
        if 0 <= src_r < len(cards):
            nm = vocab.name("card", int(cards[src_r, CardCol.CARD_ID]))
            upg = int(cards[src_r, CardCol.UPGRADE_LEVEL])
            return _card_disp(nm, card_label_fn, upg)
    if verb == int(Verb.CHOOSE_OPTION) and src_t == int(Table.OPTIONS):
        opts = sc.frame.table(Table.OPTIONS)
        if 0 <= src_r < len(opts) and int(opts[src_r, OptionCol.KIND]) == int(OptionKind.SHOP_ENTRY):
            return _label_shop_option(
                sc.frame,
                src_r,
                vocab,
                card_label_fn=card_label_fn,
                relic_label_fn=relic_label_fn,
                potion_label_fn=potion_label_fn,
                lang=lang,
                include_price=True,
            )
    return sc.row_to_key.get(row, f"#{row}")


def run_shop_ablation(
    slot: Any,
    game_id: str,
    raw_bytes: bytes,
    pol_res: dict[str, Any] | None,
    action_labels: list[str],
    *,
    vocab_dir: Path | None = None,
    catalog_cards: dict[str, list[dict[str, Any]]] | None = None,
    card_label_fn: Callable[[str, int], str] | None = None,
    relic_label_fn: Callable[[str], str] | None = None,
    potion_label_fn: Callable[[str], str] | None = None,
    enc_label_fn: Callable[[str], str] | None = None,
    lang: str = "zh",
    time_limit: float = 4.5,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run full-auto 5D SHOP ablation: sampled price-drop search, afford-intent, sold-out cost, state probes & sequential basket."""
    t0 = time.perf_counter()
    en = (lang or "").lower().startswith("en")
    eng = getattr(slot, "engine", None)
    if eng is None or not pol_res or not pol_res.get("ok") or not raw_bytes:
        return unavailable_ablation("SHOP", "no_policy", lang=lang)
    cat = _resolve_catalog_cards(slot, vocab_dir, catalog_cards)
    scorer = VerifiedReplayScorer(slot, game_id, raw_bytes, pol_res, time_limit=time_limit, cancelled=cancelled)
    try:
        with eng.lock:
            if not scorer.open():
                return unavailable_ablation("SHOP", scorer.unavailable_reason or "unavailable", lang=lang)
            assert scorer.base_scored is not None
            base = scorer.base_scored
            frame = base.frame
            if frame.kind != Kind.SHOP or len(base.ranked) < 2:
                return unavailable_ablation("SHOP", "unsupported_screen", lang=lang)
            if int(frame.gvals[G.SHOP_FLAGS]) != 0:
                return unavailable_ablation("SHOP", "fake_shop", lang=lang)

            vocab = scorer.vocab
            a_key = base.top_key
            top_lbl_c = action_labels[base.top_row] if base.top_row < len(action_labels) else ""
            focus_row = base.ranked[1][0]
            for r_i, _ in base.ranked[1:]:
                if r_i < len(action_labels) and action_labels[r_i] != top_lbl_c:
                    focus_row = r_i
                    break
            b_key = base.row_to_key.get(focus_row)
            seats = frame.table(Table.SEATS)
            cur_gold = int(seats[0, SeatCol.GOLD])
            cur_hp = int(seats[0, SeatCol.HP])
            max_hp = int(seats[0, SeatCol.MAX_HP])
            opts = frame.table(Table.OPTIONS)
            acts = frame.table(Table.ACTIONS)

            mut_lbl = lambda sc, r: _label_mutated_action(
                sc, r, vocab, card_label_fn, relic_label_fn=relic_label_fn, potion_label_fn=potion_label_fn, lang=lang
            )

            # Identify baseline top option row (if top action is a SHOP_ENTRY)
            top_opt_row: int | None = None
            top_act = acts[base.top_row]
            if (
                int(top_act[ActionCol.VERB]) == int(Verb.CHOOSE_OPTION)
                and int(top_act[ActionCol.SRC_TABLE]) == int(Table.OPTIONS)
            ):
                sr = int(top_act[ActionCol.SRC_ROW])
                if 0 <= sr < len(opts) and int(opts[sr, OptionCol.KIND]) == int(OptionKind.SHOP_ENTRY):
                    top_opt_row = sr

            # Map stocked options
            opt_to_action: dict[int, int] = {}
            for ai in range(len(acts)):
                if int(acts[ai, ActionCol.VERB]) == int(Verb.CHOOSE_OPTION) and int(acts[ai, ActionCol.SRC_TABLE]) == int(Table.OPTIONS):
                    opt_to_action[int(acts[ai, ActionCol.SRC_ROW])] = ai

            unaffordable_opts: list[tuple[int, int, str]] = []
            affordable_other_opts: list[tuple[float, int, int, str]] = []
            for oi in range(len(opts)):
                if int(opts[oi, OptionCol.KIND]) != int(OptionKind.SHOP_ENTRY):
                    continue
                fl = int(opts[oi, OptionCol.FLAGS])
                if not (fl & int(OptionFlag.STOCKED)) or (fl & int(OptionFlag.LOCKED)):
                    continue
                pr = int(opts[oi, OptionCol.PRICE])
                if pr < 0:
                    continue
                lbl = _label_shop_option(
                    frame, oi, vocab, card_label_fn=card_label_fn, relic_label_fn=relic_label_fn, potion_label_fn=potion_label_fn, lang=lang
                )
                if pr > cur_gold:
                    unaffordable_opts.append((pr - cur_gold, oi, lbl))
                elif oi != top_opt_row:
                    ai = opt_to_action.get(oi, -1)
                    sc_z = float(base.raw_logits[ai]) if (0 <= ai < len(base.raw_logits) and math.isfinite(float(base.raw_logits[ai]))) else -1e9
                    affordable_other_opts.append((sc_z, oi, pr, lbl))

            unaffordable_opts.sort(key=lambda x: x[0])
            affordable_other_opts.sort(key=lambda x: -x[0])

            boundaries: list[dict[str, Any]] = []
            probe_specs: list[dict[str, Any]] = []
            unaffordable_intent: list[dict[str, Any]] = []

            # Dim 1A: Unaffordable items -> batch exact gold=price checks ("Can't afford vs Wouldn't buy")
            aff_jobs: list[tuple[int, int, int, str, bytes]] = []
            for gap_g, oi, lbl in unaffordable_opts[:4]:
                pr = int(opts[oi, OptionCol.PRICE])
                try:
                    aff_jobs.append((gap_g, oi, pr, lbl, rebuild_shop_legality(raw_bytes, vocab, new_gold=pr)))
                except Exception:
                    scorer.coverage.failed += 1
                    log.debug("Ablation intervention failed", exc_info=True)

            wtp_candidates: list[tuple[int, int, str]] = []
            if aff_jobs:
                try:
                    aff_scored = scorer.score_batch([jb[4] for jb in aff_jobs])
                    for (gap_g, oi, pr, lbl, raw_aff), sc_aff in zip(aff_jobs, aff_scored, strict=True):
                        if sc_aff.top_key != a_key:
                            # Mandatory single-frame (B=1) verification before reporting any switch in unaffordable_intent!
                            scorer.coverage.unresolved += 1
                            sc_aff_v = scorer.score_single(raw_aff)
                            if not sc_aff_v.ranked or not sc_aff_v.top_key:
                                scorer.coverage.failed += 1
                                continue
                            scorer.coverage.unresolved -= 1
                            sc_aff = sc_aff_v
                        chosen_oi = -1
                        a_top = sc_aff.frame.table(Table.ACTIONS)[sc_aff.top_row]
                        if int(a_top[ActionCol.VERB]) == int(Verb.CHOOSE_OPTION) and int(a_top[ActionCol.SRC_TABLE]) == int(Table.OPTIONS):
                            chosen_oi = int(a_top[ActionCol.SRC_ROW])
                        would_buy = (chosen_oi == oi)
                        unaffordable_intent.append({
                            "option_row": oi,
                            "item_label": lbl,
                            "price": pr,
                            "gold_gap": gap_g,
                            "would_buy_if_affordable": would_buy,
                            "top_at_price_key": sc_aff.top_key,
                            "top_at_price_label": mut_lbl(sc_aff, sc_aff.top_row),
                            "top_at_price_prob": round(float(sc_aff.top_prob), 4),
                        })
                        if would_buy:
                            probe_specs.append({
                                "id": f"shop_afford_opt_{oi}",
                                "group": "shop_gold",
                                "label": f"Gold reaches {pr}G (+{gap_g}G) to afford [{lbl}]" if en else f"金币够到 {pr}G（差 {gap_g}G）买得起 [{lbl}]",
                                "payload": raw_aff,
                            })
                        elif cur_gold >= 1 and min(cur_gold, pr - 1) >= 1:
                            wtp_candidates.append((oi, pr, lbl))
                except TimeoutError:
                    scorer.coverage.failed += 1
                except Exception:
                    scorer.coverage.failed += 1
                    log.debug("Ablation intervention failed", exc_info=True)

            # Dim 1B: Batch all 1G endpoint checks (non-bought unaffordables + top 2 affordable unpicked items) in ONE batch!
            for _, oi, pr, lbl in affordable_other_opts[:2]:
                if pr > 1 and all(x[0] != oi for x in wtp_candidates):
                    wtp_candidates.append((oi, pr, lbl))

            wtp_1g_jobs: list[tuple[int, int, str, bytes]] = []
            for oi, pr, lbl in wtp_candidates:
                try:
                    wtp_1g_jobs.append((oi, pr, lbl, rebuild_shop_legality(raw_bytes, vocab, price_overrides={oi: 1})))
                except Exception:
                    scorer.coverage.failed += 1
                    log.debug("Ablation intervention failed", exc_info=True)

            if wtp_1g_jobs:
                try:
                    sc_1g_list = scorer.score_batch([jb[3] for jb in wtp_1g_jobs])
                    price_searches = 0
                    for (oi, pr, lbl, _), sc_1g in zip(wtp_1g_jobs, sc_1g_list, strict=True):
                        if sc_1g.top_key != a_key and price_searches < 2:
                            price_searches += 1
                            bds = binary_search_threshold(
                                scorer,
                                lambda p, o_i=oi: rebuild_shop_legality(raw_bytes, vocab, price_overrides={o_i: p}),
                                pr,
                                1,
                                pr - 1,
                                a_key=a_key,
                                action_labels=action_labels,
                                direction="lower",
                                mut_label_fn=mut_lbl,
                            )
                            for bd in bds:
                                bd["dim"] = "price"
                                bd["option_row"] = oi
                                bd["item_label"] = lbl
                                boundaries.append(bd)
                except TimeoutError:
                    scorer.coverage.failed += 1
                except Exception:
                    scorer.coverage.failed += 1
                    log.debug("Ablation intervention failed", exc_info=True)

            # Dim 2: Sold-out opportunity cost for top purchased item
            if top_opt_row is not None:
                top_item_lbl = _label_shop_option(
                    frame, top_opt_row, vocab, card_label_fn=card_label_fn, relic_label_fn=relic_label_fn, potion_label_fn=potion_label_fn, lang=lang
                )
                probe_specs.append({
                    "id": f"shop_sold_out_top_{top_opt_row}",
                    "group": "shop_opportunity",
                    "label": f"[{top_item_lbl}] is unavailable / sold out" if en else f"[{top_item_lbl}] 缺货/已售罄（次优预算去向）",
                    "apply": lambda b, o_i=top_opt_row: rebuild_shop_legality(b, vocab, sold_option_rows={o_i}),
                })
                top_pr = int(opts[top_opt_row, OptionCol.PRICE])
                if top_pr > 1:
                    probe_specs.append({
                        "id": "shop_gold_below_top",
                        "group": "shop_gold",
                        "label": f"Gold drops to {top_pr - 1}G (cannot afford [{top_item_lbl}])" if en else f"金币降至 {top_pr - 1}G（买不起 [{top_item_lbl}]）",
                        "apply": lambda b, ng=top_pr - 1: rebuild_shop_legality(b, vocab, new_gold=ng),
                    })

            # Dim 3: HP binary boundary
            if 1 <= cur_hp <= max_hp <= 512 and max_hp > 1:
                try:
                    hp_bds = binary_search_threshold(
                        scorer,
                        lambda h: mutate_seat_hp(raw_bytes, h),
                        cur_hp,
                        1,
                        max_hp,
                        a_key=a_key,
                        action_labels=action_labels,
                        mut_label_fn=mut_lbl,
                    )
                    for bd in hp_bds:
                        bd["dim"] = "hp"
                        boundaries.append(bd)
                except TimeoutError:
                    scorer.coverage.failed += 1

            # Dim 4: State probes (Boss, prioritized Relics, Energy, Potions) + 100% Character Pool & 100% Deck Removal
            state_probes = build_common_state_probes(
                frame,
                vocab,
                lang=lang,
                include_energy=True,
                include_boss=True,
                include_relics=True,
                include_potions=True,
                max_relics=3,
                relic_label_fn=relic_label_fn,
                enc_label_fn=enc_label_fn,
            )
            for sp in state_probes:
                if sp.get("group") == "potion" and callable(sp.get("apply")):
                    orig_fn = sp["apply"]
                    sp["apply"] = lambda b, fn=orig_fn: (
                        rebuild_shop_legality(res, vocab) if (res := fn(b)) is not None else None
                    )
                probe_specs.append(sp)

            s_char = vocab.name("character", int(seats[0, SeatCol.CHARACTER_ID])).upper() if len(seats) > 0 else "IRONCLAD"
            probe_specs.extend(
                build_exhaustive_pool_and_deck_probes(
                    frame,
                    vocab,
                    cat,
                    char_name=s_char,
                    add_group="deck_synergy",
                    id_prefix="shop_deck",
                    lang=lang,
                    card_label_fn=card_label_fn,
                    wrap_shop_legality=True,
                )
            )

            probes: list[dict[str, Any]] = []
            combo_flips: list[dict[str, Any]] = []
            try:
                probes, combo_flips = evaluate_probes_with_beam2(
                    scorer,
                    probe_specs,
                    a_key=a_key,
                    b_key=b_key,
                    action_labels=action_labels,
                    mut_label_fn=mut_lbl,
                    has_prior_single_flip=bool(boundaries),
                )
            except TimeoutError:
                scorer.coverage.failed += 1

            # Dim 5: Multi-step sequential shop basket rollout via simulate_shop_purchase!
            planned_basket: list[dict[str, Any]] = []
            if top_opt_row is not None and cat is not None:
                cur_b = raw_bytes
                cur_sc: ScoredFrame | None = base
                for step_i in range(4):
                    if cur_sc is None:
                        break
                    cur_f = cur_sc.frame
                    c_acts = cur_f.table(Table.ACTIONS)
                    c_opts = cur_f.table(Table.OPTIONS)
                    ta = c_acts[cur_sc.top_row]
                    if not (
                        int(ta[ActionCol.VERB]) == int(Verb.CHOOSE_OPTION)
                        and int(ta[ActionCol.SRC_TABLE]) == int(Table.OPTIONS)
                    ):
                        break
                    oi = int(ta[ActionCol.SRC_ROW])
                    if not (0 <= oi < len(c_opts)) or int(c_opts[oi, OptionCol.KIND]) != int(OptionKind.SHOP_ENTRY):
                        break
                    pr = int(c_opts[oi, OptionCol.PRICE])
                    g_before = int(cur_f.table(Table.SEATS)[0, SeatCol.GOLD])
                    if pr < 0 or g_before < pr:
                        break
                    lbl = _label_shop_option(
                        cur_f, oi, vocab, card_label_fn=card_label_fn, relic_label_fn=relic_label_fn, potion_label_fn=potion_label_fn, lang=lang
                    )
                    planned_basket.append({
                        "step": step_i + 1,
                        "option_row": oi,
                        "label": lbl,
                        "price": pr,
                        "gold_before": g_before,
                        "gold_after": g_before - pr,
                        "prob": round(float(cur_sc.top_prob), 4),
                    })
                    try:
                        nxt_b = simulate_shop_purchase(cur_b, vocab, cat, oi)
                        cur_sc = scorer.score_single(nxt_b)
                        cur_b = nxt_b
                    except Exception:
                        scorer.coverage.failed += 1
                        log.debug("Ablation intervention failed", exc_info=True)
                        break

            rep = build_unified_ablation_report(
                screen_kind="SHOP",
                scorer=scorer,
                action_labels=action_labels,
                focus_idx=focus_row,
                boundaries=boundaries,
                probes=probes,
                combo_flips=combo_flips,
                extra={
                    "unaffordable_intent": unaffordable_intent,
                    "planned_basket": planned_basket,
                },
                lang=lang,
                t0=t0,
            )
            if planned_basket:
                chain_zh = " → ".join(f"{x['label']}({x['price']}G)" for x in planned_basket)
                rem_g = planned_basket[-1]["gold_after"]
                b_zh = f"顺序连买推演 {chain_zh}（余 {rem_g}G）"
                b_en = f"Sequential basket {chain_zh} ({rem_g}G left)"
                rep["bullets_zh"].append(b_zh)
                rep["bullets_en"].append(b_en)
                rep["bullets"] = rep["bullets_en"] if en else rep["bullets_zh"]
            # Also note unaffordable items that would NOT be bought even with enough gold (high player value!)
            no_buy = [x for x in unaffordable_intent if not x["would_buy_if_affordable"]]
            if no_buy:
                nb = no_buy[0]
                same_as_base = nb.get("top_at_price_key") == a_key
                verb_zh = "维持" if same_as_base else "改选"
                nb_zh = f"即使补齐金币到 {nb['price']}G，策略仍不买 [{nb['item_label']}]（{verb_zh} [{nb['top_at_price_label']}]）"
                nb_en = f"Even with {nb['price']}G, policy still skips [{nb['item_label']}] (keeps/picks [{nb['top_at_price_label']}])"
                rep["bullets_zh"].append(nb_zh)
                rep["bullets_en"].append(nb_en)
                rep["bullets"] = rep["bullets_en"] if en else rep["bullets_zh"]
            return rep
    except Exception as exc:
        log.warning("SHOP ablation failed: %s: %s", type(exc).__name__, exc)
        return unavailable_ablation("SHOP", f"error:{type(exc).__name__}", lang=lang)


_EVENT_VAR_LABELS: dict[str, tuple[str, str]] = {
    "HpLoss": ("生命损失", "HP loss"),
    "Damage": ("受伤数值", "Damage"),
    "Heal": ("回复生命", "Heal"),
    "HealAmount": ("回复生命", "Heal"),
    "Gold": ("金币数值", "Gold"),
    "GoldCost": ("花费金币", "Gold cost"),
    "Cost": ("花费金币", "Cost"),
    "GoldGain": ("获得金币", "Gold gain"),
    "MaxHp": ("最大生命", "Max HP"),
    "MaxHpLoss": ("最大生命损失", "Max HP loss"),
    "MaxHpGain": ("最大生命提升", "Max HP gain"),
    "Cards": ("卡牌数量", "Cards"),
    "CardCount": ("卡牌数量", "Cards"),
    "UpgradeCount": ("升级张数", "Upgrades"),
    "RemoveCount": ("删牌张数", "Removals"),
    "TransformCount": ("变化张数", "Transforms"),
    "Relics": ("遗物数量", "Relics"),
    "Potions": ("药水数量", "Potions"),
}


def _format_event_var_label(var_name: str, *, en: bool) -> str:
    hit = _EVENT_VAR_LABELS.get(var_name)
    if hit is not None:
        return hit[1] if en else hit[0]
    low = var_name.lower()
    if "hploss" in low or "damage" in low:
        return "HP loss" if en else "生命损失"
    if "heal" in low:
        return "Heal" if en else "回复生命"
    if "maxhp" in low:
        return "Max HP" if en else "最大生命"
    if "gold" in low or "cost" in low or "price" in low:
        return "Gold" if en else "金币数值"
    if "upgrade" in low:
        return "Upgrades" if en else "升级张数"
    if "remove" in low:
        return "Removals" if en else "删牌张数"
    if "card" in low:
        return "Cards" if en else "卡牌数量"
    return var_name


def _is_gold_cost_event_var(var_name: str, opt_lbl: str, opt_price: int) -> bool:
    low = var_name.lower()
    if opt_price > 0 and ("gold" in low or "cost" in low or "price" in low):
        return True
    if "goldcost" in low or low in ("cost", "price"):
        return True
    if "gold" in low:
        spend_tokens = ("失去", "花费", "支付", "交出", "奉献", "spend", "lose", "pay", "offer", "give")
        ol = opt_lbl.lower()
        return any(tok in ol for tok in spend_tokens)
    return False


def run_event_ablation(
    slot: Any,
    game_id: str,
    raw_bytes: bytes,
    pol_res: dict[str, Any] | None,
    action_labels: list[str],
    *,
    vocab_dir: Path | None = None,
    catalog_cards: dict[str, list[dict[str, Any]]] | None = None,
    card_label_fn: Callable[[str, int], str] | None = None,
    relic_label_fn: Callable[[str], str] | None = None,
    enc_label_fn: Callable[[str], str] | None = None,
    lang: str = "zh",
    time_limit: float = 4.0,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run full-auto EVENT ablation: HP & Gold binary thresholds, localized OPTIONS+VARS scaling, and prioritized probes."""
    t0 = time.perf_counter()
    en = (lang or "").lower().startswith("en")
    eng = getattr(slot, "engine", None)
    if eng is None or not pol_res or not pol_res.get("ok") or not raw_bytes:
        return unavailable_ablation("EVENT", "no_policy", lang=lang)
    cat = _resolve_catalog_cards(slot, vocab_dir, catalog_cards)
    scorer = VerifiedReplayScorer(slot, game_id, raw_bytes, pol_res, time_limit=time_limit, cancelled=cancelled)
    try:
        with eng.lock:
            if not scorer.open():
                return unavailable_ablation("EVENT", scorer.unavailable_reason or "unavailable", lang=lang)
            assert scorer.base_scored is not None
            base = scorer.base_scored
            frame = base.frame
            if frame.kind != Kind.EVENT or len(base.ranked) < 2:
                return unavailable_ablation("EVENT", "unsupported_screen", lang=lang)

            vocab = scorer.vocab
            a_key = base.top_key
            top_lbl_c = action_labels[base.top_row] if base.top_row < len(action_labels) else ""
            focus_row = base.ranked[1][0]
            for r_i, _ in base.ranked[1:]:
                if r_i < len(action_labels) and action_labels[r_i] != top_lbl_c:
                    focus_row = r_i
                    break
            b_key = base.row_to_key.get(focus_row)
            seats = frame.table(Table.SEATS)
            cur_hp = int(seats[0, SeatCol.HP])
            max_hp = int(seats[0, SeatCol.MAX_HP])
            cur_gold = int(seats[0, SeatCol.GOLD])

            boundaries: list[dict[str, Any]] = []
            probe_specs: list[dict[str, Any]] = []

            # 1. Sampled O(log N) HP binary boundary
            if 1 <= cur_hp <= max_hp <= 512 and max_hp > 1:
                try:
                    for bd in binary_search_threshold(
                        scorer,
                        lambda h: mutate_seat_hp(raw_bytes, h),
                        cur_hp,
                        1,
                        max_hp,
                        a_key=a_key,
                        action_labels=action_labels,
                    ):
                        bd["dim"] = "hp"
                        boundaries.append(bd)
                except TimeoutError:
                    scorer.coverage.failed += 1

            # 2. Sampled O(log N) Gold binary boundary (0 .. max(cur_gold+250, 400))
            hi_gold = max(cur_gold + 250, 400)
            try:
                for bd in binary_search_threshold(
                    scorer,
                    lambda g: mutate_seat_gold(raw_bytes, g),
                    cur_gold,
                    0,
                    hi_gold,
                    a_key=a_key,
                    action_labels=action_labels,
                ):
                    bd["dim"] = "gold"
                    boundaries.append(bd)
            except TimeoutError:
                scorer.coverage.failed += 1

            # 3. OPTIONS + VARS numeric scaling & binary search (works for Ancients & regular events!)
            opts = frame.table(Table.OPTIONS)
            vars_t = frame.table(Table.VARS)
            acts = frame.table(Table.ACTIONS)
            opt_to_act: dict[int, int] = {}
            for ai in range(len(acts)):
                if int(acts[ai, ActionCol.VERB]) == int(Verb.CHOOSE_OPTION) and int(acts[ai, ActionCol.SRC_TABLE]) == int(Table.OPTIONS):
                    opt_to_act[int(acts[ai, ActionCol.SRC_ROW])] = ai

            var_scanned = 0
            var_cat = "var_name" if "var_name" in vocab.categories else None
            for oi in range(len(opts)):
                if var_scanned >= 4:
                    break
                if oi not in opt_to_act:
                    continue
                if int(opts[oi, OptionCol.FLAGS]) & int(OptionFlag.LOCKED):
                    continue
                v_off = int(opts[oi, OptionCol.VAR_OFF])
                v_cnt = int(opts[oi, OptionCol.VAR_CNT])
                if v_off < 0 or v_cnt <= 0:
                    continue
                ai = opt_to_act[oi]
                opt_lbl = action_labels[ai] if ai < len(action_labels) else f"Option #{oi}"
                for vi in range(min(v_cnt, 2)):
                    if var_scanned >= 4:
                        break
                    cur_v = int(vars_t[v_off + vi, VarCol.SHOWN])
                    if cur_v <= 0 or cur_v > 500:
                        continue
                    vid = int(vars_t[v_off + vi, VarCol.VAR_ID])
                    vnm = vocab.name(var_cat, vid) if (var_cat and vid > 1) else f"var#{vi}"
                    v_disp = _format_event_var_label(vnm, en=en)
                    opt_price = int(opts[oi, OptionCol.PRICE])
                    var_scanned += 1
                    lo_v = 0
                    hi_v = min(500, max(cur_v * 2, cur_v + 5))
                    if _is_gold_cost_event_var(vnm, opt_lbl, opt_price) and cur_v <= cur_gold:
                        hi_v = min(hi_v, max(cur_v, cur_gold))
                    # Quick endpoint probe -> binary search if either endpoint flips!
                    try:
                        bds_v = binary_search_threshold(
                            scorer,
                            lambda nv, o_i=oi, v_i=vi: mutate_option_var(raw_bytes, o_i, v_i, new_value=nv),
                            cur_v,
                            lo_v,
                            hi_v,
                            a_key=a_key,
                            action_labels=action_labels,
                        )
                        if bds_v:
                            for bd in bds_v:
                                bd["dim"] = "var_cost"
                                bd["option_row"] = oi
                                bd["option_label"] = opt_lbl
                                bd["var_name"] = vnm
                                bd["var_label"] = v_disp
                                boundaries.append(bd)
                        else:
                            # Keep high/low variant as a non-flipping sensitivity probe for Beam-2 & strongest_closers
                            if hi_v > cur_v:
                                probe_specs.append({
                                    "id": f"ev_var_hi_{oi}_{vi}",
                                    "group": "event_var",
                                    "label": f"[{opt_lbl}] {v_disp}: {cur_v} -> {hi_v}" if en else f"[{opt_lbl}] 的{v_disp}从 {cur_v} 增至 {hi_v}",
                                    "apply": lambda b, o_i=oi, v_i=vi, nv=hi_v: mutate_option_var(b, o_i, v_i, new_value=nv),
                                })
                    except TimeoutError:
                        scorer.coverage.failed += 1
                        break
                    except Exception:
                        scorer.coverage.failed += 1
                        log.debug("Ablation intervention failed", exc_info=True)
                        continue

            # 4. Common state probes + 100% Character Pool & 100% Deck Removal + Beam-2
            probe_specs.extend(
                build_common_state_probes(
                    frame,
                    vocab,
                    lang=lang,
                    include_energy=True,
                    include_boss=True,
                    include_relics=True,
                    include_potions=True,
                    max_relics=3,
                    relic_label_fn=relic_label_fn,
                    enc_label_fn=enc_label_fn,
                )
            )
            ev_char = vocab.name("character", int(seats[0, SeatCol.CHARACTER_ID])).upper() if len(seats) > 0 else "IRONCLAD"
            probe_specs.extend(
                build_exhaustive_pool_and_deck_probes(
                    frame,
                    vocab,
                    cat,
                    char_name=ev_char,
                    add_group="deck_synergy",
                    id_prefix="ev_deck",
                    lang=lang,
                    card_label_fn=card_label_fn,
                )
            )
            probes: list[dict[str, Any]] = []
            combo_flips: list[dict[str, Any]] = []
            try:
                probes, combo_flips = evaluate_probes_with_beam2(
                    scorer,
                    probe_specs,
                    a_key=a_key,
                    b_key=b_key,
                    action_labels=action_labels,
                    has_prior_single_flip=bool(boundaries),
                )
            except TimeoutError:
                scorer.coverage.failed += 1

            ev_id_val = int(frame.gvals[G.EVENT_ID])
            ev_id = vocab.name("event", ev_id_val) if ev_id_val > 1 else ""
            return build_unified_ablation_report(
                screen_kind="EVENT",
                scorer=scorer,
                action_labels=action_labels,
                focus_idx=focus_row,
                boundaries=boundaries,
                probes=probes,
                combo_flips=combo_flips,
                extra={"event_id": ev_id, "vars_scanned": var_scanned},
                lang=lang,
                t0=t0,
            )
    except Exception as exc:
        log.warning("EVENT ablation failed: %s: %s", type(exc).__name__, exc)
        return unavailable_ablation("EVENT", f"error:{type(exc).__name__}", lang=lang)


_MAP_PT_ZH = {
    "Elite": "精英",
    "Shop": "商店",
    "RestSite": "火堆",
    "Unknown": "问号",
    "Treasure": "宝箱",
    "Monster": "普通小怪",
    "Ancient": "先古",
    "Boss": "Boss",
}

_MAP_PT_PRIORITY = {"Elite": 0, "Shop": 1, "RestSite": 2, "Unknown": 3, "Treasure": 4}


def _bfs_reachable_nodes(edges: np.ndarray, start_node: int) -> set[int]:
    adj: dict[int, list[int]] = {}
    for i in range(len(edges)):
        u = int(edges[i, MapEdgeCol.FROM_NODE_ROW])
        v = int(edges[i, MapEdgeCol.TO_NODE_ROW])
        adj.setdefault(u, []).append(v)
    seen: set[int] = {start_node}
    stack = [start_node]
    while stack:
        cur = stack.pop()
        for nxt in adj.get(cur, ()):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return seen


def run_map_ablation(
    slot: Any,
    game_id: str,
    raw_bytes: bytes,
    pol_res: dict[str, Any] | None,
    action_labels: list[str],
    *,
    vocab_dir: Path | None = None,
    catalog_cards: dict[str, list[dict[str, Any]]] | None = None,
    card_label_fn: Callable[[str, int], str] | None = None,
    relic_label_fn: Callable[[str], str] | None = None,
    enc_label_fn: Callable[[str], str] | None = None,
    lang: str = "zh",
    time_limit: float = 4.0,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run full-auto MAP route ablation: HP/Gold binary thresholds, downstream node-type masking, deck power-up & state probes."""
    t0 = time.perf_counter()
    en = (lang or "").lower().startswith("en")
    eng = getattr(slot, "engine", None)
    if eng is None or not pol_res or not pol_res.get("ok") or not raw_bytes:
        return unavailable_ablation("MAP", "no_policy", lang=lang)
    cat = _resolve_catalog_cards(slot, vocab_dir, catalog_cards)
    scorer = VerifiedReplayScorer(slot, game_id, raw_bytes, pol_res, time_limit=time_limit, cancelled=cancelled)
    try:
        with eng.lock:
            if not scorer.open():
                return unavailable_ablation("MAP", scorer.unavailable_reason or "unavailable", lang=lang)
            assert scorer.base_scored is not None
            base = scorer.base_scored
            frame = base.frame
            if frame.kind != Kind.MAP or len(base.ranked) < 2:
                return unavailable_ablation("MAP", "unsupported_screen", lang=lang)

            vocab = scorer.vocab
            a_key = base.top_key
            top_lbl_c = action_labels[base.top_row] if base.top_row < len(action_labels) else ""
            focus_row = base.ranked[1][0]
            for r_i, _ in base.ranked[1:]:
                if r_i < len(action_labels) and action_labels[r_i] != top_lbl_c:
                    focus_row = r_i
                    break
            b_key = base.row_to_key.get(focus_row)
            seats = frame.table(Table.SEATS)
            cur_hp = int(seats[0, SeatCol.HP])
            max_hp = int(seats[0, SeatCol.MAX_HP])
            cur_gold = int(seats[0, SeatCol.GOLD])

            boundaries: list[dict[str, Any]] = []
            probe_specs: list[dict[str, Any]] = []

            # 1. Sampled O(log N) HP binary boundary (e.g. elite vs safe branch threshold)
            if 1 <= cur_hp <= max_hp <= 512 and max_hp > 1:
                try:
                    for bd in binary_search_threshold(
                        scorer,
                        lambda h: mutate_seat_hp(raw_bytes, h),
                        cur_hp,
                        1,
                        max_hp,
                        a_key=a_key,
                        action_labels=action_labels,
                    ):
                        bd["dim"] = "hp"
                        boundaries.append(bd)
                except TimeoutError:
                    scorer.coverage.failed += 1

            # 2. Sampled O(log N) Gold binary boundary (e.g. shop detour threshold)
            hi_gold = max(cur_gold + 250, 400)
            try:
                for bd in binary_search_threshold(
                    scorer,
                    lambda g: mutate_seat_gold(raw_bytes, g),
                    cur_gold,
                    0,
                    hi_gold,
                    a_key=a_key,
                    action_labels=action_labels,
                ):
                    bd["dim"] = "gold"
                    boundaries.append(bd)
            except TimeoutError:
                scorer.coverage.failed += 1

            # 3. Downstream exclusive map-node type masking (pinpoints WHICH elite/shop/rest/unknown attracts the route!)
            nodes = frame.table(Table.MAP_NODES)
            edges = frame.table(Table.MAP_EDGES)
            acts = frame.table(Table.ACTIONS)
            u_top = -1
            u_ru = -1
            if int(acts[base.top_row, ActionCol.VERB]) == int(Verb.TRAVEL) and int(acts[base.top_row, ActionCol.SRC_TABLE]) == int(Table.MAP_NODES):
                u_top = int(acts[base.top_row, ActionCol.SRC_ROW])
            if int(acts[focus_row, ActionCol.VERB]) == int(Verb.TRAVEL) and int(acts[focus_row, ActionCol.SRC_TABLE]) == int(Table.MAP_NODES):
                u_ru = int(acts[focus_row, ActionCol.SRC_ROW])

            masked_nodes_meta: list[dict[str, Any]] = []
            avoid_nodes_meta: list[dict[str, Any]] = []
            if 0 <= u_top < len(nodes):
                reach_top = _bfs_reachable_nodes(edges, u_top)
                reach_ru = _bfs_reachable_nodes(edges, u_ru) if 0 <= u_ru < len(nodes) else set()
                exclusive = reach_top - reach_ru
                if not exclusive:
                    exclusive = reach_top

                cand_nodes: list[tuple[int, int, int, int, str]] = []
                by_type: dict[str, list[int]] = {}
                for nid in exclusive:
                    if not (0 <= nid < len(nodes)):
                        continue
                    pt_nm = vocab.name("enum:MapPointType", int(nodes[nid, MapNodeCol.POINT_TYPE]))
                    if pt_nm not in _MAP_PT_PRIORITY:
                        continue
                    row_i = int(nodes[nid, MapNodeCol.ROW])
                    col_i = int(nodes[nid, MapNodeCol.COL])
                    cand_nodes.append((_MAP_PT_PRIORITY[pt_nm], row_i, col_i, nid, pt_nm))
                    by_type.setdefault(pt_nm, []).append(nid)

                cand_nodes.sort()
                for _, row_i, col_i, nid, pt_nm in cand_nodes[:6]:
                    pt_disp = pt_nm if en else _MAP_PT_ZH.get(pt_nm, pt_nm)
                    floor_disp = row_i + 1
                    masked_nodes_meta.append({"node_row": nid, "map_row": row_i, "map_col": col_i, "point_type": pt_nm})
                    probe_specs.append({
                        "id": f"map_mask_{pt_nm.lower()}_r{row_i}_c{col_i}",
                        "group": "map_node",
                        "label": (
                            f"Downstream F{floor_disp} ({row_i},{col_i}) {pt_disp} -> Monster"
                            if en else f"下游第 {floor_disp} 行({row_i},{col_i}) {pt_disp} 改为普通小怪"
                        ),
                        "apply": lambda b, ni=nid: mutate_map_node_type(b, vocab, ni, "Monster"),
                    })

                # Also add group-level masking if >=2 exclusive Elites / Shops / RestSites exist on this branch!
                for grp_pt in ("Elite", "Shop", "RestSite"):
                    nids = by_type.get(grp_pt) or []
                    if len(nids) >= 2:
                        pt_disp = grp_pt if en else _MAP_PT_ZH.get(grp_pt, grp_pt)

                        def _apply_grp(b: bytes, targets: tuple[int, ...] = tuple(nids)) -> bytes:
                            cur = b
                            for ni in targets:
                                cur = mutate_map_node_type(cur, vocab, ni, "Monster")
                            return cur

                        probe_specs.append({
                            "id": f"map_mask_all_{grp_pt.lower()}",
                            "group": "map_node_group",
                            "label": (
                                f"Mask all {len(nids)} exclusive {pt_disp} nodes -> Monster"
                                if en else f"该分支独占的 {len(nids)} 个{pt_disp}全部改为普通小怪"
                            ),
                            "apply": _apply_grp,
                        })

                # 3B. Bidirectional hazard-avoidance masking on runner-up route B (tests if avoiding B's Elites drove picking A!)
                excl_ru = reach_ru - reach_top
                ru_elites: list[tuple[int, int, int]] = []
                for nid in excl_ru:
                    if not (0 <= nid < len(nodes)):
                        continue
                    pt_nm = vocab.name("enum:MapPointType", int(nodes[nid, MapNodeCol.POINT_TYPE]))
                    if pt_nm == "Elite":
                        ru_elites.append((int(nodes[nid, MapNodeCol.ROW]), int(nodes[nid, MapNodeCol.COL]), nid))
                ru_elites.sort()
                for row_i, col_i, nid in ru_elites[:3]:
                    floor_disp = row_i + 1
                    avoid_nodes_meta.append({"node_row": nid, "map_row": row_i, "map_col": col_i, "point_type": "Elite"})
                    probe_specs.append({
                        "id": f"map_avoid_elite_r{row_i}_c{col_i}",
                        "group": "map_avoid",
                        "label": (
                            f"Runner-up route F{floor_disp} ({row_i},{col_i}) Elite -> Monster"
                            if en else f"次选路线下游第 {floor_disp} 行({row_i},{col_i}) 精英改为普通小怪"
                        ),
                        "apply": lambda b, ni=nid: mutate_map_node_type(b, vocab, ni, "Monster"),
                    })
                if len(ru_elites) >= 2:
                    ru_e_nids = tuple(nid for _, _, nid in ru_elites)

                    def _apply_ru_elites(b: bytes, targets: tuple[int, ...] = ru_e_nids) -> bytes:
                        cur = b
                        for ni in targets:
                            cur = mutate_map_node_type(cur, vocab, ni, "Monster")
                        return cur

                    probe_specs.append({
                        "id": "map_avoid_all_ru_elites",
                        "group": "map_avoid",
                        "label": (
                            f"Mask all {len(ru_e_nids)} exclusive Elites on runner-up route -> Monster"
                            if en else f"次选路线独占的 {len(ru_e_nids)} 个精英全部改为普通小怪"
                        ),
                        "apply": _apply_ru_elites,
                    })

            # 4. Common state probes + 100% Character Pool & 100% Deck Removal + Beam-2
            probe_specs.extend(
                build_common_state_probes(
                    frame,
                    vocab,
                    lang=lang,
                    include_energy=True,
                    include_boss=True,
                    include_relics=True,
                    include_potions=True,
                    max_relics=3,
                    relic_label_fn=relic_label_fn,
                    enc_label_fn=enc_label_fn,
                )
            )
            map_char = vocab.name("character", int(seats[0, SeatCol.CHARACTER_ID])).upper() if len(seats) > 0 else "IRONCLAD"
            probe_specs.extend(
                build_exhaustive_pool_and_deck_probes(
                    frame,
                    vocab,
                    cat,
                    char_name=map_char,
                    add_group="deck_power",
                    id_prefix="map_pow",
                    lang=lang,
                    card_label_fn=card_label_fn,
                )
            )
            probes: list[dict[str, Any]] = []
            combo_flips: list[dict[str, Any]] = []
            try:
                probes, combo_flips = evaluate_probes_with_beam2(
                    scorer,
                    probe_specs,
                    a_key=a_key,
                    b_key=b_key,
                    action_labels=action_labels,
                    has_prior_single_flip=bool(boundaries),
                )
            except TimeoutError:
                scorer.coverage.failed += 1

            return build_unified_ablation_report(
                screen_kind="MAP",
                scorer=scorer,
                action_labels=action_labels,
                focus_idx=focus_row,
                boundaries=boundaries,
                probes=probes,
                combo_flips=combo_flips,
                extra={
                    "tested_downstream_nodes": masked_nodes_meta,
                    "tested_avoidance_nodes": avoid_nodes_meta,
                },
                lang=lang,
                t0=t0,
            )
    except Exception as exc:
        log.warning("MAP ablation failed: %s: %s", type(exc).__name__, exc)
        return unavailable_ablation("MAP", f"error:{type(exc).__name__}", lang=lang)


def run_rest_ablation(
    slot: Any,
    game_id: str,
    raw_bytes: bytes,
    pol_res: dict[str, Any] | None,
    action_labels: list[str],
    *,
    vocab_dir: Path | None = None,
    catalog_cards: dict[str, list[dict[str, Any]]] | None = None,
    card_label_fn: Callable[[str, int], str] | None = None,
    relic_label_fn: Callable[[str], str] | None = None,
    enc_label_fn: Callable[[str], str] | None = None,
    lang: str = "zh",
    time_limit: float = 4.0,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run full-auto REST site ablation: exact Rest vs Smith HP flip threshold + Prime-Smith-Already-Upgraded & Relic/Boss probes."""
    t0 = time.perf_counter()
    en = (lang or "").lower().startswith("en")
    eng = getattr(slot, "engine", None)
    if eng is None or not pol_res or not pol_res.get("ok") or not raw_bytes:
        return unavailable_ablation("REST", "no_policy", lang=lang)
    cat = _resolve_catalog_cards(slot, vocab_dir, catalog_cards)
    scorer = VerifiedReplayScorer(slot, game_id, raw_bytes, pol_res, time_limit=time_limit, cancelled=cancelled)
    try:
        with eng.lock:
            if not scorer.open():
                return unavailable_ablation("REST", scorer.unavailable_reason or "unavailable", lang=lang)
            assert scorer.base_scored is not None
            base = scorer.base_scored
            frame = base.frame
            if frame.kind != Kind.REST or len(base.ranked) < 2:
                return unavailable_ablation("REST", "unsupported_screen", lang=lang)

            vocab = scorer.vocab
            a_key = base.top_key
            # Prefer a REST_OPTION runner-up over DISCARD_POTION as focus_row!
            acts = frame.table(Table.ACTIONS)
            focus_row = base.ranked[1][0]
            for r_i, _ in base.ranked[1:]:
                if int(acts[r_i, ActionCol.VERB]) == int(Verb.CHOOSE_OPTION):
                    focus_row = r_i
                    break
            b_key = base.row_to_key.get(focus_row)

            seats = frame.table(Table.SEATS)
            cur_hp = int(seats[0, SeatCol.HP])
            max_hp = int(seats[0, SeatCol.MAX_HP])

            boundaries: list[dict[str, Any]] = []
            if 1 <= cur_hp <= max_hp <= 512 and max_hp > 1:
                try:
                    for bd in binary_search_threshold(
                        scorer,
                        lambda h: mutate_seat_hp(raw_bytes, h),
                        cur_hp,
                        1,
                        max_hp,
                        a_key=a_key,
                        action_labels=action_labels,
                    ):
                        bd["dim"] = "hp"
                        boundaries.append(bd)
                except TimeoutError:
                    scorer.coverage.failed += 1

            probe_specs: list[dict[str, Any]] = []
            # Test "What if prime Smith target(s) in deck were ALREADY upgraded (+)" (deck size invariant!)
            for ri, cid_val, nm, _ in prioritize_deck_cards_for_ablation(
                frame, vocab, cat, only_unupgraded=True, max_cards=3
            ):
                disp = _card_disp(nm, card_label_fn, 0)
                if cat is not None:
                    try:
                        _ = upgrade_card_row(raw_bytes, vocab, cat, ri, copies=1)
                    except Exception:
                        continue

                    def _apply_rest_upg(b: bytes, target_cid: int = cid_val) -> bytes | None:
                        fc = parse_frame(b, verify_hashes=True)
                        ct = fc.table(Table.CARDS)
                        for idx_c in range(len(ct)):
                            if (
                                int(ct[idx_c, CardCol.ZONE]) == int(Zone.DECK)
                                and int(ct[idx_c, CardCol.SEAT]) == 0
                                and int(ct[idx_c, CardCol.POS]) == -1
                                and int(ct[idx_c, CardCol.CARD_ID]) == target_cid
                                and int(ct[idx_c, CardCol.UPGRADE_LEVEL]) == 0
                            ):
                                try:
                                    return upgrade_card_row(b, vocab, cat, idx_c, copies=1)
                                except ValueError:
                                    continue
                        return None

                    probe_specs.append({
                        "id": f"rest_upg_deck_{nm.lower()}",
                        "group": "deck_upgrade",
                        "label": f"1x [{disp}] in deck already upgraded (+)" if en else f"卡组中 1 张 [{disp}] 已处于升级状态（+）",
                        "apply": _apply_rest_upg,
                    })

            probe_specs.extend(
                build_common_state_probes(
                    frame,
                    vocab,
                    lang=lang,
                    include_energy=True,
                    include_boss=True,
                    include_relics=True,
                    include_potions=True,
                    max_relics=3,
                    relic_label_fn=relic_label_fn,
                    enc_label_fn=enc_label_fn,
                )
            )
            rest_char = vocab.name("character", int(seats[0, SeatCol.CHARACTER_ID])).upper() if len(seats) > 0 else "IRONCLAD"
            probe_specs.extend(
                build_exhaustive_pool_and_deck_probes(
                    frame,
                    vocab,
                    cat,
                    char_name=rest_char,
                    add_group="deck_synergy",
                    id_prefix="rest_deck",
                    lang=lang,
                    card_label_fn=card_label_fn,
                )
            )
            probes: list[dict[str, Any]] = []
            combo_flips: list[dict[str, Any]] = []
            try:
                probes, combo_flips = evaluate_probes_with_beam2(
                    scorer,
                    probe_specs,
                    a_key=a_key,
                    b_key=b_key,
                    action_labels=action_labels,
                    has_prior_single_flip=bool(boundaries),
                )
            except TimeoutError:
                scorer.coverage.failed += 1

            return build_unified_ablation_report(
                screen_kind="REST",
                scorer=scorer,
                action_labels=action_labels,
                focus_idx=focus_row,
                boundaries=boundaries,
                probes=probes,
                combo_flips=combo_flips,
                lang=lang,
                t0=t0,
            )
    except Exception as exc:
        log.warning("REST ablation failed: %s: %s", type(exc).__name__, exc)
        return unavailable_ablation("REST", f"error:{type(exc).__name__}", lang=lang)


def run_card_select_ablation(
    slot: Any,
    game_id: str,
    raw_bytes: bytes,
    pol_res: dict[str, Any] | None,
    action_labels: list[str],
    *,
    vocab_dir: Path | None = None,
    catalog_cards: dict[str, list[dict[str, Any]]] | None = None,
    card_label_fn: Callable[[str, int], str] | None = None,
    relic_label_fn: Callable[[str], str] | None = None,
    enc_label_fn: Callable[[str], str] | None = None,
    lang: str = "zh",
    time_limit: float = 4.0,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run full-auto out-of-combat CARD_SELECT ablation (DECK_UPGRADE / REMOVAL / TRANSFORM / ENCHANT)."""
    t0 = time.perf_counter()
    en = (lang or "").lower().startswith("en")
    eng = getattr(slot, "engine", None)
    if eng is None or not pol_res or not pol_res.get("ok") or not raw_bytes:
        return unavailable_ablation("CARD_SELECT", "no_policy", lang=lang)
    cat = _resolve_catalog_cards(slot, vocab_dir, catalog_cards)
    scorer = VerifiedReplayScorer(slot, game_id, raw_bytes, pol_res, time_limit=time_limit, cancelled=cancelled)
    try:
        with eng.lock:
            if not scorer.open():
                return unavailable_ablation("CARD_SELECT", scorer.unavailable_reason or "unavailable", lang=lang)
            assert scorer.base_scored is not None
            base = scorer.base_scored
            frame = base.frame
            if frame.kind != Kind.CARD_SELECT or int(frame.gvals[G.IN_COMBAT]) != 0 or len(base.ranked) < 2:
                return unavailable_ablation("CARD_SELECT", "unsupported_screen", lang=lang)

            vocab = scorer.vocab
            a_key = base.top_key
            top_lbl_c = action_labels[base.top_row] if base.top_row < len(action_labels) else ""
            focus_row = base.ranked[1][0]
            for r_i, _ in base.ranked[1:]:
                if r_i < len(action_labels) and action_labels[r_i] != top_lbl_c:
                    focus_row = r_i
                    break
            b_key = base.row_to_key.get(focus_row)
            seats = frame.table(Table.SEATS)
            cur_hp = int(seats[0, SeatCol.HP])
            max_hp = int(seats[0, SeatCol.MAX_HP])
            cur_gold = int(seats[0, SeatCol.GOLD])

            boundaries: list[dict[str, Any]] = []
            # 1. Exact HP binary boundary (e.g. low HP flips Upgrade target from attack to block card)
            if 1 <= cur_hp <= max_hp <= 512 and max_hp > 1:
                try:
                    for bd in binary_search_threshold(
                        scorer,
                        lambda h: mutate_seat_hp(raw_bytes, h),
                        cur_hp,
                        1,
                        max_hp,
                        a_key=a_key,
                        action_labels=action_labels,
                    ):
                        bd["dim"] = "hp"
                        boundaries.append(bd)
                except TimeoutError:
                    scorer.coverage.failed += 1

            # 2. Smart Gold sensitivity gate -> full binary boundary ONLY if endpoints [0, hi_gold] move scores or flip!
            hi_gold = max(cur_gold + 250, 400)
            try:
                ep_vals = [g for g in (0, hi_gold) if g != cur_gold]
                ep_raws = [mutate_seat_gold(raw_bytes, g) for g in ep_vals]
                ep_scored = scorer.score_batch(ep_raws) if ep_raws else []
                scorer.coverage.numeric_points += len(ep_scored)
                gold_sensitive = any(
                    sc.top_key != a_key
                    or float(np.max(np.abs(np.where(np.isfinite(sc.raw_logits) & np.isfinite(base.raw_logits), sc.raw_logits - base.raw_logits, 0.0)))) > 1e-3
                    for sc in ep_scored
                )
                if gold_sensitive:
                    for bd in binary_search_threshold(
                        scorer,
                        lambda g: mutate_seat_gold(raw_bytes, g),
                        cur_gold,
                        0,
                        hi_gold,
                        a_key=a_key,
                        action_labels=action_labels,
                    ):
                        bd["dim"] = "gold"
                        boundaries.append(bd)
            except TimeoutError:
                scorer.coverage.failed += 1

            # Extract competing candidate cards A (top) and B (runner-up) directly from SELECT_CARD actions
            acts = frame.table(Table.ACTIONS)
            cards = frame.table(Table.CARDS)
            competing_names: list[str] = []
            ab_tags: list[str] = []
            for ai_cand in [base.top_row, focus_row] + [r for r, _ in base.ranked[2:4]]:
                if 0 <= ai_cand < len(acts) and int(acts[ai_cand, ActionCol.VERB]) == int(Verb.SELECT_CARD) and int(acts[ai_cand, ActionCol.SRC_TABLE]) == int(Table.CARDS):
                    sr = int(acts[ai_cand, ActionCol.SRC_ROW])
                    if 0 <= sr < len(cards):
                        cnm = vocab.name("card", int(cards[sr, CardCol.CARD_ID]))
                        if cnm not in competing_names:
                            competing_names.append(cnm)
                            ab_tags.extend(detect_card_tags(_catalog_card_info(cat, vocab, cnm), cnm))

            probe_specs: list[dict[str, Any]] = []
            # 3. Common state probes (Energy +1, Boss swap, prioritized non-starter Relics, Potions)
            probe_specs.extend(
                build_common_state_probes(
                    frame,
                    vocab,
                    lang=lang,
                    include_energy=True,
                    include_boss=True,
                    include_relics=True,
                    include_potions=True,
                    max_relics=3,
                    relic_label_fn=relic_label_fn,
                    enc_label_fn=enc_label_fn,
                )
            )
            # 4. 100% character single-player pool (+1 add so SELECT_CARD action indices stay intact) + 100% safe deck removals
            cs_char = vocab.name("character", int(seats[0, SeatCol.CHARACTER_ID])).upper() if len(seats) > 0 else "IRONCLAD"
            probe_specs.extend(
                build_exhaustive_pool_and_deck_probes(
                    frame,
                    vocab,
                    cat,
                    char_name=cs_char,
                    add_group="deck_synergy",
                    id_prefix="cs",
                    lang=lang,
                    card_label_fn=card_label_fn,
                    force_add_only=True,
                )
            )
            probes: list[dict[str, Any]] = []
            combo_flips: list[dict[str, Any]] = []
            try:
                probes, combo_flips = evaluate_probes_with_beam2(
                    scorer,
                    probe_specs,
                    a_key=a_key,
                    b_key=b_key,
                    action_labels=action_labels,
                    has_prior_single_flip=bool(boundaries),
                )
            except TimeoutError:
                scorer.coverage.failed += 1

            # 6. Sequential 2nd/3rd-choice priority rollout ("If #1 were already handled/excluded, what wins next?")
            priority_chain: list[dict[str, Any]] = []
            cur_cs_b = raw_bytes
            cur_cs_sc: ScoredFrame | None = base
            for step_i in range(2):
                if cur_cs_sc is None:
                    break
                c_acts = cur_cs_sc.frame.table(Table.ACTIONS)
                n_sel = sum(1 for i in range(len(c_acts)) if int(c_acts[i, ActionCol.VERB]) == int(Verb.SELECT_CARD))
                if n_sel < 2:
                    break
                tr = cur_cs_sc.top_row
                if int(c_acts[tr, ActionCol.VERB]) != int(Verb.SELECT_CARD):
                    break
                c_cards = cur_cs_sc.frame.table(Table.CARDS)
                sr_cur = int(c_acts[tr, ActionCol.SRC_ROW])
                if step_i == 0 and tr < len(action_labels):
                    ex_lbl = action_labels[tr]
                elif 0 <= sr_cur < len(c_cards):
                    ex_lbl = _card_disp(vocab.name("card", int(c_cards[sr_cur, CardCol.CARD_ID])), card_label_fn, int(c_cards[sr_cur, CardCol.UPGRADE_LEVEL]))
                else:
                    ex_lbl = cur_cs_sc.top_key
                try:
                    nxt_cs_b = exclude_card_select_action(cur_cs_b, tr)
                    nxt_cs_sc = scorer.score_single(nxt_cs_b)
                    n_tr = nxt_cs_sc.top_row
                    n_base_idx = base.key_to_row.get(nxt_cs_sc.top_key, -1)
                    if 0 <= n_base_idx < len(action_labels):
                        nxt_lbl = action_labels[n_base_idx]
                    else:
                        nc_acts = nxt_cs_sc.frame.table(Table.ACTIONS)
                        nc_cards = nxt_cs_sc.frame.table(Table.CARDS)
                        nsr = int(nc_acts[n_tr, ActionCol.SRC_ROW]) if int(nc_acts[n_tr, ActionCol.SRC_TABLE]) == int(Table.CARDS) else -1
                        nxt_lbl = (
                            _card_disp(vocab.name("card", int(nc_cards[nsr, CardCol.CARD_ID])), card_label_fn, int(nc_cards[nsr, CardCol.UPGRADE_LEVEL]))
                            if 0 <= nsr < len(nc_cards) else nxt_cs_sc.top_key
                        )
                    priority_chain.append({
                        "step": step_i + 1,
                        "excluded_label": ex_lbl,
                        "next_top_label": nxt_lbl,
                        "next_top_prob": round(float(nxt_cs_sc.top_prob), 4),
                    })
                    cur_cs_b = nxt_cs_b
                    cur_cs_sc = nxt_cs_sc
                except TimeoutError:
                    scorer.coverage.failed += 1
                    break
                except Exception:
                    log.debug("CARD_SELECT priority rollout skipped at step %d", step_i + 1, exc_info=True)
                    break

            sub_kind = int(frame.gvals[G.KIND_SUB])
            rep = build_unified_ablation_report(
                screen_kind="CARD_SELECT",
                scorer=scorer,
                action_labels=action_labels,
                focus_idx=focus_row,
                boundaries=boundaries,
                probes=probes,
                combo_flips=combo_flips,
                extra={
                    "kind_sub": sub_kind,
                    "competing_cards": competing_names[:2],
                    "priority_chain": priority_chain,
                },
                lang=lang,
                t0=t0,
            )
            if priority_chain:
                first_p = priority_chain[0]
                tail_zh = " → ".join(f"[{p['next_top_label']}]({p['next_top_prob']*100:.0f}%)" for p in priority_chain)
                tail_en = " -> ".join(f"[{p['next_top_label']}]({p['next_top_prob']*100:.0f}%)" for p in priority_chain)
                rep["bullets_zh"].append(f"顺位递补推演：若首选 [{first_p['excluded_label']}] 已处理/不可选 → 递补顺位 {tail_zh}")
                rep["bullets_en"].append(f"Priority fallback if [{first_p['excluded_label']}] is excluded -> {tail_en}")
                rep["bullets"] = rep["bullets_en"] if en else rep["bullets_zh"]
            return rep
    except Exception as exc:
        log.warning("CARD_SELECT ablation failed: %s: %s", type(exc).__name__, exc)
        return unavailable_ablation("CARD_SELECT", f"error:{type(exc).__name__}", lang=lang)


def run_combat_ablation(
    slot: Any,
    game_id: str,
    raw_bytes: bytes,
    pol_res: dict[str, Any] | None,
    action_labels: list[str],
    *,
    relic_label_fn: Callable[[str], str] | None = None,
    monster_label_fn: Callable[[str], str] | None = None,
    lang: str = "zh",
    time_limit: float = 3.5,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """On-demand COMBAT key-turn / potion ablation (never runs automatically on normal combat turns)."""
    t0 = time.perf_counter()
    en = (lang or "").lower().startswith("en")
    eng = getattr(slot, "engine", None)
    if eng is None or not pol_res or not pol_res.get("ok") or not raw_bytes:
        return unavailable_ablation("COMBAT", "no_policy", lang=lang)
    scorer = VerifiedReplayScorer(slot, game_id, raw_bytes, pol_res, time_limit=time_limit, cancelled=cancelled)
    try:
        with eng.lock:
            if not scorer.open():
                return unavailable_ablation("COMBAT", scorer.unavailable_reason or "unavailable", lang=lang)
            assert scorer.base_scored is not None
            base = scorer.base_scored
            frame = base.frame
            if frame.kind != Kind.COMBAT or len(base.ranked) < 2:
                return unavailable_ablation("COMBAT", "unsupported_screen", lang=lang)

            vocab = scorer.vocab
            a_key = base.top_key
            top_lbl_c = action_labels[base.top_row] if base.top_row < len(action_labels) else ""
            focus_row = base.ranked[1][0]
            for r_i, _ in base.ranked[1:]:
                if r_i < len(action_labels) and action_labels[r_i] != top_lbl_c:
                    focus_row = r_i
                    break
            b_key = base.row_to_key.get(focus_row)
            seats = frame.table(Table.SEATS)
            cur_hp = int(seats[0, SeatCol.HP])
            max_hp = int(seats[0, SeatCol.MAX_HP])
            cur_energy = int(seats[0, SeatCol.ENERGY])

            boundaries: list[dict[str, Any]] = []
            # 1. Sampled O(log N) player HP binary boundary (syncs both SEATS & CREATURES!)
            if 1 <= cur_hp <= max_hp <= 512 and max_hp > 1:
                try:
                    for bd in binary_search_threshold(
                        scorer,
                        lambda h: mutate_combat_state(raw_bytes, player_hp=h),
                        cur_hp,
                        1,
                        max_hp,
                        a_key=a_key,
                        action_labels=action_labels,
                    ):
                        bd["dim"] = "hp"
                        boundaries.append(bd)
                except TimeoutError:
                    scorer.coverage.failed += 1

            # 2. Incoming enemy attack intent damage delta binary search
            intents = frame.table(Table.INTENTS)
            atk_dmgs = [int(intents[i, IntentCol.DMG_SEAT0]) for i in range(len(intents)) if int(intents[i, IntentCol.DMG_SEAT0]) > 0]
            if atk_dmgs:
                cur_base_dmg = max(atk_dmgs)
                try:
                    for bd in binary_search_threshold(
                        scorer,
                        lambda d: mutate_combat_state(raw_bytes, intent_dmg_delta=int(d) - cur_base_dmg),
                        cur_base_dmg,
                        0,
                        cur_base_dmg + 25,
                        a_key=a_key,
                        action_labels=action_labels,
                    ):
                        bd["dim"] = "intent_dmg"
                        boundaries.append(bd)
                except TimeoutError:
                    scorer.coverage.failed += 1

            # 3. Tactical combat probes: Turn Energy +1 / -1, Multi-Enemy Target-Aware lethal/full HP, Potion clear, prioritized Relics
            probe_specs: list[dict[str, Any]] = []
            if 0 <= cur_energy < 10:
                probe_specs.append({
                    "id": "combat_energy_plus_1",
                    "group": "energy",
                    "label": f"Turn energy {cur_energy} -> {cur_energy + 1}" if en else f"本回合能量 {cur_energy} → {cur_energy + 1}",
                    "apply": lambda b, ne=cur_energy + 1: mutate_combat_state(b, player_energy=ne),
                })
            if cur_energy >= 1:
                probe_specs.append({
                    "id": "combat_energy_minus_1",
                    "group": "energy",
                    "label": f"Turn energy {cur_energy} -> {cur_energy - 1}" if en else f"本回合少 1 点能量（{cur_energy} → {cur_energy - 1}）",
                    "apply": lambda b, ne=cur_energy - 1: mutate_combat_state(b, player_energy=ne),
                })

            creatures = frame.table(Table.CREATURES)
            acts = frame.table(Table.ACTIONS)
            alive_enemies = [
                i for i in range(len(creatures))
                if int(creatures[i, CreatureCol.KIND]) == int(CreatureKind.ENEMY) and int(creatures[i, CreatureCol.HP]) > 0
            ]
            if alive_enemies:
                dmg_by_enemy: dict[int, int] = {er: 0 for er in alive_enemies}
                for ii in range(len(intents)):
                    orow = int(intents[ii, IntentCol.OWNER_ROW])
                    dmg = int(intents[ii, IntentCol.DMG_SEAT0])
                    hits = max(1, int(intents[ii, IntentCol.HITS]))
                    if orow in dmg_by_enemy and dmg > 0:
                        dmg_by_enemy[orow] += dmg * hits

                # Prioritize enemies targeted by top action A & runner-up B first, then highest-threat enemies (up to 3)
                prio_enemies: list[int] = []
                for ai_t in (base.top_row, focus_row):
                    if 0 <= ai_t < len(acts):
                        tgt = int(acts[ai_t, ActionCol.TGT_ROW])
                        if tgt in dmg_by_enemy and tgt not in prio_enemies:
                            prio_enemies.append(tgt)
                rem_enemies = sorted(
                    [er for er in alive_enemies if er not in prio_enemies],
                    key=lambda er: (-dmg_by_enemy.get(er, 0), int(creatures[er, CreatureCol.HP]), er),
                )
                prio_enemies.extend(rem_enemies)

                model_counts: dict[int, int] = {}
                for er in alive_enemies:
                    mid = int(creatures[er, CreatureCol.MODEL_ID])
                    model_counts[mid] = model_counts.get(mid, 0) + 1

                for er in prio_enemies[:3]:
                    ehp = int(creatures[er, CreatureCol.HP])
                    emax = int(creatures[er, CreatureCol.MAX_HP])
                    mid = int(creatures[er, CreatureCol.MODEL_ID])
                    m_raw = vocab.name("monster", mid) if mid > 1 else ""
                    m_disp = (
                        monster_label_fn(m_raw)
                        if (m_raw and callable(monster_label_fn))
                        else (m_raw or ("Enemy" if en else "目标敌人"))
                    )
                    if model_counts.get(mid, 0) >= 2:
                        m_disp = f"{m_disp}#{int(creatures[er, CreatureCol.POS]) + 1}"
                    if ehp > 6:
                        probe_specs.append({
                            "id": f"combat_enemy_low_hp_{er}",
                            "group": "enemy_hp",
                            "label": (
                                f"[{m_disp}] HP {ehp} -> 5 (lethal range)"
                                if en else f"[{m_disp}] 血量降至 5 HP（原 {ehp}，斩杀线）"
                            ),
                            "apply": lambda b, row_e=er: mutate_combat_state(b, enemy_row=row_e, enemy_hp=5),
                        })
                    if ehp < emax:
                        probe_specs.append({
                            "id": f"combat_enemy_full_hp_{er}",
                            "group": "enemy_hp",
                            "label": f"[{m_disp}] full HP ({emax})" if en else f"[{m_disp}] 处于满血（{emax} HP）",
                            "apply": lambda b, row_e=er, mh=emax: mutate_combat_state(b, enemy_row=row_e, enemy_hp=mh),
                        })

            # Cleanly clear owned potions if carrying (never adds invalid USE_POTION actions!)
            pots = frame.table(Table.POTIONS)
            has_pots = any(
                int(pots[i, PotionCol.ZONE]) == int(ItemZone.OWNED) and int(pots[i, PotionCol.SEAT]) == 0
                for i in range(len(pots))
            )
            if has_pots:
                probe_specs.append({
                    "id": "combat_clear_potions",
                    "group": "potion",
                    "label": "No potions in belt (0 potions)" if en else "腰带清空（0 瓶药水）",
                    "apply": lambda b: clear_owned_potions(b),
                })

            # Clean relic removal (up to 3 prioritized non-starter combat relics)
            probe_specs.extend(
                build_common_state_probes(
                    frame,
                    vocab,
                    lang=lang,
                    include_energy=False,
                    include_boss=False,
                    include_relics=True,
                    include_potions=False,
                    max_relics=3,
                    relic_label_fn=relic_label_fn,
                )
            )

            probes: list[dict[str, Any]] = []
            combo_flips: list[dict[str, Any]] = []
            try:
                probes, combo_flips = evaluate_probes_with_beam2(
                    scorer,
                    probe_specs,
                    a_key=a_key,
                    b_key=b_key,
                    action_labels=action_labels,
                    has_prior_single_flip=bool(boundaries),
                )
            except TimeoutError:
                scorer.coverage.failed += 1

            return build_unified_ablation_report(
                screen_kind="COMBAT",
                scorer=scorer,
                action_labels=action_labels,
                focus_idx=focus_row,
                boundaries=boundaries,
                probes=probes,
                combo_flips=combo_flips,
                extra={
                    "turn": int(frame.gvals[G.COMBAT_ROUND]),
                    "incoming_attack_intents": atk_dmgs,
                    "on_demand_only": True,
                },
                lang=lang,
                t0=t0,
            )
    except Exception as exc:
        log.warning("COMBAT ablation failed: %s: %s", type(exc).__name__, exc)
        return unavailable_ablation("COMBAT", f"error:{type(exc).__name__}", lang=lang)


def run_generic_macro_ablation(
    screen_name: str,
    expected_kind: int,
    slot: Any,
    game_id: str,
    raw_bytes: bytes,
    pol_res: dict[str, Any] | None,
    action_labels: list[str],
    *,
    vocab_dir: Path | None = None,
    catalog_cards: dict[str, list[dict[str, Any]]] | None = None,
    focus_action_idx: int | None = None,
    card_label_fn: Callable[[str, int], str] | None = None,
    relic_label_fn: Callable[[str], str] | None = None,
    enc_label_fn: Callable[[str], str] | None = None,
    lang: str = "zh",
    time_limit: float = 4.0,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Run Scheme B exhaustive character-pool + deck-removal + HP/state ablation for REWARD, TREASURE, BUNDLE, CONFIRM."""
    t0 = time.perf_counter()
    eng = getattr(slot, "engine", None)
    if eng is None or not pol_res or not pol_res.get("ok") or not raw_bytes:
        return unavailable_ablation(screen_name, "no_policy", lang=lang)
    cat = _resolve_catalog_cards(slot, vocab_dir, catalog_cards)
    scorer = VerifiedReplayScorer(slot, game_id, raw_bytes, pol_res, time_limit=time_limit, cancelled=cancelled)
    try:
        with eng.lock:
            if not scorer.open():
                return unavailable_ablation(screen_name, scorer.unavailable_reason or "unavailable", lang=lang)
            assert scorer.base_scored is not None
            base = scorer.base_scored
            frame = base.frame
            if int(frame.kind) != int(expected_kind) or int(frame.gvals[G.IN_COMBAT]) != 0 or len(base.ranked) < 2:
                return unavailable_ablation(screen_name, "unsupported_screen", lang=lang)

            vocab = scorer.vocab
            a_key = base.top_key
            focus_row = (
                focus_action_idx
                if (focus_action_idx is not None and focus_action_idx != base.top_row and focus_action_idx in base.row_to_key)
                else base.ranked[1][0]
            )
            b_key = base.row_to_key.get(focus_row)
            seats = frame.table(Table.SEATS)
            cur_hp = int(seats[0, SeatCol.HP]) if len(seats) > 0 else 0
            max_hp = int(seats[0, SeatCol.MAX_HP]) if len(seats) > 0 else 0

            boundaries: list[dict[str, Any]] = []
            if 1 <= cur_hp <= max_hp <= 512 and max_hp > 1:
                try:
                    for bd in binary_search_threshold(
                        scorer,
                        lambda h: mutate_seat_hp(raw_bytes, h),
                        cur_hp,
                        1,
                        max_hp,
                        a_key=a_key,
                        action_labels=action_labels,
                    ):
                        bd["dim"] = "hp"
                        boundaries.append(bd)
                except TimeoutError:
                    scorer.coverage.failed += 1

            probe_specs = build_common_state_probes(
                frame,
                vocab,
                lang=lang,
                include_energy=True,
                include_boss=True,
                include_relics=True,
                include_potions=True,
                max_relics=3,
                relic_label_fn=relic_label_fn,
                enc_label_fn=enc_label_fn,
            )
            char_name = vocab.name("character", int(seats[0, SeatCol.CHARACTER_ID])).upper() if len(seats) > 0 else "IRONCLAD"
            probe_specs.extend(
                build_exhaustive_pool_and_deck_probes(
                    frame,
                    vocab,
                    cat,
                    char_name=char_name,
                    add_group="deck_synergy",
                    id_prefix=f"{screen_name.lower()}_deck",
                    lang=lang,
                    card_label_fn=card_label_fn,
                )
            )
            probes, combo_flips = evaluate_probes_with_beam2(
                scorer,
                probe_specs,
                a_key=a_key,
                b_key=b_key,
                action_labels=action_labels,
                mut_label_fn=lambda sc, r: _label_mutated_action(sc, r, vocab, card_label_fn, lang=lang),
                has_prior_single_flip=bool(boundaries),
            )
            return build_unified_ablation_report(
                screen_kind=screen_name,
                scorer=scorer,
                action_labels=action_labels,
                focus_idx=focus_row,
                boundaries=boundaries,
                probes=probes,
                combo_flips=combo_flips,
                lang=lang,
                t0=t0,
            )
    except Exception as exc:
        log.warning("%s ablation failed: %s: %s", screen_name, type(exc).__name__, exc)
        return unavailable_ablation(screen_name, f"error:{type(exc).__name__}", lang=lang)


def run_screen_ablation(
    kind_val: int,
    slot: Any,
    game_id: str,
    raw_bytes: bytes,
    pol_res: dict[str, Any] | None,
    action_labels: list[str],
    *,
    vocab_dir: Path | None = None,
    catalog_cards: dict[str, list[dict[str, Any]]] | None = None,
    focus_action_idx: int | None = None,
    card_label_fn: Callable[[str, int], str] | None = None,
    relic_label_fn: Callable[[str], str] | None = None,
    potion_label_fn: Callable[[str], str] | None = None,
    enc_label_fn: Callable[[str], str] | None = None,
    lang: str = "zh",
    time_limit: float | None = None,
    cancelled: Callable[[], bool] | None = None,
    shared_raw_cache: dict[Any, Any] | None = None,
) -> dict[str, Any] | None:
    """Unified screen dispatcher for automatic counterfactual ablation."""
    eff_limit = (
        float(time_limit)
        if time_limit is not None
        else default_time_limit_for_slot(slot, is_shop=(kind_val == int(Kind.SHOP)))
    )
    if kind_val == int(Kind.CARD_REWARD):
        return run_card_reward_ablation(
            slot,
            game_id,
            raw_bytes,
            pol_res,
            action_labels,
            vocab_dir=vocab_dir,
            catalog_cards=catalog_cards,
            focus_action_idx=focus_action_idx,
            card_label_fn=card_label_fn,
            relic_label_fn=relic_label_fn,
            enc_label_fn=enc_label_fn,
            lang=lang,
            time_limit=eff_limit,
            cancelled=cancelled,
            shared_raw_cache=shared_raw_cache,
        )
    if kind_val == int(Kind.SHOP):
        return run_shop_ablation(
            slot,
            game_id,
            raw_bytes,
            pol_res,
            action_labels,
            vocab_dir=vocab_dir,
            catalog_cards=catalog_cards,
            card_label_fn=card_label_fn,
            relic_label_fn=relic_label_fn,
            potion_label_fn=potion_label_fn,
            enc_label_fn=enc_label_fn,
            lang=lang,
            time_limit=max(eff_limit, 4.5),
            cancelled=cancelled,
        )
    if kind_val == int(Kind.EVENT):
        return run_event_ablation(
            slot,
            game_id,
            raw_bytes,
            pol_res,
            action_labels,
            vocab_dir=vocab_dir,
            catalog_cards=catalog_cards,
            card_label_fn=card_label_fn,
            relic_label_fn=relic_label_fn,
            enc_label_fn=enc_label_fn,
            lang=lang,
            time_limit=eff_limit,
            cancelled=cancelled,
        )
    if kind_val == int(Kind.MAP):
        return run_map_ablation(
            slot,
            game_id,
            raw_bytes,
            pol_res,
            action_labels,
            vocab_dir=vocab_dir,
            catalog_cards=catalog_cards,
            card_label_fn=card_label_fn,
            relic_label_fn=relic_label_fn,
            enc_label_fn=enc_label_fn,
            lang=lang,
            time_limit=eff_limit,
            cancelled=cancelled,
        )
    if kind_val == int(Kind.REST):
        return run_rest_ablation(
            slot,
            game_id,
            raw_bytes,
            pol_res,
            action_labels,
            vocab_dir=vocab_dir,
            catalog_cards=catalog_cards,
            card_label_fn=card_label_fn,
            relic_label_fn=relic_label_fn,
            enc_label_fn=enc_label_fn,
            lang=lang,
            time_limit=eff_limit,
            cancelled=cancelled,
        )
    if kind_val == int(Kind.CARD_SELECT):
        return run_card_select_ablation(
            slot,
            game_id,
            raw_bytes,
            pol_res,
            action_labels,
            vocab_dir=vocab_dir,
            catalog_cards=catalog_cards,
            card_label_fn=card_label_fn,
            relic_label_fn=relic_label_fn,
            enc_label_fn=enc_label_fn,
            lang=lang,
            time_limit=eff_limit,
            cancelled=cancelled,
        )
    macro_extra_kinds = {
        int(Kind.REWARD): "REWARD",
        int(Kind.TREASURE): "TREASURE",
        int(Kind.BUNDLE): "BUNDLE",
        int(Kind.CONFIRM): "CONFIRM",
    }
    if kind_val in macro_extra_kinds:
        return run_generic_macro_ablation(
            macro_extra_kinds[kind_val],
            kind_val,
            slot,
            game_id,
            raw_bytes,
            pol_res,
            action_labels,
            vocab_dir=vocab_dir,
            catalog_cards=catalog_cards,
            focus_action_idx=focus_action_idx,
            card_label_fn=card_label_fn,
            relic_label_fn=relic_label_fn,
            enc_label_fn=enc_label_fn,
            lang=lang,
            time_limit=eff_limit,
            cancelled=cancelled,
        )
    return None
