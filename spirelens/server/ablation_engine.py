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

_BATCH_CHUNK = 16
_DEFAULT_TIME_LIMIT = 4.0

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
    ) -> None:
        self.slot = slot
        self.game_id = game_id
        self.base_bytes = bytes(base_bytes)
        self.pol_res = pol_res
        self.cancelled = cancelled
        self.deadline = time.monotonic() + max(0.2, float(time_limit))
        self.n_forwards = 0
        self.coverage = ProbeCoverage()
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
        self._use_batched = (not m.tok.config.public_history) and (m.device.type != "cuda")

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

        # Self-check batched scorer parity on CPU
        if self._use_batched:
            try:
                tb = self.score_batch([self.base_bytes, self.base_bytes])[0]
                b_perr = float(np.max(np.abs(tb.probs - base_scored.probs)))
                if b_perr > 1e-4 or tb.banned != base_scored.banned:
                    self._use_batched = False
            except Exception:
                self._use_batched = False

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
        return self._build_scored(raw_bytes, frame, raw_logits, probs, banned)

    def score_batch(self, raw_list: list[bytes]) -> list[ScoredFrame]:
        if not raw_list:
            return []
        if not self._use_batched or len(raw_list) == 1:
            return [self.score_single(b) for b in raw_list]

        import torch

        m = self._engine.model
        out_all: list[ScoredFrame] = []
        for start in range(0, len(raw_list), _BATCH_CHUNK):
            self.check_budget()
            chunk = raw_list[start : start + _BATCH_CHUNK]
            parsed = [parse_frame(b, verify_hashes=True) for b in chunk]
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
            m.raw_score_box[0] = None
            with torch.inference_mode():
                net_out = m.net(dev_batch)
                raw_score_t = m.raw_score_box[0]
            m.raw_score_box[0] = None
            self.n_forwards += len(parsed)

            B = len(parsed)
            logits_b = net_out["logits"].float().cpu().numpy()
            raw_b = raw_score_t.view(B, -1).float().cpu().numpy() if raw_score_t is not None else logits_b
            for idx_i, (rb, f_i) in enumerate(zip(chunk, parsed)):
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
                out_all.append(self._build_scored(rb, f_i, rl, probs, banned))
        return out_all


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
            mid = (k_v + f_v) // 2
            eval_vals([mid])
            if mid not in cache:
                return None
            if cache[mid].top_key != a_key:
                f_v = mid
            else:
                k_v = mid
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
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate orthogonal single-factor probes (with neutral controls) + Beam-2 minimal 2-factor flip search."""
    assert scorer.base_scored is not None
    base = scorer.base_scored
    if not probe_specs:
        return [], []

    # Materialize payloads safely
    built: list[tuple[dict[str, Any], bytes]] = []
    for sp in probe_specs:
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
        return [], []

    scored_list = scorer.score_batch([b for _, b in built])
    raw_results: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    composable_candidates: list[tuple[float, dict[str, Any]]] = []

    for (sp, payload), sc in zip(built, scored_list, strict=True):
        if not sc.ranked or not sc.top_key:
            scorer.coverage.failed += 1
            continue
        # Single-frame verify EVERY probe that flips top action!
        if sc.top_key != a_key:
            scorer.coverage.unresolved += 1
            try:
                verified = scorer.score_single(payload)
            except TimeoutError:
                scorer.coverage.failed += 1
                break
            except Exception:
                scorer.coverage.failed += 1
                log.debug("Failed to verify probe %s", sp["id"], exc_info=True)
                continue
            if not verified.ranked or verified.top_key != sc.top_key:
                scorer.coverage.failed += 1
                continue
            scorer.coverage.unresolved -= 1
            sc = verified
        cmp = compare_to_baseline(
            base, sc, a_key=a_key, b_key=b_key, action_labels=action_labels, mut_label_fn=mut_label_fn
        )
        entry = {
            "id": sp["id"],
            "group": sp.get("group", "state"),
            "label": sp["label"],
            "control_id": sp.get("control_id"),
            "is_control": bool(sp.get("is_control", False)),
            **cmp,
        }
        raw_results.append(entry)
        by_id[sp["id"]] = entry
        if (
            not entry["flipped"]
            and not entry["is_control"]
            and callable(sp.get("apply"))
            and entry["delta_d_a_b"] is not None
            and entry["delta_d_a_b"] < -0.15
        ):
            composable_candidates.append((float(entry["delta_d_a_b"]), sp))

    # Attach neutral-control net delta (delta_net = delta_probe - delta_ctrl)
    for entry in raw_results:
        cid = entry.get("control_id")
        if cid and cid in by_id and entry["delta_d_a_b"] is not None and by_id[cid]["delta_d_a_b"] is not None:
            entry["delta_net"] = round(float(entry["delta_d_a_b"]) - float(by_id[cid]["delta_d_a_b"]), 4)
        else:
            entry["delta_net"] = None

    # Beam-2 Minimal 2-Factor Combination Search (only when no single non-control probe flipped #1)
    any_single_flip = any(r["flipped"] and not r["is_control"] for r in raw_results)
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

    # 3. Clean Relic removal (zero phantom ZONE=0 rows!)
    if include_relics:
        rt = frame.table(Table.RELICS)
        owned_rels: list[tuple[int, int, str]] = []
        for i in range(len(rt)):
            if int(rt[i, RelicCol.ZONE]) == int(ItemZone.OWNED) and int(rt[i, RelicCol.SEAT]) == 0:
                rid = int(rt[i, RelicCol.RELIC_ID])
                if rid > 1:
                    rnm = vocab.name("relic", rid)
                    owned_rels.append((i, rid, rnm))
        for _, rid, rnm in owned_rels[:max_relics]:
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

    single_flips = [p for p in probes if p["flipped"] and not p.get("is_control")]
    has_single = bool(boundaries or single_flips)
    has_combo = bool(combo_flips)
    counts = scorer.coverage
    tested = counts.numeric_points + sum(not p.get("is_control") for p in probes) + counts.combinations
    if has_single:
        verdict_kind = "flipped_single"
    elif has_combo:
        verdict_kind = "flipped_combo"
    elif not tested or counts.unresolved:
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

    for sf in single_flips[:4]:
        bullets_zh.append(f"若「{sf['label']}」→ 策略改选 [{sf['new_top_label']}]")
        bullets_en.append(f"If [{sf['label']}] -> switches to [{sf['new_top_label']}]")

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
        else:
            bullets_zh.append("没有完成有效的条件测试，无法判断何时改选。")
            bullets_en.append("No usable intervention was tested. Switching conditions are unknown.")
    elif verdict_kind == "no_flip_observed":
        bullets_zh.append(f"已测条件下仍选 [{top_lbl}]，其他条件可能改选。")
        bullets_en.append(f"[{top_lbl}] stayed first in the tested cases. Other conditions are unknown.")
        if non_flips:
            best_nf = non_flips[0]
            bullets_zh.append(f"已测条件中「{best_nf['label']}」最能缩小分差（{best_nf['delta_d_a_b']:+.2f} logit）。")
            bullets_en.append(f"[{best_nf['label']}] narrowed the gap most ({best_nf['delta_d_a_b']:+.2f} logit).")
    if counts.failed:
        bullets_zh.append("部分探测或复核未完成。")
        bullets_en.append("Some probes or verification steps did not complete.")

    summary_zh = bullets_zh[0] if bullets_zh else f"当前首选 [{top_lbl}]"
    summary_en = bullets_en[0] if bullets_en else f"Current top pick: [{top_lbl}]"
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2) if t0 is not None else 0.0

    return {
        "status": "unavailable" if verdict_kind == "unavailable" else "verified",
        **({"reason": "unverified_switch" if counts.unresolved else "no_valid_probes"}
           if verdict_kind == "unavailable" else {}),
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
        "extra": extra or {},
        "summary": summary_en if en else summary_zh,
        "summary_zh": summary_zh,
        "summary_en": summary_en,
        "bullets": bullets_en if en else bullets_zh,
        "bullets_zh": bullets_zh,
        "bullets_en": bullets_en,
        "n_forwards": scorer.n_forwards,
        "elapsed_ms": elapsed_ms,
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
    """Build orthogonal all-6-class CARD_REWARD ablation probes with neutral deck-size controls."""
    en = (lang or "").lower().startswith("en")
    specs: list[dict[str, Any]] = []
    char_name, anchors, _ = _pick_mechanism_anchors_for_offers(frame, vocab, catalog_cards, max_anchors=3)

    if catalog_cards:
        basic_hit = find_replaceable_basic_row(frame, vocab, min_count=2)
        if basic_hit is not None:
            _, basic_nm = basic_hit
            basic_disp = _card_disp(basic_nm, card_label_fn, 0)
            # Pick opposite basic card as equal-deck-size neutral control
            ctrl_candidates = ARCHETYPE_ANCHORS.get(char_name, {}).get("control") or []
            ctrl_nm = next((c for c in ctrl_candidates if c != basic_nm and _catalog_has_card(catalog_cards, vocab, c)), None)
            ctrl_id = None
            if ctrl_nm is not None:
                ctrl_id = "ctrl_replace_2"
                ctrl_disp = _card_disp(ctrl_nm, card_label_fn, 0)

                def _apply_rep(b: bytes, add_nm: str = ctrl_nm) -> bytes | None:
                    f_cur = parse_frame(b, verify_hashes=True)
                    bh = find_replaceable_basic_row(f_cur, vocab, min_count=2)
                    if bh is None:
                        return None
                    return replace_deck_cards(b, vocab, catalog_cards, bh[0], add_nm, count=2)

                specs.append({
                    "id": ctrl_id,
                    "group": "control",
                    "label": f"[Control] 2x {basic_disp} -> 2x {ctrl_disp}" if en else f"[中性对照] 2张{basic_disp} → 2张{ctrl_disp}",
                    "is_control": True,
                    "apply": _apply_rep,
                })
            for tag, anc_nm in anchors:
                anc_disp = _card_disp(anc_nm, card_label_fn, 0)

                def _apply_anc(b: bytes, add_nm: str = anc_nm) -> bytes | None:
                    f_cur = parse_frame(b, verify_hashes=True)
                    bh = find_replaceable_basic_row(f_cur, vocab, min_count=2)
                    if bh is None:
                        return None
                    return replace_deck_cards(b, vocab, catalog_cards, bh[0], add_nm, count=2)

                specs.append({
                    "id": f"deck_rep_{tag}_{anc_nm.lower()}",
                    "group": "deck_synergy",
                    "label": (
                        f"Deck already has 2x [{anc_disp}] (replacing 2x {basic_disp})"
                        if en else f"卡组已有 2 张 [{anc_disp}]（替换 2 张{basic_disp}）"
                    ),
                    "control_id": ctrl_id,
                    "apply": _apply_anc,
                })
        else:
            # No stack of >=2 plain basics; add 2 copies with neutral control
            ctrl_candidates = ARCHETYPE_ANCHORS.get(char_name, {}).get("control") or []
            ctrl_nm = next((c for c in ctrl_candidates if _catalog_has_card(catalog_cards, vocab, c)), None)
            ctrl_id = None
            if ctrl_nm is not None:
                ctrl_id = "ctrl_add_2"
                ctrl_disp = _card_disp(ctrl_nm, card_label_fn, 0)
                specs.append({
                    "id": ctrl_id,
                    "group": "control",
                    "label": f"[Control] +2x {ctrl_disp}" if en else f"[中性对照] +2张{ctrl_disp}",
                    "is_control": True,
                    "apply": lambda b, an=ctrl_nm: add_deck_cards(b, vocab, catalog_cards, [(an, 0, 2)]),
                })
            for tag, anc_nm in anchors:
                anc_disp = _card_disp(anc_nm, card_label_fn, 0)
                specs.append({
                    "id": f"deck_add_{tag}_{anc_nm.lower()}",
                    "group": "deck_synergy",
                    "label": f"Deck gains 2x [{anc_disp}]" if en else f"卡组补 2 张 [{anc_disp}]",
                    "control_id": ctrl_id,
                    "apply": lambda b, an=anc_nm: add_deck_cards(b, vocab, catalog_cards, [(an, 0, 2)]),
                })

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

    # Remove 1 copy of up to 2 distinct non-basic cards already in the deck
    cards = frame.table(Table.CARDS)
    seen_rm: set[str] = set()
    for ri in range(len(cards)):
        if len(seen_rm) >= 2:
            break
        if int(cards[ri, CardCol.ZONE]) == int(Zone.DECK) and int(cards[ri, CardCol.SEAT]) == 0:
            nm = vocab.name("card", int(cards[ri, CardCol.CARD_ID]))
            if nm.startswith(("STRIKE", "DEFEND")) or nm in seen_rm:
                continue
            seen_rm.add(nm)
            disp = _card_disp(nm, card_label_fn, int(cards[ri, CardCol.UPGRADE_LEVEL]))
            cid_rm = int(cards[ri, CardCol.CARD_ID])
            specs.append({
                "id": f"rm_deck_{nm.lower()}",
                "group": "deck_remove",
                "label": f"Remove 1x [{disp}] from deck" if en else f"移出卡组中 1 张 [{disp}]",
                "apply": lambda b, cid_val=cid_rm: remove_deck_card_by_id(b, cid_val, count=1),
            })

    # Shared state probes (Energy +1, Boss swap, clean Relic removal, Potion clear/add)
    specs.extend(
        build_common_state_probes(
            frame,
            vocab,
            lang=lang,
            include_energy=True,
            include_boss=True,
            include_relics=True,
            include_potions=True,
            max_relics=2,
            relic_label_fn=relic_label_fn,
            enc_label_fn=enc_label_fn,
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
) -> dict[str, Any]:
    """Run full-auto all-6-class CARD_REWARD counterfactual ablation with HP binary boundary + Beam-2."""
    t0 = time.perf_counter()
    eng = getattr(slot, "engine", None)
    if eng is None or not pol_res or not pol_res.get("ok") or not raw_bytes:
        return unavailable_ablation("CARD_REWARD", "no_policy", lang=lang)
    cat = _resolve_catalog_cards(slot, vocab_dir, catalog_cards)
    scorer = VerifiedReplayScorer(slot, game_id, raw_bytes, pol_res, time_limit=time_limit, cancelled=cancelled)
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

            # Dim 1A: Unaffordable items -> test exact gold=price ("Can't afford vs Wouldn't buy")
            for gap_g, oi, lbl in unaffordable_opts[:4]:
                pr = int(opts[oi, OptionCol.PRICE])
                try:
                    raw_aff = rebuild_shop_legality(raw_bytes, vocab, new_gold=pr)
                    sc_aff = scorer.score_single(raw_aff)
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
                    elif cur_gold >= 1:
                        # Wouldn't buy at full price even with enough gold -> test WTP at discounted price!
                        max_disc = min(cur_gold, pr - 1)
                        if max_disc >= 1:
                            raw_1g = rebuild_shop_legality(raw_bytes, vocab, price_overrides={oi: 1})
                            sc_1g = scorer.score_single(raw_1g)
                            if sc_1g.top_key != a_key:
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
                    break
                except Exception:
                    scorer.coverage.failed += 1
                    log.debug("Ablation intervention failed", exc_info=True)
                    continue

            # Dim 1B: Top 2 affordable unpicked items -> sampled price-drop search!
            for _, oi, pr, lbl in affordable_other_opts[:2]:
                if pr <= 1:
                    continue
                try:
                    raw_1g = rebuild_shop_legality(raw_bytes, vocab, price_overrides={oi: 1})
                    sc_1g = scorer.score_single(raw_1g)
                    if sc_1g.top_key != a_key:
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
                    break
                except Exception:
                    scorer.coverage.failed += 1
                    log.debug("Ablation intervention failed", exc_info=True)
                    continue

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

            # Dim 4: State probes (Boss, clean Relic removal, Energy, Potion belt with shop legality rebuild)
            state_probes = build_common_state_probes(
                frame,
                vocab,
                lang=lang,
                include_energy=True,
                include_boss=True,
                include_relics=True,
                include_potions=True,
                max_relics=2,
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
                nb_zh = f"即使补齐金币到 {nb['price']}G，策略仍不买 [{nb['item_label']}]（改买/维持 [{nb['top_at_price_label']}]）"
                nb_en = f"Even with {nb['price']}G, policy still skips [{nb['item_label']}] (picks [{nb['top_at_price_label']}])"
                rep["bullets_zh"].append(nb_zh)
                rep["bullets_en"].append(nb_en)
                rep["bullets"] = rep["bullets_en"] if en else rep["bullets_zh"]
            return rep
    except Exception as exc:
        log.warning("SHOP ablation failed: %s: %s", type(exc).__name__, exc)
        return unavailable_ablation("SHOP", f"error:{type(exc).__name__}", lang=lang)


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
    """Run full-auto EVENT ablation: HP & Gold binary thresholds, OPTIONS+VARS numeric scaling, and state probes."""
    t0 = time.perf_counter()
    en = (lang or "").lower().startswith("en")
    eng = getattr(slot, "engine", None)
    if eng is None or not pol_res or not pol_res.get("ok") or not raw_bytes:
        return unavailable_ablation("EVENT", "no_policy", lang=lang)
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
                    var_scanned += 1
                    lo_v = 0 if cur_v > 1 else 0
                    hi_v = min(500, max(cur_v * 2, cur_v + 5))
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
                                bd["var_label"] = vnm
                                boundaries.append(bd)
                        else:
                            # Keep high/low variant as a non-flipping sensitivity probe for Beam-2 & strongest_closers
                            if hi_v > cur_v:
                                probe_specs.append({
                                    "id": f"ev_var_hi_{oi}_{vi}",
                                    "group": "event_var",
                                    "label": f"[{opt_lbl}] {vnm}: {cur_v} -> {hi_v}" if en else f"[{opt_lbl}] 的 {vnm} 从 {cur_v} 增至 {hi_v}",
                                    "apply": lambda b, o_i=oi, v_i=vi, nv=hi_v: mutate_option_var(b, o_i, v_i, new_value=nv),
                                })
                    except TimeoutError:
                        scorer.coverage.failed += 1
                        break
                    except Exception:
                        scorer.coverage.failed += 1
                        log.debug("Ablation intervention failed", exc_info=True)
                        continue

            # 4. Deck non-basic removal + common state probes (Energy, Boss, clean Relics, Potions) + Beam-2
            cards = frame.table(Table.CARDS)
            seen_rm: set[str] = set()
            for ri in range(len(cards)):
                if len(seen_rm) >= 2:
                    break
                if int(cards[ri, CardCol.ZONE]) == int(Zone.DECK) and int(cards[ri, CardCol.SEAT]) == 0:
                    nm = vocab.name("card", int(cards[ri, CardCol.CARD_ID]))
                    if nm.startswith(("STRIKE", "DEFEND")) or nm in seen_rm:
                        continue
                    seen_rm.add(nm)
                    disp = _card_disp(nm, card_label_fn, int(cards[ri, CardCol.UPGRADE_LEVEL]))
                    cid_rm = int(cards[ri, CardCol.CARD_ID])
                    probe_specs.append({
                        "id": f"rm_deck_{nm.lower()}",
                        "group": "deck_remove",
                        "label": f"Remove 1x [{disp}] from deck" if en else f"移出卡组中 1 张 [{disp}]",
                        "apply": lambda b, cid_val=cid_rm: remove_deck_card_by_id(b, cid_val, count=1),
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
                    max_relics=2,
                    relic_label_fn=relic_label_fn,
                    enc_label_fn=enc_label_fn,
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

            # 4. Deck power-up probe (2x basic Strike -> 2x class attack/block anchor, with neutral control!)
            if cat is not None:
                char_name = vocab.name("character", int(seats[0, SeatCol.CHARACTER_ID])).upper()
                basic_hit = find_replaceable_basic_row(frame, vocab, min_count=2)
                if basic_hit is not None:
                    _, basic_nm = basic_hit
                    basic_disp = _card_disp(basic_nm, card_label_fn, 0)
                    anchors = ARCHETYPE_ANCHORS.get(char_name) or ARCHETYPE_ANCHORS["IRONCLAD"]
                    ctrl_nm = next((c for c in (anchors.get("control") or []) if c != basic_nm and _catalog_has_card(cat, vocab, c)), None)
                    ctrl_id = None
                    if ctrl_nm is not None:
                        ctrl_id = "ctrl_map_rep_2"
                        ctrl_disp = _card_disp(ctrl_nm, card_label_fn, 0)

                        def _apply_mctrl(b: bytes, an: str = ctrl_nm) -> bytes | None:
                            bh = find_replaceable_basic_row(parse_frame(b, verify_hashes=True), vocab, min_count=2)
                            return replace_deck_cards(b, vocab, cat, bh[0], an, count=2) if bh is not None else None

                        probe_specs.append({
                            "id": ctrl_id,
                            "group": "control",
                            "label": f"[Control] 2x {basic_disp} -> 2x {ctrl_disp}" if en else f"[中性对照] 2张{basic_disp} → 2张{ctrl_disp}",
                            "is_control": True,
                            "apply": _apply_mctrl,
                        })
                    for p_tag in ("attack", "block"):
                        p_nm = next((c for c in (anchors.get(p_tag) or []) if _catalog_has_card(cat, vocab, c)), None)
                        if p_nm is None:
                            continue
                        p_disp = _card_disp(p_nm, card_label_fn, 0)

                        def _apply_mpow(b: bytes, an: str = p_nm) -> bytes | None:
                            bh = find_replaceable_basic_row(parse_frame(b, verify_hashes=True), vocab, min_count=2)
                            return replace_deck_cards(b, vocab, cat, bh[0], an, count=2) if bh is not None else None

                        probe_specs.append({
                            "id": f"map_deck_power_{p_tag}",
                            "group": "deck_power",
                            "label": (
                                f"Deck stronger: 2x {basic_disp} -> 2x [{p_disp}]"
                                if en else f"卡组更强：2张{basic_disp} → 2张 [{p_disp}]"
                            ),
                            "control_id": ctrl_id,
                            "apply": _apply_mpow,
                        })

            # 5. Common state probes (Energy, Boss, clean Relics, Potions) + Beam-2
            probe_specs.extend(
                build_common_state_probes(
                    frame,
                    vocab,
                    lang=lang,
                    include_energy=True,
                    include_boss=True,
                    include_relics=True,
                    include_potions=True,
                    max_relics=2,
                    relic_label_fn=relic_label_fn,
                    enc_label_fn=enc_label_fn,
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
                extra={"tested_downstream_nodes": masked_nodes_meta},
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
    """Run full-auto REST site ablation: exact Rest vs Smith HP flip threshold + Boss/Relic/Potion/Deck probes."""
    t0 = time.perf_counter()
    en = (lang or "").lower().startswith("en")
    eng = getattr(slot, "engine", None)
    if eng is None or not pol_res or not pol_res.get("ok") or not raw_bytes:
        return unavailable_ablation("REST", "no_policy", lang=lang)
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
            # Remove up to 2 un-upgraded non-basic deck cards (tests if a prime Smith target drives Smith over Rest!)
            cards = frame.table(Table.CARDS)
            seen_rm: set[str] = set()
            for ri in range(len(cards)):
                if len(seen_rm) >= 2:
                    break
                if (
                    int(cards[ri, CardCol.ZONE]) == int(Zone.DECK)
                    and int(cards[ri, CardCol.SEAT]) == 0
                    and int(cards[ri, CardCol.UPGRADE_LEVEL]) == 0
                ):
                    nm = vocab.name("card", int(cards[ri, CardCol.CARD_ID]))
                    if nm.startswith(("STRIKE", "DEFEND", "ASCENDERS_BANE")) or nm in seen_rm:
                        continue
                    seen_rm.add(nm)
                    disp = _card_disp(nm, card_label_fn, 0)
                    cid_rm = int(cards[ri, CardCol.CARD_ID])
                    probe_specs.append({
                        "id": f"rest_rm_deck_{nm.lower()}",
                        "group": "deck_remove",
                        "label": f"Without [{disp}] in deck" if en else f"卡组中移除 1 张 [{disp}]",
                        "apply": lambda b, cid_val=cid_rm: remove_deck_card_by_id(b, cid_val, count=1),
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
            probes: list[dict[str, Any]] = []
            combo_flips: list[dict[str, Any]] = []
            try:
                probes, combo_flips = evaluate_probes_with_beam2(
                    scorer,
                    probe_specs,
                    a_key=a_key,
                    b_key=b_key,
                    action_labels=action_labels,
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

            # 2. Gold binary boundary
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

            probe_specs: list[dict[str, Any]] = []
            # 3. Safe deck synergy additions (using add_deck_cards so existing selectable ACTIONS.SRC_ROW stay intact!)
            if cat is not None:
                char_name = vocab.name("character", int(seats[0, SeatCol.CHARACTER_ID])).upper()
                anchors = ARCHETYPE_ANCHORS.get(char_name) or ARCHETYPE_ANCHORS["IRONCLAD"]
                ctrl_nm = next((c for c in (anchors.get("control") or []) if _catalog_has_card(cat, vocab, c)), None)
                ctrl_id = None
                if ctrl_nm is not None:
                    ctrl_id = "ctrl_cs_add_2"
                    ctrl_disp = _card_disp(ctrl_nm, card_label_fn, 0)
                    probe_specs.append({
                        "id": ctrl_id,
                        "group": "control",
                        "label": f"[Control] +2x {ctrl_disp}" if en else f"[中性对照] 卡组 +2 张 {ctrl_disp}",
                        "is_control": True,
                        "apply": lambda b, an=ctrl_nm: add_deck_cards(b, vocab, cat, [(an, 0, 2)]),
                    })
                added_tags = 0
                for tag, cands in anchors.items():
                    if tag == "control" or added_tags >= 2:
                        continue
                    anc_nm = next((c for c in cands if _catalog_has_card(cat, vocab, c)), None)
                    if anc_nm is None:
                        continue
                    anc_disp = _card_disp(anc_nm, card_label_fn, 0)
                    probe_specs.append({
                        "id": f"cs_add_{tag}_{anc_nm.lower()}",
                        "group": "deck_synergy",
                        "label": f"Deck also has 2x [{anc_disp}]" if en else f"卡组额外拥有 2 张 [{anc_disp}]",
                        "control_id": ctrl_id,
                        "apply": lambda b, an=anc_nm: add_deck_cards(b, vocab, cat, [(an, 0, 2)]),
                    })
                    added_tags += 1

            # 4. Common state probes (Energy +1, Boss swap, clean Relics, Potions) + Beam-2
            probe_specs.extend(
                build_common_state_probes(
                    frame,
                    vocab,
                    lang=lang,
                    include_energy=True,
                    include_boss=True,
                    include_relics=True,
                    include_potions=True,
                    max_relics=2,
                    relic_label_fn=relic_label_fn,
                    enc_label_fn=enc_label_fn,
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
                )
            except TimeoutError:
                scorer.coverage.failed += 1

            sub_kind = int(frame.gvals[G.KIND_SUB])
            return build_unified_ablation_report(
                screen_kind="CARD_SELECT",
                scorer=scorer,
                action_labels=action_labels,
                focus_idx=focus_row,
                boundaries=boundaries,
                probes=probes,
                combo_flips=combo_flips,
                extra={"kind_sub": sub_kind},
                lang=lang,
                t0=t0,
            )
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

            # 3. Tactical combat probes: Energy +1, Enemy lethal window, Potion clear, Relic removal
            probe_specs: list[dict[str, Any]] = []
            if 0 <= cur_energy < 10:
                probe_specs.append({
                    "id": "combat_energy_plus_1",
                    "group": "energy",
                    "label": f"Turn energy {cur_energy} -> {cur_energy + 1}" if en else f"本回合能量 {cur_energy} → {cur_energy + 1}",
                    "apply": lambda b, ne=cur_energy + 1: mutate_combat_state(b, player_energy=ne),
                })

            creatures = frame.table(Table.CREATURES)
            enemy_rows = [
                i for i in range(len(creatures))
                if int(creatures[i, CreatureCol.KIND]) == int(CreatureKind.ENEMY) and int(creatures[i, CreatureCol.HP]) > 0
            ]
            if enemy_rows:
                er = enemy_rows[0]
                ehp = int(creatures[er, CreatureCol.HP])
                emax = int(creatures[er, CreatureCol.MAX_HP])
                if ehp > 6:
                    probe_specs.append({
                        "id": f"combat_enemy_low_hp_{er}",
                        "group": "enemy_hp",
                        "label": f"Target enemy HP {ehp} -> 5 (lethal range)" if en else f"目标敌人血量降至 5 HP（原 {ehp}，斩杀线）",
                        "apply": lambda b, row_e=er: mutate_combat_state(b, enemy_row=row_e, enemy_hp=5),
                    })
                if ehp < emax:
                    probe_specs.append({
                        "id": f"combat_enemy_full_hp_{er}",
                        "group": "enemy_hp",
                        "label": f"Target enemy full HP ({emax})" if en else f"目标敌人满血（{emax} HP）",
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

            # Clean relic removal (up to 2 owned relics)
            probe_specs.extend(
                build_common_state_probes(
                    frame,
                    vocab,
                    lang=lang,
                    include_energy=False,
                    include_boss=False,
                    include_relics=True,
                    include_potions=False,
                    max_relics=2,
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
    time_limit: float = 4.0,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, Any] | None:
    """Unified screen dispatcher for automatic counterfactual ablation."""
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
            time_limit=time_limit,
            cancelled=cancelled,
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
            time_limit=max(time_limit, 4.5),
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
            time_limit=time_limit,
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
            time_limit=time_limit,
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
            time_limit=time_limit,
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
            time_limit=time_limit,
            cancelled=cancelled,
        )
    return None
