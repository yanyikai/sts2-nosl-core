"""Per-run Recap & Controversy Bookmark Tracker for SpireLens (Direction 9).

Tracks in-memory per-game run milestones with near-zero overhead:
  1. Combat prediction vs actual HP-loss tracking (Top-3 closest calls / biggest surprises).
  2. Out-of-combat player vs policy decision divergences (Top-3 highest-gap disagreements).
  3. Explicit player controversy bookmarks (exportable to JSON for research/controversy_lab.py).
  4. Structured JSON + player-readable Markdown run recap (`op="run_recap"`).
"""
from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class _ActiveCombat:
    floor: int
    encounter_id: str
    encounter_label: str
    start_hp: int
    max_hp: int
    start_potions: int
    pred_net_loss: float | None
    pred_death: float | None


@dataclass
class _LastMacro:
    floor: int
    screen_kind: str
    action_labels: list[str]
    top_action_idx: int
    top_label: str
    top_prob: float
    action_probs: dict[int, float]
    ablation_summary: str
    raw_bytes: bytes
    action_potentials: dict[int, dict[str, float]] = field(default_factory=dict)


@dataclass
class _GameLog:
    character: str = "IRONCLAD"
    active_combat: _ActiveCombat | None = None
    combats: list[dict[str, Any]] = field(default_factory=list)
    divergences: list[dict[str, Any]] = field(default_factory=list)
    bookmarks: list[dict[str, Any]] = field(default_factory=list)
    last_macro: _LastMacro | None = None
    last_frame_snapshot: dict[str, Any] | None = None
    slot3_observed_floors: set[int] = field(default_factory=set)
    sae_floor_records: dict[int, dict[str, dict[str, Any]]] = field(default_factory=dict)


def _format_consecutive_floor_spans(floors_sorted: list[int], *, en: bool) -> list[str]:
    """Group strictly consecutive integer floors (zero interpolation across unobserved gaps)."""
    if not floors_sorted:
        return []
    spans: list[tuple[int, int]] = []
    s0 = floors_sorted[0]
    prev = s0
    for f in floors_sorted[1:]:
        if f == prev + 1:
            prev = f
        else:
            spans.append((s0, prev))
            s0 = prev = f
    spans.append((s0, prev))
    out: list[str] = []
    for a, b in spans:
        if a == b:
            out.append(f"F{a}" if en else f"第 {a} 层")
        else:
            out.append(f"F{a}–F{b}" if en else f"第 {a}–{b} 层")
    return out


class RunRecapTracker:
    """Thread-safe (caller-locked under SpireLensRuntime.lock) run recap & bookmark store."""

    def __init__(self, max_games: int = 8) -> None:
        self._max_games = max(1, int(max_games))
        self._games: dict[str, _GameLog] = {}

    def _get(self, game_id: str) -> _GameLog:
        g = self._games.get(game_id)
        if g is None:
            if len(self._games) >= self._max_games:
                oldest = next(iter(self._games))
                self._games.pop(oldest, None)
            g = _GameLog()
            self._games[game_id] = g
        return g

    def reset_game(self, game_id: str) -> None:
        self._games.pop(game_id, None)

    def observe_frame(
        self,
        *,
        game_id: str,
        screen_kind: str,
        state: dict[str, Any],
        raw_bytes: bytes,
        action_labels: list[str],
        prev_action: int,
        policy_out: dict[str, Any] | None,
        combat_out: dict[str, Any] | None,
        ablation_out: dict[str, Any] | None,
        radar_summary: dict[str, Any] | None = None,
        whitebox_out: dict[str, Any] | None = None,
    ) -> None:
        g = self._get(game_id)
        ch = str(state.get("character") or g.character or "IRONCLAD").upper()
        g.character = ch
        raw_tf = state.get("total_floor")
        if raw_tf is not None and int(raw_tf) > 0:
            floor = int(raw_tf)
        elif state.get("floor") is not None:
            floor = int(state.get("floor", 0))
        elif int(state.get("act_floor", 0)) > 0:
            floor = max(0, int(state.get("act_index", 0))) * 17 + int(state.get("act_floor", 0))
        else:
            floor = 0
        hp = int(state.get("hp", 0))
        max_hp = max(1, int(state.get("max_hp", 80)))
        n_pots = len(state.get("potions") or [])
        is_combat = (screen_kind == "COMBAT") or bool(state.get("in_combat", False))

        # 0. Record Slot-3 TopK SAE residual-stream state indicators across floors 1..50+ (T17)
        wb_active = bool(isinstance(whitebox_out, dict) and whitebox_out.get("active"))
        wb_sae = whitebox_out.get("sae_indicators") if (wb_active and isinstance(whitebox_out, dict)) else None
        active_sae_list: list[dict[str, Any]] = []
        if isinstance(wb_sae, dict) and wb_sae.get("available"):
            if len(g.slot3_observed_floors) < 128 or floor in g.slot3_observed_floors:
                g.slot3_observed_floors.add(floor)
            raw_inds = wb_sae.get("active_indicators") or ()
            if raw_inds:
                f_bucket = g.sae_floor_records.get(floor)
                if f_bucket is None:
                    if len(g.sae_floor_records) >= 128:
                        g.sae_floor_records.pop(min(g.sae_floor_records.keys()), None)
                    f_bucket = {}
                    g.sae_floor_records[floor] = f_bucket
                for ind in raw_inds:
                    if not isinstance(ind, dict):
                        continue
                    cid = str(ind.get("concept_id", "")).strip()
                    if not cid:
                        continue
                    act_v = float(ind.get("activation", 0.0))
                    conf_v = float(ind.get("confidence_ratio", 0.0))
                    active_sae_list.append(dict(ind))
                    rec = f_bucket.get(cid)
                    if rec is None:
                        raw_lats_ind = ind.get("latent_indices")
                        lat_list_ind = (
                            [int(x) for x in raw_lats_ind if int(x) >= 0]
                            if isinstance(raw_lats_ind, (list, tuple)) and len(raw_lats_ind) > 0
                            else [int(ind.get("latent_idx", -1))]
                        )
                        f_bucket[cid] = {
                            "concept_id": cid,
                            "name_zh": str(ind.get("name_zh") or ind.get("label") or cid),
                            "name_en": str(ind.get("name_en") or ind.get("label") or cid),
                            "target_source": str(ind.get("target_source", "external_game_state")),
                            "strip_badge_candidate": bool(ind.get("strip_badge_candidate", False)),
                            "latent_idx": int(ind.get("latent_idx", -1)),
                            "latent_indices": lat_list_ind,
                            "metric_kind": str(ind.get("metric_kind", "f1")),
                            "peak_activation": round(act_v, 5),
                            "threshold": round(float(ind.get("threshold", 0.0)), 5),
                            "peak_confidence_ratio": round(conf_v, 3),
                            "wb_val_f1": round(float(ind.get("wb_val_f1", 0.0)), 4),
                            "wb_val_r2": round(float(ind.get("wb_val_r2", 0.0)), 4),
                            "wb_val_auroc": round(float(ind.get("wb_val_auroc", 0.0)), 4),
                            "screens": [str(screen_kind)],
                            "fire_frames": 1,
                        }
                    else:
                        if act_v > float(rec["peak_activation"]):
                            rec["peak_activation"] = round(act_v, 5)
                        if conf_v > float(rec["peak_confidence_ratio"]):
                            rec["peak_confidence_ratio"] = round(conf_v, 3)
                        if str(screen_kind) not in rec["screens"] and len(rec["screens"]) < 8:
                            rec["screens"].append(str(screen_kind))
                        rec["fire_frames"] = int(rec["fire_frames"]) + 1

        # 1. Close pending macro decision if player executed prev_action!
        if g.last_macro is not None and 0 <= prev_action < len(g.last_macro.action_labels):
            lm = g.last_macro
            if prev_action != lm.top_action_idx and lm.top_action_idx >= 0:
                chosen_lbl = lm.action_labels[prev_action]
                chosen_p = float(lm.action_probs.get(prev_action, 0.0))
                prob_gap = max(0.0, lm.top_prob - chosen_p)
                if prob_gap >= 0.15:
                    div_rec: dict[str, Any] = {
                        "floor": lm.floor,
                        "screen_kind": lm.screen_kind,
                        "player_action_idx": int(prev_action),
                        "player_label": chosen_lbl,
                        "player_prob": round(chosen_p, 4),
                        "policy_action_idx": lm.top_action_idx,
                        "policy_label": lm.top_label,
                        "policy_prob": round(lm.top_prob, 4),
                        "prob_gap": round(prob_gap, 4),
                        "ablation_summary": lm.ablation_summary,
                    }
                    p_pol = lm.action_potentials.get(lm.top_action_idx)
                    p_ply = lm.action_potentials.get(int(prev_action))
                    if p_pol is not None and p_ply is not None:
                        div_rec["whitebox_ledger"] = {
                            "delta_logit": round(p_pol["logit"] - p_ply["logit"], 4),
                            "synergy_mech": round(p_pol["synergy_mech"] - p_ply["synergy_mech"], 4),
                            "short_term_risk": round(p_pol["short_term_risk"] - p_ply["short_term_risk"], 4),
                            "long_term_boss": round(p_pol["long_term_boss"] - p_ply["long_term_boss"], 4),
                            "residual": round(p_pol["residual"] - p_ply["residual"], 4),
                        }
                    g.divergences.append(div_rec)
                    if len(g.divergences) > 64:
                        g.divergences = g.divergences[-64:]
            g.last_macro = None

        # 2. Combat start / end HP-loss surprise tracking
        if is_combat:
            if g.active_combat is None:
                enc_id = str((combat_out or {}).get("encounter_id") or state.get("encounter_id") or "COMBAT")
                enc_lbl = str((combat_out or {}).get("encounter_name") or (combat_out or {}).get("title") or enc_id)
                pred_loss = (combat_out or {}).get("net_loss")
                pred_death = (combat_out or {}).get("death")
                g.active_combat = _ActiveCombat(
                    floor=floor,
                    encounter_id=enc_id,
                    encounter_label=enc_lbl,
                    start_hp=hp,
                    max_hp=max_hp,
                    start_potions=n_pots,
                    pred_net_loss=float(pred_loss) if pred_loss is not None else None,
                    pred_death=float(pred_death) if pred_death is not None else None,
                )
        elif g.active_combat is not None:
            ac = g.active_combat
            if floor >= ac.floor:
                actual_loss = ac.start_hp - hp
                pots_used = max(0, ac.start_potions - n_pots)
                surprise = (actual_loss - ac.pred_net_loss) if ac.pred_net_loss is not None else None
                g.combats.append({
                    "floor": ac.floor,
                    "encounter_id": ac.encounter_id,
                    "encounter_label": ac.encounter_label,
                    "start_hp": ac.start_hp,
                    "end_hp": hp,
                    "max_hp": ac.max_hp,
                    "actual_net_loss": int(actual_loss),
                    "pred_net_loss": round(ac.pred_net_loss, 1) if ac.pred_net_loss is not None else None,
                    "surprise_hp": round(surprise, 1) if surprise is not None else None,
                    "pred_death": round(ac.pred_death, 4) if ac.pred_death is not None else None,
                    "potions_used": int(pots_used),
                    "close_call": bool(hp <= max(10, int(0.20 * ac.max_hp))),
                })
                if len(g.combats) > 64:
                    g.combats = g.combats[-64:]
            g.active_combat = None

        # 3. Record latest macro frame for divergence tracking on the next decision
        pol_top = -1
        pol_lbl = ""
        pol_prob = 0.0
        probs_map: dict[int, float] = {}
        if (
            policy_out
            and policy_out.get("mounted")
            and policy_out.get("ok", True)
            and not bool((policy_out.get("audit") or {}).get("external_conflict", False))
        ):
            pol_top = int(policy_out.get("top_action_idx", -1))
            for cand in policy_out.get("candidates") or []:
                ai = int(cand.get("action_idx", -1))
                p = float(cand.get("prob", 0.0))
                if ai >= 0:
                    probs_map[ai] = p
                    if ai == pol_top:
                        pol_prob = p
                        pol_lbl = str(cand.get("label") or (action_labels[ai] if ai < len(action_labels) else f"#{ai}"))
        abl_sum = str((ablation_out or {}).get("summary") or "") if isinstance(ablation_out, dict) else ""

        wb_dl = whitebox_out.get("decision_ledger") if (wb_active and isinstance(whitebox_out, dict)) else None
        wb_ledger_obj = wb_dl.get("ledger") if isinstance(wb_dl, dict) else None
        potentials_map: dict[int, dict[str, float]] = {}
        wb_pair_snap: dict[str, Any] | None = None
        if isinstance(wb_ledger_obj, dict) and wb_ledger_obj.get("available"):
            if isinstance(wb_ledger_obj.get("pair"), dict):
                wb_pair_snap = dict(wb_ledger_obj["pair"])
            for p_row in wb_ledger_obj.get("action_potentials") or ():
                if isinstance(p_row, dict) and "action_idx" in p_row:
                    potentials_map[int(p_row["action_idx"])] = {
                        "logit": float(p_row.get("logit", 0.0)),
                        "synergy_mech": float(p_row.get("synergy_mech", 0.0)),
                        "short_term_risk": float(p_row.get("short_term_risk", 0.0)),
                        "long_term_boss": float(p_row.get("long_term_boss", 0.0)),
                        "residual": float(p_row.get("residual", 0.0)),
                    }

        if not is_combat and pol_top >= 0 and len(action_labels) >= 2:
            g.last_macro = _LastMacro(
                floor=floor,
                screen_kind=screen_kind,
                action_labels=list(action_labels),
                top_action_idx=pol_top,
                top_label=pol_lbl,
                top_prob=pol_prob,
                action_probs=probs_map,
                ablation_summary=abl_sum,
                raw_bytes=bytes(raw_bytes),
                action_potentials=potentials_map,
            )

        # 4. Always keep latest snapshot for instant 1-click controversy bookmarking
        g.last_frame_snapshot = {
            "ts": round(time.time(), 2),
            "game": game_id,
            "character": ch,
            "floor": floor,
            "hp": hp,
            "max_hp": max_hp,
            "gold": int(state.get("gold", 0)),
            "screen_kind": screen_kind,
            "action_labels": list(action_labels),
            "policy_top_idx": pol_top,
            "policy_top_label": pol_lbl,
            "policy_top_prob": round(pol_prob, 4),
            "ablation_summary": abl_sum,
            "radar_summary": radar_summary,
            "whitebox_active": wb_active,
            "whitebox_sae_indicators": active_sae_list,
            "whitebox_ledger_pair": wb_pair_snap,
            "frame_b64": base64.b64encode(raw_bytes).decode("ascii") if raw_bytes else "",
        }

    def update_last_ablation(self, game_id: str, ablation_out: dict[str, Any] | None) -> None:
        g = self._games.get(game_id)
        if g is None or not isinstance(ablation_out, dict):
            return
        s = str(ablation_out.get("summary") or "")
        if g.last_macro is not None and s:
            g.last_macro.ablation_summary = s
        if g.last_frame_snapshot is not None and s:
            g.last_frame_snapshot["ablation_summary"] = s
            g.last_frame_snapshot["ablation"] = ablation_out

    def add_bookmark(
        self,
        game_id: str,
        *,
        note: str = "",
        export_path: Path | None = None,
    ) -> dict[str, Any]:
        g = self._games.get(game_id)
        if g is None or g.last_frame_snapshot is None:
            return {"ok": False, "error": "no_active_frame_to_bookmark"}
        snap = dict(g.last_frame_snapshot)
        snap["note"] = str(note or "")
        snap["bookmark_id"] = len(g.bookmarks) + 1
        g.bookmarks.append(snap)
        if len(g.bookmarks) > 32:
            g.bookmarks = g.bookmarks[-32:]
        saved_to = ""
        if export_path is not None:
            export_path.parent.mkdir(parents=True, exist_ok=True)
            export_path.write_text(json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")
            saved_to = str(export_path)
        return {
            "ok": True,
            "bookmark_id": snap["bookmark_id"],
            "floor": snap["floor"],
            "screen_kind": snap["screen_kind"],
            "policy_top_label": snap["policy_top_label"],
            "note": snap["note"],
            "saved_path": saved_to,
            "total_bookmarks": len(g.bookmarks),
        }

    def _build_sae_timeline(self, g: _GameLog, *, en: bool) -> dict[str, Any]:
        obs_sorted = sorted(g.slot3_observed_floors)
        fired_floors_sorted = sorted(f for f, b in g.sae_floor_records.items() if b)

        by_concept_floors: dict[str, list[tuple[int, dict[str, Any]]]] = {}
        floors_out: list[dict[str, Any]] = []
        for fl in fired_floors_sorted:
            bucket = g.sae_floor_records[fl]
            ordered_recs = sorted(
                bucket.values(),
                key=lambda r: (
                    0 if r["target_source"] == "internal_model_belief" else 1,
                    -float(r["peak_confidence_ratio"]),
                    -float(r["wb_val_f1"]),
                    str(r["concept_id"]),
                ),
            )
            fl_inds: list[dict[str, Any]] = []
            for rec in ordered_recs:
                cid = str(rec["concept_id"])
                by_concept_floors.setdefault(cid, []).append((fl, rec))
                tsrc_r = str(rec.get("target_source", "external_game_state"))
                if tsrc_r == "internal_model_belief":
                    src_lbl = "Internal Belief" if en else "内部信念"
                elif tsrc_r == "archetype_subspace":
                    src_lbl = "Archetype" if en else "构筑流派"
                else:
                    src_lbl = "State Latent" if en else "局面表征"
                fl_inds.append(
                    {
                        "concept_id": cid,
                        "label": rec["name_en"] if en else rec["name_zh"],
                        "name_zh": rec["name_zh"],
                        "name_en": rec["name_en"],
                        "target_source": tsrc_r,
                        "source_label": src_lbl,
                        "strip_badge_candidate": bool(rec["strip_badge_candidate"]),
                        "latent_idx": int(rec["latent_idx"]),
                        "latent_indices": list(rec.get("latent_indices") or [int(rec["latent_idx"])]),
                        "metric_kind": str(rec.get("metric_kind", "f1")),
                        "peak_activation": float(rec["peak_activation"]),
                        "threshold": float(rec["threshold"]),
                        "peak_confidence_ratio": float(rec["peak_confidence_ratio"]),
                        "wb_val_f1": float(rec["wb_val_f1"]),
                        "wb_val_r2": float(rec.get("wb_val_r2", 0.0)),
                        "wb_val_auroc": float(rec.get("wb_val_auroc", 0.0)),
                        "screens": list(rec["screens"]),
                        "fire_frames": int(rec["fire_frames"]),
                    }
                )
            floors_out.append({"floor": int(fl), "indicators": fl_inds})

        concept_spans: list[dict[str, Any]] = []
        for cid, pairs in by_concept_floors.items():
            c_floors = [p[0] for p in pairs]
            meta0 = pairs[0][1]
            peak_fl, peak_rec = max(pairs, key=lambda p: (float(p[1]["peak_confidence_ratio"]), -p[0]))
            tsrc0 = str(meta0.get("target_source", "external_game_state"))
            if tsrc0 == "internal_model_belief":
                src_lbl = "Internal Belief" if en else "内部信念"
            elif tsrc0 == "archetype_subspace":
                src_lbl = "Archetype" if en else "构筑流派"
            else:
                src_lbl = "State Latent" if en else "局面表征"
            concept_spans.append(
                {
                    "concept_id": cid,
                    "label": meta0["name_en"] if en else meta0["name_zh"],
                    "name_zh": meta0["name_zh"],
                    "name_en": meta0["name_en"],
                    "target_source": tsrc0,
                    "source_label": src_lbl,
                    "strip_badge_candidate": bool(meta0["strip_badge_candidate"]),
                    "latent_idx": int(meta0["latent_idx"]),
                    "latent_indices": list(meta0.get("latent_indices") or [int(meta0["latent_idx"])]),
                    "metric_kind": str(meta0.get("metric_kind", "f1")),
                    "wb_val_f1": float(meta0["wb_val_f1"]),
                    "wb_val_r2": float(meta0.get("wb_val_r2", 0.0)),
                    "wb_val_auroc": float(meta0.get("wb_val_auroc", 0.0)),
                    "first_floor": int(c_floors[0]),
                    "last_floor": int(c_floors[-1]),
                    "total_floors_fired": len(c_floors),
                    "fired_floors": c_floors,
                    "spans": _format_consecutive_floor_spans(c_floors, en=en),
                    "peak_floor": int(peak_fl),
                    "peak_confidence_ratio": float(peak_rec["peak_confidence_ratio"]),
                }
            )
        concept_spans.sort(
            key=lambda c: (
                0 if c["target_source"] in ("internal_model_belief", "archetype_subspace") else 1,
                c["first_floor"],
                -float(c["peak_confidence_ratio"]),
                str(c["concept_id"]),
            )
        )

        return {
            "slot3_monitored": bool(len(obs_sorted) > 0),
            "observed_floors_count": len(obs_sorted),
            "min_observed_floor": int(obs_sorted[0]) if obs_sorted else 0,
            "max_observed_floor": int(obs_sorted[-1]) if obs_sorted else 0,
            "fired_floors_count": len(floors_out),
            "concept_spans": concept_spans,
            "floors": floors_out,
        }

    def build_recap(self, game_id: str, *, lang: str = "zh") -> dict[str, Any]:
        en = (lang or "").lower().startswith("en")
        g = self._games.get(game_id)
        if g is None:
            empty_tl = {
                "slot3_monitored": False,
                "observed_floors_count": 0,
                "min_observed_floor": 0,
                "max_observed_floor": 0,
                "fired_floors_count": 0,
                "concept_spans": [],
                "floors": [],
            }
            return {
                "ok": True,
                "game": game_id,
                "combats_logged": 0,
                "divergences_logged": 0,
                "bookmarks_count": 0,
                "top_combat_surprises": [],
                "top_divergences": [],
                "bookmarks": [],
                "sae_timeline": empty_tl,
                "markdown": "# Run Recap\n\nNo frames recorded yet." if en else "# 本局复盘摘要\n\n暂无已记录的决策帧。",
            }

        # Rank Top-3 combat surprises / closest calls
        def _combat_rank(c: dict[str, Any]) -> tuple[int, float, float]:
            closeness = 1 if c.get("close_call") else 0
            surp = abs(float(c["surprise_hp"])) if c.get("surprise_hp") is not None else 0.0
            loss = float(c.get("actual_net_loss", 0))
            return (closeness, surp, loss)

        top_combats = sorted(g.combats, key=_combat_rank, reverse=True)[:3]
        top_divs = sorted(g.divergences, key=lambda d: float(d.get("prob_gap", 0.0)), reverse=True)[:3]
        bm_brief = [
            {k: v for k, v in bm.items() if k != "frame_b64"}
            for bm in g.bookmarks
        ]
        sae_tl = self._build_sae_timeline(g, en=en)

        lines: list[str] = []
        if en:
            lines.append(f"# SpireLens Run Recap ({g.character}, game={game_id})")
            lines.append("")
            lines.append(
                f"- Combats tracked: **{len(g.combats)}** | Out-of-combat divergences: **{len(g.divergences)}** "
                f"| Controversy bookmarks: **{len(g.bookmarks)}** | Slot-3 SAE floors lit: **{sae_tl['fired_floors_count']}/{sae_tl['observed_floors_count']}**"
            )
            lines.append("")
            lines.append("## Floor 1–50 AI Internal State Timeline (Slot 3 SAE)")
            if not sae_tl["slot3_monitored"]:
                lines.append("- Slot 3 white-box indicators were inactive during this run (unmounted or Pure-Coach Mode).")
            elif not sae_tl["concept_spans"]:
                lines.append(
                    f"- Monitored **F{sae_tl['min_observed_floor']}–F{sae_tl['max_observed_floor']}** "
                    f"({sae_tl['observed_floors_count']} floor(s)): no `wb_val F1>=0.80` SAE threshold crossed yet (normal progression)."
                )
            else:
                lines.append(
                    f"- Monitored **F{sae_tl['min_observed_floor']}–F{sae_tl['max_observed_floor']}** "
                    f"({sae_tl['observed_floors_count']} sampled floor(s), **{sae_tl['fired_floors_count']}** active floor(s)):"
                )
                for cs in sae_tl["concept_spans"]:
                    span_txt = ", ".join(cs["spans"])
                    lats_cs = cs.get("latent_indices") or [cs["latent_idx"]]
                    lat_txt_en = (
                        f"latents `[{' ,'.join('#' + str(x) for x in lats_cs).replace(' ,', ',')}]`"
                        if len(lats_cs) > 1
                        else f"latent `#{lats_cs[0]}`"
                    )
                    mk_cs = str(cs.get("metric_kind", "f1"))
                    r2_cs = float(cs.get("wb_val_r2", 0.0))
                    auc_cs = float(cs.get("wb_val_auroc", 0.0))
                    gate_txt_en = (
                        f"wb_val R²={r2_cs:.2f}"
                        if (mk_cs != "f1" and r2_cs >= 0.70)
                        else (f"wb_val AUC={auc_cs:.2f}" if (mk_cs != "f1" and auc_cs >= 0.90) else f"wb_val F1={cs['wb_val_f1']:.2f}")
                    )
                    lines.append(
                        f"- **◈ {cs['label']}** ({cs['source_label']}, {lat_txt_en}, `{gate_txt_en}`): "
                        f"**{span_txt}** ({cs['total_floors_fired']} floor(s), peak F{cs['peak_floor']} `{cs['peak_confidence_ratio']:.2f}x` threshold)"
                    )
                trace_tokens = [
                    f"F{fl_row['floor']}("
                    + "+".join(f"{it['label']} {it['peak_confidence_ratio']:.2f}x" for it in fl_row["indicators"])
                    + ")"
                    for fl_row in sae_tl["floors"][:24]
                ]
                if len(sae_tl["floors"]) > 24:
                    trace_tokens.append(f"... (+{len(sae_tl['floors']) - 24} floors)")
                lines.append("- Chronological trace: " + " -> ".join(trace_tokens))
            lines.append("")
            lines.append("## Top-3 Closest Calls / Radar Surprises")
            if not top_combats:
                lines.append("- None recorded yet.")
            for c in top_combats:
                pred_s = f"pred {c['pred_net_loss']:+.1f}" if c["pred_net_loss"] is not None else "pred N/A"
                surp_s = f", diff {c['surprise_hp']:+.1f}" if c["surprise_hp"] is not None else ""
                lines.append(
                    f"- **F{c['floor']} {c['encounter_label']}**: HP {c['start_hp']} -> {c['end_hp']} "
                    f"(actual net loss {c['actual_net_loss']:+d}, {pred_s}{surp_s}, potions used {c['potions_used']})"
                )
            lines.append("")
            lines.append("## Top-3 Player vs Policy Divergences")
            if not top_divs:
                lines.append("- None recorded yet.")
            for d in top_divs:
                abl_s = f" | Ablation: {d['ablation_summary']}" if d.get("ablation_summary") else ""
                wbl = d.get("whitebox_ledger")
                wb_s = (
                    f" | White-box (AI-Player Δ{wbl['delta_logit']:+.2f}): "
                    f"Syn {wbl['synergy_mech']:+.2f} / Risk {wbl['short_term_risk']:+.2f} / "
                    f"Boss {wbl['long_term_boss']:+.2f} / Res {wbl['residual']:+.2f}"
                    if isinstance(wbl, dict)
                    else ""
                )
                lines.append(
                    f"- **F{d['floor']} {d['screen_kind']}**: Player picked [{d['player_label']}] ({d['player_prob']:.0%}) "
                    f"vs Policy [{d['policy_label']}] ({d['policy_prob']:.0%}, gap {d['prob_gap']*100:.0f}pp){abl_s}{wb_s}"
                )
            lines.append("")
            lines.append("## Controversy Bookmarks")
            if not bm_brief:
                lines.append("- None bookmarked.")
            for b in bm_brief:
                lines.append(f"- **#{b['bookmark_id']} F{b['floor']} {b['screen_kind']}** (Policy: {b['policy_top_label']}) {b.get('note', '')}")
        else:
            lines.append(f"# SpireLens 整局复盘摘要（{g.character}，game={game_id}）")
            lines.append("")
            lines.append(
                f"- 已追踪战斗：**{len(g.combats)} 场**｜局外人机分歧：**{len(g.divergences)} 处**｜争议书签：**{len(g.bookmarks)} 个**"
                f"｜Slot-3 指示灯点亮：**{sae_tl['fired_floors_count']}/{sae_tl['observed_floors_count']} 层**"
            )
            lines.append("")
            lines.append("## 1–50 层 AI 内部状态指示灯时间轴（Slot 3 SAE）")
            if not sae_tl["slot3_monitored"]:
                lines.append("- 本局未挂载匹配的 Slot 3 白盒增强槽（或处于纯教练模式）。")
            elif not sae_tl["concept_spans"]:
                lines.append(
                    f"- 已监测 **第 {sae_tl['min_observed_floor']}–{sae_tl['max_observed_floor']} 层**（共 {sae_tl['observed_floors_count']} 层）："
                    f"暂未触发 `wb_val F1≥0.80` 超阈值指示灯（常规发育巡航态）。"
                )
            else:
                lines.append(
                    f"- 监测范围：**第 {sae_tl['min_observed_floor']}–{sae_tl['max_observed_floor']} 层**"
                    f"（共采样 {sae_tl['observed_floors_count']} 层，点亮 **{sae_tl['fired_floors_count']}** 层）："
                )
                for cs in sae_tl["concept_spans"]:
                    span_txt = "、".join(cs["spans"])
                    lats_cs = cs.get("latent_indices") or [cs["latent_idx"]]
                    lat_txt_zh = (
                        f"潜变量组 `[{','.join('#' + str(x) for x in lats_cs)}]`"
                        if len(lats_cs) > 1
                        else f"潜变量 `#{lats_cs[0]}`"
                    )
                    mk_cs = str(cs.get("metric_kind", "f1"))
                    r2_cs = float(cs.get("wb_val_r2", 0.0))
                    auc_cs = float(cs.get("wb_val_auroc", 0.0))
                    gate_txt_zh = (
                        f"wb_val R²={r2_cs:.2f}"
                        if (mk_cs != "f1" and r2_cs >= 0.70)
                        else (f"wb_val AUC={auc_cs:.2f}" if (mk_cs != "f1" and auc_cs >= 0.90) else f"wb_val F1={cs['wb_val_f1']:.2f}")
                    )
                    lines.append(
                        f"- **◈ {cs['label']}**（{cs['source_label']}，{lat_txt_zh}，`{gate_txt_zh}`）："
                        f"**{span_txt}**（共 {cs['total_floors_fired']} 层，峰值第 {cs['peak_floor']} 层 `{cs['peak_confidence_ratio']:.2f}×` 阈值）"
                    )
                trace_tokens = [
                    f"F{fl_row['floor']}["
                    + "+".join(f"{it['label']} {it['peak_confidence_ratio']:.2f}×" for it in fl_row["indicators"])
                    + "]"
                    for fl_row in sae_tl["floors"][:24]
                ]
                if len(sae_tl["floors"]) > 24:
                    trace_tokens.append(f"...（另 {len(sae_tl['floors']) - 24} 层）")
                lines.append("- 逐层脑电图轨迹：" + " → ".join(trace_tokens))
            lines.append("")
            lines.append("## Top-3 惊险战斗 / 雷达偏差复盘")
            if not top_combats:
                lines.append("- 暂未记录完整战斗起止血量。")
            for c in top_combats:
                pred_s = f"预计净掉血 {c['pred_net_loss']:+.1f}" if c["pred_net_loss"] is not None else "预计掉血 N/A"
                surp_s = f"，偏差 {c['surprise_hp']:+.1f}" if c["surprise_hp"] is not None else ""
                tag = "【残血惊险】" if c.get("close_call") else ""
                lines.append(
                    f"- **第 {c['floor']} 层 {c['encounter_label']}** {tag}：血量 {c['start_hp']} → {c['end_hp']} "
                    f"（实际净掉血 {c['actual_net_loss']:+d}，{pred_s}{surp_s}，交药 {c['potions_used']} 瓶）"
                )
            lines.append("")
            lines.append("## Top-3 局外人机分歧点")
            if not top_divs:
                lines.append("- 暂未记录高分差人机分歧。")
            for d in top_divs:
                abl_s = f"｜消融：{d['ablation_summary']}" if d.get("ablation_summary") else ""
                wbl = d.get("whitebox_ledger")
                wb_s = (
                    f"｜白盒账单(AI−玩家 Δ{wbl['delta_logit']:+.2f})："
                    f"配合 {wbl['synergy_mech']:+.2f} / 短期 {wbl['short_term_risk']:+.2f} / "
                    f"Boss {wbl['long_term_boss']:+.2f} / 残差 {wbl['residual']:+.2f}"
                    if isinstance(wbl, dict)
                    else ""
                )
                lines.append(
                    f"- **第 {d['floor']} 层 {d['screen_kind']}**：玩家选 [{d['player_label']}]（{d['player_prob']:.0%}） "
                    f"vs 策略首选 [{d['policy_label']}]（{d['policy_prob']:.0%}，分差 {d['prob_gap']*100:.0f}pp）{abl_s}{wb_s}"
                )
            lines.append("")
            lines.append("## 争议书签")
            if not bm_brief:
                lines.append("- 暂无手动收藏的争议局面。")
            for b in bm_brief:
                lines.append(f"- **#{b['bookmark_id']} 第 {b['floor']} 层 {b['screen_kind']}**（策略首选：{b['policy_top_label']}）{b.get('note', '')}")

        return {
            "ok": True,
            "game": game_id,
            "character": g.character,
            "combats_logged": len(g.combats),
            "divergences_logged": len(g.divergences),
            "bookmarks_count": len(g.bookmarks),
            "top_combat_surprises": top_combats,
            "top_divergences": top_divs,
            "bookmarks": bm_brief,
            "sae_timeline": sae_tl,
            "markdown": "\n".join(lines),
        }
