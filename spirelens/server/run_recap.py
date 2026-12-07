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


@dataclass
class _GameLog:
    character: str = "IRONCLAD"
    active_combat: _ActiveCombat | None = None
    combats: list[dict[str, Any]] = field(default_factory=list)
    divergences: list[dict[str, Any]] = field(default_factory=list)
    bookmarks: list[dict[str, Any]] = field(default_factory=list)
    last_macro: _LastMacro | None = None
    last_frame_snapshot: dict[str, Any] | None = None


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
    ) -> None:
        g = self._get(game_id)
        ch = str(state.get("character") or g.character or "IRONCLAD").upper()
        g.character = ch
        floor = int(state.get("total_floor", state.get("floor", 0)))
        hp = int(state.get("hp", 0))
        max_hp = max(1, int(state.get("max_hp", 80)))
        n_pots = len(state.get("potions") or [])
        is_combat = (screen_kind == "COMBAT") or bool(state.get("in_combat", False))

        # 1. Close pending macro decision if player executed prev_action!
        if g.last_macro is not None and 0 <= prev_action < len(g.last_macro.action_labels):
            lm = g.last_macro
            if prev_action != lm.top_action_idx and lm.top_action_idx >= 0:
                chosen_lbl = lm.action_labels[prev_action]
                chosen_p = float(lm.action_probs.get(prev_action, 0.0))
                prob_gap = max(0.0, lm.top_prob - chosen_p)
                if prob_gap >= 0.15:
                    g.divergences.append({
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
                    })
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
        if policy_out and policy_out.get("mounted") and policy_out.get("ok"):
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

    def build_recap(self, game_id: str, *, lang: str = "zh") -> dict[str, Any]:
        en = (lang or "").lower().startswith("en")
        g = self._games.get(game_id)
        if g is None:
            return {
                "ok": True,
                "game": game_id,
                "combats_logged": 0,
                "divergences_logged": 0,
                "bookmarks_count": 0,
                "top_combat_surprises": [],
                "top_divergences": [],
                "bookmarks": [],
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

        lines: list[str] = []
        if en:
            lines.append(f"# SpireLens Run Recap ({g.character}, game={game_id})")
            lines.append("")
            lines.append(f"- Combats tracked: **{len(g.combats)}** | Out-of-combat divergences: **{len(g.divergences)}** | Controversy bookmarks: **{len(g.bookmarks)}**")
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
                lines.append(
                    f"- **F{d['floor']} {d['screen_kind']}**: Player picked [{d['player_label']}] ({d['player_prob']:.0%}) "
                    f"vs Policy [{d['policy_label']}] ({d['policy_prob']:.0%}, gap {d['prob_gap']*100:.0f}pp){abl_s}"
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
            lines.append(f"- 已追踪战斗：**{len(g.combats)} 场**｜局外人机分歧：**{len(g.divergences)} 处**｜争议书签：**{len(g.bookmarks)} 个**")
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
                lines.append(
                    f"- **第 {d['floor']} 层 {d['screen_kind']}**：玩家选 [{d['player_label']}]（{d['player_prob']:.0%}） "
                    f"vs 策略首选 [{d['policy_label']}]（{d['policy_prob']:.0%}，分差 {d['prob_gap']*100:.0f}pp）{abl_s}"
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
            "markdown": "\n".join(lines),
        }
