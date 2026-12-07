#!/usr/bin/env python3
"""Standalone, zero-dependency seed-panel & Dread evaluation result loader.

Can be executed from any working directory (e.g. /tmp) without repository imports.
Used directly by eval_v22_dread_cpu.py as its single seed-loading entry point, and
can independently recompute all summary and paired comparison metrics from any
*_pairs.jsonl output.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def load_seed_panel(
    path: str | Path,
    *,
    offset: int = 0,
    limit: int = 0,
) -> tuple[list[str], dict[str, Any]]:
    """Load seeds from a .txt (one seed per line) or SpireNet .json panel file."""
    p = Path(path).resolve()
    raw_bytes = p.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("utf-8")

    panel_name = p.name
    if p.suffix.lower() == ".json":
        obj = json.loads(text)
        seeds_all = [str(s).strip() for s in obj["seeds"] if str(s).strip()]
        panel_name = str(obj.get("name", p.name))
    else:
        seeds_all = [
            line.strip()
            for line in text.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]

    start = max(0, int(offset))
    end = start + int(limit) if limit and limit > 0 else len(seeds_all)
    selected = seeds_all[start:end]
    slice_sha = hashlib.sha256("\n".join(selected).encode("utf-8")).hexdigest()
    meta = {
        "source_path": str(p),
        "panel_name": panel_name,
        "source_sha256": file_sha,
        "total_in_file": len(seeds_all),
        "slice_offset": start,
        "slice_end": min(end, len(seeds_all)),
        "selected_count": len(selected),
        "unique_selected": len(set(selected)),
        "selected_sha256": slice_sha,
    }
    return selected, meta


def wilson_ci(wins: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = wins / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    rad = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return [round(max(0.0, ctr - rad), 4), round(min(1.0, ctr + rad), 4)]


def paired_diff_ci(only_new: int, only_base: int, n: int) -> dict[str, Any]:
    if n <= 0:
        return {"diff_pp": 0.0, "se_pp": 0.0, "ci95_pp": [0.0, 0.0], "mcnemar_p": 1.0}
    diff = (only_new - only_base) / n
    var = max(0.0, ((only_new + only_base) / n - diff * diff) / n)
    se = math.sqrt(var)
    k = only_new + only_base
    if k > 0:
        m = min(only_new, only_base)
        p_val = min(1.0, 2.0 * sum(math.comb(k, i) for i in range(m + 1)) / (2**k))
    else:
        p_val = 1.0
    return {
        "diff_pp": round(diff * 100.0, 2),
        "se_pp": round(se * 100.0, 2),
        "ci95_pp": [
            round((diff - 1.959964 * se) * 100.0, 2),
            round((diff + 1.959964 * se) * 100.0, 2),
        ],
        "mcnemar_p": round(p_val, 6),
    }


def _mean(xs: list[float | int]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _median(xs: list[float | int]) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    m = len(s) // 2
    return float(s[m]) if len(s) % 2 == 1 else 0.5 * (s[m - 1] + s[m])


def load_pairs_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize_pairs(
    rows: list[dict[str, Any]],
    *,
    label: str = "",
    role: str = "",
    mode: str = "",
    wall_s: float = 0.0,
    baseline_pairs: list[str] | None = None,
    panel_meta: dict[str, Any] | None = None,
    weight_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    n = len(rows)
    wins = sum(1 for r in rows if r.get("won"))
    aborts = sum(1 for r in rows if r.get("aborted"))
    losses = n - wins - aborts
    tot_decs = sum(int(r.get("decs", 0)) for r in rows)

    game_modes = Counter(str(r.get("start_game_mode", "")) for r in rows)
    ascensions = Counter(int(r.get("start_ascension", -1)) for r in rows)
    dread_flag_ok = sum(1 for r in rows if r.get("start_is_dread_flag"))

    loss_acts = Counter(int(r.get("act", 0)) for r in rows if not r.get("won"))
    loss_rooms = Counter(str(r.get("death_room", "Unknown")) for r in rows if not r.get("won"))
    death_enemies = Counter()
    death_dominions = Counter()
    for r in rows:
        if not r.get("won"):
            enemies = r.get("death_enemies") or []
            key = "+".join(sorted(enemies)) if enemies else "(non-combat)"
            death_enemies[key] += 1
            dom = r.get("death_act_dominion") or r.get("death_dominion") or "NONE"
            death_dominions[f"A{r.get('act', 0)}:{dom}"] += 1

    # Progression milestones
    reached_act2 = sum(1 for r in rows if int(r.get("act", 1)) >= 2)
    reached_act3 = sum(1 for r in rows if int(r.get("act", 1)) >= 3)
    bosses_won_vals = [int(r.get("bosses_won", 0)) for r in rows]
    elites_won_vals = [int(r.get("elites_won", 0)) for r in rows]
    floors = [int(r.get("floor", 0)) for r in rows]

    # Per-Act Dominion breakdown (survival of that act + overall run win)
    dom_stats: dict[str, dict[str, dict[str, Any]]] = {"act1": {}, "act2": {}, "act3": {}}
    dom_acc: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        ad = r.get("act_dominions") or {}
        for act_i in (1, 2, 3):
            dname = ad.get(str(act_i)) or ad.get(act_i)
            if dname:
                dom_acc[(act_i, str(dname))].append(r)
    for (act_i, dname), rlist in sorted(dom_acc.items()):
        cnt = len(rlist)
        w_cnt = sum(1 for r in rlist if r.get("won"))
        # Survived act_i means either won the run or reached act > act_i
        surv_cnt = sum(1 for r in rlist if r.get("won") or int(r.get("act", 0)) > act_i)
        dom_stats[f"act{act_i}"][dname] = {
            "n": cnt,
            "act_survived": surv_cnt,
            "act_surv_rate": round(surv_cnt / cnt, 4),
            "run_wins": w_cnt,
            "run_win_rate": round(w_cnt / cnt, 4),
            "mean_floor": round(_mean([int(r.get("floor", 0)) for r in rlist]), 2),
        }

    # Fight-level HP loss & value calibration
    hp_buckets: dict[str, list[int]] = {"<0.50": [], "0.50-0.75": [], "0.75-0.90": [], ">=0.90": [], "all": []}
    hp_by_room: dict[str, list[int]] = {"Monster": [], "Elite": [], "Boss": [], "Other": []}
    fight_surv_by_room: dict[str, list[int]] = {"Monster": [], "Elite": [], "Boss": [], "Other": []}
    fight_pwin_all: list[float] = []
    fight_pwin_surv: list[float] = []
    fight_pwin_fatal: list[float] = []
    start_pwins: list[float] = []
    start_pwins_win: list[float] = []
    start_pwins_loss: list[float] = []

    for r in rows:
        sp = r.get("start_pwin")
        if sp is not None:
            start_pwins.append(float(sp))
            (start_pwins_win if r.get("won") else start_pwins_loss).append(float(sp))
        for f in r.get("fights", []):
            rm = str(f.get("room", "Other"))
            rm_key = rm if rm in hp_by_room else "Other"
            surv = 1 if f.get("survived") else 0
            fight_surv_by_room[rm_key].append(surv)
            p = float(f.get("pwin", 0.0))
            fight_pwin_all.append(p)
            (fight_pwin_surv if surv else fight_pwin_fatal).append(p)
            if not surv:
                continue
            hl = int(f.get("hp_loss", 0))
            hp_buckets["all"].append(hl)
            hp_by_room[rm_key].append(hl)
            if p < 0.50:
                hp_buckets["<0.50"].append(hl)
            elif p < 0.75:
                hp_buckets["0.50-0.75"].append(hl)
            elif p < 0.90:
                hp_buckets["0.75-0.90"].append(hl)
            else:
                hp_buckets[">=0.90"].append(hl)

    pots_room = {
        rm: round(_mean([int(r.get("pots_by_room", {}).get(rm, 0)) for r in rows]), 3)
        for rm in ("Monster", "Elite", "Boss")
    }
    v_opp = sum(int(r.get("hp_vuln_opp", 0)) for r in rows)
    v_err = sum(int(r.get("hp_vuln_err", 0)) for r in rows)
    e_opp = sum(int(r.get("hp_et_opp", 0)) for r in rows)
    e_err = sum(int(r.get("hp_et_err", 0)) for r in rows)
    ent_n = sum(int(r.get("hp_ent_n", 0)) for r in rows)
    ent_s = sum(float(r.get("hp_ent_sum", 0.0)) for r in rows)

    av_opp = sum(int(r.get("all_vuln_opp", 0)) for r in rows)
    av_err = sum(int(r.get("all_vuln_err", 0)) for r in rows)
    ae_opp = sum(int(r.get("all_et_opp", 0)) for r in rows)
    ae_err = sum(int(r.get("all_et_err", 0)) for r in rows)
    aent_n = sum(int(r.get("all_ent_n", 0)) for r in rows)
    aent_s = sum(float(r.get("all_ent_sum", 0.0)) for r in rows)

    out: dict[str, Any] = {
        "label": label,
        "character": role or (rows[0].get("character", "") if rows else ""),
        "mode": mode,
        "n_games": n,
        "wins": wins,
        "losses": losses,
        "aborts": aborts,
        "win_rate": round(wins / max(1, n), 4),
        "wilson_ci95": wilson_ci(wins, n),
        "verification": {
            "game_modes": dict(game_modes),
            "ascensions": {str(k): v for k, v in ascensions.items()},
            "dread_flag_episodes": dread_flag_ok,
        },
        "progression": {
            "reached_act2": reached_act2,
            "reached_act2_rate": round(reached_act2 / max(1, n), 4),
            "reached_act3": reached_act3,
            "reached_act3_rate": round(reached_act3 / max(1, n), 4),
            "mean_floor": round(_mean(floors), 2),
            "median_floor": round(_median(floors), 2),
            "min_floor": min(floors) if floors else 0,
            "max_floor": max(floors) if floors else 0,
            "mean_elites_won": round(_mean(elites_won_vals), 2),
            "mean_bosses_won": round(_mean(bosses_won_vals), 2),
        },
        "loss_by_act": {"act1": loss_acts.get(1, 0), "act2": loss_acts.get(2, 0), "act3": loss_acts.get(3, 0)},
        "loss_by_room": dict(loss_rooms),
        "top_death_enemies": death_enemies.most_common(15),
        "top_death_dominions": death_dominions.most_common(15),
        "dominion_breakdown": dom_stats,
        "value_calibration": {
            "mean_start_pwin": round(_mean(start_pwins), 4),
            "mean_start_pwin_wins": round(_mean(start_pwins_win), 4),
            "mean_start_pwin_losses": round(_mean(start_pwins_loss), 4),
            "actual_win_rate": round(wins / max(1, n), 4),
            "start_pwin_overconfidence_pp": round(100.0 * (_mean(start_pwins) - wins / max(1, n)), 2),
            "mean_fight_entry_pwin_all": round(_mean(fight_pwin_all), 4),
            "mean_fight_entry_pwin_survived": round(_mean(fight_pwin_surv), 4),
            "mean_fight_entry_pwin_fatal": round(_mean(fight_pwin_fatal), 4),
        },
        "survived_fight_hp_loss": {
            k: {"n": len(v), "mean_hp_loss": round(_mean(v), 3)} for k, v in hp_buckets.items()
        },
        "survived_fight_hp_loss_by_room": {
            k: {
                "n_survived": len(hp_by_room[k]),
                "n_total": len(fight_surv_by_room[k]),
                "surv_rate": round(_mean(fight_surv_by_room[k]), 4),
                "mean_hp_loss": round(_mean(hp_by_room[k]), 3),
            }
            for k in ("Monster", "Elite", "Boss", "Other")
        },
        "mean_decs": round(tot_decs / max(1, n), 1),
        "wall_s": round(wall_s, 1),
        "dec_per_s": round(tot_decs / max(wall_s, 1e-6), 1) if wall_s > 0 else 0.0,
        "mean_pots_total": round(_mean([int(r.get("pots_total", 0)) for r in rows]), 3),
        "mean_pots_by_room": pots_room,
        "mean_self_dmg_plays": round(_mean([int(r.get("self_dmg_plays", 0)) for r in rows]), 3),
        "highp_vuln_blunder": {"err": v_err, "opp": v_opp, "rate": round(v_err / max(1, v_opp), 4)},
        "highp_avoidable_endturn": {"err": e_err, "opp": e_opp, "rate": round(e_err / max(1, e_opp), 4)},
        "highp_norm_entropy": round(ent_s / max(1, ent_n), 4),
        "all_combat_vuln_blunder": {"err": av_err, "opp": av_opp, "rate": round(av_err / max(1, av_opp), 4)},
        "all_combat_avoidable_endturn": {"err": ae_err, "opp": ae_opp, "rate": round(ae_err / max(1, ae_opp), 4)},
        "all_combat_norm_entropy": round(aent_s / max(1, aent_n), 4),
    }

    if panel_meta:
        out["panel"] = panel_meta
    if weight_meta:
        out["weights"] = weight_meta

    if baseline_pairs:
        by_seed = {r["seed"]: r for r in rows}
        paired_map = {}
        for bp in baseline_pairs:
            bp_path = Path(bp)
            base_rows = load_pairs_jsonl(bp_path)
            base_map = {r["seed"]: r for r in base_rows}
            common = sorted(set(by_seed) & set(base_map))
            bw = sum(1 for s in common if by_seed[s]["won"] and base_map[s]["won"])
            on = sum(1 for s in common if by_seed[s]["won"] and not base_map[s]["won"])
            ob = sum(1 for s in common if not by_seed[s]["won"] and base_map[s]["won"])
            bl = sum(1 for s in common if not by_seed[s]["won"] and not base_map[s]["won"])
            base_wins = sum(1 for s in common if base_map[s]["won"])
            base_mean_floor = _mean([int(base_map[s].get("floor", 0)) for s in common])
            new_mean_floor = _mean([int(by_seed[s].get("floor", 0)) for s in common])
            paired_map[bp_path.stem] = {
                "baseline_path": str(bp_path),
                "n_pairs": len(common),
                "base_wins": base_wins,
                "new_wins": bw + on,
                "both_win": bw,
                "only_new": on,
                "only_base": ob,
                "both_loss": bl,
                "base_mean_floor": round(base_mean_floor, 2),
                "new_mean_floor": round(new_mean_floor, 2),
                **paired_diff_ci(on, ob, len(common)),
            }
        out["paired_vs"] = paired_map
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Standalone Dread panel & result loader/verifier.")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_panel = sub.add_parser("panel", help="Inspect a seed panel slice and print SHA-256 metadata.")
    sp_panel.add_argument("path")
    sp_panel.add_argument("--offset", type=int, default=0)
    sp_panel.add_argument("--limit", type=int, default=0)

    sp_sum = sub.add_parser("summarize", help="Recompute full summary from a *_pairs.jsonl file.")
    sp_sum.add_argument("pairs_jsonl")
    sp_sum.add_argument("--label", default="recomputed")
    sp_sum.add_argument("--mode", default="dread")
    sp_sum.add_argument("--baseline-pairs", action="append", default=[])

    args = p.parse_args()
    if args.cmd == "panel":
        seeds, meta = load_seed_panel(args.path, offset=args.offset, limit=args.limit)
        print(json.dumps({**meta, "first_5": seeds[:5], "last_5": seeds[-5:]}, indent=2, ensure_ascii=False))
    elif args.cmd == "summarize":
        rows = load_pairs_jsonl(args.pairs_jsonl)
        rep = summarize_pairs(rows, label=args.label, mode=args.mode, baseline_pairs=args.baseline_pairs)
        print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
