#!/usr/bin/env python3
"""Exact paired statistical inference for the「这一抓抓什么」Causal Decision Referee.

Implements:
  - Exact two-sided McNemar binomial test on discordant pairs (n10, n01)
  - Paired Newcombe-Wilson 95% confidence interval for Δwin_rate = p_A - p_B
  - Wilson score 95% CI for single-option win rate
  - Paired t-confidence interval for continuous paired differences (e.g. ΔBoss-door HP)
  - Strict two-stage independent-seed discipline (Stage-1 screen vs Stage-2 confirmatory)
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any, Sequence


def wilson_ci(wins: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar_p(n10: int, n01: int) -> float:
    """Exact two-sided McNemar test p-value via binomial(n10+n01, 0.5)."""
    n_disc = n10 + n01
    if n_disc <= 0:
        return 1.0
    k = min(n10, n01)
    # Sum C(n, i) for i=0..k in log-space / exact integers
    total = 0
    for i in range(k + 1):
        total += math.comb(n_disc, i)
    p = min(1.0, (2 * total) / (2 ** n_disc))
    return float(p)


def paired_newcombe_ci(n11: int, n10: int, n01: int, n00: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Newcombe (1998) Method 10 paired Wilson score 95% CI for p_A - p_B."""
    n = n11 + n10 + n01 + n00
    if n <= 0:
        return (0.0, 0.0)
    p1 = (n11 + n10) / n
    p2 = (n11 + n01) / n
    l1, u1 = wilson_ci(n11 + n10, n, z)
    l2, u2 = wilson_ci(n11 + n01, n, z)

    # Estimate correlation phi between paired Bernoulli outcomes
    num = n11 * n00 - n10 * n01
    den_sq = (n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00)
    if den_sq <= 0:
        phi = 0.0
    else:
        # Newcombe continuity-adjusted phi
        adj = max(0.0, abs(num) - n / 2.0)
        phi = math.copysign(adj / math.sqrt(den_sq), num)

    d = p1 - p2
    dl = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2.0 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    du = math.sqrt(max(0.0, (u1 - p1) ** 2 - 2.0 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return (max(-1.0, d - dl), min(1.0, d + du))


def paired_mean_ci(diffs: Sequence[float]) -> tuple[float | None, float | None, float | None]:
    """Paired t interval. No common arrival gives no estimate, one gives no CI."""
    n = len(diffs)
    if n == 0:
        return (None, None, None)
    mean = sum(diffs) / n
    if n == 1:
        return (mean, None, None)
    var = sum((x - mean) ** 2 for x in diffs) / (n - 1)
    se = math.sqrt(max(0.0, var) / n)
    # 97.5% t quantiles (df=1..30), then Cornish-Fisher approximation.
    t = (12.7062, 4.3027, 3.1824, 2.7764, 2.5706, 2.4469, 2.3646, 2.3060,
         2.2622, 2.2281, 2.2010, 2.1788, 2.1604, 2.1448, 2.1314, 2.1199,
         2.1098, 2.1009, 2.0930, 2.0860, 2.0796, 2.0739, 2.0687, 2.0639,
         2.0595, 2.0555, 2.0518, 2.0484, 2.0452, 2.0423)
    df, z = n - 1, 1.959963984540054
    mult = t[df - 1] if df <= len(t) else (
        z + (z**3 + z) / (4 * df) + (5*z**5 + 16*z**3 + 3*z) / (96 * df**2))
    return (mean, mean - mult * se, mean + mult * se)


def outcome_error(row: dict[str, Any]) -> str | None:
    """SpireHost v3 also encodes several truncations as LOSS. Fail closed."""
    if row.get("error"):
        return str(row["error"])
    reason = row.get("terminal_reason")
    if reason in (3, 4, 5, 6):
        return {3: "decision_cap", 4: "combat_turn_cap", 5: "other_truncation", 6: "aborted"}[reason]
    if row.get("result") == 3:
        return "aborted"
    if type(row.get("won")) is not bool:
        return "invalid_outcome"
    expected = 1 if row["won"] else 2
    if row.get("result") != expected or reason != expected:
        return "unverified_terminal"
    return None


def align_option_runs(options: dict[int, list[dict[str, Any]]], expected_seeds=None):
    """Join by unique world seed within a case/stage, excluding bad worlds for ALL arms."""
    if not options:
        raise ValueError("No options")
    ordered = tuple(expected_seeds) if expected_seeds is not None else None
    if ordered is not None and (not ordered or len(set(ordered)) != len(ordered)):
        raise ValueError("Empty or duplicate expected worlds")
    by_world = {}
    invalid = set()
    reasons = {}
    for action, rows in options.items():
        indexed = {}
        counts = Counter()
        for row in rows:
            key = row.get("seed")
            if type(key) is not int or key < 0 or key in indexed:
                raise ValueError(f"Bad or duplicate world key for action {action}")
            indexed[key] = row
            error = outcome_error(row)
            if error:
                invalid.add(key)
                counts[error] += 1
        if ordered is None:
            ordered = tuple(indexed)
        if not ordered or set(ordered) != set(indexed):
            raise ValueError(f"World set mismatch for action {action}")
        by_world[action] = indexed
        reasons[action] = dict(counts)
    keep = [k for k in ordered if k not in invalid]
    audit = {"attempted": len(ordered), "valid": len(keep), "excluded_worlds": len(invalid),
             "invalid_by_option": reasons}
    if not keep:
        raise ValueError(f"No complete worlds: {audit}")
    return {a: [rows[k] for k in keep] for a, rows in by_world.items()}, audit


def _hp_interval(lo, hi):
    return [round(lo, 2), round(hi, 2)] if lo is not None else None


def compare_paired_options(opt_a: list[dict[str, Any]], opt_b: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute strict paired CRN comparison (Option A minus Option B)."""
    aligned, audit = align_option_runs({0: opt_a, 1: opt_b})
    opt_a, opt_b = aligned[0], aligned[1]
    n = len(opt_a)
    n11 = n10 = n01 = n00 = 0
    door_hp_diffs: list[float] = []
    act3_hp_diffs: list[float] = []

    for i in range(n):
        ra, rb = opt_a[i], opt_b[i]
        wa = bool(ra["won"])
        wb = bool(rb["won"])
        if wa and wb:
            n11 += 1
        elif wa and not wb:
            n10 += 1
        elif not wa and wb:
            n01 += 1
        else:
            n00 += 1
        if ra.get("cur_act_boss_door_hp") is not None and rb.get("cur_act_boss_door_hp") is not None:
            door_hp_diffs.append(float(ra["cur_act_boss_door_hp"]) - float(rb["cur_act_boss_door_hp"]))
        if ra.get("act3_boss_door_hp") is not None and rb.get("act3_boss_door_hp") is not None:
            act3_hp_diffs.append(float(ra["act3_boss_door_hp"]) - float(rb["act3_boss_door_hp"]))

    wr_a = (n11 + n10) / n if n > 0 else 0.0
    wr_b = (n11 + n01) / n if n > 0 else 0.0
    delta_wr = wr_a - wr_b
    ci_lo, ci_hi = paired_newcombe_ci(n11, n10, n01, n00)
    p_val = exact_mcnemar_p(n10, n01)
    d_hp_m, d_hp_lo, d_hp_hi = paired_mean_ci(door_hp_diffs)
    a3_hp_m, a3_hp_lo, a3_hp_hi = paired_mean_ci(act3_hp_diffs)

    if p_val < 0.05:
        sig_label = "significant_p05"
    elif p_val < 0.15 and abs(delta_wr) >= 0.04:
        sig_label = "suggestive"
    elif d_hp_lo is not None and abs(d_hp_m) >= 4.0 and (d_hp_lo > 0 or d_hp_hi < 0):
        sig_label = "hp_edge_only"
    else:
        sig_label = "inconclusive"

    return {
        "n_pairs": n,
        "excluded_worlds": audit["excluded_worlds"],
        "table_2x2": {"both_win": n11, "a_only": n10, "b_only": n01, "both_loss": n00},
        "win_rate_a": round(wr_a, 4),
        "win_rate_b": round(wr_b, 4),
        "delta_win_rate": round(delta_wr, 4),
        "ci95_delta_wr": [round(ci_lo, 4), round(ci_hi, 4)],
        "mcnemar_p": p_val,
        "delta_cur_act_boss_door_hp": round(d_hp_m, 2) if d_hp_m is not None else None,
        "ci95_cur_act_boss_door_hp": _hp_interval(d_hp_lo, d_hp_hi),
        "n_paired_cur_act_boss_door": len(door_hp_diffs),
        "delta_act3_boss_door_hp": round(a3_hp_m, 2) if a3_hp_m is not None else None,
        "ci95_act3_boss_door_hp": _hp_interval(a3_hp_lo, a3_hp_hi),
        "n_paired_act3_boss_door": len(act3_hp_diffs),
        "verdict_tier": sig_label,
    }


def summarize_option_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize single-option CRN rollout metrics (honest denominator & transition wipes)."""
    if not runs or any(outcome_error(r) for r in runs):
        raise ValueError("Summaries require complete valid worlds across all arms")
    n = len(runs)
    wins = sum(1 for r in runs if r["won"])
    wr = wins / n if n > 0 else 0.0
    ci_lo, ci_hi = wilson_ci(wins, n)
    wipes = {0: 0, 1: 0, 2: 0}
    for r in runs:
        if not r["won"]:
            ea = int(r.get("end_act", 0))
            wipes[min(2, max(0, ea))] += 1
    cur_door = [float(r["cur_act_boss_door_hp"]) for r in runs if r.get("cur_act_boss_door_hp") is not None]
    a3_door = [float(r["act3_boss_door_hp"]) for r in runs if r.get("act3_boss_door_hp") is not None]
    fulfilled = [bool(r["delayed_fulfilled"]) for r in runs if r.get("delayed_fulfilled") is not None]
    end_floors = [int(r.get("end_floor", 0)) for r in runs]
    return {
        "n": n,
        "wins": wins,
        "win_rate": round(wr, 4),
        "ci95_wr": [round(ci_lo, 4), round(ci_hi, 4)],
        "wipe_by_act": {
            "act1": round(wipes[0] / n, 4) if n else 0.0,
            "act2": round(wipes[1] / n, 4) if n else 0.0,
            "act3": round(wipes[2] / n, 4) if n else 0.0,
        },
        "mean_end_floor": round(sum(end_floors) / n, 1) if n else 0.0,
        "cur_act_boss_reach_rate": round(len(cur_door) / n, 4) if n else 0.0,
        "mean_cur_act_boss_door_hp": round(sum(cur_door) / len(cur_door), 1) if cur_door else None,
        "act3_boss_reach_rate": round(len(a3_door) / n, 4) if n else 0.0,
        "mean_act3_boss_door_hp": round(sum(a3_door) / len(a3_door), 1) if a3_door else None,
        "delayed_fulfillment_rate": round(sum(fulfilled) / len(fulfilled), 4) if fulfilled else None,
    }
