#!/usr/bin/env python3
"""Aggregate M2-B Causal Referee JSON results into:
  1. causal_event_priors.json (empirical delayed-event causal priors for SpireLens v2.0 Module 5)
  2. showcase.html + cases_summary.json + Markdown summary report
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


# Canonical v0.114.0 option labels, independent of sample outcomes and winner sorting.
DELAYED_LABELS = {
    "THE_LANTERN_KEY": "Event:Opt#1",
    "COLOSSAL_FLOWER": "Event:Opt#1",
    "BYRDONIS_NEST": "Event:Opt#1",
}


def delayed_branch(case: dict[str, Any]) -> tuple[dict[str, Any] | None, float | None]:
    label = case.get("delayed_option_label") or (case.get("meta") or {}).get("delayed_option_label")
    label = label or DELAYED_LABELS.get(str(case.get("event_id", "")).strip())
    if not label:
        return None, None
    matches = [option for option in case["options"] if option["label"] == label]
    if len(matches) != 1:
        # E.g. the delayed branch was not shortlisted. Do not substitute the winner.
        return None, None
    option = matches[0]
    summary = option["summary"]
    rate = summary.get("delayed_fulfillment_rate")
    if rate is None:
        rate = summary.get("delayed_fulfill_rate")
    return option, float(rate) if rate is not None else None


def load_cases(res_dir: Path, cases_json: str = "") -> list[dict[str, Any]]:
    """A directory normally contains both per-case JSON and the combined list."""
    files = [Path(cases_json)] if cases_json else sorted(res_dir.glob("*.json"))
    cases = {}
    contracts = set()
    for path in files:
        if not cases_json and path.name in ("summary.json", "referee_summary.json", "causal_event_priors.json"):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for c in data if isinstance(data, list) else [data]:
            if not isinstance(c, dict) or "case_id" not in c:
                if cases_json:
                    raise ValueError(f"Invalid case in {path}")
                continue
            cid = c["case_id"]
            if not c.get("options") or (cid in cases and cases[cid] != c):
                raise ValueError(f"Incomplete or conflicting result for {cid}")
            contracts.add((c.get("contract"), json.dumps(c.get("settings"), sort_keys=True)))
            cases[cid] = c
    if not cases or len(contracts) != 1:
        raise ValueError("Empty or mixed referee runs")
    return list(cases.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--cases-json", default="", help="Optional aggregated referee_all_cases.json list file")
    ap.add_argument("--out-priors", required=True)
    ap.add_argument("--out-html", required=True)
    ap.add_argument("--out-summary", required=True)
    args = ap.parse_args()

    res_dir = Path(args.results_dir)
    cases = load_cases(res_dir, args.cases_json)

    print(f"[AGGREGATE] Loaded {len(cases)} completed Referee cases from {res_dir}", flush=True)
    by_cat: dict[str, int] = defaultdict(int)
    sig_cases = 0
    sens_total = 0
    sens_flipped = 0

    # Aggregate delayed-event priors
    ev_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for c in cases:
        cat = str(c.get("category", "OTHER"))
        by_cat[cat] += 1
        pw = c.get("pairwise_vs_best") or []
        primary = c.get("primary_comparison") or {}
        if primary.get("complete") and primary["mcnemar_p"] < 0.05:
            sig_cases += 1
        sens = c.get("policy_sensitivity")
        if sens:
            sens_total += 1
            if primary.get("complete") and sens.get("flipped"):
                sens_flipped += 1
        ev_id = str(c.get("event_id", "")).strip()
        if ev_id and len(c["options"]) >= 2 and (not c.get("contract") or primary.get("complete")):
            opts = c["options"]
            best = opts[0]
            other = opts[1]
            dw = float(best["summary"]["win_rate"] - other["summary"]["win_rate"])

            delayed_opt, fulf = delayed_branch(c)
            delayed_opt_label = delayed_opt["label"] if delayed_opt is not None else None
            delayed_delta_wr: float | None = None
            if delayed_opt is not None and len(opts) > 1:
                non_del_wrs = [float(o["summary"]["win_rate"]) for o in opts if o is not delayed_opt]
                if non_del_wrs:
                    delayed_delta_wr = float(delayed_opt["summary"]["win_rate"]) - max(non_del_wrs)

            ev_buckets[ev_id].append({
                "case_id": c["case_id"],
                "best_label": best["label"],
                "delta_win_rate": dw,
                "best_win_rate": best["summary"]["win_rate"],
                "other_win_rate": other["summary"]["win_rate"] if other else None,
                "mcnemar_p": pw[0]["mcnemar_p"] if pw else 1.0,
                "delayed_option_label": delayed_opt_label,
                "delayed_fulfill_rate": fulf,
                "delayed_delta_win_rate": round(delayed_delta_wr, 4) if delayed_delta_wr is not None else None,
                "k2": best["summary"]["n"],
            })

    priors: dict[str, Any] = {}
    for ev_id, items in sorted(ev_buckets.items()):
        tot_k = sum(int(x["k2"]) for x in items)
        mean_dw = sum(float(x["delta_win_rate"]) for x in items) / len(items)
        fulfs = [float(x["delayed_fulfill_rate"]) for x in items if x["delayed_fulfill_rate"] is not None]
        # Equal weight per case. total_k2_pairs is a separate sample count.
        mean_fulf = (sum(fulfs) / len(fulfs)) if fulfs else None
        del_dws = [float(x["delayed_delta_win_rate"]) for x in items if x.get("delayed_delta_win_rate") is not None]
        mean_del_dw = (sum(del_dws) / len(del_dws)) if del_dws else None
        del_labels = [str(x["delayed_option_label"]) for x in items if x.get("delayed_option_label")]
        delayed_opt_lbl = max(set(del_labels), key=del_labels.count) if del_labels else None
        top_lbl = items[0]["best_label"]
        fulf_pct_str = f"{mean_fulf*100:.1f}%" if (mean_fulf is not None and 0.0 < mean_fulf < 0.9995) else (f"{mean_fulf*100:.0f}%" if mean_fulf is not None else "")
        priors[ev_id] = {
            "evidence": "exploratory" if cases[0].get("contract") else "legacy_unverified",
            "n_cases": len(items),
            "total_k2_pairs": tot_k,
            "mean_best_delta_win_rate": round(mean_dw, 4),
            "mean_delayed_fulfill_rate": round(mean_fulf, 4) if mean_fulf is not None else None,
            "mean_delayed_delta_win_rate": round(mean_del_dw, 4) if mean_del_dw is not None else None,
            "delayed_option_label": delayed_opt_lbl,
            "sample_winner_label": top_lbl,
            "note_zh": (
                f"探索样本 {len(items)} 题（累计 K2={tot_k}），样本首位减次位的平均整局胜率差 {mean_dw*100:+.1f}%"
                + (f"，延迟分支({delayed_opt_lbl or '延迟项'})终局兑现率（{len(fulfs)} 题等权）{fulf_pct_str}" if mean_fulf is not None else "")
            ),
            "note_en": (
                f"Exploratory sample ({len(items)} cases, total K2={tot_k}), mean sample first minus second win rate {mean_dw*100:+.1f}%"
                + (f", delayed branch ({delayed_opt_lbl or 'delayed'}) payoff rate (mean over {len(fulfs)} cases) {fulf_pct_str}" if mean_fulf is not None else "")
            ),
            "cases": items,
        }

    Path(args.out_priors).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_priors).write_text(json.dumps(priors, indent=2, ensure_ascii=False), encoding="utf-8")

    # Render standalone interactive HTML showcase
    try:
        from render import render_showcase_html
        Path(args.out_html).parent.mkdir(parents=True, exist_ok=True)
        render_showcase_html(cases, Path(args.out_html), title="「这一抓抓什么」杀戮尖塔2 同种子整局因果裁判（A10 铁甲战士）")
    except Exception as exc:
        print(f"[WARN] HTML render skipped: {exc}", flush=True)

    summary = {
        "n_cases": len(cases),
        "by_category": dict(by_cat),
        "n_significant_p05": sig_cases,
        "significance_scope": "complete preselected comparisons only, unadjusted across cases",
        "policy_sensitivity_total": sens_total,
        "policy_sensitivity_flipped": sens_flipped,
        "delayed_event_priors_count": len(priors),
    }
    Path(args.out_summary).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] {summary}", flush=True)


if __name__ == "__main__":
    main()
