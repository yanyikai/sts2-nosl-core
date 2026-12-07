"""Export a seed-free, matched summary. Independent unit = one source run, not one world."""
from collections import Counter
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import sys


def check(ok, field):
    if not ok:
        raise ValueError("Unverified " + field)


def compare(records):
    """Signs of per-case win-count differences. No independence claim across nested worlds."""
    totals = Counter()
    for diff in records:
        totals["positive" if diff > 0 else "negative" if diff < 0 else "tied"] += 1
    a, b = totals["positive"], totals["negative"]
    p = min(1., 2 * sum(comb(a+b, i) for i in range(min(a, b)+1)) / (2**(a+b)))
    return {"cases": len(records), "positive": a, "negative": b, "tied": totals["tied"],
            "sign_p": round(p, 6) if records else None}


def summarize(cases, results):
    check(len(cases) == len(results) > 0, "coverage")
    for field in ("case_id", "case_num", "reset_int"):
        check(len({c[field] for c in cases}) == len(cases), field)
    index = {r["case_id"]: r for r in results}
    check(len(index) == len(results), "result ids")
    settings = results[0]["settings"]
    contract = "paired-world-v3.2"
    totals, pairs = Counter(), Counter()
    differences, skip_diffs, short_diffs = [], [], []
    for case in cases:
        row = index[case["case_id"]]
        meta = case["meta"]
        check(meta["panel"] == "full" and case["character"] == "IRONCLAD"
              and case["ascension"] == 10 and case["category"] == "CARD_REWARD"
              and case["case_num"] >= 250000 and settings["weights_sha256"] == meta["policy_sha256"],
              "scope or policy")
        digest = sha256(json.dumps([contract, case, settings], sort_keys=True, allow_nan=False).encode()).hexdigest()
        check(row["contract"] == contract and row["settings"] == settings and row["case_digest"] == digest,
              "result provenance")
        roles = meta["arm_rows"]
        policy, short, skip = (roles[k] for k in ["policy", "short", "skip"])
        check(policy != short and short != skip and meta["reward_actions"][skip]["kind"] == "skip"
              and meta["reward_actions"][short]["kind"] == "pick", "arm identities")
        p = row["primary_comparison"]
        check(p["selection"] == "explicit" and (p["a_idx"], p["b_idx"]) == (policy, short), "direction")
        audit = row["world_audit"]["confirm"]
        n = audit["valid"]
        check(audit["attempted"] == n + audit["excluded_worlds"] == settings["sampling"][1]
              and p["n_pairs"] == n and n > 0, "denominator")
        options = {o["action_idx"]: o["summary"] for o in row["options"]}
        check(len(options) == len(row["options"]) and set(options) == set(roles.values())
              and all(o["n"] == n and 0 <= o["wins"] <= n for o in options.values()), "options")
        table = p["table_2x2"]
        check(sum(table.values()) == n and min(table.values()) >= 0
              and table["both_win"] + table["a_only"] == options[policy]["wins"]
              and table["both_win"] + table["b_only"] == options[short]["wins"], "paired outcomes")
        pairs.update(table)
        totals["excluded_confirm"] += audit["excluded_worlds"]
        totals["excluded_screen"] += row["world_audit"]["screen"]["excluded_worlds"]
        totals["worlds"] += n
        for role, action in roles.items():
            totals[role + "_wins"] += options[action]["wins"]
        differences.append(options[policy]["wins"] - options[short]["wins"])
        if policy != skip:
            skip_diffs.append(options[policy]["wins"] - options[skip]["wins"])
        short_diffs.append(options[short]["wins"] - options[skip]["wins"])
    return dict(contract=contract, scope="selected Ironclad disagreements only", settings=settings,
                counts=dict(totals), policy_vs_short=compare(differences), paired=dict(pairs),
                policy_pick_vs_skip=compare(skip_diffs), short_vs_skip=compare(short_diffs))


if __name__ == "__main__":
    cases, results, output = map(Path, sys.argv[1:])
    report = summarize(json.loads(cases.read_text("utf8"))["cases"], json.loads(results.read_text("utf8")))
    with output.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(report))
