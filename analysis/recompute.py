"""Recompute descriptive results from nine anonymized tables, without game access."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

ROLES = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")
WINS = {"win", "loss"}
INTERRUPTED = {"error", "timeout", "host_error"}
UNFINISHED = {"user_stopped", "not_started"}
MATCH = "matched_terminal"
PARITY = {MATCH, "candidate_difference", "public_difference", "screen_difference",
          "bridge_coverage", "simulator_or_transport_error"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(folder, name, keys, expected):
    with (folder / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        require(set(keys) <= set(fields) and len(fields) == len(set(fields)), name + ": invalid header")
        rows = {}
        for row in reader:
            require(None not in row and None not in row.values(), f"{name}:{reader.line_num}: ragged row")
            key = tuple(row[k] for k in keys)
            require(key not in rows, f"{name}: duplicate {key}")
            rows[key] = row
    if isinstance(expected, int):
        require(len(rows) == expected, name + ": incomplete sample")
    else:
        require(rows.keys() == expected, name + ": missing or unexpected IDs")
    return rows


def counts(rows, field, allowed):
    result = Counter(r[field] for r in rows)
    require(result.keys() <= allowed, f"unexpected {field}: {result.keys() - allowed}")
    return result


def outcomes(rows, field, extra=()):
    c = counts(rows, field, WINS | set(extra))
    n = len(rows) - sum(c[s] for s in UNFINISHED)
    return dict(status=c, recorded=n, interrupted=sum(c[s] for s in INTERRUPTED),
                win_rate=round(c["win"] / n, 9) if n else None)


def baseline(folder, full):
    iron = {(str(i),) for i in range(1000)}
    pair = read(folder, "ironclad-baseline-pairs", ["panel_index"], iron)
    four = read(folder, "ironclad-four-policy-pairs", ["panel_index"], iron)
    two = read(folder, "multiclass-baseline-pairs", ["character", "panel_index"], full)
    three = read(folder, "multiclass-three-policy-pairs", ["character", "panel_index"], full)
    labels = ["alphadefect", "spirenet"]
    aliases = ["AlphaDefect (original host)", "SpireNet v2.1", "Instinct"]
    for (role, i), r in three.items():
        require(all(r[k] == v for k, v in two[role, i].items()), f"{role}/{i}: baseline mismatch")
        for p in labels + ["instinct"]:
            act = r[p + "_death_act"]
            require(act in {"1", "2", "3"} if r[p] == "loss" else act == "",
                    f"{role}/{i}: inconsistent death act for {p}")
        if role == "IRONCLAD":
            require(all(pair[i,][p] == r[p] for p in labels), f"{i}: ironclad pair mismatch")
            require([four[i,][a] for a in aliases] == [r[p] for p in labels + ["instinct"]],
                    f"{i}: four-policy mismatch")

    def summarize(rows):
        paired = [r for r in rows if r["instinct"] not in UNFINISHED]
        return {
            "full": {p: outcomes(rows, p) for p in labels},
            "instinct": outcomes(rows, "instinct", UNFINISHED | {"error"}),
            "on_instinct_recorded": {p: outcomes(paired, p) for p in labels},
        }

    groups = {role: summarize([r for (c, _), r in three.items() if c == role]) for role in ROLES}
    groups["all"] = summarize(list(three.values()))
    groups["non_ironclad"] = summarize([r for (c, _), r in three.items() if c != "IRONCLAD"])
    groups["ironclad_four"] = {p: outcomes(four.values(), p, extra) for p, extra in zip(
        aliases + ["Spire Zero"], [(), (), {"error"}, {"host_error", "timeout"}], strict=True)}
    return groups


def parity(folder, full):
    keys = ["character", "panel_index"]
    old = read(folder, "spirenet-linux-parity-pairs", keys, full)
    new = read(folder, "spirenet-linux-parity-followup-pairs", keys, full)
    transitions = Counter()
    for k, r in old.items():
        f = new[k]
        n, a, b = int(r["original_decisions"]), int(f["old_matched"]), int(f["new_matched"])
        require(a == int(r["replay_matched_decisions"]) and 0 <= a <= n and 0 <= b <= n,
                f"{k}: inconsistent matched prefix")
        before, after = r["replay_status"] == MATCH, f["new_status"] == MATCH
        require((not before or a == n) and (not after or b == n), f"{k}: incomplete terminal")
        transitions[("both" if before else "gained") if after else ("lost" if before else "neither")] += 1
    return dict(live=counts(old.values(), "live_status", PARITY),
                replay=counts(old.values(), "replay_status", PARITY),
                followup=counts(new.values(), "new_status", PARITY),
                terminal_pairs={k: transitions[k] for k in ("both", "gained", "lost", "neither")})


def timing(folder, name, arms):
    rows = read(folder, name, ["index"], {(str(i),) for i in range(24)}).values()
    result = {}
    for arm in arms:
        seconds, waiting, steps = [], [], 0
        for row in rows:
            duration = float(row[arm + "_seconds"])
            first = float(row[arm + "_first_decision_s"])
            n = int(row[arm + "_steps"])
            require(0 <= first < duration < math.inf and n > 0, f"{name}/{arm}: invalid timing")
            seconds.append(duration)
            waiting.append(first)
            steps += n
        total = math.fsum(seconds)
        result[arm] = dict(status=counts(rows, arm + "_outcome", WINS), decisions=steps,
                           seconds_per_game=round(total / len(rows), 9),
                           after_start_ms_per_decision=round(1000 * (total - math.fsum(waiting)) / steps, 9))
    if "latest" in arms:
        for screen in ("event", "combat"):
            field = screen + "_exact_model_tensors"
            result[field] = counts(rows, field, {"True", "False"})
    return result


def fixed(folder):
    table = read(folder, "sts2-fixed-action-samples", ["batch", "index"], 48)
    groups = {}
    for batch, per_role in (("warmup", 1), ("archive", 4), ("panel", 3)):
        rows = [r for (b, _), r in table.items() if b == batch]
        require(Counter(r["role"] for r in rows) == {role: per_role for role in ROLES},
                batch + ": unexpected role counts")
        for r in rows:
            steps = int(r["validated_transitions"])
            require(0 < steps <= int(r["matched_actions"]) <= int(r["original_decisions"]),
                    batch + ": invalid transition count")
        groups[batch] = rows
    groups["panel_terminal"] = [r for r in groups["panel"] if r["status"] == MATCH]
    result = {}
    for batch, rows in groups.items():
        n = sum(int(r["validated_transitions"]) for r in rows)
        item = dict(status=counts(rows, "status", PARITY), validated_transitions=n)
        if batch != "warmup" and n:
            for host in (["sim"] if batch == "archive" else ["original", "sim"]):
                values = [int(r[host + "_pipe_ns"]) for r in rows]
                require(min(values) > 0, batch + ": invalid duration")
                item[host + "_pipe_ns"] = sum(values)
                item[host + "_ms_per_transition"] = round(sum(values) / n / 1e6, 9)
            if batch != "archive":
                item["sim_throughput_ratio"] = round(item["original_pipe_ns"] / item["sim_pipe_ns"], 9)
        result[batch] = item
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=Path(__file__).resolve().parents[1] / "docs")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    full = {(role, str(i)) for role in ROLES for i in range(1000)}
    report = {
        "baseline": baseline(args.tables, full),
        "parity": parity(args.tables, full),
        "engine": timing(args.tables, "ironclad-a10-engine-timing-pairs", ["original", "sim"]),
        "controlled": timing(args.tables, "ironclad-a10-controlled-timing-pairs",
                             ["original", "legacy", "corrected", "latest"]),
        "fixed": fixed(args.tables),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
