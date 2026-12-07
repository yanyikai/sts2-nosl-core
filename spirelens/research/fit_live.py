"""Fit the separate public-state estimator on Inspire CPU. Never loads a RadarNet checkpoint.

Usage: python spirelens/research/fit_live.py formal02.jsonl.gz holdout02.jsonl.gz output
"""
import sys, json, math, gzip, hashlib
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from scipy.special import expit
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from live_estimate import NUMERIC, CATEGORICAL, VERSION, phase, signature, vector, evaluate

def stream(path, split):
    with gzip.open(path, "rb") as fh:
        for line in fh:
            b = json.loads(line)
            assert b["split"] == split and b["snapshots"]
            assert b["death"] == (b["endpoint"] == "death")
            assert (b["post_hp"] is None) == (b["endpoint"] == "win_only")
            yield b

def sample(b, rng):
    # One observation per phase per fight. Uniformly sample a recorded ongoing
    # decision rather than allowing long or deadly battles to dominate the fit.
    rows = b["snapshots"]
    first = int(phase(rows[0]) == "opening")
    if first:
        yield rows[0]
    if len(rows) > first:
        yield rows[rng.integers(first, len(rows))]

def fold(b):
    # The six characters use common panel indices. Split them as a group.
    return 3 if b["split"] == "holdout" else min(2, max(0, b["panel_index"] % 10 - 6))

def export_tree(tree):
    nodes = {}
    def visit(node):
        i = node["nodeid"]
        if "leaf" in node:
            nodes[i] = node["leaf"]
            return
        nodes[i] = [int(node["split"][1:]), float(np.float32(node["split_condition"])), node["yes"], node["no"]]
        for c in node["children"]:
            visit(c)
    visit(tree)
    return [nodes[k] for k in range(len(nodes))]

def train(x, y, binary, base, name):
    params = dict(tree_method="hist", max_bin=64, nthread=12, seed=317, subsample=.90, colsample_bytree=.85,
                  max_depth=5, min_child_weight=9 if binary else 60, eta=.09, reg_lambda=3.,
                  objective="binary:logistic" if binary else "reg:squarederror", base_score=base)
    model = xgb.train(params, xgb.DMatrix(x, label=y, nthread=12), num_boost_round=120 if binary else 170)
    print(name, len(x), flush=True)
    return model, {"offset": math.log(base/(1-base)) if binary else base,
                   "trees": [export_tree(json.loads(t)) for t in model.get_dump(dump_format="json")]}

def main():
    formal, holdout, output = map(Path, sys.argv[1:])
    output.mkdir(exist_ok=False)
    columns = {k: set() for k in CATEGORICAL}
    support = defaultdict(Counter)
    hand = Counter()
    for b in stream(formal, "formal"):
        if fold(b): continue
        for key in {signature(s) for s in b["snapshots"]}:
            support[key]["total"] += 1
            support[key][b["character"]] += 1
        for s in b["snapshots"]:
            for k in columns: columns[k].add(s[k])
            hand.update(set(s["hand_ids"]))
    columns = {k: sorted(v) for k, v in columns.items()}
    columns["hand_ids"] = sorted(cid for cid, n in hand.items() if n >= 1000)
    bundle = dict(schema=VERSION, game="v0.114.0", vocab_hash=0x82d83fd5, features=NUMERIC, columns=columns,
                  support=support, min_support=30, calibration={})
    rng = np.random.default_rng(12)
    rows, meta, references = [], [], []
    for path, split in ((formal, "formal"), (holdout, "holdout")):
        for b in stream(path, split):
            for s in sample(b, rng):
                key = signature(s)
                count = support.get(key, {})
                known = count.get("total", 0) >= bundle["min_support"] and count.get(s["character"], 0) > 0
                shown = known and s["enemy_hp"] is not None and s["enemy_max_hp"] is not None
                target = s["hp"] - b["post_hp"] if b["post_hp"] is not None else np.nan
                spent = (float(b["post_potions"] < s["potions"]) if s["potions"] and b["endpoint"] == "reward" else np.nan)
                if len(rows) % 1000 == 0: references.append((len(rows), s))
                rows.append(np.array(vector(s, columns), dtype=np.float32))
                meta.append((fold(b), phase(s), key, s["character"], s["room"], s["hp"], s["max_hp"],
                             b["death"], target, spent, shown, bool(count)))
    x = np.stack(rows)
    del rows
    print("matrix", x.shape, flush=True)
    f, ph, keys, roles, rooms, hp, maximum, death, loss, spent, known, seen = map(np.asarray, zip(*meta))
    del meta
    tr, ca = f == 0, f == 1
    raw = {}
    for name, use, y, base in (("death", tr, death, .01),
                                ("loss", tr & (death == 0) & np.isfinite(loss), loss, 0.),
                                ("spent", tr & np.isfinite(spent), spent, .2)):
        model, bundle[name] = train(x[use], y[use], name != "loss", base, name)
        raw[name] = model.inplace_predict(x, predict_type="margin")
    p = np.zeros(len(x))
    for name in ("opening", "ongoing"):
        use = ca & (ph == name)
        lr = LogisticRegression(C=10.).fit(raw["death"][use, None], death[use])
        a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        assert a > 0
        bundle["calibration"][name] = [a, b]
        p[ph == name] = expit(a * raw["death"][ph == name] + b)
    remaining = np.clip(hp - raw["loss"], 1, maximum)
    pred = hp - (1 - p) * remaining
    use_prob = expit(raw["spent"])
    errors = []
    for i, s in references:
        d, l, u = evaluate(bundle, s)
        errors.append([abs(p[i]-d), abs(pred[i]-l), abs(use_prob[i]-u) if u is not None else 0])
    parity = np.max(errors, axis=0).tolist()
    print("parity", parity, flush=True)
    assert parity[0] < 1.e-4 and parity[1] < .002 and parity[2] < 1.e-4

    def metrics(mask, gate=True):
        shown = mask & known if gate else mask
        m = dict(total=int(mask.sum()), covered=int(shown.sum()), deaths=int(death[shown].sum()))
        if not m["covered"]: return m
        def avg(a): return round(float(np.mean(a)), 6)
        m.update(pred=avg(p[shown]), actual=avg(death[shown]), brier=avg((p[shown]-death[shown])**2),
                 constant_brier=avg((death[tr].mean()-death[shown])**2))
        if 0 < m["deaths"] < m["covered"]:
            m["auc"] = round(float(roc_auc_score(death[shown],p[shown])), 5)
        valid = shown & np.isfinite(loss)
        m["hp_n"] = int(valid.sum())
        if valid.any():
            m.update(mae=avg(abs(pred[valid]-loss[valid])), bias=avg(pred[valid]-loss[valid]),
                     unchanged_mae=avg(abs(loss[valid])))
        valid = shown & np.isfinite(spent)
        m["potion_n"] = int(valid.sum())
        if valid.any():
            m.update(potion_pred=avg(use_prob[valid]), potion_actual=avg(spent[valid]),
                     potion_brier=avg((use_prob[valid]-spent[valid])**2),
                     potion_constant_brier=avg((np.nanmean(spent[tr])-spent[valid])**2))
        return m

    report = dict(sample="one observation per battle per phase", min_support=bundle["min_support"],
                  splits=[int(np.sum(f == j)) for j in range(4)], parity=parity, version=xgb.__version__,
                  input_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (formal, holdout)})
    for split, idx in (("test",2),("holdout",3)):
        groups = {}
        for name in ("opening", "ongoing"):
            mask = (f == idx) & (ph == name)
            group = {"all": metrics(mask), "unseen_research_only": metrics(mask & ~seen, False),
                     "not_shown_research_only": metrics(mask & ~known, False)}
            for dimension, arr in (("class",roles),("room",rooms),("lineup",keys)):
                group[dimension] = {k: metrics(mask & (arr == k)) for k in np.unique(arr[mask])}
            group["bins"] = {str(lo):metrics(mask & (p >= lo) & (p < hi))
                             for lo, hi in zip([0,.01,.03,.15,.5],[.01,.03,.15,.5,1.01])}
            print(split, name, group["all"], flush=True)
            groups[name] = group
        report[split] = groups
    encoded = json.dumps(bundle, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
    archive = gzip.compress(encoded, compresslevel=9, mtime=0)
    report["sha256"] = hashlib.sha256(archive).hexdigest()
    (output/"live_combat.json.gz").write_bytes(archive)
    (output/"live_eval.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False))

if __name__ == "__main__":
    main()
