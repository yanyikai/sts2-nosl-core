"""Inspire CPU training & independent audit script for live_combat schema v2.

Usage on Inspire Linux:
    python spirelens/research/fit_live_v2.py formal02.jsonl.gz holdout02.jsonl.gz output_v2

Schema v2 remains 100% backward-compatible with live_estimate.py (SUPPORTED_VERSIONS = (1, 2)):
  - death: binary logistic + Platt calibration per phase (opening / ongoing) — identical to v1
  - loss: expected surviving net HP loss (reg:squarederror) — identical to v1
  - spent: probability of spending >=1 potion if alive (binary:logistic) — identical to v1
  - spent_count: expected number of potions spent if alive (reg:squarederror on max(0, potions - post_potions))
  - loss_q90: 90th-percentile surviving HP loss tail (reg:quantileerror, quantile_alpha=0.90)
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from live_estimate import CATEGORICAL, NUMERIC, evaluate, evaluate_extras, phase, signature, vector

SCHEMA_V2 = 2


def export_tree(tree: dict) -> list:
    nodes: dict[int, object] = {}

    def visit(node: dict) -> None:
        i = node["nodeid"]
        if "leaf" in node:
            nodes[i] = node["leaf"]
            return
        nodes[i] = [int(node["split"][1:]), float(np.float32(node["split_condition"])), node["yes"], node["no"]]
        for c in node["children"]:
            visit(c)

    visit(tree)
    return [nodes[k] for k in range(len(nodes))]


def train_head(
    x: np.ndarray,
    y: np.ndarray,
    *,
    name: str,
    objective: str,
    base: float,
    rounds: int,
    min_child: float,
    nthread: int = 16,
    extra_params: dict | None = None,
):
    import xgboost as xgb

    t0 = time.perf_counter()
    params = dict(
        tree_method="hist",
        max_bin=64,
        nthread=nthread,
        seed=317,
        subsample=0.90,
        colsample_bytree=0.85,
        max_depth=5,
        min_child_weight=min_child,
        eta=0.09,
        reg_lambda=3.0,
        objective=objective,
        base_score=base,
    )
    if extra_params:
        params.update(extra_params)
    model = xgb.train(params, xgb.DMatrix(x, label=y, nthread=nthread), num_boost_round=rounds)
    offset = math.log(base / (1.0 - base)) if objective == "binary:logistic" else base
    print(f"[head] {name}: n={len(x)} rounds={rounds} obj={objective} wall={time.perf_counter() - t0:.2f}s", flush=True)
    return model, {
        "offset": offset,
        "trees": [export_tree(json.loads(t)) for t in model.get_dump(dump_format="json")],
    }


def _stream(path: Path, split: str):
    with gzip.open(path, "rb") as fh:
        for line in fh:
            b = json.loads(line)
            assert b["split"] == split and b["snapshots"]
            assert b["death"] == (b["endpoint"] == "death")
            assert (b["post_hp"] is None) == (b["endpoint"] == "win_only")
            yield b


def _sample(b: dict, rng: np.random.Generator):
    rows = b["snapshots"]
    first = int(phase(rows[0]) == "opening")
    if first:
        yield rows[0]
    if len(rows) > first:
        yield rows[rng.integers(first, len(rows))]


def _fold(b: dict) -> int:
    return 3 if b["split"] == "holdout" else min(2, max(0, b["panel_index"] % 10 - 6))


def _pinball(y_true: np.ndarray, y_pred: np.ndarray, q: float = 0.90) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def main() -> None:
    from scipy.special import expit
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    import xgboost as xgb

    t_all = time.perf_counter()
    formal, holdout, output = map(Path, sys.argv[1:4])
    nthread = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    output.mkdir(parents=True, exist_ok=False)

    columns: dict[str, set] = {k: set() for k in CATEGORICAL}
    support: dict[str, Counter] = defaultdict(Counter)
    hand: Counter = Counter()
    for b in _stream(formal, "formal"):
        if _fold(b):
            continue
        for key in {signature(s) for s in b["snapshots"]}:
            support[key]["total"] += 1
            support[key][b["character"]] += 1
        for s in b["snapshots"]:
            for k in columns:
                columns[k].add(s[k])
            hand.update(set(s["hand_ids"]))
    col_sorted = {k: sorted(v) for k, v in columns.items()}
    col_sorted["hand_ids"] = sorted(cid for cid, n in hand.items() if n >= 1000)

    bundle: dict = dict(
        schema=SCHEMA_V2,
        game="v0.114.0",
        vocab_hash=0x82D83FD5,
        features=NUMERIC,
        columns=col_sorted,
        support=support,
        min_support=30,
        calibration={},
    )
    rng = np.random.default_rng(12)
    rows, meta, references = [], [], []
    for path, split in ((formal, "formal"), (holdout, "holdout")):
        for b in _stream(path, split):
            for s in _sample(b, rng):
                key = signature(s)
                cnt = support.get(key, {})
                known = cnt.get("total", 0) >= bundle["min_support"] and cnt.get(s["character"], 0) > 0
                shown = known and s["enemy_hp"] is not None and s["enemy_max_hp"] is not None
                loss_t = s["hp"] - b["post_hp"] if b["post_hp"] is not None else np.nan
                if s["potions"] and b["endpoint"] == "reward" and b.get("post_potions") is not None:
                    spent_bin = float(b["post_potions"] < s["potions"])
                    spent_cnt = float(max(0, s["potions"] - b["post_potions"]))
                else:
                    spent_bin, spent_cnt = np.nan, np.nan
                if len(rows) % 1000 == 0:
                    references.append((len(rows), s))
                rows.append(np.array(vector(s, col_sorted), dtype=np.float32))
                meta.append((
                    _fold(b), phase(s), key, s["character"], s["room"], s["hp"], s["max_hp"],
                    s["potions"], b["death"], loss_t, spent_bin, spent_cnt, shown, bool(cnt),
                ))

    x = np.stack(rows)
    del rows
    print(f"[matrix] shape={x.shape} load_wall={time.perf_counter() - t_all:.2f}s", flush=True)
    f, ph, keys, roles, rooms, hp, maximum, pots, death, loss, spent, spent_cnt, known, seen = map(np.asarray, zip(*meta))
    del meta
    tr, ca = (f == 0), (f == 1)

    raw = {}
    m_death, bundle["death"] = train_head(
        x[tr], death[tr], name="death", objective="binary:logistic", base=0.01, rounds=120, min_child=9, nthread=nthread
    )
    raw["death"] = m_death.inplace_predict(x, predict_type="margin")

    loss_mask = tr & (death == 0) & np.isfinite(loss)
    m_loss, bundle["loss"] = train_head(
        x[loss_mask], loss[loss_mask], name="loss", objective="reg:squarederror", base=0.0, rounds=170, min_child=60, nthread=nthread
    )
    raw["loss"] = m_loss.inplace_predict(x, predict_type="margin")

    m_q90, bundle["loss_q90"] = train_head(
        x[loss_mask], loss[loss_mask], name="loss_q90", objective="reg:quantileerror", base=10.0, rounds=140, min_child=60,
        nthread=nthread, extra_params={"quantile_alpha": 0.90},
    )
    raw["loss_q90"] = m_q90.inplace_predict(x, predict_type="margin")

    sp_mask = tr & np.isfinite(spent)
    m_sp, bundle["spent"] = train_head(
        x[sp_mask], spent[sp_mask], name="spent", objective="binary:logistic", base=0.2, rounds=120, min_child=9, nthread=nthread
    )
    raw["spent"] = m_sp.inplace_predict(x, predict_type="margin")

    m_sc, bundle["spent_count"] = train_head(
        x[sp_mask], spent_cnt[sp_mask], name="spent_count", objective="reg:squarederror", base=0.3, rounds=140, min_child=30, nthread=nthread
    )
    raw["spent_count"] = m_sc.inplace_predict(x, predict_type="margin")

    p = np.zeros(len(x))
    for name in ("opening", "ongoing"):
        use = ca & (ph == name)
        lr = LogisticRegression(C=10.0).fit(raw["death"][use, None], death[use])
        a, b_coef = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        assert a > 0
        bundle["calibration"][name] = [a, b_coef]
        p[ph == name] = expit(a * raw["death"][ph == name] + b_coef)

    remaining = np.clip(hp - raw["loss"], 1, maximum)
    pred = hp - (1 - p) * remaining
    use_prob = expit(raw["spent"])
    pred_sc = np.clip(raw["spent_count"], np.where(pots > 0, use_prob, 0.0), pots * use_prob)
    pred_q90 = np.clip(raw["loss_q90"], -maximum.astype(np.float64), hp.astype(np.float64) - 1.0)

    # Verify exact pure-Python tree parity across ALL 5 heads
    errors_v1, errors_v2 = [], []
    for i, s in references:
        d, l, u = evaluate(bundle, s)
        ec, q90 = evaluate_extras(bundle, s)
        errors_v1.append([abs(p[i] - d), abs(pred[i] - l), abs(use_prob[i] - u) if u is not None else 0.0])
        errors_v2.append([
            abs(pred_sc[i] - ec) if ec is not None else 0.0,
            abs(pred_q90[i] - q90) if q90 is not None else 0.0,
        ])
    parity = np.max(errors_v1, axis=0).tolist()
    parity_v2 = np.max(errors_v2, axis=0).tolist()
    print(f"[parity] v1={parity} v2={parity_v2}", flush=True)
    assert parity[0] < 1e-4 and parity[1] < 0.002 and parity[2] < 1e-4, parity
    assert parity_v2[0] < 1e-3 and parity_v2[1] < 0.005, parity_v2

    def metrics(mask: np.ndarray, gate: bool = True) -> dict:
        shown = mask & known if gate else mask
        m: dict = dict(total=int(mask.sum()), covered=int(shown.sum()), deaths=int(death[shown].sum()))
        if not m["covered"]:
            return m

        def avg(a):
            return round(float(np.mean(a)), 6)

        m.update(
            pred=avg(p[shown]),
            actual=avg(death[shown]),
            brier=avg((p[shown] - death[shown]) ** 2),
            constant_brier=avg((death[tr].mean() - death[shown]) ** 2),
        )
        if 0 < m["deaths"] < m["covered"]:
            m["auc"] = round(float(roc_auc_score(death[shown], p[shown])), 5)

        valid = shown & np.isfinite(loss)
        m["hp_n"] = int(valid.sum())
        if valid.any():
            m.update(
                mae=avg(abs(pred[valid] - loss[valid])),
                bias=avg(pred[valid] - loss[valid]),
                unchanged_mae=avg(abs(loss[valid])),
            )
            surv_v = valid & (death == 0)
            if surv_v.any():
                const_q90 = float(np.quantile(loss[loss_mask], 0.90))
                m.update(
                    loss_q90_n=int(surv_v.sum()),
                    loss_q90_pred=avg(pred_q90[surv_v]),
                    loss_q90_coverage=avg(loss[surv_v] <= pred_q90[surv_v]),
                    loss_q90_pinball=round(_pinball(loss[surv_v], pred_q90[surv_v], 0.90), 6),
                    loss_q90_const_pinball=round(_pinball(loss[surv_v], np.full(int(surv_v.sum()), const_q90), 0.90), 6),
                )

        valid_sp = shown & np.isfinite(spent)
        m["potion_n"] = int(valid_sp.sum())
        if valid_sp.any():
            sc_mean_tr = float(np.nanmean(spent_cnt[tr]))
            m.update(
                potion_pred=avg(use_prob[valid_sp]),
                potion_actual=avg(spent[valid_sp]),
                potion_brier=avg((use_prob[valid_sp] - spent[valid_sp]) ** 2),
                potion_constant_brier=avg((np.nanmean(spent[tr]) - spent[valid_sp]) ** 2),
                spent_count_pred=avg(pred_sc[valid_sp]),
                spent_count_actual=avg(spent_cnt[valid_sp]),
                spent_count_mae=avg(abs(pred_sc[valid_sp] - spent_cnt[valid_sp])),
                spent_count_const_mae=avg(abs(sc_mean_tr - spent_cnt[valid_sp])),
            )
        return m

    report: dict = dict(
        schema=SCHEMA_V2,
        sample="one observation per battle per phase",
        min_support=bundle["min_support"],
        splits=[int(np.sum(f == j)) for j in range(4)],
        parity=parity,
        parity_v2=parity_v2,
        version=xgb.__version__,
        input_sha256={pth.name: hashlib.sha256(pth.read_bytes()).hexdigest() for pth in (formal, holdout)},
    )
    for split, idx in (("test", 2), ("holdout", 3)):
        groups = {}
        for name in ("opening", "ongoing"):
            mask = (f == idx) & (ph == name)
            group: dict = {
                "all": metrics(mask),
                "unseen_research_only": metrics(mask & ~seen, False),
                "not_shown_research_only": metrics(mask & ~known, False),
            }
            for dimension, arr in (("class", roles), ("room", rooms), ("lineup", keys)):
                group[dimension] = {str(k): metrics(mask & (arr == k)) for k in np.unique(arr[mask])}
            group["bins"] = {
                str(lo): metrics(mask & (p >= lo) & (p < hi))
                for lo, hi in zip([0, 0.01, 0.03, 0.15, 0.5], [0.01, 0.03, 0.15, 0.5, 1.01])
            }
            print(f"[{split}/{name}] {json.dumps(group['all'])}", flush=True)
            groups[name] = group
        report[split] = groups

    encoded = json.dumps(bundle, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
    archive = gzip.compress(encoded, compresslevel=9, mtime=0)
    report["sha256"] = hashlib.sha256(archive).hexdigest()
    report["wall_seconds"] = round(time.perf_counter() - t_all, 2)
    (output / "live_combat.json.gz").write_bytes(archive)
    (output / "live_eval.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    print(f"[DONE] sha256={report['sha256']} bytes={len(archive)} wall={report['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
