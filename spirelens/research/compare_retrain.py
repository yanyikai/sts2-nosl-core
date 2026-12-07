"""Score two frozen six-character bundles on the same test rows in FP32.

Each arrival head gets its companion RadarNet's predictions. No fitting, temperature
search or simulation. The comparison measures raw model outputs, before UI rules.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import train_radarnet_v22 as train
from radar_model import load_radar_model_from_ckpt


CHARS = ["IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL"]
MODELS = ("old", "new")


def fingerprint(rows):
    h = hashlib.sha256()
    for row in rows:
        h.update(json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n")
    return h.hexdigest()


def load_bundle(root, ch, device):
    files = [root / f"{prefix}_v21_{ch}.pt" for prefix in ("RadarNet", "ArrivalHPHead")]
    radar, head = [torch.load(p, map_location="cpu", weights_only=True) for p in files]
    if radar["character"] != ch or head["character"] != ch:
        raise ValueError(f"{root}: checkpoint character mismatch for {ch}")
    if radar["potion_policies"] != ["nopot", "natural", "all_in"]:
        raise ValueError(f"{root}: wrong potion policy order")
    hard = radar["hard_normals_by_act"]
    order = list(train.ENCOUNTERS_24) + [e for act in train.ACT_NAMES for e in hard[act]]
    if order != radar["encounters"] or len(set(order)) != 36:
        raise ValueError(f"{root}: wrong encounter order")
    model = load_radar_model_from_ckpt(radar, device)
    ah = train.ArrivalHPHead(in_dim=head["in_dim"], hidden=head["hidden"]).to(device)
    ah.load_state_dict(head["model_state_dict"])
    return model.eval(), ah.eval(), hard, order, {p.name: train.file_sha256(p) for p in files}


@torch.inference_mode()
def predict(bundle, encoded, device, arrival=None):
    model, head, hard, order, _ = bundle
    enc_idx = {e: i for i, e in enumerate(order)}
    parts = []
    for start in range(0, len(encoded), 256):
        xs = encoded[start:start + 256]
        batch = {k: v.to(device) for k, v in train.collate_v22(xs).items()}
        out = model(batch)
        pred = {k: out[k].cpu().numpy() for k in ("p_death", "surv_mean_hp", "surv_p90_hp")}
        if arrival is not None:
            features = np.stack([
                train.arrival_features(row, xs[i], row, enc_idx, hard,
                                       pred["p_death"][i], pred["surv_mean_hp"][i])
                for i, row in enumerate(arrival[start:start + len(xs)])
            ])
            out = head(torch.from_numpy(features).to(device))
            pred = {k: out[k].cpu().numpy() for k in ("door_hp_frac", "wipe_prob")}
        if any(not np.isfinite(v).all() for v in pred.values()):
            raise ValueError("non-finite prediction")
        parts.append(pred)
    return {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}


def paired_cells(rows, enc_idx):
    """Align the three arms at the same group, encounter and valid rollout indices."""
    groups = {}
    for i, row in enumerate(rows):
        if row.get("potion_policy_group_id") is None:
            continue
        group = groups.setdefault(row["potion_policy_group_id"], {})
        policy = row["potion_policy"]
        if policy in group:
            raise ValueError("duplicate arm in potion panel")
        group[policy] = i
    found = []
    for group in groups.values():
        if set(group) != {0, 1, 2}:
            raise ValueError("incomplete potion group")
        arms = [rows[group[k]] for k in range(3)]
        if len({(r["character"], r["seed_int"], r["hp"], tuple(sorted(r["targets"]))) for r in arms}) != 1:
            raise ValueError("mismatched potion arms")
        for enemy in arms[1]["targets"]:
            outcomes = np.array([r["targets"][enemy]["outcome_k"] for r in arms])
            valid = np.isin(outcomes, [1, 2]).all(axis=0)
            if not valid.any():
                raise ValueError("no matched terminal outcomes in test cell")
            deaths = (outcomes[:, valid] == 2).mean(axis=1)
            found.append((group[1], group[2], enc_idx[enemy], deaths[1], deaths[2],
                          int(valid.sum()), int((~valid).sum()), arms[1]["seed_int"]))
    if not found:
        raise ValueError("empty potion test panel")
    return tuple(np.asarray(x) for x in zip(*found))


def paired_change(new_minus_old, seeds):
    """Observation-weighted change, normal approximation with clustered standard error."""
    n = len(new_minus_old)
    if not n:
        return {"n": 0, "clusters": 0, "change": None, "ci95": None}
    avg = float(np.mean(new_minus_old, dtype=np.float64))
    _, groups = np.unique(seeds, return_inverse=True)
    sums = np.bincount(groups, weights=new_minus_old.astype(float) - avg)
    g = len(sums)
    ci = None
    if g > 1:
        margin = 1.96 * np.sqrt(g / (g - 1) * (sums @ sums)) / n
        ci = [float(avg - margin), float(avg + margin)]
    return {"n": n, "clusters": g, "change": avg, "ci95": ci}


def death_metrics(pred, truth):
    return {"n": len(pred), "death_mae": float(np.mean(abs(pred - truth))),
            "death_cell_mse": float(np.mean((pred - truth) ** 2)),
            "death_ece": train.compute_ece(pred, truth), "death_mean": float(pred.mean())}


def score(data):
    ns, ai = data["natural"], data["allin"]
    delta = ai - ns
    changed = delta != 0
    seeds = data["potion_seed"]
    low = data["low_hp"]
    reached = data["wipe"] == 0
    report = {
        "potion": {"cells": len(delta), "seeds": len(np.unique(seeds)),
                   "valid_matched_repeats": int(data["valid"].sum()),
                   "dropped_repeat_indices": int(data["dropped"].sum()),
                   "natural_death": float(ns.mean()), "allin_death": float(ai.mean()),
                   "increase": int((delta > 0).sum()), "tie": int((delta == 0).sum()),
                   "decrease": int((delta < 0).sum()), "zero_delta_mae": float(abs(delta).mean())},
        "arrival": {"rows": len(reached), "seeds": len(np.unique(data["arrival_seed"]))},
    }
    errors = {}
    for tag in MODELS:
        pred_ns = data[tag + "_natural"]
        pred_delta = data[tag + "_allin"] - pred_ns
        hp = data[tag + "_hp"]
        wipe = data[tag + "_wipe"]
        pd = data[tag + "_death"]
        y = data["death"]
        errors[tag] = {
            "door_hp_mae_raw": abs(hp[reached] - data["raw"][reached]),
            "route_wipe_brier": (wipe - data["wipe"]) ** 2,
            "natural_death_mae": abs(pred_ns - ns),
            "delta_death_mae": abs(pred_delta - delta),
            "overall_death_mae": abs(pd - y),
        }
        report[tag] = {
            "overall": {**death_metrics(pd, y), "survivor_cells": len(data["surv"]),
                        "surv_loss_mae": float(abs(data[tag + "_surv"] - data["surv"]).mean()),
                        "low_hp_cells": int(low.sum()),
                        "raw_p90_ge_hp": int((data[tag + "_p90"][low] >= data["hp"][low]).sum())},
            "natural": death_metrics(pred_ns, ns),
            "allin_minus_natural": {
                "mae": float(errors[tag]["delta_death_mae"].mean()),
                "mean": float(pred_delta.mean()),
                "pearson": train.safe_pearson(pred_delta, delta) if len(delta) >= 3
                and np.std(delta) >= 1e-8 and np.std(pred_delta) >= 1e-8 else None,
                "direction_n": int(changed.sum()),
                "direction_accuracy": float(np.mean(np.sign(pred_delta[changed]) == np.sign(delta[changed])))
                if changed.any() else None,
            },
            "arrival": train.arrival_metrics(hp, data["raw"], data["max_hp"], wipe, data["wipe"]),
        }
    clusters = {"door_hp_mae_raw": data["arrival_seed"][reached],
                "route_wipe_brier": data["arrival_seed"], "overall_death_mae": data["radar_seed"],
                "natural_death_mae": seeds, "delta_death_mae": seeds}
    report["new_minus_old"] = {
        k: paired_change(errors["new"][k] - errors["old"][k], group) for k, group in clusters.items()
    }
    return report


def evaluate(ch, rows, arrival, builder, bundles, device):
    hard, order = bundles["old"][2:4]
    if (hard, order) != bundles["new"][2:4]:
        raise ValueError("old and new bundles disagree on encounters")
    if not rows or not arrival or any(r["split"] != "test" for part in (rows, arrival) for r in part):
        raise ValueError(f"{ch}: expected non-empty test data only")
    ds = train.RadarDatasetV22(rows, builder, set(), order)
    encoded = [builder.encode_state(r) for r in arrival]
    nat, ai, col, ns, allin, valid, dropped, seeds = paired_cells(rows, ds.enc_to_idx)
    def targets(key):
        return np.stack([t[key] for t in ds.targets])
    mask, surv = targets("mask") > 0, targets("surv_mask") > 0
    ix = np.nonzero(mask)[0]
    data = {
        "death": targets("p_death")[mask], "surv": targets("surv_mean_hp")[surv],
        "hp": np.array([r["hp"] for r in rows])[ix],
        "radar_seed": np.array([train.seed_key(r) for r in rows])[ix],
        "natural": ns, "allin": allin, "potion_seed": seeds, "valid": valid, "dropped": dropped,
        "arrival_seed": np.array([r["seed_int"] for r in arrival]),
        "max_hp": np.array([r["max_hp"] for r in arrival]),
        "raw": np.array([r["boss_door_hp"] for r in arrival]),
        "wipe": np.array([1 - r["reached_boss"] for r in arrival]),
    }
    data["low_hp"] = data["hp"] <= 35
    for tag, bundle in bundles.items():
        p = predict(bundle, ds.encoded, device)
        a = predict(bundle, encoded, device, arrival)
        data.update({
            tag + "_death": p["p_death"][mask], tag + "_surv": p["surv_mean_hp"][surv],
            tag + "_p90": p["surv_p90_hp"][mask], tag + "_natural": p["p_death"][nat, col],
            tag + "_allin": p["p_death"][ai, col],
            tag + "_hp": np.clip(a["door_hp_frac"] * data["max_hp"], 1, data["max_hp"]),
            tag + "_wipe": a["wipe_prob"],
        })
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("work-dir", "vocab-dir", "arrival-root", "old-models", "new-models", "output"):
        ap.add_argument("--" + name, required=True, type=Path)
    ap.add_argument("--v22-dir", type=Path)
    ap.add_argument("--chars", default=",".join(CHARS))
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    chars = [s.strip().upper() for s in args.chars.split(",")]
    if len(set(chars)) != len(chars) or not set(chars) <= set(CHARS):
        ap.error("expected distinct supported characters")
    if args.output.exists() or args.old_models.resolve() == args.new_models.resolve():
        ap.error("expected a fresh output path and two distinct model directories")
    device = torch.device(args.device)
    torch.set_float32_matmul_precision("highest")
    vocab, catalog = [args.vocab_dir / name for name in ("vocab.json", "catalog.json")]
    builder = train.RadarFeatureBuilder(vocab, catalog, train.CARD_STATIC_DIM_V21,
                                        train.RELIC_STATIC_DIM_V21, train.POTION_STATIC_DIM_V21)
    parts, excluded = train.load_training_splits(args.work_dir, args.v22_dir or args.work_dir / "v22", CHARS)
    tests = {ch: parts[ch][2] for ch in chars}
    del parts
    result = {
        "split": "test", "device": str(device), "precision": "fp32", "excluded_legacy": excluded,
        "sha256": {p.name: train.file_sha256(p) for p in (vocab, catalog)},
        "method": "Raw calibrated checkpoints. Pooled metrics weight cells or arrival rows equally. "
                  "Potion arms use common terminal indices. Direction excludes observed ties. "
                  "CI95 uses seed-clustered normal approximation. Low HP is <=35, before UI correction.",
        "characters": {},
    }
    pooled = []
    for ch in chars:
        panel = train.panel_splits(args.work_dir / "v21", ch)
        arrival = [r for r in train.iter_arrival_rows([args.arrival_root / f"v21_truth_{ch.lower()}"],
                                                      ch, expected=panel) if r["split"] == "test"]
        bundles = {tag: load_bundle(root, ch, device)
                   for tag, root in zip(MODELS, (args.old_models, args.new_models))}
        data = evaluate(ch, tests[ch], arrival, builder, bundles, device)
        pooled.append(data)
        result["characters"][ch] = {
            "sha256": {"radar_test": fingerprint(tests[ch]), "arrival_test": fingerprint(arrival),
                       **{k: v[-1] for k, v in bundles.items()}},
            "radar_rows": len(tests[ch]), **score(data),
        }
        print(f"[PAIRED {ch}] {len(data['death'])} radar cells, {len(arrival)} arrival observations", flush=True)
    result["pooled"] = score({k: np.concatenate([d[k] for d in pooled]) for k in pooled[0]})
    body = json.dumps(result, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as fp:
        fp.write(body + "\n")
    print(f"[PAIRED] {args.output} sha256={train.file_sha256(args.output)}")


if __name__ == "__main__":
    main()
