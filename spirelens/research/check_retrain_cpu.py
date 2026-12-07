"""Replay the raw-model gates for both checkpoint sets on identical CPU test rows."""
import argparse
import json
from pathlib import Path

import torch

import compare_retrain as paired
import train_radarnet_v22 as train


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--vocab-dir", type=Path, required=True)
    ap.add_argument("--new-models", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    device = torch.device("cpu")
    torch.set_num_threads(2)
    splits, excluded = train.load_training_splits(args.work_dir, args.work_dir / "v22", paired.CHARS)
    tests = {ch: parts[2] for ch, parts in splits.items()}
    del splits
    builder = train.RadarFeatureBuilder(
        args.vocab_dir / "vocab.json", args.vocab_dir / "catalog.json", train.CARD_STATIC_DIM_V21,
        train.RELIC_STATIC_DIM_V21, train.POTION_STATIC_DIM_V21)
    strict = train.build_strict_dom_upgrades(builder)
    report = {"device": "cpu", "precision": "fp32", "threads": torch.get_num_threads(),
              "torch": str(torch.__version__), "excluded_legacy": excluded, "characters": {}}
    for ch, rows in tests.items():
        result = {"radar_test": paired.fingerprint(rows)}
        order = None
        for tag, model_dir in (("old", args.work_dir / "v22/models"), ("new", args.new_models)):
            model, _, _, enc, hashes = paired.load_bundle(model_dir, ch, device)
            if order is None:
                order = enc
                dataset = train.RadarDatasetV22(rows, builder, strict, encounters=enc)
            elif order != enc:
                raise ValueError(f"{ch}: inconsistent encounter order")
            gates = train.evaluate_bare_model_gates_v22(model, dataset, builder, enc, enc[24:], device)
            result[tag] = {"sha256": hashes, **gates}
            print(ch, tag, gates["d2_split_invariance"], gates["d1_hp_mono"], flush=True)
        report["characters"][ch] = result
    body = json.dumps(report, allow_nan=False, indent=2)
    with args.output.open("x", encoding="utf-8") as fp:
        fp.write(body + "\n")


if __name__ == "__main__":
    main()
