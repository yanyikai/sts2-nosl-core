"""Bind training to the complete six-character CPU replay, even after a restart."""
import argparse
import hashlib
import json
from pathlib import Path

from collect_arrival_cpu import cpu_source
from collect_arrival_only import MANIFEST_SHA256, manifests, validate


def verify(v21: Path, root: Path):
    expected = manifests(v21)
    source = cpu_source((v21 / "kit/collect_v21_truth.py").read_text(encoding="utf-8-sig"))
    digest = hashlib.sha256(source.encode()).hexdigest()
    results = {}
    for ch, seeds in expected.items():
        folder = root / f"v21_truth_{ch.lower()}"
        meta = json.loads((folder / "verified.json").read_bytes())
        if (meta["character"] != ch or meta["train_only_smoke"] is not False
                or meta["manifest_sha256"] != MANIFEST_SHA256 or meta["collector_sha256"] != digest
                or meta["device"] != "cpu" or meta["dtype"] != "bfloat16"
                or (folder / "arrival_cpu.py").read_bytes() != source.encode()
                or json.loads((folder / "selection.json").read_bytes()) != {"character": ch, "seeds": seeds}):
            raise ValueError(f"{ch}: incomplete replay or unexpected collector")
        actual = validate(folder, ch, seeds)
        if any(meta[k] != v for k, v in actual.items()) or set(actual["rows"]) != {"train", "val", "test"}:
            raise ValueError(f"{ch}: arrival data no longer matches its publication")
        results[ch] = actual
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v21", required=True, type=Path)
    parser.add_argument("--arrival-root", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.v21, args.arrival_root), indent=2))
