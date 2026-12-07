"""Offline tests for CPU collector patching, shard normalization and publication."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "research")]
from test_arrival_only import KIT
import collect_arrival_cpu as cpu
import verify_arrivals as verify


CPU_KIT = KIT.replace("choose_actions_rpc(m, [f], [hist], [cyc], gpu_conn, timers)",
                      "choose_actions(m, [f], [hist], [cyc])") + '''
def bf16():
    with torch.autocast("cpu", dtype=torch.bfloat16):
        pass
    done_shards = 0
    summary = {
        "new_fights": tot_fights,
    }
'''


class CpuReplayTests(unittest.TestCase):
    def test_job_rechecks_complete_non_smoke_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "kit").mkdir()
            (root / "kit/collect_v21_truth.py").write_text(CPU_KIT)
            path = root / "v21_truth_silent"
            path.mkdir()
            seeds = [{"split": s, "reset_int": i} for i, s in enumerate(["test", "train", "val"])]
            (path / "selection.json").write_text(json.dumps({"character": "SILENT", "seeds": seeds}))
            data = cpu.cpu_source(CPU_KIT).encode()
            (path / "arrival_cpu.py").write_bytes(data)
            result = {"n_seeds": 3, "sha256": "abc", "rows": {s["split"]: 1 for s in seeds}}
            meta = dict(result, manifest_sha256=cpu.MANIFEST_SHA256, character="SILENT",
                        collector_sha256=cpu.hashlib.sha256(data).hexdigest(), train_only_smoke=False,
                        dtype="bfloat16", device="cpu")
            with (patch.object(verify, "manifests", return_value={"SILENT": seeds}),
                  patch.object(verify, "validate", return_value=result)):
                (path / "verified.json").write_text(json.dumps(meta))
                self.assertEqual(verify.verify(root, root)["SILENT"], result)
                for change in ({"train_only_smoke": True}, {"sha256": "xyz"}, {"collector_sha256": "stale"}):
                    (path / "verified.json").write_text(json.dumps(dict(meta, **change)))
                    with self.assertRaises(ValueError):
                        verify.verify(root, root)

    def test_cpu_source_preserves_bf16_and_policy(self):
        patched = cpu.cpu_source(CPU_KIT)
        self.assertIn('torch.autocast("cpu", dtype=torch.bfloat16)', patched)
        self.assertIn("act = choose_actions(m, [f], [hist], [cyc])[0]", patched)
        self.assertNotIn("choose_actions_rpc", patched)
        self.assertNotIn("results = run_fork_deck_batch", patched)
        self.assertIn('"n_errors": n_errors,', patched)
        with self.assertRaises(ValueError):
            cpu.cpu_source(KIT)

    def test_non_divisible_multi_seed_batches(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            shards = work / "arrival_shards"
            shards.mkdir()
            seeds = [{"reset_int": i} for i in (9, 2, 7)]
            lines = [json.dumps({"seed_int": i}).encode() + b"\n" for i in (9, 2, 7)]
            (shards / "v21_arr_0000.jsonl").write_bytes(lines[0] * 2 + lines[1])
            (shards / "v21_arr_0001.jsonl").write_bytes(lines[2])
            cpu.expand_batches(work, seeds, 2)
            self.assertEqual([p.read_bytes() for p in sorted(shards.glob("*.jsonl"))],
                             [lines[0] * 2, lines[1], lines[2]])

    def test_character_publication_is_independent_and_smoke_is_train_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "kit").mkdir()
            (root / "kit/collect_v21_truth.py").write_text(CPU_KIT)
            out = root / "arrival"
            seeds = [{"split": s, "reset_int": i} for i, s in enumerate(["test", "val"] + ["train"] * 5)]
            argv = ["cpu", "--v21", str(root), "--out-dir", str(out), "--char", "SILENT", "IRONCLAD",
                    "--workers", "50", "--shard-size", "1", "--limit", "4"]
            with (patch.object(cpu, "manifests", return_value={"SILENT": seeds, "IRONCLAD": seeds}),
                  patch.object(sys, "argv", argv), patch.object(cpu.subprocess, "run") as run, patch("builtins.print"),
                  patch.object(cpu, "validate", return_value={"n_seeds": 4, "rows": {"train": 7}})):
                cpu.main()
                for ch in ("ironclad", "silent"):
                    folder = out / f"v21_truth_{ch}"
                    audit = json.loads((folder / "verified.json").read_bytes())
                    self.assertTrue(audit["train_only_smoke"])
                    self.assertEqual(audit["character"], ch.upper())
                    self.assertEqual(json.loads((folder / "selection.json").read_bytes())["seeds"], seeds[2:6])
                with self.assertRaises(FileExistsError):
                    cpu.main()
                self.assertEqual(run.call_count, 2)
                self.assertEqual(run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")


if __name__ == "__main__":
    unittest.main()
