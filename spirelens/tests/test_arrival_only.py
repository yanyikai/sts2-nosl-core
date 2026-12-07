"""Offline contracts for the isolated arrival replay. Never launch SpireHost or Torch."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
import collect_arrival_only as replay


# Source fixture exercises the boundaries of the patch without executing the kit.
KIT = '''schema = {"max_energy":1,"combats_won":1,"elites_won":1,"bosses_won":1,"total_floor":1}
def run_fork_deck_batch(): pass
def collect():
    if tasks:
        for item in seed_items:
            while steps < 2400:
                if terminal:
                    run_won = 1 if int(tf.result) == int(Result.WIN) else 0
                    break
                if mt != int(S["MsgType"].OBS):
                    break
                gv = f.gvals
                kind_v = int(f.kind)
                if macro:
                    st_m, deck_cache = extract_state_dict(f, deck_cache, vocab, S, char_name)
                    if selected:
                        dag = compute_map_dag_features(f, vocab, S)
                        act_snaps[act_idx].append({
                            "seed_int": seed_int,
                        })
                if anchor_slot >= 0:
                    base_st, deck_cache = extract_state_dict(f, deck_cache, vocab, S, char_name)
                    base_sid = f"v21_{seed_int}"
                    results = run_fork_deck_batch()
                    records.extend(rec_templates)
                act = choose_actions_rpc(m, [f], [hist], [cyc], gpu_conn, timers)[0]
    tmp = out_path.with_suffix(".tmp")
    write_truth(tmp)
    if arrival_shard_path_str and arrival_rows:
        write_arrival()
    arr_out = out_dir / "arrival_hp_dataset.jsonl"
'''


class ReplayContracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.seeds = [{"reset_int": 7, "split": "train", "seed": "0000000007"}]
        self.row = dict(state_id="arrival_IRONCLAD_7_0_0", character="IRONCLAD", seed_int=7,
                        split="train", act_index=0, act_floor=3, act_name="OVERGROWTH",
                        hp=71, max_hp=80, deck=[["BASH", 0, "", 1]], last_elite_encounter="",
                        total_floor=3, max_energy=3, combats_won=1, elites_won=0, bosses_won=0,
                        reached_boss=1, boss_door_hp=87, act_won=1, run_won=0)

    def write(self, rows, **changes):
        folder = self.root / "arrival_shards"
        folder.mkdir(exist_ok=True)
        raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
        (folder / "v21_arr_0000.jsonl").write_bytes(raw)
        (self.root / "arrival_hp_dataset.jsonl").write_bytes(raw)
        summary = dict(character="IRONCLAD", n_seeds=1, n_errors=0,
                       new_fights=0, new_records=0, total_arrival_rows=len(rows))
        (self.root / "collection_summary.json").write_text(json.dumps({**summary, **changes}))
        return raw

    def test_patch_preserves_policy_and_refuses_layout_drift(self):
        src = replay.arrival_source(KIT)
        self.assertIn("base_st, deck_cache = extract_state_dict(", src)
        self.assertIn("act = choose_actions_rpc(m, [f], [hist], [cyc], gpu_conn, timers)[0]", src)
        self.assertIn("TerminalReason.DEATH", src)
        self.assertIn("missing public run observation", src)
        self.assertNotIn("results = run_fork_deck_batch", src)
        self.assertNotIn("write_truth", src)
        self.assertIn("write_arrival", src)
        for changed in (src, KIT.replace("base_sid", "new_id"), KIT + "run_fork_deck_batch()"):
            with self.assertRaises(ValueError):
                replay.arrival_source(changed)

    def test_manifest_rejects_collisions_and_reassigned_splits(self):
        folder = self.root / "data/manifests"
        folder.mkdir(parents=True)
        seeds = {}
        for i, char in enumerate(replay.CHARS, 1):
            alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            rows = [dict(reset_int=i + offset, seed=alphabet[i + offset], split=split)
                    for offset, split in ((0, "train"), (6, "val"), (12, "test"))]
            seeds[char] = rows
            doc = dict(character=char, seeds=rows, n_train=1, n_val=1, n_test=1, n_total=3)
            file = folder / f"{char}_v21_manifest.json"
            file.write_text(json.dumps(doc))
        digest = hashlib.sha256(json.dumps(seeds, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        with patch.object(replay, "MANIFEST_SHA256", digest):
            self.assertEqual(replay.manifests(self.root), seeds)
            doc["seeds"][0]["split"], doc["seeds"][2]["split"] = "test", "train"
            file.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, "audited snapshot"):
                replay.manifests(self.root)
            doc["seeds"][0].update(reset_int=1, seed="1")
            file.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                replay.manifests(self.root)

    def test_repeated_floor_and_above_snapshot_hp_are_valid(self):
        second = dict(self.row, state_id="arrival_IRONCLAD_7_0_1")
        raw = self.write([self.row, second])
        stats = replay.validate(self.root, "IRONCLAD", self.seeds)
        self.assertEqual(stats["sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(stats["rows"], {"train": 2})
        for change in (dict(state_id=self.row["state_id"]), dict(split="test"),
                       dict(seed_int=8), dict(boss_door_hp=70), dict(last_elite_encounter=None)):
            self.write([self.row, {**second, **change}])
            with self.assertRaises(ValueError):
                replay.validate(self.root, "IRONCLAD", self.seeds)

    def test_empty_incomplete_or_contaminated_results_are_rejected(self):
        for rows, changes in (([], {}), ([self.row], {"new_fights": 1}), ([self.row], {"n_errors": 1})):
            self.write(rows, **changes)
            with self.assertRaises(ValueError):
                replay.validate(self.root, "IRONCLAD", self.seeds)
        self.write([self.row])
        (self.root / "arrival_hp_dataset.jsonl").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "merge mismatch"):
            replay.validate(self.root, "IRONCLAD", self.seeds)

    def test_smoke_uses_only_train_and_failed_work_is_never_published(self):
        (self.root / "kit").mkdir()
        (self.root / "kit/collect_v21_truth_gpu.py").write_text(KIT)
        selected = [{"split": "test", "reset_int": 42}, *self.seeds]
        output = self.root / "run"
        args = ["driver", "--v21", str(self.root), "--out-dir", str(output),
                "--char", "IRONCLAD", "--limit", "1"]
        with (patch.object(sys, "argv", args), patch.object(replay, "manifests", return_value={"IRONCLAD": selected}),
              patch.object(replay.subprocess, "run", side_effect=RuntimeError("stopped")) as run):
            with self.assertRaisesRegex(RuntimeError, "stopped"):
                replay.main()
            self.assertEqual(json.loads((output / "IRONCLAD_selection.json").read_bytes())["seeds"], self.seeds)
            self.assertFalse((output / "v21_truth_ironclad").exists())
            self.assertFalse((output / "verified.json").exists())
            with self.assertRaises(FileExistsError):
                replay.main()
            run.assert_called_once()


if __name__ == "__main__":
    unittest.main()
