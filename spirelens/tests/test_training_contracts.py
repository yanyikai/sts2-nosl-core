"""CPU-only contracts for the audit corrections. No simulation, checkpoint updates or training."""
import gzip
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "server"), str(ROOT / "research")]

import train_radarnet_v22 as train
from radar_dataset import ACT_ENCOUNTERS, RadarFeatureBuilder, arrival_features, collate_radar_batch, load_radar_records
from radar_engine import IndependentRadarEngine
from radar_model import RadarNet, RadarNetConfig, load_radar_model_from_ckpt
from upgrade_arrival_collector import upgrade_source


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row) + "\n")


def snapshot(**kw):
    return dict(dict(character="IRONCLAD", split="train", state_id="one", hp=70, max_hp=80,
                     reached_boss=1, boss_door_hp=90, act_index=1, act_floor=4, total_floor=21,
                     act_name="HIVE", max_energy=4, combats_won=6, elites_won=2, bosses_won=1,
                     deck=[["STRIKE_IRONCLAD", 0, "", 3]], potions=[],
                     last_elite_encounter=ACT_ENCOUNTERS["HIVE"]["elites"][0]), **kw)


class RadarInputContracts(unittest.TestCase):
    def test_partition_layout_and_counterfactual_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            base = {"state_id": "a", "split": "train", "is_cf": False}
            write_rows(d / "train/a.jsonl.gz", [base, dict(base, state_id="b", is_cf=True)])
            write_rows(d / "shards/all.jsonl.gz", [base])
            write_rows(d / "val/shards/v.jsonl.gz", [{"state_id": "v"}])
            write_rows(d / "test/t.jsonl.gz", [{"state_id": "t", "split": "test"}])
            self.assertEqual([2, 1, 1], list(map(len, train.load_char_splits([d, d]))))
            self.assertEqual(load_radar_records(d, "train", include_cf=False), [base])
            write_rows(d / "test/bad.jsonl.gz", [base])
            with self.assertRaisesRegex(ValueError, "conflicts with test"):
                train.load_char_splits([d])

    def test_rejects_cross_source_conflicts_and_seed_leaks(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            write_rows(a / "x.jsonl.gz", [snapshot(seed_int=8)])
            write_rows(b / "x.jsonl.gz", [snapshot(seed_int=8, hp=62)])
            with self.assertRaisesRegex(ValueError, "conflicting state_id"):
                train.load_char_splits([a, b])
            write_rows(b / "x.jsonl.gz", [snapshot(state_id="b", seed_int=8, split="val")])
            with self.assertRaisesRegex(ValueError, "seed crosses splits"):
                train.load_char_splits([a, b])

    def test_frozen_panel_wins_across_characters_and_seed_encodings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chars = ["IRONCLAD", "SILENT"]
            for offset, ch in enumerate(chars):
                seeds = [dict(reset_int=10 + offset * 3 + i, split=name)
                         for i, name in enumerate(("train", "val", "test"))]
                write_rows(root / f"v21/data/manifests/{ch}_v21_manifest.json",
                           [dict(character=ch, seeds=seeds)])
                for dd in train.radar_data_dirs(root, root / "v22", ch)[-2:]:
                    write_rows(dd / "raw.jsonl.gz",
                               [snapshot(character=ch, seed_int=r["reset_int"], split=r["split"],
                                         state_id=dd.name + r["split"]) for r in seeds])
            # F is SILENT's frozen test seed 15. Z belongs only to legacy sources.
            write_rows(root / "data/radar_v1/old.jsonl.gz",
                       [snapshot(state_id="leak", seed="F"), snapshot(state_id="legacy", seed="Z")])
            write_rows(root / "data/v2_truth_silent/old.jsonl.gz",
                       [snapshot(state_id="held", seed_int=35, split="val", character="SILENT")])
            parts, excluded = train.load_training_splits(root, root / "v22", chars)
            self.assertEqual(excluded["IRONCLAD"], {"train": 2, "val": 0, "test": 0})
            self.assertEqual([len(rows) for rows in parts["IRONCLAD"]], [2, 2, 2])
            self.assertEqual([len(rows) for rows in parts["SILENT"]], [2, 3, 2])
            with self.assertRaisesRegex(ValueError, "conflicts with v21 manifest"):
                train.check_panel_row(snapshot(seed_int=12), {12: "test"}, "IRONCLAD", root)

    def test_preflight_refuses_to_reuse_old_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / "RadarNet_v21_IRONCLAD.pt"
            old.write_bytes(b"kept")
            with patch.object(sys, "argv", ["train", "--output-dir", tmp, "--check-data-only"]):
                with self.assertRaisesRegex(FileExistsError, "Refusing"):
                    train.main()
            self.assertEqual(old.read_bytes(), b"kept")

    def test_incomplete_warm_start_is_not_silently_accepted(self):
        with self.assertRaisesRegex(ValueError, "Incompatible warm start"):
            train.warm_start_v21_into_v22(torch.nn.Linear(4, 2), {}, torch.device("cpu"))

    def test_preflight_stops_before_training_and_accepts_new_arrival_root(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(train, "pretrain_shared_backbone_v22") as start:
            d = Path(tmp)
            rows = [snapshot(state_id=k, split=k) for k in ("train", "val", "test")]
            radar = d / "v21/data/v21_truth_ironclad"
            write_rows(radar / "shards/test.jsonl.gz", rows)
            broken = snapshot()
            del broken["max_energy"]
            write_rows(radar / "arrival_hp_dataset.jsonl", [broken])
            args = ["train", "--work-dir", tmp, "--v22-dir", str(d / "v22"), "--chars", "IRONCLAD"]
            with patch.object(sys, "argv", args), self.assertRaisesRegex(ValueError, "max_energy"):
                train.main()
            write_rows(d / "new/v21_truth_ironclad/arrival_shards/one.jsonl", rows + rows)
            with patch.object(sys, "argv", args + ["--check-data-only", "--arrival-root", str(d / "new")]):
                train.main()
            self.assertEqual(len(list(train.iter_arrival_rows([d / "new/v21_truth_ironclad"], "IRONCLAD"))), 3)
            with patch.object(sys, "argv", args + ["--check-data-only", "--skip-arrival"]):
                train.main()
            start.assert_not_called()
            self.assertFalse((d / "v22/models").exists())

    def test_collector_upgrade_retains_public_snapshot(self):
        body = """def example(f, vocab, act_snaps, split, seed_int, char_name, act_idx, S):
                        st_m, deck_cache = extract_state_dict(f, None, vocab, S, char_name)
                        dag = compute_map_dag_features(f, vocab, S)
                        act_snaps[act_idx].append({
                            "seed_int": seed_int,
                            **dag,
                        })
"""
        fields = ("max_energy", "combats_won", "elites_won", "bosses_won", "total_floor")
        fixture = {k: snapshot()[k] for k in fields}
        upgraded = upgrade_source("schema = " + json.dumps(fixture) + "\n" + body)
        env = {"extract_state_dict": lambda *_: (fixture, []), "compute_map_dag_features": lambda *_: {}}
        exec(upgraded, env)
        snapshots = {1: []}
        pr = np.zeros((1, 12), dtype=int)
        pr[0, 6] = 44
        for frame in (SimpleNamespace(pub_run=pr), SimpleNamespace(pub_run=None)):
            env["example"](frame, SimpleNamespace(name=lambda kind, i: f"{kind}.{i}"), snapshots,
                           "test", 5, "IRONCLAD", 1, {})
        first, second = snapshots[1]
        self.assertEqual({k: first[k] for k in fields}, fixture)
        self.assertEqual(first["last_elite_encounter"], "encounter.44")
        self.assertEqual(second["last_elite_encounter"], "")
        self.assertNotEqual(first["state_id"], second["state_id"])
        with self.assertRaises(ValueError):
            upgrade_source(upgraded)


class ArrivalContracts(unittest.TestCase):
    def test_raw_vs_capped_mae_and_wipe_denominators(self):
        score = train.arrival_metrics(*map(np.asarray, (
            [73, 55, 30], [100, 50, 0], [80, 80, 80], [.01, .02, .81], [0, 0, 1])))
        self.assertEqual((score["n_reached"], score["n_wipes"], score["n_above_max"]), (2, 1, 1))
        self.assertEqual(score["door_hp_mae"], 16)
        self.assertEqual(score["door_hp_mae_raw"], 16)
        self.assertEqual(score["door_hp_mae_clipped"], 6)
        self.assertTrue(score["route_wipe_both_classes"])
        for wipe in (0, 1):
            score = train.arrival_metrics(*map(np.asarray, ([75], [70], [80], [.00001], [wipe])))
            self.assertFalse(score["route_wipe_both_classes"])
            self.assertGreater(score["route_wipe_brier"], 0)
            self.assertEqual(score["door_hp_mae"], None if wipe else 5)

    def test_public_elite_history_and_actual_serving_path(self):
        state = snapshot()
        enc = {"global_f": np.arange(24, dtype=np.float32), "act_id": 2}
        idx = {name: i for i, name in enumerate(ACT_ENCOUNTERS["HIVE"]["elites"])}
        pd = np.array([.9, .2, .1])
        hp = np.array([25., 8., 12.])
        dag = {"e_rests": 2}
        expected = arrival_features(state, enc, dag, idx, {}, pd, hp)
        self.assertEqual(expected.shape, (44,))
        np.testing.assert_allclose(expected[36:39], [.15, .2, .2])
        full = arrival_features(dict(state, last_elite_encounter=""), enc, dag, idx, {}, pd, hp)
        np.testing.assert_allclose(full[36:38], [.4, .9])
        inputs = []

        def capture(batch):
            inputs.append(batch.numpy())
            return {"door_hp_frac": torch.tensor([.5]), "wipe_prob": torch.tensor([.01])}

        fake = SimpleNamespace(builder=SimpleNamespace(encode_state=lambda _: enc), device="cpu",
                               arrival_head=capture, enc_to_idx=idx, hard_normals_by_act={})
        out = IndependentRadarEngine.predict_arrival_hp_batch(
            fake, state, [dag], {"p_death": np.stack([pd * 0, pd]), "surv_mean_hp": np.stack([hp * 0, hp])}, 1)
        np.testing.assert_array_equal(inputs[0][0], expected)
        self.assertEqual(out[0]["door_hp"], 40)


class PolicyContracts(unittest.TestCase):
    def test_legacy_checkpoint_with_and_without_policy_embedding(self):
        builder = RadarFeatureBuilder(ROOT / "vocab/vocab.json", ROOT / "vocab/catalog.json")
        batch = collate_radar_batch([builder.encode_state(snapshot(potion_policy=i)) for i in (1, 2)])
        for n in (0, 3):
            cfg = RadarNetConfig(builder.n_cards, builder.n_relics, builder.n_potions, builder.n_enchants,
                                 n_potion_policies=n, n_enc_layers=0, n_dec_layers=0, d_model=32)
            meta = cfg.to_dict()
            if n == 0:
                del meta["n_potion_policies"]
            ckpt = {"model_config": meta, "model_state_dict": RadarNet(cfg).state_dict()}
            model = load_radar_model_from_ckpt(ckpt, torch.device("cpu"))
            with torch.no_grad():
                result = model(batch)["p_death"]
            torch.testing.assert_close(result[0], result[1])
            self.assertEqual(result.shape, (2, 24))

    def test_truthful_opposite_policy_order_has_no_extra_loss(self):
        class Triples(list):
            hp_ladder_pairs = strict_relic_pairs = upgrade_pairs = []
            potion_policy_triples = [(0, 1, 2)]

        def score(arm):
            zeros = torch.zeros_like(arm)
            batch = {k: zeros for k in ("surv_mean_hp", "mean_pots", "surv_p10_hp",
                                         "surv_p50_hp", "surv_p90_hp", "exp_rem_hp_frac")}
            batch.update(p_death=arm, mask=zeros + 1, surv_mask=zeros + 1, global_f=zeros + .8)
            with patch.object(train, "collate_v22", return_value=batch):
                return float(train.compute_structured_step_loss_v22(
                    lambda b: dict(b, death_logit_raw=torch.logit(b["p_death"])),
                    batch, Triples([0, 1, 2]), random.Random(42), torch.device("cpu"), 1))

        truth = torch.tensor([[.8], [.3], [.1]])
        self.assertAlmostEqual(score(truth), score(truth.flip(0)), places=6)


if __name__ == "__main__":
    unittest.main()
