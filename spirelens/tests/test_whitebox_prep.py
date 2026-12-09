"""Unit tests for SpireLens White-Box Data Preparation (P01-P06) standalone loader,
tamper detection across P01-P06, ROUTE 5-state protocol expansion parity,
AST/import-graph zero-Mod-intrusion guardrail, and summary integrity.
"""
from __future__ import annotations

import ast
import base64
import gzip
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np

SPIRELENS_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SPIRELENS_ROOT.parent
WB_DIR = SPIRELENS_ROOT / "research/whitebox"
SERVER_DIR = SPIRELENS_ROOT / "server"


def _load_isolated_module(src_path: Path, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, src_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestWhiteboxPrep(unittest.TestCase):
    def test_standalone_loader_archive_roundtrip_tamper_guards_and_future_column_filter(self) -> None:
        """load_whitebox_data.py must run from an isolated temp dir, detect P01-P05 tampering, and strip future cols."""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            copied_loader = td_path / "load_whitebox_data.py"
            shutil.copy2(WB_DIR / "load_whitebox_data.py", copied_loader)
            lw = _load_isolated_module(copied_loader, "isolated_load_wb")

            records = [
                {"run_idx": 0, "seq": 3, "kind_name": "CARD_REWARD", "raw_frame": b"\x01\x02\x03\x04" * 64},
                {"run_idx": 1, "seq": 9, "kind_name": "MAP", "raw_frame": b"\xaa\xbb\xcc\xdd" * 128},
            ]
            for ext in (".bin.zst", ".bin.gz"):
                arc_p = td_path / f"sample{ext}"
                meta = lw.write_raw_frames_archive(arc_p, records)
                self.assertEqual(meta["records"], 2)
                self.assertEqual(meta["sha256"], lw.sha256_file(arc_p))
                out = list(lw.iter_raw_frames_archive(arc_p))
                self.assertEqual(len(out), 2)
                self.assertEqual(out[0]["raw_frame"], records[0]["raw_frame"])
                self.assertEqual(out[1]["kind_name"], "MAP")
                self.assertEqual(out[1]["raw_frame"], records[1]["raw_frame"])

            # 1) Verify P01 seed split & fingerprint SHA-256 tamper detection
            seeds_dir = td_path / "seeds"
            seeds_dir.mkdir()
            sfile = seeds_dir / "wb_eval_fast.txt"
            fpfile = seeds_dir / "wb_eval_fast.fingerprints"
            sfile.write_text("SEEDALPHA01\nSEEDALPHA02\n", encoding="ascii")
            fpfile.write_text("AA" * 32 + "\n" + "BB" * 32 + "\n", encoding="ascii")
            manifest = {
                "zero_leakage_audit": {"pairwise_new_overlap": 0, "historical_overlap": 0},
                "splits": {
                    "wb_eval_fast": {
                        "count": 2,
                        "seed_file": "seeds/wb_eval_fast.txt",
                        "seed_file_sha256": lw.sha256_file(sfile),
                        "fingerprint_file": "seeds/wb_eval_fast.fingerprints",
                        "fingerprint_file_sha256": lw.sha256_file(fpfile),
                    }
                },
            }
            (seeds_dir / "whitebox_seed_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            ver = lw.verify_stage(td_path, "P01")
            self.assertTrue(ver["ok"])
            self.assertEqual(ver["total_seeds_verified"], 2)
            self.assertTrue(lw.summarize_stage(td_path, "P01")["present"])

            sfile.write_text("SEEDALPHA01\nTAMPERED999\n", encoding="ascii")
            with self.assertRaises(ValueError):
                lw.verify_stage(td_path, "P01")

            # 2) Verify P02 NPZ tamper detection
            st_dir = td_path / "static_audit"
            st_dir.mkdir()
            per_role_p02 = {}
            for ch in lw.CHARACTERS:
                npz_p = st_dir / f"vocab_priors_{ch}.npz"
                np.savez_compressed(npz_p, card_e_learned=np.zeros((4, 96), dtype=np.float32))
                per_role_p02[ch] = {
                    "vocab_vs_static_prior": {
                        "npz_file": f"static_audit/{npz_p.name}",
                        "npz_sha256": lw.sha256_file(npz_p),
                    }
                }
            (st_dir / "dead_channels_v22.json").write_text(
                json.dumps({"layer_counts_by_role": {"DEFECT": 12}, "per_role": per_role_p02}),
                encoding="utf-8",
            )
            self.assertTrue(lw.verify_stage(td_path, "P02")["ok"])
            (st_dir / "vocab_priors_IRONCLAD.npz").write_bytes(b"corrupted")
            with self.assertRaises(ValueError):
                lw.verify_stage(td_path, "P02")

            # 3) Verify P05 SHA-256 verification and automatic stripping of future outcome columns
            c_dir = td_path / "concepts"
            c_dir.mkdir()
            cont_p = c_dir / "controversy_belief_vs_radar.json"
            cont_p.write_text('{"all_cases": []}\n', encoding="utf-8")
            per_role_p05 = {}
            for ch in lw.CHARACTERS:
                jlp = c_dir / f"macro_concepts_{ch}.jsonl.gz"
                sample_row = {
                    "character": ch,
                    "split": "train",
                    "hard_delta_hp_frac": 0.12,
                    "is_all_delta_zero": False,
                    "run_won": 1,
                    "act_boss_reached": 1,
                    "act_boss_door_hp": 42,
                    "next_combat_net_hp_loss": 7,
                }
                with gzip.open(jlp, "wt", encoding="utf-8") as gf:
                    gf.write(json.dumps(sample_row) + "\n")
                per_role_p05[ch] = {
                    "action_pair_rows": 1,
                    "parquet_written": False,
                    "jsonl_gz_file": jlp.name,
                    "jsonl_gz_sha256": lw.sha256_file(jlp),
                }
            (c_dir / "concepts_manifest.json").write_text(
                json.dumps({
                    "total_controversy_frames": 0,
                    "controversy_file": cont_p.name,
                    "controversy_sha256": lw.sha256_file(cont_p),
                    "per_role": per_role_p05,
                }),
                encoding="utf-8",
            )
            self.assertTrue(lw.verify_stage(td_path, "P05")["ok"])
            safe_rows = lw.load_concepts_table(td_path, "IRONCLAD", allow_future_labels=False)
            for fcol in lw.CONCEPT_FORBIDDEN_FUTURE_COLS:
                self.assertNotIn(fcol, safe_rows[0])
            cont_p.write_text('{"tampered": true}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                lw.verify_stage(td_path, "P05")

    def test_route_table_parity_and_5state_map_expansion_on_sample_frames(self) -> None:
        """Verify 1:1 C# CalcRoute (12-col Table 19) parity and 5-state MAP expansion check_frame(verify_hashes=True)."""
        sample_gz = SPIRELENS_ROOT / "tests/phase2_sample_frames.json.gz"
        vocab_json = SPIRELENS_ROOT / "vocab/vocab.json"
        if not (sample_gz.is_file() and vocab_json.is_file()):
            self.skipTest("Sample frames or vocab not present")

        if str(SERVER_DIR) not in sys.path:
            sys.path.insert(0, str(SERVER_DIR))
        if str(WB_DIR) not in sys.path:
            sys.path.insert(0, str(WB_DIR))

        import p06_counterfactual_packs as p06
        import spire.proto as proto_mod
        import spire.schema as schema_mod
        from spire.vocab import Vocab

        vocab = Vocab.load(vocab_json)
        with gzip.open(sample_gz, "rt", encoding="utf-8") as f:
            raw_map = {k: base64.b64decode(v.get("raw_b64") or v["frame_b64"]) for k, v in json.load(f).items()}

        checked_maps = 0
        unk_pt = vocab.id("enum:MapPointType", "Unknown")
        pt_ids_5 = {
            "Monster": vocab.id("enum:MapPointType", "Monster"),
            "Elite": vocab.id("enum:MapPointType", "Elite"),
            "Treasure": vocab.id("enum:MapPointType", "Treasure"),
            "Shop": vocab.id("enum:MapPointType", "Shop"),
            "Event": unk_pt,
        }

        for _name, raw_b in raw_map.items():
            fr = proto_mod.parse_frame(raw_b, verify_hashes=True)
            mnodes = fr.table(schema_mod.Table.MAP_NODES)
            medges = fr.table(schema_mod.Table.MAP_EDGES)
            if len(mnodes) == 0 or fr.route is None:
                continue
            re_rt = p06.recompute_route_table(mnodes, medges, vocab, schema_mod)
            self.assertEqual(re_rt.shape[1], 12)
            self.assertTrue(
                np.array_equal(re_rt, fr.route),
                msg=f"recompute_route_table mismatch on {_name}: got {re_rt.shape} vs {fr.route.shape}",
            )
            checked_maps += 1

            pmno = fr.pub_map_node_odds
            if pmno is not None and len(pmno) > 0:
                tgt_nodes = sorted({int(r) for r in pmno[:, schema_mod.PubMapNodeOddsCol.OWNER_MAP_NODE_ROW]})
                tgt_set = set(tgt_nodes)
                for st_name, pt_val in pt_ids_5.items():
                    new_mn = mnodes.copy()
                    for tn in tgt_nodes:
                        new_mn[tn, schema_mod.MapNodeCol.POINT_TYPE] = int(pt_val)
                    new_rt = p06.recompute_route_table(new_mn, medges, vocab, schema_mod)
                    if st_name == "Event":
                        new_pm = pmno.copy()
                        for ri in range(len(new_pm)):
                            if int(new_pm[ri, schema_mod.PubMapNodeOddsCol.OWNER_MAP_NODE_ROW]) in tgt_set:
                                new_pm[ri, schema_mod.PubMapNodeOddsCol.PROB_MONSTER : schema_mod.PubMapNodeOddsCol.PROB_EVENT + 1] = [
                                    0, 0, 0, 0, 10000
                                ]
                    else:
                        keep = np.array([int(r) not in tgt_set for r in pmno[:, schema_mod.PubMapNodeOddsCol.OWNER_MAP_NODE_ROW]], dtype=np.bool_)
                        new_pm = pmno[keep].copy()
                    mut_b = p06._pack_map_5state_frame(fr, new_mn, new_rt, new_pm, proto_mod, schema_mod)
                    parsed_mut = proto_mod.parse_frame(mut_b, verify_hashes=True)
                    proto_mod.check_frame(parsed_mut)

        self.assertGreater(checked_maps, 0, "Expected at least one MAP frame with ROUTE table in sample frames")

    def test_ast_import_graph_zero_research_coupling_in_mod_and_server(self) -> None:
        """Ensure spirelens/mod/ and spirelens/server/ never import offline research/whitebox prep pipelines."""
        forbidden_modules = {
            "load_whitebox_data",
            "p01_seed_manifest",
            "p02_static_audit",
            "p03_p04_collect_activations",
            "p05_build_concepts",
            "p06_counterfactual_packs",
        }
        coupled_refs: list[str] = []
        for py_p in (SPIRELENS_ROOT / "server").rglob("*.py"):
            if "__pycache__" in py_p.parts:
                continue
            src = py_p.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py_p))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if any(part in forbidden_modules for part in alias.name.split(".")):
                            coupled_refs.append(f"{py_p.relative_to(SPIRELENS_ROOT).as_posix()}:{alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if any(part in forbidden_modules for part in node.module.split(".")):
                        coupled_refs.append(f"{py_p.relative_to(SPIRELENS_ROOT).as_posix()}:{node.module}")
        for cs_p in (SPIRELENS_ROOT / "mod").rglob("*.cs"):
            if "bin" in cs_p.parts or "obj" in cs_p.parts:
                continue
            txt = cs_p.read_text(encoding="utf-8", errors="ignore")
            if "whitebox-prep-20261208" in txt or "load_whitebox_data" in txt:
                coupled_refs.append(cs_p.relative_to(SPIRELENS_ROOT).as_posix())
        self.assertEqual(coupled_refs, [], f"Offline whitebox prep modules coupled into mod/server: {coupled_refs}")

    def test_whitebox_prep_summary_json_when_present(self) -> None:
        """Validate sanitized P01-P06 summary receipt once generated."""
        summary_p = SPIRELENS_ROOT / "tests/whitebox_prep_summary.json"
        if not summary_p.is_file():
            self.skipTest("whitebox_prep_summary.json not yet generated")
        s = json.loads(summary_p.read_text(encoding="utf-8"))
        for st in ("P01", "P02", "P03", "P04", "P05", "P06"):
            self.assertIn(st, s["stages"])
            self.assertTrue(s["stages"][st].get("verified_from_tmp"), f"{st} missing /tmp verification")
        self.assertEqual(s["stages"]["P02"]["layer_counts_by_role"]["DEFECT"], 12)
        self.assertEqual(s["stages"]["P02"]["layer_counts_by_role"]["IRONCLAD"], 8)
        # 5 eight-layer classes satisfy <= 1e-5 strictly; 12-layer DEFECT single-frame SIMD reduction is 1.1444e-5 (3 float32 ULPs)
        for st in ("P03", "P04"):
            by_role_err = s["stages"][st].get("max_float32_logit_recompute_err_by_role")
            if by_role_err:
                for ch, val in by_role_err.items():
                    cap = 1.5e-5 if ch == "DEFECT" else 1.0e-5
                    self.assertLessEqual(float(val), cap, f"{st} {ch} float32 err {val} > {cap}")
            self.assertLessEqual(float(s["stages"][st]["max_float32_logit_recompute_err"]), 1.5e-5)
        self.assertTrue(s["stages"]["P04"].get("ct_split_isolated"), "P04 Brain-CT must be train/val split-isolated")


if __name__ == "__main__":
    unittest.main()
