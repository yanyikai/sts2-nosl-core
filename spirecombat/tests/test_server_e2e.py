"""Full end-to-end TCP server test suite for SpireCombat backend (SpireAdvisor v1.7.4 compatible).

Always binds an ephemeral localhost port (port 0) — never touches port 47800.
Builds genuine v0.114.0 32-table OBS binary frames (reset_flags = 134216475), temporary
v2.2-schema IRONCLAD base checkpoints, Arm A combat_adapter_bf16.pt checkpoints, and Arm B
native_v22_advisor_ema.pt checkpoints so all ops and numerical invariants run without
requiring 78 MiB weights in Git.
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
_SERVER_DIR = _ROOT / "server"
_VOCAB_DIR = _ROOT / "vocab"
if str(_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVER_DIR))

from adapter_registry import compute_file_sha256
from advisor_server import AdvisorTCPServer
from combat_fork import ADAPTER_FORMAT_V1, install_combat_fork_top2, save_combat_adapter_checkpoint
from infer import AdvisorEngine, SERVER_VERSION, load_model
from protocol import AdvisorClient
from spire import schema as S
from spire.model import ModelConfig, SpireNet, model_config_dict
from spire.proto import fnv1a32, parse_frame
from spire.tokenize import Tokenizer, TokenizerConfig
from spire.vocab import Catalog, Vocab

V22_RESET_FLAGS = 134216475


def _i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x >= 0x80000000 else x


def _pack_v22_obs_frame(
    *,
    vocab: Vocab,
    catalog: Catalog,
    episode_id: int = 1,
    step_id: int = 0,
    kind: int = int(S.Kind.COMBAT),
    in_combat: bool = True,
    character: str = "IRONCLAD",
    n_actions: int = 4,
    include_v22_tables: bool = True,
) -> bytes:
    """Build a genuine v0.114.0 binary OBS frame (32 tables for v2.2, or 27 tables to test mismatch)."""
    char_cat = vocab.categories["character"]
    char_id = char_cat.entries.index(character) if character in char_cat.entries else 2

    gvals = np.zeros(S.GLOBAL_LEN, dtype=np.int32)
    gvals[int(S.G.KIND)] = int(kind)
    gvals[int(S.G.N_SEATS)] = 1
    gvals[int(S.G.IN_COMBAT)] = 1 if in_combat else 0
    gvals[int(S.G.TOTAL_FLOOR)] = 5
    gvals[int(S.G.ACT_INDEX)] = 0

    tables: list[np.ndarray] = [np.zeros((0, S.N_COLS[t]), dtype=np.int32) for t in range(S.N_TABLES)]

    seats = np.zeros((1, S.N_COLS[int(S.Table.SEATS)]), dtype=np.int32)
    seats[0, int(S.SeatCol.SEAT)] = 0
    seats[0, int(S.SeatCol.CHARACTER_ID)] = char_id
    seats[0, int(S.SeatCol.DRAW_COUNT)] = 5
    seats[0, int(S.SeatCol.CREATURE_ROW)] = 0
    tables[int(S.Table.SEATS)] = seats

    cre = np.zeros((2, S.N_COLS[int(S.Table.CREATURES)]), dtype=np.int32)
    cre[0, int(S.CreatureCol.SEAT)] = 0
    cre[0, int(S.CreatureCol.KIND)] = int(S.CreatureKind.PLAYER)
    cre[0, int(S.CreatureCol.ALIVE)] = 1
    cre[0, int(S.CreatureCol.HP)] = 70
    cre[0, int(S.CreatureCol.MAX_HP)] = 80
    cre[1, int(S.CreatureCol.SEAT)] = -1
    cre[1, int(S.CreatureCol.KIND)] = int(S.CreatureKind.ENEMY)
    cre[1, int(S.CreatureCol.ALIVE)] = 1
    cre[1, int(S.CreatureCol.HP)] = 35
    cre[1, int(S.CreatureCol.MAX_HP)] = 35
    tables[int(S.Table.CREATURES)] = cre

    cards = np.zeros((max(n_actions, 2), S.N_COLS[int(S.Table.CARDS)]), dtype=np.int32)
    cards[:, int(S.CardCol.LINK_ROW)] = -1
    cards[:, int(S.CardCol.VAR_OFF)] = -1
    for i in range(cards.shape[0]):
        cards[i, int(S.CardCol.ZONE)] = int(S.Zone.HAND if in_combat else S.Zone.DECK)
        cards[i, int(S.CardCol.SEAT)] = 0
        cards[i, int(S.CardCol.POS)] = i
        cards[i, int(S.CardCol.COUNT)] = 1
        cards[i, int(S.CardCol.CARD_ID)] = 2 + (i % 10)
    tables[int(S.Table.CARDS)] = cards

    # route_summary=True (v2.2 reset_flags=134216475) requires MAP_NODES even during combat.
    mn = np.zeros((2, S.N_COLS[int(S.Table.MAP_NODES)]), dtype=np.int32)
    for i in range(2):
        mn[i, int(S.MapNodeCol.ROW)] = i
        mn[i, int(S.MapNodeCol.COL)] = 0
        mn[i, int(S.MapNodeCol.POINT_TYPE)] = 1
    tables[int(S.Table.MAP_NODES)] = mn

    acts = np.zeros((n_actions, S.N_COLS[int(S.Table.ACTIONS)]), dtype=np.int32)
    acts[:, int(S.ActionCol.SRC_TABLE)] = int(S.Table.CARDS)
    acts[:, int(S.ActionCol.TGT_ROW)] = 1 if in_combat else -1
    for i in range(n_actions):
        if in_combat and i == n_actions - 1:
            acts[i, int(S.ActionCol.VERB)] = int(S.Verb.END_TURN)
            acts[i, int(S.ActionCol.SRC_TABLE)] = -1
            acts[i, int(S.ActionCol.SRC_ROW)] = -1
            acts[i, int(S.ActionCol.TGT_ROW)] = -1
        else:
            acts[i, int(S.ActionCol.VERB)] = int(S.Verb.PLAY_CARD if in_combat else S.Verb.CHOOSE_OPTION)
            acts[i, int(S.ActionCol.SRC_ROW)] = i
    tables[int(S.Table.ACTIONS)] = acts

    dir_words = np.zeros((S.N_TABLES, S.DIR_STRIDE), dtype=np.int32)
    body = bytearray()
    for t in range(S.N_TABLES):
        arr = tables[t]
        rows, cols = arr.shape
        raw_t = arr.astype("<i4", copy=False).tobytes()
        byte_off = S.DATA_OFFSET + len(body)
        dir_words[t] = (t, rows, cols, byte_off, _i32(fnv1a32(raw_t)))
        body.extend(raw_t)

    n_tables = S.N_TABLES
    trailers = bytearray()

    def _append_trailer(tid: int, nc: int) -> None:
        nonlocal n_tables
        arr = np.zeros((0, nc), dtype=np.int32)
        raw_t = arr.astype("<i4", copy=False).tobytes()
        dir_off = S.DATA_OFFSET + len(body) + len(trailers)
        data_off = dir_off + S.DIR_STRIDE * S.WORD
        trailers.extend(struct.pack("<5i", tid, 0, nc, data_off, _i32(fnv1a32(raw_t))))
        n_tables += 1

    _append_trailer(S.FORECAST_TABLE, S.FORECAST_N_COLS)
    for tid, nc in zip(S.CALC_TABLES, S.CALC_N_COLS):
        _append_trailer(int(tid), nc)
    _append_trailer(S.STRUCT_REF_TABLE, S.STRUCT_REF_N_COLS)
    for tid, nc in zip(S.PUB_V2_TABLES, S.PUB_V2_N_COLS):
        _append_trailer(int(tid), nc)
    if include_v22_tables:
        for tid, nc in zip(S.CALC5_TABLES, S.CALC5_N_COLS):
            _append_trailer(int(tid), nc)
        for tid, nc in zip(S.CALC6_TABLES, S.CALC6_N_COLS):
            _append_trailer(int(tid), nc)

    total_bytes = S.DATA_OFFSET + len(body) + len(trailers)
    header = np.zeros(S.HEADER_LEN, dtype=np.int32)
    header[int(S.H.MAGIC)] = S.FRAME_MAGIC
    header[int(S.H.SCHEMA_VERSION)] = S.SCHEMA_VERSION
    header[int(S.H.N_TABLES)] = n_tables
    header[int(S.H.GLOBAL_LEN)] = S.GLOBAL_LEN
    header[int(S.H.FRAME_BYTES)] = total_bytes
    header[int(S.H.MSG_TYPE)] = int(S.MsgType.OBS)
    header[int(S.H.FLAGS)] = 0
    header[int(S.H.RESULT)] = int(S.Result.IN_PROGRESS)
    header[int(S.H.N_ACTIONS)] = n_actions
    header[int(S.H.EPISODE_ID)] = episode_id
    header[int(S.H.STEP_ID)] = step_id
    header[int(S.H.VOCAB_HASH)] = _i32(vocab.hash)
    header[int(S.H.CATALOG_HASH)] = _i32(catalog.hash)

    raw = b"".join([
        header.astype("<i4", copy=False).tobytes(),
        gvals.astype("<i4", copy=False).tobytes(),
        dir_words.astype("<i4", copy=False).tobytes(),
        bytes(body),
        bytes(trailers),
    ])
    parse_frame(raw, verify_hashes=True)
    return raw


def _save_synthetic_v22_ckpt(
    path: Path,
    *,
    vocab: Vocab,
    catalog: Catalog,
    character: str = "IRONCLAD",
    version: int = 97070,
    seed: int = 7,
    native_finetune: bool = False,
) -> tuple[Tokenizer, SpireNet, str]:
    torch.manual_seed(seed)
    tok_cfg = TokenizerConfig(
        pool_children=True,
        public_history=True,
        cycle_ban=True,
        commit_select=True,
        removal_rule=True,
        removal_ratings="removal-ratings.json",
        rules_mode="free",
        forecast=True,
        calc=True,
        map_tokens="no_combat",
        route_summary=True,
        known_draw_positions=True,
        structured_obs=True,
        public_inputs_v2=True,
        calc5_inputs=True,
        calc6_inputs=True,
    )
    tok = Tokenizer(vocab, tok_cfg)
    mcfg = ModelConfig(
        d_model=64,
        n_layers=8,
        n_heads=4,
        d_ff=128,
        d_id=16,
        d_cond=32,
        structured_obs=True,
        public_inputs_v2=True,
        calc5_inputs=True,
        calc6_inputs=True,
    )
    net = SpireNet(tok.layout, mcfg, catalog).eval().requires_grad_(False)
    counters: dict[str, Any] = {"version": version, "samples_seen": 7_570_000_000}
    if native_finetune:
        counters["finetune_updates"] = 600
        counters["finetune_samples_seen"] = 45_000_000
    ck = {
        "format": 1,
        "config": {"floors_scale": 50.0, "character": character},
        "counters": counters,
        "extra": {
            "character": character,
            "vocab": "vocab.json",
            "catalog": "catalog.json",
            "vocab_hash": int(vocab.hash),
            "catalog_hash": int(catalog.hash),
            "actor_reset_flags": V22_RESET_FLAGS,
            "model_config": model_config_dict(mcfg),
            "tokenizer": {
                "pool_children": True,
                "public_history": True,
                "cycle_ban": True,
                "commit_select": True,
                "removal_rule": True,
                "removal_ratings": "removal-ratings.json",
                "rules_mode": "free",
                "forecast": True,
                "calc": True,
                "map_tokens": "no_combat",
                "route_summary": True,
                "known_draw_positions": True,
                "structured_obs": True,
                "public_inputs_v2": True,
                "calc5_inputs": True,
                "calc6_inputs": True,
            },
        },
        "ema": {k: v.detach().cpu() for k, v in net.state_dict().items()},
    }
    torch.save(ck, path)
    sha = compute_file_sha256(path)
    return tok, net, sha


def _save_perturbed_adapter(
    path: Path,
    *,
    tok: Tokenizer,
    base_net: SpireNet,
    base_sha: str,
    seed: int = 99,
) -> None:
    import copy

    net_copy = copy.deepcopy(base_net)
    forked = install_combat_fork_top2(net_copy, layout=tok.layout, n_top=2, use_cand_attn=True, n_attn_heads=4)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in forked.named_parameters():
            if name.startswith("combat_") or name.startswith("act_score_combat."):
                if name.endswith(".gate"):
                    param.fill_(0.4)
                else:
                    param.add_(0.25 * torch.randn(param.shape, generator=gen))
    save_combat_adapter_checkpoint(
        path,
        forked,
        base_weights_sha256=base_sha,
        updates=500,
        samples_seen=20_000_000,
        dtype=torch.bfloat16,
    )


class TestSpireCombatServerE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.vocab = Vocab.load(_VOCAB_DIR / "vocab.json")
        cls.catalog = Catalog.load(_VOCAB_DIR / "catalog.json", cls.vocab)
        cls.td = tempfile.TemporaryDirectory()
        cls.root = Path(cls.td.name)
        cls.models_dir = cls.root / "models"
        cls.adapters_dir = cls.root / "adapters"
        cls.models_dir.mkdir()
        cls.adapters_dir.mkdir()

        cls.base_ckpt = cls.models_dir / "IRONCLAD-s49r4-h18-v97070-ema.pt"
        cls.tok, cls.base_net, cls.base_sha = _save_synthetic_v22_ckpt(
            cls.base_ckpt, vocab=cls.vocab, catalog=cls.catalog, character="IRONCLAD", version=97070, seed=11
        )
        cls.native_ft_ckpt = cls.models_dir / "native_v22_advisor_ema.pt"
        _save_synthetic_v22_ckpt(
            cls.native_ft_ckpt,
            vocab=cls.vocab,
            catalog=cls.catalog,
            character="IRONCLAD",
            version=97670,
            seed=22,
            native_finetune=True,
        )
        cls.silent_ckpt = cls.models_dir / "SILENT-s59r4-h18-v244774-ema.pt"
        _save_synthetic_v22_ckpt(
            cls.silent_ckpt, vocab=cls.vocab, catalog=cls.catalog, character="SILENT", version=244774, seed=33
        )

        cls.adapter_path = cls.adapters_dir / "combat_adapter_bf16.pt"
        _save_perturbed_adapter(
            cls.adapter_path, tok=cls.tok, base_net=cls.base_net, base_sha=cls.base_sha, seed=99
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.td.cleanup()

    def _start_server(
        self,
        *,
        ckpt: Path,
        adapters_dir: Path,
        selected_adapter: str = "auto",
        ux_guard: bool = False,
        allow_auto_switch: bool = False,
    ) -> tuple[AdvisorEngine, AdvisorTCPServer, int, threading.Thread]:
        engine = AdvisorEngine(
            ckpt,
            device="cpu",
            weights="ema",
            rules_mode="free",
            vocab_dir=_VOCAB_DIR,
            ux_guard=ux_guard,
            models_dir=self.models_dir,
            allow_auto_switch=allow_auto_switch,
            selection_mode="auto" if allow_auto_switch else "manual",
            adapters_dir=adapters_dir,
            selected_adapter=selected_adapter,
        )
        srv = AdvisorTCPServer(("127.0.0.1", 0), engine)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        return engine, srv, port, t

    def test_full_ops_arm_a_macro_zero_diff_and_arm_b_switch(self) -> None:
        engine, srv, port, t = self._start_server(
            ckpt=self.base_ckpt,
            adapters_dir=self.adapters_dir,
            selected_adapter="auto",
            ux_guard=False,
        )
        try:
            combat_frame = _pack_v22_obs_frame(
                vocab=self.vocab, catalog=self.catalog, episode_id=10, step_id=1, kind=int(S.Kind.COMBAT), in_combat=True
            )
            macro_frame = _pack_v22_obs_frame(
                vocab=self.vocab, catalog=self.catalog, episode_id=10, step_id=2, kind=int(S.Kind.MAP), in_combat=False
            )
            mismatch_frame = _pack_v22_obs_frame(
                vocab=self.vocab,
                catalog=self.catalog,
                episode_id=10,
                step_id=3,
                kind=int(S.Kind.COMBAT),
                in_combat=True,
                include_v22_tables=False,
            )

            with AdvisorClient("127.0.0.1", port, timeout=15.0) as cli:
                # 1. hello handshake (Mode A & Mode B compatible)
                h = cli.hello()
                self.assertTrue(h["ok"])
                self.assertEqual(h["server"], "advisor/1")
                self.assertEqual(h["server_version"], SERVER_VERSION)
                self.assertEqual(h["reset_flags"], V22_RESET_FLAGS)
                self.assertEqual(h["model"]["tokenizer"]["reset_flags"], V22_RESET_FLAGS)
                self.assertFalse(h["ux_guard_enabled"])
                self.assertEqual(h["combat_adapter"], "combat_adapter_bf16.pt")
                self.assertEqual(h["combat_adapter_mode"], "combat_fork_top2")

                # 2. infer with Arm A active on combat & macro frames
                inf_c_arm_a = cli.infer(1, "run-1", combat_frame, prev_action=-1, peek=False)
                self.assertTrue(inf_c_arm_a["ok"])
                self.assertEqual(inf_c_arm_a["id"], 1)
                self.assertEqual(inf_c_arm_a["combat_adapter"], "combat_adapter_bf16.pt")
                self.assertIsNone(inf_c_arm_a["explain"])
                self.assertIsNotNone(inf_c_arm_a["hp_pred"])
                self.assertEqual(inf_c_arm_a["status"]["rule_row"], -1)
                # Verify action ordering invariant: (banned asc, prob desc, logit desc, row asc).
                acts = inf_c_arm_a["actions"]
                sort_keys = [(a["banned"], -a["prob"], -a["logit"], a["row"]) for a in acts]
                self.assertEqual(sort_keys, sorted(sort_keys))

                inf_m_arm_a = cli.infer(2, "run-1", macro_frame, prev_action=0, peek=True)
                self.assertTrue(inf_m_arm_a["ok"])
                self.assertIsNone(inf_m_arm_a["hp_pred"])
                self.assertIsNone(inf_m_arm_a["explain"])

                # 3. reset_flags_mismatch returns ok=False with authoritative reset_flags=134216475
                mm = cli.infer(3, "run-1", mismatch_frame, prev_action=-1, peek=True)
                self.assertFalse(mm["ok"])
                self.assertEqual(mm["id"], 3)
                self.assertEqual(mm["error"], "reset_flags_mismatch")
                self.assertEqual(mm["reset_flags"], V22_RESET_FLAGS)

                # 4. Hot-unload adapter via select_adapter("none") (no disk reload!)
                la = cli.list_adapters(refresh=True)
                self.assertTrue(la["ok"])
                self.assertEqual(len(la["available_adapters"]), 1)
                self.assertTrue(la["available_adapters"][0]["compatible"])
                self.assertTrue(la["available_adapters"][0]["active"])

                sa_off = cli.select_adapter("none")
                self.assertTrue(sa_off["ok"])
                self.assertIsNone(sa_off["combat_adapter"])
                self.assertEqual(sa_off["combat_adapter_mode"], "none")

                # Re-infer SAME (episode_id, step_id) -> cache invalidated, combat logits MUST differ,
                # while macro logits MUST have macro_max_diff == 0.0!
                inf_c_base = cli.infer(4, "run-1", combat_frame, prev_action=-1, peek=True)
                inf_m_base = cli.infer(5, "run-1", macro_frame, prev_action=0, peek=True)

                c_logits_a = {a["row"]: a["logit"] for a in inf_c_arm_a["actions"]}
                c_logits_b = {a["row"]: a["logit"] for a in inf_c_base["actions"]}
                max_c_diff = max(abs(c_logits_a[r] - c_logits_b[r]) for r in c_logits_a)
                self.assertGreater(max_c_diff, 1e-3, "combat logits must differ between Arm A and base")

                m_logits_a = {a["row"]: a["logit"] for a in inf_m_arm_a["actions"]}
                m_logits_b = {a["row"]: a["logit"] for a in inf_m_base["actions"]}
                macro_max_diff = max(abs(m_logits_a[r] - m_logits_b[r]) for r in m_logits_a)
                self.assertEqual(macro_max_diff, 0.0, f"macro_max_diff must be 0.0, got {macro_max_diff}")

                # 5. Hot re-mount adapter via select_adapter("combat_adapter_bf16.pt")
                sa_on = cli.select_adapter("combat_adapter_bf16.pt")
                self.assertTrue(sa_on["ok"])
                self.assertEqual(sa_on["combat_adapter"], "combat_adapter_bf16.pt")
                inf_c_remount = cli.infer(6, "run-1", combat_frame, prev_action=-1, peek=True)
                c_logits_r = {a["row"]: a["logit"] for a in inf_c_remount["actions"]}
                self.assertEqual(max(abs(c_logits_a[r] - c_logits_r[r]) for r in c_logits_a), 0.0)

                # 6. Switch to Arm B native EMA checkpoint via select_model -> native_v22_ft, no Arm A adapter
                lm = cli.list_models(refresh=True)
                self.assertTrue(lm["ok"])
                self.assertGreaterEqual(len(lm["available_models"]), 3)

                sm_b = cli.select_model("native_v22_advisor_ema.pt")
                self.assertTrue(sm_b["ok"])
                self.assertEqual(sm_b["model_file"], "native_v22_advisor_ema.pt")
                self.assertIsNone(sm_b["combat_adapter"])
                self.assertEqual(sm_b["combat_adapter_mode"], "native_v22_ft")

                # 7. reload back to base ckpt with explicit combat_adapter
                rel = cli.reload(
                    "IRONCLAD-s49r4-h18-v97070-ema.pt",
                    weights="ema",
                    rules_mode="free",
                    combat_adapter="combat_adapter_bf16.pt",
                )
                self.assertTrue(rel["ok"])
                self.assertEqual(rel["combat_adapter"], "combat_adapter_bf16.pt")
                self.assertEqual(rel["combat_adapter_mode"], "combat_fork_top2")

                # 8. set_ux_guard live toggle & reset
                ux_on = cli.set_ux_guard(True)
                self.assertTrue(ux_on["ux_guard_enabled"])
                ux_off = cli.set_ux_guard(False)
                self.assertFalse(ux_off["ux_guard_enabled"])

                # Populate game then reset
                cli.infer(7, "run-reset-me", combat_frame, prev_action=-1, peek=False)
                rst = cli.reset("run-reset-me")
                self.assertTrue(rst["ok"])
                self.assertTrue(rst["cleared"])
                rst2 = cli.reset("run-reset-me")
                self.assertTrue(rst2["ok"])
                self.assertFalse(rst2["cleared"])
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=3.0)

    def test_hot_drop_adapter_into_empty_dir_auto_mounts(self) -> None:
        with tempfile.TemporaryDirectory() as empty_ad_td:
            ad_dir = Path(empty_ad_td)
            engine, srv, port, t = self._start_server(
                ckpt=self.base_ckpt,
                adapters_dir=ad_dir,
                selected_adapter="auto",
            )
            try:
                combat_frame = _pack_v22_obs_frame(
                    vocab=self.vocab, catalog=self.catalog, episode_id=20, step_id=1, kind=int(S.Kind.COMBAT), in_combat=True
                )
                with AdvisorClient("127.0.0.1", port, timeout=15.0) as cli:
                    h0 = cli.hello()
                    self.assertIsNone(h0["combat_adapter"])
                    self.assertEqual(h0["combat_adapter_mode"], "none")

                    # Drop adapter file into adapters/ while server is running!
                    dropped = ad_dir / "combat_adapter_bf16.pt"
                    dropped.write_bytes(self.adapter_path.read_bytes())
                    # Force next scan immediately (bypassing 2s throttle in test).
                    engine.adapter_registry._last_scan_ts = 0.0

                    inf = cli.infer(1, "hot-run", combat_frame, prev_action=-1, peek=False)
                    self.assertTrue(inf["ok"])
                    self.assertEqual(inf["combat_adapter"], "combat_adapter_bf16.pt")
                    self.assertEqual(inf["combat_adapter_mode"], "combat_fork_top2")
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=3.0)

    def test_parent_pid_watchdog_exits_promptly(self) -> None:
        # Spawn a short-lived dummy process, wait for it to exit, then launch advisor_server.py
        # with that dead PID and verify watchdog exits cleanly with code 0.
        dummy = subprocess.Popen([sys.executable, "-c", "pass"])
        dead_pid = dummy.pid
        dummy.wait(timeout=5.0)
        proc = subprocess.Popen(
            [
                sys.executable,
                "-B",
                str(_SERVER_DIR / "advisor_server.py"),
                "--ckpt",
                str(self.base_ckpt),
                "--vocab-dir",
                str(_VOCAB_DIR),
                "--adapters-dir",
                str(self.adapters_dir),
                "--port",
                "0",
                "--device",
                "cpu",
                "--parent-pid",
                str(dead_pid),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            rc = proc.wait(timeout=15.0)
            stderr_txt = proc.stderr.read() if proc.stderr else ""
            self.assertEqual(rc, 0, f"expected watchdog clean exit 0, got {rc}; stderr={stderr_txt}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=3.0)
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()

    def test_real_local_v21_ckpt_smoke_if_present(self) -> None:
        real_v21 = _ROOT.parent / "runs" / "baseline-20261203" / "spire" / "IRONCLAD-S49-v41954-ema.pt"
        if not real_v21.is_file():
            self.skipTest("local real v2.1 checkpoint not present")
        loaded = load_model(real_v21, device=torch.device("cpu"), weights="ema", rules_mode="ckpt", vocab_dir=_VOCAB_DIR)
        self.assertEqual(len(loaded.ckpt_sha256), 64)
        self.assertEqual(loaded.effective_character, "IRONCLAD")
        self.assertEqual(loaded.combat_adapter_mode, "none")


if __name__ == "__main__":
    unittest.main()
