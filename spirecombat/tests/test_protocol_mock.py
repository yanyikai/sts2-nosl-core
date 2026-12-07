"""Protocol wire-format, NaN rejection, timeout, and reconnect tests using a mock TCP server.

Always binds an ephemeral localhost port (port 0) so port 47800 is never disturbed.
"""
from __future__ import annotations

import math
import socket
import socketserver
import struct
import sys
import threading
import time
import unittest
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
_SERVER_DIR = _ROOT / "server"
if str(_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVER_DIR))

from protocol import (
    MAX_MESSAGE_BYTES,
    AdvisorClient,
    WireError,
    decode_request,
    decode_response,
    encode_request,
    encode_response,
    read_message,
    write_message,
)


class _MockEngine:
    """Protocol-level mock engine validating every v1.7.4 + extension op contract."""

    def __init__(self) -> None:
        self.reset_flags = 134216475
        self.model_file = "IRONCLAD-s49r4-h18-v97070-ema.pt"
        self.selected_model = "auto"
        self.selection_mode = "auto"
        self.combat_adapter: str | None = None
        self.combat_adapter_mode = "none"
        self.ux_guard_enabled = False
        self.inject_nan_once = False
        self.sleep_next_s = 0.0
        self.drop_next = False
        self.games: dict[str, list[int]] = {}
        self.available_adapters = ["combat_adapter_bf16.pt"]

    def handle(self, header: dict[str, Any], frame_bytes: bytes) -> dict[str, Any]:
        op = header.get("op")
        if op == "hello":
            if frame_bytes:
                raise ValueError("hello takes no frame bytes")
            return self._hello_payload()
        if op == "list_models":
            return {
                "ok": True,
                "op": "list_models",
                "selection_mode": self.selection_mode,
                "selected_model": self.selected_model,
                "model_file": self.model_file,
                "model_character": "IRONCLAD",
                "auto_switch_models": self.selection_mode == "auto",
                "available_character_models": {"IRONCLAD": self.model_file},
                "available_models": [
                    {
                        "id": self.model_file,
                        "file": self.model_file,
                        "stem": Path(self.model_file).stem,
                        "character": "IRONCLAD",
                        "active": True,
                        "failed": False,
                    }
                ],
            }
        if op == "select_model":
            sel = str(header["model"])
            if sel == "auto":
                self.selection_mode = "auto"
                self.selected_model = "auto"
            else:
                self.selection_mode = "manual"
                self.selected_model = sel
                self.model_file = sel if sel.endswith(".pt") else f"{sel}.pt"
            resp = self._hello_payload()
            resp["op"] = "select_model"
            return resp
        if op == "list_adapters":
            return {
                "ok": True,
                "op": "list_adapters",
                "selected_adapter": self.combat_adapter or "none",
                "combat_adapter": self.combat_adapter,
                "combat_adapter_mode": self.combat_adapter_mode,
                "available_adapters": [
                    {
                        "id": name,
                        "file": name,
                        "compatible": True,
                        "active": self.combat_adapter == name,
                    }
                    for name in self.available_adapters
                ],
            }
        if op == "select_adapter":
            sel = str(header["adapter"])
            if sel == "none":
                self.combat_adapter = None
                self.combat_adapter_mode = "none"
            elif sel in self.available_adapters or sel == "auto":
                self.combat_adapter = self.available_adapters[0]
                self.combat_adapter_mode = "combat_fork_top2"
            else:
                raise FileNotFoundError(f"adapter not found: {sel}")
            resp = self._hello_payload()
            resp["op"] = "select_adapter"
            return resp
        if op == "reload":
            self.model_file = Path(str(header["ckpt"])).name
            if "combat_adapter" in header:
                ca = header["combat_adapter"]
                if ca in (None, "", "none"):
                    self.combat_adapter = None
                    self.combat_adapter_mode = "none"
                else:
                    self.combat_adapter = Path(str(ca)).name
                    self.combat_adapter_mode = "combat_fork_top2"
            return self._hello_payload()
        if op == "reset":
            game = str(header["game"])
            existed = self.games.pop(game, None) is not None
            return {"ok": True, "game": game, "cleared": existed}
        if op == "set_ux_guard":
            self.ux_guard_enabled = bool(header["enabled"])
            resp = self._hello_payload()
            resp["op"] = "set_ux_guard"
            return resp
        if op == "infer":
            req_id = int(header["id"])
            game = str(header["game"])
            prev_action = int(header.get("prev_action", -1))
            peek = bool(header.get("peek", False))
            if not frame_bytes:
                raise ValueError("empty OBS frame payload")
            if not peek:
                self.games.setdefault(game, []).append(prev_action)
            if self.inject_nan_once:
                self.inject_nan_once = False
                return {"ok": True, "id": req_id, "pwin": float("nan")}
            return {
                "ok": True,
                "id": req_id,
                "pwin": 0.934,
                "value": 0.882,
                "floors_pred": 48.7,
                "hp_pred": 0.81,
                "entropy": 0.41,
                "entropy_norm": 0.25,
                "n_actions": 2,
                "actions": [
                    {"row": 1, "prob": 0.78, "logit": 4.12, "delta_logit": 0.0, "banned": False},
                    {"row": 0, "prob": 0.22, "logit": 2.85, "delta_logit": -1.27, "banned": False},
                ],
                "status": {
                    "cycle_banned": False,
                    "banned_rows": [],
                    "removal_rule": False,
                    "rule_row": -1,
                    "ux_guard_event": None,
                    "ux_guard_reason": None,
                    "ux_guard_banned_rows": [],
                },
                "ux_guard_enabled": self.ux_guard_enabled,
                "trackers_reset": False,
                "infer_ms": 1.2,
                "encode_ms": 0.3,
                "model": Path(self.model_file).stem,
                "model_file": self.model_file,
                "model_character": "IRONCLAD",
                "frame_character": "IRONCLAD",
                "character_mismatch": False,
                "version": 97070,
                "reset_flags": self.reset_flags,
                "combat_adapter": self.combat_adapter,
                "explain": None,
            }
        raise ValueError(f"unknown op {op!r}")

    def _hello_payload(self) -> dict[str, Any]:
        return {
            "ok": True,
            "server": "advisor/1",
            "server_version": "1.7.4",
            "reset_flags": self.reset_flags,
            "model": Path(self.model_file).stem,
            "model_file": self.model_file,
            "model_character": "IRONCLAD",
            "selection_mode": self.selection_mode,
            "selected_model": self.selected_model,
            "device": "cpu",
            "vocab_hash": -2099757099,
            "vocab_hash_hex": "0x82D83FD5",
            "catalog_hash": -1799481386,
            "catalog_hash_hex": "0x94BE17D6",
            "rules_mode": "free",
            "floors_scale": 50.0,
            "ux_guard_enabled": self.ux_guard_enabled,
            "auto_switch_models": self.selection_mode == "auto",
            "available_character_models": {"IRONCLAD": self.model_file},
            "available_models": [
                {
                    "id": self.model_file,
                    "file": self.model_file,
                    "stem": Path(self.model_file).stem,
                    "character": "IRONCLAD",
                    "active": True,
                    "failed": False,
                }
            ],
            "combat_adapter": self.combat_adapter,
            "combat_adapter_mode": self.combat_adapter_mode,
        }


class _MockTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, engine: _MockEngine) -> None:
        self.engine = engine
        super().__init__(("127.0.0.1", 0), _MockHandler)


class _MockHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        sock: socket.socket = self.request
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        srv: _MockTCPServer = self.server  # type: ignore[assignment]
        eng = srv.engine
        while True:
            try:
                raw = read_message(sock)
            except WireError as e:
                try:
                    write_message(sock, encode_response({"ok": False, "error": str(e)}))
                except OSError:
                    pass
                return
            if raw is None:
                return
            if eng.drop_next:
                eng.drop_next = False
                return
            if eng.sleep_next_s > 0:
                delay = eng.sleep_next_s
                eng.sleep_next_s = 0.0
                time.sleep(delay)
            req_id: Any = None
            try:
                header, frame = decode_request(raw)
                req_id = header.get("id")
                resp = eng.handle(header, frame)
            except Exception as e:
                resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
                if isinstance(req_id, int) and not isinstance(req_id, bool):
                    resp["id"] = req_id
            try:
                payload = encode_response(resp)
                write_message(sock, payload)
            except (ValueError, TypeError, WireError) as e:
                err_resp: dict[str, Any] = {
                    "ok": False,
                    "error": f"response encode error: {type(e).__name__}: {e}",
                }
                if isinstance(req_id, int) and not isinstance(req_id, bool):
                    err_resp["id"] = req_id
                write_message(sock, encode_response(err_resp))


class TestProtocolWireAndMockServer(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = _MockEngine()
        self.server = _MockTCPServer(self.engine)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)

    def test_wire_framing_byte_layout(self) -> None:
        header = {"op": "infer", "id": 7, "game": "slot-1", "prev_action": -1, "peek": False}
        frame = b"\x01\x02\x03\x04OBS_FRAME"
        payload = encode_request(header, frame)
        (j_len,) = struct.unpack_from("<I", payload, 0)
        self.assertEqual(payload[4 + j_len :], frame)
        dec_hdr, dec_frame = decode_request(payload)
        self.assertEqual(dec_hdr, header)
        self.assertEqual(dec_frame, frame)

    def test_nan_and_infinity_rejected_both_sides(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(WireError):
                encode_response({"ok": True, "val": bad})
            with self.assertRaises(WireError):
                encode_request({"op": "hello", "bad": bad})
        for raw in (b'{"ok":true,"val":NaN}', b'{"ok":true,"val":Infinity}', b'{"ok":true,"val":-Infinity}'):
            with self.assertRaises(WireError):
                decode_response(raw)

    def test_max_message_bytes_guard(self) -> None:
        with socket.create_connection(("127.0.0.1", self.port), timeout=5.0) as sock:
            sock.sendall(struct.pack("<I", MAX_MESSAGE_BYTES + 1))
            raw = read_message(sock)
            assert raw is not None
            resp = decode_response(raw)
            self.assertFalse(resp["ok"])
            self.assertIn("exceeds limit", resp["error"])

    def test_all_core_and_extension_ops_roundtrip(self) -> None:
        with AdvisorClient("127.0.0.1", self.port, timeout=5.0) as client:
            h = client.hello()
            self.assertTrue(h["ok"])
            self.assertEqual(h["server"], "advisor/1")
            self.assertEqual(h["server_version"], "1.7.4")
            self.assertEqual(h["reset_flags"], 134216475)
            self.assertFalse(h["ux_guard_enabled"])
            self.assertIsNone(h["combat_adapter"])
            self.assertEqual(h["combat_adapter_mode"], "none")

            lm = client.list_models(refresh=True)
            self.assertTrue(lm["ok"])
            self.assertEqual(len(lm["available_models"]), 1)

            sm = client.select_model("native_v22_advisor_ema.pt", character="IRONCLAD")
            self.assertTrue(sm["ok"])
            self.assertEqual(sm["selection_mode"], "manual")
            self.assertEqual(sm["model_file"], "native_v22_advisor_ema.pt")

            la = client.list_adapters(refresh=True)
            self.assertTrue(la["ok"])
            self.assertEqual(la["available_adapters"][0]["file"], "combat_adapter_bf16.pt")

            sa = client.select_adapter("combat_adapter_bf16.pt")
            self.assertTrue(sa["ok"])
            self.assertEqual(sa["combat_adapter"], "combat_adapter_bf16.pt")
            self.assertEqual(sa["combat_adapter_mode"], "combat_fork_top2")

            inf = client.infer(101, "run-abc", b"FAKE_OBS", prev_action=-1, peek=False)
            self.assertTrue(inf["ok"])
            self.assertEqual(inf["id"], 101)
            self.assertEqual(inf["combat_adapter"], "combat_adapter_bf16.pt")
            self.assertIsNone(inf["explain"])
            self.assertEqual(inf["actions"][0]["row"], 1)

            # Peek should not record into game history.
            inf_peek = client.infer(102, "run-abc", b"FAKE_OBS", prev_action=1, peek=True)
            self.assertTrue(inf_peek["ok"])
            self.assertEqual(self.engine.games["run-abc"], [-1])

            # Server-side NaN trap returns ok=false error instead of sending illegal NaN JSON.
            self.engine.inject_nan_once = True
            nan_resp = client.infer(103, "run-abc", b"FAKE_OBS")
            self.assertFalse(nan_resp["ok"])
            self.assertEqual(nan_resp["id"], 103)
            self.assertIn("encode error", nan_resp["error"])

            # Reload with explicit combat_adapter=none unloads adapter.
            rel = client.reload("IRONCLAD-s49r4-h18-v97070-ema.pt", weights="ema", rules_mode="free", combat_adapter="none")
            self.assertTrue(rel["ok"])
            self.assertIsNone(rel["combat_adapter"])
            self.assertEqual(rel["combat_adapter_mode"], "none")

            rst = client.reset("run-abc")
            self.assertTrue(rst["ok"])
            self.assertTrue(rst["cleared"])

            ux = client.set_ux_guard(True)
            self.assertTrue(ux["ok"])
            self.assertTrue(ux["ux_guard_enabled"])

    def test_timeout_and_auto_reconnect_recovery(self) -> None:
        # 1. Timeout handling on slow response.
        self.engine.sleep_next_s = 0.35
        with AdvisorClient("127.0.0.1", self.port, timeout=0.10, auto_reconnect=False) as slow_cli:
            with self.assertRaises((socket.timeout, TimeoutError)):
                slow_cli.hello()

        # 2. Server drops connection mid-session -> auto_reconnect recovers transparently.
        with AdvisorClient("127.0.0.1", self.port, timeout=2.0, auto_reconnect=True, reconnect_attempts=2) as cli:
            self.assertTrue(cli.hello()["ok"])
            self.engine.drop_next = True
            resp = cli.hello()
            self.assertTrue(resp["ok"])
            self.assertEqual(cli.reconnect_count, 1)


if __name__ == "__main__":
    unittest.main()
