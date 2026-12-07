"""Length-prefixed binary TCP wire protocol (100% byte-compatible with SpireAdvisor v1.7.4).

Message format (both directions, little-endian uint32):
    [u32 N][N bytes payload]

Request payload (N bytes):
    [u32 J][J bytes UTF-8 JSON header][N - 4 - J bytes OBS binary frame]

Response payload (N bytes):
    [UTF-8 JSON]  (strictly rejects NaN / Infinity / -Infinity)
"""
from __future__ import annotations

import json
import socket
import struct
import time
from typing import Any, Mapping

_U32 = struct.Struct("<I")
MAX_MESSAGE_BYTES = 4 * 1024 * 1024  # 4 MiB (max single OBS frame is ~140 KiB)


class WireError(RuntimeError):
    """Framing, length, JSON, or non-finite value violation on the TCP wire."""


def _reject_nonfinite(token: str) -> Any:
    raise WireError(f"non-finite JSON constant rejected on wire: {token!r}")


def _recv_exact(sock: socket.socket, n: int, *, eof_ok: bool) -> bytearray | None:
    if n == 0:
        return bytearray()
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:])
        if k == 0:
            if got == 0 and eof_ok:
                return None
            raise WireError(f"unexpected EOF after {got} of {n} bytes")
        got += k
    return buf


def read_message(sock: socket.socket, *, max_bytes: int = MAX_MESSAGE_BYTES) -> bytes | None:
    """Read one [u32 N][payload] message. Returns None on clean EOF at a message boundary."""
    head = _recv_exact(sock, _U32.size, eof_ok=True)
    if head is None:
        return None
    (n,) = _U32.unpack(head)
    if n > max_bytes:
        raise WireError(f"message length {n} exceeds limit {max_bytes}")
    body = _recv_exact(sock, n, eof_ok=False)
    assert body is not None
    return bytes(body)


def write_message(sock: socket.socket, payload: bytes | bytearray | memoryview) -> None:
    """Write one [u32 N][payload] message completely."""
    n = len(payload)
    if n > MAX_MESSAGE_BYTES:
        raise WireError(f"outgoing message length {n} exceeds limit {MAX_MESSAGE_BYTES}")
    sock.sendall(_U32.pack(n) + bytes(payload))


def decode_request(payload: bytes) -> tuple[dict[str, Any], bytes]:
    """Split a request payload into (JSON header dict, raw OBS frame bytes)."""
    if len(payload) < _U32.size:
        raise WireError(f"request payload too short ({len(payload)} bytes; need >= 4)")
    (j,) = _U32.unpack_from(payload, 0)
    if _U32.size + j > len(payload):
        raise WireError(
            f"request JSON header length {j} exceeds payload length {len(payload) - _U32.size}"
        )
    raw_json = payload[_U32.size : _U32.size + j]
    try:
        header = json.loads(raw_json.decode("utf-8"), parse_constant=_reject_nonfinite)
    except WireError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise WireError(f"invalid request JSON header: {e}") from e
    if not isinstance(header, dict):
        raise WireError(f"request header must be a JSON object, got {type(header).__name__}")
    frame_bytes = payload[_U32.size + j :]
    return header, frame_bytes


def encode_request(
    header: Mapping[str, Any],
    frame_bytes: bytes | bytearray | memoryview = b"",
) -> bytes:
    """Build a request payload [u32 J][JSON][frame] (without outer message length prefix)."""
    try:
        jb = json.dumps(header, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except ValueError as e:
        raise WireError(f"invalid request header JSON (non-finite value?): {e}") from e
    return _U32.pack(len(jb)) + jb + bytes(frame_bytes)


def encode_response(obj: Mapping[str, Any]) -> bytes:
    """Encode a response JSON payload (strictly rejects NaN / Infinity)."""
    try:
        return json.dumps(obj, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except ValueError as e:
        raise WireError(f"response contains non-finite JSON value: {e}") from e


def decode_response(raw: bytes) -> dict[str, Any]:
    """Decode a response JSON payload (strictly rejects NaN / Infinity)."""
    try:
        obj = json.loads(raw.decode("utf-8"), parse_constant=_reject_nonfinite)
    except WireError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise WireError(f"invalid response JSON: {e}") from e
    if not isinstance(obj, dict):
        raise WireError(f"expected JSON object response, got {type(obj).__name__}")
    return obj


class AdvisorClient:
    """Synchronous TCP client for SpireAdvisor / SpireCombat inference server.

    Supports both strict single-connection calls and automatic reconnect-on-drop
    for resilient selftest and automation tooling.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 47800,
        timeout: float = 30.0,
        *,
        auto_reconnect: bool = False,
        reconnect_attempts: int = 2,
        reconnect_delay_s: float = 0.05,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.timeout = float(timeout)
        self.auto_reconnect = bool(auto_reconnect)
        self.reconnect_attempts = max(0, int(reconnect_attempts))
        self.reconnect_delay_s = max(0.0, float(reconnect_delay_s))
        self._sock: socket.socket | None = None
        self.reconnect_count = 0

    def connect(self) -> "AdvisorClient":
        self.close()
        s = socket.create_connection((self.host, self.port), timeout=self.timeout)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.settimeout(self.timeout)
        self._sock = s
        return self

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    def __enter__(self) -> "AdvisorClient":
        return self.connect()

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _call_once(
        self,
        header: Mapping[str, Any],
        frame_bytes: bytes | bytearray | memoryview = b"",
    ) -> dict[str, Any]:
        if self._sock is None:
            raise WireError("client not connected")
        write_message(self._sock, encode_request(header, frame_bytes))
        raw = read_message(self._sock)
        if raw is None:
            raise WireError("server closed connection before replying")
        return decode_response(raw)

    def call(
        self,
        header: Mapping[str, Any],
        frame_bytes: bytes | bytearray | memoryview = b"",
        *,
        retry: bool | None = None,
    ) -> dict[str, Any]:
        do_retry = self.auto_reconnect if retry is None else bool(retry)
        attempts = (1 + self.reconnect_attempts) if do_retry else 1
        last_exc: Exception | None = None
        for attempt in range(attempts):
            try:
                if self._sock is None:
                    self.connect()
                return self._call_once(header, frame_bytes)
            except (OSError, WireError, TimeoutError) as e:
                last_exc = e
                if not do_retry or attempt + 1 >= attempts:
                    raise
                self.close()
                if self.reconnect_delay_s > 0:
                    time.sleep(self.reconnect_delay_s)
                self.connect()
                self.reconnect_count += 1
        assert last_exc is not None
        raise last_exc

    def hello(self) -> dict[str, Any]:
        return self.call({"op": "hello"})

    def infer(
        self,
        req_id: int,
        game: str,
        frame_bytes: bytes | bytearray | memoryview,
        *,
        prev_action: int = -1,
        peek: bool = False,
    ) -> dict[str, Any]:
        return self.call(
            {
                "op": "infer",
                "id": req_id,
                "game": game,
                "prev_action": prev_action,
                "peek": peek,
            },
            frame_bytes,
        )

    def reset(self, game: str) -> dict[str, Any]:
        return self.call({"op": "reset", "game": game})

    def reload(
        self,
        ckpt: str,
        weights: str = "ema",
        rules_mode: str | None = None,
        combat_adapter: str | None = None,
    ) -> dict[str, Any]:
        hdr: dict[str, Any] = {"op": "reload", "ckpt": ckpt, "weights": weights}
        if rules_mode is not None:
            hdr["rules_mode"] = rules_mode
        if combat_adapter is not None:
            hdr["combat_adapter"] = combat_adapter
        return self.call(hdr)

    def list_models(self, *, refresh: bool = False) -> dict[str, Any]:
        return self.call({"op": "list_models", "refresh": bool(refresh)})

    def select_model(self, model: str, *, character: str | None = None) -> dict[str, Any]:
        hdr: dict[str, Any] = {"op": "select_model", "model": model}
        if character is not None:
            hdr["character"] = character
        return self.call(hdr)

    def list_adapters(self, *, refresh: bool = False) -> dict[str, Any]:
        return self.call({"op": "list_adapters", "refresh": bool(refresh)})

    def select_adapter(self, adapter: str) -> dict[str, Any]:
        return self.call({"op": "select_adapter", "adapter": adapter})

    def set_ux_guard(self, enabled: bool) -> dict[str, Any]:
        return self.call({"op": "set_ux_guard", "enabled": bool(enabled)})
