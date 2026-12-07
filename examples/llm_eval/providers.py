"""Pluggable model providers: offline mock heuristic, official HTTP APIs, and official local CLIs.

Zero third-party Python packages required (uses standard library urllib/subprocess).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any
import urllib.error
import urllib.request

from .state_renderer import IndexedAction


SYSTEM_PROMPT = (
    "You are an expert Slay the Spire 2 Ascension 10 (Ironclad) player. "
    "Play strictly from visible state (NoSL). Prioritize surviving Act 1/2/3 and the A10 Double Boss: "
    "calculate lethal and exact incoming damage carefully, preserve HP, manage potions for elites/bosses, "
    "and avoid bloating your deck with weak cards. "
    "ALWAYS respond with a single valid JSON object matching the requested schema—no markdown fences or extra prose."
)

RESPONSE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "choice_id": {"type": "integer"},
        "select_indices": {"type": "array", "items": {"type": "integer"}},
        "combat_queue": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "action": {"type": "string"},
                    "card_index": {"type": "integer"},
                    "target_index": {"type": "integer"},
                    "potion_index": {"type": "integer"},
                },
                "required": ["action"],
                "additionalProperties": False,
            },
        },
        "reason": {"type": "string"},
        "notes": {"type": "string"},
    },
    "required": ["choice_id", "reason"],
    "additionalProperties": False,
}


@dataclass
class ModelCallResult:
    parsed: dict[str, Any] | None
    raw_text: str
    latency_s: float
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Parse a JSON object from raw model text, tolerating fenced code blocks."""
    raw = text.strip()
    if not raw:
        return None
    if raw.startswith("```"):
        lines = raw.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        raw = "\n".join(lines).strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Fallback: scan outermost balanced braces.
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(raw[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            return None
    return None


class BaseProvider:
    name: str = "base"

    def choose(
        self,
        *,
        prompt: str,
        obs: dict[str, Any],
        indexed: list[IndexedAction],
        system_prompt: str = SYSTEM_PROMPT,
    ) -> ModelCallResult:
        raise NotImplementedError


class MockHeuristicProvider(BaseProvider):
    """Deterministic zero-cost heuristic player for dry-runs, throughput tests, and NoSL audits."""

    def __init__(self, emit_queue: bool = True) -> None:
        self.name = "mock_heuristic"
        self.emit_queue = emit_queue

    def choose(
        self,
        *,
        prompt: str,
        obs: dict[str, Any],
        indexed: list[IndexedAction],
        system_prompt: str = SYSTEM_PROMPT,
    ) -> ModelCallResult:
        t0 = time.monotonic()
        decision = obs.get("decision", "")
        choice_id = 0
        select_indices: list[int] | None = None
        combat_queue: list[dict[str, Any]] | None = None

        if decision == "combat_play":
            hand = {int(c["index"]): c for c in (obs.get("hand") or []) if "index" in c}
            incoming = sum(
                int(it.get("damage", 0)) * int(it.get("hits", 1) or 1)
                for e in (obs.get("enemies") or [])
                for it in (e.get("intents") or [])
                if it.get("damage") is not None
            )
            block = int((obs.get("player") or {}).get("block", 0))
            need_block = incoming > block

            best_score = -10**9
            for a in indexed:
                score = -100
                if a.action == "play_card":
                    c = hand.get(int(a.args["card_index"]), {})
                    ctype = str(c.get("type", ""))
                    if need_block and ctype == "Skill":
                        score = 40
                    elif ctype == "Power":
                        score = 50
                    elif ctype == "Attack":
                        score = 30
                    else:
                        score = 20
                elif a.action == "end_turn":
                    score = 0
                elif a.action == "discard_potion":
                    score = -500
                elif a.action == "use_potion":
                    score = -50
                if score > best_score:
                    best_score = score
                    choice_id = a.choice_id

            if self.emit_queue and indexed[choice_id].action == "play_card":
                first = indexed[choice_id]
                first_cidx = int(first.args["card_index"])
                first_card = hand.get(first_cidx, {})
                rem_energy = int(obs.get("energy", 0)) - int(first_card.get("cost", 1) or 0)
                q: list[dict[str, Any]] = [{"action": first.action, **first.args}]
                # Queue a second deterministic basic Strike/Defend if affordable, then end_turn if out of energy.
                used_cards = {first_cidx}
                for a in indexed:
                    if a.action != "play_card":
                        continue
                    cidx = int(a.args["card_index"])
                    if cidx in used_cards:
                        continue
                    c = hand.get(cidx, {})
                    cid_str = str(c.get("id", ""))
                    cost = int(c.get("cost", 99) or 0)
                    if cost <= rem_energy and ("STRIKE" in cid_str or "DEFEND" in cid_str):
                        q.append({"action": a.action, **a.args})
                        used_cards.add(cidx)
                        rem_energy -= cost
                        if len(q) >= 3:
                            break
                if rem_energy <= 0:
                    q.append({"action": "end_turn"})
                if len(q) >= 2:
                    combat_queue = q
        elif decision == "card_select":
            for a in indexed:
                if a.choose is not None:
                    choice_id = a.choice_id
                    need = int(a.choose.get("min", 1))
                    select_indices = list(a.choose.get("from", []))[:need]
                    break
        elif decision == "card_reward":
            # Keep deck trim after 18 cards.
            deck_sz = len((obs.get("player") or {}).get("deck") or [])
            if deck_sz >= 18:
                for a in indexed:
                    if a.action == "skip_card_reward":
                        choice_id = a.choice_id
                        break
        elif decision == "shop":
            for a in indexed:
                if a.action == "leave_room":
                    choice_id = a.choice_id
                    break
        elif decision == "rest_site":
            player = obs.get("player") or {}
            low_hp = int(player.get("hp", 50)) < 0.6 * max(1, int(player.get("max_hp", 80)))
            for a in indexed:
                lbl = a.label.lower()
                if low_hp and "rest" in lbl:
                    choice_id = a.choice_id
                    break
                if (not low_hp) and ("smith" in lbl or "upgrade" in lbl):
                    choice_id = a.choice_id
                    break
        elif decision == "rewards":
            for a in indexed:
                if a.action == "take_reward":
                    choice_id = a.choice_id
                    break
            else:
                for a in indexed:
                    if a.action == "proceed":
                        choice_id = a.choice_id
                        break

        payload: dict[str, Any] = {"choice_id": choice_id, "reason": f"mock:{decision}"}
        if select_indices is not None:
            payload["select_indices"] = select_indices
        if combat_queue is not None:
            payload["combat_queue"] = combat_queue
        raw = json.dumps(payload, ensure_ascii=False)
        return ModelCallResult(parsed=payload, raw_text=raw, latency_s=time.monotonic() - t0)


class OpenAICompatProvider(BaseProvider):
    """Direct HTTP client for OpenAI-compatible chat/completions APIs (OpenAI, Zhipu GLM, OpenRouter, vLLM)."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key_env: str = "OPENAI_API_KEY",
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        timeout_s: float = 120.0,
        use_json_mode: bool = True,
    ) -> None:
        self.name = f"openai_compat:{model}"
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.use_json_mode = use_json_mode

    def choose(
        self,
        *,
        prompt: str,
        obs: dict[str, Any],
        indexed: list[IndexedAction],
        system_prompt: str = SYSTEM_PROMPT,
    ) -> ModelCallResult:
        api_key = (os.environ.get(self.api_key_env, ""))
        if not api_key:
            return ModelCallResult(None, "", 0.0, error=f"missing_env:{self.api_key_env}")

        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
        }
        if self.use_json_mode:
            body["response_format"] = {"type": "json_object"}
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        if self.temperature is not None:
            body["temperature"] = self.temperature

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
            return ModelCallResult(None, "", time.monotonic() - t0, error=f"http_{exc.code}: {err_body}")
        except Exception as exc:
            return ModelCallResult(None, "", time.monotonic() - t0, error=f"request_error: {exc}")

        latency = time.monotonic() - t0
        msg = ((data.get("choices") or [{}])[0].get("message") or {})
        raw_text = str(msg.get("content") or "")
        usage = data.get("usage") or {}
        comp_details = usage.get("completion_tokens_details") or {}
        parsed = extract_json_object(raw_text)
        return ModelCallResult(
            parsed=parsed,
            raw_text=raw_text,
            latency_s=latency,
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            reasoning_tokens=int(comp_details.get("reasoning_tokens") or 0),
            error=None if parsed is not None else "json_parse_failed",
        )


class GeminiAPIProvider(BaseProvider):
    """Direct HTTP client for the official Google Gemini generateContent REST API."""

    def __init__(
        self,
        *,
        model: str,
        api_key_env: str = "GEMINI_API_KEY",
        thinking_budget: int | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        self.name = f"gemini_api:{model}"
        self.model = model
        self.api_key_env = api_key_env
        self.thinking_budget = thinking_budget
        self.timeout_s = timeout_s

    def choose(
        self,
        *,
        prompt: str,
        obs: dict[str, Any],
        indexed: list[IndexedAction],
        system_prompt: str = SYSTEM_PROMPT,
    ) -> ModelCallResult:
        api_key = (os.environ.get(self.api_key_env, ""))
        if not api_key:
            return ModelCallResult(None, "", 0.0, error=f"missing_env:{self.api_key_env}")

        gen_cfg: dict[str, Any] = {"responseMimeType": "application/json"}
        if self.thinking_budget is not None:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": self.thinking_budget}

        body = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": gen_cfg,
        }
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
            method="POST",
        )
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
            return ModelCallResult(None, "", time.monotonic() - t0, error=f"http_{exc.code}: {err_body}")
        except Exception as exc:
            return ModelCallResult(None, "", time.monotonic() - t0, error=f"request_error: {exc}")

        latency = time.monotonic() - t0
        parts = (((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or [])
        raw_text = "".join(str(p.get("text") or "") for p in parts if not p.get("thought"))
        usage = data.get("usageMetadata") or {}
        parsed = extract_json_object(raw_text)
        return ModelCallResult(
            parsed=parsed,
            raw_text=raw_text,
            latency_s=latency,
            input_tokens=int(usage.get("promptTokenCount") or 0),
            output_tokens=int(usage.get("candidatesTokenCount") or 0),
            reasoning_tokens=int(usage.get("thoughtsTokenCount") or 0),
            error=None if parsed is not None else "json_parse_failed",
        )


class CodexCLIProvider(BaseProvider):
    """Official non-interactive Codex CLI adapter (`codex exec --ephemeral --output-schema`)."""

    def __init__(
        self,
        *,
        model: str,
        binary: str = "codex",
        reasoning_effort: str | None = None,
        timeout_s: float = 180.0,
    ) -> None:
        self.name = f"codex_cli:{model}"
        self.model = model
        self.binary = shutil.which(binary) or binary
        self.reasoning_effort = reasoning_effort
        self.timeout_s = timeout_s
        self._schema_file = Path(tempfile.gettempdir()) / "sts2_llm_eval_schema.json"
        self._schema_file.write_text(json.dumps(RESPONSE_JSON_SCHEMA, indent=2), encoding="utf-8")

    def choose(
        self,
        *,
        prompt: str,
        obs: dict[str, Any],
        indexed: list[IndexedAction],
        system_prompt: str = SYSTEM_PROMPT,
    ) -> ModelCallResult:
        out_path = Path(tempfile.gettempdir()) / f"sts2_codex_last_{os.getpid()}_{time.monotonic_ns()}.txt"
        cmd = [
            self.binary,
            "exec",
            "-m",
            self.model,
            "--ephemeral",
            "--sandbox",
            "read-only",
            "--skip-git-repo-check",
            "--output-schema",
            str(self._schema_file),
            "-o",
            str(out_path),
            "--json",
            "-",
        ]
        if self.reasoning_effort:
            cmd.extend(["-c", f'model_reasoning_effort="{self.reasoning_effort}"'])

        full_prompt = f"{system_prompt}\n\n{prompt}\n"
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                input=full_prompt,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_s,
            )
        except Exception as exc:
            return ModelCallResult(None, "", time.monotonic() - t0, error=f"codex_exec_error: {exc}")

        latency = time.monotonic() - t0
        raw_text = ""
        if out_path.exists():
            raw_text = out_path.read_text(encoding="utf-8", errors="replace").strip()
            try:
                out_path.unlink()
            except OSError:
                pass
        in_tok = out_tok = 0
        for line in proc.stdout.splitlines():
            if not line.lstrip().startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            usage = ev.get("usage") or {}
            if isinstance(usage, dict):
                in_tok = max(in_tok, int(usage.get("input_tokens") or 0))
                out_tok = max(out_tok, int(usage.get("output_tokens") or 0))
        if proc.returncode != 0 and not raw_text:
            return ModelCallResult(
                None,
                "",
                latency,
                input_tokens=in_tok,
                output_tokens=out_tok,
                error=f"codex_exit_{proc.returncode}: {(proc.stderr or proc.stdout)[:240]}",
            )
        parsed = extract_json_object(raw_text)
        return ModelCallResult(
            parsed=parsed,
            raw_text=raw_text,
            latency_s=latency,
            input_tokens=in_tok,
            output_tokens=out_tok,
            error=None if parsed is not None else "json_parse_failed",
        )


class GenericHeadlessCLIProvider(BaseProvider):
    """Official headless CLI wrapper for `agy` (Antigravity CLI) or `zcode` (Zhipu ZCode CLI)."""

    def __init__(
        self,
        *,
        kind: str,
        model: str,
        binary: str | None = None,
        extra_args: list[str] | None = None,
        timeout_s: float = 180.0,
    ) -> None:
        self.kind = kind
        self.name = f"{kind}:{model}"
        self.model = model
        default_bin = "agy" if kind == "agy_cli" else "zcode"
        self.binary = shutil.which(binary or default_bin) or (binary or default_bin)
        self.extra_args = list(extra_args or [])
        self.timeout_s = timeout_s

    def choose(
        self,
        *,
        prompt: str,
        obs: dict[str, Any],
        indexed: list[IndexedAction],
        system_prompt: str = SYSTEM_PROMPT,
    ) -> ModelCallResult:
        full_prompt = f"{system_prompt}\n\n{prompt}\n"
        if self.kind == "agy_cli":
            cmd = [self.binary, "--model", self.model, "--output-format", "json", "-p", full_prompt, *self.extra_args]
        else:
            cmd = [self.binary, "--model", self.model, "-p", full_prompt, *self.extra_args]
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_s,
            )
        except Exception as exc:
            return ModelCallResult(None, "", time.monotonic() - t0, error=f"{self.kind}_error: {exc}")

        latency = time.monotonic() - t0
        stdout = proc.stdout.strip()
        if proc.returncode != 0 and not stdout:
            return ModelCallResult(
                None,
                "",
                latency,
                error=f"{self.kind}_exit_{proc.returncode}: {proc.stderr[:240]}",
            )
        # If CLI wraps output in an envelope JSON (e.g. {"result": "..."}), unwrap it cleanly.
        parsed = extract_json_object(stdout)
        if parsed and "choice_id" not in parsed:
            for key in ("result", "response", "text", "output", "content"):
                if isinstance(parsed.get(key), str):
                    inner = extract_json_object(parsed[key])
                    if inner is not None:
                        parsed = inner
                        break
        return ModelCallResult(
            parsed=parsed,
            raw_text=stdout[:2000],
            latency_s=latency,
            error=None if (parsed and "choice_id" in parsed) else "json_parse_failed",
        )


def build_provider(
    *,
    provider: str,
    model: str = "",
    base_url: str = "",
    api_key_env: str = "",
    binary: str = "",
    reasoning_effort: str | None = None,
    timeout_s: float = 120.0,
) -> BaseProvider:
    if provider == "mock_heuristic":
        return MockHeuristicProvider()
    if provider == "openai_compat":
        return OpenAICompatProvider(
            model=model,
            base_url=base_url or "https://api.openai.com/v1",
            api_key_env=api_key_env or "OPENAI_API_KEY",
            reasoning_effort=reasoning_effort,
            timeout_s=timeout_s,
        )
    if provider == "gemini_api":
        return GeminiAPIProvider(
            model=model,
            api_key_env=api_key_env or "GEMINI_API_KEY",
            timeout_s=timeout_s,
        )
    if provider == "codex_cli":
        return CodexCLIProvider(
            model=model,
            binary=binary or "codex",
            reasoning_effort=reasoning_effort,
            timeout_s=timeout_s,
        )
    if provider in ("agy_cli", "zcode_cli"):
        return GenericHeadlessCLIProvider(
            kind=provider,
            model=model,
            binary=binary or None,
            timeout_s=timeout_s,
        )
    raise ValueError(f"Unknown provider: {provider}")
