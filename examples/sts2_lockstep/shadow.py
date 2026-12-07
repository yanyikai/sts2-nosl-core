"""A per-episode sts2-sim referee, driven only by the original model's final action."""

from collections import Counter, deque
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
try:
    import resource
except ImportError:
    resource = None
import subprocess
from tempfile import NamedTemporaryFile
from threading import Thread

if __package__:
    from .protocol import Unsupported, check, compare, key
    from .sim_frame import canonical, selection
    from .smith_dialog import deck_confirmation
    from .run_panel import FLAGS
else:
    from protocol import Unsupported, check, compare, key
    from sim_frame import canonical, selection
    from smith_dialog import deck_confirmation
    from run_panel import FLAGS


@lru_cache(maxsize=32)
def assembly_digest(path, _, size):
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class Engine:
    def __init__(self, dotnet, host, seed, character, timeout):
        if os.name == "nt":
            raise RuntimeError("The lockstep experiment must run on the assigned Linux environment")
        self.timeout = timeout
        self.lines = Queue()
        self.failure = {}
        env = {**os.environ, "STS2_LOCKSTEP_RESET_FLAGS": str(FLAGS[character.upper()]),
               "DOTNET_EnableCrashReport": "0"}
        preexec = (lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, 0))) if resource is not None else None
        self.process = subprocess.Popen([str(dotnet), str(host), seed, character, "--lockstep"],
                                        env=env, preexec_fn=preexec,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        encoding="utf-8", bufsize=1)
        def read_errors():
            # Exception messages can contain private game details. Keep only a managed
            # exception type and the first method name; discard every original stderr line.
            for line in self.process.stderr:
                exception = re.match(r"Unhandled exception\. ([A-Za-z][A-Za-z0-9_.]+):", line)
                method = re.match(r"\s+at ((?:Sts2Sim\.Core\.|PolicyBridge\.|LockstepSource\.)[\w.+<>\x60]+)\(", line)
                if exception:
                    self.failure.setdefault("type", exception[1])
                if method:
                    self.failure.setdefault("method", method[1])
        self.errors = Thread(target=read_errors, daemon=True)
        self.errors.start()
        def read():
            try:
                for line in self.process.stdout:
                    self.lines.put(line)
            finally:
                self.lines.put(None)
        Thread(target=read, daemon=True).start()
        self.seq = -1

    def next(self):
        try:
            line = self.lines.get(timeout=self.timeout)
        except Empty as error:
            raise TimeoutError("Timed out waiting for the next simulator frame") from error
        if line is None:
            try:
                code = self.process.wait(timeout=2)
                self.errors.join(timeout=1)
            except subprocess.TimeoutExpired:
                code = "stdout closed"
            note = ", ".join(self.failure[k] for k in ("type", "method") if k in self.failure)
            raise RuntimeError(f"Simulator exited before a terminal response (exit {code}{', '+note if note else ''})")
        raw = json.loads(line)
        if raw.get("type") == "decision":
            if raw.get("seq") != self.seq + 1:
                raise RuntimeError("Simulator frame sequence changed")
            self.seq += 1
        elif raw.get("type") not in ("terminal", "unsupported"):
            raise RuntimeError("Unexpected simulator message")
        return raw

    def step(self, slot):
        self.process.stdin.write(json.dumps({"seq": self.seq, "slot": slot}) + "\n")
        self.process.stdin.flush()
        return self.next()

    def close(self):
        try:
            self.process.stdin.close()
        except OSError:
            pass
        if self.process.poll() is None:
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    self.process.kill()
        self.process.wait()
        self.process.stdout.close()
        self.errors.join(timeout=1)
        self.process.stderr.close()


class ShadowSession:
    def __init__(self, dotnet, host, seed, character, report, *, panel_index=None,
                 mode="live", timeout=90, reference_sha256=None):
        self.report = Path(report)
        self.report.parent.mkdir(parents=True, exist_ok=True)
        if self.report.exists():
            raise FileExistsError(self.report)
        self.character = character.upper()
        self.build = {}
        for path in (Path(host), Path(host).with_name("Sts2Sim.Core.dll")):
            if path.is_file():
                stat = path.stat()
                self.build[path.name] = assembly_digest(path, stat.st_mtime_ns, stat.st_size)
        self.seed = seed
        self.panel_index = panel_index
        self.mode = mode
        self.reference_sha256 = reference_sha256
        self.engine = None
        self.raw = self.pending = None
        self.ordinal = 0
        self.first = None
        self.tail = deque(maxlen=12)
        self.forced = Counter()
        self.digest = sha256()
        try:
            self.engine = Engine(dotnet, host, seed, character, timeout)
            self.raw = self.engine.next()
        except (OSError, RuntimeError, ValueError) as error:
            self._technical(error)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _end(self, finding):
        if self.first is not None:
            return
        self.first = finding
        value = {"mode": self.mode, "character": self.character, "panel_index": self.panel_index,
                 "simulator_assemblies_sha256": self.build,
                 "matched_original_steps": self.ordinal, "actions_sha256": self.digest.hexdigest(),
                 "simulator_automatic_steps": dict(self.forced), "previous_actions": list(self.tail),
                 "first_difference": finding}
        if self.reference_sha256 is not None:
            value["original_trace_sha256"] = self.reference_sha256
        tmp = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.report.parent,
                                    prefix=self.report.name+".", suffix=".tmp", delete=False) as stream:
                tmp = Path(stream.name)
                json.dump(value, stream, ensure_ascii=False, separators=(",", ":"))
                stream.write("\n")
            if os.name == "nt":
                # Windows rename refuses an existing destination. This path is used by protocol tests.
                tmp.rename(self.report)
            else:
                os.link(tmp, self.report)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
            if self.engine is not None:
                self.engine.close()

    def _technical(self, error):
        message = str(error).replace(self.seed, "[redacted]")[:300]
        self._end({"status": "simulator_or_transport_error", "reason": message})

    def unsupported(self, screen, reason):
        self._end({"status":"bridge_coverage", "screen":screen, "reason":str(reason).replace(self.seed,"[redacted]")[:300]})
        return False

    def _current(self):
        return self.pending if self.pending is not None else canonical(self.raw)

    def _apply(self, view, action):
        sig = key(action)
        if self.pending is not None and action == ["cancel"]:
            self.pending = None
            return
        if sig in view.groups:
            self.pending = selection(view, sig)
            return
        slots = view.bindings.get(sig, [])
        if len(slots) != 1:
            raise Unsupported(f"Selected public action has {len(slots)} matching native slots: {sig}")
        if self.pending is not None:
            confirmation = deck_confirmation(view, self.raw, action, slots[0])
            if confirmation is not None:
                self.pending = confirmation
                return
        self.raw = self.engine.step(slots[0])
        self.pending = None

    def _align(self, original):
        if __package__:
            from .grouped_select import align_selection, forced_choice
        else:
            from grouped_select import align_selection, forced_choice
        check(original)
        budget = original.get("auto_steps", 0)
        if type(budget) is not int or budget < 0:
            raise Unsupported("Invalid original auto-step budget")
        for consumed in range(budget + 1):
            view = self._current()
            view = align_selection(original, view, self.raw, self.pending is not None)
            difference = compare(original, view.frame)
            if difference is None:
                return view
            action = forced_choice(original, view, self.raw)
            if (consumed == budget or view.frame["type"] != "decision" or action is None
                    or (original.get("actions") is not None and len(original["actions"]) == 1)):
                difference.update(original_step=self.ordinal, simulator_step=self.raw.get("seq"),
                                  simulator_floor=view.frame["public"]["floor"], source_auto_steps=budget)
                difference["attribution"] = "unresolved; check configuration and projection before game rules"
                # Screen counts can differ because the engines decompose the same decision differently.
                # Public/candidate mismatches are observations, never an automatic diagnosis of a game-rule bug.
                self._end(difference)
                return None
            self._apply(view, action)
            self.forced[f"{view.frame['screen']}/{action[0]}"] += 1

    def before_action(self, original, action):
        if self.first is not None:
            return False
        try:
            if original.get("type") != "decision" or key(action) not in set(map(key, original.get("actions", []))):
                raise Unsupported("Original selection is absent from its candidate set")
            if original["public"].get("character") != self.character or original["public"].get("ascension") != 10:
                self._end({"status":"configuration_difference","reason":"Original character or ascension does not match"})
                return False
            view = self._align(original)
            if view is None:
                return False
            self._apply(view, action)
            self.tail.append({"seq":self.ordinal, "screen":original["screen"],"floor":original["public"]["floor"],
                              "action":action})
            self.digest.update((key(action)+"\n").encode())
            self.ordinal += 1
            return True
        except (Unsupported, KeyError, IndexError, TypeError) as error:
            return self.unsupported(original.get("screen"), error)
        except (OSError, RuntimeError, ValueError) as error:
            self._technical(error)
            return False

    def finish(self, terminal):
        if self.first is not None:
            return False
        try:
            if terminal.get("type") != "terminal":
                raise Unsupported("Expected a natural original terminal")
            if self._align(terminal) is None:
                return False
            self._end({"status":"matched_terminal", **terminal["public"]})
            return True
        except (Unsupported, KeyError, IndexError, TypeError) as error:
            return self.unsupported("terminal", error)
        except (OSError, RuntimeError, ValueError) as error:
            self._technical(error)
            return False

    def close(self):
        if self.first is None:
            self._end({"status":"incomplete","reason":"Original stream closed before a natural terminal"})
