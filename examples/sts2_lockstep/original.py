"""One-way trace of the original host. Only the live hook may drive the simulator."""
import gzip
import json
import os
from pathlib import Path
from time import perf_counter


class Journal:
    def __init__(self, root, character, panel_index):
        directory = Path(root) / character
        directory.mkdir(parents=True, exist_ok=True)
        self.final = directory / f"{panel_index:06d}.jsonl.gz"
        self.partial = directory / (self.final.name + ".partial")
        for previous in (self.final, self.partial):
            if previous.exists():
                raise FileExistsError(previous)
        claim = directory / f"{panel_index:06d}.claim"
        # Remains after a crash, a completed game or archiving of its trace.
        with claim.open("x", encoding="ascii") as marker:
            marker.write(f"{character} {panel_index}\n")
            marker.flush()
            os.fsync(marker.fileno())
        if os.name == "posix":
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        self.raw = self.partial.open("xb")
        self.stream = gzip.GzipFile(filename="", mode="wb", fileobj=self.raw, compresslevel=1, mtime=0)
        self.seq = 0
        self.closed = False
        self.append({"type": "start", "schema": 1, "character": character, "panel_index": panel_index})

    def append(self, obj):
        self.stream.write((json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                           + "\n").encode())
        self.stream.flush()

    def decision(self, frame, choice):
        self.append({"type": "step", "seq": self.seq, "frame": frame, "chosen": choice})
        self.seq += 1

    def finish(self, frame):
        self.append({"type": "finish", "seq": self.seq, "frame": frame})
        self.close()
        self.partial.rename(self.final)

    def close(self):
        if not self.closed:
            self.stream.close()
            self.raw.flush()
            os.fsync(self.raw.fileno())
            self.raw.close()
            self.closed = True


def read_trace(path):
    """Yield validated complete records. A crashed stream raises EOFError after its intact prefix."""
    seq, finished = 0, False
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        first = json.loads(next(stream))
        if first.get("type") != "start" or first.get("schema") != 1:
            raise ValueError("Unknown trace header")
        yield first
        for line in stream:
            item = json.loads(line)
            if finished or item.get("seq") != seq or item.get("type") not in ("step", "finish"):
                raise ValueError("Trace order is invalid")
            if item["type"] == "step":
                frame = item["frame"]
                if frame["type"] == "decision" and item["chosen"] not in frame["actions"]:
                    raise ValueError("Chosen action is missing from original legal actions")
                seq += 1
            else:
                finished = True
            yield item
        if not finished:
            raise EOFError("Original trace ended before a host terminal or recorded interruption")


class OriginalAudit:
    def __init__(self, vocab, root, offset=0, shadow_factory=None, timings=False, wire_root=None, reset_flags=None):
        self.vocab, self.root, self.offset = vocab, Path(root), offset
        self.shadow_factory = shadow_factory
        self.active = {}
        self.timed = timings
        self.clocks = {}
        self.wire_root, self.reset_flags, self.wires = wire_root, reset_flags, {}

    def start(self, env, job):
        self.interrupt(env, "host_reassigned")
        if job is None:
            return
        index = self.offset + int(job.seed_id)
        journal = Journal(self.root, job.lineup, index)
        self.active[env] = (journal, None)
        if self.wire_root:
            from .wire import Wire
            self.wires[env] = Wire(self.wire_root, job.lineup, index, self.reset_flags)
        if self.timed:
            self.clocks[env] = dict(start=perf_counter(), shadow_start_s=0., projection_s=0., trace_s=0., wire_s=0.,
                                    shadow_step_s=0., shadow_finish_s=0.)
        if self.shadow_factory:
            report = self.root / job.lineup / f"{index:06d}.shadow.json"
            start = perf_counter()
            session = self.shadow_factory(job.seed, job.lineup, report, panel_index=index)
            self.active[env] = (journal, session)
            if self.timed:
                self.clocks[env]["shadow_start_s"] = perf_counter() - start

    def before_action(self, env, native, slot):
        from .original_frame import ProjectionGap, SCREENS, project
        from spire.schema import G, Kind

        journal, session = self.active[env]
        if native.step_id != journal.seq:
            raise RuntimeError("Original host step sequence did not advance exactly once")
        if env in self.wires:
            started = perf_counter()
            self.wires[env].native(native, slot)
            if self.timed:
                self.clocks[env]["wire_s"] += perf_counter() - started
        start = perf_counter()
        try:
            frame = project(native, self.vocab)
            chosen = frame["actions"][slot]
        except ProjectionGap as error:
            screen = SCREENS[Kind(native.gvals[G.KIND])]
            frame = {"type": "bridge_coverage", "screen": screen, "reason": str(error)}
            chosen = None
        projected = perf_counter()
        journal.decision(frame, chosen)
        written = perf_counter()
        if session:
            if chosen is None:
                session.unsupported(frame["screen"], frame["reason"])
            else:
                session.before_action(frame, chosen)
        if self.timed:
            clock = self.clocks[env]
            clock["projection_s"] += projected - start
            clock["trace_s"] += written - projected
            clock["shadow_step_s"] += perf_counter() - written

    def end_timing(self, env, journal):
        if self.timed:
            clock = self.clocks.pop(env)
            clock["episode_wall_s"] = perf_counter() - clock.pop("start")
            clock["decisions"] = journal.seq
            path = journal.final.with_name(journal.final.name.split(".")[0]+".timing.json")
            with path.open("x") as output:
                json.dump(clock, output)

    def terminal(self, env, native):
        from .original_frame import project

        journal, session = self.active[env]
        if native.step_id != journal.seq:
            raise RuntimeError("Original terminal count differs from pre-STEP record")
        if env in self.wires:
            self.wires[env].native(native)
            self.wires.pop(env)
        terminal = project(native, self.vocab)
        journal.finish(terminal)
        try:
            if session and terminal["type"] == "terminal":
                start = perf_counter()
                session.finish(terminal)
                if self.timed:
                    self.clocks[env]["shadow_finish_s"] = perf_counter() - start
        finally:
            if session:
                session.close()
            self.end_timing(env, journal)
            self.active.pop(env)

    def interrupt(self, env, reason):
        if env in self.active:
            journal, session = self.active.pop(env)
            try:
                if env in self.wires:
                    self.wires.pop(env).interrupt(reason)
                if not journal.closed:
                    journal.finish({"type": "interrupted", "reason": reason})
            finally:
                if session:
                    session.close()
                self.end_timing(env, journal)

    def close(self):
        for env in list(self.active):
            self.interrupt(env, "evaluator_ended")

    def wrap_hosts(self, original):
        audit = self

        class SynchronousHost(original):
            def send_step(self, action_index, **kwargs):
                # The writer itself is wrapped because the author's on_decision runs after send_step.
                audit.before_action(self._env_id, self._host.last_frame, action_index)
                return self._host.send_step(action_index, **kwargs)

            def receive(self, item):
                frame = super().receive(item)
                if frame.is_terminal:
                    audit.terminal(self._env_id, frame)
                return frame

            def deliver(self, item):
                frame = super().deliver(item)
                if frame.is_terminal:
                    audit.terminal(self._env_id, frame)
                return frame

        return SynchronousHost
