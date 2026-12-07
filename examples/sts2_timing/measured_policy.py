"""CPU inference accounting and private snapshots of the exact observations SpireNet consumed."""
from collections import Counter
import gzip
import hashlib
import struct
from time import perf_counter


class MeasuredPolicy:
    def __init__(self, base):
        from sts2_timing.policy import make_policy
        self.policy = make_policy(base)
        self.vocab, self.extra, self.cards = self.policy.vocab, self.policy.extra, self.policy.cards
        net = self.policy.actor.net
        net.register_forward_pre_hook(self.before_forward)
        net.register_forward_hook(self.after_forward)
        self.reset()

    def reset(self):
        self.policy.reset()
        self.policy_s = self.forward_s = self.capture_s = self.projection_s = self.engine_step_s = 0.
        self.frames = []
        self.openings = {}
        self.steps_by_screen = Counter()
        self.forward_calls = 0
        self.sample = None

    def before_forward(self, module, args):
        if self.sample is not None:
            import torch
            tick = perf_counter()
            batch, = args
            hashes = {}
            for key, value in sorted(batch.items()):
                raw = value.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
                hashes[key] = [list(value.shape), str(value.dtype), hashlib.sha256(raw.tobytes()).hexdigest()]
            self.openings[self.sample] = hashes
            self.capture_s += perf_counter() - tick
        self.forward_start = perf_counter()

    def after_forward(self, module, args, output):
        self.forward_s += perf_counter() - self.forward_start
        self.forward_calls += 1

    def choose(self, frame):
        from spire.schema import G, Kind
        if frame.hd_rows >= 0:
            raise ValueError("Hidden observation supplied to the timing policy")
        screen = Kind(int(frame.gvals[G.KIND])).name
        self.sample = screen if screen in ("EVENT", "COMBAT", "MAP") and screen not in self.openings else None
        tick = perf_counter()
        slot = self.policy.choose(frame)
        self.policy_s += perf_counter() - tick
        tick = perf_counter()
        self.steps_by_screen[screen] += 1
        self.frames.append((int(slot), bytes(frame.payload)))
        self.capture_s += perf_counter() - tick
        return slot

    def finish(self, path):
        """Publish the observations after the per-game time interval ended; never feed these back."""
        if len(self.frames) != self.forward_calls:
            raise ValueError("Missing CPU model forward hook")
        with path.open("xb") as stream, gzip.GzipFile(filename="",fileobj=stream,mode="wb",compresslevel=1,mtime=0) as out:
            out.write(b"TIMING_PUBLIC_1\n")
            for slot, payload in self.frames:
                out.write(struct.pack("<iI",slot,len(payload)))
                out.write(payload)
        self.frames.clear()
        return dict(policy_s=self.policy_s, forward_s=self.forward_s, engine_step_s=self.engine_step_s,
                    projection_s=self.projection_s, capture_s=self.capture_s, steps_by_screen=dict(self.steps_by_screen),
                    network_input_hashes=self.openings)


def observations(path):
    from spire.proto import parse_frame
    with gzip.open(path,"rb") as stream:
        if stream.readline()!=b"TIMING_PUBLIC_1\n":
            raise ValueError("Invalid private observation archive")
        while header:=stream.read(8):
            if len(header)!=8: raise EOFError("Partial timing observation")
            slot,size=struct.unpack("<iI",header)
            if not 0<size<=16*1024*1024: raise ValueError("Invalid timing observation size")
            payload=stream.read(size)
            if len(payload)!=size: raise EOFError("Partial timing observation payload")
            frame=parse_frame(payload)
            if frame.hd_rows>=0 or not 0<=slot<frame.n_actions: raise ValueError("Invalid archived observation or choice")
            yield frame,slot
