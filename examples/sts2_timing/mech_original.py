"""Time one authorized original with its production actor and archive native action rows and round trips."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys
from time import perf_counter_ns, sleep


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--role", required=True)
    p.add_argument("--index", required=True, type=int)
    p.add_argument("--warmup", action="store_true")
    args = p.parse_args()
    base = args.base.resolve()
    batch = "warmup" if args.warmup else "panel"
    seed = (args.work / (batch+".txt")).read_text().splitlines()[args.index]
    work = args.work.resolve() / "original" / batch / f"{args.index:03}-{args.role}"
    work.mkdir(parents=True, exist_ok=False)
    (work/"seed.txt").write_text(seed+"\n")
    with (work/"start.claim").open("x") as marker:
        marker.write(f"{args.role} {args.index}\n")
        marker.flush()
        os.fsync(marker.fileno())
    source = base / ("fool" if args.role=="FOOL" else "original") / "spirenet-2.1"
    scripts = base / "code/examples"
    advisor = base / "src/spire-advisor-1.7.2"
    sys.path[:0] = [str(scripts), str(advisor/"server" if args.role=="FOOL" else source/"py")]
    profile = work / "original-profile.jsonl"
    os.environ["SPIREHOST_PROFILE"] = str(profile)
    clocks = []
    pending = None

    def sent(seq, slot):
        nonlocal pending
        if pending is not None:
            raise RuntimeError("Overlapping native replies in a single-environment timing run")
        pending = (int(seq), int(slot), perf_counter_ns())

    def received(frame):
        nonlocal pending
        if pending is None:
            return
        seq, slot, start = pending
        if int(frame.step_id) != seq + 1:
            raise RuntimeError("Native timing and action rows disagree")
        clocks.append([seq,slot,perf_counter_ns()-start])
        pending = None
        # The original host sends the terminal just before it writes its profile.
        if frame.is_terminal:
            for _ in range(200):
                if profile.exists() and profile.stat().st_size and profile.read_bytes().endswith(b"\n"):
                    break
                sleep(.01)

    common = ["--source", str(source), "--seeds", str(work/"seed.txt"), "--out", str(work/"out"),
              "--public-traces", str(work/"trace"), "--wire-traces", str(work/"wire"),
              "--panel-index-offset", str(args.index), "--device", "cpu", "--timings"]
    if args.role == "FOOL":
        from spire import proto
        last_action = None
        old_parse, old_send, old_encode = proto.parse_frame, proto.write_message, proto.encode_step
        def encode(seq, slot):
            nonlocal last_action
            last_action = (seq,slot)
            return old_encode(seq,slot)
        def send(stream, message):
            nonlocal last_action
            if last_action is not None:
                sent(*last_action)
                last_action = None
            return old_send(stream,message)
        def parse(*a,**kw):
            value = old_parse(*a,**kw)
            received(value)
            return value
        proto.parse_frame, proto.encode_step, proto.write_message = parse, encode, send
        script = scripts / "spire_advisor_fool.py"
        options = ["--advisor", str(advisor), "--weights", str(base/"weights/FOOL-s44fr4-h15-v255133-ema.pt"),
                   "--dotnet", str(base/"dotnet/dotnet")]
    else:
        from spire.host import Host
        old_send, old_receive = Host.send_step, Host.receive
        def send(self, slot, **kw):
            sent(self.last_frame.step_id, slot)
            return old_send(self,slot,**kw)
        def receive(self, payload):
            frame = old_receive(self,payload)
            received(frame)
            return frame
        Host.send_step, Host.receive = send, receive
        model = next(m for m in json.loads((source/"models/manifest.json").read_bytes())["models"]
                     if m["character"]==args.role)
        script = scripts / "spire_baseline.py"
        options = ["--character", args.role, "--weights", str(base/"weights"/model["file"]),
                   "--envs","1","--dotnet-root", str(base/"dotnet")]
    sys.argv = [str(script), *common, *options]
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        (work/"roundtrips.json").write_text(json.dumps(clocks)+"\n")


if __name__=="__main__":
    main()
