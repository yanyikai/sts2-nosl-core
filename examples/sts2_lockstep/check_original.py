"""Exercise original trace semantics without a game installation, weights, or a simulator."""
import argparse
from contextlib import nullcontext
import gzip
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="SpireNet v2.1 source")
    parser.add_argument("--work", type=Path, help="New directory to retain the synthetic trace fixtures")
    args = parser.parse_args()
    src = args.source.resolve()
    sys.path[:0] = [str(src / "py"), str(Path(__file__).resolve().parents[1])]
    from spire import schema as s
    from spire.proto import parse_frame
    from spire.synth import FrameBuilder
    from spire.vocab import Vocab
    from sts2_lockstep.original import Journal, OriginalAudit, read_trace
    from sts2_lockstep.original_frame import project
    from sts2_lockstep.protocol import check

    vocab = Vocab.load(src / "host/vocab/vocab.json")
    events = []

    class Shadow:
        def __init__(self, *args, **kwargs):
            pass

        def before_action(self, frame, action):
            events.append(("shadow", action))

        def finish(self, frame):
            events.append(("terminal", frame["public"]["outcome"]))

        def close(self):
            pass

    class Host:
        def __init__(self, frame):
            self._env_id = 0
            self._host = SimpleNamespace(last_frame=frame, send_step=lambda x: events.append(("sent", x)))

    def native(builder):
        builder.vocab_hash = vocab.hash
        builder.forecast = []
        builder.calc = ([], [], [])
        return parse_frame(builder.build(), verify_hashes=True)

    if args.work:
        args.work.mkdir(parents=True, exist_ok=False)
    with (nullcontext(args.work) if args.work else TemporaryDirectory()) as directory:
        audit = OriginalAudit(vocab, directory, shadow_factory=Shadow, wire_root=directory, reset_flags=795)
        for character in ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL"):
            b = FrameBuilder()
            b.glob[s.G.KIND], b.glob[s.G.N_SEATS], b.glob[s.G.ASCENSION] = s.Kind.COMBAT, 1, 10
            b.glob[s.G.IN_COMBAT], b.glob[s.G.COMBAT_ROUND] = 1, 2
            cid = vocab.id("character", character)
            b.add(s.Table.SEATS, seat=0, character_id=cid, hp=50, max_hp=60, potion_slots=3)
            b.add(s.Table.CREATURES, kind=s.CreatureKind.PLAYER, pos=0, model_id=cid)
            enemy = b.add(s.Table.CREATURES, kind=s.CreatureKind.ENEMY, pos=0, model_id=2, hp=8, max_hp=10)
            card = b.add(s.Table.CARDS, zone=s.Zone.HAND, pos=0, card_id=2, count=1, energy_cost=1)
            b.add(s.Table.CARDS, zone=s.Zone.DRAW, pos=-1, card_id=2, count=3)
            b.add(s.Table.POTIONS, zone=s.ItemZone.OWNED, slot=2, potion_id=2)
            b.add(s.Table.ACTIONS, verb=s.Verb.END_TURN, src_table=-1, src_row=-1, tgt_row=-1)
            b.add(s.Table.ACTIONS, verb=s.Verb.PLAY_CARD, src_table=s.Table.CARDS, src_row=card, tgt_row=enemy)
            f = native(b)
            frame = project(f, vocab)
            check(frame)
            assert frame["public"]["potions"][:2] == [None, None] and len(frame["public"]["draw"]) == 3
            assert frame["actions"] == [["end"], ["play", 0, "enemy", 0]]
            audit.start(0, SimpleNamespace(seed_id=0, seed="unpublished-test-value", lineup=character))
            audit.wrap_hosts(Host)(f).send_step(1)
            assert events[-2:] == [("shadow", ["play", 0, "enemy", 0]), ("sent", 1)]
            end = FrameBuilder(s.MsgType.TERMINAL)
            end.step_id, end.result = 1, 2
            end.flags = s.FrameFlag.TERMINAL
            end.glob[s.G.N_SEATS], end.glob[s.G.TERMINAL_REASON] = 1, s.TerminalReason.DEATH
            end.add(s.Table.SEATS, character_id=cid, hp=0)
            audit.terminal(0, native(end))
            lines = list(read_trace(Path(directory) / character / "000000.jsonl.gz"))
            assert len(lines) == 3 and lines[-1]["frame"]["public"]["outcome"] == "loss"
            assert "unpublished-test-value" not in str(lines) and lines[1]["chosen"] == frame["actions"][1]
        folder = Path(directory) / "FOOL"
        replayed = folder / "reprojected.jsonl.gz"
        subprocess.run([sys.executable, "-B", Path(__file__).with_name("reproject.py"),
                        "--reader", src / "py", "--vocab", src / "host/vocab/vocab.json",
                        "--wire", folder / "000000.wire.gz", "--out", replayed], check=True)
        assert gzip.decompress(replayed.read_bytes()) == gzip.decompress((folder / "000000.jsonl.gz").read_bytes())
        journal = Journal(directory, "FOOL", 1)
        journal.decision(frame, frame["actions"][0])
        journal.close()
        records = read_trace(journal.partial)
        assert next(records)["type"] == "start" and next(records)["type"] == "step"
        try:
            next(records)
        except EOFError:
            pass
        else:
            raise AssertionError("Incomplete trace was accepted")
    print("Six synthetic characters, pre-STEP sync, partial reads, wire preservation and byte-identical reprojection passed.")


if __name__ == "__main__":
    main()
