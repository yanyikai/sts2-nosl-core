"""Regenerate a canonical original trace from private audited wire frames, without a game or a model."""
import argparse
from contextlib import contextmanager
from functools import lru_cache
import gzip
import io
import json
import os
from pathlib import Path
import sys


@lru_cache(maxsize=1)
def load_vocab(reader, path):
    sys.path[:0] = [str(reader.resolve(strict=True)), str(Path(__file__).resolve().parents[1])]
    from spire import proto
    from spire.vocab import Vocab
    if not Path(proto.__file__).resolve().is_relative_to(reader.resolve()):
        raise RuntimeError("Use a fresh process for a different original protocol reader")
    return Vocab.load(path)


@contextmanager
def compressed_output(path):
    with path.open("xb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=1, mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="\n") as stream:
                yield stream
        raw.flush()
        os.fsync(raw.fileno())


def project_wire(reader, vocabulary, wire, destination, expected_header=None):
    vocab = load_vocab(reader, vocabulary)
    from spire.proto import parse_frame
    from spire.schema import G, H, Kind, SeatCol, Table
    from sts2_lockstep.original_frame import ProjectionGap, SCREENS, project
    from sts2_lockstep.wire import ACTION, INTERRUPTED, TABLES, records

    source = records(wire)
    head = next(source)
    if expected_header is not None and head != expected_header:
        raise ValueError("Wire identity disagrees with the registered role/index/flags")
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(destination.name + ".partial")
    if destination.exists():
        raise FileExistsError(destination)
    with compressed_output(tmp) as out:
        def emit(obj):
            out.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
        emit(dict(type="start", schema=1, character=head["character"], panel_index=head["panel_index"]))
        for kind, seq, row, payload in source:
            if kind == INTERRUPTED:
                frame = dict(type="interrupted", reason=payload.decode())
                emit(dict(type="finish", seq=seq, frame=frame))
                continue
            native = parse_frame(payload, verify_hashes=True)
            seats = native.table(Table.SEATS)
            if (native.hd_rows >= 0 or native.is_error or native.step_id != seq or native.vocab_hash != vocab.hash
                    or len(seats) and (int(native.header[H.N_TABLES]) != TABLES[head["reset_flags"]] or
                    vocab.name("character", int(seats[0, SeatCol.CHARACTER_ID])) != head["character"])):
                raise ValueError(f"Wire contract mismatch at step {seq}")
            if native.is_terminal != (kind != ACTION):
                raise ValueError(f"Wire kind does not match original frame at {seq}")
            try:
                frame = project(native, vocab)
            except ProjectionGap as error:
                frame = dict(type="bridge_coverage", screen=SCREENS[Kind(native.gvals[G.KIND])], reason=str(error))
            if kind == ACTION:
                if not 0 <= row < native.n_actions:
                    raise ValueError(f"Bad native action row at step {seq}")
                chosen = frame["actions"][row] if "actions" in frame else None
                emit(dict(type="step", seq=seq, frame=frame, chosen=chosen))
            else:
                emit(dict(type="finish", seq=seq, frame=frame))
    tmp.rename(destination)
    return {"original_decisions": seq, "original_final_type": frame["type"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", type=Path, required=True, help="SpireNet py/ or matching SpireAdvisor server/")
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--wire", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New .jsonl.gz output file")
    args = parser.parse_args()
    project_wire(args.reader, args.vocab, args.wire, args.out)


if __name__ == "__main__":
    main()
