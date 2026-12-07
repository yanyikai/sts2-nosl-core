"""Private, compressed original observation stream. No RESET commands are stored."""
import gzip
import json
import os
from pathlib import Path
import struct


MAGIC = b"SPIRE-WIRE-1\n"
PACKET = struct.Struct("<BiiI")  # kind, sequential step, selected native row (-1 for final), payload bytes
ACTION, TERMINAL, INTERRUPTED = 1, 2, 3
TABLES = {795: 20, 6939: 21, 15131: 27, 134216475: 32}


class Wire:
    def __init__(self, root, character, index, flags):
        if flags not in TABLES or flags & 1024:
            raise ValueError("Unaudited wire format")
        folder = Path(root) / character
        folder.mkdir(parents=True, exist_ok=True)
        self.final = folder / f"{index:06d}.wire.gz"
        self.partial = folder / (self.final.name + ".partial")
        if self.final.exists():
            raise FileExistsError(self.final)
        self.raw = self.partial.open("xb")
        self.stream = gzip.GzipFile(filename="", mode="wb", fileobj=self.raw, compresslevel=1, mtime=0)
        self.seq, self.flags = 0, flags
        self.stream.write(MAGIC + json.dumps(dict(character=character, panel_index=index,
                                                   reset_flags=flags)).encode("ascii") + b"\n")

    def native(self, frame, row=None):
        from spire.schema import H
        if frame.hd_rows >= 0 or frame.is_error or frame.step_id != self.seq:
            raise ValueError("Refused hidden, error or nonsequential wire frame")
        bare = frame.is_terminal and frame.table(0).shape[0] == 0
        if int(frame.header[H.N_TABLES]) != TABLES[self.flags] and not bare:
            raise ValueError(f"Unexpected original wire table count {int(frame.header[H.N_TABLES])}")
        if row is None and frame.is_terminal:
            kind, action = TERMINAL, -1
        elif row is not None and not frame.is_terminal and 0 <= row < frame.n_actions:
            kind, action = ACTION, int(row)
        else:
            raise ValueError("Original wire frame and chosen row disagree")
        data = memoryview(frame.payload)
        self.stream.write(PACKET.pack(kind, self.seq, action, data.nbytes))
        self.stream.write(data)
        self.stream.flush()
        if kind == TERMINAL:
            self.close()
        else:
            self.seq += 1

    def interrupt(self, reason):
        if not self.raw.closed:
            data = reason.encode("utf-8")
            self.stream.write(PACKET.pack(INTERRUPTED, self.seq, -1, len(data)) + data)
            self.close()

    def close(self):
        self.stream.close()
        self.raw.flush()
        os.fsync(self.raw.fileno())
        self.raw.close()
        self.partial.rename(self.final)


def records(path):
    """Read only complete packets; EOFError identifies a truncated wire stream."""
    with gzip.open(path, "rb") as stream:
        if stream.readline(32) != MAGIC:
            raise ValueError("Wrong wire file signature")
        head = json.loads(stream.readline(500))
        if head["reset_flags"] not in TABLES:
            raise ValueError("Unknown wire flags")
        yield head
        seq = 0
        while True:
            header = stream.read(PACKET.size)
            if len(header) != PACKET.size:
                raise EOFError("Wire stream ended before a final packet")
            kind, received, row, size = PACKET.unpack(header)
            if kind not in (ACTION, TERMINAL, INTERRUPTED) or received != seq or size > 16 * 1024 * 1024:
                raise ValueError("Invalid wire packet")
            payload = stream.read(size)
            if len(payload) != size:
                raise EOFError("Partial wire packet")
            yield kind, seq, row, payload
            if kind != ACTION:
                if stream.read(1):
                    raise ValueError("Extra bytes after final wire packet")
                break
            seq += 1
