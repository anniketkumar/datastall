"""Decode little-endian tracer records and reject incomplete tails."""
import struct
from pathlib import Path

RECORD = struct.Struct("<QQqqQiiii256s")
HEADER = b"DSIOv2\0\0"
COMPACT = struct.Struct("<QQqqQIIQ")
OPS = ("open", "openat", "read", "pread64", "lseek", "close")
COLUMNS = "start_ns duration_ns offset result requested pid tid op fd path".split()


def compact_events(f):
    while data := f.read(COMPACT.size):
        if len(data) != COMPACT.size:
            raise ValueError(f"partial compact event in {f.name}")
        start, dur, off, result, req, tid, tag, opened = COMPACT.unpack(data)
        op = tag & 7
        if op >= len(OPS):
            raise ValueError(f"invalid operation in {f.name}")
        raw = f.read(256) if op < 2 else None
        if raw is not None and len(raw) != 256:
            raise ValueError(f"partial open path in {f.name}")
        yield (tag >> 3, opened), op, raw, (start, dur, off, result, req, tid)


def records(directory):
    paths = sorted(Path(directory).glob("*.bin"))
    opens = {}
    # Thread buffers can flush out of order. Children can use a parent's open.
    for path in paths:
        with path.open("rb") as f:
            if f.read(8) == HEADER:
                for key, _, raw, event in compact_events(f):
                    if raw is not None:
                        opens[key] = (event[3], raw.split(b"\0",1)[0].decode(errors="replace"))
    for path in paths:
        with path.open("rb") as f:
            if f.read(8) == HEADER:
                pid = int(path.stem)
                for key, op, _, event in compact_events(f):
                    fd, name = opens.get(key, (-1, "<missing open>"))
                    yield (*event[:5], pid, event[5], OPS[op], fd, name)
                continue
            f.seek(0)
            while data := f.read(RECORD.size):
                if len(data) != RECORD.size:
                    raise ValueError(f"partial event at end of {path}")
                start, dur, off, result, req, pid, tid, op, fd, raw = RECORD.unpack(data)
                yield (start, dur, off, result, req, pid, tid, OPS[op], fd,
                       raw.split(b"\0", 1)[0].decode(errors="replace"))


if __name__ == "__main__":
    import csv
    import sys
    w = csv.writer(sys.stdout)
    w.writerow(COLUMNS)
    w.writerows(records(sys.argv[1]))
