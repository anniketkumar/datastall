"""Decode little-endian tracer records and reject incomplete tails."""
import struct
from pathlib import Path

RECORD = struct.Struct("<QQqqQiiii256s")
OPS = ("open", "openat", "read", "pread64", "lseek", "close")
COLUMNS = "start_ns duration_ns offset result requested pid tid op fd path".split()


def records(directory):
    for path in sorted(Path(directory).glob("*.bin")):
        with path.open("rb") as f:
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
