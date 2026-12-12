"""Prepare portable manifests and read the same encoded images in three formats."""
import argparse
import io
import json
import os
import tarfile
import threading
from pathlib import Path


def prepare(source, output, fmt, shard_size, per_class=None):
    paths = sorted(p for p in source.glob("*/*") if p.suffix.lower() in {".jpeg", ".jpg", ".png"})
    if per_class is not None:
        from itertools import groupby, islice
        if per_class < 1:
            raise ValueError("per-class limit must be positive")
        paths = [path for _, group in groupby(paths, key=lambda p: p.parent)
                 for path in islice(group, per_class)]
    if not paths or shard_size <= 0:
        raise ValueError("expected class/image files and positive shard size")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        raise FileExistsError(f"manifest already exists in {output}")
    classes = sorted({p.parent.name for p in paths})
    entries = []
    from contextlib import ExitStack
    with ExitStack() as stack:
        if fmt == "hdf5":
            import h5py
            db = stack.enter_context(h5py.File(output / "images.h5", "x"))
            blob = db.create_dataset("bytes", (sum(p.stat().st_size for p in paths),), dtype="u1")
            cursor = 0
        for i, path in enumerate(paths):
            size = path.stat().st_size
            if fmt == "folder":
                name, offset = os.path.relpath(path, output), 0
            elif fmt == "tar":
                if i % shard_size == 0:
                    if i:
                        tar.close()
                    name = f"shard-{i // shard_size:05}.tar"
                    tar = stack.enter_context(tarfile.open(output / name, "x", format=tarfile.USTAR_FORMAT))
                extension = "png" if path.suffix.lower() == ".png" else "jpg"
                info = tarfile.TarInfo(f"{i:08}.{extension}")
                info.size = size
                offset = tar.offset + 512
                with path.open("rb") as f:
                    tar.addfile(info, f)
                label = str(classes.index(path.parent.name)).encode()
                info = tarfile.TarInfo(f"{i:08}.cls")
                info.size = len(label)
                tar.addfile(info, io.BytesIO(label))
            else:
                import numpy as np
                name, offset = "images.h5", cursor
                blob[cursor:cursor + size] = np.frombuffer(path.read_bytes(), dtype="u1")
                cursor += size
            entries.append([name, offset, size, classes.index(path.parent.name)])
    (output / "manifest.json").write_text(json.dumps(dict(format=fmt, classes=classes, entries=entries)))


class Source:
    def __init__(self, manifest):
        meta = json.loads(manifest.read_text())
        self.root, self.fmt = manifest.parent, meta["format"]
        self.entries, self.classes = meta["entries"], meta["classes"]
        self.local = None

    def read(self, key):
        name, start, size, _ = self.entries[key]
        path = self.root / name
        if self.fmt == "folder":
            return path.read_bytes()
        if self.local is None:
            self.local = threading.local()
        if getattr(self.local, "name", None) != name:
            if hasattr(self.local, "file"):
                self.local.file.close()
            if self.fmt == "hdf5":
                import h5py
                self.local.file = h5py.File(path, "r")
            else:
                self.local.file = path.open("rb")
            self.local.name = name
        handle = self.local.file
        if self.fmt == "hdf5":
            return handle["bytes"][start:start + size].tobytes()
        handle.seek(start)
        return handle.read(size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("format", choices=["folder", "tar", "hdf5"])
    parser.add_argument("--shard-size", type=int, default=512)
    parser.add_argument("--per-class", type=int, help="take the first N sorted images per class")
    args = parser.parse_args()
    prepare(args.source, args.output, args.format, args.shard_size, args.per_class)
