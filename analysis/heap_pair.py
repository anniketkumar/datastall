"""Validate and summarize the paired Colab rerun from the repository root."""
import ast
import csv
import hashlib
import json
import random
from pathlib import Path
from statistics import mean
from unittest.mock import patch
from zipfile import ZipFile

from analysis.decode import attribute, read_rows
from bench.eviction import EmptyFile


def summarize(archive):
    env = json.loads(archive.read("environment.json"))
    notebook = json.loads(Path("datastall-heap-pair.ipynb").read_text(encoding="utf8"))
    source = "".join(notebook["cells"][3]["source"])
    files = ast.literal_eval(ast.parse(source).body[0].value)
    assert hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest() == env["source_hash"]
    assert env["order"] == ["lru", "belady"] and env["drive_preread"]["files"] == 9469
    previous = 0
    for policy in env["order"]:
        root = f"full-{policy}-50-n0-r1-t0/"
        archive.getinfo(root + "complete")
        config = json.loads(archive.read(root + "config.json"))
        expected = dict(seed=18, policy=policy, samples=9469, epochs=3, workers=0,
                        prefetch=0, fraction=.5, disk_share=.5, batch_size=32,
                        storage="drive", device="cuda", gpu="Tesla T4",
                        drive_preread=env["drive_preread"], torch=env["torch"])
        assert all(config[k] == v for k, v in expected.items())
        epochs = read_rows(archive, root + "epochs.csv")
        samples = read_rows(archive, root + "samples.csv")
        steps = read_rows(archive, root + "steps.csv")
        assert [e["epoch"] for e in epochs] == ["0", "1", "2"]
        with patch("cache.tiered.Path", EmptyFile):
            groups = list(attribute(samples, epochs, config))
        for i, e in enumerate(epochs):
            assert previous < int(e["start_ns"]) < int(e["end_ns"])
            previous = int(e["end_ns"])
            keys = list(range(9469))
            random.Random(18 + i).shuffle(keys)
            assert keys == [int(s["key"]) for s in samples if s["epoch"] == str(i)]
            batches = [s for s in steps if s["epoch"] == str(i)]
            assert len(batches) == 296 and sum(int(s["images"]) for s in batches) == 9469
            for field in ("wait", "compute"):
                total = sum(int(s[field + "_ns"]) for s in batches)
                assert total == round(float(e[field + "_s"]) * 1e9)
            rows = [r for r in groups if r["epoch"] == i + 1]
            seconds = float(e["seconds"])
            wait = float(e["wait_s"])
            yield dict(policy=policy, epoch=i + 1, seconds=seconds, wait_s=wait,
                       wait_pct=100 * wait / seconds, compute_s=float(e["compute_s"]),
                       hit_pct=100 * (int(e["ram"]) + int(e["disk"])) / 9469,
                       fetch_s=sum(r["fetch_ns"] for r in rows) / 1e9,
                       decode_s=sum(r["decode_ns"] for r in rows) / 1e9)


if __name__ == "__main__":
    folder = Path("results/heap-pair")
    with ZipFile(folder / "datastall-heap-pair.zip") as archive:
        rows = list(summarize(archive))
        print(archive.read("eviction.txt").decode())
    with (folder / "epochs.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for policy in ("lru", "belady"):
        repeat = [r for r in rows if r["policy"] == policy and r["epoch"] > 1]
        print(policy, {k: mean(r[k] for r in repeat) for k in list(rows[0])[2:]})
