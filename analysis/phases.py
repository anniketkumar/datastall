"""Summarize paired trials by epoch phase from the Colab result archive."""
import argparse
import csv
import io
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile


def summarize(archive, output):
    groups = defaultdict(list)
    with ZipFile(archive) as z:
        for marker in sorted(n for n in z.namelist() if n.endswith("/complete")):
            run = marker.rsplit("/", 1)[0]
            cfg = json.loads(z.read(run + "/config.json"))
            with z.open(run + "/epochs.csv") as stream:
                epochs = list(csv.DictReader(io.TextIOWrapper(stream)))
            if [int(e["epoch"]) for e in epochs] != list(range(cfg["epochs"])):
                raise ValueError(f"Incomplete epoch series in {run}")
            case = run.rsplit("-r", 1)[0]
            for phase, rows in (("epoch_1", epochs[:1]), ("later_epochs", epochs[1:])):
                if not rows:
                    continue
                key = (case, cfg["samples"], cfg["workers"], cfg["batch_size"],
                       cfg["policy"], cfg["fraction"], cfg["prefetch"], run.endswith("-t1"), phase)
                groups[key].append({
                    "seconds": mean(float(r["seconds"]) for r in rows),
                    "batch_wait_pct": mean(100 * float(r["wait_s"]) / float(r["seconds"]) for r in rows),
                    "retained_hit_pct": mean(100 * (int(r["ram"]) + int(r["disk"])) / cfg["samples"] for r in rows),
                })
    with Path(output).open("w", newline="") as stream:
        writer = csv.writer(stream)
        metrics = ("seconds", "batch_wait_pct", "retained_hit_pct")
        writer.writerow(["case", "samples", "workers", "batch_size", "policy", "fraction",
                         "lookahead", "traced", "phase", "trials",
                         *(m + suffix for m in metrics for suffix in ("_mean", "_sd"))])
        for key, rows in sorted(groups.items()):
            values = [[r[m] for r in rows] for m in metrics]
            writer.writerow([*key, len(rows), *(v for a in values for v in
                             (mean(a), stdev(a) if len(a) > 1 else ""))])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive")
    p.add_argument("output")
    args = p.parse_args()
    summarize(args.archive, args.output)
