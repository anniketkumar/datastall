"""Attribute measured sample time to fetch and decode using the logged order."""
import csv
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from cache.tiered import TieredCache


def read_rows(archive, name):
    with archive.open(name) as stream:
        return list(csv.DictReader(io.TextIOWrapper(stream)))


def attribute(samples, epochs, config):
    # Replay keys only. Timings come exclusively from the original sample log.
    order = [int(row["key"]) for row in samples]
    size = config["samples"]
    cache = None
    if config["policy"] != "none":
        if config["prefetch"] or config["workers"]:
            raise ValueError("Replay requires a single consumer with no prefetch")
        slots = int(size * config["fraction"])
        disk = int(slots * config["disk_share"])
        cache = TieredCache(lambda key: b"", order, slots - disk, config["policy"], disk_slots=disk)
    try:
        if len(samples) != size * len(epochs):
            raise ValueError("Unexpected number of samples")
        for index, epoch in enumerate(epochs):
            counts = Counter()
            totals = defaultdict(Counter)
            for row in samples[index * size:(index + 1) * size]:
                if row["epoch"] != epoch["epoch"]:
                    raise ValueError("Sample and epoch logs disagree")
                key = int(row["key"])
                source = "origin"
                if cache:
                    if key in cache.ram:
                        source = "ram"
                    elif key in cache.disk:
                        source = "disk"
                    cache.get(key)
                counts[source] += 1
                start, decode, end = (int(row[k]) for k in ("start_ns", "decode_ns", "end_ns"))
                if not start <= decode <= end:
                    raise ValueError("Invalid sample timestamps")
                group = ("miss" if source == "origin" else "hit") if cache else "all"
                totals[group].update(samples=1, fetch_ns=decode-start, decode_ns=end-decode)
            if cache and any(counts[k] != int(epoch[k]) for k in ("ram", "disk", "origin")):
                raise ValueError(f"Tier counts disagree in epoch {index + 1}")
            for group, values in sorted(totals.items()):
                yield dict(epoch=index + 1, group=group, **values)
    finally:
        if cache:
            cache.close()


def summarize(folder):
    rows = []
    sessions = set()
    with ZipFile(folder / "drive-measurements.zip") as logs, ZipFile(folder / "sample-intervals.zip") as intervals:
        for name in sorted(intervals.namelist()):
            trial = name.split("/")[0]
            config = json.loads(logs.read(trial + "/config.json"))
            sessions.add((config["seed"], Path(config["output"]).parent.parent, "drive_preread" in config))
            epochs = read_rows(logs, trial + "/epochs.csv")
            for row in attribute(read_rows(intervals, name), epochs, config):
                rows.append(dict(trial=trial, seed=config["seed"], **row))
    if len(sessions) != 1:
        raise ValueError("Expected one matched seed, session and Drive condition")
    with (folder / "sample-times.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def plot(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = defaultdict(Counter)
    for row in rows:
        if row["epoch"] in (2, 3) and row["group"] in ("hit", "miss"):
            policy = row["trial"].split("-")[1]
            groups[policy, row["group"]].update(
                {k: row[k] for k in ("samples", "fetch_ns", "decode_ns")})

    labels = [("belady", "hit"), ("belady", "miss"), ("lru", "hit"), ("lru", "miss")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    fig.subplots_adjust(left=.16, right=.98, top=.71, bottom=.14, wspace=.1)
    fig.text(.03, .89, "A cache hit still leaves the JPEG to decode", size=17, weight="bold")
    fig.text(.03, .81, "Mean milliseconds per image   /   50% capacity   /   No lookahead   /   "
             "Zero workers   /   Seed 18, epochs 2–3", color="#48576a")
    for ax, field, title, color in zip(axes, ("fetch_ns", "decode_ns"),
                                       ("Fetch + cache operations", "Decode + transforms"),
                                       ("#a95217", "#08756d")):
        means = [groups[k][field] / groups[k]["samples"] / 1e6 for k in labels]
        bars = ax.barh(range(4), means, height=.55, color=color)
        ax.bar_label(bars, fmt="%.2f", padding=5, weight="bold", color=color)
        ax.set_title(title, loc="left", color=color, weight="bold")
        ax.set(xlim=(0, 5.6), ylim=(3.55, -.55), xticks=range(6))
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e2e8ed")
        ax.tick_params(length=0, pad=7)
        ax.spines[:].set_visible(False)
    axes[0].set_yticks(range(4), ["Belady hit", "Belady miss", "LRU hit", "LRU miss"])
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot(summarize(Path("results/drive-full")), "docs/decode.png")
