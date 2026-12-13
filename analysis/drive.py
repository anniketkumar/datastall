"""Export trial-level measurements and plot the full Imagenette comparisons."""
import csv
import io
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis.phases import summarize


def trial_rows(archive):
    for marker in sorted(name for name in archive.namelist() if name.endswith("/complete")):
        trial = marker.split("/")[0]
        cfg = json.loads(archive.read(trial + "/config.json"))
        epochs = list(csv.DictReader(io.StringIO(archive.read(trial + "/epochs.csv").decode())))
        row = dict(trial=trial, seed=cfg["seed"],
                   drive_access="preread" if "drive_preread" in cfg else "standard",
                   work_dir=Path(cfg["output"]).parent.parent.name)
        for phase, group in (("first", epochs[:1]), ("repeat", epochs[1:])):
            row[phase + "_s"] = mean(float(e["seconds"]) for e in group)
            row[phase + "_wait_pct"] = mean(100 * float(e["wait_s"]) / float(e["seconds"]) for e in group)
            row[phase + "_hits_pct"] = mean(100 * (int(e["ram"]) + int(e["disk"])) / cfg["samples"] for e in group)
            row[phase + "_images_s"] = mean(float(e["images_s"]) for e in group)
        yield row


def plot(rows, target):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    colors = ["#185c81", "#ba541f", "#237667"]
    labels = {"plain-w0": "Zero workers", "lookahead-w0": "Lookahead",
              "plain-w2": "Two workers"}
    for index, seed in enumerate((17, 18, 19)):
        runs = {r["trial"].rsplit("-r", 1)[0]: r for r in rows if r["seed"] == seed}
        for y, key in enumerate(labels):
            run = runs["full-" + key]
            marker = "D" if run["drive_access"] == "preread" else "o"
            axes[0].scatter(run["repeat_s"], y + (index - 1) * .2, marker=marker,
                            color=colors[index], s=45, label=f"Seed {seed}" if y == 0 else None)
        for policy, shape in (("lru", "o"), ("belady", "s")):
            for size in (10, 25, 50, 75):
                run = runs[f"full-{policy}-{size}-n0"]
                axes[1].scatter(size + (index - 1) * 1.4, run["repeat_hits_pct"],
                                marker=shape, color=colors[index], s=38)
    axes[0].set(yticks=range(3), yticklabels=list(labels.values()), ylim=(2.55, -.55),
                xlim=(0, 115), xlabel="Seconds per epoch")
    axes[0].set_title("Time without a retained cache", loc="left", weight="bold")
    axes[1].set(xticks=[10, 25, 50, 75], xlabel="Capacity (% of images)",
                ylabel="Retained hits (%)", ylim=(-4, 84), xlim=(3, 88))
    axes[1].set_title("Cache hits with lookahead off", loc="left", weight="bold")
    axes[1].plot([10, 75], [10, 75], color="#9aa5ad", ls="--", zorder=0)
    axes[1].text(70, 63, "Belady", ha="left")
    axes[1].text(79, 39, "LRU")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.2)
    fig.legend(loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, .1, 1, 1))
    fig.savefig(target, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    folder = Path("results/drive-full")
    source = folder / "drive-measurements.zip"
    summarize(source, folder / "epoch-phases.csv")
    with ZipFile(source) as archive:
        rows = list(trial_rows(archive))
    with (folder / "trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, "docs/drive-full.png")
