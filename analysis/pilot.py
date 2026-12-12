import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(source, target):
    groups = defaultdict(list)
    with source.open() as f:
        for r in csv.DictReader(f):
            if int(r["epoch"]) == 0:
                continue
            key = (r["policy"],int(r["lookahead"]),int(r["capacity_pct"]),int(r["rep"]))
            counts = [int(r[k]) for k in ("ram","disk","prefetch_ready","prefetch_wait","origin")]
            groups[key].append((100*sum(counts[:3])/sum(counts),float(r["seconds"])*1000))
    fig,axes = plt.subplots(1,2,figsize=(10,4.6))
    for policy,color in zip(("none","lru","belady"),("#444444","#bb631d","#16678b")):
        for depth,style in [(0,"-"),(8,"--")]:
            for metric,ax in enumerate(axes):
                means,errors = [],[]
                sizes = [10,25,50,75]
                for size in sizes:
                    runs = [mean(v[metric] for v in groups[policy,depth,size,r]) for r in range(3)]
                    means.append(mean(runs))
                    errors.append(stdev(runs))
                ax.errorbar(sizes,means,errors,color=color,linestyle=style,marker="o",capsize=2,
                            label=f"{policy.upper() if policy=='lru' else policy.capitalize()}, N={depth}")
    axes[0].set_ylabel("Ready demand hits (%)")
    axes[1].set_ylabel("Replay epoch time (ms)")
    for ax in axes:
        ax.set_xlabel("Retained capacity (% of records)")
        ax.grid(axis="y",alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.17,1,1))
    fig.savefig(target,dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    import sys
    plot(Path(sys.argv[1]),Path(sys.argv[2]))
