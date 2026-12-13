"""Summarize repeated runs and visualize one instrumented training timeline."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.trace import records, COLUMNS


def summary(root):
    rows = []
    for marker in sorted(root.rglob("complete")):
        run = marker.parent
        config = json.loads((run / "config.json").read_text())
        if config.pop("drive_preread", None) is not None:
            config["drive_access"] = "preread"
        epochs = pd.read_csv(run / "epochs.csv")
        steady = epochs.iloc[1:] if len(epochs) > 1 else epochs
        hits = steady.ram + steady.disk + steady.prefetch_ready
        rate = 100 * hits.sum() / (len(steady) * config["samples"])
        row = {k:v for k,v in config.items() if k not in {"output","seed"}}
        row.update(seed=config["seed"], run=str(run), traced=run.with_name(run.name+"-trace").exists(),
                   seconds=steady.seconds.mean(), hit_pct=rate, batch_wait_pct=(100 * steady.wait_s / steady.seconds).mean(),
                   epoch1_seconds=epochs.iloc[0].seconds,
                   epoch1_batch_wait_pct=100 * epochs.iloc[0].wait_s / epochs.iloc[0].seconds,
                   images_s=steady.images_s.mean())
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("no completed training runs")
    if "drive_access" in df:
        df["drive_access"] = df["drive_access"].fillna("standard")
    df.to_csv(root/"runs.csv", index=False)
    metrics = ["seconds","hit_pct","batch_wait_pct","images_s","epoch1_seconds","epoch1_batch_wait_pct"]
    keys = [k for k in df.columns if k not in {"run","seed",*metrics}]
    df.groupby(keys,dropna=False)[metrics].agg(["count","mean","std"]).to_csv(root/"summary.csv")
    overhead = df[df.run.map(lambda r: Path(r).name.startswith("overhead-"))]
    if len(overhead):
        pairs = overhead.pivot(index=[k for k in keys if k != "traced" and overhead[k].nunique()>1]+["seed"],
                               columns="traced", values="seconds")
        if True in pairs and False in pairs:
            (100*(pairs[True]/pairs[False]-1)).rename("overhead_pct").to_csv(root/"overhead.csv")
    cache = df[df.run.map(lambda r: Path(r).name.startswith("cache-"))]
    if len(cache):
        for group, subset in cache.groupby(["manifest","storage","device","disk_share"]):
            fig, axes = plt.subplots(1,2,figsize=(10,4))
            for (policy,depth), frame in subset.groupby(["policy","prefetch"]):
                for ax,metric in zip(axes,["hit_pct","seconds"]):
                    stats = frame.groupby("fraction")[metric].agg(["mean","std"])
                    ax.errorbar(stats.index*100,stats["mean"],stats["std"].fillna(0),
                                marker="o",label=f"{policy}, lookahead {depth}")
            axes[0].set_ylabel("Ready demand hits (%)")
            axes[1].set_ylabel("Epoch time (s)")
            for ax in axes:
                ax.set_xlabel("Retained capacity (% of samples)")
            axes[1].legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(root/f"cache-{subset.index.min()}.png",dpi=150)
            plt.close(fig)


def timeline(run, trace, prefix):
    events = pd.DataFrame(records(trace), columns=COLUMNS).sort_values("start_ns")
    if prefix:
        events = events[events.path.str.startswith(prefix)]
    epochs = pd.read_csv(run/"epochs.csv")
    samples = pd.read_csv(run/"samples.csv")
    gpu = pd.read_csv(run/"gpu.csv")
    totals = []
    reads = events[events.op.isin(["read","pread64"]) & (events.result > 0)].copy()
    if len(reads):
        fig,ax = plt.subplots()
        ax.hist(np.log2(reads.requested.clip(lower=1)),bins=30)
        ax.set(xlabel="Requested size (log2 bytes)",ylabel="Read calls")
        fig.savefig(run/"requests.png")
        plt.close(fig)
    for e in epochs.itertuples():
        io = events[events.start_ns.between(e.start_ns,e.end_ns)]
        rd = io[io.op.isin(["read","pread64"]) & (io.result>0)].copy()
        by = rd.groupby(["pid","tid","path"])
        prev_end = by.offset.shift() + by.result.shift()
        switches = rd.groupby(["pid","tid"]).path.shift()
        totals.append(dict(epoch=e.epoch,bytes=rd.result.sum(),opens=((io.op.isin(["open","openat"])) & (io.result>=0)).sum(),
                           contiguous_fraction=(rd.offset[prev_end.notna()]==prev_end.dropna()).mean(),
                           path_switch_fraction=(rd.path[switches.notna()]!=switches.dropna()).mean()))
    pd.DataFrame(totals).to_csv(run/"io-by-epoch.csv",index=False)
    # A bounded window keeps worker intervals legible on long runs.
    start = epochs.iloc[0].start_ns
    if len(samples):
        start = int(samples.start_ns.min())
    end = start + 2_000_000_000
    fig,ax = plt.subplots(figsize=(11,4))
    workers = sorted(samples.pid.unique())
    for lane,pid in enumerate(workers):
        def spans(frame,left,right):
            return [((l-start)/1e9,(r-l)/1e9) for l,r in zip(frame[left],frame[right]) if l<end and r>start]
        frame = samples[samples.pid==pid]
        ax.broken_barh(spans(frame,"start_ns","decode_ns"),(lane-.3,.6),facecolors="#9ac9db")
        ax.broken_barh(spans(frame,"decode_ns","end_ns"),(lane-.3,.6),facecolors="#dc9741")
        io = events[(events.pid==pid) & (events.start_ns.between(start,end))].copy()
        io["end_ns"] = io.start_ns+io.duration_ns
        ax.broken_barh(spans(io,"start_ns","end_ns"),(lane-.3,.22),facecolors="#18475d")
    idle = gpu[gpu.util_pct==0]
    ax.scatter((idle.time_ns-start)/1e9,[len(workers)]*len(idle),marker="|",color="#b94b46")
    ax.set(xlim=(0,2),yticks=range(len(workers)+1),yticklabels=[str(x) for x in workers]+["GPU idle"],
           xlabel="Seconds from first sample",title="Fetch (blue), traced I/O (navy), decode + transform (amber)")
    fig.tight_layout()
    fig.savefig(run/"timeline.png",dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="action",required=True)
    sub.add_parser("summary").add_argument("root",type=Path)
    t = sub.add_parser("trace")
    t.add_argument("run",type=Path)
    t.add_argument("directory",type=Path)
    t.add_argument("--prefix")
    a = p.parse_args()
    if a.action == "summary":
        summary(a.root)
    else:
        timeline(a.run,a.directory,a.prefix)
