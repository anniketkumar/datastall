"""Run reproducible slices. Each child owns one fresh model, cache and output."""
import argparse
import itertools
import os
from pathlib import Path
import subprocess
import sys


def cases(slice_name):
    if slice_name == "workers":
        for workers, batch in itertools.product((0,2,4,8), (16,64)):
            yield ["--workers",str(workers),"--batch-size",str(batch)]
    elif slice_name == "cache":
        for policy, frac, depth in itertools.product(("none","lru","belady"),(.1,.25,.5,.75),(0,8)):
            yield ["--policy",policy,"--fraction",str(frac),"--prefetch",str(depth)]
    elif slice_name == "formats":
        for order in ("sequential","shuffle"):
            yield ["--order",order]
    else:
        yield []


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("slice", choices=["workers","cache","formats","overhead"])
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--drop-caches", action="store_true")
    p.add_argument("--trace", action="store_true")
    p.add_argument("--prefix", type=Path, help="absolute dataset directory for trace filtering")
    a, extra = p.parse_known_args()
    for rep in range(a.repeats):
        for case, options in enumerate(cases(a.slice)):
            modes = ([False,True] if rep % 2 == 0 else [True,False]) if a.slice == "overhead" else [a.trace]
            for traced in modes:
                run = a.output / f"{a.slice}-{case:02}-r{rep}-t{int(traced)}"
                if (run / "complete").exists():
                    continue
                if run.exists():
                    raise FileExistsError(f"incomplete run {run}, move it aside before retrying")
                env = os.environ.copy()
                if traced:
                    trace = run.with_name(run.name + "-trace")
                    trace.mkdir(parents=True, exist_ok=False)
                    env.update(DATASTALL_TRACE=str(trace.resolve()), LD_PRELOAD="./tracer/libdatastall.so")
                    if not Path(env["LD_PRELOAD"]).is_file():
                        raise ValueError("build tracer first")
                    if a.prefix:
                        env["DATASTALL_PREFIX"] = str(a.prefix.resolve()) + "/"
                if a.drop_caches:
                    os.sync()
                    Path("/proc/sys/vm/drop_caches").write_text("3\n")
                subprocess.run([sys.executable,"-m","bench.train",str(a.manifest),str(run),*extra,*options,
                                "--seed",str(17+rep),"--page-cache","cold-start" if a.drop_caches else "uncontrolled"],
                               env=env,check=True)
                if traced and not any(p.stat().st_size for p in trace.glob("*.bin")):
                    (run / "complete").unlink()
                    raise RuntimeError(f"empty trace at {trace}, check the prefix and preload library")
