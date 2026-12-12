"""Fixed-size, warm-filesystem replay isolates replacement from model compute."""
import csv
import random
import tempfile
from pathlib import Path
from time import perf_counter
from itertools import product

from cache.tiered import TieredCache


def run(output):
    output.mkdir(parents=True,exist_ok=True)
    n = 200
    with tempfile.TemporaryDirectory() as tmp, (output/"replay.csv").open("w",newline="") as f:
        root = Path(tmp)
        paths = [root/str(k) for k in range(n)]
        for k,path in enumerate(paths):
            path.write_bytes(k.to_bytes(2,"little") * 2048)
        writer = csv.writer(f)
        writer.writerow(["rep","epoch","policy","capacity_pct","lookahead","seconds","ram","disk","prefetch_ready","prefetch_wait","origin"])
        for rep in range(3):
            orders = [random.Random(17+rep+e).sample(range(n),n) for e in range(3)]
            cases = list(product(("none","lru","belady"),(10,25,50,75),(0,8)))
            random.Random(rep).shuffle(cases)
            for policy,pct,depth in cases:
                slots = n*pct//100
                cache = TieredCache(lambda k:paths[k].read_bytes(),sum(orders,[]),slots//2,policy,depth,slots//2,tmp)
                try:
                    for e,order in enumerate(orders):
                        prev = cache.stats.copy()
                        t = perf_counter()
                        for k in order:
                            value = cache.get(k)
                            if int.from_bytes(value[:2],"little") != k:
                                raise ValueError("cache returned the wrong record")
                        elapsed = perf_counter()-t
                        delta = cache.stats-prev
                        assert sum(delta.values()) == n
                        writer.writerow([rep,e,policy,pct,depth,elapsed,
                                         *(delta[k] for k in ("ram","disk","prefetch_ready","prefetch_wait","origin"))])
                finally:
                    cache.close()


if __name__ == "__main__":
    import sys
    run(Path(sys.argv[1]))
