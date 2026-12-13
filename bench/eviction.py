"""Replay the measured seed-18 order with both storage tiers in memory."""
import csv
import io
import platform
from time import perf_counter_ns
from unittest.mock import patch
from zipfile import ZipFile

from cache.tiered import TieredCache


class EmptyFile:
    """Stand in for the disk tier without filesystem calls."""
    def __init__(self, directory):
        pass

    def __truediv__(self, key):
        return self

    def read_bytes(self):
        return b""

    def write_bytes(self, data):
        pass

    def unlink(self, **kwargs):
        pass


class Scan(TieredCache):
    """Original Belady victim choice from c6b9011, timed separately."""
    scan_ns = 0

    def _insert(self, tier, heap, capacity, key, value):
        tier[key] = value
        if len(tier) <= capacity:
            return None

        def next_use(k):
            queue = self.future[k]
            return queue[0] if queue else float("inf")

        start = perf_counter_ns()
        victim = max(tier, key=next_use)
        self.scan_ns += perf_counter_ns() - start
        return victim, tier.pop(victim)


@patch("cache.tiered.Path", EmptyFile)
def replay(order, cls, policy):
    cache = cls(lambda _: b"", order, 2367, policy, disk_slots=2367)
    sources = []
    elapsed = [0, 0]
    try:
        for i, key in enumerate(order):
            source = "ram" if key in cache.ram else "disk" if key in cache.disk else "origin"
            sources.append(source)
            start = perf_counter_ns()
            cache.get(key)
            duration = perf_counter_ns() - start
            if i >= 9469:
                elapsed[source == "origin"] += duration
            elif i == 9468:
                cache.scan_ns = 0
        hits = sum(s != "origin" for s in sources[9469:])
        print(f"{cls.__name__} {policy}: {hits} hits, "
              f"{elapsed[0]/hits/1e6:.4f} ms/hit, {elapsed[1]/(18938-hits)/1e6:.4f} ms/miss, "
              f"{sum(elapsed)/2e9:.4f} s/epoch, victim scans {cache.scan_ns/2e9:.4f} s/epoch")
        return sources
    finally:
        cache.close()


if __name__ == "__main__":
    print(platform.system(), platform.machine(), platform.python_version())
    with ZipFile("results/drive-full/sample-intervals.zip") as archive:
        with archive.open("full-belady-50-n0-r1-t0/samples.csv") as stream:
            order = [int(r["key"]) for r in csv.DictReader(io.TextIOWrapper(stream))]
    assert len(order) == 3 * 9469
    replay(order, TieredCache, "lru")
    heap = replay(order, TieredCache, "belady")
    scan = replay(order, Scan, "belady")
    assert scan == heap and scan[9469:].count("origin") == 9470
