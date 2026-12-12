"""Single-consumer cache with one ordered lookahead producer."""
from collections import OrderedDict, defaultdict, deque, Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory


class TieredCache:
    def __init__(self, read, order, slots, policy, lookahead=0, disk_slots=0, disk_dir=None):
        if policy not in {"none", "lru", "belady"} or min(slots, disk_slots, lookahead) < 0:
            raise ValueError("invalid cache configuration")
        self.read, self.order, self.policy = read, order, policy
        self.capacity = slots if policy != "none" else 0
        self.disk_capacity = disk_slots if policy != "none" else 0
        self.ram, self.disk = OrderedDict(), OrderedDict()
        self.temp = TemporaryDirectory(dir=disk_dir) if self.disk_capacity else None
        self.future = defaultdict(deque)
        if policy == "belady":
            for pos, key in enumerate(order):
                self.future[key].append(pos)
        self.pos = self.scheduled = 0
        self.depth = lookahead
        self.pending = {}
        self.pool = ThreadPoolExecutor(1) if lookahead else None
        self.stats = Counter()

    def _victim(self, tier):
        if self.policy == "lru":
            return next(iter(tier))
        def next_use(key):
            queue = self.future[key]
            return queue[0] if queue else float("inf")
        return max(tier, key=next_use)

    def _schedule(self):
        self.scheduled = max(self.scheduled, self.pos)
        while self.scheduled < min(len(self.order), self.pos + self.depth):
            key = self.order[self.scheduled]
            if key not in self.ram and key not in self.disk and key not in self.pending:
                self.pending[key] = self.pool.submit(self.read, key)
            self.scheduled += 1

    def get(self, key):
        if key != self.order[self.pos]:
            raise ValueError("sampler order diverged")
        if self.policy == "belady":
            self.future[key].popleft()
        if key in self.ram:
            value = self.ram.pop(key)
            source = "ram"
        elif key in self.disk:
            file = self.disk.pop(key)
            value = file.read_bytes()
            file.unlink()
            source = "disk"
        elif key in self.pending:
            task = self.pending.pop(key)
            source = "prefetch_ready" if task.done() else "prefetch_wait"
            value = task.result()
        else:
            value = self.read(key)
            source = "origin"
        self.stats[source] += 1
        if self.capacity:
            self.ram[key] = value
            if len(self.ram) > self.capacity:
                key = self._victim(self.ram)
                value_out = self.ram.pop(key)
                self._demote(key, value_out)
        else:
            self._demote(key, value)
        self.pos += 1
        self._schedule()
        return value

    def _demote(self, key, value):
        if self.disk_capacity:
            path = Path(self.temp.name) / str(key)
            self.disk[key] = path
            if len(self.disk) > self.disk_capacity:
                victim = self._victim(self.disk)
                self.disk.pop(victim).unlink(missing_ok=True)
                if key == victim:
                    return
            path.write_bytes(value)

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=True)
        if self.temp:
            self.temp.cleanup()
