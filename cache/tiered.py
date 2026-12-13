"""Single-consumer cache with one ordered lookahead producer."""
from collections import OrderedDict, defaultdict, deque, Counter
from concurrent.futures import ThreadPoolExecutor
from heapq import heapify, heappop, heappush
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
        self.ram_heap, self.disk_heap = [], []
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

    def _priority(self, key):
        future = self.future[key]
        return -future[0] if future else -len(self.order)

    def _insert(self, tier, heap, capacity, key, value):
        tier[key] = value
        if self.policy == "belady":
            # One insertion per tier per demand. Position breaks ties oldest first.
            heappush(heap, (self._priority(key), self.pos, key))
            # A hit advances next use, invalidating the old entry. Bound stale
            # entries even when repeated hits would otherwise grow the heap.
            if len(heap) > 2 * capacity + 1:
                heap[:] = [item for item in heap
                           if item[2] in tier and item[0] == self._priority(item[2])]
                heapify(heap)
        if len(tier) <= capacity:
            return None
        if self.policy == "lru":
            return tier.popitem(last=False)
        while heap:
            priority, _, victim = heappop(heap)
            if victim in tier and priority == self._priority(victim):
                return victim, tier.pop(victim)
        raise RuntimeError("Belady heap lost a resident entry")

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
            evicted = self._insert(self.ram, self.ram_heap, self.capacity, key, value)
            if evicted is not None:
                self._demote(*evicted)
        else:
            self._demote(key, value)
        self.pos += 1
        self._schedule()
        return value

    def _demote(self, key, value):
        if self.disk_capacity:
            path = Path(self.temp.name) / str(key)
            evicted = self._insert(self.disk, self.disk_heap, self.disk_capacity, key, path)
            if evicted is not None:
                victim, old_path = evicted
                old_path.unlink(missing_ok=True)
                if key == victim:
                    return
            path.write_bytes(value)

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=True)
        if self.temp:
            self.temp.cleanup()
