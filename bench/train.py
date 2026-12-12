import argparse
import csv
import io
import json
import os
import platform
import random
import threading
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models import resnet18

from bench.data import Source
from cache.tiered import TieredCache

clock = time.monotonic_ns


class Samples:
    def __init__(self, source, cache, image_size):
        self.source, self.cache = source, cache
        self.transform = transforms.Compose([transforms.Resize((image_size, image_size)), transforms.ToTensor()])

    def __len__(self):
        return len(self.source.entries)

    def __getitem__(self, key):
        start = clock()
        data = self.cache.get(key) if self.cache else self.source.read(key)
        decode = clock()
        with Image.open(io.BytesIO(data)) as img:
            tensor = self.transform(img.convert("RGB"))
        return tensor, self.source.entries[key][3], (os.getpid(), key, start, decode, clock())


class GpuSampler:
    def __init__(self, enabled, writer):
        self.enabled, self.writer = enabled, writer
        self.stop = threading.Event()
        self.samples = []

    def __enter__(self):
        if self.enabled:
            import pynvml
            self.api = pynvml
            self.api.nvmlInit()
            self.handle = self.api.nvmlDeviceGetHandleByIndex(int(os.environ.get("DATASTALL_NVML_INDEX", 0)))
            self.error = None
            self.thread = threading.Thread(target=self.sample)
            self.thread.start()
        return self

    def sample(self):
        try:
            while not self.stop.is_set():
                util = self.api.nvmlDeviceGetUtilizationRates(self.handle).gpu
                entry = (clock(), util)
                self.samples.append(entry)
                self.writer.writerow(entry)
                self.stop.wait(0.1)
        except Exception as exc:
            self.error = exc

    def __exit__(self, *unused):
        if self.enabled:
            self.stop.set()
            self.thread.join()
            self.api.nvmlShutdown()
            if self.error:
                raise RuntimeError("GPU sampler failed") from self.error


def train(a):
    if min(a.epochs, a.batch_size, a.image_size) < 1 or min(a.workers, a.prefetch) < 0:
        raise ValueError("invalid training dimensions")
    if not 0 <= a.fraction <= 1 or not 0 <= a.disk_share <= 1:
        raise ValueError("capacity fractions must be between zero and one")
    if a.workers and (a.policy != "none" or a.prefetch):
        raise ValueError("ordered cache experiments require --workers 0")
    source = Source(a.manifest)
    n = len(source.entries)
    orders = []
    for epoch in range(a.epochs):
        order = list(range(n))
        if a.order == "shuffle":
            random.Random(a.seed + epoch).shuffle(order)
        orders.append(order)
    torch.manual_seed(a.seed)
    model = resnet18(num_classes=len(source.classes)).to(a.device)
    optim = torch.optim.SGD(model.parameters(), lr=0.01)
    cuda = torch.device(a.device).type == "cuda"
    a.output.mkdir(parents=True, exist_ok=False)
    meta = dict(vars(a), format=source.fmt, samples=n, torch=str(torch.__version__),
                platform=platform.platform(), gpu=torch.cuda.get_device_name() if cuda else None)
    (a.output / "config.json").write_text(json.dumps(meta, default=str, indent=2))
    with ExitStack() as stack:
        def csvout(name, fields):
            writer = csv.writer(stack.enter_context((a.output / (name + ".csv")).open("w", newline="")))
            writer.writerow(fields.split())
            return writer
        steps = csvout("steps", "epoch step wait_start_ns wait_ns compute_start_ns compute_ns images")
        epochs = csvout("epochs", "epoch start_ns end_ns seconds images_s gpu_idle_pct wait_s compute_s ram disk prefetch_ready prefetch_wait origin")
        samples = csvout("samples", "epoch pid key start_ns decode_ns end_ns")
        gpu = stack.enter_context(GpuSampler(cuda, csvout("gpu", "time_ns util_pct")))
        cache = None
        if a.policy != "none" or a.prefetch:
            slots = int(n * a.fraction)
            disk = int(slots * a.disk_share)
            cache = TieredCache(source.read, sum_orders(orders), slots - disk, a.policy, a.prefetch, disk, a.disk_dir)
            stack.callback(cache.close)
        ds = Samples(source, cache, a.image_size)
        for epoch, order in enumerate(orders):
            loader = DataLoader(ds, batch_size=a.batch_size, num_workers=a.workers, sampler=order)
            before = cache.stats.copy() if cache else Counter()
            start = clock()
            iterator = iter(loader)
            wait_total = compute_total = 0
            for step in range(len(loader)):
                wait = clock()
                x, y, intervals = next(iterator)
                compute = clock()
                x, y = x.to(a.device), y.to(a.device)
                # BatchNorm supports singleton tails at the default resolution.
                optim.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(model(x), y)
                loss.backward()
                optim.step()
                if cuda:
                    torch.cuda.synchronize()
                end = clock()
                steps.writerow((epoch, step, wait, compute-wait, compute, end-compute, len(y)))
                samples.writerows((epoch, *row) for row in zip(*(v.tolist() for v in intervals)))
                wait_total += compute-wait
                compute_total += end-compute
            del iterator
            end = clock()
            secs = (end-start)/1e9
            utilization = [u for t,u in gpu.samples if start <= t < end]
            idle = 100 * utilization.count(0)/len(utilization) if utilization else ""
            counts = cache.stats-before if cache else Counter(origin=n)
            epochs.writerow((epoch,start,end,secs,n/secs,idle,wait_total/1e9,compute_total/1e9,
                             *(counts[k] for k in ("ram","disk","prefetch_ready","prefetch_wait","origin"))))
    (a.output / "complete").touch()


def sum_orders(orders):
    return [key for epoch in orders for key in epoch]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=["cuda","cpu"], default="cuda")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--order", choices=["shuffle","sequential"], default="shuffle")
    p.add_argument("--policy", choices=["none","lru","belady"], default="none")
    p.add_argument("--fraction", type=float, default=.25)
    p.add_argument("--prefetch", type=int, default=0)
    p.add_argument("--disk-share", type=float, default=.5)
    p.add_argument("--disk-dir", type=Path)
    p.add_argument("--storage", default="local")
    p.add_argument("--page-cache", default="uncontrolled")
    train(p.parse_args())
