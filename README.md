# Datastall

Datastall measures how long ResNet-18 waits for image batches. It combines a Linux I/O tracer, a sampler-aware cache and PyTorch benchmarks on Colab and Google Drive.

**Heap Belady cut repeat epoch time by 4.84% in a matched Colab T4 run.** With room for half of 9,469 Imagenette images, it reached the hit ceiling (49.99% versus 15.22% for LRU). Repeat epochs averaged **92.24 seconds versus 96.93 seconds**. Both policies used the same shuffled order after a shared Drive pre-read.

The cache stores JPEG bytes. Decoding and transforms still took 52.15 seconds of Belady’s 63.76 seconds waiting for batches. In a separate sweep, two standard DataLoader workers took **34 seconds** per repeat epoch versus **74–77 seconds** for custom lookahead alone.

[Read the study](docs/index.md) · [Open the full experiment in Colab](https://colab.research.google.com/github/anniketkumar/datastall/blob/main/datastall-drive-full.ipynb)

![Repeat epoch times and retained cache hits by sampler seed](docs/drive-full.png)

## Colab results

Run `python -m analysis.heap_pair` to verify the [paired T4 logs](results/heap-pair/datastall-heap-pair.zip) and regenerate the [six epoch measurements](results/heap-pair/epochs.csv). The [study](docs/index.md#how-much-did-heap-belady-save) reports this single seed separately from the earlier linear-scan trials.

The original sweep completed **66 trials** on a Tesla T4, including 57 on the full training split and nine small-dataset controls. Fourteen trials followed a parallel Drive pre-read. The analysis records those separately and reports epoch one alongside repeat epochs. Run `python -m analysis.drive` from the repository root to reproduce the tables and figure. [Trial data](results/drive-full/trials.csv) · [Phase summary](results/drive-full/epoch-phases.csv) · [Measurement ZIP](results/drive-full/drive-measurements.zip)

Run `python -m analysis.decode` to reproduce the [fetch and decode plot](docs/decode.png) and [timing totals](results/drive-full/sample-times.csv) from the measurement ZIP and [five seed 18 sample logs](results/drive-full/sample-intervals.zip).

Run `python -m bench.eviction` to [measure the scan and heap without file I/O](docs/index.md#could-eviction-explain-the-494-second-fetch-gap). The [two-trial Colab notebook](https://colab.research.google.com/github/anniketkumar/datastall/blob/main/datastall-heap-pair.ipynb) compares heap Belady with LRU using the existing full Drive dataset and a shared pre-read.

The measurement ZIP contains every trial’s configuration, epoch totals, training steps and GPU samples. The original export also contains per-image logs used to verify the shuffled order. Its SHA-256 digest is `9f627ee9268dd0012035e3f31ffeda8f3dbd1cd462f2a431c3574e07fd2ac847`.

The [Colab GPU and Drive study](docs/index.md#colab-gpu-training) includes 138 Tesla T4 trials. The [per-run measurements](results/colab/runs.csv), [raw result archive](results/colab/datastall-colab-results.zip) and [self-contained notebook](datastall-colab.ipynb) are available for analysis and reproduction.

## Local validation

Use a 64-bit little-endian Linux or WSL environment with Python 3.10+, a C compiler and make. Run commands from the repository root. Install a matching PyTorch and torchvision pair for the intended CUDA or CPU runtime. Colab GPU runtimes usually supply both.

```bash
python -m pip install -r requirements.txt
make -C tracer
python -m bench.validate results/validation
python -m bench.smoke results/runs/smoke-01
```

The validator checks counts, offsets, child processes and worker threads, runs three baseline/tracer pairs, and compares with a path-filtered syscall summary when `strace` is on PATH. The smoke run creates 12 JPEGs, compares bytes across formats, trains on CPU, and generates reports. Give each new smoke run a fresh directory.

## Prepare Imagenette

Download and unpack Imagenette on the target storage. The folder manifest references the original images. Tar and HDF5 preparation write self-contained copies into fresh directories. The tar writer pairs each image with a WebDataset class member. The reader uses manifest offsets and keeps the current shard open per thread. Sequential order follows archive layout. HDF5 stores the original compressed image bytes in one concatenated array. [Imagenette dataset](https://github.com/fastai/imagenette)

```bash
mkdir -p data
curl -fL https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz -o data/imagenette2.tgz
tar -xzf data/imagenette2.tgz -C data
for fmt in folder tar hdf5; do
  python -m bench.data data/imagenette2/train "data/$fmt" "$fmt"
done
python -m bench.train data/folder/manifest.json results/runs/baseline --workers 2
```

## Run the study

Each sweep defaults to three independent replicates, three epochs per replicate, paired sampler seeds across configurations and a fresh cache per run. Worker and format slices exercise ordinary DataLoader concurrency. The cache slice uses one ordered consumer and one lookahead thread so all policies see the same demand stream. Pass `--device cpu` for CPU-only training. GPU measurements use NVML device index 0 by default. Set `DATASTALL_NVML_INDEX` to the physical GPU index assigned to the process if necessary.

```bash
python -m bench.sweep workers data/folder/manifest.json results/runs/local-workers
for fmt in folder tar hdf5; do
  python -m bench.sweep formats "data/$fmt/manifest.json" "results/runs/local-$fmt" --trace --prefix data
done
python -m bench.sweep overhead data/folder/manifest.json results/runs/local-overhead --prefix data
python -m bench.sweep cache data/folder/manifest.json results/runs/local-cache --disk-dir /tmp
python -m analysis.report summary results/runs
python -m analysis.report trace results/runs/local-folder/formats-00-r0-t1 results/runs/local-folder/formats-00-r0-t1-trace
```

For the Drive slice, mount Drive in Colab, place both the image tree and prepared datasets there, and pass their manifest paths, a new output root, `--storage drive` and `--disk-dir /content`. Use a distinct output root for each manifest and configuration. Completed runs within a sweep are skipped. Move incomplete runs and their trace directories aside before retrying.

**Page cache matters.** These examples record the page-cache state as uncontrolled. For cold-start comparisons on a dedicated Linux runtime, append `--drop-caches` to each sweep. This explicitly syncs and drops the kernel page cache before every child run and requires a writable privileged sysctl. A read-only Colab sysctl will stop the run. Report uncontrolled runs separately or use a working set larger than available RAM. Epochs after the first include natural warming. Drive and host-side caches can remain warm.

## Read the outputs

| File | Measurement |
| --- | --- |
| `steps.csv` | Time blocked on fetching each batch and synchronized transfer, forward, backward and optimizer time |
| `epochs.csv` | Wall time including iterator setup, throughput, zero-utilization sample percentage, wait/compute totals and demand sources |
| `gpu.csv`, `samples.csv` | Monotonic NVML samples and per-image fetch/decode-plus-transform intervals |
| `*.bin` | Per-process tracer records. Export with `python -m analysis.trace TRACE_DIR > trace.csv` |
| `io-by-epoch.csv` | Bytes, successful opens, adjacent read offsets within files and path switches between reads |
| `timeline.png`, `requests.png` | First two seconds of worker activity with GPU idle observations, and requested read-size distribution |
| `summary.csv`, `overhead.csv`, `cache-*.png` | Across-run means and sample SD, paired traced overhead, and cache-size comparisons |

The timeline's uncolored gaps are outside instrumented sample work and can include collation, queue waits or scheduling. The GPU metric counts NVML observations reporting zero utilization. The 100 ms polling interval and device-level averaging limit attribution to individual steps. Synchronizing each step also affects throughput.

## Cache accounting

Capacity uses sample slots, split evenly between RAM and local disk by default. Set `--disk-share 0` for a single RAM tier. Variable JPEG sizes imply different byte footprints. LRU retains recently demanded samples. Belady uses the farthest next demand within each tier, including the incoming item as a candidate for bypass. The current code uses a next-use heap per tier with lazy removal of stale entries. The original notebooks retain the linear scan used for the published timings. The single-tier, equal-slot model admits optimal demand replacement with bypass. Tiered latency and variable-sized byte budgets have different objectives.

Lookahead adds up to N staged samples in RAM outside retained capacity. A ready hit means RAM, local disk, or a completed staged fetch. In-flight requests that block are counted separately. No-cache plus lookahead uses the staging buffer alone. Each run starts empty and retains entries across epochs. Analysis averages post-first-epoch values within each run before calculating across-run variation.

## Tracer coverage

The shim wraps the named libc interfaces and their common 64-bit aliases. It timestamps the real call, resolves paths on successful opens, snapshots offsets for reads, and buffers binary records per calling thread. It flushes on full buffers, normal thread/process exit and the intercepted worker `_exit`. Use an existing, writable trace directory and point `DATASTALL_PREFIX` at the data tree to restrict output.

New traces have a version header. Opens carry a 256-byte path field and other operations occupy 56 bytes. Decode all process files from a run together to resolve inherited descriptors. The parser also accepts original 312-byte records. Read/seek/close tracking covers mapped descriptors below 65,536. Descriptor duplication, direct syscalls, mmap, hidden libc calls, inherited descriptors opened before tracing, abrupt termination and aliasing of file offsets can reduce coverage. Per-thread tails in still-running threads can be lost at process exit. NVML and sample instrumentation are independent of the tracer. Check count coverage on the workload before interpreting missing I/O.

## Reproduce the pilot

```bash
python -m bench.pilot results/pilot
python -m analysis.pilot results/pilot/replay.csv docs/replay.png
```

The pilot uses generated equal-sized records on a warm local filesystem. The included results retain the measured tracer cost even though it exceeded the plan's target. The write-up can be served through GitHub Pages from the `docs/` directory.

The [Imagenette CPU results](results/pilot/imagenette/overhead.csv) use the 160-pixel release and a balanced 80-image subset. Reproduce from the unpacked release with the following commands.

```bash
python -m bench.data data/imagenette2-160/train data/cpu-pilot-new folder --per-class 8
OMP_NUM_THREADS=2 python -m bench.sweep overhead data/cpu-pilot-new/manifest.json results/runs/cpu-pilot --prefix data/imagenette2-160/train --device cpu --epochs 3 --batch-size 16 --image-size 96
python -m analysis.report summary results/runs/cpu-pilot
```
