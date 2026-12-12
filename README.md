# Datastall

With prefetch disabled and room for half the dataset, Belady raised repeat-epoch cache hits from **15.3% to 50.0%** and reduced epoch time from **1.846 to 1.702 seconds** on a 320-image Colab Drive pilot.

Datastall measures time spent waiting for image batches during ResNet-18 training. A Linux preload tracer records file operations, and a deterministic sampler lets a byte cache look ahead across epoch boundaries. Start with the [pilot study](docs/index.md) and its [raw measurements](results/pilot/).

## Colab results

The [Colab GPU and Drive study](docs/index.md#colab-gpu-training) includes 138 Tesla T4 trials. The [per-run measurements](results/colab/runs.csv), [raw result archive](results/colab/datastall-colab-results.zip) and [self-contained notebook](datastall-colab.ipynb) are available for analysis and reproduction.

The [full Drive follow-up notebook](datastall-drive-full.ipynb) adds a matched vanilla two-worker baseline and the full 9,469-image training split. The [epoch-phase results](results/colab/epoch-phases.csv) report the original pilot’s first and repeat epochs separately, including batch-wait fractions.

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

Capacity uses sample slots, split evenly between RAM and local disk by default. Set `--disk-share 0` for a single RAM tier. Variable JPEG sizes imply different byte footprints. LRU retains recently demanded samples. Belady uses the farthest next demand within each tier, including the incoming item as a candidate for bypass. The single-tier, equal-slot model admits optimal demand replacement with bypass. Tiered latency and variable-sized byte budgets have different objectives.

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
