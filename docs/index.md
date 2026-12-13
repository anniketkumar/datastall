# Where does the next batch wait?

## TL;DR

- **Heap Belady reached the hit ceiling and cut repeat epoch time by 4.84%** in one matched T4 run. At half capacity it retained 50% of 9,469 images versus 15% for LRU.
- **Decoding and transforms still took 52.15 seconds** of Belady’s 63.76 seconds waiting for batches. The cache stores compressed JPEGs.
- **Two PyTorch workers delivered about 2.2× the throughput of eight-image lookahead** in the separate loader sweep. Repeat epochs took 34 seconds versus 74–77 seconds.

### How much did heap Belady save?

After one shared 313-second Drive pre-read, LRU ran first and heap Belady second on the same Tesla T4. Both used seed 18, 2,367 RAM slots, 2,367 local disk slots, zero workers and no lookahead. The pre-read is outside epoch timing. Both application caches started empty.

| Policy | Epoch 1 | Epoch 2 | Epoch 3 | Repeat mean | Repeat batch wait | Repeat hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LRU | 98.44 s | 96.70 s | 97.17 s | 96.93 s | 72.71% | 15.22% |
| Heap Belady | 99.95 s | 91.29 s | 93.18 s | 92.24 s | 69.13% | 49.99% |

Belady finished **4.69 seconds sooner per repeat epoch** on average. Fetch and cache operations fell from 15.58 to 9.93 seconds. Decoding and transforms fell from 53.29 to 52.15 seconds. Overall batch wait fell by 6.72 seconds, while the measured training step time outside the wait grew by 2.02 seconds. The sample intervals sit inside batch wait.

The gain appeared in both repeat epochs. Epoch one had no hits and took 1.51 seconds longer with Belady. This pair covers one seed and one run order with uncontrolled filesystem caches. It gives a within-session comparison with LRU. The earlier scan trials ran in a different session, so the change in epoch time between sessions cannot be attributed solely to the heap.

[Per-epoch measurements](../results/heap-pair/epochs.csv) · [Raw logs and eviction timings](../results/heap-pair/datastall-heap-pair.zip) · [Reproduce the analysis](../analysis/heap_pair.py) · [Run the pair in Colab](https://colab.research.google.com/github/anniketkumar/datastall/blob/main/datastall-heap-pair.ipynb)

## Original 66-trial sweep on Google Drive

![Full Imagenette repeat epochs. Two workers finished in about 34 seconds across all seeds. Belady hit rates followed capacity while LRU stayed below it.](drive-full.png)

Each point represents one seed averaged over epochs two and three. On the left, diamonds mark trials that followed an explicit Drive pre-read. On the right, squares show Belady, circles show LRU, and the dashed line marks the capacity bound. Points at each capacity are offset slightly for readability.

The original sweep used linear scans for Belady eviction and ran each configuration for three epochs. Nine repeated the concurrency controls on the 320-image pilot and 57 used the full training split. ResNet-18 trained on 224 × 224 inputs in batches of 32. Seeds 17, 18 and 19 determined the shuffled orders. The loader returned the same order for every configuration within a seed. The measurements include synchronized GPU steps and exclude the preload tracer.

After a reconnect, a 12-thread pass read all 9,469 JPEGs in **460 seconds** before the last 14 trials. That one-time preparation cost is outside epoch timing. The tables mark these runs with an asterisk. The other runs used the mount as found. Linux and Drive caches were uncontrolled throughout, so epoch one measures an empty application cache with unknown filesystem warmth.

### What did knowing the order buy?

Each image occurs once per epoch. With lookahead off, only images retained across the epoch boundary can hit. Belady used the known future order to evict the most distant next use, allowing an incoming item to bypass the cache. The resulting hits equaled the number of slots in every repeat epoch at 10%, 25%, 50% and 75% capacity. Half the slots were allocated to RAM and the rest to local disk, rounded by whole images.

| 50% capacity, no lookahead | Epoch 1 (s) | Epochs 2–3 (s) | Repeat batch wait | Retained hits |
| --- | ---: | ---: | ---: | ---: |
| LRU · seed 17 | 107.18 | 106.71 | 74.5% | 15.56% |
| Belady · seed 17 | 95.73 | 90.18 | 69.0% | 49.99% |
| LRU · seed 18 | 87.43 | 85.85 | 67.3% | 15.22% |
| Belady · seed 18 | 95.78 | 89.90 | 68.7% | 49.99% |
| LRU · seed 19 | 87.12 | 85.88 | 67.3% | 15.27% |
| Belady · seed 19* | 96.11 | 90.03 | 69.8% | 49.99% |

Seed 18 was the only half-capacity pair recorded in the same notebook session. Belady took **4.05 seconds longer** per repeat epoch there. The seed 17 pair spanned a restart and the seed 19 pair had different pre-read conditions. The pilot’s 7.8% timing gain therefore remains specific to that smaller experiment.

### Why did the extra hits save so little time?

![Belady fetch time averaged 0.57 ms on hits and 3.34 ms on misses. Decode and transforms took about 4.5 ms either way. LRU showed a similar decode cost.](decode.png)

**A hit saved a Drive read, but every image still needed decoding, resizing and conversion to a tensor.** In seed 18, those steps took 42.68 seconds per repeat epoch with Belady, accounting for about 69% of the 61.80 seconds spent waiting for batches. They consumed 89% of measured sample time on hits alone.

**Belady also spent more time fetching and managing bytes overall.** Its 4,735 misses per epoch took 15.80 seconds in the fetch stage, already more than LRU spent on all hits and misses combined (13.57 seconds). Including hits brought Belady to 18.50 seconds. That extra 4.94 seconds outweighed its 0.90-second advantage in decoding and transforms.

Lookahead alone left just **0.39 seconds** of foreground fetch time per repeat epoch, yet decoding and transforms still took **46.96 seconds** of the 48.47 seconds waiting for batches. With two workers, batch wait fell to **3.53 seconds**. Workers can overlap image preparation with training and each other, so their individual intervals cannot be added up to measure loader wait.

The figure pools epochs 2 and 3 for each policy in the same session, with no explicit Drive pre-read. Each bar averages elapsed time per image within its group. The [analysis](../analysis/decode.py) reads the original timestamps from [five sample logs](../results/drive-full/sample-intervals.zip) and reconstructs hits by replaying the logged order from epoch one. RAM, disk and origin counts matched the epoch logs. [Per-epoch totals](../results/drive-full/sample-times.csv) include the first epoch separately.

### Could eviction explain the 4.94-second fetch gap?

**The linear scan was expensive enough to explain the gap.** Across both repeat epochs, a Belady miss averaged 3.34 ms versus 1.65 ms for LRU. Both used Drive, but the two policies missed on different images. The 1.69 ms difference includes any variation in read latency.

To measure the scan directly, run `python -m bench.eviction`. The [microbenchmark](../bench/eviction.py) replays all 28,407 seed 18 requests with 2,367 RAM slots and 2,367 disk slots. Empty values and an in-memory stand-in for disk remove file I/O. Epoch one fills the cache. The timer around the original farthest-next-use search measures victim selection within each cache request. Scan and heap chose the same source tier on every request.

| Local replay, epochs 2–3 | Mean per hit | Mean per miss | Cache time per epoch |
| --- | ---: | ---: | ---: |
| Belady, linear scan | 0.260–0.389 ms | 1.307–1.435 ms | 7.42–8.64 s |
| Belady, heap | 0.003–0.007 ms | 0.005–0.008 ms | 0.04–0.07 s |
| LRU | 0.002–0.004 ms | 0.003–0.004 ms | 0.027–0.034 s |

The ranges cover two local runs on Windows x64 with Python 3.11.9. Victim selection alone took 7.34–8.54 seconds per repeat epoch.

**On the T4 host used for the heap pair, the scan alone took 9.50 seconds per repeat epoch.** The same [I/O-free replay](../results/heap-pair/datastall-heap-pair.zip) measured 9.5939 seconds for all scan-based cache operations, 0.0454 seconds for heap Belady and 0.0221 seconds for LRU. The heap preserved the hit sequence and removed over 99% of the scan implementation’s cache time in replay. That makes the scan a plausible explanation for the original 4.94-second fetch gap. The replay measures cache operations separately from training and cannot establish the exact scan cost on the earlier VM.

### Could ordinary workers do better?

Batch wait is the fraction of epoch wall time blocked in `next(loader)`. Each percentage below is computed per epoch before averaging. Worker startup contributes to elapsed time. The custom thread stages encoded bytes while DataLoader workers can also decode and transform images concurrently.

| Full-split loader | Epoch 1 (s) | Epoch 1 wait | Epochs 2–3 (s) | Repeat wait |
| --- | ---: | ---: | ---: | ---: |
| Zero workers · seed 17 | 105.96 | 72.2% | 105.41 | 72.5% |
| Lookahead · seed 17 | 74.42 | 61.6% | 73.85 | 61.9% |
| Two workers · seed 17 | 547.41 | 94.5% | 33.99 | 14.3% |
| Zero workers · seed 18 | 89.13 | 67.0% | 86.69 | 67.0% |
| Lookahead · seed 18 | 76.61 | 62.0% | 77.34 | 62.7% |
| Two workers · seed 18 | 34.44 | 9.0% | 34.00 | 10.4% |
| Zero workers · seed 19 | 85.51 | 66.6% | 84.53 | 66.8% |
| Lookahead · seed 19* | 76.26 | 64.2% | 77.36 | 63.1% |
| Two workers · seed 19* | 34.92 | 7.3% | 34.11 | 9.0% |

The two-worker and lookahead runs shared a session and pre-read condition within each seed. Two workers delivered **2.17–2.27× the repeat-epoch throughput** of lookahead alone. The 320-image controls also favored two workers on each seed, averaging 1.49 seconds versus 1.95 seconds with lookahead and 2.21 seconds with zero workers.

The 547-second first epoch was the first recorded trial of a resumed session. It spent **517 seconds** waiting for batches. That trial’s next epochs took 33.70 and 34.28 seconds. Including startup, the three epochs together took longer than the corresponding lookahead trial. The logs establish where the time went, while the cause of the initial delay remains unknown.

The accompanying [per-trial table](https://github.com/anniketkumar/datastall/blob/main/results/drive-full/trials.csv) preserves all seeds. The [phase summary](https://github.com/anniketkumar/datastall/blob/main/results/drive-full/epoch-phases.csv) groups trials by pre-read condition and reports the sample standard deviation where multiple seeds are available.

## Synthetic cache replay

The replay used 200 records of 4 KiB each on a local WSL filesystem. Each run visited all records in a new seeded permutation for three epochs. Retained capacity ranged from 10% to 75% of records, split evenly between memory and a local disk directory. The lookahead thread could stage eight additional records. Each point averages the last two epochs within a run, then averages three runs with different seeds. Error bars show one sample standard deviation across runs.

![Ready hit percentage and epoch time across four retained capacities. Solid lines have no prefetching and dashed lines stage up to eight records.](replay.png)

### Replay findings

At half-dataset capacity with prefetch disabled, LRU served **14.3%** of demands from retained storage. Farthest-next-use eviction served **50.0%**. Shuffling between epochs allowed some LRU reuse. Knowing future demands let the cache spend more slots on records that would survive until reuse.

Hit rate and epoch time answer different questions. An extra copy of a warm local file can add file creation, writes, reopening and deletion to a short replay. A ready staged fetch also counts as a hit even when the origin supplied its bytes moments earlier. The raw counters distinguish retained hits, completed prefetches and blocking waits.

## Tracer validation

A C probe used two processes and three threads. The shim recorded 1,500 opens through each open interface, plus 3,000 calls each to read, positioned read, seek and close. A separate path-filtered `strace -f -c` run counted **15,000 syscalls**, including 3,000 kernel `openat` calls. Mean paired elapsed-time overhead on this tight loop was **295% ± 32 percentage points** across three runs. The original format used 312 bytes per event. The revised tracer stores the path on open and uses 56-byte records for reads, seeks and closes. A key containing the opener thread and timestamp survives descriptor reuse and fork.

On the same 15,000-call probe, the original format emitted 4,680,000 bytes and the revised format emitted 1,608,016 bytes, a **65.6% reduction**. Fresh three-pair WSL timings gave overhead of **247% ± 104 percentage points** for the original build and **185% ± 45** for the revised build. The byte saving is exact for this workload. The short timing runs varied substantially, and the change also moved path filtering to open time. The CPU and GPU training measurements below used the original tracer.

## Imagenette CPU training

Three paired runs trained ResNet-18 on the first eight sorted training JPEGs in each of the ten Imagenette-160 classes. Runs used 96-pixel inputs, batches of 16, two CPU compute threads and a single data consumer. The source was on the Windows-mounted filesystem in WSL. The page cache was uncontrolled. Each run contributed its mean over epochs two and three.

| Measurement | Without tracer | With tracer |
| --- | ---: | ---: |
| Seconds per epoch, mean ± SD | 2.60 ± 0.30 | 2.79 ± 0.27 |
| Images per second, mean ± SD | 31.1 ± 3.6 | 29.5 ± 2.8 |

Paired overhead was **7.6% ± 4.6 percentage points**, with individual pairs ranging from 2.4% to 10.9%. The mean exceeded the 5% target. The first traced run recorded 80 image opens and 619,905 bytes read in each epoch. Background host activity varied during these short runs, so small timing differences deserve caution.

![Two seconds of real Imagenette CPU training. The worker row shows fetch, traced I/O and decode-plus-transform intervals. CPU runs have no NVML samples.](imagenette-timeline.png)

## Colab GPU training

### Original 320-image pilot

On a Tesla T4, moving shuffled JPEG reads from Colab local disk to mounted Google Drive increased mean batch wait from **0.519 to 0.896 seconds per epoch**. That accounts for nearly the entire increase in epoch time, from **1.494 to 1.864 seconds**. Host-side batch wait occupied about 35% and 48% of epoch time respectively. NVML polling at 100 ms cannot resolve individual batch stalls.

The study used 320 Imagenette-160 training images, 32 per class, resized to 224 × 224 for ResNet-18. All 138 trials completed three epochs. Each configuration used sampler seeds 17, 18 and 19. Values below are means ± sample SD across the three trials after averaging epochs two and three within each trial. The page cache was uncontrolled. These measurements describe repeated passes over a small dataset on this mount.

### Storage and image layout

Traced runs used batches of 32 and a single data consumer. Sequential tar access on Drive reached **221 images/s**, close to the **223 images/s** local result. Shuffling reduced Drive tar throughput to **179 images/s**. HDF5 had the highest shuffled Drive throughput among the three formats.

| Format and sampler | Local images/s | Drive images/s |
| --- | ---: | ---: |
| JPEG folder, shuffled | 214.2 ± 0.7 | 171.7 ± 1.1 |
| Tar shards, shuffled | 216.8 ± 2.4 | 178.8 ± 5.5 |
| HDF5, shuffled | 209.0 ± 2.5 | 207.6 ± 4.2 |
| JPEG folder, sequential | 217.2 ± 6.9 | 168.3 ± 3.1 |
| Tar shards, sequential | 223.2 ± 10.7 | 221.3 ± 6.7 |
| HDF5, sequential | 204.2 ± 6.5 | 209.6 ± 0.5 |

### Eviction, concurrency and the first epoch

| Drive JPEG policy | Epoch 1 (s) | Epoch 1 batch wait | Epochs 2–3 (s) | Epochs 2–3 batch wait | Epochs 2–3 retained hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| No cache | 2.311 | 40.2% | 1.899 | 49.0% | 0% |
| LRU | 2.339 | 40.4% | 1.846 | 47.9% | 15.3% |
| Belady | 2.318 | 41.6% | 1.702 | 43.8% | 50.0% |
| Lookahead alone | 1.999 | 30.3% | 1.573 | 38.4% | 0% |
| LRU + lookahead | 2.023 | 32.6% | 1.552 | 40.3% | 15.3% |
| Belady + lookahead | 2.061 | 32.8% | 1.548 | 38.1% | 50.0% |

Each row averages three seeds at the 50% nominal capacity setting. Batch wait is time blocked in `next(loader)` divided by epoch wall time, computed within each epoch. Iterator setup contributes to wall time. All six rows started epoch one with an empty application cache and recorded zero retained hits in that epoch. Filesystem and Drive FUSE caches could already have been warm. Across-trial standard deviations for repeat-epoch time were 0.057 s for LRU and 0.060 s for Belady.

The lookahead thread can fetch the next eight images while training or decoding proceeds. Every Drive cache trial above used zero DataLoader workers. The observed 1.23× baseline-to-Belady-plus-lookahead speedup therefore combines eviction with concurrency. Vanilla PyTorch workers can also prepare batches in advance. The original Drive pilot provides no matched two-worker comparison, so it cannot attribute that speedup to knowledge of the future. Ready staged fetches are excluded from the retained-hit column.

The matched two-worker controls in the follow-up above outperformed lookahead alone at both dataset sizes.

![Drive cache sweep showing ready hit rate and epoch time across four capacities, with and without eight-sample lookahead. Error bars show one sample standard deviation.](colab-cache.png)

### DataLoader workers and tracer overhead

On local shuffled JPEGs, two workers gave the highest mean throughput at both batch sizes tested. At batch size 16, moving from zero to two workers raised throughput from **218.1 ± 3.9 to 260.8 ± 4.0 images/s** and cut batch wait from **0.514 to 0.115 seconds per epoch**. Four and eight workers reached 250.7 and 235.8 images/s respectively.

In three separate local JPEG pairs at batch size 32, tracing changed epoch time by **−0.63% ± 2.81 percentage points**. Individual changes ranged from −3.83% to +1.45%, all below the 5% overhead target for this workload. The spread includes both signs and supports no claim that tracing accelerates training.

## Limits

The replay has no image decoding, model compute or remote storage. Its disk tier and origin share one warm filesystem. Slot budgets approximate byte budgets only for similarly sized inputs. The Colab study covers one GPU model and a working set small enough to fit in memory. Drive caching, Colab allocation and per-step CUDA synchronization affect the timings. A worker timeline gap measures time outside instrumented sample work, which includes more than worker inactivity.

**Next step** — Compare two workers with and without a shared encoded-image cache under matched Drive conditions. Does avoiding reads still reduce batch wait once decoding runs in parallel?

## Related work

Mohan and colleagues separate input fetching and preprocessing as causes of training stalls and study application-managed caching in CoorDL. Datastall uses that distinction when reporting batch waits and worker decode intervals. [Analyzing and Mitigating Data Stalls in DNN Training](https://www.microsoft.com/en-us/research/publication/analyzing-and-mitigating-data-stalls-in-dnn-training/)

Dryden and colleagues use knowledge of seeded sampler order to drive distributed prefetching in NoPFS. This experiment isolates lookahead and replacement on one node. [Clairvoyant Prefetching for Distributed Machine Learning I/O](https://arxiv.org/abs/2101.08734)

Darshan characterizes application I/O patterns. Recorder captures parameters across I/O layers and compresses recurring patterns. Both motivate checking coverage and tracing cost alongside timing results. [Darshan](https://www.mcs.anl.gov/research/projects/darshan/) · [Recorder](https://arxiv.org/abs/2501.04654)
