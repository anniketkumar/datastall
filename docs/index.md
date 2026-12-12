# Where does the next batch wait?

On a Colab T4 reading shuffled JPEGs from Google Drive, changing only the eviction policy raised retained hits from **15.3% with LRU to 50.0% with Belady**. At half-dataset capacity, epoch time fell from **1.846 to 1.702 seconds (7.8%)**. Both configurations used one data consumer with lookahead disabled. This result covers epochs two and three of a 320-image pilot.

Each epoch visits every sample exactly once. With lookahead disabled, every hit must come from the records retained at the epoch boundary. The 160 available slots therefore cap hits at 160 of 320 demands. Knowing future accesses let Belady attain that bound in each measured repeat epoch. The timing result includes the cost of choosing victims and moving samples between RAM and local disk.

## Setup

The replay used 200 records of 4 KiB each on a local WSL filesystem. Each run visited all records in a new seeded permutation for three epochs. Retained capacity ranged from 10% to 75% of records, split evenly between memory and a local disk directory. The lookahead thread could stage eight additional records. Each point averages the last two epochs within a run, then averages three runs with different seeds. Error bars show one sample standard deviation across runs.

![Ready hit percentage and epoch time across four retained capacities. Solid lines have no prefetching and dashed lines stage up to eight records.](replay.png)

## Findings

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

The follow-up measures plain DataLoader with zero and two workers and lookahead alone under matched seeds, batch size and transforms, first on the same 320-image input and then on all 9,469 training images. It repeats the Drive cache sweep on the full split and reports epoch one separately. Full-split measurements are pending.

![Drive cache sweep showing ready hit rate and epoch time across four capacities, with and without eight-sample lookahead. Error bars show one sample standard deviation.](colab-cache.png)

### DataLoader workers and tracer overhead

On local shuffled JPEGs, two workers gave the highest mean throughput at both batch sizes tested. At batch size 16, moving from zero to two workers raised throughput from **218.1 ± 3.9 to 260.8 ± 4.0 images/s** and cut batch wait from **0.514 to 0.115 seconds per epoch**. Four and eight workers reached 250.7 and 235.8 images/s respectively.

In three separate local JPEG pairs at batch size 32, tracing changed epoch time by **−0.63% ± 2.81 percentage points**. Individual changes ranged from −3.83% to +1.45%, all below the 5% overhead target for this workload. The spread includes both signs and supports no claim that tracing accelerates training.

## Limits

The replay has no image decoding, model compute or remote storage. Its disk tier and origin share one warm filesystem. Slot budgets approximate byte budgets only for similarly sized inputs. The Colab study covers one GPU model and a working set small enough to fit in memory. Drive caching, Colab allocation and per-step CUDA synchronization affect the timings. A worker timeline gap measures time outside instrumented sample work, which includes more than worker inactivity.

## Related work

Mohan and colleagues separate input fetching and preprocessing as causes of training stalls and study application-managed caching in CoorDL. Datastall uses that distinction when reporting batch waits and worker decode intervals. [Analyzing and Mitigating Data Stalls in DNN Training](https://www.microsoft.com/en-us/research/publication/analyzing-and-mitigating-data-stalls-in-dnn-training/)

Dryden and colleagues use knowledge of seeded sampler order to drive distributed prefetching in NoPFS. This experiment isolates lookahead and replacement on one node. [Clairvoyant Prefetching for Distributed Machine Learning I/O](https://arxiv.org/abs/2101.08734)

Darshan characterizes application I/O patterns. Recorder captures parameters across I/O layers and compresses recurring patterns. Both motivate checking coverage and tracing cost alongside timing results. [Darshan](https://www.mcs.anl.gov/research/projects/darshan/) · [Recorder](https://arxiv.org/abs/2501.04654)
