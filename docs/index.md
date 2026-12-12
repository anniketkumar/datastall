# Where does the next batch wait?

Datastall follows image bytes from storage to a ResNet-18 training step. Its central question is how much GPU waiting can be recovered when the sampler reveals future accesses. The local pilot tests one part of that question directly: how many demand reads can a cache satisfy when each epoch visits every record exactly once?

## Setup

The replay used 200 records of 4 KiB each on a local WSL filesystem. Each run visited all records in a new seeded permutation for three epochs. Retained capacity ranged from 10% to 75% of records, split evenly between memory and a local disk directory. The lookahead thread could stage eight additional records. Each point averages the last two epochs within a run, then averages three runs with different seeds. Error bars show one sample standard deviation across runs.

![Ready hit percentage and epoch time across four retained capacities. Solid lines have no prefetching and dashed lines stage up to eight records.](replay.png)

## Findings

At half-dataset capacity with prefetch disabled, LRU served **14.3%** of demands from retained storage. Farthest-next-use eviction served **50.0%**. Shuffling between epochs allowed some LRU reuse. Knowing future demands let the cache spend more slots on records that would survive until reuse.

Hit rate and epoch time answer different questions. An extra copy of a warm local file can add file creation, writes, reopening and deletion to a short replay. A ready staged fetch also counts as a hit even when the origin supplied its bytes moments earlier. The raw counters distinguish retained hits, completed prefetches and blocking waits.

## Tracer validation

A C probe used two processes and three threads. The shim recorded 1,500 opens through each open interface, plus 3,000 calls each to read, positioned read, seek and close. A separate path-filtered `strace -f -c` run counted **15,000 syscalls**, including 3,000 kernel `openat` calls. Mean paired elapsed-time overhead on this tight loop was **295% ± 32 percentage points** across three runs. Logging hundreds of bytes per call and resolving file paths are substantial costs for a tiny warm read.

## Imagenette CPU training

Three paired runs trained ResNet-18 on the first eight sorted training JPEGs in each of the ten Imagenette-160 classes. Runs used 96-pixel inputs, batches of 16, two CPU compute threads and a single data consumer. The source was on the Windows-mounted filesystem in WSL. The page cache was uncontrolled. Each run contributed its mean over epochs two and three.

| Measurement | Without tracer | With tracer |
| --- | ---: | ---: |
| Seconds per epoch, mean ± SD | 2.60 ± 0.30 | 2.79 ± 0.27 |
| Images per second, mean ± SD | 31.1 ± 3.6 | 29.5 ± 2.8 |

Paired overhead was **7.6% ± 4.6 percentage points**, with individual pairs ranging from 2.4% to 10.9%. The mean exceeded the 5% target. The first traced run recorded 80 image opens and 619,905 bytes read in each epoch. Background host activity varied during these short runs, so small timing differences deserve caution.

![Two seconds of real Imagenette CPU training. The worker row shows fetch, traced I/O and decode-plus-transform intervals. CPU runs have no NVML samples.](imagenette-timeline.png)

## Colab GPU training

On a Tesla T4, moving shuffled JPEG reads from Colab local disk to mounted Google Drive increased mean batch wait from **0.519 to 0.896 seconds per epoch**. That accounts for nearly the entire increase in epoch time, from **1.494 to 1.864 seconds**. Both configurations recorded zero NVML observations at 0% utilization in the measured epochs. The host timer exposed short waits that the sampled idle metric could not resolve.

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

### How much did lookahead recover?

With shuffled Drive JPEGs, staging the next eight images with no retained cache reduced epoch time from **1.899 to 1.573 seconds** in the 50% capacity comparison. Belady plus lookahead took **1.548 seconds**, a **1.23× ± 0.04×** paired speedup over the same baseline. Lookahead alone delivered most of the measured gain. The small additional difference between the two lookahead configurations is comparable to their run-to-run variation.

| Drive configuration at 50% nominal capacity | Ready demand hits | Batch wait per epoch (s) | Epoch time (s) |
| --- | ---: | ---: | ---: |
| No cache | 0% | 0.930 ± 0.028 | 1.899 ± 0.034 |
| LRU | 15.3% | 0.885 ± 0.050 | 1.846 ± 0.057 |
| Belady | 50.0% | 0.745 ± 0.040 | 1.702 ± 0.060 |
| Lookahead alone | 100% | 0.605 ± 0.018 | 1.573 ± 0.021 |
| LRU + lookahead | 99.4% | 0.626 ± 0.039 | 1.552 ± 0.088 |
| Belady + lookahead | 100% | 0.590 ± 0.038 | 1.548 ± 0.049 |

Capacity counts sample slots, split evenly between RAM and local disk when retention is enabled. The eight staging slots are additional. A completed prefetch counts as a ready demand hit even when Drive supplied every byte. Fetching, decoding and transforming a ready sample still take time.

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
