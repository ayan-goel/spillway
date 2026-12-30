# Tuning the 35B decoder

Use the [pinned file](benchmarks.md#pinned-inputs), AC power and the [same memory and workload guards](benchmarks.md#memory-budget-for-new-runs) throughout. These measurements isolate changes within Spillway. The diagnostic reports full model steps per second before argmax. Measure generated tokens separately. Any fresh llama.cpp comparison needs a new side-by-side run with the same inputs and limits.

## Split large Q8 projections by row

The [private cache pilot](routing.md#private-capacity-pilot) reduced routed time but left about 35 ms per step in attention. Split Q8 matrices of at least 4 MiB across six workers, using one packed activation and disjoint output rows. Each worker keeps the original floating-point reduction order within a row. Small control and shared-expert matrices stay serial.

The [two pairs](results/rows-1280.json) used the same 1,280 private slots, speculative reads, independent expert dispatch and Metal vocabulary projection. The serial build is the expansion baseline at `a411701`. The candidate splits the large rows. Both use a release build of `spillway-moe` with `--profile-overlap`. Use `python3 -m bench.profile code overlap --slots 1280` after building that target in `build/context`. Repeat on prose with the order reversed. Validate all 64 predictions and 2,560 ordered routes per run against the CPU reference. Check that both modes issued identical demand and speculative work on each step.

| Trace | First | Serial steps/s | Six workers steps/s | Change | Attention ms, serial / six | Routed ms, serial / six |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Code | Six workers | 7.92 | 9.09 | +14.9% | 40.25 / 17.64 | 69.67 / 76.00 |
| Prose | Serial | 8.65 | 9.57 | +10.6% | 34.16 / 17.64 | 65.70 / 70.87 |

All four processes recorded normal pressure, zero swap growth and at most 4.13 GB peak RSS. The peak host estimate was 14.13 GB. Each speed uses all 49 code or 48 prose suffix steps. There was one comparison per trace. Faster attention also shortened the time available to prefetch. The combined read and expert stage grew by 5–6 ms and now accounts for about 68–69% of each step. The overall gain is smaller than the change in the attention stage alone.

## Private pool boundary with six workers

The first test above 1,280 slots selected 1,664 slots, or 3.16 GB of payload, from 11.74 GB of starting host use. It [stopped during code](results/rows-1664-stop.json) after 271.81 MiB of system swap growth at warning pressure. Peak host use reached 15.27 GB and process RSS reached 4.56 GB. The guard confirmed exit in 106 ms. No speed is reported. Preflight headroom alone cannot predict reclaim or compression on this Mac. Hold the next kernel experiments at the 1,280 slots that completed both traces.

A later [1,280-slot run](results/split-1280-stop.json) also hit the swap guard. The parallel-read candidate started at 11.22 GB of host use with normal pressure. Pressure rose to warning and swap grew 256.875 MiB. The process exited in 114 ms. The control never started, so there is no timing pair. The 1,280-slot setting is conditional on available memory, even when the starting host estimate is lower than in a previous successful run.

## Compare an overlap build with llama.cpp

Build the [reference drivers](benchmarks.md) and [conversation tools](long.md) first. Then run `sh bench/build_overlap.sh`. The new drivers live under `build/tuned` to keep the original barrier executables intact. Pass the same slot count and use the same placement for both orders of each comparison.

```sh
python3 -m bench.pairs code 768 native --overlap
python3 -m bench.pairs code 768 reference --overlap
python3 -m bench.pairs code 768 native --overlap --metal-layers 12
python3 -m bench.long orchard 0 128 reference --overlap --slots 768
```

The examples use 768 total Spillway slots, four reserved for prediction. The reference uses its own memory management under the same physical limit. In the short test both processes perform an untimed warmup, clear the context, then consume the same 64 inputs. A valid pair requires 64 identical greedy choices, complete memory records and placement evidence for Metal. The timed suffix includes argmax. The conversation test generates each reply independently and checks every output ID before reporting a ratio.

## Parallel projection reads

For each layer, the storage replay removes cache hits and the expert reads covered by predictions. The remaining IDs match the 1,280-slot profiles at every position. Both modes fetch different experts concurrently. The control reads each expert's gate, up and down projections in sequence. The candidate also reads these three disjoint regions concurrently when just one or two experts remain. Larger groups already supply several outstanding requests.

To reproduce the plan, build `read-trace` and `spillway-moe` in `build`. Use `python3 -m bench.check_moe code 64 384 --forecast` and pass its saved samples to `python3 -m bench.storage --forecast PATH_TO_SAMPLES_JSON --label code --slots 1280`. Repeat for prose. The original forecast run's capacity does not affect routing. The replay simulates 1,276 resident and four staging slots with eight scratch buffers.

| Trace | First mode | Demand reads | Sequential projections, ms/step | Concurrent projections, ms/step | Pressure |
| --- | --- | ---: | ---: | ---: | --- |
| Code | Sequential | 3,582 | 55.99 | 46.78 | Normal |
| Code | Concurrent | 3,582 | 53.36 | 47.62 | Warning |
| Prose | Concurrent | 2,975 | 46.73 | 41.55 | Warning |
| Prose | Sequential | 2,975 | 47.13 | 40.63 | Warning |

[Samples and memory readings](results/projection-replay.json) include all 49 code or 48 prose suffix intervals per process. Each mean includes all waits. A CPU guard interruption invalidated the first reverse code attempt, so that pair restarted from scratch. Peak RSS was under 18 MB. No completed process grew swap. The replay excludes prefetch traffic, model math and pressure from a populated cache. Only a full decoder test can show how much of this saving survives overlap.

### Metal vocabulary experiment

The same [sample file](results/projection-replay.json) includes a separate Q6_K test. A candidate loaded four packed bytes at a time while preserving the 210-byte block layout and integer reduction. Each process checked all 248,320 logits against CPU output on six input vectors. One warmup preceded five timed dispatches. The median reduces the influence of isolated GPU scheduling delays.

In the first order the median moved from 7.31 to 7.25 ms. In reverse order the packed version took 7.39 ms and the control took 8.12 ms. All four processes recorded warning pressure, zero swap growth and under 445 MB of peak RSS. The first pair saved only 0.06 ms and the slower second control accounts for most of the apparent gain. Kept the existing Metal kernel.

### Full decoder at 768 slots

The [full profiles](results/split-768.json) used 764 resident slots plus four staging slots. Both builds already use six attention workers, a Metal vocabulary head and overlapped expert execution. For the candidate, the overlap worker in `ExpertCache::acquire` calls `reader_.read(reads[i], n <= 2)` on uncovered requests. The control uses the existing sequential projections. The two traces reverse the order to expose launch effects. An earlier lone code run lacked a control when its scheduling window closed. Both processes started afresh for the table.

| Trace | First | Control steps/s | Candidate steps/s | Control routed ms | Candidate routed ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Code | Candidate | 7.9825 | 7.9818 | 90.97 | 90.60 |
| Prose | Control | 8.3012 | 8.5140 | 86.43 | 83.06 |

Each process matched all 64 CPU choices and 2,560 ordered routes. Both builds issued the same number of reads and used the same predictions at every position. All four recorded warning pressure, zero swap growth, peak RSS at most 3.16 GB and host use at most 13.71 GB. The isolated read test had a larger simulated cache and omitted competing prefetch and compute work. Here the candidate was flat on code and gained 2.56% on prose. With one pair per trace, there is insufficient evidence to change the default. The split option remains available to the storage replay.

## Read whole pages into aligned expert buffers

All 120 routed tensors in the pinned file start partway through a 16 KiB page. Each individual projection has a length divisible by 16 KiB. The candidate rounds the file offset down and the end up, clips the last read to EOF, then passes a view of only the tensor bytes to the kernel. Each gate, up and down region gets its own extra page. This costs 48 KiB per slot and avoids copying the weights back to a compact layout. The 768-slot pool grows from 1,392 MiB to 1,428 MiB. The preflight calculation and pool limit include this padding.

The [isolated test](results/page-replay.json) used the same uncovered reads as the 1,280-slot replay above. Both modes used aligned scratch buffers, fetched different experts concurrently and read their three projections in sequence. The control requested the exact byte ranges. The candidate requested whole pages. Both orders include every suffix position.

| Trace | First mode | Exact bytes, ms/step | Whole pages, ms/step |
| --- | --- | ---: | ---: |
| Code | Exact | 53.61 | 48.05 |
| Code | Whole pages | 51.84 | 48.34 |
| Prose | Whole pages | 47.37 | 41.62 |
| Prose | Exact | 45.68 | 41.39 |

The prototype checked nine experts across both read layouts and both projection schedules, for 36 byte comparisons. Peak RSS during the isolated replay stayed below 23 MB. Every process recorded warning pressure with zero swap growth. The 6.7–12.1% savings apply to these storage intervals alone.

Use `python3 -m bench.profile code pages --slots 768` after building the diagnostic target in `build/context`. Compare with `overlap` on the same executable, then reverse the order on prose. Both modes keep four prefetch slots and perform identical computation. The diagnostic counts payload and padded pool bytes separately when exporting the profile.

The [first full 768-slot attempt](results/pages-768-stop.json) started at 12.29 GB of host use. The guard stopped the page-aligned process after 257.56 MiB of system swap growth at warning pressure. Peak RSS was 3.19 GB and peak host use was 14.77 GB. The process exited in 85 ms. The direct control never started. System-wide readings cannot attribute that growth to a particular application. This attempt contributes no throughput measurement.

### Full decoder at 768 slots under normal pressure

The [two fresh pairs](results/pages-768.json) ran after a restart. Each process used the same release build and 768 slots including four for predictions. Page alignment added 36 MiB per process. Both modes reproduced every reference choice and ordered expert group, as well as identical per-step miss and prefetch counts.

| Trace | First | Exact steps/s | Whole pages steps/s | Change | Routed ms, exact / whole |
| --- | --- | ---: | ---: | ---: | ---: |
| Code | Whole pages | 8.08 | 8.34 | +3.1% | 89.60 / 85.53 |
| Prose | Exact | 8.55 | 8.99 | +5.1% | 82.34 / 78.02 |

Pressure stayed normal, swap stayed at zero, peak RSS was 3.20 GB or less and the highest host estimate was 9.92 GB. This comparison holds slot count constant. A fixed byte budget can fit fewer aligned slots and needs a separate comparison.

## Private capacity under normal pressure

After a restart, both runs of the [code profile](results/private-normal.json) used the same direct reader with six attention workers, prefetch, overlap and the Metal head. The control ran first. For the second process, the launcher chose the largest whole number of 1,856 KiB slots that fit both 6 GB of expert storage and the 15.5 GB stop threshold minus the highest host reading over the previous minute and 400 MB of scratch allowance. Live checks stayed active.

| Slots | Expert GB | Suffix misses | Routed ms/step | Model steps/s | Peak RSS GB | Peak host GB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,280 | 2.43 | 5,756 | 76.05 | 8.96 | 4.12 | 10.46 |
| 3,121 | 5.93 | 2,725 | 52.90 | 11.07 | 7.60 | 13.10 |

Each run reproduced all 64 CPU choices and 2,560 ordered expert groups. The 49-step suffix was 23.5% faster with the larger pool. Both processes ran at normal pressure with zero swap. The routed stage still accounted for 58.5% of the larger run, followed by attention at 22.3% and output at 10.8%. This is one fixed-input pair. Timing excludes argmax. It does not establish a free-running chat rate or a comparison with another engine.

## Fixed 6 GB private pools

The [byte-budget comparison](results/pages-6gb.json) uses the largest whole number of slots that fit in 6,000,000,000 bytes. Direct reads fit 3,156 slots (5,998,116,864 bytes). Whole-page reads fit 3,077 (5,999,214,592 bytes including padding). Four slots in either pool stage predictions. Both builds use the same diagnostic executable, inputs, exact router and Metal vocabulary head.

| Trace | First | Direct steps/s | Whole pages steps/s | Direct / whole-page misses | Direct / whole-page routed ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Code | Direct | 10.74 | 11.13 | 2,700 / 2,736 | 54.79 / 55.78 |
| Prose | Whole pages | 13.55 | 10.82 | 2,131 / 2,159 | 41.03 / 57.32 |

Each run matched all 64 CPU predictions and 2,560 ordered expert groups. The four processes ran at normal pressure with zero swap, peak RSS under 7.70 GB and peak host use under 12.38 GB. The code gain came from outside the routed interval. Both traces had more misses with aligned buffers. The prose regression was 20.1% in this pair. Keep direct reads for the large pool. These single-pair profiles do not measure conversational throughput.

## Reference placement under normal pressure

The [placement screen](results/placement-normal.json) ran b13791 in separate processes in descending Metal layer count. Each used eight CPU threads and kept routed experts on the CPU. Layer counts include the output head. The 41-layer setting put the head and all 40 repeating layers' dense weights on Metal. Every configuration finished under the same physical budget. The 15-token prompt warmed each context, then the 49-token suffix included greedy selection.

| Metal layers | Weight buffer MiB | Tokens/s | Choices differing from CPU, one-based | Peak RSS GB |
| ---: | ---: | ---: | --- | ---: |
| 41 | 1,910.26 | 5.17 | 31 | 8.15 |
| 24 | 1,265.83 | 5.49 | 4, 31 | 9.12 |
| 12 | 812.11 | 5.21 | None | 9.69 |
| 0 | 0 | 5.92 | None | 10.50 |

CPU was fastest among the four configurations tested. A [fresh native-first pair](results/pairs/code-3156-native.json) used that CPU setting and Spillway's 3,156-slot direct pool with overlap. Spillway measured 9.26 tokens/s and llama.cpp 6.35 tokens/s (1.46×). Peak RSS was 6.98 GB and 10.91 GB respectively. Peak host estimates were 12.20 GB and 6.29 GB. RSS includes resident file pages while the host measure excludes reclaimable file pages. The two measures overlap and must not be added.

All 64 choices agreed. The screen and the fresh pair recorded normal pressure and zero swap growth. The ratio is for a single fixed code path with argmax included. File caches were left intact. The placement results do not establish a global optimum over all thread counts or prompts.

### Reverse launch order

The [reference-first code pair](results/pairs/code-3156-reference.json) reached 10.87 tokens/s in Spillway and 6.78 in llama.cpp (1.60×). Both matched all 64 choices again. Peak RSS was 7.63 and 11.56 GB, respectively. Both processes ran at normal pressure with zero swap. The two launch orders each ran once. See the [separate conversation pairs](long.md#two-turns-with-3156-slots) for independent generation.

## Overlap the shared expert with demand reads

The shared expert and all eight selected experts read the same post-attention activation. The shared projection can run concurrently with the cache lookup, reads and routed computation. The decoder still adds its output last. In the new schedule the `shared` timer measures only that addition. Compare the full expert block by summing the nonoverlapping `reads`, `experts`, `overlap` and `shared` intervals. The diagnostic prints this as `expert_block_ms`.

The [four pairs](results/shared-3156.json) compare the previous overlap implementation at `88b5781` with the concurrent shared projection. Both used 3,156 direct slots, the same Metal head and the same six-worker attention projections. Each prompt ran once per launch order. No system cache was cleared. All eight processes matched the reference routes and choices. Demand and prefetch counts matched at every position in each pair.

| Trace | First | Control steps/s | Concurrent steps/s | Expert block ms, control / concurrent | Attention ms, control / concurrent |
| --- | --- | ---: | ---: | ---: | ---: |
| Code | Control | 8.70 | 11.88 | 67.11 / 52.46 | 34.04 / 19.02 |
| Prose | Concurrent | 12.64 | 12.69 | 49.35 / 45.20 | 17.16 / 20.65 |
| Code | Concurrent | 11.40 | 11.93 | 55.31 / 53.14 | 19.74 / 17.64 |
| Prose | Control | 11.58 | 13.21 | 50.29 / 46.01 | 22.98 / 17.31 |

All runs recorded normal pressure, zero swap growth, peak RSS below 7.70 GB and peak host use below 14.32 GB. Expert time fell in every pair, by 2.17–4.28 ms in the last three. In the first pair even the unchanged attention code took 15 ms longer in the control. That run is included, but attributing its entire speed difference to scheduling would overstate the effect. These are fixed-input model steps before greedy selection. The earlier chat measurements predate this change.

### Interactive verification and read scheduling retry

The [standalone run](results/interactive-shared.json) used the concurrent shared expert with 3,156 slots. The initial queue reply, follow-up and first question repeated after `/reset` matched all 384 expected CPU tokens. Peak RSS was 7.71 GB and peak host use was 13.38 GB. Pressure stayed normal and swap stayed at zero.

A [new 1,280-slot comparison](results/split-1280.json) repeated the earlier interrupted test with the same two binaries from before the shared expert change. Splitting the three projection reads for one or two cold experts raised code throughput from 8.85 to 8.94 model steps/s and prose from 9.565 to 9.566. Code ran the candidate first and prose ran it second. Both modes produced identical predictions, routes and read counts under normal pressure with zero swap growth. The small differences support keeping sequential reads within each expert. A separate 3,156-slot comparison with the shared expert did not start within the available memory window.

## Delay the integer reduction in Q4_K and Q5_K

The original expert kernel reduces each group of 32 products to a scalar, then multiplies by the group's scale. The candidate multiplies the four integer lanes by the same scale and accumulates even and odd groups separately. It adds the two vectors and reduces once at the end of the 256-value block. The absolute sum is bounded by 31 × 128 × 63 × 256, within signed 32-bit range. The floating-point accumulation order stays unchanged.

The [four pairs at 2,048 slots](results/lanes-2048.json) used the same concurrent shared expert. The candidate matched all 1,536 dot products in the [row fixture](../bench/check_k.cpp). Every process matched all CPU choices and ordered routes. Read and prediction counts agreed at every position. All eight processes ran at normal pressure with zero swap growth. Peak RSS stayed below 5.59 GB and host use peaked at 14.71 GB.

| Trace | First | Control steps/s | Candidate steps/s | Expert block ms, control / candidate | Attention ms, control / candidate |
| --- | --- | ---: | ---: | ---: | ---: |
| Code | Control | 10.78 | 11.18 | 62.78 / 59.54 | 17.33 / 17.26 |
| Prose | Candidate | 7.71 | 11.40 | 72.33 / 57.46 | 41.85 / 17.19 |
| Code | Candidate | 11.10 | 11.14 | 60.01 / 60.03 | 17.23 / 17.18 |
| Prose | Control | 11.23 | 11.37 | 58.98 / 57.63 | 17.05 / 17.16 |

The first prose pair recorded a 47.9% throughput difference. The unchanged attention stage accounted for 24.66 ms of the roughly 42 ms difference per step. Background CPU also reached 269% in the control. The other order gained 1.2%. On the quieter code pair the combined expert interval barely changed. These data alone do not isolate the kernel's contribution.

### Same-process kernel comparison

To separate arithmetic from disk waits and changing system load, the [interleaved check](results/integer-reduction.json) compared the previous implementation at `8735162` and the candidate in one process. It used the first 16 expert slices from the layer 0 gate and layer 3 down tensors. Two warmup passes preceded 32 paired passes per format. Each pass used a new sinusoidal activation. Both kernels evaluated the same 16 slices four times, with the first kernel alternating each pass. Every output had to match before recording the pair.

| Matrix | Previous median µs | Vector median µs | Faster passes |
| --- | ---: | ---: | ---: |
| Q4_K gate | 38.34 | 31.20 | 32 of 32 |
| Q5_K down | 42.56 | 32.67 | 32 of 32 |

Each row in the raw array contains the GGML type, zero-based pass and the two elapsed times in nanoseconds for 64 products each. The table uses the median per-product time to limit the influence of scheduling spikes. The order-specific median ratios were 1.229× for Q4_K and 1.302–1.303× for Q5_K. Both the interleaved fixture and the rebuilt engine's 1,536 reference row checks ran at normal pressure with zero swap growth. The smaller kernel time is repeatable even though overlapping demand reads absorb much of that gain in a full decoder.

## Speculative reads when the top four are resident

A [separate 2,048-slot experiment](results/idle-2048.json) tried the first missing expert among ranks five and six only when all four earlier candidates were already resident. The true router still selected all experts. The control used the shared expert schedule before the vector reduction change.

| Trace | First | Control steps/s | Candidate steps/s | Extra useful reads | Extra unused reads |
| --- | --- | ---: | ---: | ---: | ---: |
| Code | Control | 10.98 | 11.14 | 328 | 110 |
| Prose | Candidate | 11.28 | 11.37 | 253 | 109 |

All choices, routes and demand misses agreed. All four processes recorded normal pressure and zero swap growth. Gains of 1.4% and 0.8% came with about 200 MiB of extra reads per trace. The reverse comparisons did not complete within the quiet window. Keep the four-candidate cutoff.

## Keep Q8 accumulators in registers

Apple Clang emitted a stack load and store on each iteration of the indexed two-accumulator loop. The candidate handles adjacent blocks in pairs, keeping the even and odd accumulators separate. Each lane receives the same products in the same order. The final reduction and unpaired scalar tail remain unchanged.

In the [isolated six-worker check](results/q8-pairs.json), each matrix had two warmups followed by 32 alternating pairs. Each timed sample sums six products with the same input and weights. The candidate matched every output. The table reports the median of within-pass time ratios so that a few long dispatches do not dominate the result.

| Tensor | Median control / candidate time | Candidate faster |
| --- | ---: | ---: |
| Layer 0 QKV | 1.069× | 25 of 32 |
| Layer 0 recurrent output | 1.151× | 31 of 32 |
| Layer 3 query | 1.052× | 25 of 32 |

The first full pairs used 1,280 slots, normal pressure and zero swap. Code ran the control first. Attention fell from 19.76 to 19.01 ms, while the combined expert and read interval rose from 67.91 to 69.23 ms. Overall throughput moved from 9.95 to 9.86 model steps/s. Prose ran the candidate first and moved from 9.04 to 10.33 steps/s. Background CPU reached 305% in the prose control, and 7.62 ms of the difference came from the combined expert and read interval. The experiment does not isolate SSD wait from compute within that interval.

The [reversed pairs](results/q8-pairs.json) used the same binaries and slot count. The code candidate ran first, then the prose control ran first. Every process again matched all 64 predictions and 2,560 ordered routes. Pressure stayed normal and swap stayed at zero.

| Trace | Control steps/s | Candidate steps/s | Change | Attention ms, control / candidate | Expert block ms, control / candidate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code | 9.4009 | 9.4013 | +0.004% | 19.34 / 19.11 | 74.11 / 74.29 |
| Prose | 9.8052 | 9.8216 | +0.17% | 19.90 / 19.40 | 69.15 / 69.11 |

The isolated matrices ran faster in 81 of 96 comparisons. The improvement did not consistently carry through to the full decoder. The original Q8 loop remains in the engine.

## Where throughput leveled off

On this 18 GiB M3 Pro with the pinned 35B Q4_K_M checkpoint, [independent two-turn generation](long.md#rebuilt-decoder-with-2560-slots) reached 10.92 tokens/s on arithmetic and 14.21 on a story using 2,560 direct slots. An earlier build reached 10.89 and 15.04 on those same prompts with 3,156 slots. These observations describe two prompts under varying system load. They do not establish a hardware ceiling, a minimum rate or the effect of cache size alone.

The combined expert and storage interval dominated the reversed 1,280-slot profiles, taking about 68–70% of each step. The code and prose suffixes still requested about 213 and 198 MiB of missing expert weights per step, respectively, before extra speculative reads. The 3,156-slot profiles reduced those amounts to about 100 and 80 MiB. Even there, many weights must arrive before the last expert can finish and the next layer can begin.

The [parallel projection retry](#interactive-verification-and-read-scheduling-retry), [extra prefetch](#speculative-reads-when-the-top-four-are-resident) and [paired Q8 loop](#keep-q8-accumulators-in-registers) each failed to show a repeatable, substantial gain across inputs. A faster kernel can leave more time exposed waiting for data. The retained configuration uses direct reads, four predictive slots, concurrent shared and routed experts, six workers on large attention projections, integer vector reductions for Q4_K and Q5_K, and a Metal vocabulary head. The larger pool requires headroom and remains opt-in.
