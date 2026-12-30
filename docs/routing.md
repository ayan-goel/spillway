# Measuring routing locality

Use the pinned Qwen3.5-35B-A3B file and [test headers](cpu.md#compare-with-llamacpp). The observer links against llama.cpp separately from the engine. It reads the [router's sorted indices](https://github.com/ggml-org/llama.cpp/blob/b13791/src/llama-graph.cpp#L2631-L2634) after each layer and checks their order and shape. The graph callback affects execution. Never treat these traces as speed measurements.

```sh
clang++ -std=c++20 -O2 -I.local/include bench/router_trace.cpp -L.local/llama \
  -lllama -lggml-base -Wl,-rpath,"$PWD/.local/llama" -o build/router-trace
python3 -m bench.routes code
python3 -m bench.routes prose
python3 -m bench.routes math
```

Each command starts an independent CPU-only context. It takes a public prompt from [routes.py](../bench/routes.py) without a chat template or BOS, then feeds back greedy tokens to reach 64 total positions, including the prompt. The fixed horizon ignores EOS. The raw output records token IDs and selected experts. Each valid trace contains 40 layers and eight distinct experts per layer per position. Use the code trace for development and reserve prose and math to check transfer.

Run `python3 -m bench.replay PATH_TO_SAMPLES_JSON` to replay selections. The expert-only budget excludes dense weights, KV and scratch. Slots hold the 1,856 KiB of exact GGUF payload per expert. The key includes layer and expert. Warm the cache with the prompt and report hits on the generated suffix. Each prompt starts with a fresh cache. The simulated global LRU visits experts in router order. Belady evicts the key with the most distant next use and is only an offline comparison for the same serial demand sequence.

A simulated miss counts requested bytes. A real SSD may coalesce reads, serve them from an OS cache, or read extra pages. Only a measured storage replay can establish the exposed I/O cost.

## First 35B traces on the M3 Pro

| Trace | Prompt / decode positions | 2 GiB LRU | 4 GiB LRU | 6 GiB LRU | 8 GiB LRU | 6 GiB offline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Code](results/routes/code.json) | 15 / 49 | 60.0% | 77.7% | 83.6% | 84.5% | 84.5% |
| [Prose](results/routes/prose.json) | 16 / 48 | 64.1% | 78.8% | 86.7% | 87.5% | 87.5% |
| [Math](results/routes/math.json) | 23 / 41 | 52.8% | 74.4% | 82.9% | 83.9% | 83.9% |

[Exact replay results](results/routes/summary.json). With 6 GiB for experts, LRU missed 95.1, 77.3 and 99.0 MiB per generated step respectively. A perfect future-aware eviction policy gained less than one percentage point on each short trace. The first priority is servicing compulsory misses. Predicting timing can still help overlap reads, but learning eviction has little room here. Longer contexts and more prompts are needed before generalizing.

## Positional reads

`build/check-experts .local/models/Qwen3.5-35B-A3B-Q4_K_M.gguf` compares nine complete expert slots to independent slices of the mapped checkpoint. The reader validates all 120 routed tensors, disables file caching and read-ahead on its own descriptor with Darwin's `F_NOCACHE` and `F_RDAHEAD`, then issues three exact positional reads per request. It checks lengths before reading and fails on premature EOF.

## Physical read replay on the M3 Pro

Run `python3 -m bench.storage` after building the reader. The simulator emits the exact misses for a 6 GiB expert-only global LRU, then the C++ reader issues positional reads from the original file for each simulated miss. The I/O replay allocates eight scratch slots (14.5 MiB), not the simulated cache. Each step includes all 40 layer barriers. Parallel mode issues up to eight independent expert fetches per layer, with three serial projection reads per expert. The order is serial then parallel for code and math, reversed for prose.

| Generated suffix | Mean serial ms/step | Mean parallel ms/step |
| --- | ---: | ---: |
| Code (49 steps) | 56.06 | 37.07 |
| Prose (48 steps) | 46.89 | 32.31 |
| Math (41 steps) | 43.67 | 29.09 |

[Raw samples](results/storage.json) contain pairs of miss count and elapsed nanoseconds for each step. The arithmetic mean includes the long stalls when estimating total elapsed time. This was a single pass per mode on each trace. The file descriptor requests uncached reads, but hardware-level SSD traffic was not measured. The ratio of these timings is not an inference speedup. It excludes hit handling, memory pressure from a full cache, all model math and prefill. The workloads differ from synthetic tg64.

## Synthetic workload cross-check

`python3 -m bench.routes synthetic` uses 64 deterministic random IDs after the same two warmup draws as the tg64 harness, with an empty context. It captures selected experts and next-token predictions for subsequent correctness tests. It does not include a warmup token in the cache simulation. This approximates the llama-bench input procedure. It does not instrument the upstream benchmark binary itself.

The [synthetic trace](results/routes/synthetic.json) achieved 81.75% simulated 6 GiB LRU hits versus 81.80% with offline eviction. Across all 64 positions the 3,738 misses represented 105.86 MiB per step. The [parallel direct-read replay](results/synthetic-io.json) took a mean of 18.90 ms per position on one pass. Even though more bytes missed per position, the trace had different per-layer concurrency and host conditions. Do not infer a sustained device bandwidth specification from this test.

## Forecast before attention

The optional `--forecast` mode computes the current layer's router on the residual before attention, using the post-attention RMS weights. The approximation omits the unknown attention update. The true router still runs afterward and determines all expert computations.

```sh
python3 -m bench.check_moe code 64 768 --forecast
python3 -m bench.forecast PATH_TO_SAMPLES_JSON 768 15
```

The second command reports the top-rank cutoff, demand misses, proposed uncached reads and useful reads. It warms the simulated LRU on the 15 prompt positions and scores the generated suffix. It does not assume the useful reads completed in time. Wrong predictions never modify the simulated LRU.

At a cutoff of four and 768 slots, 3,005 of 3,293 proposed code reads and 2,842 of 3,035 proposed prose reads were useful. These would cover 39.6% and 43.0% of demand misses respectively. This is coverage, not observed latency savings. At cutoff eight, precision dropped to about 73–74%. Test cutoff four with a bounded staging area before enabling speculative reads by default.

[Forecast counts](results/forecasts.json) list misses, proposed reads and useful reads at each rank cutoff. The math and synthetic traces were collected with 384 live slots to limit pressure. Replaying their unchanged ordered choices at 768 simulated slots gave 87.9% and 86.5% precision at cutoff four. All 10,240 groups across the four traces matched the oracle with forecasting enabled.

## Live prefetch experiment

Run `python3 -m bench.prefetch code 768 demand` to time demand reads first or use `prefetch` as the final argument to reverse order. Choose a label from code, prose, math or synthetic. Both processes get the same total slot count. Demand mode uses all 768 slots. Prefetch mode uses 764 resident slots and four speculative slots. Each speculative task reads a missing candidate during attention. The true route promotes useful data by swapping views and fetches any uncovered experts. All transfers join before the layer is consumed.

Both paths use the same C++ model-step timer and include all cache, forecast, compute and synchronization costs. Prompt positions seed the cache. Only subsequent positions contribute to throughput. This diagnostic excludes argmax and differs from the paired llama.cpp timing. Each trial must reproduce the ordered reference selections and every available next-token ID. The number of unused reads is issued minus useful. Useful includes late arrivals, so coverage alone is not evidence of a speedup.

## First completed prefetch pairs

The [384-slot experiment](results/prefetch-384.json) used 696 MiB of expert payload in both modes. Prefetch reserved four slots inside that limit. The initial 768-slot attempt and two 384-slot attempts were excluded after workload or pressure stops.

| Prompt | First | Timed steps | Demand tokens/s | Prefetch tokens/s | Change | Useful / issued |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Prose | Demand | 48 | 5.93 | 6.61 | +11.6% | 3,802 / 4,023 |
| Code | Prefetch | 49 | 5.89 | 6.50 | +10.4% | 3,729 / 4,046 |

All 2,560 ordered groups per run matched the oracle, and next-token choices matched across modes. Each run's demand miss counts matched the independent simulator. System swap held at 248.5 MiB and pressure was normal. Prefetching added 221 unused reads on prose and 317 on code. Background CPU load was lower in parts of the prefetch runs. There is only one pair per prompt. Keep prefetch opt-in until a broader comparison establishes whether the speed difference persists.

## Isolate the 96-slot read cost

Run `python3 -m bench.storage --retention` with the existing `read-trace` executable. Each policy starts with empty simulated state. Prompt positions seed the simulation, and only the misses from the generated suffix become physical read requests. Code runs LRU first and prose runs frequency first. Both use the same layer barriers, uncached file descriptor and eight scratch slots (14.5 MiB).

The frequency simulator emits the missed IDs in router order for each layer. Each 96-slot LRU request misses because the traversal crosses at least 312 other keys before reuse. The test checks the exact per-step request counts and includes all timed steps. These timings exclude model math, prediction, hit handling and the cost of maintaining the policy. A lower read time alone cannot establish a gain in tokens per second.

### Measured read savings with 96 simulated slots

On December 29, 2026 the M3 Pro completed one pass of each policy per trace with normal pressure and unchanged system swap. Each time is the sum of all recorded read intervals divided by the number of suffix positions. [Per-step counts, nanoseconds and host samples](results/retention-io-96.json)

| Trace | Steps | LRU reads | Frequency reads | LRU ms/step | Frequency ms/step | Time saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Code | 49 | 15,680 | 13,303 | 172.83 | 147.38 | 14.73% |
| Prose | 48 | 15,360 | 13,093 | 171.96 | 148.14 | 13.85% |

The two traces saved 25.45 and 23.82 ms per step respectively. These timings test the SSD work in isolation. They do not include the CPU cost of selecting victims, and the traces give no basis for switching the larger 384-slot default to frequency eviction.

## Per-expert read and compute overlap

Build `spillway-moe` in the release `build/context` directory. Run `python3 -m bench.overlap` for two paired comparisons each on code and prose, alternating which schedule starts first for each input. Each process uses 384 slots, the same four prediction slots, a Metal output projection and the same model-step timing boundary. The experiment is opt-in and leaves the interactive path unchanged.

The baseline waits until all reads complete before it dispatches the eight expert calculations. In the experimental schedule each worker processes one expert as soon as the corresponding payload is ready. Both reduce results in router order. Check all ordered routes, predictions, miss counts and useful and issued reads at every step. Reject a pair if any differ. Report the combined read and routed computation interval because their wall times now overlap. In the control this interval is the sum of the two stages.

The measured control on code spent 85.65 ms waiting for weights and 11.21 ms computing routed results per step. Even perfect overlap could save at most the latter amount for that profile. Test whether removing the barrier saves enough to cover extra scheduling costs before promoting it.

### Overlap measurements

All four [paired 384-slot replays](results/overlap-384.json) used the same checkpoint, identical inputs and the same executable for both modes. At every step the modes agreed on all ordered expert IDs, greedy predictions, misses, issued predictions and useful predictions. The compact archive retains per-step durations, predictions and read counts. The full ordered routes are in the existing code and prose traces.

| Trace | First | Barrier steps/s | Overlap steps/s | Change | Routed time, barrier / overlap (ms) | Pressure | Peak swap growth (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| Code | Barrier | 6.49 | 6.66 | +2.69% | 101.48 / 93.98 | Normal | 0.0025 |
| Prose | Overlap | 6.51 | 6.82 | +4.75% | 99.22 / 92.18 | Warning | 0 |
| Prose | Barrier | 6.64 | 6.82 | +2.77% | 98.28 / 91.11 | Warning | 0 |
| Code | Overlap | 6.60 | 6.83 | +3.37% | 101.01 / 95.57 | Warning | 0 |

The median paired increase in model-step throughput was 3.07%. The first 0.0025 MiB observation is explained by [swap counter rounding](benchmarks.md#swap-precision). One earlier prose attempt stopped on background CPU load and is excluded. Each successive pair waited for two minutes without new swapouts. Higher background CPU on some baseline runs may account for part of the change. This measures the full instrumented model step before argmax. It is a scheduling comparison within Spillway, separate from the uninstrumented llama.cpp timings. Keep the new mode opt-in while checking more workloads.

## Scaling the expert working set

Run `python3 -m bench.capacity` to reproduce the [slot-count simulation](results/slot-capacity.json). Each 1,856 KiB slot holds exactly one expert's three projections. Four slots stage predictive reads. The simulation warms each LRU on its prompt and counts only suffix demands. At 3,157 total slots (6.00 GB of payload), the mean logical miss volumes are 99.8 MiB per code step, 80.5 for prose, 104.5 for math and 106.5 for synthetic input. This excludes speculative traffic. Neither residency nor elapsed time is implied.

Private mode stores each slot in anonymous memory. For a second experiment, map the original gate, up and down projections as three read-only file windows. Their addresses can differ but the arithmetic sees identical spans. A speculative job owns its windows until the consumer has waited for it. Eviction unmaps old ranges before mapping replacements. Page alignment can increase the virtual span by up to three pages per slot. A logical hit can still fault after the OS reclaims file pages.

### Measuring capacity in the full model

Compare `python3 -m bench.profile code overlap --slots N` across private budgets using the same binary and checkpoint. Build the release `spillway-moe` target in `build/context` first. The wide-cache experiment uses `python3 -m bench.profile code mapped --slots 3157`. At an equal slot count the difference between these two modes is how expert bytes are backed. Both use LRU, four speculative slots, independent expert work and the same Metal head.

Check the ordered route at every layer and the next token at every position against the recorded traces and CPU reference. Compare actual misses to the budget-specific LRU replay. Report peak memory, pressure, swap growth, and the full model-step rate on the 49-position suffix. The diagnostic timer excludes argmax. A claim about decode throughput needs a separate uninstrumented run including token selection.

### Private capacity pilot

The [first matched settings](results/private-expansion.json) used the same instrumented overlap binary, Metal output and four staging slots. Code had 15 prompt positions and 49 measured steps. The larger allocation ran first. Both runs matched all 64 CPU predictions and 2,560 ordered expert groups. The timer excludes argmax. No language-model speed ratio against llama.cpp follows from this diagnostic.

| Slots | Expert payload (GB) | Suffix misses | Read and expert ms/step | Attention ms/step | Steps/s | RSS (GB) | Pressure | Swap growth (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 1,280 | 2.43 | 5,756 | 74.01 | 35.24 | 7.95 | 4.13 | Warning | 0 |
| 384 | 0.73 | 9,330 | 97.29 | 35.23 | 6.73 | 2.41 | Normal | 0 |

The first preflight recorded 12.19 GB of host use. After reserving another 400 MB, 1,280 was the largest candidate that fit under the 15.5 GB stop. Throughput increased by 18.1% in this single pair. Pressure and background load differed. Recheck in the opposite order before choosing a default.

### File-backed capacity stop

The [3,157-slot run](results/expansion-mapped-stop.json) stopped during warning pressure when system swap grew by 269.25 MiB. macOS reported 5.76 GB peak process RSS, 0.159 GB peak observed footprint and 13.52 GB peak host use under the existing accounting rules. The guard collected exit status in 46 ms. The trace was incomplete. There is no rate or measured hit rate for this attempt.

Clean pages are reclaimable but still occupy RAM while in use. The smaller footprint did not prevent system paging. On this shared host, keep the file-backed approach out of the standalone decoder and tune the smaller, measured private pool first.
