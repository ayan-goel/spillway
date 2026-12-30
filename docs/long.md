# Longer conversations and partial Metal

The original short comparisons replayed fixed IDs. This second study generates each answer independently. No model has seen the other's output during the trial. The three held-out conversations are fixed in [long.py](../bench/long.py) before collecting any performance data. They cover a technical design with follow-up questions, a numerical problem with changed conditions, and a story with a perspective change.

## Run

Use the [pinned GGUF and llama.cpp library](benchmarks.md#pinned-inputs) and the [matching test headers](cpu.md#compare-with-llamacpp). The long drivers build separately from the original timings.

```sh
sh bench/build_long.sh
python3 -m bench.long queue 0 128 native
python3 -m bench.long queue 4 128 reference
```

The arguments are conversation label (`queue`, `orchard`, `library`), reference GPU layer count (0, 1, 4, 12, 24, 41), maximum tokens per answer, and which process starts first. Check each run's logs before increasing GPU placement. Use a quiet Mac on AC outside calls. Apply the [shared pressure and swap rules](benchmarks.md) and label any warning-level run.

## Method

- Both processes receive the same pre-tokenized turns including non-thinking chat markers. They use batch one, a 2,048-position context and a single untimed warmup token followed by a sequence reset. They retain recurrent and KV history across the two timed turns.
- Each reply uses greedy argmax and stops at the same end markers or its output limit. If capped, the next turn consumes the last output token and a turn delimiter before the next message. Both engines must return the exact same IDs and lengths to claim a speed ratio.
- The first-token timer starts before processing each new turn. Decode excludes that first token and runs through the last visible token, including all model steps, synchronization and argmax. Divide the sum of post-first output tokens by their combined elapsed time. Record model construction, warmup, first-token latency, context position and Darwin process peak RSS separately. RSS includes resident file-backed pages and is not the same as private memory or system pressure.
- Spillway uses the Metal vocabulary head, top-four prefetch and 384 total slots. The eight-thread b13791 reference disables repacking and leaves the 18.125 GiB routed matrices CPU-mapped. The GPU layer count includes the vocabulary projection. Each positive setting places the output and one fewer repeating layers on Metal. For example, 41 puts all 40 repeating layers on Metal while keeping routed expert weights on CPU. Use `sh bench/build_head.sh N` after the long build for the desired positive layer count. The captured log must confirm the requested offloaded count and a nonzero Metal weight buffer. This is a partial offload test. It is not a fully resident GPU benchmark.
- If trajectories diverge, record the first disagreement and do not report a matched generation speedup. A fixed-ID replay can still diagnose which stage is expensive. A pressure stop is an incomplete trial, not a throughput value.

## First two-turn generation

On December 29, 2026 the native driver built from `f614b69` ran `queue` with 384 slots, predictive reads and the Metal head. Both answers hit the 128-token cap. The follow-up referred to the three-worker image service from the first turn. The cap cut off both responses, so this tests continuity and speed only. [Token IDs, timings and host readings](results/queue-native-128.json)

| Turn | Input IDs | Output IDs | Context position | First token (s) | Decode (s) | Tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial design | 41 | 128 | 168 | 6.21 | 19.86 | 6.40 |
| Follow-up | 43 | 128 | 340 | 6.77 | 20.20 | 6.29 |

The 254 post-first tokens took 40.06 seconds, or **6.34 tokens/s**. The process took 56.39 seconds including both prompts, 0.06 seconds of setup and a 3.16-second warmup. Peak RSS was 2.28 GiB. Pressure stayed normal and system swap stayed at 863.75 MiB. This single run covers 340 of the 2,048 available positions.

The CPU-only llama.cpp driver stopped on background load during Metal library initialization before loading the model. Even a CPU placement can trigger backend initialization. The native sample is retained separately and carries no paired speedup or reference parity claim.

## Bottleneck measurement

Build `spillway-moe` in `build/context`, then run `python3 -m bench.profile code hybrid` with the same pinned inputs on AC. The diagnostic driver records nanoseconds for attention, early prediction, routing, exposed read waits, routed expert math, shared expert math, normalization and residuals, and the vocabulary projection. The CPU mode runs without prefetch or GPU projection.

These adjacent intervals partition wall time on the decoding thread. In-flight reads that overlap attention are not added to the read wait. The measured interval for reads includes cache lookup, demand dispatch and joining outstanding work. Percentages use the sum of all timed suffix steps, and overhead outside the stage intervals is reported separately. Reject route changes, known prediction changes, incomplete stages or durations that exceed the enclosing step. Use these runs for diagnosis, not as paired benchmark results.

## First diagnostic under memory constraints

In the [96-slot CPU profile](results/profile-code-96.json) the 49 code suffix steps averaged 173.51 ms exposed reads (73.8%), 33.86 ms attention (14.4%), 11.24 ms expert math (4.8%) and 9.65 ms output (4.1%). All 64 steps matched the reference routes. Pressure was normal and swap held at 951.81 MiB. This is a deliberately constrained CPU profile without prefetch, not a measurement of the default 384-slot hybrid backend.

Every one of the 20,480 expert requests missed. At least 312 other layer-specific expert IDs intervene before reuse. A 96-slot global LRU cannot retain a key across this traversal. A [trace-only simulation](results/frequency.json) counted each requested expert, halved counts every eight steps and evicted by lowest count then oldest use, protecting all eight live choices. At 96 slots it removed 13.9–19.0% of misses. At 384 it made code and prose worse. Keep LRU as the control for larger budgets. Run `python3 -m bench.frequency` to reproduce the simulation.

## Retention experiment

Use the same release build and input for both commands, in separate processes. Alternate which starts first across replications. A smaller slot count keeps this test independent of the larger hybrid trials.

```sh
python3 -m bench.profile code cpu --slots 96
python3 -m bench.profile code frequency --slots 96
```

Both use CPU inference without speculative reads. The frequency variant changes only eviction. The profiler checks ordered router selections, known predictions and the number of cache misses at every position against the matching simulation. It reports total suffix model steps per second, summed misses and exposed read time per step. This timer ends before argmax, unlike the paired llama.cpp comparison.

### First full-model 96-slot code pair

Before the 16 GB protocol began, one [complete pair](results/retention-code-96.json) ran the code trace with the CPU profiler. Each process used 174 MiB of expert payload, no speculative reads and no GPU projection. The first 15 positions seeded the cache. The remaining 49 positions include the output projection and exclude argmax. Each process matched the reference's 2,560 ordered expert groups. All 64 next-token predictions agreed across the two runs.

| Order | Policy | Suffix misses | Exposed reads (ms/step) | Model steps/s |
| ---: | --- | ---: | ---: | ---: |
| 1 | Aging frequency | 13,303 | 148.94 | 4.79 |
| 2 | LRU | 15,680 | 172.92 | 4.30 |

Throughput rose 11.5% in this pair. Peak background CPU was higher during LRU (358% vs 99% of one core), which could account for part of the difference. Both processes recorded normal pressure and unchanged swap. Neither recorded process memory peaks. Keep this result separate from new budgeted trials and from the larger-cache llama.cpp comparison.

## First paired conversation

**Warning pressure (level 2), 0 MiB swap growth.** The [queue run](results/queue-cpu-split.json) completed both 128-token replies for both engines. The eight-thread llama.cpp CPU reference ran first. Each engine retained its own state through 340 input positions. Spillway repeated its earlier 256-token output exactly.

The first 231 generated IDs agreed. For the 104th token of the second answer, Spillway chose ID 1501 and llama.cpp chose 94197. The later inputs differ, so the matched scorer rejected the comparison. The table reports each independent generation with no paired ratio.

| Engine | First token, turns 1 / 2 (s) | Decode, turns 1 / 2 (tokens/s) | Combined tokens/s | Peak RSS (GB) |
| --- | ---: | ---: | ---: | ---: |
| Spillway hybrid | 6.23 / 6.75 | 6.41 / 6.21 | 6.31 | 2.45 |
| llama.cpp CPU | 14.02 / 14.71 | 3.13 / 2.50 | 2.78 | 6.13 |

To diagnose the split, build the long drivers, run `sh bench/build_prefix.sh` and then `python3 -m bench.prefix RUN_DIRECTORY 128` with the two raw captures. This diagnostic reconstructs the shared path through the prediction at input step 316. It checks the native Metal and CPU projections on each identical hidden vector. Each process records its two strongest scores and a checksum of the vocabulary scores. A checksum change can locate numerical drift before a change in the winning token. This extra work is excluded from timings.

### Locating the first score difference

The [shared-prefix replay](results/queue-prefix-before.json) scored 232 positions in 316 input steps at warning pressure with zero swap growth in both processes. Spillway's CPU and Metal projections agreed on every vocabulary score at the checked positions. Compared with llama.cpp, the first differing checksum appeared at input step 260. All 57 checked positions from 260 to 316 had different checksums. The best token remained the same through step 315.

| Engine at step 316 | Score for ID 1501 | Score for ID 94197 | Winner |
| --- | ---: | ---: | ---: |
| Spillway | 23.9670811 | 23.9272747 | 1501 |
| llama.cpp CPU | 23.8519764 | 24.0578518 | 94197 |

In b13791 the [KV cache](https://github.com/ggml-org/llama.cpp/blob/fb89eb95f8936e56d5ca22241a37f5cb1075dadb/src/llama-kv-cache.cpp#L1451-L1465) rounds the visible range up to the next multiple of 256. At 257 live positions the padded count reaches 512. The [CPU attention implementation](https://github.com/ggml-org/llama.cpp/blob/fb89eb95f8936e56d5ca22241a37f5cb1075dadb/ggml/src/ggml-cpu/ops.cpp#L9532-L9688) can then distribute keys across eight threads and merge their partial softmax sums. The original Spillway implementation accumulated all visible rows in one pass. Different rounding can change later quantization and router choices.

## Matched two-turn generation

Spillway now computes partial softmax sums using the eight-thread reference's KV boundaries. After the change, all 232 [shared-prefix records](results/queue-prefix-after.json) matched the reference's two highest token IDs, their scores and the vocabulary checksum. A fresh [independent two-turn run](results/queue-cpu-matched.json) then produced the same 256 visible IDs in both engines, including the previously divergent token at step 316. The original mismatch remains in the evidence above.

**Warning pressure (level 2), 0 MiB swap growth.** Both processes recorded 2,322 MiB of system swap throughout. Spillway ran first. Each answer reached the 128-token limit. Both engines consumed 340 input positions in a 2,048-position context. The combined decode rate covers the 254 tokens after each turn's first token.

| Engine | First token, turns 1 / 2 (s) | Decode, turns 1 / 2 (tokens/s) | Combined tokens/s | Peak RSS (GB) | Peak host estimate (GB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spillway hybrid, 384 slots | 6.14 / 6.79 | 6.41 / 5.53 | 5.94 | 2.43 | 14.72 |
| llama.cpp b13791, eight CPU threads | 14.31 / 15.79 | 3.07 / 2.45 | 2.72 | 6.22 | 13.00 |

The ratio of unrounded rates was **2.18×**. This was a single pair on the prompt used to diagnose the bug. It demonstrates that the repaired implementation can match a two-turn trajectory. Independent prompts and repeated trials are needed to estimate how often the gain holds. The original fixed-ID replication series keeps its earlier binaries so this change cannot affect results mid-study.

## Held-out conversations

Neither of these prompts was used to diagnose or tune the attention correction. The December 30 pairs used the same checkpoint, 384-slot hybrid engine and eight-thread b13791 CPU reference as the corrected queue trial. Both engines generated the same 512 visible IDs across the two conversations. Each of the four replies reached its 128-token cap. Matching output shows agreement with the reference, without establishing that an answer was complete or factually correct.

**Warning pressure (level 2), 0 MiB swap growth in both pairs.** The rates include 254 post-first tokens per engine per conversation. Peak RSS values use decimal GB.

| Prompt | First engine | Final position | Spillway tokens/s | llama.cpp tokens/s | Ratio | Peak RSS, Spillway / reference |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Orchard arithmetic](results/orchard-cpu-matched.json) | llama.cpp | 363 | 6.13 | 2.31 | 2.66× | 2.42 / 6.23 |
| [Library story](results/library-cpu-matched.json) | Spillway | 347 | 6.68 | 3.95 | 1.69× | 2.43 / 6.40 |

| Prompt | Spillway time to first token, turns 1 / 2 (s) | llama.cpp time to first token, turns 1 / 2 (s) |
| --- | ---: | ---: |
| Orchard | 8.82 / 6.90 | 20.61 / 18.73 |
| Library | 7.82 / 7.02 | 17.91 / 17.27 |

Each prompt ran once in one order. Prompt and launch order therefore vary together. The reference ran faster on the story than on the arithmetic task. The two speed ratios describe those particular runs. They do not establish the fastest possible llama.cpp configuration or behavior near the 2,048-step context limit.

## Two turns with 3,156 slots

Both engines generated their own replies from the same two prompts per conversation. The harness supplied only the prompt IDs and conversation boundaries. All four 128-token replies matched each other and the earlier CPU reference, including the follow-up turns. The [placement screen](tuning.md#reference-placement-under-normal-pressure) selected the eight-thread b13791 CPU reference on code. The same configuration was used here without a separate placement search on either conversation.

Spillway used six-worker attention projections, a Metal vocabulary head, predictive reads and overlapped expert computation. The direct pool used 5,998,116,864 bytes including four speculative slots. Both engines used one sequence, a 2,048-step context, the same Q4_K_M file and the same memory guards. The rate for each pair divides 254 tokens by total decode time after each reply's first token. Turn setup, prompt processing and the first token are timed separately.

| Prompt | First engine | Spillway tokens/s | llama.cpp tokens/s | Ratio | Peak RSS GB, Spillway / llama.cpp | Pressure, Spillway / llama.cpp |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| [Orchard arithmetic](results/orchard-3156.json) | llama.cpp | 10.89 | 6.23 | 1.75× | 7.69 / 11.04 | Warning / normal |
| [Library story](results/library-3156.json) | Spillway | 15.04 | 13.40 | 1.12× | 7.70 / 11.77 | Normal / normal |

| Prompt | Spillway first token, turns 1 / 2 (s) | llama.cpp first token, turns 1 / 2 (s) | Spillway decode, turns 1 / 2 (tokens/s) | llama.cpp decode, turns 1 / 2 (tokens/s) |
| --- | ---: | ---: | ---: | ---: |
| Orchard | 7.44 / 3.73 | 13.68 / 7.37 | 11.82 / 10.09 | 5.91 / 6.59 |
| Library | 4.90 / 3.48 | 11.58 / 5.95 | 15.14 / 14.94 | 12.86 / 13.99 |

System swap stayed at zero throughout. Host use peaked at 14.13 GB during the arithmetic run. There was one pair per prompt, with launch order reversed between prompts. Both engines ran faster on the story. A different prompt, launch order or memory load can change these rates. The story result does not establish a sustained 15 tokens/s across workloads.

After [building the overlap drivers](tuning.md#compare-an-overlap-build-with-llamacpp), use these commands only when the large pool fits with ample headroom.

```sh
python3 -m bench.long orchard 0 128 reference --overlap --slots 3156
python3 -m bench.long library 0 128 native --overlap --slots 3156
```

## Rebuilt decoder with 2,560 slots

The release at `5fa0934` includes concurrent shared experts and the Q4_K and Q5_K integer reduction change. The launcher chose 2,560 direct slots (4.87 GB of payload) from the available headroom and kept that setting for both conversations. The [eight-thread CPU reference](tuning.md#reference-placement-under-normal-pressure) and Spillway used the same file, 2,048-step context, 128-token cap per reply and 16 GB monitored budget. The launcher reversed the order of each conversation relative to the earlier 3,156-slot runs.

| Conversation | First engine | Spillway tokens/s | llama.cpp tokens/s | Ratio | Peak RSS GB, Spillway / llama.cpp | Pressure, Spillway / llama.cpp |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| [Library story](results/library-2560.json) | llama.cpp | 14.21 | 9.11 | 1.56× | 6.56 / 10.23 | Warning / normal |
| [Orchard arithmetic](results/orchard-2560.json) | Spillway | 10.92 | 4.21 | 2.59× | 6.57 / 9.01 | Normal / normal |

The two engines independently generated the same 512 visible tokens. Each conversation rate covers the 254 tokens after the first token of each turn. On the story, time to first token was 5.35 and 3.60 seconds in Spillway versus 11.34 and 7.68 in llama.cpp. On arithmetic it was 5.64 and 3.97 seconds versus 15.52 and 12.01. Host use peaked at 14.03 GB. System swap remained zero across all four processes.

There is one pair per conversation at this size. The two pool sizes were measured on different builds under different loads, so their rates cannot isolate either kernel change. In particular, the unchanged reference also varied between sessions. Use the [paired kernel data](tuning.md#same-process-kernel-comparison) to assess the arithmetic change.

```sh
python3 -m bench.long library 0 128 reference --overlap --slots 2560
python3 -m bench.long orchard 0 128 native --overlap --slots 2560
```
