# Progress

## 2026-12-28 · Reference environment

- Confirmed M3 Pro, 12 CPU cores, 18 GiB unified memory and 83 GiB initially free on disk. Verified the official b13791 archive digest. The Metal backend identified the GPU and reported a recommended working set of 14,302.25 MB.
- Pinned both GGUFs in the [benchmark protocol](benchmarks.md). Started staging the Gemma control. Its 7.12 GB file and the 22.02 GB target fit the initial disk budget without repacking.
- Deferred heavy measurements while macOS reported warning-level pressure and roughly 27 GiB of existing swap. No inference rates or correctness claims yet.

Next step is the Gemma reference, then Qwen on the same machine.

## 2026-12-28 · Host checks

Six host tests passed with `python3 -m unittest discover -s tests -v`. A live preflight detected simultaneous work and pressure level 2 and correctly deferred the run.

## 2026-12-28 · Reference runner

The benchmark wrapper captures raw measurements and rejects incomplete samples. All 13 tests passed, including a subprocess fixture, timeout cleanup and simulated memory pressure. The Gemma invocation deferred before loading weights because another workload was active. Fixture rates are not model measurements.

## 2026-12-28 · Comparison order

Confirmed the primary milestone is a same-file Qwen3.5 win against llama.cpp. Added Qwen4 and local Qnow testing as a later phase.

## 2026-12-28 · Gemma staged

The 7,121,861,440-byte Gemma download matched its pinned SHA-256. The Mac still reported pressure level 2 and concurrent work. Started the rate-limited Qwen download with about 76 GiB free. The reference runner now makes the CPU repack choice explicit for each model.

## 2026-12-28 · Both checkpoints verified

Qwen matched its pinned SHA-256 with 53 GiB free after the download. The reference metadata inventory measured 580 MiB of routed weights per token. The previous four-bit estimate was 480 MiB. The inventory and all 17 tests passed. Heavy timing remains deferred during macOS memory pressure.

## 2026-12-28 · Benchmark scheduling

After restart, memory pressure normalized. Spotlight indexing used about five cores, and the signed browser suite had priority. Added background CPU measurements and documented the revised aggregate cutoff before collecting any timing data. All 18 tests passed. A live check still blocked when a protected workload was running below the aggregate cutoff.

## 2026-12-28 · First Gemma attempt

The runner stopped before any timing samples when memory pressure and background load rose together. Updated the runner to report memory pressure first in that case. Added the smaller Qwen3 control and tested placement for all three models.

## 2026-12-28 · Small control preflight

Verified Qwen3-1.7B against the pinned SHA-256. Its first run started at 266.5% background CPU and stopped at the first in-run sample of 303.1%. Pressure stayed normal and swap stayed at 256.5 MiB. Only prompt data was present, so the run is excluded. Added coverage for short bursts, sustained contention and immediate stop conditions. All 20 tests passed.

## 2026-12-28 · Resident reference measured

Qwen3-1.7B Q8_0 completed with normal pressure and no swap growth. Recomputed medians from the three nanosecond samples for each test. The control achieved 1,584.30 prompt tokens/s and 65.25 decode tokens/s. See [raw results](results/qwen3-1.7b-b13791.json) for configuration and host readings.

## 2026-12-28 · First 35B attempt

The CPU-expert configuration reached warning pressure after 12.48 seconds, with no swap growth or timing samples. Saved the host readings and added explicit batch-one decode-only testing with stage logging. All 21 tests passed. The browser verification has the Mac before the next run.

## 2026-12-28 · 35B generation reached

Stage logging confirmed the warmup finished and generation repetition one started. The run stopped at 4.16 seconds with warning pressure, unchanged swap and no timing row. Added a CPU-only placement option and verified that it preserves the file, token counts, batch size and repetition count. All 22 tests passed.

## 2026-12-28 · CPU timing capture

The first CPU-only tg64 run reached repetition three before pressure rose at 60.56 seconds. No JSON row was available. Added an isolated-process protocol with one validated CPU row per launch. All 24 benchmark tests passed.

## 2026-12-28 · CPU reference measured on the 35B target

Three separately launched CPU-only llama.cpp runs completed at 4.400, 4.429 and 4.554 tokens/s. Recomputed the median from nanosecond timings and verified the build, model, CPU placement, pressure and swap readings. See [raw data](results/qwen35-35b-cpu-tg64.json). The first speed target is 4.43 tokens/s under this exact protocol. A claim about the fastest llama.cpp configuration still requires a broader placement comparison.

## 2026-12-28 · C++ loader

Built with Apple Clang 21 and CMake 4.0.3 in Release mode. CTest passed the valid and malformed GGUF fixtures. The independent index check matched every tensor in Qwen3-1.7B (310), Gemma 4 12B (667) and Qwen3.5-35B-A3B (733), including the 35B tensor ranges beyond 4 GiB. See [loader notes](loader.md).

## 2026-12-28 · Dense CPU primitives

Added Q8_0 row decoding, blockwise matrix-vector multiplication and RMS normalization. Both native CTest groups passed. The math fixtures check signed values, two independent half-precision scales, zero activation blocks, shape rejection and weighted normalization.

## 2026-12-28 · First CPU generation

The C++ decoder produced the first continuation for “The capital of France is”. Early tests disagreed at two of 12 positions. Tracing the first divergent layer exposed differences in reduction order, precision in attention and SiLU rounding. After matching those conventions, all 35 full vocabulary rows across prose, arithmetic and code were bitwise equal to b13791. Free-running generation matched all 24 selected token IDs. See [method and limits](cpu.md).

## 2026-12-28 · Held-out CPU regression check

Three additional prompts unseen during CPU tuning matched b13791 on all 42 full logit rows and 24 generated IDs. The six-prompt set is now a fixed regression test. It is no longer held out for Metal tuning.

## 2026-12-28 · First Metal kernel

The Q8_0 matrix-vector kernel compiled and ran on the M3 Pro. The Metal test matched the CPU exactly on 37-row matrices of widths 64, 2,048 and 6,144, including zero inputs and a nonzero buffer offset. It rejected an invalid row stride. The other two CTest groups passed.

## 2026-12-28 · First Metal-backed generation

The Qwen3 decoder now runs every Q8_0 projection on the GPU, retaining attention and nonlinear operations on CPU. Three CTest groups passed. Running the six fixed prompts through the Metal executable matched all 77 full vocabulary rows bit for bit and all 48 generated IDs from the llama.cpp CPU oracle. See [work split](metal.md).

## 2026-12-28 · Dense comparison

Nine guarded runs completed on the 1.7B control. Median rates were 23.04 tokens/s on Spillway CPU, 20.02 with Metal projections and 66.61 on llama.cpp Metal. Normal pressure throughout. The per-projection synchronous GPU path does not earn a speed claim. See [measurements](benchmarks.md#first-dense-comparison).

## 2026-12-28 · Captured real Qwen3.5 routes

Recorded and validated 61,440 expert choices over 192 positions in three independent b13791 contexts. Simulating a 6 GiB expert cache gave 82.9–86.7% LRU hits on generated positions. An offline eviction oracle gained under a percentage point. See [routing data](routing.md).

## 2026-12-28 · Direct expert reads

All four native test groups passed. On the real 35B file, every byte matched the mapped reference for expert IDs 0, 127 and 255 in layers 0, 3 and 39, spanning 27 projections. These are payload checks, not inference timings.

## 2026-12-28 · Timed direct reads

Compared serial and concurrent real-file reads for the same 6 GiB LRU miss sequence on each recorded prompt. Mean per-step read time fell from 43.67–56.06 ms to 29.09–37.07 ms across three traces. Recorded raw timings and [limits](routing.md#physical-read-replay-on-the-m3-pro). All four CTest groups and 29 Python tests passed.

## 2026-12-28 · Benchmark-style access pattern

Recorded a synthetic path matching the b13791 generation procedure with no prompt. The 6 GiB LRU missed 3,738 of 20,480 requests. Direct reads for these misses averaged 18.90 ms per step in one parallel replay. This is a storage-only result. All 30 Python tests passed.

## 2026-12-28 · Quantized expert and output math

Added native ARM Q4_K, Q5_K and Q6_K matrix-vector products with Q8_K activation packing. `sh bench/check_k.sh` linked only the check against the pinned ggml CPU library. Across 128 rows × three inputs × four projection samples (1,536 dot products), every result matched exactly. This verifies the sampled operations before assembling the MoE blocks.

## 2026-12-28 · Bounded live expert cache

The C++ cache now fills real payload slots concurrently, joins all reads before consumption and reuses the least recently used slots. Five CTest groups passed. The integrated reader test compared 24 complete slots against fresh reads from layers 0 and 39 and confirmed 16 misses on two distinct groups plus one repeated group. No throughput claim yet.

## 2026-12-28 · Gated DeltaNet state update

Added the 128-channel transposed recurrent update and an ARM FP32 dot product. Six CTest groups passed, including a controlled unit-key sequence checking decay, innovation, output scale and orthogonal queries.

## 2026-12-28 · First native 35B steps

All 40 layers ran with positional expert reads in the C++ decoder. After correcting the two reduction differences, the first eight benchmark-style inputs matched all 320 ordered groups and all eight top predictions. Six CTest groups passed. See [the 35B data path](moe.md).

## 2026-12-28 · Complete 35B synthetic replay

Verified all 64 top predictions and 2,560 ordered groups using 1,024 live payload slots. The native miss count matched the separate simulator. Added paired reference and native drivers with identical IDs and warmup, tested the comparison gate and kept the unpaired replay separate. All 31 Python tests passed.

## 2026-12-28 · First complete paired timing

One 768-slot, native-first comparison completed with 64/64 identical top predictions. Spillway measured 6.50 tokens/s versus 3.85 tokens/s on six-thread llama.cpp CPU. Two reference-first attempts stopped on pressure during the native pass. Results need repetition and prompt controls. See [evidence](moe.md#initial-comparison).

## 2026-12-28 · Reverse-order and prompt comparisons

Verified the reverse synthetic pair (1.29×), code (2.16×) and math (1.96×) against six-thread llama.cpp CPU. All 64 predictions per pair agreed, and each completed pair stayed at normal pressure and 248.5 MiB system swap. The reference-first prose attempt stopped during native execution on a memory warning. Recorded the partial evidence separately from successful comparisons.

## 2026-12-28 · Shutdown handling verified

A load-only advisory-read probe reproduced delayed termination inside macOS prefetch. After the fix, SIGTERM was sent at the diagnostic timeout, escalation followed after five seconds and the runner collected status −15 at 9.24 seconds after the first signal. A second wait confirmed no unreaped child. Pressure stayed normal and swap stayed at 248.5 MiB. All seven shutdown and ten reference tests passed, including a separate controlled child that ignored TERM and was reaped with status −9. No resource thresholds changed. The interrupted prose attempt is excluded.

## 2026-12-28 · Causal prediction probe

On both code and prose, the native prediction probe preserved all 2,560 ordered groups per trace. Verified every available generated next ID (49 code and 48 prose) from the earlier oracle inputs. At 768 simulated slots, over nine in ten uncached top-four forecasts selected an expert the current layer actually used. The math attempt hit warning pressure and exited cleanly in 44 ms after the guard fired.

## 2026-12-28 · Prose timing and forecast validation

The complete 768-slot prose pair agreed at all 64 positions. Spillway achieved 6.64 tokens/s to 3.39 for the CPU reference on the 48-position suffix. The math and synthetic prediction probes matched all 5,120 ordered expert groups and all available next-token choices.

## 2026-12-28 · Speculative staging

Six native test groups passed. The integration test issued ten predicted reads, promoted four useful payloads and preserved exactly 16 demand misses. All 24 delivered expert payloads matched fresh direct reads, including after useless predictions and eviction.

## 2026-12-28 · Optional early reads

Connected the four-slot staging queue to the live decoder under `--prefetch`. Default behavior remains demand-only. Added a same-capacity comparison that rejects differences in the ordered routes, available output IDs or invalid counters. The integration tests and six native test groups passed.

## 2026-12-28 · Text tokenization

The checkpoint-driven Qwen3.5 tokenizer matched all 54 recorded prompt IDs and passed six byte round-trip cases. The token-ID and timing executables remain independent of the optional text vocabulary index.

## 2026-12-28 · Pressure stop on prefetch

The original 768-slot attempt and the first 384-slot attempt both stopped on a memory warning during prefetch. The harness confirmed exit in 47 ms and 23 ms respectively. Neither pair was scored. Subsequent runs require two stable preflight readings while the Mac is doing background media analysis.

## 2026-12-28 · First free-running 35B text continuation

The standalone text command encoded the original code prompt and generated 12 token IDs with no reference IDs fed back. All 12 matched the [saved continuation](results/text-code.json). Verified that the executable links only system libraries. A separate 384-slot prefetch trial stopped due to sustained background CPU load. Shutdown was confirmed in 39 ms. No partial timing was scored.

## 2026-12-28 · Text output and predictive I/O

The default chat formatter produced “The capital of France is **Paris**.” and started a second sentence before the 12-token cutoff. Two equal-memory 384-slot comparisons completed with matching ordered expert groups and identical predictions between modes. The [first actual prefetch results](routing.md#first-completed-prefetch-pairs) show gains of 10.4% on code and 11.6% on prose. Background CPU differences and limited repetitions constrain the conclusion.

## 2026-12-28 · Metal Q6_K primitive

Added the packed Q6_K matrix kernel for the vocabulary head. Its 37-row fixtures and zero input matched the native CPU exactly. All six native test groups passed, and the CPU K-type checker still matched its 1,536 reference products after sharing activation packing.

## 2026-12-28 · 35B CPU/Metal generation

All 1,489,920 output scores matched CPU across six full-width projections. The warmed median projection took 7.90 ms on Metal versus 10.30 ms on CPU. The combined Metal-head and prefetch path passed the free-running code test. All six CTest groups and 45 Python tests passed.

## 2026-12-28 · Combined comparison harness

Built separate Metal-head plus speculative-read and eight-thread llama.cpp CPU drivers. The pair tests confirmed shared model, input IDs and slot arguments and different backend programs. A full run still requires the post-run token check.

## 2026-12-28 · Combined chat check

The chat command returned “The capital of France is **Paris**.” with Metal projection and prefetch enabled. The first combined timing attempt was excluded after two high background CPU readings. The runner verified shutdown in 47 ms. Updated the README and design to reflect the implemented CPU/GPU split and checked local links in all 14 Markdown files.

## 2026-12-29 · Hybrid results

The combined Metal vocabulary projection and predictive cache path completed four paired replays at 6.10–8.44 tokens/s versus 3.92–4.34 for eight-thread llama.cpp CPU. Independently recomputed every score and confirmed all 256 greedy choices, normal pressure and unchanged system swap. The archive helper still checked only CPU executable names. Corrected its mode-specific validation and tested both positive and negative cases without changing the measurements. All 48 Python tests passed. See [results and limits](moe.md#first-combined-results).

## 2026-12-29 · Replication plan

Prepared a 16-pair counterbalanced test of the existing 35B hybrid build. The initial preflight found battery power and warning pressure. Three focused tests passed for launch order, paired statistics and host rejections. No launch thresholds were loosened.

## 2026-12-29 · Multi-turn implementation

Added interactive input, reset, turn-boundary accounting and a 2,048-step limit in the 35B engine. The C++ fixture verified overflow rejection without state changes, the final token at a length cap and an early stop. The real tokenizer passed whitespace and marker-boundary checks. The full-model long-context run is pending a safe power and memory window.

## 2026-12-29 · Long-run harness ready

Built separate long-context Spillway, eight-thread CPU and four- and twelve-layer Metal reference drivers. Encoded three two-turn prompt pairs with 84, 107 and 91 total input IDs before generated replies. Three timing tests passed, including rejection of mismatched continuations and unconfirmed GPU placement. See [method](long.md). No performance numbers yet.

## 2026-12-29 · Stage instrumentation

Added an opt-in model-step profiler to the isolated context build. Two Python tests passed for prompt exclusion, unattributed time and rejection of double counting. Native stage accumulation and conversation tests passed. Profiling is disabled for speed comparisons.

## 2026-12-29 · First replication attempt

Spillway matched all 64 synthetic predictions at 6.35 tokens/s. The eight-thread CPU reference encountered warning pressure after 16.54 seconds. The runner reaped it in 76 ms with no swap growth and excluded the incomplete pair. No paired gain is inferred. Longer conversation checks now identify the first different token and turn, including an earlier end-of-sequence.

## 2026-12-29 · Remove unused prompt projections

The first hybrid profiling attempt encountered pressure before completing a token. It was reaped in 39 ms and excluded. Queued a smaller CPU diagnostic. The conversation fixture now verifies a 2,048-ID prompt needs only one output projection for one reply token and preserves all state updates. Native syntax checks and four long-driver tests passed. The live gain has not been measured yet.

## 2026-12-29 · First complete stage profile

The low-memory 96-slot CPU run completed with exact routes and known predictions. Exposed reads took 73.8% of suffix time with no cache hits. An aging frequency simulation reduced misses on all four 96-slot workloads but regressed two of the 384-slot workloads. The first partial Metal attempt stopped at library initialization under CPU load. The native-first long run stopped on pressure at 4.15 seconds. Both exits were verified. No long speed claim.

## 2026-12-29 · Native retention policy

Moved slot selection into its own module. The optional frequency policy protects all eight selected IDs before choosing victims. The default remains LRU. Both policies matched independent Python simulations at every position across four traces and four capacities (32 replays, 2,048 positions). Each group had eight distinct, in-bounds slots. These checks exercise allocation decisions without reading model weights.

## 2026-12-29 · Check retention during inference

Added an experimental CPU frequency mode to the profiler. Six Python checks and four targeted native tests passed. The comparison now rejects a single incorrect miss count even if generated IDs agree. The interactive decoder retains its original eviction policy pending measured benefit.

## 2026-12-29 · Router copies

Confirmed all 40 router shapes and sizes in the pinned GGUF. All 256 synthetic rows matched the old dot product bit for bit with deliberately unaligned data. The truncated-row check and the cache, replay and profiler tests passed. The speed impact remains unmeasured.

## 2026-12-29 · Recheck archived pairs

The archive validator now rejects a guard stop even if the child had flushed complete output. It also rechecks CPU load, disk headroom, elapsed time and swap across both processes. All nine existing pair files passed the host checks and reproduced the stored rates and ratios from their token timings. This audit adds no new observations.

## 2026-12-29 · Resume interrupted comparisons

Added a runner that preserves the original launch schedule across windows. The interruption fixture confirms that the next attempt repeats both halves in the prescribed order and preserves completed pairs. A second fixture verifies refusal after a driver change or unconfirmed child exit.

## 2026-12-29 · Partial Metal replication drivers

The second synthetic attempt completed 64 native steps at 6.46 tokens/s, matching all saved predictions. The CPU reference hit warning pressure at 2.07 seconds during loading. Cleanup confirmed exit after escalation, with no swap growth. The pair was excluded. Built four- and twelve-layer llama.cpp drivers for the same short inputs, with separate evidence and configuration checks. No GPU throughput is inferred from a successful build.

## 2026-12-29 · First live two-turn result

Spillway generated 256 visible tokens across two turns. The follow-up retained the three-worker setting. The combined decode rate was 6.34 tokens/s. The scorer now checks positions after both capped and early-ending replies. The CPU reference exited under the background-load guard at 2.11 seconds and was reaped in under 5 ms. No reference speed was recorded.

## 2026-12-29 · Metal placement check

Separate-process shader preparation failed to prevent a CPU spike in the next process. Matching b13791's compile options inside the reference process let its loader initialize all 39 libraries in 14 ms after serial preparation. The four-layer driver mapped 509.63 MiB on Metal and 20,476 MiB on CPU. The log confirmed three repeating layers and the vocabulary head on Metal. Warning pressure stopped the run at 14.54 seconds with unchanged swap. Exit was verified in 47 ms. The new one-layer driver tests only the head, matching Spillway's weight placement.

The first head-only attempt stopped during preparation when background load exceeded three cores on two consecutive checks. The child exited in under 2 ms. Model placement was not yet confirmed.

## 2026-12-29 · Output-only control

The next attempt confirmed exactly one GPU layer with a 397.86 MiB output mapping and zero repeating layers offloaded. Warning pressure stopped the process after 18.58 seconds. Cleanup took 47 ms with no escalation or swap growth. Retained placement evidence and excluded both partial GPU runs from scoring. Switched to the lower-memory 96-slot retention comparison while waiting for more headroom.

## 2026-12-29 · Frequency policy correctness on Qwen3.5

The 96-slot code run returned all 64 model steps before the final host reading showed warning pressure. Its timings are excluded. All 2,560 ordered expert groups and every known prediction agreed with the reference. Miss counts matched the independent simulation at every step, including 13,303 total misses across the 49-step suffix versus 15,680 for LRU. The new low-memory I/O replay uses the exact misses from each policy to separate read cost from full model residency.

## 2026-12-29 · Measured small-cache read savings

The SSD-only 96-slot replay reduced mean read time by 14.73% for code and 13.85% for prose. Verified all 194 per-step miss counts against the simulated plans, checked each host log and recomputed the means from raw durations. Full-model timing remains separate.

## 2026-12-29 · Shared memory budget

Stopped the old queue before changing the protocol. Added physical memory accounting and a 16 GB decimal budget to GGUF captures, with a 500 MB stop margin. A small real child verified Darwin peak RSS collection. Injected over-budget samples verified preflight refusal, child shutdown and rejection of incomplete evidence. Earlier trials have no retroactive budget claim.

## 2026-12-29 · First full-model eviction comparison

Recovered and validated the completed code pair from the earlier queue. Aging frequency measured 4.79 model steps/s against 4.30 with LRU at 96 slots. The queued prose pair never started. This was one ordering with unequal background load before peak monitoring. The default remains unchanged.

## 2026-12-29 · First monitored reference attempt

Spillway completed the code replay at 6.47 tokens/s with 2.44 GB peak RSS. The output-only llama.cpp reference reached at least 3.59 GB before macOS reported warning pressure. The earlier shutdown path reaped the child without retaining the kernel RSS peak. Updated cleanup to use Darwin wait4 for both normal termination and escalation. Both paths passed with live test children. Stopped attempts remain ineligible for scoring.

## 2026-12-29 · CPU reference startup

Removed unused Metal registration from the CPU-only reference process through the upstream device-count setting. A fixture verified isolation from the parent, Spillway and the GPU reference. The next CPU comparison uses reference-first order and waits for four normal readings 15 seconds apart under 150% background CPU and 12 GB estimated host use. Runtime guard thresholds remain unchanged.

## 2026-12-29 · Warning-aware measurements

Stopped the waiting normal-only job. The replacement CPU comparison accepts normal and warning pressure on both sides. A live child fixture verified shutdown at critical pressure before the next full host check. Tests also cover recovered warnings, transient swap growth, battery power and interference from the collector.

## 2026-12-29 · Completed monitored CPU comparison

The first matched budgeted code replay passed all prediction checks. At warning pressure with zero swap growth, Spillway measured 6.73 tokens/s and 2.44 GB peak RSS versus 2.94 tokens/s and 5.94 GB for eight-thread llama.cpp CPU. The reference ran first. Kept the pilot separate from the scheduled repeated trials.

## 2026-12-29 · First completed Metal control

With only the vocabulary head on Metal for each engine, the reference-first code pair measured 7.21 vs 2.55 tokens/s. Both recordings showed warning pressure and zero swap growth. Peak RSS was 2.43 vs 5.36 GB. The CPU-only reference remains the faster of the two monitored llama.cpp pilots. Queued the reverse order and independent two-turn comparison.

## 2026-12-29 · Swap stop on reversed Metal comparison

Excluded the reversed code pair after a 260 MiB increase in system swap. Shutdown completed without escalation and both process peaks were recorded. The two-turn test did not start in that job. For the next conversation comparison, use the faster measured CPU reference and require two minutes of non-increasing swap and low CPU activity before each launch.

## 2026-12-29 · First paired conversation

Both engines finished the two-turn queue prompt at warning pressure with zero swap growth. Greedy outputs diverged after 231 matching IDs, so no paired speed ratio was accepted. Added a diagnostic that checks the exact common input path and evaluates both native output projections on the same hidden vectors.

## 2026-12-29 · Prefix diagnosis

The two native output implementations agreed at every scored position. The first different vocabulary checksum against llama.cpp was at input step 260 and the first different top token at step 316. Both diagnostic processes ran under warning pressure with zero swap growth. Investigating the CPU reference's change in attention reduction order after 256 positions.

## 2026-12-29 · Two-turn parity restored

Fixed the attention reduction and checked it against a double-precision oracle across the 256- and 512-row boundaries and at 2,048 rows. The independent reference and native decoders generated identical 256-token outputs at 2.72 and 5.94 tokens/s respectively. Warning pressure, zero swap growth. Rebuilt the standalone decoder and verified unchanged checksums for the frozen short comparison drivers.

## 2026-12-29 · First independent replication

The first scheduled synthetic pair matched all predictions at 6.11 versus 3.95 tokens/s. System swap grew by 186.69 MiB at warning pressure during the reference run. Preserved this result and paused between pairs for a stable swapout counter. The replication test checks contiguous scheduled coverage, trace digests, launch arguments, host readings, pressure labels and recomputed ratios.

## 2026-12-29 · Interrupted code replication

The reference exited normally but the final two background CPU readings were 337% and 302% of one core. The guard excluded the attempt before Spillway launched. Peak reference RSS was 5.86 GB at warning pressure with zero swap growth. The retry begins both processes from scratch. The two-minute stability check tracks swapouts independently of transient CPU changes. The original CPU, power, memory, workload and swap checks still apply before and during each capture.

## 2026-12-29 · Three verified replications

Verified the scheduled code and prose pairs at warning pressure with zero swap growth. All 192 predictions across the first three completed pairs matched. The math reference stopped on swap growth. Kept the previous results and scheduled the whole math pair again after a longer period of stable paging. This series is incomplete.

## 2026-12-30 · Completed the balanced CPU study

Verified all 16 pairs from the frozen schedule, including both launch orders twice per workload. All 1,024 predictions matched and all 16 ratios exceeded one. The median gain was 2.49×, with a lower median when Spillway ran first. All pairs encountered warning pressure. Fifteen recorded zero swap growth and one recorded 186.69 MiB. The two interrupted attempts were excluded and repeated. The next tests use the two held-out conversations.

## 2026-12-30 · Held-out generation

The two unused prompts matched all 512 independently generated IDs. Orchard measured 6.13 vs 2.31 tokens/s with the reference first. Library measured 6.68 vs 3.95 with Spillway first. Both ran at warning pressure with no measurable swap growth. Kept the two pairs separate from the queue regression case.

## 2026-12-30 · Hybrid profile and per-expert completion

The [384-slot code profile](results/profile-code-hybrid-384.json) measured 85.65 ms of exposed reads (57.7%), 35.40 ms of attention (23.9%) and 11.21 ms of routed expert math (7.6%) per generated step. Warning pressure, zero swap growth. Excluded the prose attempt after a CPU stop with 75.37 MiB of observed swap growth. The cache can now notify a consumer for each ready slot. The byte comparison passed for demand reads, successful predictions, false predictions, hits and eviction. A throwing consumer caused the cache to reject later use.

## 2026-12-30 · Experimental overlap in the profiler

Connected the independent slot callbacks to the routed expert calculation in the diagnostic tool. The control and candidate share the same runtime, quantization and output head. A paired test rejects changes in expert order, predictions, cache misses or speculative reads. The cache, stage and pairing tests passed. Queued both schedules in both orders after stable paging.

## 2026-12-30 · First overlap pilot

Code measured 6.49 model steps/s with the barrier and 6.66 with per-expert dispatch (+2.7%) at normal pressure. The recorded 0.0025 MiB swap delta matches a difference in measurement precision. Replaced the rounded launch reading with native bytes and tested the exact swap threshold. Excluded the first prose attempt after consecutive background CPU readings above 300%. The default remains unchanged.

## 2026-12-30 · Overlap measured in both orders

All four matched replays favored independent dispatch, by 2.69–4.75%. Median improvement was 3.07% at equal slot count. Three pairs encountered warning pressure with zero swap growth. One was normal with the earlier 0.0025 MiB rounding artifact. Added an opt-in standalone flag and a guarded test that exercises the interactive interface and reset.

## 2026-12-30 · Interactive overlap validation

The release CLI with prefetch, Metal output and overlap reproduced all 384 expected tokens, including the repeated first answer after resetting the conversation. Peak RSS was 2.42 GB at warning pressure with zero swap growth.

## 2026-12-30 · Broader Metal controls

Extended serial shader preparation to the four- and twelve-layer reference builds without changing the upstream library. Checked all four short and long executables for the startup helper and verified that unknown build options fail. Queued the short code screen with the same frozen native binary and reference-first order as the output-only pilot.

## 2026-12-30 · Completed four- and twelve-layer controls

Spillway measured 2.47× and 2.36× the reference speed on the code trace with 4 and 12 GPU layers respectively. All 128 choices matched. Both pairs ran at warning pressure with zero swap growth. The larger setting used 812.11 MiB of mapped Metal weights. Added the 24- and 41-layer controls with the same expert override, input and runtime guards.

## 2026-12-30 · 24-layer reference differs from CPU

The standalone 24-layer reference measured 3.30 tokens/s at warning pressure with 34.25 MiB of swap growth. The cumulative swap check paused the batch before the native half. Two of its choices differed from the historical CPU reference on identical inputs, so held the 41-layer case and prepared an isolated comparison of llama.cpp scores through both positions.

## 2026-12-30 · Reproduced the Metal ranking change

Two independent llama.cpp processes reproduced the different choices at steps 4 and 31 on identical inputs. At step 31 they ranked the same two leading candidates in opposite order. Both encountered warning pressure with no swap growth. The 24-layer rate remains standalone. Queued the largest dense offload placement under the same limits.

## 2026-12-30 · Maximum dense placement and shutdown

The 41-layer attempt stopped at 256.875 MiB of new swap during warning pressure, below the byte-limit stop. Verified exit and retained only placement and resource evidence. Rechecked all five Metal placements against the individual assignment logs after identifying the b13791 summary discrepancy. Ended the placement screen without rerunning the maximum configuration under pressure.

## 2026-12-30 · Expert cache expansion

Started a capacity sweep against the current 384-slot overlap path. The private-cache launcher reserves 400 MB beyond the slot payload for other allocations and keeps all live guards. Added read-only projection windows for the larger file-backed experiment. A temporary-file fixture verified unaligned starts, replacement, exact end-of-file reads and out-of-range rejection.

## 2026-12-30 · Direct and mapped slot parity

Verified both backing modes against the original 35B GGUF for demand reads, resident hits, predictive hits, incorrect guesses, eviction and consumer failure. The raw-byte fixture used 96 MB peak RSS at warning pressure with zero swap growth. The cache and range fixtures passed, including the independent LRU and frequency replays. No decoding rate is inferred from the fixture.

## 2026-12-30 · Expansion diagnostic

Added a mapped backing option to the diagnostic decoder and a check against all 64 CPU predictions as well as all 2,560 ordered expert groups. The slot-count and profile tests passed. The new mode is confined to the diagnostic path until measured.

## 2026-12-30 · First measured private capacity increase

Increasing from 384 to 1,280 slots reduced the code trace's combined read and expert interval by 23.28 ms per step. The larger pool measured 7.95 model steps/s at warning pressure vs 6.73 at normal pressure, each with zero swap growth. Both produced all expected expert selections and token predictions. This is a single diagnostic pair. A separate run will measure the reclaimable 3,157-slot pool.

## 2026-12-30 · 6 GB file-backed attempt excluded

The system swap stop fired at 269.25 MiB of growth with warning pressure. Peak RSS was 5.76 GB. The runner confirmed shutdown and skipped the rest of this batch. No timing from this attempt counts. Returned to the 1,280-slot private configuration and queued a separate attention projection experiment after paging stabilizes.

## 2026-12-30 · Large Q8 projection rows

Six workers reduced attention to 17.64 ms per step on both code and prose at 1,280 slots. Throughput rose 14.9% and 10.6% respectively, with all routes, choices and read counts preserved. The four runs had normal pressure and zero swap growth. See the [paired measurements](tuning.md).

## 2026-12-30 · Private capacity boundary

The 1,664-slot attempt hit the swap guard and produced no eligible result. The next comparison holds the cache at 1,280 slots and tests parallel reads of the three expert projections only for groups with at most two unpredicted misses. The concurrent reader produced byte-identical projections in a small fixture at normal pressure with zero swap growth.

## 2026-12-30 · Projection read test under pressure

Excluded the 1,280-slot parallel read attempt after the swap stop and confirmed process exit. Moved the scheduling comparison to a 14.5 MiB scratch buffer. Replaying the previous forecasts with 1,276 resident slots reproduced the miss, issued and useful counts at all 64 positions on each trace.

## 2026-12-30 · Independent overlap drivers

Built separate short replay and two-turn executables for the overlap scheduler. The short comparison now checks saved launch arguments and measured memory before reporting a tuned pair. Tests cover schedule mislabelling and identical input, slot and reference settings. The original barrier executable paths remain unchanged.

## 2026-12-30 · Isolated storage and Metal checks

Splitting the three projections for one or two uncovered experts saved 5.18–9.22 ms per suffix step in four storage comparisons. Added a replay mode and verified every read count against the prior full profiles. The packed Metal kernel preserved the logits but showed little consistent benefit. Kept it out of the decoder. [Method and timings](tuning.md#parallel-projection-reads)

## 2026-12-30 · Full parallel read comparison

The 768-slot comparison completed both traces with zero swap growth at warning pressure. Code was flat and prose improved by 2.56%. Preserved the default reader schedule and kept the [per-step evidence](tuning.md#full-decoder-at-768-slots). Routed reads and expert work still took 71–73% of each step.

## 2026-12-30 · Whole-page reader

The isolated [page replay](tuning.md#read-whole-pages-into-aligned-expert-buffers) saved 3.50–5.75 ms per suffix step. Added an opt-in page-aligned diagnostic with separate payload and allocation accounting. Verified unaligned starts, EOF, short buffers, cache reuse, eviction and in-flight promotion. The checkpoint fixture matched direct and mapped reads at warning pressure with zero swap growth and 106 MB peak RSS.

## 2026-12-30 · Page-aligned capacity check

Excluded the 768-slot attempt after the swap stop and confirmed process exit. Reduced both modes to 384 slots for the next comparison and required ten minutes without new swapouts before beginning it. The page-aligned buffers use 714 MiB at that capacity.

## 2026-12-30 · Larger private pool under normal pressure

The [3,121-slot profile](tuning.md#private-capacity-under-normal-pressure) reached 11.07 model steps/s on the code suffix with 5.93 GB of expert payload and zero swap. The 1,280-slot control reached 8.96. A separate retry at 768 slots completed both reader comparisons with identical routing and predictions. Page alignment improved code by 3.1% and prose by 5.1% at the cost of 36 MiB of padding.

## 2026-12-30 · Dense Metal retry and 6 GB controls

The 41-layer llama.cpp configuration completed with normal pressure and zero swap. The eight-thread CPU configuration was fastest on the code placement screen. A fresh pair matched all 64 choices, measuring 9.26 and 6.35 tokens/s respectively for Spillway and llama.cpp. With an equal 6 GB pool budget, page alignment lost on prose and the direct reader retained more experts on both traces. [Placement and pool measurements](tuning.md#fixed-6-gb-private-pools)

## 2026-12-30 · Independent generation with 3,156 slots

Reproduced all 512 CPU tokens on the original two-turn prompts. Spillway reached 10.89 tokens/s on arithmetic and 15.04 on the story. The arithmetic pair saw warning pressure in Spillway, and all other processes were normal. No process grew swap. The reverse code replay reached 10.87 versus 6.78 tokens/s with identical predictions. [Conversation measurements](long.md#two-turns-with-3156-slots)

## 2026-12-30 · Shared expert scheduling

Moved the shared expert into the read and compute interval for overlap mode. The combined expert stage was shorter in all four comparisons. The unchanged attention stage varied enough to confound the largest overall difference. Rebuilt the standalone chat and diagnostic executables. [Results and measurement boundary](tuning.md#overlap-the-shared-expert-with-demand-reads)

## 2026-12-30 · Interactive verification after shared scheduling

Verified all 384 generated IDs through a follow-up and reset in the standalone program at 3,156 slots. Rechecked the earlier interrupted parallel read comparison at 1,280 slots. Changes of +1.02% on code and +0.02% on prose did not justify changing the default. [Checks and conditions](tuning.md#interactive-verification-and-read-scheduling-retry)

## 2026-12-30 · Integer vector reduction screen

Verified 1,536 exact row results and every reference choice on four paired profiles. A long attention interval in one control confounded the largest difference. Retained the [full results](tuning.md#delay-the-integer-reduction-in-q4_k-and-q5_k) and set up a same-process test with alternating kernel order.

## 2026-12-30 · Verified vector reductions

Adopted the integer reduction after all 64 paired kernel timings improved and all outputs matched. Rebuilt the engine and verified 1,536 rows against b13791. Added boundary cases for maximal quantized products and both activation signs. Kept the current prediction cutoff after two small, inconclusive gains. [Measurements](tuning.md#same-process-kernel-comparison)

## 2026-12-30 · Generation after the integer reduction change

Rebuilt the overlap driver and verified every token of the two previous conversations with engine order reversed. Both 2,560-slot pairs completed with zero swap growth. Decode reached 10.92 tokens/s on arithmetic and 14.21 on the story. [Rates, first-token latency and memory](long.md#rebuilt-decoder-with-2560-slots)

## 2026-12-30 · Paired Q8 block experiment

The candidate kept both accumulators in registers and preserved every output in 96 alternating matrix trials. The first full code and prose pairs moved in opposite directions. All predictions, ordered routes, misses and prefetch counts agreed. [Q8 profile evidence](tuning.md#keep-q8-accumulators-in-registers)

## 2026-12-30 · End of the 35B tuning pass

Reversing the Q8 comparison gave +0.004% on code and +0.17% on prose. Kept the production Q8 loop unchanged. The last scheduling and prefetch experiments did not produce a repeatable improvement across inputs. [Measured plateau and remaining costs](tuning.md#where-throughput-leveled-off)
