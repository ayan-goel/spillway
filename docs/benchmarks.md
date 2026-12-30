# Benchmark protocol

## Memory budget for new runs

Each measured GGUF process runs separately under the same **16,000,000,000-byte** budget. A stop at 15,500,000,000 bytes reserves 500 MB for growth between observations. The harness checks each of the following independently because they overlap on unified memory.

- Resident set size (RSS) counts pages in RAM, including resident file mappings. Darwin's `wait4` supplies the kernel peak in bytes for a normally completed process.
- Physical footprint uses the larger of the current and lifetime peak values reported by `proc_pid_rusage` at each observation. This is a different accounting of memory charged to the process. It can include compressed memory and graphics allocations. Do not add it to RSS.
- A system-wide estimate adds wired, anonymous and physical compressor pages from `host_statistics64`. It excludes reclaimable file cache. The process RSS check still sees the resident portion of the GGUF.

The parent samples during loading, warmup and generation, with 25 ms sleeps between checks and longer gaps during the regular host checks. On macOS the resident-set resource limit is advisory. This is a monitored stop with a safety margin, not a kernel allocation ceiling. Short spikes can precede termination. The scorer also rejects an excessive peak reported at exit. A stopped child's last sampled values are lower bounds unless an exit peak was collected.

The code replay compares 384 total Spillway expert slots (696 MiB including four staging slots) and the Metal head with eight-thread llama.cpp, one GPU output layer, CPU-mapped experts, no repacking, batch one and a 128-position context. Both use the same checkpoint and inputs. The 22.02 GB mapping describes virtual file ranges. It does not determine RAM use. The first budgeted comparison also waits for three normal readings 15 seconds apart, below 170% background CPU and 13.3 GB of system use, leaving room for startup.

The launch record includes `memory_budget_bytes`. Each process writes `memory.json` with the thresholds, peak bytes and sample count. Paired archives and successful conversation results include both records. Older results without these measurements predate this protocol. Power, call, workload, swap and disk stops still apply. The pressure rule is described below.

## Reference results on the M3 Pro

All speeds are llama.cpp b13791 in tokens/s. Each median includes three warmed synthetic samples, with the range in parentheses. The 35B runs used separate processes.

| Model | Prompt, 128 tokens | Decode, 64 tokens | Evidence |
| --- | ---: | ---: | --- |
| Qwen3-1.7B Q8_0 | 1,584.30 (1,580.25–1,585.52) | 65.25 (64.87–65.55) | [Raw timings and host samples](results/qwen3-1.7b-b13791.json) |
| Qwen3.5-35B-A3B Q4_K_M, CPU only | Skipped | **4.43 (4.40–4.55)** | [Timings and host samples](results/qwen35-35b-cpu-tg64.json) |

The 35B reference used six CPU threads, batch one, mmap, no repacking and no GPU offload. Three launches measured 4.400, 4.429 and 4.554 tokens/s. Each included a one-step warmup before the 64 timed steps. Total process times were 30.09, 29.28 and 28.79 seconds including startup. All host checks recorded normal pressure and 248.5 MiB swap. Background CPU ranged from 95.6% to 236.4% of one core. This measures short CPU decode. The mixed Metal attempts did not produce a valid rate.

The control ran on Metal with six CPU threads. Wall time including startup was 3.93 seconds. Pressure stayed normal, swap stayed at 256.5 MiB and sampled background CPU ranged from 266.1% to 277.2% of one core. This is a dense-model control, not a projection of 35B throughput.

## Pinned inputs

Use the [macOS arm64 archive for llama.cpp b13791](https://github.com/ggml-org/llama.cpp/releases/tag/b13791), commit `fb89eb95f8936e56d5ca22241a37f5cb1075dadb`. Extract into `.local/llama/` without the parent directory. Save the GGUFs by their original filenames under `.local/models/`. Verify SHA-256 before use.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| [llama-b13791-bin-macos-arm64.tar.gz](https://github.com/ggml-org/llama.cpp/releases/download/b13791/llama-b13791-bin-macos-arm64.tar.gz) | 17,968,692 | `c9f4df19633a383999d9821a9293bfccdfee9f6465f95b92e5dd751756788621` |
| [Qwen3-1.7B-Q8_0.gguf](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/blob/90862c4b9d2787eaed51d12237eafdfe7c5f6077/Qwen3-1.7B-Q8_0.gguf) | 1,834,426,016 | `061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a` |
| [gemma-4-12b-it-Q4_K_M.gguf](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/blob/fc034cfff751157913579611efad8462ac1be606/gemma-4-12b-it-Q4_K_M.gguf) | 7,121,861,440 | `0a270ec9fe6b34f4a0d33992b6135117b484ebc4766ab76b51d4ae8c457e4c42` |
| [Qwen3.5-35B-A3B-Q4_K_M.gguf](https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/blob/bc014a17be43adabd7066b7a86075ff935c6a4e2/Qwen3.5-35B-A3B-Q4_K_M.gguf) | 22,016,023,168 | `3b46d1066bc91cc2d613e3bc22ce691dd77e6f0d33c9060690d24ce6de494375` |

## Qwen checkpoint inventory

Run `python3 -m bench.inventory` against the verified Qwen file and b13791 library. This calls the [GGUF metadata API](https://github.com/ggml-org/llama.cpp/blob/b13791/ggml/include/gguf.h) with no tensor data allocation. For the 733 tensors in the file on this Mac, the 120 routed projection tensors total 19,461,570,560 bytes (18.125 GiB). The remaining tensors total 2,543,462,912 bytes (2.369 GiB), excluding the file header and alignment. This says nothing about runtime state or peak residency.

Across all 40 layers the gate and up slices are each 576 KiB and the down slice is 704 KiB. Each expert therefore needs 1,856 KiB. Selecting 8 of 256 experts per layer uses 608,174,080 logical bytes (580 MiB) per token. This is the selected weight volume before reuse. Measure physical SSD traffic separately.

## Running the reference

Use Python 3.10 or newer, with no additional Python dependencies. After verifying the artifacts, run the following from the repository root. Inspect each result before moving on to the larger model.

```sh
python3 -m unittest discover -s tests -v
python3 -m bench.host
python3 -m bench.reference small
python3 -m bench.reference gemma
python3 -m bench.reference qwen
```

The wrapper checks host conditions before launch and about every two seconds during execution. It stops its own benchmark if conditions deteriorate or the 15-minute limit expires. The limit bounds exposure to a thrashing configuration. Review the cause before retrying. Partial runs have no score.

Each run gets a UTC-stamped folder under `.local/runs/` containing the exact argument list and host readings in `host.jsonl`, raw `samples.json`, `stderr.log` and, on success, `rates.json`. Check the build ID, device and placement in the raw output before publishing.

## Interrupted attempts

On December 28, the first Gemma run stopped after 8.32 seconds. Pressure rose from normal to warning, background CPU reached 331.3% and system swap rose from 88.56 to 256.50 MiB. The output file contained zero bytes. There is no rate to report from this attempt. The first Qwen3-1.7B attempt yielded only a prompt row before stopping on background activity. It is also excluded.

The first Qwen3.5-35B run with 40 CPU expert layers and Metal for the remaining work reached warning pressure at 12.48 seconds. Swap held at 256.5 MiB. No complete sample was written. The [host log](results/qwen35-35b-pressure.json) cannot distinguish model initialization from the first prompt pass. Later commands include `--progress` for stage diagnostics. This changes stderr logging only.

### Isolated decode

```sh
python3 -m bench.reference qwen --decode-only
```

This replaces `-p 128 -b 128 -ub 128` with `-p 0 -b 1 -ub 1` in the Qwen command below. A 128-token prompt can touch many experts at once. Skipping prompt processing isolates the single-token path and reduces batch scratch. Keep the same file, six threads, placement, warmup and three 64-token decode repetitions. Report this configuration separately. It cannot supply a prompt rate or establish interactive performance.

The mixed CPU/Metal attempt [reached the first generation repetition](results/qwen35-35b-decode-pressure.json) after warmup. At 4.16 seconds the Mac reported warning pressure. System swap held at 248.5 MiB. No timing row was written. Skipping prefill alone did not solve the memory problem.

### CPU-only reference

```sh
python3 -m bench.reference qwen --decode-only --cpu-only
```

This changes only the device configuration, replacing `-ngl 99 -ncmoe 40` with `-ngl 0 -dev none -nkvo 1 -nopo 1`. Keep the same batch, CPU threads, file mapping and token count. A CPU result serves as a diagnostic reference. A comparison against Metal still requires a completed Metal run.

## First measurements

On the 12-core M3 Pro (six performance cores), 18 GiB, macOS 27.2.1 build 26B131, check power, calls, other builds, CPU load, memory pressure and free space before starting. Run one model at a time on AC while quiet. Monitor pressure and swap while running. Do not force a cold cache or adjust system limits.

```sh
.local/llama/llama-bench -m .local/models/Qwen3-1.7B-Q8_0.gguf \
  -t 6 -ngl 99 -ncmoe 0 -lm mmap --repack 1 -fa auto -b 128 -ub 128 -p 128 -n 64 -r 3 -o json --progress
.local/llama/llama-bench -m .local/models/gemma-4-12b-it-Q4_K_M.gguf \
  -t 6 -ngl 99 -ncmoe 0 -lm mmap --repack 1 -fa auto -b 128 -ub 128 -p 128 -n 64 -r 3 -o json --progress
.local/llama/llama-bench -m .local/models/Qwen3.5-35B-A3B-Q4_K_M.gguf \
  -t 6 -ngl 99 -ncmoe 40 -lm mmap --repack 0 -fa auto -b 128 -ub 128 -p 128 -n 64 -r 3 -o json --progress
```

[llama-bench](https://github.com/ggml-org/llama.cpp/blob/b13791/tools/llama-bench/llama-bench.cpp) uses synthetic IDs. These are separate pp128 and tg64 tests, each with the built-in warmup (128 prompt tokens or one decode step). Report median and range of the three individual rates to reduce sensitivity to transient OS activity. Never combine the two speeds. Record load errors, elapsed time and swap delta. CPU expert placement applies to the first 40 blocks. Test more GPU placement where safe before drawing conclusions.

## End-to-end comparison

Freeze a public prompt set covering code, prose and math before tuning. Keep tuning prompts separate. Reuse exact prompt token IDs, batch one, 2,048 context, 256 greedy output tokens, identical EOS policy, no drafts and no prompt reuse. Save token IDs and verify parity before timing. If outputs diverge, report the first disagreement and replay fixed IDs for diagnostic timing only.

Use warm sessions, one untimed pass then five paired runs per prompt, alternating engine order. Time load and time to first token separately. For decode, divide 255 by synchronized wall time from first token to last. Report every sample, median paired ratio and range, peak process memory, system pressure, swap change, useful and wasted read bytes and stalled time. Identify OS cache effects. Do not infer physical SSD traffic from logical read calls alone.

### Host checks

Run `python3 -m bench.host` from the checkout. It reads AC power, memory pressure, audio/call assertions, process CPU, swap and disk space without changing system settings. Builds and busy collectors block immediately. Background use of at least three cores prevents launch and stops a running test after two consecutive readings. Six cores of background work stop it immediately. The log records CPU use as a percentage of one core, excluding the benchmark process. Review background use and repeat runs in quieter conditions before claiming a speedup. Audio assertions are conservative indicators and can miss calls. Check the calendar and active workload independently before starting.

As of the evening of December 29, both engines can start and continue at macOS pressure 1 (normal) or 2 (warning). A run that encounters a warning keeps the warning label even if pressure later falls. Level 4 (critical), unknown pressure, loss of AC power, less than 40 GiB of disk space or at least 256 MiB of swap growth disqualifies a run. The 15.5 GB memory stop still applies. Earlier interrupted runs remain excluded.

Each GGUF capture samples pressure, swap and the current power source alongside memory, with 25 ms sleeps between probes. It also runs the full workload checks approximately every two seconds. Stops happen on detection, subject to scheduling and system calls. Each engine's memory record includes the peak pressure and the starting, final and highest swap readings in MiB. Growth is the maximum increase over the lower of the pair and process starting values. Use the worse pressure and larger swap increase when labelling a pair. Report warning runs separately because compression and paging can affect throughput.

## Later comparison with Qnow

For Qwen4-35B-A3B, run both engines on the M3 Pro. Start with identical greedy decoding without drafts, then compare speculative modes separately. Match the [published Qnow configuration](https://github.com/chengus/Qnow/blob/79da008bcd459e07fd045276a41f1247019a45dd/results/summary.md) where possible, including MLX 4-bit weights, a 10 GiB budget, thinking enabled, 2,012 output tokens, three draft tokens and prefetch off. Record acceptance and actual output length. Its reported M1 Pro rate of 14.11 tokens/s is external context only. Check storage requirements before downloading or repacking another checkpoint.

## Separate CPU processes

The [CPU-only attempt](results/qwen35-35b-cpu-pressure.json) reached repetition three before a warning at 60.56 seconds. System swap remained at 248.5 MiB. llama-bench produced no completed JSON row. Wall time includes initialization and incomplete work, so dividing an assumed token count by that duration would give an invalid rate.

Run `python3 -m bench.isolated` to use three consecutive processes, each with the CPU-only decode command above and `-r 1`. Each process runs its own one-token warmup. The harness keeps the initial swap baseline across all processes and logs the launch and subsequent host readings separately. Each successful repetition has a complete JSON row. Only three successes yield a median. Startup is excluded from decode speed.

The synthetic sequence restarts in each process, and filesystem caches persist between processes. Compare this result only to a matching sequence and restart protocol. Do not use it to estimate long-session throughput or a Metal speedup.

## First dense comparison

Run `python3 -m bench.dense` on the M3 Pro after building both executables. Each trial launches a new process, runs one untimed token, resets sequence state and times 64 batch-one steps with a full logit projection. The CLI's `--tg64` uses the Darwin C library's seed-one pseudo-random IDs and consumes the extra warmup draw to follow b13791's generation pattern. These are synthetic token steps, without sampling or text decoding. We have not traced the reference input stream to prove ID identity. The tool rotates backend order across three trials. Initialization, shader compilation and loading are outside the timer. All projection waits are inside it. The CPU decoder uses a single thread. llama.cpp uses Metal and six host threads.

| Qwen3-1.7B Q8_0 backend | Run 1 | Run 2 | Run 3 | Median tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Spillway CPU | 22.85 | 23.04 | 23.04 | 23.04 |
| Spillway Metal projections | 19.48 | 20.02 | 20.41 | 20.02 |
| llama.cpp b13791 Metal | 65.44 | 66.61 | 66.97 | 66.61 |

[Raw timings and host readings](results/dense-first.json). The first GPU path lost to both alternatives. It issues 197 synchronous submissions per step, but these results alone cannot separate dispatch cost from kernel cost. The earlier 65.25 control used one process and a separate prefill test. This table uses a different protocol and cannot establish a 35B speedup.

### Interrupted process evidence

An interrupted capture writes `cleanup.json` with the original stop reason, child PID, escalation flag and whether the runner collected an exit status. Successful cleanup also records the exit code and duration. Interrupted trials are never scored. If exit cannot be confirmed, stop the series and investigate before starting another trial.

## Balanced short replications

Freeze the four previous 64-position inputs and the binaries built from `abe8037` before any new tuning. Run `python3 -m bench.repeat --rounds 0 1 2 3 --minutes 60` after `sh bench/build_pair.sh`. The time argument limits the window for starting a process. Each process also uses the existing runtime guards and a 180-second limit.

The 16 planned pairs cover two launches per order for every input. Each uses the 384-slot hybrid configuration and eight-thread CPU reference, with the same one-step warmup and state reset. Rotate input order each round. Keep every attempt, including interruptions, outside the original pilot set. Exclude incomplete pairs and any output difference. Report per-input median paired ratios, ranges and both order strata. Do not mix these fixed replays with held-out, free-running conversation tests.

### Replicating across multiple quiet windows

Run `python3 -m bench.series .local/runs/replication-01 --minutes 60 --pairs 2` to collect up to two new pairs. Use the same directory on the next invocation. The runner checks driver and trace digests, follows the same 16-pair schedule and keeps each attempt in its own directory. It stops when a guard fires. A verified interruption leaves the entire pair outstanding. An unknown exit blocks further work. The runner never pairs a previous process with a replacement half.

Use `--pairs 0` to print the per-input statistics without launching either model. The output is provisional until all four inputs have four completed pairs each. A balanced subset alone does not establish replication. Leave the pinned GGUF unchanged across windows. Its SHA-256 was checked at staging, and the runner avoids a full model scan immediately before timing.

### Short partial Metal controls

With the same frozen Spillway binary in place, build only the additional eight-thread llama.cpp drivers. Use separate series directories for each GPU layer count. The four-layer screen comes first.

```sh
sh bench/build_partial.sh
python3 -m bench.series .local/runs/metal-04 --metal-layers 4 --pairs 1 --minutes 60
```

The 64 IDs, timing, warmup, 128-position context and 384-slot Spillway configuration are unchanged. The reference requests the output layer and three repeating layers on Metal with routed expert tensors pinned to the CPU backend through the public buffer override API. Its KV and operation offload settings use the upstream defaults. The archive requires a matching layer count, positive Metal model buffer and at least 18,560 MiB of CPU-mapped model buffers, enough to contain the routed tensors. These are mapping sizes, not measured resident bytes. A 12-layer build is available for a separate screen if the smaller configuration fits.

The pinned [b13791 loader](https://github.com/ggml-org/llama.cpp/blob/fb89eb95f8936e56d5ca22241a37f5cb1075dadb/src/llama-model.cpp#L2047-L2071) checks for host experts before choosing whether to prefetch an mmap file. That check runs with active GPU layers and unlocked mappings. CPU-only loading defaults to prefetch. Partial offload therefore changes startup behavior as well as compute placement. Keep these series separate, including under memory pressure.

### Matching output-layer placement on the M3 Pro

The b13791 log confirms that four GPU layers include the vocabulary head. To match Spillway's weight placement, run the output-only reference with the same 384-slot native driver, eight reference threads and a separate results directory. For the two-turn test, build the long drivers before this helper.

```sh
sh bench/build_head.sh
python3 -m bench.series .local/runs/metal-01 --metal-layers 1 --pairs 1 --minutes 60
python3 -m bench.long queue 1 128 native
```

This driver serially compiles the 39 embedded Metal libraries from the verified b13791 distribution on the M3 Pro. It matches the [upstream compile options](https://github.com/ggml-org/llama.cpp/blob/fb89eb95f8936e56d5ca22241a37f5cb1075dadb/ggml/src/ggml-metal/ggml-metal-device.m#L456-L505) before calling the unmodified library in the same process. The stock parallel compiler repeatedly exceeded the background CPU limit. The guards remain active during initialization. Report serial preparation as part of process wall time and the long driver's model setup time. It occurs before the one-token warmup and all timed decode steps. Avoid comparing cold launch times across these configurations.

#### Observed partial offload

[Placement logs and pressure readings](results/metal-placement.json) for the synthetic screen on December 29, 2026 confirm where weights were mapped. The four-layer experiment used a local prototype of the serial preparation step. The output-only experiment used the checked-in driver. Both used the same b13791 library and eight CPU threads.

| Reference GPU layers | Repeating layers on GPU | GPU mapping (MiB) | CPU mapping (MiB) | Time until guard stop (s) |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 3 | 509.63 | 20,476.00 | 14.54 |
| 1 | 0 | 397.86 | 20,587.78 | 18.58 |

Both runs included the output projection on Metal. Both reached warning pressure before producing a complete sequence, even with constant system swap. The time until the guard fired includes preparation and setup and cannot be used to estimate decoding speed. These attempts establish no speed ratio against llama.cpp Metal. Defer larger GPU placements until the smaller control can finish under the same limits.

### First monitored 35B code run

The [December 29 capture](results/budget-code-first.json) used the same 16 GB budget and output-head placement for both processes on the pinned 35B file. Spillway ran first. The runner waited for a separate quiet window before starting llama.cpp. All sizes below use decimal GB.

| Engine | Peak process RSS | Peak observed footprint | Peak host estimate | Outcome |
| --- | ---: | ---: | ---: | --- |
| Spillway, 384 slots | 2.440 GB | 0.909 GB | 12.893 GB | 6.47 tokens/s over 49 suffix steps |
| llama.cpp b13791, 8 threads, output on Metal | ≥3.593 GB | ≥0.311 GB | 12.267 GB | Warning pressure after 4.11 s |

All 64 Spillway predictions matched the earlier code reference. The new reference mapped 397.86 MiB on Metal and stopped before returning a sequence. Its RSS is the largest live observation, rounded down, because the earlier interruption path did not collect the kernel peak. No speed ratio or minimum RAM requirement follows from this attempt. Swap stayed at 1,030.19 MiB and the reference exited on SIGTERM within 47 ms. The independent macOS warning occurred below both byte thresholds.

### CPU-only registration in monitored trials

The pinned release can compile Metal libraries at backend registration even with zero layers on the GPU. For the CPU-only pair and conversation references, the runner now passes [`GGML_METAL_DEVICES=0`](https://github.com/ggml-org/llama.cpp/blob/fb89eb95f8936e56d5ca22241a37f5cb1075dadb/ggml/src/ggml-metal/ggml-metal.cpp#L1079-L1098) in the child's environment and records it in the launch log. Existing CPU placement flags remain in force. The native and GPU reference processes keep their ordinary environment. Older CPU evidence predates this startup change.

### First completed comparison under the 16 GB budget

**Warning pressure (level 2), 0 MiB swap growth.** The [December 29 code replay](results/pairs/code-cpu-warning.json) used 15 fixed prompt IDs followed by 49 timed IDs. All 64 next-token predictions agreed. The eight-thread CPU reference ran first with zero GPU layers. Spillway used the Metal vocabulary projection and four predictive buffers inside the 384-slot pool. Both used batch one and the same Q4_K_M file.

| Engine | Decode tokens/s | Peak RSS (GB) | Observed peak footprint (GB) | Peak host estimate (GB) | Process seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| llama.cpp b13791 CPU | 2.94 | 5.94 | 0.19 | 13.77 | 39.96 |
| Spillway hybrid | 6.73 | 2.44 | 0.91 | 13.40 | 12.89 |

Spillway decoded **2.29×** as fast in this single pair. Both ran at warning pressure throughout the full host checks. Swap held at 2,056.69 MiB. RSS includes resident mapped pages, so a higher RSS can coexist with a lower private footprint. Treat this observation separately from normal-pressure trials. The launch order may favor Spillway through filesystem caching. These data establish neither a repeated speed ratio nor a comparison with llama.cpp Metal.

### Matched Metal output on code

**Warning pressure (level 2), 0 MiB swap growth.** In the [first output-only pair](results/pairs/code-head-warning.json) both engines put the vocabulary projection on Metal and ran the repeating layers on CPU. The reference log confirmed 1/41 layers offloaded, zero repeating layers and a 397.86 MiB Metal model buffer. Serial shader preparation was part of process startup. Decode began after warmup and reset. All 64 greedy choices matched each other and the separate CPU reference.

| Engine | Decode tokens/s | Peak RSS (GB) | Observed peak footprint (GB) | Peak host estimate (GB) | Process seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| llama.cpp b13791, output on Metal | 2.55 | 5.36 | 0.31 | 13.98 | 29.00 |
| Spillway, output on Metal | 7.21 | 2.43 | 0.91 | 13.45 | 11.57 |

This was one reference-first code replay of 15 prompt and 49 timed IDs with a ratio of **2.82×**. Swap stayed at 2,056.69 MiB. The eight-thread CPU reference was faster than this particular llama.cpp Metal configuration in its separate pilot. Use the stronger CPU result when estimating the gain over the fastest measured reference for this workload. Repeat in both orders before generalizing.

#### Reverse order interrupted

In the [Spillway-first attempt](results/pairs-head-swap-stop.json), both processes reached warning pressure. Spillway peaked at 2.41 GB RSS with 0 MiB swap growth. During the reference process, system swap grew from 2,056.69 to 2,316.69 MiB. The first sample over the 256 MiB threshold showed about 260 MiB of growth. The runner sent SIGTERM and collected the reference exit status and 4.34 GB peak RSS within 46 ms. Neither half contributes to a speed ratio. System swap includes activity from other applications, so the increase cannot be attributed to llama.cpp alone.

### Monitored replication series

On December 29–30, 2026, Spillway decoded faster in all 16 completed pairs on the same M3 Pro and Qwen3.5-35B-A3B Q4_K_M file. The median paired speedup was **2.49×** across the four equally represented traces. All 1,024 greedy predictions matched across the two engines. The rates below use 808 timed suffix steps per engine. Each engine received the same recorded IDs. The [two-turn test](long.md#matched-two-turn-generation) separately measures independent generation.

| Input | Timed steps per pair | Spillway median tokens/s | llama.cpp median tokens/s | Median ratio | Ratio range | Spillway first | Reference first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic | 64 | 6.44 | 3.74 | 1.72× | 1.54–1.95× | 1.65× | 1.82× |
| Code | 49 | 6.62 | 2.92 | 2.39× | 2.09–2.57× | 2.16× | 2.57× |
| Prose | 48 | 7.13 | 2.99 | 2.57× | 2.25–2.81× | 2.48× | 2.62× |
| Math | 41 | 6.31 | 2.42 | 2.61× | 2.56–3.07× | 2.58× | 2.84× |

Each row covers four pairs, twice in each order. Each pair divides the two unrounded decode rates before aggregation. The last two columns show the median ratios for each launch order. The median was 2.24× with Spillway first and 2.57× with the reference first. This consistent order effect matters when evaluating one-off comparisons.

**Warning pressure (level 2) in all 16 pairs.** Fifteen recorded zero swap growth. The first synthetic reference recorded 186.69 MiB. Maximum peak RSS was 2.44 GB for Spillway and 6.50 GB for llama.cpp. The highest system estimate was 14.61 GB. Both engines used a 16 GB budget and a 15.5 GB stop. These observations describe a memory-constrained Mac. Repeating four short traces cannot establish performance across arbitrary prompts, other memory conditions or every llama.cpp configuration.

The [manifest](results/repeats/inputs.json) pins the two short drivers and four traces. This study used the frozen hybrid decoder with 384 slots, prefetch and Metal output against b13791 CPU with eight threads. It excludes subsequent engine changes, including the attention grouping correction for contexts beyond 256 steps. Each process ran an untimed warmup, cleared its sequence state, then processed 64 input IDs at batch one. We retained filesystem caches, timed model steps and greedy selection, and excluded startup and the prompt prefix.

#### Raw evidence by round

| Round | Synthetic | Code | Prose | Math |
| --- | --- | --- | --- | --- |
| 1 | [1.54×](results/repeats/0-synthetic-native.pair.json) | [2.57×](results/repeats/0-code-reference.pair.json) | [2.72×](results/repeats/0-prose-native.pair.json) | [3.07×](results/repeats/0-math-reference.pair.json) |
| 2 | [1.69×](results/repeats/1-synthetic-reference.pair.json) | [2.22×](results/repeats/1-code-native.pair.json) | [2.43×](results/repeats/1-prose-reference.pair.json) | [2.56×](results/repeats/1-math-native.pair.json) |
| 3 | [1.76×](results/repeats/2-synthetic-native.pair.json) | [2.57×](results/repeats/2-code-reference.pair.json) | [2.25×](results/repeats/2-prose-native.pair.json) | [2.61×](results/repeats/2-math-reference.pair.json) |
| 4 | [1.95×](results/repeats/3-synthetic-reference.pair.json) | [2.09×](results/repeats/3-code-native.pair.json) | [2.81×](results/repeats/3-prose-reference.pair.json) | [2.60×](results/repeats/3-math-native.pair.json) |

Two additional attempts stopped before producing a valid pair. The first code reference hit the background CPU stop, and the first math reference triggered the 256 MiB swap stop at 289.19 MiB of observed growth. We repeated both pairs from scratch in the same order. After the first synthetic pair, the runner paused between batches after 128 MiB of cumulative swap growth and required two minutes without new swapouts before each pair. After the interrupted math attempt, it required ten minutes without new swapouts before resuming.

Run `python3 -m unittest tests.test_replications` to recheck every scheduled pair, trace hash, launch contract, host and memory record, prediction and reported ratio from the committed evidence without loading the model.

### Swap precision

The first overlap pilot recorded 0.0025 MiB of growth. The launch check read the rounded CLI value of 3,569.06 MiB while the live guard read 3,569.0625 MiB from the kernel. The discrepancy is smaller than one 16 KiB page. The original sample remains unchanged. Subsequent host checks read the native byte counter at both cadences. This also avoids a rounding error near the 256 MiB cutoff.

### Broader Metal placement screen

Run `sh bench/build_partial.sh --serial` to build the four- and twelve-layer drivers using the same serial shader preparation as the output-only driver. The unflagged script retains the upstream startup path. The selected builds occupy the same local binary paths, so finish any active series before switching. The frozen CPU study and native binary are unaffected.

Use the fixed 64-position code input with llama.cpp first and 384 slots on the native side, as in the output-only pilot. Each reference keeps all routed expert matrices CPU-mapped. The GPU layer counts include the vocabulary head. First check four layers, then twelve only after a valid pair. A mismatched greedy prediction excludes a speed ratio. Require stable paging for two minutes before each process, preserve the 16 GB budget and pause the batch if cumulative growth reaches 128 MiB.

#### Initial placement results

Each pair below matched all 64 predictions at warning pressure with zero swap growth. The rates use the 49-step generated suffix. Peak RSS is in decimal GB. Mapped weights are reported separately in MiB.

| GPU layers including head | Metal weight mapping | Spillway tokens/s | llama.cpp tokens/s | Ratio | Peak RSS, Spillway / reference |
| --- | ---: | ---: | ---: | ---: | ---: |
| [4](results/pairs/code-metal-4.json) | 509.63 | 6.67 | 2.70 | 2.47× | 2.44 / 5.24 |
| [12](results/pairs/code-metal-12.json) | 812.11 | 6.68 | 2.84 | 2.36× | 2.44 / 5.22 |

The reference rate rose from the earlier 2.55 tokens/s output-only pilot. Run-to-run variation and host cache state can also change rates. With one pair per setting these data are a screen for further testing. To extend the screen, build `sh bench/build_head.sh 24` and `sh bench/build_head.sh 41`. The latter places the dense work in all 40 repeating layers and the vocabulary projection on Metal. Both still use CPU-mapped expert weights. Require the matching repeating-layer count and output placement in the captured log before accepting results.

#### Standalone 24-layer observation

The [24-layer reference](results/code-metal-24-reference.json) confirmed a 1,265.83 MiB Metal mapping, with the output and 23 repeating layers offloaded. Pressure was at warning level and swap increased by 34.25 MiB during the process. Peak RSS was 4.98 GB. The reference alone measured 3.30 tokens/s on the 49-step code suffix. System swap continued rising after exit, so the batch paused before launching Spillway. **No paired speed ratio** is available.

With the same 64 inputs, this llama.cpp configuration changed the winning token relative to llama.cpp CPU at one-based steps 4 and 31. The latter falls inside the timed suffix. Keep this reference observation visible when discussing the fastest tested placement, even though it fails the exact-choice comparison. Run `sh bench/build_placement_check.sh` and `python3 -m bench.placement_check` to inspect the two leading scores through step 31 under each placement, using the same 128-position context, eight CPU threads and warmup as the short drivers.

#### Reproducing the 24-layer split

[Independent CPU and 24-layer Metal diagnostics](results/code-placement-scores.json) passed the same 31 input IDs to the same b13791 library. Both used a 128-position context, one warmup and a reset. Neither process loaded Spillway's engine. Both encountered warning pressure and recorded zero swap growth. Peak RSS was 6.43 GB for CPU and 4.99 GB for Metal.

| Input step | CPU winner / runner-up | CPU margin | Metal winner / runner-up | Metal margin |
| ---: | --- | ---: | --- | ---: |
| 4 | 421 / 1510 | 0.07953 | 6725 / 421 | 0.00677 |
| 31 | 725 / 369 | 0.02059 | 369 / 725 | 0.04170 |

The vocabulary score checksums differed from the first position. Both placements repeated their original top choices at all 31 positions, including the two changes. This isolates the change to reference placement without identifying a particular kernel. Keep the exact-choice gate. The final screen uses 41 dense layers with routed expert matrices still on CPU and checks every reference choice before launching a paired native run.

#### Maximum dense offload stopped on swap

The [41-layer capture](results/metal-41-swap-stop.json) reached warning pressure and the first sample over the 256 MiB swap limit recorded 256.875 MiB of system growth. llama.cpp exited on SIGTERM within 31 ms without escalation. Process peak RSS was 2.77 GB and the peak system estimate was 13.86 GB. No timing sequence was returned. Spillway did not launch for this attempt, and there is no score for this placement.

The reference mapped 1,910.26 MiB on Metal while keeping routed weights on CPU. The loader assigned IDs 0 through 40 to MTL0 and reported 41/41 offloaded, but its summary said 39 repeating layers. The [b13791 reporting code](https://github.com/ggml-org/llama.cpp/blob/fb89eb95f8936e56d5ca22241a37f5cb1075dadb/src/llama-model.cpp#L2183-L2196) clamps 41 to 40 and then subtracts one for the head. The [actual assignment loop](https://github.com/ggml-org/llama.cpp/blob/fb89eb95f8936e56d5ca22241a37f5cb1075dadb/src/llama-model.cpp#L1974-L1999) includes all 40 repeating layers and the output. The validator accepts this specific reporting discrepancy only with complete ordered assignment evidence. The swap stop still excludes the run.

#### What the placement screen establishes

For this code trace the fastest completed Metal reference with exactly matching choices used 12 GPU layers at 2.84 tokens/s. The 24-layer configuration ran at 3.30 tokens/s but changed two choices relative to the CPU reference. The maximum offload has no valid timing. The 2.49× median in the balanced study applies to eight-thread llama.cpp CPU. The Metal pilots do not establish a general speedup over every llama.cpp configuration.
