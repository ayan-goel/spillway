# Qwen3.5-35B-A3B decoder

The native CPU path accepts text token IDs for the pinned Q4_K_M checkpoint on Apple silicon. It implements all 40 main layers. It does not link llama.cpp or use its saved routes during inference. The [test harness](../bench/check_moe.py) alone reads those routes to compare the output after execution.

## Data path

1. Read one Q8_0 embedding and apply the learned RMS norm.
2. For three layers in each group of four, run the four-tap causal convolution, Gated DeltaNet update and gated head normalization. Thirty recurrent states use 60 MiB of FP32 matrix storage plus convolution history.
3. Every fourth layer uses grouped full attention with two KV heads, partial rotary encoding on the first 64 dimensions per head and a separate sigmoid gate. The text path uses the same position on all three rotary axes.
4. After the residual and post-attention normalization, compute router logits and select the exact top eight. Fetch missing gate, up and down projections concurrently into LRU slots. Run the eight experts in parallel, combine in router order and add the sigmoid-gated shared expert.
5. Project the final normalized hidden vector through the Q6_K vocabulary matrix. The command reports the top choice, the ordered routes, miss count and elapsed model-step nanoseconds.

The original file is mapped read-only. Routed projections use [positional reads](routing.md#positional-reads) from a separate descriptor. Other tensors remain file backed. The explicit cache cap does not include model state, framework memory or OS file cache. The implementation uses Accelerate for the top-eight probability sum and ARM SIMD for quantized arithmetic. The default 35B path uses no Metal kernels. The standalone text command can offload the final projection with [--metal-head](metal.md#35b-vocabulary-measurement).

## Check an input path

```sh
python3 -m bench.check_moe synthetic 8 256
```

The last two arguments specify positions and expert slots. Each slot costs 1,856 KiB. A 256-slot smoke test has fewer slots than the 320 distinct expert requests per step. Use a larger cache to test reuse. The harness compares all eight experts in order at each layer. It also checks predicted token IDs when the trace contains them. A token replay checks the model with fixed inputs, not free-running generation or long-context performance.

Sources include the [model configuration](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/2508b2437e382c605eb0fc52b83f5545960f6b4a/config.json), [llama.cpp reference graph](https://github.com/ggml-org/llama.cpp/blob/b13791/src/models/qwen35moe.cpp) and [ggml CPU operators](https://github.com/ggml-org/llama.cpp/blob/b13791/ggml/src/ggml-cpu/ops.cpp).

## First complete replay

On the M3 Pro, `python3 -m bench.check_moe synthetic 64 1024` matched every next-token choice and all 2,560 ordered groups against the [recorded oracle](results/routes/synthetic.json). The 1,024 slots held at most 1,856 MiB. The 7,028 observed misses matched the independent Python simulation. [Step timings and miss counts](results/first-native35.json) include the first cold step of 2.35 seconds and exclude process setup. The 64 steps took 11.065 seconds in total, or 5.78 tokens/s. This was a correctness run, not a paired comparison.

## Paired CPU timing

Build the independent drivers with `sh bench/build_pair.sh` after the native build and [reference setup](cpu.md#compare-with-llamacpp). Run `python3 -m bench.pairs synthetic 1024 reference` or replace the last argument with `native` to reverse order. The fixed prompts use labels `code`, `prose` and `math`.

Both drivers read the same token IDs, run one untimed warmup token (16807) and reset sequence state. Weight pages and the native expert cache survive warmup. The reference uses b13791's CPU backend, six threads, batch one, mmap, disabled repacking and no device offload. Spillway uses native ARM SIMD and dispatch for up to eight concurrent tasks. The timer includes the model step and greedy argmax, excludes process startup, file setup and reporting, and uses the entire generated suffix after excluding prompt positions. Both processes record next-token predictions and nanoseconds. The scorer rejects any different prediction, changed input or missing timing. Compare across process orders because the OS file cache can favor a later launch.

## Initial comparison

In the [first complete synthetic pair](results/pairs/synthetic-native-first.json), Spillway ran first with 768 payload slots (1,392 MiB), followed by llama.cpp CPU. Spillway achieved 6.50 tokens/s versus 3.85 tokens/s for the reference, or 1.69×, with identical greedy choices at all 64 positions. Both processes recorded normal pressure and flat system swap at 248.5 MiB. This is one short synthetic trial. The GPU was not used by either backend.

Two reference-first pairs stopped during Spillway execution on warning pressure, once with 1,024 slots and once with 768. Neither contributes a speed ratio. A single successful ordering is insufficient for a sustained performance claim. The original 4.43 tokens/s upstream result used a separate driver and excluded argmax.

## Matched short replays

Each row uses the same 22,016,023,168-byte GGUF on the M3 Pro, with 768 native slots (1,392 MiB of expert payload). All 64 next-token choices matched in every completed pair. Only the suffix after the prompt is timed for the reported rate. The harness supplies recorded IDs to both programs, so these are fixed-input replays. No draft tokens or predictive reads were used.

| Input | First process | Timed steps | Spillway CPU | llama.cpp CPU | Ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| [Synthetic](results/pairs/synthetic-native-first.json) | Spillway | 64 | 6.50 | 3.85 | 1.69× |
| [Synthetic](results/pairs/synthetic-reference-first.json) | llama.cpp | 64 | 5.94 | 4.60 | 1.29× |
| [Code](results/pairs/code-native-first.json) | Spillway | 49 | 6.53 | 3.01 | 2.16× |
| [Prose](results/pairs/prose-native-first.json) | Spillway | 48 | 6.64 | 3.39 | 1.96× |
| [Math](results/pairs/math-native-first.json) | Spillway | 41 | 6.19 | 3.16 | 1.96× |

Normal pressure and unchanged 248.5 MiB system swap were recorded throughout these completed pairs. The first reference-first prose attempt stopped in Spillway at 4.17 seconds on pressure. A native-first prose retry then stopped during reference loading on CPU contention. It was excluded before the successful pair above. Startup and cache state matter. The two synthetic orderings differ substantially. The six-thread reference and up to eight native tasks are not identical thread budgets. No results here establish a win over llama.cpp Metal, the fastest tuned configuration, long conversations or other Macs.

## Combined Metal and predictive-read comparison

Use `sh bench/build_pair.sh` to rebuild both variants. Adding `--hybrid` to `python3 -m bench.pairs code 384 native` selects the 35B Metal vocabulary head and top-four speculative reads, with 380 resident and four staging slots. It also selects an eight-thread CPU-only llama.cpp reference. The two drivers still get the same file, warmup, reset, 64 IDs and timing boundaries. The flag changes both the native path and the reference thread count. Do not attribute differences from earlier six-thread results solely to the GPU.

### First combined results

On December 28–29, 2026, the M3 Pro completed one hybrid pair per input. Spillway used four speculative buffers inside 384 total expert slots, CPU inference and a Metal vocabulary projection. The reference used the same Q4_K_M checkpoint via b13791 on eight CPU threads without GPU offload. All 256 next-token choices matched. The fixed prompt suffixes are replays of greedy output, not independent live conversations.

| Input | First | Timed steps | Spillway tokens/s | llama.cpp tokens/s | Ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| [Synthetic](results/pairs/hybrid-synthetic.json) | Spillway | 64 | 6.10 | 4.05 | 1.51× |
| [Prose](results/pairs/hybrid-prose.json) | llama.cpp | 48 | 8.44 | 3.92 | 2.16× |
| [Math](results/pairs/hybrid-math.json) | Spillway | 41 | 6.37 | 4.10 | 1.56× |
| [Code](results/pairs/hybrid-code.json) | llama.cpp | 49 | 8.17 | 4.34 | 1.88× |

The median of the four paired ratios was 1.72×. This describes four different inputs and is not a repeated-trial confidence interval. Both reference-first trials showed larger gains than both native-first trials. Input type and launch order are confounded. The first code attempt stopped on background CPU load before yielding a pair and was excluded.

| Input | Spillway prompt seconds | Reference prompt seconds | Spillway wall seconds | Reference wall seconds |
| --- | ---: | ---: | ---: | ---: |
| Synthetic | — | — | 12.47 | 30.57 |
| Prose | 2.95 | 6.73 | 10.55 | 33.94 |
| Math | 3.57 | 6.43 | 10.74 | 30.67 |
| Code | 2.61 | 5.17 | 9.42 | 29.98 |

Wall time includes initialization, warmup, model steps and teardown. Prompt processing here uses single-token steps. Swap stayed at 240.5 MiB and pressure stayed normal at every recorded reading. The guard checked the host before each separate process, so the two halves could be separated by a wait for lower load. No valid 35B llama.cpp Metal baseline was established.

To validate and save a completed pair, use `python3 -m bench.archive_pair RUN_DIRECTORY LABEL NEW_OUTPUT_FILE --hybrid`. The validator checks the mode-specific executable names, model path, token IDs, slots and recorded host conditions before recomputing scores.
