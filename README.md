# Spillway

Spillway is a C++20 and Metal inference engine that runs [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B), a 35B mixture-of-experts model, from a 22 GB GGUF file on a Mac with 18 GiB of memory. The model doesn't fit in RAM, so Spillway keeps recently used experts in memory and streams the rest from the SSD as each token needs them.

On the same M3 Pro and model file, it decoded faster than llama.cpp in every completed paired run of the 35B model. In the latest two conversations it reached **10.9 vs 4.2 tokens/s on arithmetic and 14.2 vs 9.1 on a story**, with identical output. llama.cpp's speed varied a lot between sessions, and in its best one the lead was smaller: **1.75× on arithmetic and 1.12× on the story**. See [Results](#results-against-llamacpp).

This is an experimental engine for one model on Apple silicon. It has no llama.cpp dependency and works offline once the model is downloaded.

## How it works

The model has 40 layers with 256 experts each, and a router picks eight per layer for every token. The experts take up 18.1 GiB of the file, but one token uses only 580 MiB of them. Consecutive tokens often pick the same experts, so a cache can avoid most of those reads. The remaining 2.4 GiB of weights stay memory-mapped.

```mermaid
flowchart LR
    A[Layer input] --> B[Attention or<br/>recurrent block]
    A --> P[Guess likely experts]
    P -. early reads .-> S[(GGUF on SSD)]
    B --> R[Router picks 8 experts]
    R --> C[Expert cache in RAM]
    S --> C
    C --> E[Run experts as<br/>weights arrive]
    B --> H[Shared expert]
    E --> O[Sum in router order,<br/>next layer]
    H --> O
```

After the last layer, the GPU scores the 248,320-token vocabulary and the engine picks the top token.

These pieces do most of the work:

- **Expert cache.** A fixed pool of 1,856 KiB slots, one expert each, evicts the least recently used. In simulation, a perfect eviction policy with 6 GiB of experts improved the hit rate by less than one percentage point, so the policy stays simple. [Routing traces](docs/routing.md#first-35b-traces-on-the-m3-pro)
- **Direct reads.** Missing experts are read in parallel straight from the original GGUF, bypassing the OS file cache so weights aren't cached twice.
- **Prefetch.** Before attention runs, Spillway applies the router to the layer's input to guess the top four experts and starts reading any that are missing. The real router still makes the final choice, so a wrong guess wastes a read but never changes the output.
- **Overlap.** Each expert starts computing when its own weights arrive, without waiting for the slowest read. The shared expert runs at the same time.
- **Kernels.** Hand-written ARM SIMD handles the quantized math, with large attention matrices split across six workers. Only the final vocabulary projection runs on the GPU, sharing memory with the CPU.

Results are added in a fixed order, and attention follows llama.cpp's rounding, so greedy output can be compared token by token.

### What each piece added

These compare Spillway with itself at different cache sizes, so the gains don't multiply together.

| Change | Measured effect |
| --- | --- |
| [Prefetch](docs/routing.md#first-completed-prefetch-pairs) | +10% on code, +12% on prose |
| [Overlapped reads and compute](docs/routing.md#overlap-measurements) | +3% median over four pairs |
| [Six-worker attention](docs/tuning.md#split-large-q8-projections-by-row) | +15% on code, +11% on prose |
| [Cache from 1,280 to 3,121 slots](docs/tuning.md#private-capacity-under-normal-pressure) (2.4 to 5.9 GB) | +24% on code |
| [Q4_K and Q5_K integer kernels](docs/tuning.md#same-process-kernel-comparison) | 1.23× and 1.30× in isolation, much less in the full decoder |
| [Metal vocabulary projection](docs/metal.md#35b-vocabulary-measurement) | 7.9 ms vs 10.3 ms on CPU |

Reading and running experts still takes [more than half of each step](docs/tuning.md#where-throughput-leveled-off), so storage remains the main limit.

## Results against llama.cpp

**Setup:** 12-core M3 Pro with 18 GiB, the same Qwen3.5-35B-A3B Q4_K_M file, one sequence, greedy decoding and a 16 GB memory budget per process. The reference is llama.cpp b13791 on eight CPU threads with weight repacking off. That was the fastest of [four CPU and Metal placements](docs/tuning.md#reference-placement-under-normal-pressure) tested on a code prompt.

### Conversations

Each engine generated its own replies to two turns of up to 128 tokens each. All 512 tokens matched in both sessions. Rates exclude prompt processing and each reply's first token.

| Session | Prompt | Spillway | llama.cpp | Speedup |
| --- | --- | ---: | ---: | ---: |
| [Latest build, 2,560 slots](docs/long.md#rebuilt-decoder-with-2560-slots) | Arithmetic | 10.92 tok/s | 4.21 tok/s | 2.59× |
| | Story | 14.21 tok/s | 9.11 tok/s | 1.56× |
| [Earlier build, 3,156 slots](docs/long.md#two-turns-with-3156-slots) | Arithmetic | 10.89 tok/s | 6.23 tok/s | 1.75× |
| | Story | 15.04 tok/s | 13.40 tok/s | 1.12× |

Replies also started sooner. In the latest session, the first token took 3.6–5.6 seconds in Spillway and 7.7–15.5 in llama.cpp. Peak resident memory was 6.6 GB against 9.0–10.2 GB, although llama.cpp's figure is mostly file pages that macOS can reclaim.

### Fixed replays

Here both engines process the same recorded tokens, and every prediction matched.

| Test | Spillway | llama.cpp | Speedup |
| --- | ---: | ---: | ---: |
| [Code, 3,156 slots, Spillway first](docs/tuning.md#reference-placement-under-normal-pressure) | 9.26 tok/s | 6.35 tok/s | 1.46× |
| [Code, 3,156 slots, llama.cpp first](docs/tuning.md#reverse-launch-order) | 10.87 tok/s | 6.78 tok/s | 1.60× |
| [16 pairs on four inputs, 384 slots](docs/benchmarks.md#monitored-replication-series) | 6.3–7.1 tok/s | 2.4–3.7 tok/s | 2.49× median |

The 16-pair row gives the range of per-input medians. Those runs used an older build and all took place under macOS memory-pressure warnings.

### Reading these numbers

- **Small sample.** Each conversation ran once per session. The llama.cpp rate moved from 6.2 to 4.2 on arithmetic and from 13.4 to 9.1 on the story, so the lower speedups are the safer estimate.
- **Memory pressure matters.** Spillway hit a pressure warning in the latest story run and the earlier arithmetic run. Swap stayed at zero in all four conversation pairs.
- **It doesn't win everywhere.** On a dense 1.7B model that fits in memory, llama.cpp on Metal ran at [66.6 tokens/s against Spillway's 23.0](docs/benchmarks.md#first-dense-comparison).
- **Not covered:** other Macs, other large models, every llama.cpp setting, or conversations beyond 363 tokens of context.

## Build and run

You need an Apple silicon Mac, a recent macOS SDK, Apple Clang, CMake 3.20+ and Python 3.10+ for the tests.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Download the [pinned Q4_K_M checkpoint](https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/blob/bc014a17be43adabd7066b7a86075ff935c6a4e2/Qwen3.5-35B-A3B-Q4_K_M.gguf) into `.local/models/`, check its [SHA-256](docs/benchmarks.md#pinned-inputs), then run:

```sh
model=.local/models/Qwen3.5-35B-A3B-Q4_K_M.gguf
build/spillway-run "$model" --prefetch --overlap --metal-head --tokens 128 "What is the capital of France?"
```

For a multi-turn chat, replace the prompt with `--interactive`.

| Option | Effect |
| --- | --- |
| `--slots N` | Expert cache size. The default of 384 uses 0.7 GB. The latest results used 2,560 (4.9 GB). |
| `--prefetch` | Read likely experts early |
| `--overlap` | Compute each expert as its weights arrive |
| `--metal-head` | Run the vocabulary projection on the GPU |
| `--tokens N` | Reply limit, 32 by default |
| `--raw`, `--ids` | Skip the chat template, or print token IDs |

Raise `--slots` only if you have the memory to spare, because the program doesn't watch system memory pressure itself. A conversation can use up to 2,048 tokens of context. Decoding is greedy only.

## Documentation

- [Design](docs/design.md), [decoder](docs/moe.md), [Metal kernels](docs/metal.md) and [text interface](docs/text.md)
- [Benchmark protocol](docs/benchmarks.md), [conversation tests](docs/long.md), [tuning](docs/tuning.md) and [raw results](docs/results)
- [Decisions](docs/decisions.md), [progress log](docs/progress.md), [roadmap](SPEC.md) and [prior work](docs/prior-art.md)

Run the Python tests with `python3 -m unittest discover -s tests -v`.
