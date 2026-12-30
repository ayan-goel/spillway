# Spillway

Spillway runs [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) from a 22 GB GGUF on an 18 GiB Mac. It is an experimental C++20 inference engine for Apple silicon with a bounded expert cache, predictive SSD reads and an optional Metal output layer. It runs offline after the model download. The engine has no llama.cpp dependency.

A [fresh 35B code replay](docs/tuning.md#reference-placement-under-normal-pressure) measured **9.26 tokens/s for Spillway and 6.35 for llama.cpp**. The eight-thread CPU reference was fastest among four placements tested. Both engines matched all 64 greedy choices under the same 16 GB physical budget. Memory pressure stayed normal and swap stayed at zero. This is one fixed-input comparison.

A [5.93 GB expert cache](docs/tuning.md#private-capacity-under-normal-pressure) reached **11.07 model steps/s** on a fixed code-completion trace on a 12-core M3 Pro. A smaller 2.43 GB pool reached 8.96. Both runs matched all reference choices with normal memory pressure and zero swap. These diagnostic timings exclude token selection.

Earlier [paired replays](docs/benchmarks.md#monitored-replication-series) matched all 1,024 next-token predictions from eight-thread llama.cpp CPU. In two [held-out conversations](docs/long.md#held-out-conversations), both engines independently generated the same 512 tokens. Those tests used a smaller cache at warning pressure. [Progress](docs/progress.md)

## Build and run

Use a recent macOS SDK, Apple Clang, CMake 3.20+ and Python 3.10+ for tests. From this checkout, build a release binary and run the native fixtures.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Save the [pinned Q4_K_M checkpoint](https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/blob/bc014a17be43adabd7066b7a86075ff935c6a4e2/Qwen3.5-35B-A3B-Q4_K_M.gguf) in `.local/models/` and verify its [SHA-256](docs/benchmarks.md#pinned-inputs). The model and reference binaries stay outside Git.

```sh
model=.local/models/Qwen3.5-35B-A3B-Q4_K_M.gguf
build/spillway-run "$model" --prefetch --metal-head --tokens 12 "What is the capital of France?"
```

The default is a single turn with greedy decoding, 384 expert slots (696 MiB of payload) and up to 32 generated tokens per reply. Use `--interactive` in place of the prompt to keep a conversation across lines. The 35B limit is **2,048 model steps** across all turns. The longest measured conversation used 363 steps. The standalone executable does not monitor system pressure. Use AC power with memory headroom.

| Option | Effect |
| --- | --- |
| `--raw` | Continue text without the chat template |
| `--ids` | Print generated token IDs as JSON |
| `--slots N` | Set the total expert slot budget |
| `--prefetch` | Reserve four slots for speculative reads during attention |
| `--overlap` | Start each expert as soon as its weights are ready. [Four measured comparisons](docs/routing.md#overlap-measurements). |
| `--metal-head` | Run the final 248,320-row vocabulary projection on the GPU |

[Text interface](docs/text.md) · [35B decoder](docs/moe.md) · [Metal kernels](docs/metal.md)

## How a token runs

Each of 40 layers selects eight of 256 experts. The selected weights total 580 MiB per step before reuse. Spillway keeps recently used experts in a fixed pool and fetches missing projections directly from the original file. With prediction enabled, it estimates the current layer's choices before attention finishes. The exact router still selects all eight experts. A wrong guess costs I/O but cannot evict a live weight or replace an expert.

The CPU handles the hybrid recurrent and attention layers and the routed experts. The optional Metal kernel shares the output matrix with the CPU, leaving the routed weights outside the GPU buffer. [Design](docs/design.md) · [Decision log](docs/decisions.md)

## What the measurements show

| Experiment | Observed result |
| --- | --- |
| [35B llama.cpp Metal placement screen](docs/benchmarks.md#what-the-placement-screen-establishes) | 6.68 vs 2.84 tokens/s for the 12-layer pair at warning pressure with zero swap growth. At 24 layers, llama.cpp reached 3.30 but changed two predictions. The 41-layer run stopped on swap growth, then [completed under normal pressure](docs/tuning.md#reference-placement-under-normal-pressure). |
| [35B with both output layers on Metal](docs/benchmarks.md#matched-metal-output-on-code) | 7.21 vs 2.55 tokens/s on code. One reference-first pair at warning pressure, zero swap growth. |
| [35B code replay under a 16 GB budget](docs/benchmarks.md#first-completed-comparison-under-the-16-gb-budget) | 6.73 vs 2.94 tokens/s for eight-thread llama.cpp CPU. Peak RSS 2.44 vs 5.94 GB. One pair at warning pressure, zero swap growth. |
| [35B two-turn generation](docs/long.md#matched-two-turn-generation) | 2.18× vs eight-thread llama.cpp CPU after correcting attention rounding. All 256 tokens matched. Warning pressure, zero swap growth. |
| [35B hybrid vs eight-thread llama.cpp CPU](docs/moe.md#first-combined-results) | 1.51× synthetic, 2.16× prose, 1.56× math and 1.88× code. 384 total expert slots. |
| [35B demand reads vs six-thread llama.cpp CPU](docs/moe.md#matched-short-replays) | 5.94–6.50 vs 3.85–4.60 tokens/s on synthetic inputs. Single short code, prose and math pairs measured 2.16×, 1.96× and 1.96×, all with Spillway first. |
| [35B prefetch vs demand](docs/routing.md#first-completed-prefetch-pairs) | +10.4% on code and +11.6% on prose with 384 slots. One pair each, with different background loads. |
| [35B output matrix only](docs/metal.md#35b-vocabulary-measurement) | 7.90 ms on Metal vs 10.30 ms on CPU, median of five warmed samples. |
| [Dense 1.7B control](docs/benchmarks.md#first-dense-comparison) | Spillway CPU 23.04, synchronous Metal 20.02, llama.cpp Metal 66.61 tokens/s. The dense Metal path loses. |

The 35B replay tests used fixed token IDs. The [standalone generation check](docs/text.md) supplies only the original prompt. Repeated conversations and the fastest llama.cpp placement remain open. [Benchmark protocol](docs/benchmarks.md) · [Roadmap](SPEC.md) · [Prior work and Qnow](docs/prior-art.md)

## Inspect and verify

```sh
python3 -m unittest discover -s tests -v
python3 -m bench.host
build/spillway-inspect .local/models/Qwen3.5-35B-A3B-Q4_K_M.gguf
```

The inspector prints architecture, tensor count and payload bytes, then one row per tensor with its type, dimensions, offset and length. The [loader](docs/loader.md) matched 1,710 tensor entries across three files. The [dense control](docs/cpu.md) matched all 77 logit rows and 48 generated IDs across six short CPU and Metal regression cases.
