# Spillway

Can an 18 GiB MacBook Pro generate text faster than llama.cpp from a 22 GB model? Spillway is an experimental C++ and Metal inference engine built to answer that question.

[Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) routes each token to just 8 of 256 experts per layer. The bet is that enough of those choices repeat to keep the busiest weights in unified memory and fetch the rest from SSD while the GPU works. A wrong prediction costs bandwidth. It must never change which experts run.

**First 35B CPU results** · [Matched short replays](docs/moe.md#matched-short-replays) measured 5.94–6.50 tokens/s for Spillway versus 3.85–4.60 for six-thread llama.cpp on the same synthetic inputs, with launch order reversed. The advantage varied from 1.29× to 1.69×. On single short code, prose and math replays the measured ratios were 2.16×, 1.96× and 1.96×, all with Spillway first. Pressure interrupted other attempts. The 35B Metal comparison remains open. [Progress log](docs/progress.md) · [Benchmark protocol](docs/benchmarks.md)

The [standalone CPU decoder](docs/cpu.md) and [Metal projection path](docs/metal.md) generate Qwen3-1.7B token IDs. Both matched all 77 logit rows and 48 generated tokens in six short tests against llama.cpp. The [35B CPU decoder](docs/moe.md) streams exact experts and matched all 64 next-token predictions and 2,560 ordered expert groups on a synthetic replay.

[Early SSD reads](docs/routing.md#first-completed-prefetch-pairs) improved two short replays by 10–12% at a fixed 696 MiB expert budget. Use `--prefetch` to try this optional mode. The CPU comparisons above used demand reads only.

## Run the 35B model

After building, use the [pinned Q4_K_M checkpoint](docs/benchmarks.md#pinned-inputs) on Apple silicon. The [text interface](docs/text.md) accepts one user turn, or a raw prompt with `--raw`. The default is 384 expert slots (696 MiB of payload) and up to 32 generated tokens, with 128 model steps total. The standalone executable does not monitor system pressure. Run on AC with memory headroom.

```sh
build/spillway-run .local/models/Qwen3.5-35B-A3B-Q4_K_M.gguf --tokens 12 "What is the capital of France?"
```

## Inspect a model

Build the standalone reader with CMake 3.20 or newer and a C++20 compiler. The test fixtures need Python. The reader itself has no llama.cpp dependency.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
build/spillway-inspect .local/models/Qwen3.5-35B-A3B-Q4_K_M.gguf
```

The first line shows architecture, tensor count and payload bytes. Each following row gives a tensor name, type ID, dimensions, absolute offset and byte count. See the [loader notes](docs/loader.md) for supported layouts.

## Run the checks

From the repository root on macOS with Python 3.10 or later, run the tests and inspect the current workload. Neither command loads a model.

```sh
python3 -m unittest discover -s tests -v
python3 -m bench.host
```

For the timed runs, [download and verify the pinned files](docs/benchmarks.md) and start with `python3 -m bench.reference small`.

## What counts as a win

Compare sustained, single-user decode in tokens per second on the same M3 Pro with the same GGUF, input tokens and generation settings. Report prompt speed, startup, memory pressure, swap and SSD reads alongside it. A faster run with changed routing, a different quantization or a shorter context does not qualify.

| Milestone | Evidence |
| --- | --- |
| llama.cpp reference | Qwen3 1.7B and Qwen3.5 35B with raw timing samples, plus Gemma 4 12B when memory permits |
| C++ reference | A small real GGUF decoded on CPU, checked against llama.cpp |
| Metal backend | Matching logits and tokens with synchronized timings |
| SSD streaming | Demand reads, bounded caching and prediction compared separately |

Beating llama.cpp on Qwen3.5 is the primary goal. Qwen4-35B-A3B support and a same-Mac comparison with Qnow come afterward.

## Start here

- [Specification and roadmap](SPEC.md) defines the order and exit criteria.
- [Design](docs/design.md) follows one token from routing to GPU completion.
- [Prior work](docs/prior-art.md) examines Qnow's 14.11 tokens/s claim and what transfers.
- [Decisions](docs/decisions.md) records the tradeoffs behind each choice.
- [Benchmarks](docs/benchmarks.md) pins the binaries, weights and commands.

Weights and third-party binaries stay local. The first development machine is a 12-core Apple M3 Pro with 18 GiB of unified memory.
