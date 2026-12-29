# Dense CPU reference

The standalone C++20 decoder accepts token IDs for the pinned Qwen3-1.7B Q8_0 checkpoint. It implements 28 layers with grouped-query attention, per-head Q/K normalization, split-half rotary embeddings, online softmax, SwiGLU and a tied output projection. The 128-position limit bounds the half-precision key/value cache to 14 MiB. This is a numerical reference. It does not parse raw prompts, stop on EOS, run the MoE architecture or serve requests.

## Example

After the [build](../README.md#inspect-a-model), the five IDs below represent `The capital of France is` without a chat template or beginning-of-sequence token.

```sh
build/spillway-decode .local/models/Qwen3-1.7B-Q8_0.gguf --generate 8 785 6722 315 9625 374
```

The generated IDs are `12095 13 576 6722 315 279 3639 4180`, one per line. They decode to “ Paris. The capital of the United States”. Without `--generate`, the executable predicts one next token for each supplied ID. With `--logits`, stdout contains a binary row of 151,936 little-endian FP32 scores per input ID.

## Compare with llama.cpp

Use the [pinned archive and checkpoint](benchmarks.md#pinned-inputs). Only the test oracle links against the external library. From the repository root with the release build present, fetch its matching C headers and run the fixed checks.

```sh
set -eu
mkdir -p .local/include
base=https://raw.githubusercontent.com/ggml-org/llama.cpp/fb89eb95f8936e56d5ca22241a37f5cb1075dadb
for file in include/llama.h ggml/include/ggml.h ggml/include/ggml-alloc.h \
    ggml/include/ggml-backend.h ggml/include/ggml-opt.h ggml/include/gguf.h ggml/include/ggml-cpu.h
do
    curl -fsSL "$base/$file" -o ".local/include/${file##*/}"
done
sh bench/verify_cpu.sh
```

The oracle uses two CPU threads, no GPU offload, no repacking, FP16 KV and batch one. It tokenizes the prompt, then feeds back its own greedy choices. The first check replays that exact path in Spillway and compares the complete logit row at every position. The second check supplies only the prompt IDs to Spillway, letting it generate eight tokens by itself.

| Prompt | Positions checked | Bitwise-identical logit rows | Greedy IDs matched |
| --- | ---: | ---: | ---: |
| The capital of France is | 12 | 12 | 8/8 |
| 2 + 2 = | 12 | 12 | 8/8 |
| def square(x): | 11 | 11 | 8/8 |
| The largest planet in our solar system is | 15 | 15 | 8/8 |
| How many minutes are in three hours? | 15 | 15 | 8/8 |
| SELECT name FROM users WHERE | 12 | 12 | 8/8 |

The last three prompts were first tested after the CPU implementation was committed. Measured on the M3 Pro with Apple Clang 21, Release mode, December 28, 2026. The regression check rejects nonfinite logits, cosine similarity below 0.999 at any position, a different argmax or a different generated continuation. Cosine compares the whole score distribution while the exact token checks catch small changes near a tie. Byte equality is an additional observation on this machine. These short examples do not establish general parity.

## Numerics

The [Qwen3 graph](https://github.com/ggml-org/llama.cpp/blob/b13791/src/models/qwen3.cpp) and [ARM quantization implementation](https://github.com/ggml-org/llama.cpp/blob/b13791/ggml/src/ggml-cpu/arch/arm/quants.c) define the comparison. The engine stores K and V as half precision, widens K for the dot product and leaves Q at full precision. Matching reduction order, rotary arithmetic and fused operations matters because a single rounding difference can change the next quantized block. The scalar SiLU approximation uses coefficients from the [ggml ARM routine](https://github.com/ggml-org/llama.cpp/blob/b13791/ggml/src/ggml-cpu/vec.h) under its [MIT license](../third_party/ggml-LICENSE.txt).
