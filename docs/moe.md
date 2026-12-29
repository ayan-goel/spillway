# Qwen3.5-35B-A3B decoder

The native CPU path accepts text token IDs for the pinned Q4_K_M checkpoint on Apple silicon. It implements all 40 main layers. It does not link llama.cpp or use its saved routes during inference. The [test harness](../bench/check_moe.py) alone reads those routes to compare the output after execution.

## Data path

1. Read one Q8_0 embedding and apply the learned RMS norm.
2. For three layers in each group of four, run the four-tap causal convolution, Gated DeltaNet update and gated head normalization. Thirty recurrent states use 60 MiB of FP32 matrix storage plus convolution history.
3. Every fourth layer uses grouped full attention with two KV heads, partial rotary encoding on the first 64 dimensions per head and a separate sigmoid gate. The text path uses the same position on all three rotary axes.
4. After the residual and post-attention normalization, compute router logits and select the exact top eight. Fetch missing gate, up and down projections concurrently into LRU slots. Run the eight experts in parallel, combine in router order and add the sigmoid-gated shared expert.
5. Project the final normalized hidden vector through the Q6_K vocabulary matrix. The command reports the top choice, the ordered routes, miss count and elapsed model-step nanoseconds.

The original file is mapped read-only. Routed projections use [positional reads](routing.md#positional-reads) from a separate descriptor. Other tensors remain file backed. The explicit cache cap does not include model state, framework memory or OS file cache. The implementation uses Accelerate for the top-eight probability sum and ARM SIMD for quantized arithmetic. The 35B path currently uses no Metal kernels.

## Check an input path

```sh
python3 -m bench.check_moe synthetic 8 256
```

The last two arguments specify positions and expert slots. Each slot costs 1,856 KiB. A 256-slot smoke test has fewer slots than the 320 distinct expert requests per step. Use a larger cache to test reuse. The harness compares all eight experts in order at each layer. It also checks predicted token IDs when the trace contains them. A token replay checks the model with fixed inputs, not free-running generation or long-context performance.

Sources include the [model configuration](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/2508b2437e382c605eb0fc52b83f5545960f6b4a/config.json), [llama.cpp reference graph](https://github.com/ggml-org/llama.cpp/blob/b13791/src/models/qwen35moe.cpp) and [ggml CPU operators](https://github.com/ggml-org/llama.cpp/blob/b13791/ggml/src/ggml-cpu/ops.cpp).
