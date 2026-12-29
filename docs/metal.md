# Dense Metal projections

On macOS, the normal CMake build also produces `spillway-metal-decode`. The embedded Metal source compiles at runtime. This path requires an Apple GPU with unified memory and a current macOS SDK.

```sh
build/spillway-metal-decode .local/models/Qwen3-1.7B-Q8_0.gguf --generate 8 785 6722 315 9625 374
sh bench/verify_cpu.sh build/spillway-metal-decode
```

The verification command requires the [oracle headers and reference library](cpu.md#compare-with-llamacpp). On the M3 Pro it reproduced all 77 full logit rows bit for bit and all 48 generated IDs from the six CPU examples. This is a regression set, not a general proof of parity.

## Work split

The CPU reads embeddings, quantizes activations, runs attention, normalization, rotary embeddings and SwiGLU, and selects the next token. Metal runs Q, K, V, attention output, gate, up and down projections in every layer, plus the tied vocabulary projection. At 28 layers, that means 197 GPU dispatches and waits per token.

One page-aligned buffer aliases the original dense model. The C++ mapping must outlive the Metal object. The kernel reads stored Q8_0 weights directly, so there is no second copy of the 1.83 GB checkpoint. Reused input and output buffers are shared with the CPU. This dense path is inappropriate for the 22 GB model. The streaming backend must explicitly bound what it exposes to Metal.

Each group of eight SIMD lanes evaluates one row. Alternating blocks feed separate accumulators, and a fixed shuffle tree mirrors the ARM CPU reduction order. This favors numerical parity over throughput. Every wait is included in end-to-end measurements.

## Q6_K output kernel

The Qwen3.5 vocabulary head uses 248,320 rows of 2,048 weights. Sixteen lanes process the signed groups of one row, combine the integer products and only then apply the FP16 weight scale and FP32 activation scale. Q8_K input packing is shared with the CPU to eliminate a second quantizer. The shader performs one final ordered FP32 accumulation per 256 weights.

## 35B vocabulary measurement

The optional `--metal-head` switch in `spillway-run` shares only the page-aligned region around the 417,177,600-byte output matrix with Metal. The expert cache stays in CPU memory. With both this switch and `--prefetch`, the standalone executable reproduced all 12 free-running code tokens on the M3 Pro.

```sh
build/check-head .local/models/Qwen3.5-35B-A3B-Q4_K_M.gguf
python3 -m bench.check_text code --metal-head --prefetch
```

The projection test compares every vocabulary score on six deterministic input vectors. All 1,489,920 scores agreed exactly. After one warmup, median projection latency was 10.30 ms on eight CPU tasks versus 7.90 ms on Metal with a completion fence. [Timing samples](results/metal-head.json) are pairs in milliseconds, CPU first on every pass. Both paths include activation packing. These are isolated matrix timings. They do not measure full decoding or a speedup over llama.cpp.
