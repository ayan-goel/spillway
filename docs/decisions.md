# Decision log

## 2026-12-28 · A matched GGUF comparison

Use Gemma 4 12B as the resident control and Qwen3.5-35B-A3B as the first streaming target. The 22.02 GB Qwen GGUF exceeds physical memory and exposes sparse routing without Qwen4's additional PLE tables. The same file works as a single source of weights for both engines. This choice rules out a direct reproduction of Qnow's MLX throughput.

## 2026-12-28 · Test reuse before prediction

Start with exact demand reads. A cache can avoid an SSD read entirely. A correct prefetch can merely move that read earlier, and a bad one can evict useful weights. Qnow's reported regression makes the no-prefetch control essential. Use separate training and evaluation prompts for learned policies.

## 2026-12-28 · Keep the original file layout first

Direct GGUF ranges avoid another model-sized copy and preserve the reference bytes. The cost is multiple reads per expert. Consider repacking only after measuring the penalty, verifying byte parity and checking free disk.

## 2026-12-28 · Protect the host

Use CPU-mapped experts for the first oversized reference run. The 22 GB file exceeds Metal's reported recommended working set of roughly 14,302 MB. Compare additional placements only within headroom. Keep at least 40 GiB free for macOS, swap and other projects. Never lock the whole checkpoint into memory.

## 2026-12-28 · Optimize for llama.cpp first

Select optimizations by their effect on the matched Qwen3.5 benchmark. Keep Qwen4 support and the Qnow comparison as a second phase. This avoids introducing extra checkpoint formats, PLE lookups and draft verification before isolating the cost of streaming routed experts.

## 2026-12-28 · Avoid a second CPU representation for the first Qwen run

In b13791, [CPU placement](https://github.com/ggml-org/llama.cpp/blob/b13791/src/llama-model-loader.cpp#L1398-L1410) can still select extra buffer types. The [repack backend](https://github.com/ggml-org/llama.cpp/blob/b13791/ggml/src/ggml-cpu/repack.cpp) supports routed matrix products and some ARM Q4_K shapes. The exact selection depends on the build and tensors. Use `--repack 0` on Qwen to avoid materializing large rearranged weights while profiling an oversized model. This could cost CPU throughput. Retain the default on Gemma and compare safe placement alternatives before claiming a win.
