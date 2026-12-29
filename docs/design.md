# Design proposal

The [model configuration](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/2508b2437e382c605eb0fc52b83f5545960f6b4a/config.json) has 40 layers. Each group of four uses three Gated DeltaNet blocks and one full attention block. Every layer has a shared expert and a router choosing eight of 256 routed experts. The [reference implementation](https://github.com/ggml-org/llama.cpp/blob/b13791/src/models/qwen35moe.cpp) defines the tensor conventions.

## One decode step

1. Keep recurrent state, attention KV, router and frequently used weights resident. Count these bytes, GPU scratch and staging buffers before allocating expert slots. Unified memory is one pool.
2. Index the original GGUF by layer, expert and projection. Preserve the quantized blocks. Start with positional reads into shared buffers. Validate each offset, byte count and alignment against the actual file.
3. Once the router selects the exact experts, retain hits and issue demand reads for misses. A slot moves from free to loading to ready to in-flight. Publish only complete reads. A GPU completion fence releases the last reader before reuse. Fail on truncated data.
4. Run the selected projections and combine them using the router weights. Preserve reduction order. The next block consumes the result.
5. Compare this with a bounded queue that predicts the next layer's requests from past routes. Prioritize current misses. Cancel stale queued work and never evict a live slot. Record late, unused and timely reads separately.

## When streaming loses

The [checkpoint inventory](benchmarks.md#qwen-checkpoint-inventory) gives **580 MiB of selected routed weights per token** before any reuse. Treating all matrices as exactly four bits would undercount that by 100 MiB. Even with perfect reuse of all other weights, the SSD traffic depends on which expert bytes the cache can serve.

| Assumed byte hit rate | Useful miss bytes per token | Useful reads at 14 tokens/s |
| ---: | ---: | ---: |
| 0% | 580 MiB | 8,120 MiB/s |
| 50% | 290 MiB | 4,060 MiB/s |
| 80% | 116 MiB | 1,624 MiB/s |
| 90% | 58 MiB | 812 MiB/s |

These are scenarios for a single-token path, not measured hit rates or SSD speeds. Given measured effective bandwidth B in MiB/s and llama.cpp speed R in tokens/s, a necessary condition to beat it is a hit fraction above 1 − B/(580 × R) when that bound is positive. Exposed latency, compute time, speculative waste and other reads can raise the required hit rate. If macOS also supplies cached pages, include those hits when reasoning about physical traffic.

Replay held-out routes with the same byte budget for LRU, frequency-based placement and an offline future-aware bound. Measure storage at the observed request sizes and queue depth. If even an optimistic bound loses to llama.cpp, stop tuning prediction and reassess. If prediction saves stalls but adds more GPU idle time or I/O contention than it saves, keep demand reads.
