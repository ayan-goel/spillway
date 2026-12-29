# Design proposal

The [model configuration](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/2508b2437e382c605eb0fc52b83f5545960f6b4a/config.json) has 40 layers. Each group of four uses three Gated DeltaNet blocks and one full attention block. Every layer has a shared expert and a router choosing eight of 256 routed experts. The [reference implementation](https://github.com/ggml-org/llama.cpp/blob/b13791/src/models/qwen35moe.cpp) defines the tensor conventions.

## One decode step

1. Keep recurrent state, attention KV, router and frequently used weights resident. Count these bytes, GPU scratch and staging buffers before allocating expert slots. Unified memory is one pool.
2. Index the original GGUF by layer, expert and projection. Preserve the quantized blocks. Start with positional reads into shared buffers. Validate each offset, byte count and alignment against the actual file.
3. Once the router selects the exact experts, retain hits and issue demand reads for misses. A slot moves from free to loading to ready to in-flight. Publish only complete reads. A GPU completion fence releases the last reader before reuse. Fail on truncated data.
4. Run the selected projections and combine them using the router weights. Preserve reduction order. The next block consumes the result.
5. Compare this with a bounded queue that predicts the next layer's requests from past routes. Prioritize current misses. Cancel stale queued work and never evict a live slot. Record late, unused and timely reads separately.

## When streaming loses

A routed expert has three 2,048 × 512 matrices. At exactly four bits per weight that is 1.5 MiB before scales, padding and higher-precision tensors. A token requests 320 experts, or **480 MiB** at that nominal size. Inspect the GGUF for actual byte counts before sizing a cache.

For example, at 80% byte hits, that estimate leaves 96 MiB per token. Sustaining 14 tokens/s would consume 1,344 MiB/s of useful SSD traffic even with perfect overlap. This excludes speculative waste and all other reads. The actual ceiling is measured effective bandwidth divided by bytes read per token, with exposed dependencies reducing it further.

Replay held-out routes with the same byte budget for LRU, frequency-based placement and an offline future-aware bound. Measure storage at the observed request sizes and queue depth. If even an optimistic bound loses to llama.cpp, stop tuning prediction and reassess. If prediction saves stalls but adds more GPU idle time or I/O contention than it saves, keep demand reads.
