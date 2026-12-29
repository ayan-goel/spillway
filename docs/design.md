# Spillway design

The [model configuration](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/2508b2437e382c605eb0fc52b83f5545960f6b4a/config.json) has 40 layers. Each group of four uses three Gated DeltaNet blocks and one full attention block. Every layer has a shared expert and a router choosing eight of 256 routed experts. The [reference implementation](https://github.com/ggml-org/llama.cpp/blob/b13791/src/models/qwen35moe.cpp) defines the tensor conventions.

## One decode step

1. Read the current embedding and reuse recurrent state and attention history. The dense tensors are file-backed. The cache budget counts expert payloads separately from these mappings, decoder state and scratch.
2. With prediction enabled, apply the layer's router to a normalized estimate of the residual before attention. Start up to four reads for uncached candidates while the CPU computes attention.
3. Run the actual router on the updated state. For each of its eight choices, reuse an LRU slot, promote the matching speculative buffer, or schedule positional reads for gate, up and down weights. Join all reads before use. A failed fill invalidates the decoder.
4. Compute the eight selected projections on CPU. Combine in router order regardless of completion order, add the shared expert and advance to the next layer.
5. Apply the final normalization and project to vocabulary scores. The optional Metal path uses one GPU submission and waits for completion before greedy selection.

See the [35B implementation](moe.md), [routing measurements](routing.md) and [Metal experiments](metal.md).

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
