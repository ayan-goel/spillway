# Prior work

Reviewed December 28, 2026. These are external reports. None of their numbers are local measurements.

| Source | What carries over | What still needs testing |
| --- | --- | --- |
| [LLM in a flash](https://arxiv.org/abs/2312.11514), Alizadeh et al. | Reuse recent weights and bundle reads to reduce flash traffic. | Its neuron sparsity and naive loading baseline differ from routed GGUF experts and llama.cpp. Measure useful bytes per read. |
| [Fast Inference of Mixture-of-Experts Language Models with Offloading](https://arxiv.org/abs/2312.17238), Eliseev and Mazur | Expert locality makes caching and speculative loading worth testing. | Mixtral on a discrete accelerator has a different transfer path from SSD to unified memory. |
| [Qnow](https://github.com/chengus/Qnow/tree/79da008bcd459e07fd045276a41f1247019a45dd) | Direct reads into Metal-backed slots, learned eviction, separate per-layer budgets and speculative verification already exist on Apple silicon. | The authors report 14.11 tokens/s on a 16 GB M1 Pro with Qwen4-35B-A3B MLX 4-bit, a 10 GiB budget, 2,012 generated tokens and three draft tokens per step. They report 83% acceptance and **prefetch off**. Enabling prefetch reduced speed to 12.15. |
| [llama.cpp b13791](https://github.com/ggml-org/llama.cpp/blob/b13791/include/llama.h) | Mapped files, CPU expert placement and lazy reads for architecture-marked tensors are already available. | Verify placement and residency from logs. Lazy mode alone says nothing about which tensors are marked. |

Qnow's reported 89% served rate and high draft acceptance depend on the workload. Draft verification can amortize one read across several tokens. A single-token path cannot count on that benefit. Qnow's own early LRU measurements used different settings, so the gap to 14.11 cannot be attributed to one change.

The experiment here is whether a simple trace-informed policy improves **end-to-end** throughput over the same GGUF in llama.cpp within a shared memory budget. Expert caching itself is established prior work.
