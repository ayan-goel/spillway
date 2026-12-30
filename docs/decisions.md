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

## 2026-12-28 · Record background CPU before interpreting throughput

The initial 150% aggregate limit could block on one active macOS media analysis process plus ordinary services. No model timings had been collected. For the first reference runs, flag 300% aggregate CPU on this 12-core machine and log every sample, counting 100% per core. That leaves nominal capacity for six inference threads and dispatch, without guaranteeing memory bandwidth or performance-core availability. Builds and busy collectors still block independently. Compare paired runs at similar load and repeat in quieter conditions before making a speed claim.

## 2026-12-28 · Separate the control from the memory stress test

Gemma 4 12B hit warning pressure before it returned any samples. Use the 1.83 GB Qwen3-1.7B Q8_0 as the resident control and first dense CPU target. Its simpler quantization makes it easier to test matrix math against llama.cpp. This does not measure 12B performance. Keep Gemma for a later attempt and retain the exact same Qwen3.5-35B target and memory protections.

## 2026-12-28 · Distinguish isolated CPU spikes from sustained load

After the first Qwen3 control stopped on one 303.1% sample, keep the 300% launch cutoff but require two consecutive high readings about two seconds apart to interrupt for unrelated CPU load. At 600%, half the 12-core capacity is occupied, so stop immediately. The workload flag now represents protected processes separately from the CPU total. All call, power, memory, disk and protected-workload checks remain immediate. Keep the CPU readings with every result for review.

## 2026-12-28 · Separate 35B decode after the first pressure stop

The combined reference run failed before its first result. Use the upstream zero-prompt option to measure only decode while keeping 64 tokens and three repetitions. The [benchmark source](https://github.com/ggml-org/llama.cpp/blob/b13791/tools/llama-bench/llama-bench.cpp) skips a zero-length prompt. This may reduce the number of simultaneous expert reads. It cannot fix pressure caused by mapping or initial residency. Keep the host limits and require explicit decode-only mode so truncated output cannot score.

## 2026-12-28 · Check whether CPU-only placement can finish

The mixed backend reached generation and then hit warning pressure even with batch one. CPU-only execution removes GPU residency and offload as variables. The mapped file still exceeds physical memory. A failed Metal run cannot be scored as zero tokens/s, and a CPU-only speedup cannot establish a win against the fastest llama.cpp configuration.

## 2026-12-28 · Preserve completed CPU timing rows

llama-bench buffers the three repetitions until the last one finishes. After a third-repetition pressure stop, use separate CPU processes to capture individual samples without relaxing the memory checks. Changing process lifetime changes locality. Keep this comparison separate and avoid interpreting it as steady state.

## 2026-12-28 · Own the GGUF index

Use a standalone C++ parser and read-only mapping for the dense control and metadata inspection. This makes the address ranges available for future positional expert reads without linking the reference runtime. Validate against the pinned llama.cpp API instead of maintaining a second set of expected offsets.

## 2026-12-28 · Quantize the dense control input once per matrix

Use Q8_0 activation blocks and integer dot products alongside Q8_0 weights. This keeps the 1.7B model in its original storage representation and follows the CPU reference quantization convention. Small numerical differences from lane reduction order remain possible. Check full logits before claiming parity.

## 2026-12-28 · Separate tokenization from CPU inference

Keep the initial engine interface at token IDs so tokenizer differences cannot mask numerical regressions. Use the pinned library only in an independent test program. Compare both fixed-path logits and free-running IDs. Keep a plain C++ fallback for CPU dot products, with ARM SIMD on the M3 Pro for the same reduction order as the reference.

## 2026-12-28 · Match Q8 arithmetic before reducing dispatch overhead

Use eight Metal lanes per output row to mirror the two groups of four ARM accumulators. Share packed activations and page-aligned weights through unified memory. Compile the embedded kernel with safe math at runtime. The first version waits after each projection to make staging ownership unambiguous. It exposes the cost of per-matrix synchronization before any batching work.

## 2026-12-28 · Do not extrapolate from the dense path

The initial Metal path was slower than the single-threaded CPU implementation. Keep it as the numerical reference for future GPU kernels. Measure the 35B expert access stream and effective SSD throughput before choosing whether to invest in a different kernel layout or prediction. A 4.43 tokens/s reference permits approximately 226 ms per step including compute, reads and synchronization.

## 2026-12-28 · Test demand I/O before training a predictor

On the three 64-position traces a 6 GiB LRU is already near the offline eviction bound. Prefer testing the exact direct-read path to spending time training eviction. Keep prefetch off until measuring exposed latency. The prompt-specific traces differ from the random IDs used for tg64, so their hit rates cannot predict the benchmark score.

## 2026-12-28 · Concurrent reads within a layer

Use independent positional reads after exact routing, joined before consuming the layer. This was faster than serial reads on every recorded prompt. A prediction policy could save at most the exposed read time on this path and might waste bandwidth. Establish end-to-end decode with a real cache before enabling speculative reads.

## 2026-12-28 · Preserve packed expert weights

The 35B checkpoint mixes Q4_K gate/up projections, Q5_K down projections and a Q6_K vocabulary head. Compute directly from the packed layouts using ARM integer dot products and per-group scales. Retain Q8_K activation packing and the reference accumulation order so numerical errors can be isolated per layer. The test compares with [ggml quantization](https://github.com/ggml-org/llama.cpp/blob/b13791/ggml/src/ggml-quants.c) and its ARM dot kernels.

## 2026-12-28 · Cache ownership

A single serial decoder requests eight distinct experts per layer. A synchronous join makes all slots valid together, and the views expire on the next group. A failed fill invalidates the cache. This avoids serving bytes left by an evicted expert. The 6 GiB upper bound applies to expert payload only. Begin with a smaller allocation while sharing the Mac.

## 2026-12-28 · Verify route order before timing the 35B decoder

The first step predicted the expected token, but two selected experts exchanged order in layer 36. Comparing intermediate values showed the first difference in the layer-zero selected-probability sum. The reference uses Accelerate. Summing the same eight floats sequentially changed the result by about 1.5e-8. Use the same reduction and accumulate the attention dot product's FP32 partials in double precision. Keep the exact route-order check.

## 2026-12-28 · Enforce benchmark shutdown and verify exit

A prose reference run stopped on two high CPU readings. Its final loader line was the last tensor descriptor before the mapped-buffer phase. At 22:26:14.874 Pacific, macOS recorded exit handling in the same millisecond as the guard decision. The OS recorded process exit at 22:26:21.020. The old runner raised a timeout after five seconds, masking the workload stop and losing exit confirmation.

The pinned [CPU loader](https://github.com/ggml-org/llama.cpp/blob/b13791/src/llama-model.cpp#L2062-L2071) requests prefetch of the [mapped file](https://github.com/ggml-org/llama.cpp/blob/b13791/src/llama-mmap.cpp#L741-L745). A standalone probe opened the same 22 GB file read-only, mapped it and called POSIX_MADV_WILLNEED. A stop two seconds into loading reproduced the delay without any inference. The probe had entered the advisory call and never reached its return marker. Its exit was still pending five seconds after forced termination and was subsequently confirmed. The historical run did not capture a kernel stack, so the prefetch attribution rests on the matched loader phase and isolated reproduction.

Keep the five-second SIGTERM grace period. If the owned child remains alive, send SIGKILL and allow up to 30 seconds for the OS to finish teardown. Reap the child before propagating the original guard reason. A second timeout raises a distinct unverified-exit error that stops a series. This change grants no additional benchmark runtime. The workload, pressure, power, call and disk checks are unchanged.

## 2026-12-28 · Evaluate speculative reads separately from eviction

The 768-slot cache is smaller than the 6 GiB offline replay. Instead of learning an eviction policy, try evaluating the existing router before attention completes. On code, four candidate ranks kept 91% precision and covered 40% of demand misses. Hold speculative bytes apart from live LRU slots so a wrong guess cannot cause an extra eviction. Only retain this optimization if it improves end-to-end timing.

## 2026-12-28 · Reserve four slots for speculative I/O

Deduct four payload slots from the fixed total before constructing the resident LRU. Keep pending writes disjoint from both live slots and demand reads. Only a key selected by the actual router may exchange its staging pointer with a newly reserved slot. Join all workers on return, including destruction after an aborted layer.

## 2026-12-28 · Tokenize without a runtime llama.cpp dependency

Use the checkpoint's byte-pair merge ranks and a Foundation Unicode regex. Keep the short-prompt interface separate from token replay. This avoids loading the full vocabulary index during kernel measurements and keeps the runtime independent of the reference program.

## 2026-12-28 · Use one large GPU projection on 35B

The earlier dense trial paid for 197 synchronization points per step. Offloading only the vocabulary matrix requires one submission, has no dependencies on routed slots and limits the GPU mapping to about 398 MiB. Keep it opt-in until end-to-end measurements justify a default change.

## 2026-12-28 · Check a second CPU reference configuration

The original reference used the M3 Pro's six performance cores as the thread-count heuristic. Since native work can dispatch eight tasks at a time, test an eight-thread reference as well. The operating system still decides where those threads execute. Keep this comparison separate from the isolated Metal latency test and the same-size prefetch comparisons.

## 2026-12-29 · Retain multi-turn state across 2,048 positions

The 35B model has ten full attention layers with two 256-element KV heads each. Half-precision K and V use 20 KiB per position, or 40 MiB at 2,048 positions. DeltaNet memory is constant in context length. Use a separate build for context work to leave the replication binaries unchanged. Keep the original prompt, all generated IDs and the turn boundary in sequence order. Reject a request that exceeds remaining capacity before consuming any input.

## 2026-12-29 · Separate long generation from short replays

Freeze new two-turn workloads before performance tuning. Use common token IDs and identical greedy stopping rules while generating independently. Keep the reference expert matrices file-backed and start with the output and three repeating layers offloaded because maximum offload previously hit warning pressure. Require actual Metal allocation evidence. Never infer GPU use merely from the library being linked.

## 2026-12-29 · Skip output scores for known history

The 35B output matrix alone spans 417,177,600 bytes. The earlier isolated test measured median projection times of 10.30 ms on CPU and 7.90 ms on Metal. Previously the chat path evaluated that matrix for each user ID, then discarded every row except the last. Advance all 40 layers for the known history but request scores only when selecting a token. Apply the same no-logits request to the llama.cpp conversation driver. Fixed replay benchmarks still request scores at every measured position.

## 2026-12-29 · Treat small-cache traversal as a distinct problem

Below 313 slots the 40-layer scan has no possible cross-token LRU hits. Remember use counts even for evicted experts, decay stale counts and break ties by age. Test this policy on the small budget where the model predicts an advantage. Do not replace the 384-slot default on evidence from a different working set.

## 2026-12-29 · Read router weights in place

Each of the 40 router matrices in the pinned GGUF has 256 rows of 2,048 float32 values. Reading a fresh copy on every pass moved 80 MiB per token, doubled to 160 MiB with prediction enabled. Read 16 bytes at a time directly from the immutable mapping, sharing the same pairwise accumulation as the original float path. Fixed-size copies avoid relying on an aligned float pointer. This removes temporary copies while leaving the router's weight traffic and the larger expert SSD reads in place.

## 2026-12-29 · Measure physical use while allowing large mappings

Spillway and llama.cpp both rely on file-backed weights. Rejecting a large virtual range would disqualify both before they touched most of the file. Use the same live resident, footprint and system checks for both. Keep the macOS warning-pressure stop independent of the byte limits because the host can become constrained well below the benchmark budget. Freeze new memory-instrumented series separately from the earlier runs.

## 2026-12-29 · Label warning pressure and stop at critical

A macOS warning can occur far below the byte limit. For new trials, allow levels 1 and 2 under the same rules for both engines. Preserve pressure peaks and transient swap growth in every memory record. Read pressure, swap and power directly during memory sampling to catch short excursions between the slower process-list checks. Stop on critical or unknown pressure, swap growth of 256 MiB, loss of AC or the existing memory and workload limits. Keep earlier results distinct.

## 2026-12-29 · Match the eight-thread attention reduction

Use a single online softmax through 256 live KV rows. Above that, divide the padded length by eight to choose chunk boundaries, accumulate only live values and merge unnormalized partial sums in order after rescaling to the shared maximum. This preserves the eight-thread b13791 CPU grouping without requiring extra worker threads. Other thread counts and attention implementations can round differently. Keep the linear attention path and the Metal projection unchanged. See the [split investigation and matched replay](long.md#locating-the-first-score-difference).

## 2026-12-30 · Try starting each expert independently

A layer previously waited for all reads before starting any expert. Give each speculative slot a separate completion group and let a worker consume an individual slot after its read finishes. Reserve all slots and resolve swaps before dispatch. Keep each output separate until every read and callback succeeds, then reduce in router order. The maximum savings from hiding all routed math in the measured code trace is about 11 ms per step before dispatch costs. This needs a measured comparison because the last reader still has to compute its own result.

## 2026-12-30 · Separate expert capacity from private allocations

The first expansion target is 3,157 slots, or 6,000,017,408 bytes of expert payload including four prediction buffers. The code trace predicts 2,699 suffix misses at this size, down from 9,330 at 384 slots. The Mac already used about 13 GB in wired, anonymous and compressed pages at preflight. A 6 GB private allocation would exceed the 15.5 GB stop unless macOS first freed substantial memory.

Test two approaches separately. Scale private slots within actual headroom, then try read-only mappings of the original expert projections. A window maps a page-aligned range, exposes only validated tensor bytes and unmaps the previous range before reuse. A projection-specific read hint requests the pages without locking them. Clean pages can be reclaimed, so a slot hit can still incur storage latency. Measure end-to-end behavior before drawing conclusions from logical reuse.

## 2026-12-30 · Include the shared projection in overlap mode

Run the read-only shared branch beside the routed expert group when `--overlap` is enabled. Both branches join before the output is reduced, including on errors. Keeping separate vectors and applying the shared contribution last preserves the original floating-point addition order. The [four matched profiles](tuning.md#overlap-the-shared-expert-with-demand-reads) showed shorter combined expert time in both launch orders for both prompts. Keep the existing sequential schedule available for comparison.

## 2026-12-30 · Reduce integer groups once per block

Keep two NEON integer accumulators through all eight Q4_K or Q5_K groups. Even the largest Q5_K block fits in signed 32 bits. Sum the lanes before applying floating-point scales in the original order. The [interleaved comparison](tuning.md#same-process-kernel-comparison) favored this change in both orders. Keep four prefetch candidates because widening the search increased unused reads with little change to decoder time.
