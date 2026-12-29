# Spillway specification

## Objective

The primary goal is to beat llama.cpp on the same model file and Mac. Run text-only, batch-one inference for Qwen3.5-35B-A3B Q4_K_M from local storage on an 18 GiB M3 Pro. Use C++ for model execution and scheduling, Objective-C++ for the Metal bridge and Metal for kernels. llama.cpp is the independent reference. Keep the engine usable offline after weights are downloaded.

## Roadmap

Advance after checking each slice. Record the commands, observations and limitations in [docs](docs/progress.md).

1. **Measure the reference.** Use Qwen3-1.7B Q8_0 as a resident control after the Gemma 4 12B pressure stop. Measure the Qwen3.5-35B target next. Retest Gemma when headroom allows. Record configurations that cannot run safely as such. Keep synthetic throughput separate from real prompts.
2. **Build a CPU reference.** Read GGUF metadata and tensor ranges with bounds checks. Test malformed files, quantized block decoding and matrix products before a complete small-model forward pass. Check fixed input IDs, per-step logits and greedy output against llama.cpp. Use a small dense model to isolate loader and math bugs.
3. **Move math to Metal.** Start with matrix-vector products. Compare each kernel to CPU, then compare complete sequences. Synchronize the GPU at timing boundaries. Measure the crossover for small operations.
4. **Run the target.** Validate the hybrid recurrent and attention blocks, shared expert and router against captured reference outputs. Trace real routing. Compare demand reads, bounded caching and then causal prediction at equal memory. Reject policies that require future routes or lose end-to-end throughput.
5. **Secondary target, Qwen4-35B-A3B.** After the Qwen3.5 comparison, add the Qwen4 architecture and compare with Qnow on this Mac. Match checkpoint, quantization, memory budget, prompts, output length and speculative settings. Report any unmatched conditions. Do not divert work from the llama.cpp comparison to chase a published number.

## Acceptance

Publish the actual speed ratio with its run-to-run spread against the fastest stable tested llama.cpp configuration. A speedup needs repeatable gains on held-out prompts and correct greedy outputs. Investigate token mismatches with per-layer numerical checks before reporting speed. Report regressions too. No accuracy-changing pruning, swap-dependent success, silent context reduction or comparison against a failed process.

A general chat UI, server, training and speculative decoding are outside the initial experiment. Revisit speculation only as a separately scored mode.
