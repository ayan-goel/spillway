# GGUF directory reader

The C++20 reader accepts little-endian [GGUF v3](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) on a 64-bit POSIX host. It opens a regular file read-only and maps it privately. Keep the backing file immutable until the model and its tensor views are gone. A mapping reserves address space. It does not guarantee residency.

`ModelFile` owns the mapping and retains the architecture, unsigned 32-bit and floating-point metadata, names, shapes, GGML types and absolute byte ranges. It skips token arrays without making a second vocabulary copy. It accepts F32, Q8_0, Q4_K, Q5_K and Q6_K tensor layouts. Reading a directory does not imply math support for every type.

The parser rejects duplicate keys and tensor names, unknown block layouts, invalid ranks, empty dimensions, incomplete blocks, offset overflow, unaligned or overlapping ranges, truncation and nested arrays. The 65,536-entry limits on each directory bound descriptor allocations. The scope is the pinned checkpoints.

## Verification

Build and run CTest as in the README. The tiny binary fixtures include a valid 64-byte aligned GGUF and malformed inputs. With the pinned llama.cpp library and weights available, run `python3 -m bench.check_index` from the repository root. It compares every name, padded shape, type, absolute offset and size against the independent llama.cpp metadata API. No weights are copied into the test report.
