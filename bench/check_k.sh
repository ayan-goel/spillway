#!/bin/sh
set -eu
clang++ -O3 -std=c++20 -Isrc -I.local/include bench/check_k.cpp build/libspillway.a \
    -L.local/llama -lggml-cpu -lggml-base -Wl,-rpath,"$PWD/.local/llama" -o build/check-k
build/check-k .local/models/Qwen3.5-35B-A3B-Q4_K_M.gguf
