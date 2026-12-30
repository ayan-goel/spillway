#!/bin/sh
set -eu
# Build only the competing drivers. Rebuilding Spillway here would mix
# different native implementations within the frozen replication study.
case "${1:-}" in
    --serial)
        sh bench/build_head.sh 4
        sh bench/build_head.sh 12
        exit 0 ;;
    "") ;;
    *) echo "Usage: sh bench/build_partial.sh [--serial]" >&2; exit 2 ;;
esac
mkdir -p build/context
for layers in 4 12; do
    clang++ -std=c++20 -O3 -DREFERENCE -DREFERENCE_THREADS=8 -DMETAL_LAYERS="$layers" \
        -Isrc -I.local/include bench/paired.cpp -L.local/llama -lllama -lggml-base \
        -Wl,-rpath,"$PWD/.local/llama" -o "build/context/pair-ref-$layers"
done
