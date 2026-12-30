#!/bin/sh
set -eu
# Isolate each serial warmup control so the frozen pair binaries still reproduce
# the CPU study and the standard builds retain upstream startup behavior.
layers=${1:-1}
case "$layers" in
    1|4|12|24|41) ;;
    *) echo "Expected 1, 4, 12, 24 or 41 GPU layers" >&2; exit 2 ;;
esac
dir=build/context
mkdir -p "$dir"
clang++ -std=c++20 -O3 -Wall -Wextra -fobjc-arc -c bench/serial_metal.mm -o "$dir/serial_metal.o"
for driver in pair turn; do
    source_file=bench/paired.cpp
    context=128
    if [ "$driver" = turn ]; then
        source_file=bench/turns.cpp
        context=2048
    fi
    clang++ -std=c++20 -O3 -DREFERENCE -DREFERENCE_THREADS=8 -DMETAL_LAYERS="$layers" \
        -DSERIAL_METAL -DCONTEXT_STEPS="$context" -Isrc -I.local/include "$source_file" \
        "$dir/serial_metal.o" -L.local/llama -lllama -lggml-base -lggml-metal \
        -framework Foundation -framework Metal -Wl,-rpath,"$PWD/.local/llama" \
        -o "$dir/$driver-ref-$layers"
done
