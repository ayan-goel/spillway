#!/bin/sh
set -eu
# Match the 128-position replay driver. The long-context diagnostic uses
# a different context allocation and must remain a separate executable.
dir=build/context
mkdir -p "$dir"
clang++ -std=c++20 -O3 -Wall -Wextra -fobjc-arc -c bench/serial_metal.mm -o "$dir/score-warm.o"
for layers in 0 24; do
    set --
    if [ "$layers" -gt 0 ]; then
        set -- -DSERIAL_METAL -DMETAL_LAYERS="$layers" "$dir/score-warm.o" \
            -lggml-metal -framework Foundation -framework Metal
    fi
    clang++ -std=c++20 -O3 -Wall -Wextra -DREFERENCE -DREFERENCE_THREADS=8 \
        -Isrc -I.local/include bench/prefix.cpp -L.local/llama -lllama -lggml-base "$@" \
        -Wl,-rpath,"$PWD/.local/llama" -o "$dir/score-ref-$layers"
done
