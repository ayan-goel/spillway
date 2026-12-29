#!/bin/sh
set -eu
# Separate output paths keep the original short-trial binaries stable.
dir=build/context
cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release
cmake --build "$dir" --target spillway-metal spillway-text spillway-moe spillway-run -j 1
clang++ -std=c++20 -O3 -Isrc bench/turn_ids.cpp "$dir/libspillway-text.a" "$dir/libspillway.a" \
    -framework Foundation -o "$dir/turn-ids"
clang++ -std=c++20 -O3 -Isrc -DCONTEXT_STEPS=2048 -DHYBRID bench/turns.cpp \
    "$dir/libspillway-metal.a" "$dir/libspillway.a" -framework Accelerate \
    -framework Foundation -framework Metal -o "$dir/turn-native"
for layers in 0 4 12; do
    option=
    if [ "$layers" -gt 0 ]; then option="-DMETAL_LAYERS=$layers"; fi
    clang++ -std=c++20 -O3 -Isrc -I.local/include -DREFERENCE -DREFERENCE_THREADS=8 \
        -DCONTEXT_STEPS=2048 $option bench/turns.cpp -L.local/llama -lllama -lggml-base \
        -Wl,-rpath,"$PWD/.local/llama" -o "$dir/turn-ref-$layers"
done
