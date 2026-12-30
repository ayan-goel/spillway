#!/bin/sh
set -eu
dir=build/context
clang++ -std=c++20 -O3 -Wall -Wextra -Isrc -DCONTEXT_STEPS=2048 bench/prefix.cpp \
    "$dir/libspillway-metal.a" "$dir/libspillway.a" -framework Accelerate \
    -framework Foundation -framework Metal -o "$dir/prefix-native"
clang++ -std=c++20 -O3 -Wall -Wextra -Isrc -I.local/include -DREFERENCE -DREFERENCE_THREADS=8 \
    -DCONTEXT_STEPS=2048 bench/prefix.cpp -L.local/llama -lllama -lggml-base \
    -Wl,-rpath,"$PWD/.local/llama" -o "$dir/prefix-reference"
