#!/bin/sh
set -eu
clang++ -std=c++20 -O3 -Isrc bench/paired.cpp build/libspillway.a \
    -framework Accelerate -o build/pair-native
clang++ -std=c++20 -O3 -DREFERENCE -I.local/include bench/paired.cpp -L.local/llama \
    -lllama -Wl,-rpath,"$PWD/.local/llama" -o build/pair-reference
