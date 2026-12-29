#!/bin/sh
set -eu
clang++ -std=c++20 -O3 -Isrc bench/paired.cpp build/libspillway.a \
    -framework Accelerate -o build/pair-native
clang++ -std=c++20 -O3 -DREFERENCE -DREFERENCE_THREADS=6 -I.local/include bench/paired.cpp -L.local/llama \
    -lllama -Wl,-rpath,"$PWD/.local/llama" -o build/pair-reference
clang++ -std=c++20 -O3 -DHYBRID -Isrc bench/paired.cpp build/libspillway-metal.a build/libspillway.a \
    -framework Accelerate -framework Foundation -framework Metal -o build/pair-hybrid
clang++ -std=c++20 -O3 -DREFERENCE -DREFERENCE_THREADS=8 -I.local/include bench/paired.cpp -L.local/llama \
    -lllama -Wl,-rpath,"$PWD/.local/llama" -o build/pair-reference8
