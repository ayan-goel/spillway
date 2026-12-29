#!/bin/sh
set -eu

# Only the external oracle gets llama.cpp headers and libraries. Keep the
# engine and the independent comparison executable in separate link units.
clang++ -std=c++20 -O2 -I.local/include bench/oracle.cpp -L.local/llama -lllama \
    -Wl,-rpath,"$PWD/.local/llama" -o build/oracle

for prompt in 'The capital of France is' '2 + 2 =' 'def square(x):'; do
    python3 -c 'from bench.host import Host; import sys; sys.exit(Host.read().blocker())'
    python3 -m bench.compare "$prompt"
done
