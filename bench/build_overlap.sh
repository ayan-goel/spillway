#!/bin/sh
set -eu
# Keep the baseline pair binaries intact when rebuilding a tuned candidate.
dir=build/tuned
cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release
cmake --build "$dir" --target spillway-metal spillway -j 1
for target in paired turns; do
    case "$target" in
        paired) name=pair-overlap; steps=128 ;;
        turns) name=turn-overlap; steps=2048 ;;
    esac
    clang++ -std=c++20 -O3 -Isrc -DCONTEXT_STEPS="$steps" -DHYBRID -DOVERLAP \
        "bench/$target.cpp" "$dir/libspillway-metal.a" "$dir/libspillway.a" \
        -framework Accelerate -framework Foundation -framework Metal -o "$dir/$name"
done
