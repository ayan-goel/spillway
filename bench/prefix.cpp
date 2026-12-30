// Replay shared inputs without timing. Compare both native output paths on
// each identical hidden state to isolate projection errors from model drift.
#include "engines.hpp"
#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <vector>

#ifndef REFERENCE
#include "kmath.hpp"
#include "metal.hpp"
#include "parallel.hpp"

struct CrossCheck {
    spillway::ModelFile file;
    spillway::Bytes matrix;
    spillway::Qwen35::Head gpu;
    spillway::Qwen35 model;

    explicit CrossCheck(const char* path)
        : file(path), matrix(file.data("output.weight")), gpu(spillway::make_metal_head(matrix)),
          model(path, 384, true, [this](std::span<const float> x) {
              auto result = gpu(x);
              spillway::parallel_eight(8, [&](unsigned i) {
                  const auto chunk = matrix.size()/8;
                  auto cpu = spillway::matvec_k(14, matrix.subspan(i*chunk, chunk), x);
                  if (!std::equal(cpu.begin(), cpu.end(), result.begin()+i*cpu.size()))
                      throw std::runtime_error("CPU and Metal output scores differ");
              });
              return result;
          }) {}
};
#endif

void emit(int position, std::span<const float> scores) {
    unsigned best = 0, second = 1;
    if (scores[1] > scores[0]) std::swap(best, second);
    // A compact checksum locates the first change without saving hundreds
    // of MiB of floats. It is diagnostic only and never establishes parity.
    uint64_t hash = 14695981039346656037ULL;
    for (unsigned i = 0; i < scores.size(); ++i) {
        if (!std::isfinite(scores[i])) throw std::runtime_error("Nonfinite score");
        hash = (hash ^ std::bit_cast<uint32_t>(scores[i])) * 1099511628211ULL;
        if (i < 2) continue;
        if (scores[i] > scores[best]) { second = best; best = i; }
        else if (scores[i] > scores[second]) second = i;
    }
    std::cout << "{\"position\":" << position << ",\"best\":" << best << ",\"score\":" << scores[best]
              << ",\"second\":" << second << ",\"runner_up\":" << scores[second]
              << ",\"hash\":\"" << hash << "\"}" << std::flush;
}

int main(int argc, char** argv) try {
    if (argc < 3 || argc-2 > CONTEXT_STEPS) return 2;
    std::vector<std::pair<bool, unsigned>> steps;
    for (int i=2; i<argc; ++i) {
        std::string_view text(argv[i]);
        if (text.size()<2 || (text[0]!='s' && text[0]!='i')) return 2;
        unsigned id;
        auto end = text.data()+text.size();
        auto [after, error] = std::from_chars(text.data()+1, end, id);
        if (error != std::errc{} || after != end || id >= 248320) return 2;
        steps.emplace_back(text[0]=='s', id);
    }
#ifdef REFERENCE
    Engine model(argv[1], 384);
#else
    CrossCheck check(argv[1]);
    auto& model = check.model;
#endif
    model.step(16807);
    model.reset();
    std::cout << std::setprecision(9) << '[';
    bool first = true;
    int position = 0;
    for (auto [score, id] : steps) {
        ++position;
        if (!score) { model.ingest(id); continue; }
        if (!first) std::cout << ',';
        first = false;
        emit(position, model.step(id));
    }
    std::cout << "]\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
