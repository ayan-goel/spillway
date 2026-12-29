// Time independent autoregressive sessions with identical pre-tokenized turns.
// The same code selects tokens, honors stop IDs and timestamps both engines.
#include "conversation.hpp"
#include "engines.hpp"
#include <chrono>
#include <iostream>
#include <sys/resource.h>

namespace {
using Clock = std::chrono::steady_clock;
auto nanos(Clock::duration time) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(time).count();
}

void emit(const std::vector<unsigned>& ids) {
    std::cout << '[';
    for (std::size_t i = 0; i < ids.size(); ++i) std::cout << (i ? "," : "") << ids[i];
    std::cout << ']';
}
}

int main(int argc, char** argv) try {
    if (argc < 6) return 2;
    unsigned limit = std::stoul(argv[3]);
    auto start = Clock::now();
    Engine engine(argv[1], std::stoul(argv[2]));
    auto loaded = Clock::now();
    engine.step(16807);
    engine.reset();
    const auto warmed = Clock::now();
    spillway::Conversation chat(CONTEXT_STEPS, 248046, 248044);
    std::cout << "{\"load_ns\":" << nanos(loaded-start)
              << ",\"warmup_ns\":" << nanos(warmed-loaded) << ",\"turns\":[";
    for (int i = 4; i < argc; ++i) {
        std::vector<unsigned> input, output;
        std::string_view ids(argv[i]);
        while (!ids.empty()) {
            auto end = ids.find(',');
            auto id = std::stoul(std::string(ids.substr(0, end)));
            if (id >= 248320) throw std::invalid_argument("Invalid prompt ID");
            input.push_back(id);
            if (end == ids.npos) break;
            ids.remove_prefix(end+1);
        }
        output.reserve(limit);
        // Timestamp before logging to avoid charging filesystem latency to decode.
        auto begin = Clock::now(), first = begin, last = begin;
        chat.respond(engine, input, limit, [&](unsigned id) {
            last = Clock::now();
            if (output.empty()) first = last;
            output.push_back(id);
        });
        if (i != 4) std::cout << ',';
        std::cout << "{\"input\":";
        emit(input);
        std::cout << ",\"output\":";
        emit(output);
        std::cout << ",\"ttft_ns\":" << nanos(first-begin)
                  << ",\"decode_ns\":" << nanos(last-first)
                  << ",\"position\":" << chat.position() << "}" << std::flush;
    }
    rusage stats{};
    if (getrusage(RUSAGE_SELF, &stats)) throw std::runtime_error("Missing peak memory");
    std::cout << "],\"max_rss_bytes\":" << stats.ru_maxrss << "}\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
