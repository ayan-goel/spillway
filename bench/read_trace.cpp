#include "expert_io.hpp"
#include <chrono>
#include <dispatch/dispatch.h>
#include <exception>
#include <fstream>
#include <iostream>

using namespace spillway;

namespace {
struct Batch {
    const ExpertReader& reader;
    bool split;
    std::array<ExpertRead, 8> requests{};
    std::array<std::exception_ptr, 8> errors{};
};

void fetch(void* context, std::size_t i) noexcept {
    // A C dispatch callback cannot propagate exceptions. Re-throw after
    // the barrier so no outstanding reader retains a dangling slot.
    auto& batch = *static_cast<Batch*>(context);
    try {
        batch.reader.read(batch.requests[i], batch.split);
    } catch (...) {
        batch.errors[i] = std::current_exception();
    }
}

using Layer = std::vector<unsigned>;
using Step = std::array<Layer, 40>;

std::vector<Step> load(std::istream& input) {
    unsigned count;
    if (!(input >> count) || count == 0 || count > 64) throw std::invalid_argument("Expected 1-64 steps");
    std::vector<Step> plan(count);
    for (auto& step : plan) {
        for (auto& layer : step) {
            unsigned n;
            if (!(input >> n) || n > 8) throw std::invalid_argument("Expected 0-8 misses per layer");
            layer.resize(n);
            for (auto& id : layer)
                if (!(input >> id) || id >= 256) throw std::invalid_argument("Invalid expert ID");
        }
    }
    input >> std::ws;
    if (!input.eof()) throw std::invalid_argument("Unexpected trailing data");
    return plan;
}
}

int main(int argc, char** argv) try {
    if (argc != 4) return 2;
    const std::string mode(argv[3]);
    if (mode != "parallel" && mode != "serial" && mode != "split") return 2;
    std::ifstream input(argv[2]);
    auto plan = load(input);
    ExpertReader reader(argv[1]);
    std::vector<std::byte> storage(8 * ExpertReader::slot_bytes);
    auto queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    std::cout << '[';
    for (auto& step : plan) {
        std::size_t misses = 0;
        auto start = std::chrono::steady_clock::now();
        for (unsigned layer = 0; layer < step.size(); ++layer) {
            const auto& ids = step[layer];
            if (ids.empty()) continue;
            Batch batch{reader, mode == "split" && ids.size() <= 2};
            for (std::size_t i = 0; i < ids.size(); ++i)
                batch.requests[i] = {layer, ids[i], std::span(storage).subspan(
                    i * ExpertReader::slot_bytes, ExpertReader::slot_bytes)};
            // Only the current layer's misses may overlap. The next layer's
            // routing decision is unavailable during a real demand read.
            if (mode != "serial" && ids.size() > 1)
                dispatch_apply_f(ids.size(), queue, &batch, fetch);
            else
                for (std::size_t i = 0; i < ids.size(); ++i) fetch(&batch, i);
            for (auto& error : batch.errors) if (error) std::rethrow_exception(error);
            misses += ids.size();
        }
        auto elapsed = std::chrono::steady_clock::now() - start;
        if (&step != &plan.front()) std::cout << ',';
        std::cout << '[' << misses << ',' << std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count() << ']';
    }
    std::cout << "]\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
