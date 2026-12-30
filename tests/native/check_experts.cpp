#include "expert_cache.hpp"
#include <algorithm>
#include <iostream>

using namespace spillway;

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    ExpertReader reader(argv[1]);
    ModelFile model(argv[1]);
    std::vector<std::byte> slot(ExpertReader::slot_bytes);
    for (unsigned layer : {0u, 3u, 39u}) {
        for (unsigned id : {0u, 127u, 255u}) {
            reader.read({layer, id, slot});
            auto pos = slot.begin();
            for (auto part : {"gate", "up", "down"}) {
                auto data = model.data("blk." + std::to_string(layer) + ".ffn_" + part + "_exps.weight");
                auto reference = data.subspan(id * (data.size()/256), data.size()/256);
                if (!std::equal(reference.begin(), reference.end(), pos)) return 1;
                pos += reference.size();
            }
            if (pos != slot.end()) return 1;
        }
    }
    ExpertCache cache(argv[1], 8);
    Choices selected{0, 1, 2, 3, 4, 5, 6, 7};
    for (auto layer : {0u, 0u, 39u}) {
        auto slots = cache.acquire(layer, selected);
        for (unsigned i=0; i<8; ++i) {
            reader.read({layer, selected[i], slot});
            if (!std::equal(slot.begin(), slot.end(), slots[i].begin())) return 1;
        }
    }
    if (cache.misses() != 16) return 1;
    ExpertCache speculative(argv[1], 12, true);
    Choices guessed{0, 2, 8, 9, 1, 5, 3, 4};
    for (unsigned layer : {0u, 0u, 39u}) {
        speculative.predict(layer, guessed);
        auto slots = speculative.acquire(layer, selected);
        for (unsigned i = 0; i < 8; ++i) {
            reader.read({layer, selected[i], slot});
            if (!std::equal(slot.begin(), slot.end(), slots[i].begin())) return 1;
        }
    }
    // The second group is fully resident. False positives for IDs 8 and 9
    // must not evict cached IDs or change the number of demand misses.
    if (speculative.misses() != 16 || speculative.issued() != 10 ||
        speculative.useful() != 4) return 1;
    // Predicted hits, multiple demand misses and reused slots must each
    // reach their router index exactly once with fully initialized bytes.
    ExpertCache overlapped(argv[1], 12, true);
    Choices partial{0, 8, 9, 10, 11, 12, 13, 14};
    for (unsigned layer : {0u, 0u, 39u}) {
        overlapped.predict(layer, guessed);
        std::array<Bytes, 8> observed{};
        overlapped.acquire(layer, partial, [&](unsigned i, Bytes bytes) {
            if (!observed.at(i).empty()) throw std::runtime_error("Repeated expert");
            observed[i] = bytes;
        });
        for (unsigned i = 0; i < 8; ++i) {
            reader.read({layer, partial[i], slot});
            if (observed[i].size() != slot.size() ||
                !std::equal(slot.begin(), slot.end(), observed[i].begin())) return 1;
        }
    }
    if (overlapped.misses() != 16 || overlapped.issued() != 9 ||
        overlapped.useful() != 6) return 1;
    overlapped.predict(1, guessed);
    try {
        overlapped.acquire(1, selected, [](unsigned, Bytes) { throw std::runtime_error("consumer"); });
        return 1;
    } catch (const std::runtime_error& e) {
        if (std::string_view(e.what()) != "consumer") return 1;
    }
    try {
        overlapped.acquire(1, selected);
        return 1;
    } catch (const std::runtime_error&) {}
    speculative.predict(3, guessed);
    std::cout << "All 27 expert projections match mapped GGUF bytes\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
