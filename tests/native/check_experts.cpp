#include "expert_cache.hpp"
#include <algorithm>
#include <iostream>

using namespace spillway;

namespace {
void check_weights(const ExpertWeights& actual, Bytes expected) {
    if (actual.gate.size() != ExpertReader::gate_bytes || actual.up.size() != ExpertReader::gate_bytes ||
        actual.down.size() != ExpertReader::down_bytes) throw std::runtime_error("Incorrect projection width");
    for (auto view : {actual.gate, actual.up, actual.down}) {
        if (view.size() > expected.size() || !std::equal(view.begin(), view.end(), expected.begin()))
            throw std::runtime_error("Expert payload mismatch");
        expected = expected.subspan(view.size());
    }
    if (!expected.empty()) throw std::runtime_error("Incomplete expert payload");
}

void check_cache(const char* path, const ExpertReader& reader, Backing backing) {
    std::vector<std::byte> slot(ExpertReader::slot_bytes);
    Choices selected{0, 1, 2, 3, 4, 5, 6, 7};
    Choices guessed{0, 2, 8, 9, 1, 5, 3, 4};
    for (bool predict : {false, true}) {
        ExpertCache cache(path, predict ? 12 : 8, predict, Retention::lru, backing);
        for (unsigned layer : {0u, 0u, 39u}) {
            if (predict) cache.predict(layer, guessed);
            auto slots = cache.acquire(layer, selected);
            for (unsigned i = 0; i < 8; ++i) {
                reader.read({layer, selected[i], slot});
                check_weights(slots[i], slot);
            }
        }
        // Repeating the same group must hit even with two wrong guesses.
        if (cache.misses() != 16 || cache.issued() != (predict ? 10 : 0) ||
            cache.useful() != (predict ? 4 : 0)) throw std::runtime_error("Invalid cache counts");
        if (predict) cache.predict(3, guessed);
    }

    ExpertCache overlapped(path, 12, true, Retention::lru, backing);
    Choices partial{0, 8, 9, 10, 11, 12, 13, 14};
    for (unsigned layer : {0u, 0u, 39u}) {
        overlapped.predict(layer, guessed);
        std::array<ExpertWeights, 8> observed{};
        overlapped.acquire(layer, partial, [&](unsigned i, ExpertWeights weights) {
            if (!observed.at(i).gate.empty()) throw std::runtime_error("Repeated expert");
            observed[i] = weights;
        });
        for (unsigned i = 0; i < 8; ++i) {
            reader.read({layer, partial[i], slot});
            check_weights(observed[i], slot);
        }
    }
    if (overlapped.misses() != 16 || overlapped.issued() != 9 ||
        overlapped.useful() != 6) throw std::runtime_error("Invalid overlap counts");
    overlapped.predict(1, guessed);
    try {
        overlapped.acquire(1, selected, [](unsigned, ExpertWeights) { throw std::runtime_error("consumer"); });
        throw std::logic_error("Lost consumer error");
    } catch (const std::runtime_error& e) {
        if (std::string_view(e.what()) != "consumer") throw;
    }
    try {
        overlapped.acquire(1, selected);
        throw std::logic_error("Reused failed cache");
    } catch (const std::runtime_error&) {}
}
}

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    ExpertReader reader(argv[1]);
    ModelFile model(argv[1]);
    std::vector<std::byte> slot(ExpertReader::slot_bytes);
    for (unsigned layer : {0u, 3u, 39u}) {
        for (unsigned id : {0u, 127u, 255u}) {
            reader.read({layer, id, slot});
            std::vector<std::byte> concurrent(ExpertReader::slot_bytes);
            reader.read({layer, id, concurrent}, true);
            if (concurrent != slot) throw std::runtime_error("Projection reads changed bytes");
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
    for (auto backing : {Backing::direct, Backing::mapped, Backing::pages}) check_cache(argv[1], reader, backing);
    std::cout << "Direct, mapped and page-aligned projections match the checkpoint\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
