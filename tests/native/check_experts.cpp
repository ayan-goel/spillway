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
    std::cout << "All 27 expert projections match mapped GGUF bytes\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
