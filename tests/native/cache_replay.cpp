#include "expert_cache.hpp"
#include <bitset>
#include <iostream>

using namespace spillway;

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const auto capacity = std::stoul(argv[1]);
    const auto policy = std::string_view(argv[2]) == "lru" ? Retention::lru : Retention::frequency;
    SlotTable cache(capacity, policy);
    for (unsigned t = 0; t < 64; ++t) {
        unsigned misses = 0;
        for (unsigned l = 0; l < 40; ++l) {
            Choices ids;
            for (auto& id : ids) if (!(std::cin >> id)) return 2;
            auto group = cache.reserve(l, ids);
            std::bitset<4096> live;
            for (auto [slot, hit] : group) {
                if (slot >= capacity || live.test(slot)) return 1;
                live.set(slot);
                misses += !hit;
            }
            for (auto id : ids) if (!cache.contains(l*256+id)) return 1;
        }
        std::cout << misses << '\n';
    }
}
