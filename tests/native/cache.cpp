#include "expert_cache.hpp"
#include <array>
#include <stdexcept>

using namespace spillway;

int main() {
    SlotTable cache(8);
    for (int i=0; i<8; ++i) {
        auto [slot, hit] = cache.touch(i);
        if (slot != i || hit) return 1;
    }
    if (!cache.touch(0).second) return 1;
    auto [victim, hit] = cache.touch(256);
    if (victim != 1 || hit || cache.touch(1).second) return 1;
    if (!cache.touch(0).second || !cache.touch(256).second) return 1;
    try {
        SlotTable bad(7);
        return 1;
    } catch (const std::invalid_argument&) {}
    try {
        cache.touch(40*256);
        return 1;
    } catch (const std::out_of_range&) {}
    return 0;
}
