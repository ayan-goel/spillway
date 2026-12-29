#include "expert_cache.hpp"
#include <bitset>

namespace spillway {
SlotTable::SlotTable(unsigned slots, Retention policy) : capacity_(slots), policy_(policy) {
    // Eight simultaneously live experts must fit. The upper bound keeps
    // this Mac's experimental resident payload below 6 GiB.
    if (slots < 8 || slots > 6ULL * 1024*1024*1024 / ExpertReader::slot_bytes)
        throw std::invalid_argument("Expert cache outside supported range");
    index_.fill(order_.end());
}

std::pair<unsigned, bool> SlotTable::touch(unsigned key) {
    auto& found = index_.at(key);
    if (found != order_.end()) {
        order_.splice(order_.end(), order_, found);
        return {found->second, true};
    }
    unsigned slot = order_.size();
    if (slot == capacity_) {
        auto [old, victim] = order_.front();
        index_[old] = order_.end();
        order_.pop_front();
        slot = victim;
    }
    found = order_.emplace(order_.end(), key, slot);
    return {slot, false};
}

Reservations SlotTable::reserve(unsigned layer, const Choices& ids) {
    if (layer >= 40) throw std::invalid_argument("Invalid MoE layer");
    std::bitset<256> selected;
    for (unsigned id : ids) {
        if (id >= 256 || selected.test(id)) throw std::invalid_argument("Invalid route");
        selected.set(id);
    }
    if (policy_ == Retention::frequency && layer == 0) {
        // Retain demand history after eviction. Halve it every eight token
        // traversals so a topic change can displace formerly popular keys.
        if (positions_ && positions_%8 == 0)
            for (auto& count : counts_) count /= 2;
        ++positions_;
    }
    Reservations group;
    for (unsigned i = 0; i < ids.size(); ++i) {
        unsigned key = layer*256 + ids[i];
        if (policy_ == Retention::frequency) {
            if (!contains(key) && order_.size() == capacity_) {
                // Protect every selected key, including hits not visited yet.
                // The oldest minimum-frequency eligible entry wins ties.
                auto victim = order_.end();
                for (auto it = order_.begin(); it != order_.end(); ++it) {
                    if (it->first/256 == layer && selected.test(it->first%256)) continue;
                    if (victim == order_.end() || counts_[it->first] < counts_[victim->first])
                        victim = it;
                    if (!counts_[it->first]) break;
                }
                if (victim == order_.end()) throw std::logic_error("No safe victim");
                order_.splice(order_.begin(), order_, victim);
            }
            ++counts_[key];
        }
        // The LRU path admits in router order. With at least eight slots no
        // newly touched entry can be displaced within the same group.
        group[i] = touch(key);
    }
    return group;
}

} // namespace spillway
