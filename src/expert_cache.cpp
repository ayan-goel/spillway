#include "expert_cache.hpp"
#include "parallel.hpp"
#include <bitset>

namespace spillway {

SlotTable::SlotTable(unsigned slots) : capacity_(slots) {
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

ExpertCache::ExpertCache(const std::filesystem::path& path, unsigned slots)
    : reader_(path), table_(slots),
      storage_(std::make_unique_for_overwrite<std::byte[]>(slots * ExpertReader::slot_bytes)) {}

std::array<Bytes, 8> ExpertCache::acquire(unsigned layer, const Choices& ids) {
    if (failed_) throw std::runtime_error("Cache invalid after failed read");
    if (layer >= 40) throw std::invalid_argument("Invalid MoE layer");
    std::bitset<256> selected;
    for (unsigned id : ids) {
        if (id >= 256 || selected.test(id)) throw std::invalid_argument("Invalid route");
        selected.set(id);
    }

    std::array<Bytes, 8> views;
    std::array<ExpertRead, 8> reads;
    unsigned n = 0;
    // A group has eight distinct keys. With at least eight LRU slots no
    // reservation from this call can be evicted by a later key in this group.
    failed_ = true;
    for (unsigned i = 0; i < ids.size(); ++i) {
        auto [slot, hit] = table_.touch(layer*256 + ids[i]);
        std::span buffer(storage_.get() + slot*ExpertReader::slot_bytes, ExpertReader::slot_bytes);
        views[i] = buffer;
        if (!hit) reads[n++] = {layer, ids[i], buffer};
    }
    parallel_eight(n, [&](unsigned i) { reader_.read(reads[i]); });
    // INVARIANT: reserved slots are consumable only after all reads succeed.
    // Poison the cache on failure rather than serving stale or partial data.
    failed_ = false;
    misses_ += n;
    return views;
}

} // namespace spillway
