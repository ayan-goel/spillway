#include "expert_cache.hpp"
#include "parallel.hpp"

namespace spillway {

namespace {
unsigned available(unsigned slots, bool enabled) {
    const unsigned reserved = enabled ? Prefetch::limit : 0;
    if (slots < 8 + reserved || slots > 6ULL * 1024*1024*1024 / ExpertReader::slot_bytes)
        throw std::invalid_argument("Invalid total cache capacity");
    return slots - reserved;
}
}

ExpertCache::ExpertCache(const std::filesystem::path& path, unsigned slots, bool prefetch, Retention policy)
    : reader_(path), table_(available(slots, prefetch), policy),
      storage_(std::make_unique_for_overwrite<std::byte[]>(slots * ExpertReader::slot_bytes)),
      capacity_(available(slots, prefetch)), pending_(reader_) {
    for (unsigned i = 0; i < slots; ++i)
        buffers_.emplace_back(storage_.get() + i * ExpertReader::slot_bytes, ExpertReader::slot_bytes);
}

void ExpertCache::predict(unsigned layer, const Choices& guesses) {
    if (failed_ || pending_.size() || buffers_.size() == capacity_ || layer >= 40)
        throw std::logic_error("Invalid prediction state");
    // Stage only missing top-four candidates. This cannot alter LRU order.
    for (unsigned i = 0; i < Prefetch::limit; ++i) {
        const auto id = guesses[i];
        if (id >= 256) throw std::invalid_argument("Invalid prediction");
        if (!table_.contains(layer*256 + id) && pending_.find(layer, id) == Prefetch::limit) {
            pending_.enqueue({layer, id, buffers_[capacity_ + pending_.size()]});
            ++issued_;
        }
    }
}

std::array<Bytes, 8> ExpertCache::acquire(unsigned layer, const Choices& ids,
                                         const Consumer& consume) {
    if (failed_) throw std::runtime_error("Cache invalid after failed read");
    // A failed reservation may already have recycled a previous slot.
    failed_ = true;
    auto group = table_.reserve(layer, ids);
    std::array<Bytes, 8> views;
    std::array<ExpertRead, 8> reads{};
    std::array<unsigned, 8> demand{};
    std::array<unsigned, 8> staged;
    staged.fill(Prefetch::limit);
    unsigned n = 0;
    for (unsigned i = 0; i < ids.size(); ++i) {
        auto [slot, hit] = group[i];
        auto& buffer = buffers_[slot];
        if (!hit) {
            const auto index = pending_.find(layer, ids[i]);
            if (index == Prefetch::limit) {
                demand[n++] = i;
                reads[i] = {layer, ids[i], buffer};
            } else {
                // Promote by swapping views, never copying a 1.8 MiB payload.
                std::swap(buffer, buffers_[capacity_ + index]);
                staged[i] = index;
                ++useful_;
            }
            ++misses_;
        }
        views[i] = buffer;
    }
    if (consume) {
        // Each worker can start the matrix products while slower reads are
        // in flight. All reservations and buffer swaps precede dispatch.
        parallel_eight(8, [&](unsigned i) {
            if (!reads[i].slot.empty()) reader_.read(reads[i]);
            else if (staged[i] != Prefetch::limit) pending_.wait_for(staged[i]);
            consume(i, views[i]);
        });
    } else {
        parallel_eight(n, [&](unsigned i) { reader_.read(reads[demand[i]]); });
    }
    // INVARIANT: publish no layer results if a read or consumer failed.
    pending_.join();
    failed_ = false;
    return views;
}

} // namespace spillway
