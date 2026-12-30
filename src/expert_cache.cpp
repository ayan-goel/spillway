#include "expert_cache.hpp"
#include "parallel.hpp"

namespace spillway {

namespace {
unsigned available(unsigned slots, bool enabled, Backing backing) {
    const unsigned reserved = enabled ? Prefetch::limit : 0;
    // Include padding in the pool limit even though only payload bytes
    // contribute to the measured expert hit rate.
    const auto stride = backing == Backing::pages ? ExpertReader::padded_bytes : ExpertReader::slot_bytes;
    if (slots < 8 + reserved || slots > 6ULL * 1024*1024*1024 / stride)
        throw std::invalid_argument("Invalid total cache capacity");
    return slots - reserved;
}
}

ExpertCache::ExpertCache(const std::filesystem::path& path, unsigned slots, bool prefetch,
                         Retention policy, Backing backing)
    : reader_(path, backing), table_(available(slots, prefetch, backing), policy), buffers_(slots),
      capacity_(available(slots, prefetch, backing)), pending_(reader_) {
    // Stable addresses let an in-flight prediction finish even when its
    // descriptor is promoted into the resident table.
    if (backing == Backing::mapped) {
        mappings_ = std::make_unique<MappedExpert[]>(slots);
        for (unsigned i = 0; i < slots; ++i) buffers_[i].mapped = &mappings_[i];
    } else if (backing == Backing::pages) {
        static_assert(sizeof(PageSlot) == ExpertReader::padded_bytes);
        pages_ = std::make_unique_for_overwrite<PageSlot[]>(slots);
        // Jobs hold copies of the request. Store the actual views with
        // the physical slot so promotion also transfers pending results.
        views_ = std::make_unique<ExpertWeights[]>(slots);
        for (unsigned i = 0; i < slots; ++i) {
            buffers_[i].slot = pages_[i].bytes;
            buffers_[i].padded = &views_[i];
        }
    } else {
        constexpr auto bytes = ExpertReader::slot_bytes;
        storage_ = std::make_unique_for_overwrite<std::byte[]>(slots * bytes);
        for (unsigned i = 0; i < slots; ++i) buffers_[i].slot = {storage_.get()+i*bytes, bytes};
    }
}

void ExpertCache::predict(unsigned layer, const Choices& guesses) {
    if (failed_ || pending_.size() || buffers_.size() == capacity_ || layer >= 40)
        throw std::logic_error("Invalid prediction state");
    // Stage only missing top-four candidates. This cannot alter LRU order.
    for (unsigned i = 0; i < Prefetch::limit; ++i) {
        const auto id = guesses[i];
        if (id >= 256) throw std::invalid_argument("Invalid prediction");
        if (!table_.contains(layer*256 + id) && pending_.find(layer, id) == Prefetch::limit) {
            auto& target = buffers_[capacity_ + pending_.size()];
            target.layer = layer;
            target.expert = id;
            pending_.enqueue(target);
            ++issued_;
        }
    }
}

std::array<ExpertWeights, 8> ExpertCache::acquire(unsigned layer, const Choices& ids,
                                                 const Consumer& consume) {
    if (failed_) throw std::runtime_error("Cache invalid after failed read");
    // A failed reservation may already have recycled a previous slot.
    failed_ = true;
    auto group = table_.reserve(layer, ids);
    std::array<ExpertWeights, 8> views{};
    std::array<ExpertRead, 8> reads{};
    std::array<unsigned, 8> demand{};
    std::array<bool, 8> needed{};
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
                needed[i] = true;
                buffer.layer = layer;
                buffer.expert = ids[i];
            } else {
                // Promote by swapping views, never copying a 1.8 MiB payload.
                std::swap(buffer, buffers_[capacity_ + index]);
                staged[i] = index;
                ++useful_;
            }
            ++misses_;
        }
        reads[i] = buffer;
    }
    if (consume) {
        // Each worker can start the matrix products while slower reads are
        // in flight. All reservations and buffer swaps precede dispatch.
        parallel_eight(8, [&](unsigned i) {
            if (needed[i]) reader_.read(reads[i]);
            else if (staged[i] != Prefetch::limit) pending_.wait_for(staged[i]);
            // Only the completed worker may inspect a mapped window's view.
            views[i] = reads[i].weights();
            consume(i, views[i]);
        });
    } else {
        parallel_eight(n, [&](unsigned i) { reader_.read(reads[demand[i]]); });
    }
    // INVARIANT: publish no layer results if a read or consumer failed.
    pending_.join();
    if (!consume)
        for (unsigned i = 0; i < ids.size(); ++i) views[i] = reads[i].weights();
    failed_ = false;
    return views;
}

} // namespace spillway
