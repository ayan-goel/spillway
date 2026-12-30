#pragma once
#include "expert_io.hpp"
#include "math.hpp"
#include "prefetch.hpp"
#include <functional>
#include <list>
#include <memory>
#include <utility>

namespace spillway {

using Choices = std::array<unsigned, 8>;
enum class Retention { lru, frequency };
using Reservations = std::array<std::pair<unsigned, bool>, 8>;

class SlotTable {
public:
    explicit SlotTable(unsigned slots, Retention policy = Retention::lru);
    Reservations reserve(unsigned layer, const Choices& ids);
    SlotTable(const SlotTable&) = delete;
    SlotTable& operator=(const SlotTable&) = delete;
    bool contains(unsigned key) const { return index_.at(key) != order_.end(); }
    std::pair<unsigned, bool> touch(unsigned key);

private:
    using Entry = std::pair<unsigned, unsigned>;
    std::list<Entry> order_;
    std::array<std::list<Entry>::iterator, 40*256> index_;
    unsigned capacity_;
    Retention policy_;
    unsigned positions_ = 0;
    std::array<std::uint16_t, 40*256> counts_{};
};

class ExpertCache {
public:
    ExpertCache(const std::filesystem::path& path, unsigned slots, bool prefetch = false,
                Retention policy = Retention::lru, Backing backing = Backing::direct);
    void predict(unsigned layer, const Choices& guesses);
    std::size_t issued() const { return issued_; }
    std::size_t useful() const { return useful_; }
    // Views expire on the next call. The serial decoder must finish all
    // consumers of a layer before requesting the next layer.
    // Consumers run concurrently. They may write only their own result and
    // must leave publication to the caller after the whole group succeeds.
    using Consumer = std::function<void(unsigned, ExpertWeights)>;
    std::array<ExpertWeights, 8> acquire(unsigned layer, const Choices& ids, const Consumer& consume = {});
    std::size_t misses() const { return misses_; }

private:
    ExpertReader reader_;
    SlotTable table_;
    std::unique_ptr<std::byte[]> storage_;
    struct alignas(DirectFile::page) PageSlot { std::byte bytes[ExpertReader::padded_bytes]; };
    std::unique_ptr<PageSlot[]> pages_;
    std::unique_ptr<ExpertWeights[]> views_;
    std::unique_ptr<MappedExpert[]> mappings_;
    std::vector<ExpertRead> buffers_;
    unsigned capacity_;
    // Destroy pending I/O before releasing its storage or file descriptor.
    Prefetch pending_;
    std::size_t issued_ = 0, useful_ = 0;
    bool failed_ = false;
    std::size_t misses_ = 0;
};

} // namespace spillway
