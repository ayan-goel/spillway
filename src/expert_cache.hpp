#pragma once
#include "expert_io.hpp"
#include "math.hpp"
#include <list>
#include <memory>
#include <utility>

namespace spillway {

class SlotTable {
public:
    explicit SlotTable(unsigned slots);
    SlotTable(const SlotTable&) = delete;
    SlotTable& operator=(const SlotTable&) = delete;
    std::pair<unsigned, bool> touch(unsigned key);

private:
    using Entry = std::pair<unsigned, unsigned>;
    std::list<Entry> order_;
    std::array<std::list<Entry>::iterator, 40*256> index_;
    unsigned capacity_;
};

using Choices = std::array<unsigned, 8>;

class ExpertCache {
public:
    ExpertCache(const std::filesystem::path& path, unsigned slots);
    // Views expire on the next call. The serial decoder must finish all
    // consumers of a layer before requesting the next layer.
    std::array<Bytes, 8> acquire(unsigned layer, const Choices& ids);
    std::size_t misses() const { return misses_; }

private:
    ExpertReader reader_;
    SlotTable table_;
    std::unique_ptr<std::byte[]> storage_;
    bool failed_ = false;
    std::size_t misses_ = 0;
};

} // namespace spillway
