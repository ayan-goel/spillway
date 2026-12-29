#pragma once
#include "gguf.hpp"
#include <array>
#include <span>

namespace spillway {

class DirectFile {
public:
    explicit DirectFile(const std::filesystem::path& path);
    ~DirectFile();
    DirectFile(const DirectFile&) = delete;
    DirectFile& operator=(const DirectFile&) = delete;
    void read(std::size_t offset, std::span<std::byte> destination) const;
private:
    int fd_;
    std::size_t size_;
};

struct ExpertRead {
    unsigned layer, expert;
    std::span<std::byte> slot;
};

class ExpertReader {
public:
    static constexpr std::size_t gate_bytes = 576 * 1024;
    static constexpr std::size_t down_bytes = 704 * 1024;
    static constexpr std::size_t slot_bytes = 2 * gate_bytes + down_bytes;

    explicit ExpertReader(const std::filesystem::path& path);
    void read(const ExpertRead& request) const;

private:
    DirectFile file_;
    struct Offsets { std::size_t gate, up, down; };
    std::array<Offsets, 40> offsets_;
};

} // namespace spillway
