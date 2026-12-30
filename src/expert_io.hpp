#pragma once
#include "gguf.hpp"
#include <array>
#include <span>

namespace spillway {

enum class Backing { direct, mapped };

class WeightWindow {
public:
    WeightWindow() = default;
    WeightWindow(const WeightWindow&) = delete;
    WeightWindow& operator=(const WeightWindow&) = delete;
    ~WeightWindow();
    std::span<const std::byte> bytes() const { return view_; }

private:
    friend class DirectFile;
    void release();
    std::span<const std::byte> view_;
    void* base_ = nullptr;
    std::size_t length_ = 0;
};

class DirectFile {
public:
    explicit DirectFile(const std::filesystem::path& path, Backing backing = Backing::direct);
    ~DirectFile();
    DirectFile(const DirectFile&) = delete;
    DirectFile& operator=(const DirectFile&) = delete;
    void map(std::size_t offset, std::size_t length, WeightWindow& window) const;
    void read(std::size_t offset, std::span<std::byte> destination) const;
private:
    int fd_;
    std::size_t size_;
};

struct ExpertWeights {
    std::span<const std::byte> gate, up, down;
};

struct MappedExpert {
    WeightWindow gate, up, down;
};

struct ExpertRead {
    unsigned layer, expert;
    std::span<std::byte> slot;
    MappedExpert* mapped = nullptr;
    ExpertWeights weights() const;
};

class ExpertReader {
public:
    static constexpr std::size_t gate_bytes = 576 * 1024;
    static constexpr std::size_t down_bytes = 704 * 1024;
    static constexpr std::size_t slot_bytes = 2 * gate_bytes + down_bytes;

    explicit ExpertReader(const std::filesystem::path& path, Backing backing = Backing::direct);
    void read(const ExpertRead& request, bool split = false) const;

private:
    DirectFile file_;
    struct Offsets { std::size_t gate, up, down; };
    std::array<Offsets, 40> offsets_;
};

} // namespace spillway
