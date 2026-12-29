#pragma once

#include <cstddef>
#include <filesystem>
#include <span>

namespace spillway {

// Keep the mapping alive for every view. The backing file must remain unchanged.
class MappedFile {
public:
    explicit MappedFile(const std::filesystem::path& path);
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    std::span<const std::byte> bytes() const { return {base_, size_}; }

private:
    std::byte* base_;
    std::size_t size_;
};

} // namespace spillway
