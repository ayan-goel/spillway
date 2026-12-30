#include "expert_io.hpp"
#include <algorithm>
#include <array>
#include <filesystem>
#include <iostream>
#include <unistd.h>

using namespace spillway;

int main() try {
    // A deliberately short file exercises positional and out-of-range reads
    // without requiring a second copy of the 35B checkpoint.
    char path[] = "expert-test-XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) return 1;
    std::array<std::byte, 65536> bytes{};
    for (unsigned i = 0; i < bytes.size(); ++i) bytes[i] = std::byte(i % 251);
    if (write(fd, bytes.data(), bytes.size()) != sizeof(bytes)) return 1;
    close(fd);
    DirectFile file(path);
    DirectFile cached(path, Backing::mapped);
    std::filesystem::remove(path);
    // Offset the start and end within a VM page and replace the view.
    // Adjacent GGUF expert rows need not begin at the system page boundary.
    WeightWindow window;
    for (std::size_t offset : {17u, 32740u, 65536u-512u}) {
        cached.map(offset, 512, window);
        auto view = window.bytes();
        if (view.size() != 512 || !std::equal(view.begin(), view.end(), bytes.begin()+offset))
            return 1;
    }
    for (std::size_t offset : {std::size_t(65535), SIZE_MAX}) {
        try {
            cached.map(offset, 512, window);
            return 1;
        } catch (const std::runtime_error&) {}
    }
    std::array<std::byte, 512> sample{};
    file.read(4096, sample);
    if (!std::equal(sample.begin(), sample.end(), bytes.begin()+4096)) return 1;
    try {
        file.read(65535, sample);
        return 1;
    } catch (const std::runtime_error&) {}
    try {
        file.read(SIZE_MAX, sample);
        return 1;
    } catch (const std::runtime_error&) {}
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
