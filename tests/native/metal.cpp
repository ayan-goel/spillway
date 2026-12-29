#include "metal.hpp"
#include <cmath>
#include <cstring>
#include <iostream>
#include <sys/mman.h>
#include <unistd.h>

using namespace spillway;

int main() try {
    constexpr std::size_t rows = 37;
    const auto size = 1024 * 1024;
    auto* raw = static_cast<std::byte*>(mmap(nullptr, size, PROT_READ | PROT_WRITE,
                                            MAP_PRIVATE | MAP_ANON, -1, 0));
    if (raw == MAP_FAILED) return 1;
    {
        MetalQ8 device({raw, size});
        for (int width : {64, 2048, 6144}) {
            Vec x(width);
            for (int i = 0; i < width; ++i) x[i] = std::sin(i * 0.317f);
            auto* data = raw + 32;
            std::size_t length = rows * (width / 32) * 34;
            // Signed payloads and changing scales exercise lane order, byte offsets
            // and the final partial threadgroup without relying on model downloads.
            for (std::size_t i = 0; i < length; i += 34) {
                _Float16 d = 0.001f * (1 + (i % 11));
                std::memcpy(data+i, &d, 2);
                for (int j = 0; j < 32; ++j) data[i+2+j] = std::byte((i*7 + j*13) % 256);
            }
            Bytes matrix(data, length);
            auto ref = matvec_q8(matrix, x);
            auto out = device.multiply(matrix, x);
            if (ref != out || device.multiply(matrix, Vec(width)) != Vec(rows)) return 1;
        }
        try {
            device.multiply(Bytes(raw, 34), Vec(64));
            return 1;
        } catch (const std::invalid_argument&) {}
    }
    munmap(raw, size);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
