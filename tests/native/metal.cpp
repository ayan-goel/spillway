#include "metal.hpp"
#include "kmath.hpp"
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
        MetalMatrix device({raw, size});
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
        MetalMatrix head({raw, size}, MetalFormat::q6_k);
        Vec query(2048);
        for (unsigned i = 0; i < query.size(); ++i) query[i] = std::cos(0.123f*i);
        constexpr std::size_t length = rows*8*210;
        auto payload = raw + 32;
        for (std::size_t i = 0; i < length; i += 210) {
            for (unsigned j = 0; j < 208; ++j) payload[i+j] = std::byte((i+23*j)%256);
            _Float16 scale = (1+i%17)*0.00017f;
            std::memcpy(payload+i+208, &scale, 2);
        }
        Bytes matrix(payload, length);
        if (head.multiply(matrix, query) != matvec_k(14, matrix, query)) return 1;
        if (head.multiply(matrix, Vec(2048)) != Vec(rows)) return 1;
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
