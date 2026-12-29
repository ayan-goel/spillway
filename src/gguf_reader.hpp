#pragma once

#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>

namespace spillway::detail {

static_assert(std::endian::native == std::endian::little && sizeof(std::size_t) == 8);

inline std::size_t product(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::runtime_error("GGUF size overflow");
    return a * b;
}

class Reader {
public:
    explicit Reader(std::span<const std::byte> bytes) : bytes_(bytes) {}

    std::size_t position() const { return position_; }
    std::span<const std::byte> take(std::size_t n) {
        // Check by subtraction so a corrupt length cannot wrap past the end.
        if (n > bytes_.size() - position_) throw std::runtime_error("Truncated GGUF");
        auto slice = bytes_.subspan(position_, n);
        position_ += n;
        return slice;
    }

    template<class T> T read() {
        // GGUF strings can leave the next scalar at an unaligned address.
        T value;
        std::memcpy(&value, take(sizeof(T)).data(), sizeof(T));
        return value;
    }

    std::string_view string() {
        auto raw = take(read<std::uint64_t>());
        return {reinterpret_cast<const char*>(raw.data()), raw.size()};
    }

    void skip(std::uint32_t type, std::size_t count = 1) {
        constexpr std::size_t widths[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        if (type == 8) {
            for (std::size_t i = 0; i < count; ++i) string();
        } else if (type == 9) {
            const auto element = read<std::uint32_t>();
            if (element == 9) throw std::runtime_error("Nested arrays unsupported");
            skip(element, read<std::uint64_t>());
        } else if (type < std::size(widths)) {
            take(product(count, widths[type]));
        } else {
            throw std::runtime_error("Unknown GGUF metadata type");
        }
    }

private:
    std::span<const std::byte> bytes_;
    std::size_t position_ = 0;
};

} // namespace spillway::detail
