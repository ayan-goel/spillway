#include "qwen3.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
std::uint32_t integer(std::string_view arg) {
    std::uint32_t value;
    const auto end = arg.data() + arg.size();
    auto [after, error] = std::from_chars(arg.data(), end, value);
    if (error != std::errc{} || after != end) throw std::invalid_argument("Invalid integer");
    return value;
}
}

int main(int argc, char** argv) try {
    if (argc < 3) {
        std::cerr << "Usage: spillway-decode MODEL [--logits | --generate N] TOKEN_ID...\n";
        return 2;
    }
    const bool dump = std::string_view(argv[2]) == "--logits";
    const bool generate = std::string_view(argv[2]) == "--generate";
    const int first = dump ? 3 : (generate ? 4 : 2);
    if (first >= argc) return 2;
    const auto count = generate ? integer(argv[3]) : 1;
    // The last prompt position already predicts the first generated token.
    if (!count || std::size_t(argc - first) + count - 1 > spillway::Qwen3::capacity)
        throw std::invalid_argument("Invalid generation length");

    spillway::ModelFile file(argv[1]);
    spillway::Qwen3 model(file);
    std::uint32_t next = 0;
    for (std::size_t i = first; i < std::size_t(argc) + count - 1; ++i) {
        const auto input = i < std::size_t(argc) ? integer(argv[i]) : next;
        auto logits = model.step(input);
        if (!std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("Nonfinite logits");
        next = std::max_element(logits.begin(), logits.end()) - logits.begin();
        if (dump) {
            std::cout.write(reinterpret_cast<const char*>(logits.data()), logits.size() * sizeof(float));
        } else if (!generate || i + 1 >= std::size_t(argc)) {
            std::cout << next << '\n';
        }
    }
    return std::cout.flush() ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
