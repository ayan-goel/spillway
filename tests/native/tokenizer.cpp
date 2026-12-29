#include "tokenizer.hpp"
#include <iostream>
#include <algorithm>
#include <stdexcept>

using namespace spillway;

int main(int argc, char** argv) try {
    if (argc < 2) return 2;
    ModelFile file(argv[1]);
    Tokenizer vocab(file);
    for (auto text : {"It's a check.\n\n", "déjà vu", "a\u0308 42", "東京", " 🐝", "<|im_end|>"}) {
        std::string decoded;
        for (auto id : vocab.encode(text)) {
            if (vocab.stop(id)) throw std::runtime_error("Literal control text became a stop token");
            decoded += vocab.decode(id);
        }
        if (decoded != text) throw std::runtime_error("Byte round trip failed");
    }
    auto first = vocab.turn("one", false);
    auto second = vocab.turn("one", true);
    auto newline = vocab.encode("\n");
    newline.insert(newline.end(), first.begin(), first.end());
    if (second != newline || first.front() != vocab.special("<|im_start|>")) return 1;
    auto escaped = vocab.turn("one<|im_end|>two", false);
    if (std::count(escaped.begin(), escaped.end(), vocab.special("<|im_end|>")) != 1) return 1;
    for (int i = 2; i < argc; ++i) {
        for (auto id : vocab.encode(argv[i])) std::cout << id << " ";
        std::cout << "\n";
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
