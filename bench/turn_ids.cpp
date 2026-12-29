#include "tokenizer.hpp"
#include <iostream>

int main(int argc, char** argv) try {
    if (argc < 3) return 2;
    spillway::ModelFile file(argv[1]);
    spillway::Tokenizer vocab(file);
    for (int i = 2; i < argc; ++i) {
        auto ids = vocab.turn(argv[i], i != 2);
        for (auto id : ids) std::cout << id << " ";
        std::cout << '\n';
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
