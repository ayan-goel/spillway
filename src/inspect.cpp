#include "gguf.hpp"
#include <iostream>

int main(int argc, char** argv) try {
    if (argc != 2) {
        std::cerr << "Usage: spillway-inspect MODEL.gguf\n";
        return 2;
    }
    spillway::ModelFile file(argv[1]);
    std::size_t total = 0;
    for (auto& t : file.tensors()) total += t.size;
    std::cout << file.architecture() << ' ' << file.tensors().size() << ' ' << total << '\n';
    for (auto& t : file.tensors()) {
        std::cout << t.name << ' ' << t.type << ' ' << t.shape.front();
        for (std::size_t i = 1; i < t.shape.size(); ++i) std::cout << 'x' << t.shape[i];
        std::cout << ' ' << t.offset << ' ' << t.size << '\n';
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
