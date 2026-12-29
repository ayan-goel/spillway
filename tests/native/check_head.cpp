#include "gguf.hpp"
#include "kmath.hpp"
#include "metal.hpp"
#include "parallel.hpp"
#include <chrono>
#include <cmath>
#include <iostream>

using namespace spillway;

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    ModelFile file(argv[1]);
    auto matrix = file.data("output.weight");
    auto metal = make_metal_head(matrix);
    Vec x(2048), cpu(248320);
    std::cout << '[';
    for (int pass = 0; pass < 6; ++pass) {
        for (unsigned i = 0; i < x.size(); ++i) x[i] = std::sin((pass+1)*i*0.031f);
        auto start = std::chrono::steady_clock::now();
        parallel_eight(8, [&](unsigned i) {
            auto y = matvec_k(14, matrix.subspan(i*(matrix.size()/8), matrix.size()/8), x);
            std::copy(y.begin(), y.end(), cpu.begin() + i*y.size());
        });
        auto middle = std::chrono::steady_clock::now();
        auto gpu = metal(x);
        auto end = std::chrono::steady_clock::now();
        if (gpu != cpu) {
            std::cerr << "Different Q6_K output in pass " << pass << '\n';
            return 1;
        }
        // The first pass touches the mapped pages and warms the pipeline.
        if (!pass) continue;
        if (pass > 1) std::cout << ',';
        using ms = std::chrono::duration<double, std::milli>;
        std::cout << '[' << ms(middle-start).count() << ',' << ms(end-middle).count() << ']';
    }
    std::cout << "]\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
