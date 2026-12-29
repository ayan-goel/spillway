// The benchmark reference is linked only into this test. Compare encoded
// blocks in place so the check works without allocating full dense matrices.
#include "gguf.hpp"
#include "kmath.hpp"
#include <ggml-cpu.h>
#include <cmath>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    spillway::ModelFile file(argv[1]);
    ggml_cpu_init();
    for (auto name : {"blk.0.ffn_gate_exps.weight", "blk.39.ffn_up_exps.weight",
                      "blk.3.ffn_down_exps.weight", "output.weight"}) {
        const auto& t = file.tensor(name);
        auto* traits = ggml_get_type_traits_cpu(ggml_type(t.type));
        auto* pack = ggml_get_type_traits_cpu(traits->vec_dot_type);
        const auto width = t.shape[0];
        const auto rows = t.shape[1] * (t.shape.size() == 3 ? t.shape[2] : 1);
        const auto stride = t.size / rows;
        spillway::Vec x(width);
        std::vector<std::byte> bytes(ggml_row_size(traits->vec_dot_type, width));
        for (int trial = 0; trial < 3; ++trial) {
            for (unsigned i = 0; i < width; ++i) x[i] = std::sin((trial+1)*i*0.031f);
            pack->from_float(x.data(), bytes.data(), width);
            const auto matrix = file.data(name).subspan(trial*stride*128, 128*stride);
            auto actual = spillway::matvec_k(t.type, matrix, x);
            if (actual.size()!=128) return 1;
            int mismatches = 0;
            float max_error = 0;
            for (unsigned i = 0; i < actual.size(); ++i) {
                float expected = 0;
                traits->vec_dot(width, &expected, 0, matrix.data()+i*stride, 0, bytes.data(), 0, 1);
                mismatches += actual[i] != expected;
                max_error = std::max(max_error, std::abs(actual[i]-expected));
            }
            std::cout << name << " trial " << trial << " mismatches " << mismatches
                      << " max error " << max_error << '\n';
            if (mismatches) return 1;
        }
    }
}
