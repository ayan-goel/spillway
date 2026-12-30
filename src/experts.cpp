#include "qwen35.hpp"
#include "delta.hpp"
#include "kmath.hpp"
#include "parallel.hpp"
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <numeric>

namespace spillway {

Choices Qwen35::rank(const std::string& p, const Vec& x, std::array<float, 256>& scores) const {
    // Both the forecast and the final route use the same read-only matrix.
    // A borrowed view avoids two 2 MiB temporary copies per prefetched layer.
    const auto& t = model_.tensor(p+"ffn_gate_inp.weight");
    if (t.type != 0 || t.shape.size() != 2 || t.shape[0] != 2048 || t.shape[1] != 256)
        throw std::invalid_argument("Unexpected router matrix");
    const auto router = model_.mapping().subspan(t.offset, t.size);
    constexpr auto stride = 2048*sizeof(float);
    for (unsigned i = 0; i < 256; ++i) {
        scores[i] = dot_mapped(x, router.subspan(i*stride, stride));
        if (!std::isfinite(scores[i])) throw std::runtime_error("Nonfinite router score");
    }
    // Mirror full softmax followed by top-eight normalization. Changing the
    // order can move close scores across a later quantization boundary.
    float peak = *std::max_element(scores.begin(), scores.end());
    for (float& s : scores) s = exp_approx(s-peak);
    double sum = 0;
    for (unsigned i = 0; i < 256; i += 4) sum += vaddvq_f32(vld1q_f32(scores.data()+i));
    float inv = float(1.0/sum);
    for (float& s : scores) s *= inv;
    std::array<unsigned, 256> order{};
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin()+8, order.end(), [&](unsigned a, unsigned b) {
        return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
    });
    Choices ids;
    std::copy_n(order.begin(), 8, ids.begin());
    return ids;
}

Vec Qwen35::experts(unsigned layer, const std::string& p, const Vec& x, StageClock& clock) {
    std::array<float, 256> scores{};
    auto& ids = routes_[layer];
    ids = rank(p, x, scores);
    // b13791 reduces selected probabilities with Accelerate. A sequential
    // float sum changed the order of later expert picks in the first trace.
    float selected = 0;
    std::array<float, 8> picked;
    for (unsigned i = 0; i < 8; ++i) picked[i] = scores[ids[i]];
    vDSP_sve(picked.data(), 1, &selected, picked.size());
    clock.mark(Stage::route);
    std::array<Vec, 8> results;
    auto compute = [&](unsigned i, ExpertWeights slot) {
        auto gate = matvec_k(12, slot.gate, x);
        auto up = matvec_k(12, slot.up, x);
        for (unsigned j = 0; j < 512; ++j) gate[j] = silu(gate[j]) * up[j];
        auto out = matvec_k(13, slot.down, gate);
        float scale = scores[ids[i]] / selected;
        for (auto& v : out) v *= scale;
        results[i] = std::move(out);
    };
    Vec shared;
    auto compute_shared = [&] {
        auto gate = project(p+"ffn_gate_shexp.weight", x, 512);
        auto up = project(p+"ffn_up_shexp.weight", x, 512);
        for (unsigned i = 0; i < 512; ++i) gate[i] = silu(gate[i]) * up[i];
        shared = project(p+"ffn_down_shexp.weight", gate, 2048);
        auto control = weights(p+"ffn_gate_inp_shexp.weight", 2048);
        float scale = 1.0f/(1.0f+std::exp(-dot_f32(x.data(), control.data(), 2048)));
        for (unsigned j = 0; j < 2048; ++j) shared[j] *= scale;
    };
    if (schedule_ == Schedule::overlap) {
        // The shared projection uses the same immutable input. Compute it
        // during demand I/O and add it last to preserve reduction order.
        parallel_eight(2, [&](unsigned branch) {
            if (branch == 0) cache_.acquire(layer, ids, compute);
            else compute_shared();
        });
    } else {
        auto slots = cache_.acquire(layer, ids);
        clock.mark(Stage::reads);
        parallel_eight(8, [&](unsigned i) { compute(i, slots[i]); });
    }

    // Accumulate in router order even if the parallel workers finished out of order.
    auto result = std::move(results[0]);
    for (unsigned i = 1; i < 8; ++i)
        for (unsigned j = 0; j < 2048; ++j) result[j] += results[i][j];

    // A worker can compute while another reads. Charging both to separate
    // wall-clock intervals would overstate the work exposed to the user.
    clock.mark(schedule_ == Schedule::overlap ? Stage::overlap : Stage::experts);
    if (schedule_ != Schedule::overlap) compute_shared();
    for (unsigned j = 0; j < 2048; ++j) result[j] += shared[j];
    clock.mark(Stage::shared);
    return result;
}

} // namespace spillway
