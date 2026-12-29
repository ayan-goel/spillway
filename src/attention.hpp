#pragma once
#include <cstddef>
#include <cstring>
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#include <arm_neon.h>
#endif

namespace spillway {

template<std::size_t head>
float attention_dot(const float* q, const _Float16* k) {
    // b13791 widens cached keys and keeps the query in FP32. Accumulate
    // in 64-element chunks to match its partial dot products.
    double total = 0;
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    for (std::size_t start = 0; start < head; start += 64) {
        float32x4_t sums[4]{};
        for (std::size_t i = start; i < start + 64; i += 4) {
            float16x4_t key;
            std::memcpy(&key, k+i, sizeof(key));
            auto& lane = sums[(i / 4) % 4];
            lane = vfmaq_f32(lane, vld1q_f32(q+i), vcvt_f32_f16(key));
        }
        total += vaddvq_f32(vaddq_f32(vaddq_f32(sums[0], sums[2]), vaddq_f32(sums[1], sums[3])));
    }
#else
    for (std::size_t i = 0; i < head; ++i) total += q[i] * float(k[i]);
#endif
    return total;
}

} // namespace spillway
