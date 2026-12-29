#include <metal_stdlib>
using namespace metal;

struct Block {
    half scale;
    char values[32];
};

kernel void q8_matvec(device const Block* matrix [[buffer(0)]],
                      device const Block* input [[buffer(1)]],
                      device float* output [[buffer(2)]],
                      constant uint& blocks [[buffer(3)]],
                      uint tid [[thread_position_in_grid]]) {
    // Eight adjacent lanes reproduce the ARM even/odd block accumulators,
    // each split into four dot products. Every dispatched row has all eight.
    const uint row = tid >> 3;
    const uint lane = tid & 7;
    const uint column = (lane & 3) * 4;
    float sum = 0;
    for (uint k = lane >> 2; k < blocks; k += 2) {
        device const Block& w = matrix[row * blocks + k];
        device const Block& x = input[k];
        int partial = 0;
        for (uint j = column; j < column + 4; ++j) {
            partial += int(w.values[j]) * int(x.values[j]);
            partial += int(w.values[j + 16]) * int(x.values[j + 16]);
        }
        sum = fma(float(partial), float(w.scale) * float(x.scale), sum);
    }
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 2);
    sum += simd_shuffle_xor(sum, 4);
    if (lane == 0) output[row] = sum;
}
