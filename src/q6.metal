struct Q6Block {
    uchar low[128];
    uchar high[64];
    char scales[16];
    half scale;
};

struct KInput {
    float scale;
    char values[256];
    int sums[8];
};

kernel void q6_head(device const Q6Block* matrix [[buffer(0)]],
                    device const KInput* input [[buffer(1)]],
                    device float* output [[buffer(2)]],
                    constant uint& blocks [[buffer(3)]],
                    uint tid [[thread_position_in_grid]]) {
    const uint row = tid / 16;
    const uint lane = tid % 16;
    const uint lo = (lane/8)*64 + (lane%4)*16;
    const uint hi = (lane/8)*32 + (lane%2)*16;
    float sum = 0;
    for (uint block = 0; block < blocks; ++block) {
        device const Q6Block& w = matrix[row*blocks + block];
        int partial = 0;
        for (uint j = 0; j < 16; ++j) {
            const int lower = (w.low[lo+j] >> ((lane & 4) ? 4 : 0)) & 15;
            const int upper = (w.high[hi+j] >> ((lane/2%4)*2)) & 3;
            partial += (lower + upper*16 - 32) * int(input[block].values[lane*16+j]);
        }
        // All integer groups must be combined before applying the block
        // scale. Premature FP32 conversion changes the CPU rounding order.
        partial *= int(w.scales[lane]);
        for (ushort step = 1; step < 16; step *= 2)
            partial += simd_shuffle_xor(partial, step);
        sum = fma(float(w.scale)*input[block].scale, float(partial), sum);
    }
    if (lane == 0) output[row] = sum;
}
