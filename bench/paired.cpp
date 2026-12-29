// Compile this driver separately so the measured Spillway process never loads
// llama.cpp. Both builds share input parsing, timing and greedy selection.
#include <algorithm>
#include <chrono>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

#ifdef REFERENCE
#include <llama.h>
struct Engine {
    ggml_backend_dev_t devices[1] = {nullptr};
    llama_model* model;
    llama_context* ctx;
    llama_batch_ext* batch;
    llama_pos position = 0;

    Engine(const char* path, unsigned) {
        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.devices = devices;
        mp.n_gpu_layers = 0;
        mp.use_extra_bufts = false;
        model = llama_model_load_from_file(path, mp);
        if (!model || llama_vocab_n_tokens(llama_model_get_vocab(model)) != 248320)
            throw std::runtime_error("Unexpected reference checkpoint");
        auto cp = llama_context_default_params();
        cp.n_ctx = 128;
        cp.n_batch = cp.n_ubatch = 1;
        cp.n_threads = cp.n_threads_batch = REFERENCE_THREADS;
        cp.offload_kqv = cp.op_offload = false;
        ctx = llama_init_from_model(model, cp);
        if (!ctx || !(batch = llama_batch_ext_init(ctx))) throw std::runtime_error("Context failed");
    }
    ~Engine() {
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
    }
    std::span<const float> step(unsigned token) {
        llama_batch_ext_clear(batch);
        if (llama_batch_ext_add_token(batch, 0, token) != 0 ||
            !llama_batch_ext_set_pos(batch, 0, &position) ||
            !llama_batch_ext_set_output_logits(batch, 0, true) ||
            llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch))
            throw std::runtime_error("Reference step failed");
        ++position;
        auto* logits = llama_get_logits_ith(ctx, 0);
        if (!logits) throw std::runtime_error("Missing logits");
        return {logits, 248320};
    }
    void reset() {
        llama_memory_clear(llama_get_memory(ctx), true);
        position = 0;
    }
};
#else
#include "qwen35.hpp"
#ifdef HYBRID
#include "metal.hpp"
struct Engine {
    // The GPU borrows the vocabulary mapping for the whole run. Neither
    // acquisition nor initialization participates in the steady-state timer.
    spillway::ModelFile file;
    spillway::Qwen35 model;
    Engine(const char* path, unsigned slots)
        : file(path), model(path, slots, true, spillway::make_metal_head(file.data("output.weight"))) {}
    auto step(unsigned token) { return model.step(token); }
    void reset() { model.reset(); }
};
#else
using Engine = spillway::Qwen35;
#endif
#endif

int main(int argc, char** argv) try {
    if (argc != 67) return 2;
    Engine engine(argv[1], std::stoul(argv[2]));
    // Seed both implementations with the same untimed step and no retained context.
    engine.step(16807);
    engine.reset();
    std::cout << '[';
    for (int i = 3; i < argc; ++i) {
        unsigned token = std::stoul(argv[i]);
        auto start = std::chrono::steady_clock::now();
        auto logits = engine.step(token);
        auto next = std::max_element(logits.begin(), logits.end()) - logits.begin();
        auto elapsed = std::chrono::steady_clock::now() - start;
        if (i > 3) std::cout << ',';
        std::cout << "{\"token\":" << token << ",\"next\":" << next
                  << ",\"ns\":" << std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count()
                  << '}';
    }
    std::cout << "]\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
