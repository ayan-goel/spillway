#pragma once
#include <span>
#include <stdexcept>

#ifndef CONTEXT_STEPS
#define CONTEXT_STEPS 128
#endif

#ifdef REFERENCE
#include <llama.h>
#ifdef SERIAL_METAL
void warm_reference_metal();
#endif
struct Engine {
    ggml_backend_dev_t devices[1] = {nullptr};
#ifdef METAL_LAYERS
    llama_model_tensor_buft_override placement[2]{};
#endif
    llama_model* model;
    llama_context* ctx;
    llama_batch_ext* batch;
    llama_pos position = 0;

    Engine(const char* path, unsigned) {
#ifdef SERIAL_METAL
        warm_reference_metal();
#endif
        llama_backend_init();
        auto mp = llama_model_default_params();
#ifdef METAL_LAYERS
        // Keep all 18.125 GiB of routed experts file-backed on CPU.
        // GPU placement counts the vocabulary head before repeating layers.
        placement[0] = {R"(blk\.[0-9]+\.ffn_(gate|up|down|gate_up)_exps\.weight)", ggml_backend_cpu_buffer_type()};
        mp.tensor_buft_overrides = placement;
        mp.n_gpu_layers = METAL_LAYERS;
#else
        mp.devices = devices;
        mp.n_gpu_layers = 0;
#endif
        mp.use_extra_bufts = false;
        model = llama_model_load_from_file(path, mp);
        if (!model || llama_vocab_n_tokens(llama_model_get_vocab(model)) != 248320)
            throw std::runtime_error("Unexpected reference checkpoint");
        auto cp = llama_context_default_params();
        cp.n_ctx = CONTEXT_STEPS;
        cp.n_batch = cp.n_ubatch = 1;
        cp.n_threads = cp.n_threads_batch = REFERENCE_THREADS;
#ifndef METAL_LAYERS
        cp.offload_kqv = cp.op_offload = false;
#endif
        ctx = llama_init_from_model(model, cp);
        if (!ctx || !(batch = llama_batch_ext_init(ctx))) throw std::runtime_error("Context failed");
    }
    ~Engine() {
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
    }
    void ingest(unsigned token) { process(token, false); }
    std::span<const float> step(unsigned token) {
        process(token, true);
        auto* logits = llama_get_logits_ith(ctx, 0);
        if (!logits) throw std::runtime_error("Missing logits");
        return {logits, 248320};
    }
    void process(unsigned token, bool logits) {
        llama_batch_ext_clear(batch);
        if (llama_batch_ext_add_token(batch, 0, token) != 0 ||
            !llama_batch_ext_set_pos(batch, 0, &position) ||
            !llama_batch_ext_set_output_logits(batch, 0, logits) ||
            llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch))
            throw std::runtime_error("Reference step failed");
        ++position;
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
    // Build distinct executables so the older barrier measurements stay reproducible.
#ifdef OVERLAP
    static constexpr auto schedule = spillway::Qwen35::Schedule::overlap;
#else
    static constexpr auto schedule = spillway::Qwen35::Schedule::barrier;
#endif
    // Keep the vocabulary mapping alive for the entire GPU pipeline lifetime.
    spillway::ModelFile file;
    spillway::Qwen35 model;
    Engine(const char* path, unsigned slots)
        : file(path), model(path, slots, true, spillway::make_metal_head(file.data("output.weight")),
                            spillway::Retention::lru, schedule) {}
    void ingest(unsigned token) { model.ingest(token); }
    auto step(unsigned token) { return model.step(token); }
    void reset() { model.reset(); }
};
#else
using Engine = spillway::Qwen35;
#endif
#endif
