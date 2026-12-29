// llama.cpp is the routing oracle only. Its evaluation callback changes graph
// scheduling, so never use times from this executable for performance claims.
#include <llama.h>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {
using Route = std::array<int32_t, 8>;
struct Trace {
    std::array<Route, 40> choices{};
    std::size_t layer = 0;
    bool valid = true;
};

bool capture(ggml_tensor* tensor, bool ask, void* data) {
    auto& trace = *static_cast<Trace*>(data);
    // The top-k view aliases the first eight indices of this sorted tensor.
    if (ask) return std::string_view(tensor->name).starts_with("ffn_moe_argsort-");
    if (trace.layer >= trace.choices.size() || tensor->type != GGML_TYPE_I32 ||
        tensor->ne[0] < 8 || tensor->ne[1] != 1 || tensor->nb[0] != sizeof(int32_t) ||
        tensor->name != "ffn_moe_argsort-" + std::to_string(trace.layer)) {
        trace.valid = false;
        return false;
    }
    auto& ids = trace.choices[trace.layer++];
    ggml_backend_tensor_get(tensor, ids.data(), 0, sizeof(ids));
    return true;
}

void emit(const Trace& trace, llama_token token, bool prompt, llama_token next) {
    std::cout << "{\"token\":" << token << ",\"prompt\":" << (prompt ? "true" : "false")
              << ",\"next\":" << next << ",\"layers\":[";
    for (std::size_t l = 0; l < trace.layer; ++l) {
        std::cout << (l ? ",[" : "[");
        for (int j = 0; j < 8; ++j) std::cout << (j ? "," : "") << trace.choices[l][j];
        std::cout << ']';
    }
    std::cout << "]}";
}
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    ggml_backend_dev_t devices[] = {nullptr};
    mp.devices = devices;
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    auto* model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto* vocab = llama_model_get_vocab(model);
    Trace trace;
    auto cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = cp.n_ubatch = 1;
    cp.n_threads = cp.n_threads_batch = 6;
    cp.offload_kqv = cp.op_offload = false;
    cp.cb_eval = capture;
    cp.cb_eval_user_data = &trace;
    auto* ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    auto* batch = llama_batch_ext_init(ctx);
    std::string text(argv[2]);
    std::vector<llama_token> prompt(64);
    int n = llama_tokenize(vocab, text.data(), text.size(), prompt.data(), prompt.size(), false, false);
    if (!batch || n < 1 || n >= 64) return 1;
    const bool synthetic = text == "--tg64";
    const auto width = llama_vocab_n_tokens(vocab);
    if (synthetic) {
        // b13791 consumes an initial ID and an unused successor for warmup.
        // Its timed decode begins with a cleared sequence.
        if (llama_vocab_get_add_bos(vocab)) return 1;
        std::srand(1);
        std::rand();
        std::rand();
    }
    std::cout << '[';
    llama_token next = 0;
    for (llama_pos pos = 0; pos < 64; ++pos) {
        const auto id = synthetic ? std::rand() % width : (pos < n ? prompt[pos] : next);
        trace.layer = 0;
        llama_batch_ext_clear(batch);
        if (llama_batch_ext_add_token(batch, 0, id) != 0 ||
            !llama_batch_ext_set_pos(batch, 0, &pos) ||
            !llama_batch_ext_set_output_logits(batch, 0, true) ||
            llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) return 1;
        float* logits = llama_get_logits_ith(ctx, 0);
        if (!logits || !trace.valid || trace.layer != 40) {
            std::cerr << "Incomplete trace at token " << pos << ", layer " << trace.layer << '\n';
            return 1;
        }
        next = std::max_element(logits, logits + llama_vocab_n_tokens(vocab)) - logits;
        if (pos) std::cout << ',';
        emit(trace, id, !synthetic && pos < n, next);
    }
    std::cout << "]\n";
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
