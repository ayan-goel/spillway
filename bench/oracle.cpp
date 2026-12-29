// Only this test executable links llama.cpp. Fixed IDs isolate numerical errors
// from tokenizer differences when replaying a real prompt through both engines.
#include <llama.h>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    auto* model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto* vocab = llama_model_get_vocab(model);
    auto cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = 1;
    cp.n_ubatch = 1;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.offload_kqv = cp.op_offload = false;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    auto* ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    auto* batch = llama_batch_ext_init(ctx);
    std::string text(argv[2]);
    std::vector<llama_token> prompt(128);
    int n = llama_tokenize(vocab, text.data(), text.size(), prompt.data(), prompt.size(), false, false);
    if (!batch || n < 1 || n + 7 > 128) return 1;
    std::ofstream output(argv[3], std::ios::binary);
    llama_token next = 0;
    for (llama_pos pos = 0; pos < n + 7; ++pos) {
        const auto id = pos < n ? prompt[pos] : next;
        llama_batch_ext_clear(batch);
        if (llama_batch_ext_add_token(batch, 0, id) != 0 ||
            !llama_batch_ext_set_pos(batch, 0, &pos) ||
            !llama_batch_ext_set_output_logits(batch, 0, true) ||
            llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) return 1;
        float* logits = llama_get_logits_ith(ctx, 0);
        if (!logits) return 1;
        auto width = llama_vocab_n_tokens(vocab);
        output.write(reinterpret_cast<char*>(logits), width * sizeof(float));
        next = std::max_element(logits, logits + width) - logits;
        // Text pieces may include newlines. Keep the comparison stream numeric.
        if (!output) return 1;
        std::cout << id << ' ' << next << ' ' << (pos >= n - 1) << '\n';
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
