#include "qwen35.hpp"
#include "tokenizer.hpp"
#include "metal.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <iostream>

namespace {
using namespace spillway;

struct Options {
    unsigned tokens = 32, slots = 384;
    bool raw = false, ids = false, prefetch = false, metal = false;
};

Options parse(int argc, char** argv) {
    Options options;
    for (int i = 2; i < argc-1; ++i) {
        std::string_view name(argv[i]);
        if (name == "--raw") options.raw = true;
        else if (name == "--ids") options.ids = true;
        else if (name == "--metal-head") options.metal = true;
        else if (name == "--prefetch") options.prefetch = true;
        else if ((name == "--slots" || name == "--tokens") && i+1 < argc-1) {
            std::string_view arg(argv[++i]);
            auto end = arg.data()+arg.size();
            auto& value = name == "--slots" ? options.slots : options.tokens;
            auto [after, err] = std::from_chars(arg.data(), end, value);
            if (err != std::errc{} || after != end || !value)
                throw std::invalid_argument("Expected a positive count");
        } else throw std::invalid_argument("Unknown or incomplete option");
    }
    return options;
}

std::vector<unsigned> prompt(const Tokenizer& tokenizer, std::string_view text, bool raw) {
    if (text.empty()) throw std::invalid_argument("Empty prompt");
    if (raw) return tokenizer.encode(text);
    // Insert only template markers as special IDs. User-supplied marker
    // strings remain ordinary byte-pair text inside the user turn.
    std::vector<unsigned> ids;
    auto append = [&](std::string_view part) {
        auto tokens = tokenizer.encode(part);
        ids.insert(ids.end(), tokens.begin(), tokens.end());
    };
    ids.push_back(tokenizer.special("<|im_start|>"));
    append("user\n" + std::string(text));
    ids.push_back(tokenizer.special("<|im_end|>"));
    append("\n");
    ids.push_back(tokenizer.special("<|im_start|>"));
    append("assistant\n");
    ids.push_back(tokenizer.special("<think>"));
    append("\n\n");
    ids.push_back(tokenizer.special("</think>"));
    append("\n\n");
    return ids;
}

unsigned choose(const Vec& logits) {
    if (!std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("Nonfinite model output");
    return std::max_element(logits.begin(), logits.end()) - logits.begin();
}
}

int main(int argc, char** argv) try {
    if (argc < 3) {
        std::cerr << "Usage: spillway-run MODEL [--tokens N] [--slots N] [--raw] "
                     "[--prefetch] [--metal-head] [--ids] PROMPT\n";
        return 2;
    }
    const auto options = parse(argc, argv);
    ModelFile file(argv[1]);
    Tokenizer tokenizer(file);
    auto input = prompt(tokenizer, argv[argc-1], options.raw);
    if (input.empty() || input.size() + options.tokens - 1 > 128)
        throw std::invalid_argument("Prompt and generation exceed 128 model steps");
    // Keep file alive until the borrowed GPU buffer has been released.
    Qwen35::Head head;
    if (options.metal) head = make_metal_head(file.data("output.weight"));
    Qwen35 model(argv[1], options.slots, options.prefetch, std::move(head));
    Vec logits;
    for (auto id : input) logits = model.step(id);
    if (options.ids) std::cout << '[';
    for (unsigned i = 0; i < options.tokens; ++i) {
        const auto next = choose(logits);
        if (tokenizer.stop(next)) break;
        if (options.ids) {
            if (i) std::cout << ',';
            std::cout << next;
        } else {
            // Leave UTF-8 intact while filtering terminal escape and C0 controls.
            for (unsigned char c : tokenizer.decode(next))
                if ((c >= 32 && c != 127) || c == '\n' || c == '\t') std::cout.put(char(c));
            std::cout.flush();
        }
        if (i+1 < options.tokens) logits = model.step(next);
    }
    if (options.ids) std::cout << ']';
    std::cout << '\n';
    return std::cout ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
