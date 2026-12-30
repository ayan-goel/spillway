#include "qwen35.hpp"
#include "conversation.hpp"
#include "tokenizer.hpp"
#include "metal.hpp"
#include <charconv>
#include <iostream>

namespace {
using namespace spillway;

struct Options {
    unsigned tokens = 32, slots = 384;
    bool raw = false, ids = false, prefetch = false, metal = false;
    Qwen35::Schedule schedule = Qwen35::Schedule::barrier;
};

Options parse(int argc, char** argv) {
    Options options;
    for (int i = 2; i < argc-1; ++i) {
        std::string_view name(argv[i]);
        if (name == "--raw") options.raw = true;
        else if (name == "--ids") options.ids = true;
        else if (name == "--metal-head") options.metal = true;
        else if (name == "--overlap") options.schedule = Qwen35::Schedule::overlap;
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

void reply(Qwen35& model, const Tokenizer& vocab, Conversation& chat,
           const Options& options, std::string_view text) {
    const auto input = options.raw ? vocab.encode(text) : vocab.turn(text, chat.position() != 0);
    bool started = false;
    chat.respond(model, input, options.tokens, [&](unsigned next) {
        if (options.ids) {
            std::cout << (started ? ',' : '[') << next;
        } else {
            // Keep UTF-8 intact while filtering escape and C0 terminal controls.
            for (unsigned char c : vocab.decode(next))
                if ((c >= 32 && c != 127) || c == '\n' || c == '\t') std::cout.put(char(c));
            std::cout.flush();
        }
        started = true;
    });
    if (options.ids) std::cout << (started ? "]" : "[]");
    std::cout << std::endl;
}
}

int main(int argc, char** argv) try {
    if (argc < 3) {
        std::cerr << "Usage: spillway-run MODEL [--tokens N] [--slots N] [--raw] "
                     "[--prefetch] [--metal-head] [--overlap] [--ids] PROMPT|--interactive\n";
        return 2;
    }
    const auto options = parse(argc, argv);
    ModelFile file(argv[1]);
    Tokenizer tokenizer(file);
    const bool interactive = std::string_view(argv[argc-1]) == "--interactive";
    if (interactive && options.raw) throw std::invalid_argument("Interactive mode uses chat formatting");
    // Keep file alive until the borrowed GPU buffer has been released.
    Qwen35::Head head;
    if (options.metal) head = make_metal_head(file.data("output.weight"));
    Qwen35 model(argv[1], options.slots, options.prefetch, std::move(head),
                 Retention::lru, options.schedule);
    Conversation chat(Qwen35::capacity, tokenizer.special("<|im_end|>"), tokenizer.special("<|endoftext|>"));
    if (!interactive) {
        reply(model, tokenizer, chat, options, argv[argc-1]);
    } else {
        std::string text;
        while (std::getline(std::cin, text)) {
            if (text == "/quit") break;
            if (text == "/reset") {
                model.reset();
                chat = Conversation(Qwen35::capacity, tokenizer.special("<|im_end|>"),
                                    tokenizer.special("<|endoftext|>"));
            } else if (!text.empty()) {
                try {
                    reply(model, tokenizer, chat, options, text);
                } catch (const std::length_error& error) {
                    // No state was consumed by an oversized turn. Preserve
                    // the conversation so the user can shorten it or reset.
                    std::cerr << error.what() << ". Shorten the input or type /reset.\n";
                }
            }
        }
    }
    return std::cout ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
