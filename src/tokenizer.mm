#import <Foundation/Foundation.h>
#include "tokenizer.hpp"
#include "gguf_reader.hpp"
#include <stdexcept>

namespace spillway {

Tokenizer::Tokenizer(const ModelFile& file) {
    if (file.architecture() != "qwen35moe") throw std::invalid_argument("Expected Qwen3.5 GGUF");
    // Index the optional vocabulary only for text input. Tensor and timing
    // tools do not need to retain half a million strings.
    detail::Reader reader(file.mapping());
    reader.take(16);
    const auto entries = reader.read<std::uint64_t>();
    bool supported = false;
    for (std::size_t i = 0; i < entries; ++i) {
        auto key = reader.string();
        auto type = reader.read<std::uint32_t>();
        if (key == "tokenizer.ggml.pre" && type == 8) {
            supported = reader.string() == "qwen35";
        } else if (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges") {
            if (type != 9 || reader.read<std::uint32_t>() != 8)
                throw std::invalid_argument("Expected a GGUF string list");
            const auto count = reader.read<std::uint64_t>();
            const bool tokens = key == "tokenizer.ggml.tokens";
            if (count != (tokens ? 248320 : 247587)) throw std::invalid_argument("Unknown vocabulary");
            auto& map = tokens ? ids_ : ranks_;
            map.reserve(count);
            for (unsigned j = 0; j < count; ++j) {
                auto piece = reader.string();
                if (!map.emplace(piece, j).second) throw std::invalid_argument("Duplicate vocabulary entry");
                if (tokens) pieces_.push_back(piece);
            }
        } else reader.skip(type);
    }
    if (!supported || pieces_.empty() || ranks_.empty())
        throw std::invalid_argument("Missing Qwen3.5 vocabulary");

    // GPT-style byte encoding maps spaces and nonprinting bytes to printable
    // Unicode symbols before byte-pair merging. Each fits in one or two UTF-8 bytes.
    unsigned mapped = 256;
    for (unsigned i = 0; i < 256; ++i) {
        bool literal = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174;
        auto c = literal ? i : mapped++;
        if (c < 128) encoded_[i] += char(c);
        else {
            encoded_[i] += char(0xc0 | (c >> 6));
            encoded_[i] += char(0x80 | (c & 63));
        }
        decoded_.emplace(encoded_[i], static_cast<char>(i));
    }
}

void Tokenizer::merge(std::string_view word, std::vector<unsigned>& ids) const {
    std::vector<std::string> parts;
    for (unsigned char c : word) parts.push_back(encoded_[c]);
    // Always merge the leftmost occurrence of the best-ranked pair. Token IDs
    // alone cannot determine merge priority for this checkpoint.
    while (parts.size() > 1) {
        unsigned best = ranks_.size();
        std::size_t pos = 0;
        for (std::size_t i = 1; i < parts.size(); ++i) {
            auto found = ranks_.find(parts[i-1] + " " + parts[i]);
            if (found != ranks_.end() && found->second < best) {
                pos = i;
                best = found->second;
            }
        }
        if (!pos) break;
        parts[pos-1] += parts[pos];
        parts.erase(parts.begin()+pos);
    }
    for (auto& part : parts) ids.push_back(ids_.at(part));
}

std::vector<unsigned> Tokenizer::encode(std::string_view text) const {
    // This short-context interface bounds the quadratic merge scan for long
    // unbroken inputs. The decoder separately checks the final token budget.
    if (text.size() > 4096) throw std::invalid_argument("Prompt exceeds 4096 bytes");
    @autoreleasepool {
        NSString* source = [[NSString alloc] initWithBytes:text.data() length:text.size()
                                                   encoding:NSUTF8StringEncoding];
        if (!source) throw std::invalid_argument("Expected UTF-8 input");
        NSString* pattern = @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
        auto regex = [NSRegularExpression regularExpressionWithPattern:pattern options:0 error:nullptr];
        if (!regex) throw std::runtime_error("Invalid Qwen split pattern");
        std::vector<unsigned> ids;
        for (NSTextCheckingResult* match in [regex matchesInString:source options:0
                                                    range:NSMakeRange(0, source.length)]) {
            NSData* data = [[source substringWithRange:match.range] dataUsingEncoding:NSUTF8StringEncoding];
            merge({static_cast<const char*>(data.bytes), data.length}, ids);
        }
        return ids;
    }
}

std::string Tokenizer::decode(unsigned id) const {
    auto text = pieces_.at(id);
    std::string bytes;
    while (!text.empty()) {
        std::size_t n = static_cast<unsigned char>(text.front()) < 128 ? 1 : 2;
        bytes += decoded_.at(std::string(text.substr(0, n)));
        text.remove_prefix(n);
    }
    return bytes;
}

std::vector<unsigned> Tokenizer::turn(std::string_view text, bool follow_up) const {
    if (text.empty()) throw std::invalid_argument("Empty prompt");
    // Insert only template markers as special IDs. User-supplied marker
    // strings remain ordinary byte-pair text inside the user turn.
    std::vector<unsigned> ids;
    auto append = [&](std::string_view part) {
        auto tokens = encode(part);
        ids.insert(ids.end(), tokens.begin(), tokens.end());
    };
    if (follow_up) append("\n");
    ids.push_back(special("<|im_start|>"));
    append("user\n" + std::string(text));
    ids.push_back(special("<|im_end|>"));
    append("\n");
    ids.push_back(special("<|im_start|>"));
    append("assistant\n");
    ids.push_back(special("<think>"));
    append("\n\n");
    ids.push_back(special("</think>"));
    append("\n\n");
    return ids;
}

bool Tokenizer::stop(unsigned id) const {
    return id == special("<|im_end|>") || id == special("<|endoftext|>");
}

} // namespace spillway
