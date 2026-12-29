#pragma once
#include "gguf.hpp"
#include <array>
#include <string>
#include <unordered_map>

namespace spillway {

// The vocabulary and merge keys are views into the immutable model mapping.
class Tokenizer {
public:
    explicit Tokenizer(const ModelFile& file);
    std::vector<unsigned> encode(std::string_view text) const;
    std::vector<unsigned> turn(std::string_view text, bool follow_up) const;
    std::string decode(unsigned id) const;
    unsigned special(std::string_view symbol) const { return ids_.at(symbol); }
    bool stop(unsigned id) const;
private:
    void merge(std::string_view word, std::vector<unsigned>& ids) const;
    std::vector<std::string_view> pieces_;
    std::unordered_map<std::string_view, unsigned> ids_, ranks_;
    std::array<std::string, 256> encoded_;
    std::unordered_map<std::string, char> decoded_;
};

} // namespace spillway
