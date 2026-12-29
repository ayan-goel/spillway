#pragma once

#include "math.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace spillway {

class Conversation {
public:
    Conversation(std::size_t capacity, unsigned turn_end, unsigned text_end)
        : capacity_(capacity), turn_end_(turn_end), text_end_(text_end) {}

    std::size_t position() const { return position_; }

    template<class Engine, class Emit>
    void respond(Engine& model, const std::vector<unsigned>& input, unsigned limit, Emit emit) {
        // Reserve the requested continuation before touching recurrent state.
        // Reject overflow instead of silently dropping the oldest user messages.
        const auto remaining = capacity_ - position_;
        if (input.empty() || !limit || tail_.size() > remaining ||
            input.size() > remaining - tail_.size() ||
            limit-1 > remaining - tail_.size() - input.size())
            throw std::length_error("Prompt and requested reply exceed the remaining context");

        // The caller already supplied these input IDs. Preserve every state
        // transition, but leave the vocabulary projection for sampling steps.
        auto ingest = [&](unsigned id) {
            model.ingest(id);
            ++position_;
        };
        for (unsigned id : tail_) ingest(id);
        tail_.clear();
        for (std::size_t i = 0; i + 1 < input.size(); ++i) ingest(input[i]);
        unsigned id = input.back();
        for (unsigned i = 0; i < limit; ++i) {
            auto logits = advance(model, id);
            if (logits.empty() || !std::all_of(logits.begin(), logits.end(),
                                               [](float x) { return std::isfinite(x); }))
                throw std::runtime_error("Invalid model output");
            const auto next = std::max_element(logits.begin(), logits.end()) - logits.begin();
            if (next == turn_end_ || next == text_end_) {
                tail_.push_back(turn_end_);
                return;
            }
            id = static_cast<unsigned>(next);
            emit(id);
        }
        // At the length cap the last visible token was predicted but never
        // consumed. Process it and the turn delimiter exactly once on follow-up.
        tail_ = {id, turn_end_};
    }

private:
    template<class Engine>
    auto advance(Engine& model, unsigned id) {
        auto logits = model.step(id);
        ++position_;
        return logits;
    }

    std::size_t capacity_, position_ = 0;
    unsigned turn_end_, text_end_;
    std::vector<unsigned> tail_;
};

} // namespace spillway
