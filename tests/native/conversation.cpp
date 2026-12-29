#include "conversation.hpp"
#include <stdexcept>

using namespace spillway;

struct ToyModel {
    std::vector<unsigned> seen;
    unsigned projections = 0;
    void ingest(unsigned id) { seen.push_back(id); }
    Vec step(unsigned id) {
        ++projections;
        seen.push_back(id);
        Vec logits(32);
        logits.at(id+1) = 1;
        return logits;
    }
};

int main() {
    ToyModel model;
    Conversation chat(2048, 30, 31);
    std::vector<unsigned> output;
    auto emit = [&](unsigned token) { output.push_back(token); };
    chat.respond(model, {1, 2}, 2, emit);
    if (output != std::vector<unsigned>{3, 4} || chat.position() != 3) return 1;
    chat.respond(model, {5, 28}, 8, emit);
    if (output != std::vector<unsigned>{3, 4, 29} ||
        model.seen != std::vector<unsigned>{1,2,3,4,30,5,28,29}) return 1;
    chat.respond(model, {10}, 1, emit);
    if (model.projections != 5) return 1;
    if (model.seen[8] != 30 || model.seen[9] != 10) return 1;

    Conversation limit(2048, 30, 31);
    limit.respond(model, std::vector<unsigned>(2048, 1), 1, emit);
    if (model.projections != 6) return 1;
    if (limit.position() != 2048) return 1;
    auto before = model.seen;
    try {
        limit.respond(model, {1}, 1, emit);
        return 1;
    } catch (const std::length_error&) {}
    if (model.seen != before) return 1;
    return 0;
}
