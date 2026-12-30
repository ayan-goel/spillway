#pragma once
#include <array>
#include <chrono>
#include <cstdint>
#include <numeric>
#include <string_view>

namespace spillway {

enum class Stage { residual, forecast, attention, route, reads, experts, overlap, shared, output, count };
constexpr std::array<std::string_view, static_cast<unsigned>(Stage::count)> stage_names{
    "residual", "forecast", "attention", "route", "reads", "experts", "overlap", "shared", "output"
};

struct StepProfile {
    std::array<std::int64_t, stage_names.size()> ns{};

    void clear() { ns.fill(0); }
    void record(Stage stage, std::int64_t duration) { ns.at(static_cast<unsigned>(stage)) += duration; }
    auto time(Stage stage) const { return ns.at(static_cast<unsigned>(stage)); }
    auto total() const { return std::accumulate(ns.begin(), ns.end(), std::int64_t{0}); }
};

class StageClock {
    using Clock = std::chrono::steady_clock;
    StepProfile* profile_;
    Clock::time_point last_{};
public:
    explicit StageClock(StepProfile* profile) : profile_(profile) {
        if (profile_) {
            profile_->clear();
            last_ = Clock::now();
        }
    }
    // Adjacent intervals partition visible wall time. Asynchronous I/O that
    // overlaps attention cannot be counted again as exposed read latency.
    void mark(Stage stage) {
        if (!profile_) return;
        auto now = Clock::now();
        profile_->record(stage, std::chrono::duration_cast<std::chrono::nanoseconds>(now-last_).count());
        last_ = now;
    }
};

} // namespace spillway
