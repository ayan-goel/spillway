#pragma once

#include "expert_io.hpp"
#include <dispatch/dispatch.h>
#include <exception>

namespace spillway {

// One batch covers only the current layer. A task copies its destination
// span, so promoting the slot never races a worker reading slot metadata.
class Prefetch {
public:
    static constexpr unsigned limit = 4;

    explicit Prefetch(const ExpertReader& reader) : reader_(reader) {}
    Prefetch(const Prefetch&) = delete;
    Prefetch& operator=(const Prefetch&) = delete;
    ~Prefetch() {
        // An exception during attention may bypass the normal join.
        for (auto group : groups_) {
            dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
            dispatch_release(group);
        }
    }

    void enqueue(const ExpertRead& request) {
        if (size_ >= limit) throw std::logic_error("Prediction batch full");
        const auto index = size_++;
        auto& job = jobs_[index];
        job = {&reader_, request, nullptr};
        dispatch_group_async_f(groups_[index], dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                               &job, [](void* context) noexcept {
            auto& current = *static_cast<Job*>(context);
            try { current.reader->read(current.request); }
            catch (...) { current.error = std::current_exception(); }
        });
    }

    unsigned find(unsigned layer, unsigned id) const {
        for (unsigned i = 0; i < size_; ++i) {
            auto& r = jobs_[i].request;
            if (r.layer == layer && r.expert == id) return i;
        }
        return limit;
    }

    void wait_for(unsigned index) const {
        if (index >= size_) throw std::logic_error("Missing prefetch");
        dispatch_group_wait(groups_[index], DISPATCH_TIME_FOREVER);
        if (jobs_[index].error) std::rethrow_exception(jobs_[index].error);
    }

    void join() {
        // Even unused predictions own their buffers until the read finishes.
        for (unsigned i = 0; i < size_; ++i) wait_for(i);
        size_ = 0;
    }
    unsigned size() const { return size_; }

private:
    struct Job {
        const ExpertReader* reader;
        ExpertRead request;
        std::exception_ptr error;
    };
    const ExpertReader& reader_;
    std::array<Job, limit> jobs_{};
    // Independent completion allows each consumer to wait only on its slot.
    std::array<dispatch_group_t, limit> groups_ = [] {
        std::array<dispatch_group_t, limit> result;
        for (auto& group : result) group = dispatch_group_create();
        return result;
    }();
    unsigned size_ = 0;
};

} // namespace spillway
