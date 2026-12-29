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
        dispatch_group_wait(group_, DISPATCH_TIME_FOREVER);
        dispatch_release(group_);
    }

    void enqueue(const ExpertRead& request) {
        if (size_ >= limit) throw std::logic_error("Prediction batch full");
        auto& job = jobs_[size_++];
        job = {&reader_, request, nullptr};
        dispatch_group_async_f(group_, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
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

    void join() {
        if (!size_) return;
        dispatch_group_wait(group_, DISPATCH_TIME_FOREVER);
        for (unsigned i = 0; i < size_; ++i)
            if (jobs_[i].error) std::rethrow_exception(jobs_[i].error);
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
    dispatch_group_t group_ = dispatch_group_create();
    unsigned size_ = 0;
};

} // namespace spillway
