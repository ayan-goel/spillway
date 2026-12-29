#pragma once
#include <array>
#include <dispatch/dispatch.h>
#include <exception>
#include <stdexcept>

namespace spillway {

template<class F>
void parallel_eight(std::size_t count, F task) {
    if (count > 8) throw std::invalid_argument("Expected at most eight routed tasks");
    if (!count) return;
    if (count == 1) { task(0); return; }
    struct Work {
        F& task;
        std::array<std::exception_ptr, 8> errors{};
    } work{task};
    // Do not throw through a dispatch callback or abandon writers still using
    // a slot. The synchronous join makes the first error safe to rethrow.
    dispatch_apply_f(count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &work,
        [](void* opaque, std::size_t index) noexcept {
            auto& batch = *static_cast<Work*>(opaque);
            try { batch.task(index); }
            catch (...) { batch.errors[index] = std::current_exception(); }
        });
    for (auto& e : work.errors) if (e) std::rethrow_exception(e);
}

} // namespace spillway
