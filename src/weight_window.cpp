#include "expert_io.hpp"

#include <cerrno>
#include <system_error>
#include <sys/mman.h>
#include <unistd.h>

namespace spillway {

void WeightWindow::release() {
    if (length_) munmap(base_, length_);
    view_ = {};
    base_ = nullptr;
    length_ = 0;
}

WeightWindow::~WeightWindow() { release(); }

void DirectFile::map(std::size_t offset, std::size_t length, WeightWindow& window) const {
    // The page prefix is outside the projection. Expose exactly the range
    // checked here so neither padding nor an adjacent expert reaches matvec.
    if (!length || offset > size_ || length > size_ - offset)
        throw std::runtime_error("Map outside checkpoint");
    const auto prefix = offset % getpagesize();
    const auto extent = prefix + length;
    window.release();
    auto base = mmap(nullptr, extent, PROT_READ, MAP_PRIVATE, fd_, offset-prefix);
    if (base == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "map expert");
    window.base_ = base;
    window.length_ = extent;
    window.view_ = {static_cast<const std::byte*>(base) + prefix, length};
    // Ask only for this projection. A hint does not pin pages or make
    // a logical cache hit evidence that the data is physically resident.
    int error = posix_madvise(base, extent, POSIX_MADV_WILLNEED);
    if (error) throw std::system_error(error, std::generic_category(), "prefetch expert");
}

} // namespace spillway
