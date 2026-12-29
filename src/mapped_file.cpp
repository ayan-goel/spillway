#include "mapped_file.hpp"

#include <cerrno>
#include <fcntl.h>
#include <stdexcept>
#include <system_error>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace spillway {

MappedFile::MappedFile(const std::filesystem::path& path) {
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) throw std::system_error(errno, std::generic_category(), "open");

    struct stat info{};
    if (fstat(fd, &info) != 0) {
        const int error = errno;
        close(fd);
        throw std::system_error(error, std::generic_category(), "fstat");
    }
    if (!S_ISREG(info.st_mode) || info.st_size <= 0) {
        close(fd);
        throw std::runtime_error("Expected a nonempty regular file");
    }

    // Leave paging to the OS for inspection. Eager reads would touch the entire
    // checkpoint even when the caller needs only the metadata directory.
    size_ = static_cast<std::size_t>(info.st_size);
    void* data = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    const int error = errno;
    close(fd);
    if (data == MAP_FAILED) throw std::system_error(error, std::generic_category(), "mmap");
    base_ = static_cast<std::byte*>(data);
}

MappedFile::~MappedFile() {
    munmap(base_, size_);
}

} // namespace spillway
