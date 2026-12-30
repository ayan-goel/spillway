#include "expert_io.hpp"
#include <cerrno>
#include <fcntl.h>
#include <stdexcept>
#include <system_error>
#include <sys/stat.h>
#include <unistd.h>

namespace spillway {

DirectFile::DirectFile(const std::filesystem::path& path, Backing backing) {
    fd_ = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd_ < 0) throw std::system_error(errno, std::generic_category(), "open");
    struct stat info{};
    // Private slots bypass the OS cache to avoid holding two copies.
    // Mapped windows depend on clean file pages that macOS can reclaim.
    if (fstat(fd_, &info) != 0 || (backing == Backing::direct && fcntl(fd_, F_NOCACHE, 1) != 0)
            || fcntl(fd_, F_RDAHEAD, 0) != 0) {
        const int error = errno;
        close(fd_);
        throw std::system_error(error, std::generic_category(), "SSD setup");
    }
    if (!S_ISREG(info.st_mode) || info.st_size <= 0) {
        close(fd_);
        throw std::runtime_error("Expected regular checkpoint file");
    }
    size_ = static_cast<std::size_t>(info.st_size);
}

DirectFile::~DirectFile() {
    close(fd_);
}

void DirectFile::read(std::size_t offset, std::span<std::byte> destination) const {
    // INVARIANT: never mark a slot ready after a partial read. A truncated
    // matrix would otherwise mix new weights with the previous slot occupant.
    if (offset > size_ || destination.size() > size_ - offset)
        throw std::runtime_error("Read past checkpoint end");
    while (!destination.empty()) {
        auto n = pread(fd_, destination.data(), destination.size(), static_cast<off_t>(offset));
        if (n == -1 && errno == EINTR) continue;
        if (n < 0) throw std::system_error(errno, std::generic_category(), "pread");
        if (!n) throw std::runtime_error("Unexpected end of checkpoint");
        destination = destination.subspan(n);
        offset += n;
    }
}

ExpertReader::ExpertReader(const std::filesystem::path& path) : file_(path) {
    ModelFile model(path);
    if (model.architecture() != "qwen35moe" || model.integer("qwen35moe.block_count") != 40)
        throw std::invalid_argument("Expected Qwen3.5-35B-A3B");
    for (unsigned layer = 0; layer < offsets_.size(); ++layer) {
        auto offset = [&](const char* part, bool down = false) {
            auto& t = model.tensor("blk." + std::to_string(layer) + ".ffn_" + part + "_exps.weight");
            std::vector<std::uint64_t> dims{2048, 512, 256};
            if (down) std::swap(dims[0], dims[1]);
            // Fixed offsets within a slot are valid only for the pinned mixed
            // Q4_K / Q5_K layout. Reject other quantizations before reading.
            if (t.type != (down ? 13u : 12u) || t.shape != dims ||
                t.size != 256 * (down ? down_bytes : gate_bytes))
                throw std::invalid_argument("Unexpected expert layout");
            return t.offset;
        };
        offsets_[layer] = {offset("gate"), offset("up"), offset("down", true)};
    }
}

void ExpertReader::read(const ExpertRead& request) const {
    auto [layer, id, slot] = request;
    if (layer >= offsets_.size() || id >= 256 || slot.size() != slot_bytes)
        throw std::invalid_argument("Invalid expert read");
    const auto& base = offsets_[layer];
    file_.read(base.gate + id*gate_bytes, slot.first(gate_bytes));
    file_.read(base.up + id*gate_bytes, slot.subspan(gate_bytes, gate_bytes));
    file_.read(base.down + id*down_bytes, slot.last(down_bytes));
}

} // namespace spillway
