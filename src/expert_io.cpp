#include "expert_io.hpp"
#include "parallel.hpp"
#include <algorithm>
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
    if (fstat(fd_, &info) != 0 || (backing != Backing::mapped && fcntl(fd_, F_NOCACHE, 1) != 0)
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

std::span<const std::byte> DirectFile::read_pages(std::size_t offset, std::size_t length,
                                                  std::span<std::byte> storage) const {
    if (offset > size_ || length > size_ - offset)
        throw std::runtime_error("Read past checkpoint end");
    // Whole-page transfers avoid unaligned I/O. Clip the final page to EOF
    // and expose only the original GGUF bytes to the matrix kernel.
    const auto lead = offset % page;
    const auto start = offset - lead;
    const auto bytes = std::min(size_ - start, ((lead + length + page - 1) / page) * page);
    if (!length || bytes > storage.size() || reinterpret_cast<std::uintptr_t>(storage.data()) % page)
        throw std::invalid_argument("Invalid page buffer");
    read(start, storage.first(bytes));
    return storage.subspan(lead, length);
}

ExpertReader::ExpertReader(const std::filesystem::path& path, Backing backing) : file_(path, backing) {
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

ExpertWeights ExpertRead::weights() const {
    if (padded) return *padded;
    if (mapped) return {mapped->gate.bytes(), mapped->up.bytes(), mapped->down.bytes()};
    if (slot.size() != ExpertReader::slot_bytes) throw std::logic_error("Unfilled expert slot");
    constexpr auto stride = ExpertReader::gate_bytes;
    return {slot.first(stride), slot.subspan(stride, stride), slot.last(ExpertReader::down_bytes)};
}

void ExpertReader::read(const ExpertRead& request, bool split) const {
    auto [layer, id, slot, mapped, padded] = request;
    const auto required = padded ? padded_bytes : slot_bytes;
    if (layer >= offsets_.size() || id >= 256 || (mapped ? padded || !slot.empty() : slot.size() != required))
        throw std::invalid_argument("Invalid expert read");
    const auto& base = offsets_[layer];
    auto gate = base.gate + id*gate_bytes;
    auto up = base.up + id*gate_bytes;
    auto down = base.down + id*down_bytes;
    if (mapped) {
        file_.map(gate, gate_bytes, mapped->gate);
        file_.map(up, gate_bytes, mapped->up);
        file_.map(down, down_bytes, mapped->down);
    } else if (padded) {
        // Projection starts are independent. Leave one extra page per
        // projection so the next read cannot overwrite its neighbor.
        constexpr auto stride = gate_bytes + DirectFile::page;
        *padded = {file_.read_pages(gate, gate_bytes, slot.first(stride)),
                   file_.read_pages(up, gate_bytes, slot.subspan(stride, stride)),
                   file_.read_pages(down, down_bytes, slot.subspan(2 * stride))};
    } else {
        auto fetch = [&](unsigned part) {
            if (part == 0) file_.read(gate, slot.first(gate_bytes));
            if (part == 1) file_.read(up, slot.subspan(gate_bytes, gate_bytes));
            if (part == 2) file_.read(down, slot.last(down_bytes));
        };
        // The three projections occupy disjoint ranges. Join all writes
        // before returning the slot, even if one of the reads failed.
        if (split) parallel_eight(3, fetch);
        else for (unsigned part = 0; part < 3; ++part) fetch(part);
    }
}

} // namespace spillway
