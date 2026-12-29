#include "gguf.hpp"
#include "gguf_reader.hpp"

#include <algorithm>
#include <set>

namespace spillway {
namespace {

using detail::Reader;
using detail::product;

std::size_t tensor_size(std::uint32_t type, const std::vector<std::uint64_t>& shape) {
    // Encoded block sizes include scales. Only complete blocks along the
    // innermost dimension have a well-defined row stride for these formats.
    struct Format { std::size_t elements, bytes; };
    const auto format = [type]() -> Format {
        switch (type) {
            case 0:  return {1, 4};     // F32
            case 8:  return {32, 34};   // Q8_0
            case 12: return {256, 144}; // Q4_K
            case 13: return {256, 176}; // Q5_K
            case 14: return {256, 210}; // Q6_K
            default: throw std::runtime_error("Unsupported GGML type");
        }
    }();
    if (shape[0] % format.elements) throw std::runtime_error("Partial quantization block");
    auto size = product(shape[0] / format.elements, format.bytes);
    for (std::size_t i = 1; i < shape.size(); ++i) size = product(size, shape[i]);
    return size;
}

Tensor read_tensor(Reader& reader) {
    Tensor tensor{};
    tensor.name = reader.string();
    auto rank = reader.read<std::uint32_t>();
    if (tensor.name.empty() || tensor.name.size() > 64 || rank == 0 || rank > 4)
        throw std::runtime_error("Invalid tensor descriptor");
    for (std::uint32_t i = 0; i < rank; ++i) {
        auto dim = reader.read<std::uint64_t>();
        if (!dim) throw std::runtime_error("Empty tensor axis");
        tensor.shape.push_back(dim);
    }
    tensor.type = reader.read<std::uint32_t>();
    tensor.offset = reader.read<std::uint64_t>();
    tensor.size = tensor_size(tensor.type, tensor.shape);
    return tensor;
}

} // namespace

ModelFile::ModelFile(const std::filesystem::path& path) : file_(path) {
    Reader reader(file_.bytes());
    if (reader.read<std::uint32_t>() != 0x46554747 || reader.read<std::uint32_t>() != 3)
        throw std::runtime_error("Expected little-endian GGUF v3");
    const auto count = reader.read<std::uint64_t>();
    const auto metadata = reader.read<std::uint64_t>();
    // Bound directory allocations independently of the potentially huge weight file.
    if (!count || count > 65536 || metadata > 65536)
        throw std::runtime_error("Unsupported GGUF directory size");

    std::set<std::string_view> keys;
    std::size_t alignment = 32;
    for (std::size_t i = 0; i < metadata; ++i) {
        const auto key = reader.string();
        if (!keys.insert(key).second) throw std::runtime_error("Duplicate metadata key");
        auto type = reader.read<std::uint32_t>();
        if (key == "general.alignment" && type != 4)
            throw std::runtime_error("Expected uint32 alignment");
        if (type == 4) {
            auto value = reader.read<std::uint32_t>();
            integers_.emplace(key, value);
            if (key == "general.alignment") alignment = value;
        } else if (type == 6) {
            numbers_.emplace(key, reader.read<float>());
        } else if (type == 8 && key == "general.architecture") {
            architecture_ = reader.string();
        } else {
            reader.skip(type);
        }
    }
    if (architecture_.empty() || !std::has_single_bit(alignment))
        throw std::runtime_error("Invalid architecture or alignment");

    for (std::size_t i = 0; i < count; ++i) tensors_.push_back(read_tensor(reader));
    reader.take((alignment - reader.position() % alignment) % alignment);
    auto start = reader.position();
    // GGUF offsets are relative to the payload. Sorting permits out-of-order
    // descriptors while rejecting aliasing before any tensor view is exposed.
    std::sort(tensors_.begin(), tensors_.end(), [](auto& a, auto& b) { return a.offset < b.offset; });
    std::size_t previous_end = 0;
    const auto available = file_.bytes().size() - start;
    for (std::size_t i = 0; i < count; ++i) {
        auto& t = tensors_[i];
        if (t.offset % alignment || t.offset < previous_end || t.offset > available ||
            t.size > available - t.offset || !index_.emplace(t.name, i).second)
            throw std::runtime_error("Invalid tensor name or byte range");
        previous_end = t.offset + t.size;
        t.offset += start;
    }
}

std::span<const std::byte> ModelFile::data(std::string_view name) const {
    const auto& t = tensor(name);
    return file_.bytes().subspan(t.offset, t.size);
}

} // namespace spillway
