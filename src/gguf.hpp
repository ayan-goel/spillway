#pragma once

#include "mapped_file.hpp"
#include <cstdint>
#include <map>
#include <string_view>
#include <vector>

namespace spillway {

struct Tensor {
    std::string_view name;
    std::vector<std::uint64_t> shape;
    std::uint32_t type;
    std::size_t offset;
    std::size_t size;
};

class ModelFile {
public:
    explicit ModelFile(const std::filesystem::path& path);
    std::span<const std::byte> mapping() const { return file_.bytes(); }
    std::string_view architecture() const { return architecture_; }
    const std::vector<Tensor>& tensors() const { return tensors_; }
    std::uint32_t integer(std::string_view key) const { return integers_.at(key); }
    float number(std::string_view key) const { return numbers_.at(key); }
    const Tensor& tensor(std::string_view name) const { return tensors_.at(index_.at(name)); }
    std::span<const std::byte> data(std::string_view name) const;

private:
    MappedFile file_;
    std::string_view architecture_;
    std::map<std::string_view, std::uint32_t> integers_;
    std::map<std::string_view, float> numbers_;
    std::vector<Tensor> tensors_;
    std::map<std::string_view, std::size_t> index_;
};

} // namespace spillway
