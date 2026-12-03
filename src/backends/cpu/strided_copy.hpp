#pragma once

#include <cstddef>
#include <lighter/core/dtype.hpp>
#include <span>

namespace lighter::memory::cpu
{
    const std::size_t GRAIN_SIZE = 32768;

    void strided_copy(const void* src, void* dst,
                      std::span<const std::size_t> shape,
                      std::span<const std::ptrdiff_t> strides,
                      std::size_t src_offset, DType dtype);
} // namespace lighter::memory::cpu
