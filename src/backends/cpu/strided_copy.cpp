#include "strided_copy.hpp"

#include <cstddef>
#include <lighter/core/dtype.hpp>
#include <span>

namespace lighter::memory::cpu
{
    void strided_copy(const void* src, void* dst,
                      std::span<const std::size_t> shape,
                      std::span<const std::ptrdiff_t> src_strides,
                      std::size_t src_offset, DType dtype)
    {}
} // namespace lighter::memory::cpu
