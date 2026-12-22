#pragma once

#include <cstddef>

namespace lighter::cpu::constants
{
    inline constexpr std::size_t strided_copy_grain_size = 32768;
    inline constexpr std::size_t binary_elementwise_grain_size = 1024;
    inline constexpr std::size_t unary_elementwise_grain_size = 1024;
} // namespace lighter::cpu::constants
