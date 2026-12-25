#pragma once

#include <cstddef>

namespace lighter::cpu::constants
{
    inline constexpr std::size_t strided_copy_grain_size = 32768;
    inline constexpr std::size_t binary_elementwise_grain_size = 1024;
    inline constexpr std::size_t unary_elementwise_grain_size = 1024;
    inline constexpr std::size_t random_block_grain_size = 1024;
    inline constexpr std::size_t matmul_tile_size = 64;
    inline constexpr std::size_t matmul_mr = 4;
    inline constexpr std::size_t matmul_nr = 16;
    inline constexpr std::size_t matmul_parallel_threshold_ops =
        64ULL * 64 * 64;
    inline constexpr std::size_t matmul_tiled_rhs_threshold_bytes =
        24ULL * 1024 * 1024;
} // namespace lighter::cpu::constants
