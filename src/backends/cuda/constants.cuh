#pragma once

#include <cstddef>

namespace lighter::cuda::constants
{
    inline constexpr unsigned int strided_copy_threads_per_block = 128;
    inline constexpr unsigned int fill_memory_threads_per_block = 256;
    inline constexpr unsigned int operation_threads_per_block = 256;

    inline constexpr unsigned int matmul_tile_size = 16;

    // 64x64 register-tiled kernel (4x4 per thread, 256 threads/block)
    inline constexpr unsigned int matmul_bm_64 = 64;
    inline constexpr unsigned int matmul_bn_64 = 64;
    inline constexpr unsigned int matmul_bk_64 = 16;
    inline constexpr unsigned int matmul_tm_64 = 4;
    inline constexpr unsigned int matmul_tn_64 = 4;

    // 128x128 register-tiled kernel (8x8 per thread, 256 threads/block)
    inline constexpr unsigned int matmul_bm_128 = 128;
    inline constexpr unsigned int matmul_bn_128 = 128;
    inline constexpr unsigned int matmul_bk_128 = 8;
    inline constexpr unsigned int matmul_tm_128 = 8;
    inline constexpr unsigned int matmul_tn_128 = 8;

    // Minimum m and n to prefer the 128x128 float4 kernel over 64x64 float4
    inline constexpr std::size_t matmul_large_tile_threshold = 4096;
} // namespace lighter::cuda::constants
