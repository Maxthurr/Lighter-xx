#pragma once

#include <algorithm>
#include <cstddef>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace lighter::cuda
{
    inline void check_cuda_error(cudaError_t error, const char* operation)
    {
        if (error != cudaSuccess)
            throw std::runtime_error(std::string(operation) + ": " +
                                     cudaGetErrorString(error));
    }

    inline std::size_t get_block_count(std::size_t numel,
                                       std::size_t threads_per_block)
    {
        int device = 0;
        check_cuda_error(cudaGetDevice(&device), "Failed to get CUDA device");

        cudaDeviceProp properties{};
        check_cuda_error(cudaGetDeviceProperties(&properties, device),
                         "Failed to get CUDA device properties");

        const std::size_t max_grid_x =
            static_cast<std::size_t>(properties.maxGridSize[0]);
        const std::size_t required_blocks =
            numel / threads_per_block + (numel % threads_per_block != 0);
        return std::min(required_blocks, max_grid_x);
    }
} // namespace lighter::cuda
