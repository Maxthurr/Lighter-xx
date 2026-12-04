#pragma once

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
} // namespace lighter::cuda
