#include "zero_memory.cuh"

#include <cstddef>
#include <cuda_runtime.h>
#include <stdexcept>

namespace lighter::memory::cuda
{
    void zero_memory(void* src, std::size_t bytes)
    {
        cudaError_t err = cudaMemset(src, 0, bytes);
        if (err != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(err));
    }
} // namespace lighter::memory::cuda
