#include "allocator.cuh"

#include <cuda_runtime.h>
#include <new>

namespace lighter::memory::cuda
{
    // TODO Would be better to use Aync functions and streams to avoid
    // TODO synchronization overhead
    void* CUDAAllocator::allocate(std::size_t size) const
    {
        if (size == 0)
            return nullptr;

        void* ptr = nullptr;
        cudaError_t err = cudaMalloc(&ptr, size);
        if (err != cudaSuccess)
            throw std::bad_alloc();

        return ptr;
    }

    void CUDAAllocator::deallocate(void* ptr) const noexcept
    {
        cudaFree(ptr);
    }
} // namespace lighter::memory::cuda
