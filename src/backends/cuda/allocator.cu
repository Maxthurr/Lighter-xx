#include "allocator.cuh"

#include <cuda_runtime.h>
#include <lighter/backend/cuda/availability.hpp>
#include <new>
#include <stdexcept>

namespace lighter::memory::cuda
{
    namespace
    {
        bool cuda_device_available()
        {
            static const bool available = lighter::cuda::is_available();
            return available;
        }
    } // namespace

    // TODO Would be better to use Aync functions and streams to avoid
    // TODO synchronization overhead
    void* CUDAAllocator::allocate(std::size_t size) const
    {
        if (size == 0)
            return nullptr;

        if (!cuda_device_available())
            throw std::runtime_error("CUDA is unavailable on this device.");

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
