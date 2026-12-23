#include "backends/cuda/allocator.cuh"

#include <gtest/gtest.h>
#include <lighter/core/device.hpp>

#ifdef LIGHTER_ENABLE_CUDA
#include <cuda_runtime.h>

namespace
{
    bool cudaDeviceAvailable()
    {
        int count = 0;
        return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
    }
} // namespace

TEST(CUDAAllocatorTest, ZeroSizeReturnsNull)
{
    if (!cudaDeviceAvailable())
        GTEST_SKIP() << "No CUDA device available";

    auto& allocator = lighter::memory::cuda::CUDAAllocator::instance();
    EXPECT_EQ(allocator.allocate(0), nullptr);
}

TEST(CUDAAllocatorTest, SingletonInstanceIsStable)
{
    if (!cudaDeviceAvailable())
        GTEST_SKIP() << "No CUDA device available";

    auto& first = lighter::memory::cuda::CUDAAllocator::instance();
    auto& second = lighter::memory::cuda::CUDAAllocator::instance();
    EXPECT_EQ(&first, &second);
}

TEST(CUDAAllocatorTest, AllocateAndDeallocateMemory)
{
    if (!cudaDeviceAvailable())
        GTEST_SKIP() << "No CUDA device available";

    auto& allocator = lighter::memory::cuda::CUDAAllocator::instance();
    void* ptr = allocator.allocate(128);
    ASSERT_NE(ptr, nullptr);
    allocator.deallocate(ptr);
}

#endif
