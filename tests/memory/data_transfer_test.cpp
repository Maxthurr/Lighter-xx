#include "memory/data_transfer.hpp"

#include <array>
#include <gtest/gtest.h>
#include <lighter/core/device.hpp>

#ifndef LIGHTER_ENABLE_CUDA
TEST(DataTransferTest, RejectsNonCPUTransferWhenCUDAIsDisabled)
{
    int source = 7;
    int destination = 0;

    EXPECT_THROW(lighter::memory::transfer_data(
                     &source, lighter::Device::CPU, &destination,
                     lighter::Device::CUDA, sizeof(source)),
                 std::runtime_error);
}
#endif

TEST(DataTransferTest, ZeroBytesIsNoOp)
{
    lighter::memory::transfer_data(nullptr, lighter::Device::CPU, nullptr,
                                   lighter::Device::CPU, 0);
}

TEST(DataTransferTest, CopiesBytesBetweenCPUBuffers)
{
    std::array<unsigned char, 5> source{1, 3, 5, 7, 9};
    std::array<unsigned char, 5> destination{};

    lighter::memory::transfer_data(source.data(), lighter::Device::CPU,
                                   destination.data(), lighter::Device::CPU,
                                   source.size());

    EXPECT_EQ(destination, source);
}

#ifdef LIGHTER_ENABLE_CUDA
#include <cuda_runtime.h>

namespace
{
    bool cudaTransferDeviceAvailable()
    {
        int count = 0;
        return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
    }
} // namespace

TEST(DataTransferTest, CopiesBetweenCUDADevices)
{
    if (!cudaTransferDeviceAvailable())
        GTEST_SKIP() << "No CUDA device available";

    int source = 123;
    void* device_source = nullptr;
    void* device_destination = nullptr;
    ASSERT_EQ(cudaMalloc(&device_source, sizeof(source)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&device_destination, sizeof(source)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device_source, &source, sizeof(source),
                         cudaMemcpyHostToDevice),
              cudaSuccess);

    lighter::memory::transfer_data(device_source, lighter::Device::CUDA,
                                   device_destination, lighter::Device::CUDA,
                                   sizeof(source));

    int destination = 0;
    ASSERT_EQ(cudaMemcpy(&destination, device_destination, sizeof(destination),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(destination, source);

    cudaFree(device_source);
    cudaFree(device_destination);
}

TEST(DataTransferTest, CopiesFromCPUToCUDA)
{
    if (!cudaTransferDeviceAvailable())
        GTEST_SKIP() << "No CUDA device available";

    std::array<int, 4> source{10, 20, 30, 40};
    void* device_destination = nullptr;
    ASSERT_EQ(cudaMalloc(&device_destination, source.size() * sizeof(int)),
              cudaSuccess);

    lighter::memory::transfer_data(source.data(), lighter::Device::CPU,
                                   device_destination, lighter::Device::CUDA,
                                   source.size() * sizeof(int));

    std::array<int, 4> destination{};
    ASSERT_EQ(cudaMemcpy(destination.data(), device_destination,
                         destination.size() * sizeof(int),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(destination, source);

    cudaFree(device_destination);
}

TEST(DataTransferTest, CopiesFromCUDAToCPU)
{
    if (!cudaTransferDeviceAvailable())
        GTEST_SKIP() << "No CUDA device available";

    std::array<int, 4> source{50, 60, 70, 80};
    void* device_source = nullptr;
    ASSERT_EQ(cudaMalloc(&device_source, source.size() * sizeof(int)),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(device_source, source.data(),
                         source.size() * sizeof(int), cudaMemcpyHostToDevice),
              cudaSuccess);

    std::array<int, 4> destination{};
    lighter::memory::transfer_data(device_source, lighter::Device::CUDA,
                                   destination.data(), lighter::Device::CPU,
                                   destination.size() * sizeof(int));
    EXPECT_EQ(destination, source);

    cudaFree(device_source);
}
#endif
