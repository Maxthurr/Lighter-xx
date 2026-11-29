#include <lighter/core/device.hpp>
#include <lighter/memory/allocator.hpp>

#include "backends/cpu/allocator.hpp"

#include <gtest/gtest.h>

TEST(CPUAllocatorTest, AllocateZeroReturnsNull)
{
    auto& allocator = lighter::memory::cpu::CPUAllocator::instance();
    EXPECT_EQ(allocator.allocate(0), nullptr);
}

TEST(CPUAllocatorTest, AllocateAndDeallocateMemory)
{
    auto& allocator = lighter::memory::cpu::CPUAllocator::instance();
    void* ptr = allocator.allocate(128);
    ASSERT_NE(ptr, nullptr);

    *static_cast<unsigned char*>(ptr) = 0x5A;
    EXPECT_EQ(*static_cast<unsigned char*>(ptr), 0x5A);

    allocator.deallocate(ptr);
}

TEST(CPUAllocatorTest, SingletonInstanceIsStable)
{
    auto& first = lighter::memory::cpu::CPUAllocator::instance();
    auto& second = lighter::memory::cpu::CPUAllocator::instance();
    EXPECT_EQ(&first, &second);
}

TEST(AllocatorDispatchTest, CPUDispatchReturnsCPUAllocator)
{
    auto& allocator = lighter::memory::Allocator::instance(lighter::Device::CPU);
    EXPECT_NE(&allocator, nullptr);
    EXPECT_EQ(
        &allocator,
        &lighter::memory::cpu::CPUAllocator::instance());
}

#ifndef LIGHTER_ENABLE_CUDA
TEST(AllocatorDispatchTest, CUDADispatchReportsDisabledSupport)
{
    EXPECT_THROW(
        lighter::memory::Allocator::instance(lighter::Device::CUDA),
        std::runtime_error);
}
#endif

TEST(AllocatorDispatchTest, InvalidDeviceThrows)
{
    EXPECT_THROW(
        lighter::memory::Allocator::instance(
            static_cast<lighter::Device>(-1)),
        std::invalid_argument);
}
