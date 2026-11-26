#pragma once

#include <lighter/memory/allocator.hpp>

namespace lighter::memory::cpu
{
    class CPUAllocator : public Allocator
    {
    public:
        CPUAllocator() = default;
        ~CPUAllocator() override = default;

        void* allocate(std::size_t size) override;
        void deallocate(void* ptr) noexcept override;
    };
} // namespace lighter::memory::cpu
