#pragma once

#include <lighter/memory/allocator.hpp>

namespace lighter::memory::cpu
{
    class CPUAllocator final : public Allocator
    {
    public:
        CPUAllocator() = default;
        ~CPUAllocator() override = default;

        void* allocate(std::size_t size) const override;
        void deallocate(void* ptr) const noexcept override;

        static CPUAllocator& instance()
        {
            static CPUAllocator allocator;
            return allocator;
        }
    };
} // namespace lighter::memory::cpu
