#pragma once

#include <cstddef>
#include <lighter/core/device.hpp>

namespace lighter::memory
{
    class Allocator
    {
    public:
        virtual ~Allocator() = default;

        virtual void* allocate(std::size_t size) = 0;
        virtual void deallocate(void* ptr) noexcept = 0;

        static Allocator& instance(DeviceType::Type device_type);
    };
} // namespace lighter::memory
