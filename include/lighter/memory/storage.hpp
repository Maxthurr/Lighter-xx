#pragma once

#include <cstddef>
#include <lighter/core/device.hpp>
#include <lighter/memory/allocator.hpp>
#include <memory>

namespace lighter::memory
{
    class Storage
    {
    public:
        Storage(std::size_t size, Device device = Device::CPU);
        ~Storage() = default;

        std::size_t size() const noexcept
        {
            return size_;
        }

        Device device() const noexcept
        {
            return device_;
        }

    private:
        std::size_t size_;
        Device device_;
        std::shared_ptr<void> ptr_;
    };
} // namespace lighter::memory
