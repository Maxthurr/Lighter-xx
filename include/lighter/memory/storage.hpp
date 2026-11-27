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
        Storage(std::size_t size, DeviceType::Type device_type_ = DeviceType::CPU);
        ~Storage() = default;

        std::size_t size() const noexcept
        {
            return size_;
        }

        DeviceType::Type device() const noexcept
        {
            return device_type_;
        }

    private:
        std::size_t size_;
        DeviceType::Type device_type_;
        std::shared_ptr<void> ptr_;
    };
} // namespace lighter::memory
