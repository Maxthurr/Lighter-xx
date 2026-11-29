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

        Storage(const Storage&) = default;
        Storage& operator=(const Storage&) = default;

        Storage(Storage&&) = default;
        Storage& operator=(Storage&&) = default;

        ~Storage() = default;

        std::size_t size() const noexcept { return size_; }
        Device device() const noexcept { return device_; }
        void* data() noexcept { return ptr_.get(); }
        const void* data() const noexcept { return ptr_.get(); }
        bool empty() const noexcept { return size_ == 0; }
        std::size_t use_count() const noexcept { return ptr_.use_count(); }

        void swap(Storage& other) noexcept;
        void reset() noexcept;

        static Storage copy(const Storage& other);

    private:
        std::size_t size_;
        Device device_;
        std::shared_ptr<void> ptr_;
    };
} // namespace lighter::memory
