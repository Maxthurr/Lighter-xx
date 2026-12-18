#pragma once

#include <cstddef>
#include <lighter/core/device.hpp>
#include <lighter/memory/allocator.hpp>
#include <memory>

namespace lighter::memory
{
    /**
     * @brief Owns a device allocation measured in bytes.
     *
     * Copying a Storage shares its allocation. Use @ref copy() to create
     * independent storage.
     */
    class Storage
    {
    public:
        /**
         * @brief Allocates storage on the requested device.
         * @param size Allocation size in bytes.
         * @param device Device on which to allocate.
         */
        Storage(std::size_t size, Device device = Device::CPU);

        Storage(const Storage&) = default;
        Storage& operator=(const Storage&) = default;

        Storage(Storage&&) = default;
        Storage& operator=(Storage&&) = default;

        ~Storage() = default;

        /** @brief Returns the allocation size in bytes. */
        std::size_t size() const noexcept { return size_; }
        /** @brief Returns the device that owns the allocation. */
        Device device() const noexcept { return device_; }
        /**
         * @brief Returns the base pointer to the allocation.
         *
         * The pointer addresses memory on the device returned by @ref device().
         */
        void* data() noexcept { return ptr_.get(); }
        /** @brief Const overload of @ref data(). */
        const void* data() const noexcept { return ptr_.get(); }
        /** @brief Reports whether the allocation size is zero. */
        bool empty() const noexcept { return size_ == 0; }
        /**
         * @brief Returns the number of @ref Storage objects sharing this
         * allocation.
         *
         * The count includes this object.
         */
        std::size_t use_count() const noexcept { return ptr_.use_count(); }

        /** @brief Exchanges allocation, size, and device with another object.
         */
        void swap(Storage& other) noexcept;
        /**
         * @brief Releases this object's ownership of its allocation.
         *
         * Resets the size to zero and the device to @ref Device::CPU. Other
         * @ref Storage objects sharing the allocation keep it alive.
         */
        void reset() noexcept;

        /**
         * @brief Creates an independent allocation with the same bytes and
         * device.
         * @param other Storage to copy.
         */
        static Storage copy(const Storage& other);

    private:
        std::size_t size_;
        Device device_;
        std::shared_ptr<void> ptr_;
    };
} // namespace lighter::memory
