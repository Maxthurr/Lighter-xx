#pragma once

#include <cstddef>
#include <lighter/core/device.hpp>

namespace lighter::memory
{
    /**
     * @brief Interface for allocating and releasing memory on a device.
     *
     * Implementations are selected by @ref instance() for a given device.
     */
    class Allocator
    {
    public:
        virtual ~Allocator() = default;

        /**
         * @brief Allocates a block of memory.
         * @param size Number of bytes to allocate.
         * @return Pointer to the allocated memory, or null for a zero-size
         *         allocation if supported by the implementation.
         */
        virtual void* allocate(std::size_t size) const = 0;
        /** @brief Releases a block previously returned by @ref allocate(). */
        virtual void deallocate(void* ptr) const noexcept = 0;

        /**
         * @brief Returns the allocator associated with a device.
         * @param device @ref Device whose allocator is requested.
         * @throws std::invalid_argument If @p device is invalid.
         * @throws std::runtime_error If CUDA is requested but not enabled.
         */
        static Allocator& instance(Device device);
    };
} // namespace lighter::memory
