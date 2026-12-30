#pragma once

#include <stdexcept>
#include <string_view>

namespace lighter
{
    /** @brief Device on which tensor data is stored or operations execute. */
    enum class Device
    {
        /** CPU memory and execution. */
        CPU,
        /** CUDA device memory and execution. */
        CUDA,
    };

    namespace device
    {
        /**
         * @brief Returns the lowercase name of a device.
         * @param device Device to name.
         * @return `"cpu"` or `"cuda"`.
         * @throws std::invalid_argument If @p device is not a valid value.
         */
        [[nodiscard]] static constexpr std::string_view name(Device device)
        {
            switch (device)
            {
            case Device::CPU:
                return "cpu";
            case Device::CUDA:
                return "cuda";
            default:
                throw std::invalid_argument(
                    "device::name: Invalid device type");
            }
        }
    } // namespace device
} // namespace lighter
