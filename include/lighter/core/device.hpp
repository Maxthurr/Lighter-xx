#pragma once

#include <stdexcept>
#include <string_view>

namespace lighter
{
    enum class Device
    {
        CPU,
        CUDA,
    };

    namespace device
    {
        [[nodiscard]] static constexpr std::string_view name(Device device)
        {
            switch (device)
            {
            case Device::CPU:
                return "cpu";
            case Device::CUDA:
                return "cuda";
            default:
                throw std::invalid_argument("Invalid device type");
            }
        }
    } // namespace device
} // namespace lighter
