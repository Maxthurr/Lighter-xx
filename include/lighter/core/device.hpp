#pragma once

#include <stdexcept>
#include <string>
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
        [[nodiscard]] static constexpr Device name(Device device)
        {
            switch (device)
            {
            case Device::CPU:
                return Device::CPU;
            case Device::CUDA:
                return Device::CUDA;
            default:
                throw std::invalid_argument("Invalid device type");
            }
        }
    } // namespace device
} // namespace lighter
