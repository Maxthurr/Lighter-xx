#pragma once

#include <string_view>

namespace lighter
{
    struct DeviceType
    {
        enum Type
        {
            CPU,
            CUDA,
        };

        [[nodiscard]] static constexpr std::string_view name(Type device_type)
        {
            switch (device_type)
            {
            case CPU:
                return "cpu";
            case CUDA:
                return "cuda";
            default:
                // TODO Error handling
                break;
            }
        }
    };
} // namespace lighter
