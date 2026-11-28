#pragma once

#include <cstddef>
#include <string_view>

namespace lighter
{
    enum class DType
    {
        BOOL,
        INT8,
        UINT8,
        INT32,
        INT64,
        FLOAT16,
        FLOAT32,
        FLOAT64,
    };

    namespace dtype
    {
        [[nodiscard]] constexpr std::size_t size(DType type)
        {
            switch (type)
            {
            case DType::INT8:
            case DType::BOOL:
            case DType::UINT8:
                return 1;
            case DType::FLOAT16:
                return 2;
            case DType::INT32:
            case DType::FLOAT32:
                return 4;
            case DType::INT64:
            case DType::FLOAT64:
                return 8;
            default:
                // TODO Error handling
                break;
            }
        }

        [[nodiscard]] constexpr std::string_view name(DType type)
        {
            switch (type)
            {
            case DType::BOOL:
                return "bool";
            case DType::INT8:
                return "int8";
            case DType::UINT8:
                return "uint8";
            case DType::INT32:
                return "int32";
            case DType::INT64:
                return "int64";
            case DType::FLOAT16:
                return "float16";
            case DType::FLOAT32:
                return "float32";
            case DType::FLOAT64:
                return "float64";
            default:
                // TODO Error handling
                break;
            }
        }
    }; // namespace dtype

} // namespace lighter
