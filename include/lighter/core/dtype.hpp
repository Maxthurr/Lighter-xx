#pragma once

#include <cstddef>
#include <string_view>

namespace lighter
{
    struct DType
    {
        enum Type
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

        [[nodiscard]] static constexpr std::size_t size(Type type)
        {
            switch (type)
            {
            case INT8:
            case BOOL:
            case UINT8:
                return 1;
            case FLOAT16:
                return 2;
            case INT32:
            case FLOAT32:
                return 4;
            case INT64:
            case FLOAT64:
                return 8;
            default:
                // TODO Error handling
                break;
            }
        }

        [[nodiscard]] static constexpr std::string_view name(Type type)
        {
            switch (type)
            {
            case BOOL:
                return "bool";
            case INT8:
                return "int8";
            case UINT8:
                return "uint8";
            case INT32:
                return "int32";
            case INT64:
                return "int64";
            case FLOAT16:
                return "float16";
            case FLOAT32:
                return "float32";
            case FLOAT64:
                return "float64";
            default:
                // TODO Error handling
                break;
            }
        }
    };

} // namespace lighter
