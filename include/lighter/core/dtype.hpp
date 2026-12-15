#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <utility>

#if defined(__CUDACC__)
#define LIGHTER_HOST_DEVICE __host__ __device__
#else
#define LIGHTER_HOST_DEVICE
#endif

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
                throw std::invalid_argument("Invalid data type");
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
                throw std::invalid_argument("Invalid data type");
            }
        }

        template <DType T> struct type_of;

        template <> struct type_of<DType::BOOL>
        {
            using type = bool;
        };

        template <> struct type_of<DType::INT8>
        {
            using type = std::int8_t;
        };

        template <> struct type_of<DType::UINT8>
        {
            using type = std::uint8_t;
        };

        template <> struct type_of<DType::INT32>
        {
            using type = std::int32_t;
        };

        template <> struct type_of<DType::INT64>
        {
            using type = std::int64_t;
        };

        template <> struct type_of<DType::FLOAT32>
        {
            using type = float;
        };

        template <> struct type_of<DType::FLOAT64>
        {
            using type = double;
        };

        template <DType T> using type_of_t = typename type_of<T>::type;

        template <typename F> decltype(auto) dispatch(DType type, F&& function)
        {
            switch (type)
            {
            case DType::BOOL:
                return std::forward<F>(function)
                    .template operator()<type_of_t<DType::BOOL>>();
            case DType::INT8:
                return std::forward<F>(function)
                    .template operator()<type_of_t<DType::INT8>>();
            case DType::UINT8:
                return std::forward<F>(function)
                    .template operator()<type_of_t<DType::UINT8>>();
            case DType::INT32:
                return std::forward<F>(function)
                    .template operator()<type_of_t<DType::INT32>>();
            case DType::INT64:
                return std::forward<F>(function)
                    .template operator()<type_of_t<DType::INT64>>();
            case DType::FLOAT16:
                throw std::invalid_argument(
                    "FLOAT16 dispatch is not supported yet");
            case DType::FLOAT32:
                return std::forward<F>(function)
                    .template operator()<type_of_t<DType::FLOAT32>>();
            case DType::FLOAT64:
                return std::forward<F>(function)
                    .template operator()<type_of_t<DType::FLOAT64>>();
            default:
                throw std::invalid_argument("Invalid data type");
            }
        }

        template <typename T> struct dtype_of;

        template <> struct dtype_of<bool>
        {
            static constexpr DType value = DType::BOOL;
        };

        template <> struct dtype_of<std::int8_t>
        {
            static constexpr DType value = DType::INT8;
        };

        template <> struct dtype_of<std::uint8_t>
        {
            static constexpr DType value = DType::UINT8;
        };

        template <> struct dtype_of<std::int32_t>
        {
            static constexpr DType value = DType::INT32;
        };

        template <> struct dtype_of<std::int64_t>
        {
            static constexpr DType value = DType::INT64;
        };

        template <> struct dtype_of<float>
        {
            static constexpr DType value = DType::FLOAT32;
        };

        template <> struct dtype_of<double>
        {
            static constexpr DType value = DType::FLOAT64;
        };

        template <typename T>
        inline constexpr DType dtype_of_v = dtype_of<T>::value;

        template <DType T>
        [[nodiscard]] LIGHTER_HOST_DEVICE type_of_t<T>* cast(void* p)
        {
            return static_cast<type_of_t<T>*>(p);
        }

        template <DType T>
        [[nodiscard]] LIGHTER_HOST_DEVICE const type_of_t<T>*
        cast(const void* p)
        {
            return static_cast<const type_of_t<T>*>(p);
        }

    }; // namespace dtype
} // namespace lighter
