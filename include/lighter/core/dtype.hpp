#pragma once

#include <cstddef>
#include <cstdint>
#include <lighter/macros.hpp>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace lighter
{
    /**
     * @brief Identifies the scalar type used to represent tensor elements.
     *
     * `FLOAT16` has a defined size and name, but C++ type mapping and
     * `dtype::dispatch` support for it are not implemented.
     */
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
        /**
         * @brief Returns the size of one element of the given type in bytes.
         * @throws std::invalid_argument If @p type is not a valid @ref DType
         * value.
         */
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

        /**
         * @brief Returns the lowercase name of a data type.
         * @throws std::invalid_argument If @p type is not a valid @ref DType
         * value.
         */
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

        /**
         * @brief Maps a data type to its corresponding C++ scalar type.
         *
         * There is no specialization for @ref DType::FLOAT16; attempting to
         * instantiate @ref type_of_t for it is ill-formed.
         */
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

        /** @brief Alias for the C++ scalar type corresponding to a @ref DType.
         */
        template <DType T> using type_of_t = typename type_of<T>::type;

        /**
         * @brief Invokes a templated callable for the C++ type of @p type.
         *
         * The callable must provide `operator()<T>()` for each supported type,
         * with compatible return types.
         *
         * @throws std::invalid_argument If @p type is `FLOAT16` or is invalid.
         *
         * @code{.cpp}
         * const auto bytes = dtype::dispatch(DType::FLOAT32, []<typename T> {
         *     return sizeof(T);
         * });
         * @endcode
         */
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

        /**
         * @brief Maps a supported C++ scalar type to its @ref DType.
         *
         * Only the explicitly specialized scalar types are supported; there
         * is no specialization for a 16-bit floating-point type.
         */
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

        /**
         * @brief Compile-time @ref DType corresponding to a supported C++ type.
         *
         * @code{.cpp}
         * static_assert(dtype::dtype_of_v<float> == DType::FLOAT32);
         * @endcode
         */
        template <typename T>
        inline constexpr DType dtype_of_v = dtype_of<T>::value;

        /**
         * @brief Views a raw pointer as a pointer to the scalar type for @p T.
         *
         * This only casts the pointer; it does not convert values or check the
         * pointed-to storage.
         */
        template <DType T>
        [[nodiscard]] LIGHTER_HOST_DEVICE type_of_t<T>* cast(void* p)
        {
            return static_cast<type_of_t<T>*>(p);
        }

        /** @brief Const overload of @ref cast(void*). */
        template <DType T>
        [[nodiscard]] LIGHTER_HOST_DEVICE const type_of_t<T>*
        cast(const void* p)
        {
            return static_cast<const type_of_t<T>*>(p);
        }

    }; // namespace dtype
} // namespace lighter
