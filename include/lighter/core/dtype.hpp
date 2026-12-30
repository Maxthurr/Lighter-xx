#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <lighter/macros.hpp>
#include <span>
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
                throw std::invalid_argument("dtype::size: Invalid data type");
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
                throw std::invalid_argument("dtype::name: Invalid data type");
            }
        }

        /**
         * @brief Returns `true` if @p type is @ref DType::BOOL.
         * @throws std::invalid_argument If @p type is not a valid @ref DType
         * value.
         */
        [[nodiscard]] constexpr bool is_boolean(DType type)
        {
            switch (type)
            {
            case DType::BOOL:
                return true;
            case DType::INT8:
            case DType::UINT8:
            case DType::INT32:
            case DType::INT64:
            case DType::FLOAT16:
            case DType::FLOAT32:
            case DType::FLOAT64:
                return false;
            default:
                throw std::invalid_argument(
                    "dtype::is_boolean: Invalid data type");
            }
        }

        /**
         * @brief Returns `true` if @p type is an integer type (`INT8`, `UINT8`,
         *        `INT32`, or `INT64`).
         * @throws std::invalid_argument If @p type is not a valid @ref DType
         * value.
         */
        [[nodiscard]] constexpr bool is_integral(DType type)
        {
            switch (type)
            {
            case DType::INT8:
            case DType::UINT8:
            case DType::INT32:
            case DType::INT64:
                return true;
            case DType::BOOL:
            case DType::FLOAT16:
            case DType::FLOAT32:
            case DType::FLOAT64:
                return false;
            default:
                throw std::invalid_argument(
                    "dtype::is_integral: Invalid data type");
            }
        }

        /**
         * @brief Returns `true` if @p type can represent negative values
         *        (`INT8`, `INT32`, `INT64`, `FLOAT16`, `FLOAT32`, `FLOAT64`).
         * @throws std::invalid_argument If @p type is not a valid @ref DType
         * value.
         */
        [[nodiscard]] constexpr bool is_signed(DType type)
        {
            switch (type)
            {
            case DType::INT8:
            case DType::INT32:
            case DType::INT64:
            case DType::FLOAT16:
            case DType::FLOAT32:
            case DType::FLOAT64:
                return true;
            case DType::BOOL:
            case DType::UINT8:
                return false;
            default:
                throw std::invalid_argument(
                    "dtype::is_signed: Invalid data type");
            }
        }

        /**
         * @brief Returns `true` if @p type is an unsigned integer type
         *        (`UINT8`).
         * @throws std::invalid_argument If @p type is not a valid @ref DType
         * value.
         */
        [[nodiscard]] constexpr bool is_unsigned(DType type)
        {
            switch (type)
            {
            case DType::UINT8:
                return true;
            case DType::BOOL:
            case DType::INT8:
            case DType::INT32:
            case DType::INT64:
            case DType::FLOAT16:
            case DType::FLOAT32:
            case DType::FLOAT64:
                return false;
            default:
                throw std::invalid_argument(
                    "dtype::is_unsigned: Invalid data type");
            }
        }

        /**
         * @brief Returns `true` if @p type is a floating-point type (`FLOAT16`,
         *        `FLOAT32`, or `FLOAT64`).
         * @throws std::invalid_argument If @p type is not a valid @ref DType
         * value.
         */
        [[nodiscard]] constexpr bool is_floating_point(DType type)
        {
            switch (type)
            {
            case DType::FLOAT16:
            case DType::FLOAT32:
            case DType::FLOAT64:
                return true;
            case DType::BOOL:
            case DType::INT8:
            case DType::UINT8:
            case DType::INT32:
            case DType::INT64:
                return false;
            default:
                throw std::invalid_argument(
                    "dtype::is_floating_point: Invalid data type");
            }
        }

        /**
         * @brief Returns `true` if @p type is an integral or floating-point
         *        type (everything except `BOOL`).
         * @throws std::invalid_argument If @p type is not a valid @ref DType
         * value.
         */
        [[nodiscard]] constexpr bool is_numeric(DType type)
        {
            switch (type)
            {
            case DType::INT8:
            case DType::UINT8:
            case DType::INT32:
            case DType::INT64:
            case DType::FLOAT16:
            case DType::FLOAT32:
            case DType::FLOAT64:
                return true;
            case DType::BOOL:
                return false;
            default:
                throw std::invalid_argument(
                    "dtype::is_numeric: Invalid data type");
            }
        }

        /**
         * @brief Returns `true` if @p type is supported by @ref dispatch.
         *
         * Currently `FLOAT16` is valid but not yet supported.
         * @throws std::invalid_argument If @p type is not a valid @ref DType
         * value.
         */
        [[nodiscard]] constexpr bool is_supported(DType type)
        {
            switch (type)
            {
            case DType::BOOL:
            case DType::INT8:
            case DType::UINT8:
            case DType::INT32:
            case DType::INT64:
            case DType::FLOAT32:
            case DType::FLOAT64:
                return true;
            case DType::FLOAT16:
                return false;
            default:
                throw std::invalid_argument(
                    "dtype::is_supported: Invalid data type");
            }
        }

        namespace detail
        {
            [[nodiscard]] constexpr std::size_t to_index(DType type)
            {
                const auto index = static_cast<std::size_t>(type);
                if (index > static_cast<std::size_t>(DType::FLOAT64))
                    throw std::invalid_argument(
                        "dtype::detail::to_index: Invalid data type");
                return index;
            }
        } // namespace detail

        /**
         * @brief Returns the common promoted @ref DType for two operand types.
         *
         * Promotion follows a PyTorch-style hierarchy:
         * - `BOOL` promotes to the other operand's type.
         * - Floating-point types always dominate integral types, keeping the
         *   floating-point width (`INT64 + FLOAT32 -> FLOAT32`).
         * - Within the same family, the wider type wins.
         * - `UINT8 + INT8 -> INT32` (no `INT16` exists in @ref DType).
         *
         * The result is symmetric: `promote_types(a, b) == promote_types(b,
         * a)`.
         *
         * @throws std::invalid_argument If either argument is not a valid
         *         @ref DType value.
         */
        [[nodiscard]] constexpr DType promote_types(DType lhs, DType rhs)
        {
            using enum DType;
            // Order: BOOL, INT8, UINT8, INT32, INT64, FLOAT16, FLOAT32, FLOAT64
            static constexpr std::array<std::array<DType, 8>, 8> kTable{{
                // BOOL
                {BOOL, INT8, UINT8, INT32, INT64, FLOAT16, FLOAT32, FLOAT64},
                // INT8
                {INT8, INT8, INT32, INT32, INT64, FLOAT16, FLOAT32, FLOAT64},
                // UINT8
                {UINT8, INT32, UINT8, INT32, INT64, FLOAT16, FLOAT32, FLOAT64},
                // INT32
                {INT32, INT32, INT32, INT32, INT64, FLOAT16, FLOAT32, FLOAT64},
                // INT64
                {INT64, INT64, INT64, INT64, INT64, FLOAT16, FLOAT32, FLOAT64},
                // FLOAT16
                {FLOAT16, FLOAT16, FLOAT16, FLOAT16, FLOAT16, FLOAT16, FLOAT32,
                 FLOAT64},
                // FLOAT32
                {FLOAT32, FLOAT32, FLOAT32, FLOAT32, FLOAT32, FLOAT32, FLOAT32,
                 FLOAT64},
                // FLOAT64
                {FLOAT64, FLOAT64, FLOAT64, FLOAT64, FLOAT64, FLOAT64, FLOAT64,
                 FLOAT64},
            }};

            return kTable[detail::to_index(lhs)][detail::to_index(rhs)];
        }

        /**
         * @brief Returns the common promoted @ref DType across a sequence of
         *        operand types.
         * @throws std::invalid_argument If @p dtypes is empty or contains an
         *         invalid @ref DType value.
         */
        [[nodiscard]] constexpr DType
        promote_types(std::span<const DType> dtypes)
        {
            if (dtypes.empty())
                throw std::invalid_argument(
                    "dtype::promote_types: requires at least one dtype");

            DType result = dtypes.front();
            for (std::size_t i = 1; i < dtypes.size(); ++i)
                result = promote_types(result, dtypes[i]);
            return result;
        }

        /**
         * @brief Returns the promoted @ref DType when combining a tensor with
         *        a scalar value (PyTorch-style).
         *
         * Preserves the tensor's precision when combining floating-point
         * tensors with floating-point scalars (e.g. `FLOAT32 + double ->
         * FLOAT32`), promotes non-floating tensors with floating-point scalars
         * to `FLOAT32`, and promotes `BOOL` tensors with integral scalars to
         * `INT64`.
         *
         * @throws std::invalid_argument If either argument is not a valid
         *         @ref DType value.
         */
        [[nodiscard]] constexpr DType
        promote_type_with_scalar(DType tensor_dtype, DType scalar_dtype)
        {
            // Validate both inputs up front.
            (void)detail::to_index(tensor_dtype);
            if (is_boolean(scalar_dtype))
                return tensor_dtype;
            if (is_integral(scalar_dtype))
                return is_boolean(tensor_dtype) ? DType::INT64 : tensor_dtype;
            return is_floating_point(tensor_dtype) ? tensor_dtype :
                                                     DType::FLOAT32;
        }

        /**
         * @brief Returns `true` if casting @p from to @p to is a lossless,
         *        same-or-wider kind-preserving conversion.
         *
         * Rejects floating-to-integer casts, narrowing conversions, and
         * signed/unsigned mismatches (`UINT8 -> INT8`, `INT* -> UINT8`).
         *
         * @throws std::invalid_argument If either argument is not a valid
         *         @ref DType value.
         */
        [[nodiscard]] constexpr bool is_safe_cast(DType from, DType to)
        {
            // Order: BOOL, INT8, UINT8, INT32, INT64, FLOAT16, FLOAT32, FLOAT64
            static constexpr std::array<std::array<bool, 8>, 8> kTable{{
                // BOOL
                {true, true, true, true, true, true, true, true},
                // INT8
                {false, true, false, true, true, true, true, true},
                // UINT8
                {false, false, true, true, true, true, true, true},
                // INT32
                {false, false, false, true, true, false, false, true},
                // INT64
                {false, false, false, false, true, false, false, false},
                // FLOAT16
                {false, false, false, false, false, true, true, true},
                // FLOAT32
                {false, false, false, false, false, false, true, true},
                // FLOAT64
                {false, false, false, false, false, false, false, true},
            }};

            return kTable[detail::to_index(from)][detail::to_index(to)];
        }

        /**
         * @brief Returns `true` if an explicit cast from @p from to @p to is
         *        supported.
         * @throws std::invalid_argument If either argument is not a valid
         *         @ref DType value.
         */
        [[nodiscard]] constexpr bool can_cast(DType from, DType to)
        {
            return is_supported(from) && is_supported(to);
        }

        namespace detail
        {
            /**
             * @brief Returns the output dtype for operations that require a
             *        floating-point result (e.g. `div`, `mean`, `log`, `sqrt`).
             *
             * Preserves floating-point types and promotes `BOOL`/integral types
             * to @ref DType::FLOAT32.
             * @throws std::invalid_argument If @p type is not a valid
             *         @ref DType value.
             */
            [[nodiscard]] constexpr DType float_result_type(DType type)
            {
                return is_floating_point(type) ? type : DType::FLOAT32;
            }

            /**
             * @brief Returns the accumulation/output dtype for sum-like
             *        reductions.
             *
             * Widens `BOOL` and integral types to @ref DType::INT64 to avoid
             * overflow; preserves floating-point types.
             * @throws std::invalid_argument If @p type is not a valid
             *         @ref DType value.
             */
            [[nodiscard]] constexpr DType accumulation_type(DType type)
            {
                return is_floating_point(type) ? type : DType::INT64;
            }
        } // namespace detail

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
                    "dtype::dispatch: FLOAT16 dispatch is not supported yet");
            case DType::FLOAT32:
                return std::forward<F>(function)
                    .template operator()<type_of_t<DType::FLOAT32>>();
            case DType::FLOAT64:
                return std::forward<F>(function)
                    .template operator()<type_of_t<DType::FLOAT64>>();
            default:
                throw std::invalid_argument(
                    "dtype::dispatch: Invalid data type");
            }
        }

        /**
         * @brief Invokes a templated callable for a supported floating-point
         *        @ref DType (`FLOAT32` or `FLOAT64`).
         * @throws std::invalid_argument If @p type is not a supported
         *         floating-point type.
         */
        template <typename F>
        decltype(auto) dispatch_floating(DType type, F&& function)
        {
            switch (type)
            {
            case DType::FLOAT32:
                return std::forward<F>(function)
                    .template operator()<type_of_t<DType::FLOAT32>>();
            case DType::FLOAT64:
                return std::forward<F>(function)
                    .template operator()<type_of_t<DType::FLOAT64>>();
            case DType::FLOAT16:
                throw std::invalid_argument(
                    "dtype::dispatch_floating: FLOAT16 dispatch is not "
                    "supported yet");
            case DType::BOOL:
            case DType::INT8:
            case DType::UINT8:
            case DType::INT32:
            case DType::INT64:
                throw std::invalid_argument(
                    "dtype::dispatch_floating: Expected a floating-point data "
                    "type");
            default:
                throw std::invalid_argument(
                    "dtype::dispatch_floating: Invalid data type");
            }
        }

        /**
         * @brief Invokes a templated callable for a supported numeric
         *        @ref DType (integral or floating-point, excluding `BOOL` and
         *        `FLOAT16`).
         * @throws std::invalid_argument If @p type is not a supported numeric
         *         type.
         */
        template <typename F>
        decltype(auto) dispatch_numeric(DType type, F&& function)
        {
            switch (type)
            {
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
            case DType::FLOAT32:
                return std::forward<F>(function)
                    .template operator()<type_of_t<DType::FLOAT32>>();
            case DType::FLOAT64:
                return std::forward<F>(function)
                    .template operator()<type_of_t<DType::FLOAT64>>();
            case DType::FLOAT16:
                throw std::invalid_argument(
                    "dtype::dispatch_numeric: FLOAT16 dispatch is not "
                    "supported yet");
            case DType::BOOL:
                throw std::invalid_argument(
                    "dtype::dispatch_numeric: Expected a numeric data type");
            default:
                throw std::invalid_argument(
                    "dtype::dispatch_numeric: Invalid data type");
            }
        }

        /**
         * @brief Invokes a templated callable `operator()<FirstT, SecondT>()`
         *        for a pair of supported runtime @ref DType values.
         * @throws std::invalid_argument If either argument is `FLOAT16` or
         *         invalid.
         */
        template <typename F>
        decltype(auto) dispatch_pair(DType first, DType second, F&& function)
        {
            return dispatch(first, [&]<typename FirstT>() {
                return dispatch(second, [&]<typename SecondT>() {
                    return std::forward<F>(function)
                        .template operator()<FirstT, SecondT>();
                });
            });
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
