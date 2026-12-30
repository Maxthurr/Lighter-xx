/**
 * @file scalar.hpp
 * @brief Tagged runtime scalar value type for tensor factories, scalar ops,
 *        and `Tensor::item()`.
 */

#pragma once

#include <cmath>
#include <concepts>
#include <cstdint>
#include <lighter/core/dtype.hpp>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <variant>

namespace lighter
{
    /**
     * @brief Holds a single `bool`, `std::int64_t`, or `double` value.
     *
     * Preserves exact 64-bit integer precision and tracks the scalar's type
     * category so tensor-scalar operations can promote accurately without
     * widening `FLOAT32` tensors to `FLOAT64`.
     */
    class Scalar
    {
    public:
        /** @brief Constructs a scalar holding `0` (`std::int64_t`). */
        constexpr Scalar() noexcept
            : value_(std::int64_t{0})
        {}

        /** @brief Constructs a boolean scalar. */
        constexpr Scalar(bool value) noexcept
            : value_(value)
        {}

        /** @brief Constructs an integral scalar, preserving exact 64-bit
         *         values. */
        template <std::integral T>
            requires(!std::same_as<std::remove_cvref_t<T>, bool>)
        constexpr Scalar(T value) noexcept
            : value_(static_cast<std::int64_t>(value))
        {}

        /** @brief Constructs a floating-point scalar. */
        template <std::floating_point T>
        constexpr Scalar(T value) noexcept
            : value_(static_cast<double>(value))
        {}

        /** @brief Returns `true` if the stored value is `bool`. */
        [[nodiscard]] constexpr bool is_boolean() const noexcept
        {
            return std::holds_alternative<bool>(value_);
        }

        /** @brief Returns `true` if the stored value is `std::int64_t`. */
        [[nodiscard]] constexpr bool is_integral() const noexcept
        {
            return std::holds_alternative<std::int64_t>(value_);
        }

        /** @brief Returns `true` if the stored value is `double`. */
        [[nodiscard]] constexpr bool is_floating_point() const noexcept
        {
            return std::holds_alternative<double>(value_);
        }

        /**
         * @brief Returns the @ref DType matching the stored alternative
         *        (`BOOL`, `INT64`, or `FLOAT64`).
         */
        [[nodiscard]] constexpr DType dtype() const noexcept
        {
            if (is_boolean())
                return DType::BOOL;
            if (is_integral())
                return DType::INT64;
            return DType::FLOAT64;
        }

        /**
         * @brief Converts the stored value to @p T using `static_cast`.
         * @tparam T Arithmetic target type (`bool`, integral, or
         *         floating-point).
         */
        template <typename T>
            requires(std::is_arithmetic_v<T>)
        [[nodiscard]] constexpr T to() const noexcept
        {
            return std::visit(
                [](auto v) -> T {
                    return static_cast<T>(v);
                },
                value_);
        }

        /**
         * @brief Converts the stored value to @p T with finiteness and range
         *        checks when @p T is a non-`bool` integral type.
         * @tparam T Arithmetic target type.
         * @throws std::invalid_argument If converting a non-finite float to an
         *         integer type.
         * @throws std::out_of_range If the value is outside @p T's range.
         */
        template <typename T>
            requires(std::is_arithmetic_v<T>)
        [[nodiscard]] constexpr T to_checked() const
        {
            if constexpr (std::same_as<T, bool>)
                return to<bool>();
            else if constexpr (std::integral<T>)
            {
                return std::visit(
                    [](auto v) -> T {
                        using V = std::decay_t<decltype(v)>;
                        if constexpr (std::same_as<V, bool>)
                            return static_cast<T>(v);
                        else if constexpr (std::integral<V>)
                        {
                            if (v < static_cast<V>(
                                        std::numeric_limits<T>::lowest()) ||
                                v > static_cast<V>(
                                        std::numeric_limits<T>::max()))
                                throw std::out_of_range(
                                    "Scalar::to_checked: value is outside "
                                    "target dtype range");
                            return static_cast<T>(v);
                        }
                        else
                        {
                            if (!std::isfinite(v))
                                throw std::invalid_argument(
                                    "Scalar::to_checked: cannot convert a "
                                    "non-finite scalar to an integer dtype");

                            const long double truncated =
                                std::trunc(static_cast<long double>(v));
                            if (truncated <
                                    static_cast<long double>(
                                        std::numeric_limits<T>::lowest()) ||
                                truncated > static_cast<long double>(
                                                std::numeric_limits<T>::max()))
                                throw std::out_of_range(
                                    "Scalar::to_checked: value is outside "
                                    "target dtype range");

                            return static_cast<T>(truncated);
                        }
                    },
                    value_);
            }
            else
                return to<T>();
        }

        /**
         * @brief Compares the scalar's numeric value against @p expected
         *        (useful for identity fast paths such as `0`, `1`, `-1`,
         *        `0.5`, `2.0`).
         */
        [[nodiscard]] constexpr bool is_equal(double expected) const noexcept
        {
            return std::visit(
                [expected](auto v) noexcept -> bool {
                    return static_cast<double>(v) == expected;
                },
                value_);
        }

    private:
        std::variant<bool, std::int64_t, double> value_;
    };
} // namespace lighter
