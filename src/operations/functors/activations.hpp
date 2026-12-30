/**
 * @file activations.hpp
 * @brief Host/device functors for elementwise activation functions.
 */

#pragma once

#include <cmath>
#include <lighter/macros.hpp>
#include <type_traits>

namespace lighter::ops::detail
{
    /** @brief Functor for ReLU (`max(0, x)`); propagates `NaN`. */
    struct ReLU
    {
        template <typename T>
        LIGHTER_HOST_DEVICE T operator()(const T input) const
        {
            if constexpr (std::is_floating_point_v<T>)
            {
                if (std::isnan(input))
                    return input;
            }
            return input > T{0} ? input : T{0};
        }
    };

    /** @brief Functor for LeakyReLU (`x` if `x > 0`, else `alpha * x`);
     *         propagates `NaN` (floating-point only). */
    struct LeakyReLU
    {
        explicit LeakyReLU(double alpha = 0.01)
            : alpha_(alpha)
        {}

        template <typename T>
        LIGHTER_HOST_DEVICE T operator()(const T input) const
        {
            if (std::isnan(input))
                return input;
            return input > T{0} ? input : static_cast<T>(alpha_) * input;
        }

    private:
        double alpha_;
    };

    /** @brief Functor for ELU (`x` if `x > 0`, else `alpha * (exp(x) - 1)`);
     *         uses `std::expm1` for accuracy near zero and propagates `NaN`
     *         (floating-point only). */
    struct ELU
    {
        explicit ELU(double alpha = 1.0)
            : alpha_(alpha)
        {}

        template <typename T>
        LIGHTER_HOST_DEVICE T operator()(const T input) const
        {
            if (std::isnan(input))
                return input;
            return input > T{0} ? input :
                                  static_cast<T>(alpha_) * std::expm1(input);
        }

    private:
        double alpha_;
    };

    /** @brief Numerically stable functor for sigmoid (`1 / (1 + exp(-x))`);
     *         branches on sign of `x` to avoid overflow in `exp`
     *         (floating-point only). */
    struct Sigmoid
    {
        template <typename T>
        LIGHTER_HOST_DEVICE T operator()(const T input) const
        {
            if (input >= T{0})
                return T{1} / (T{1} + std::exp(-input));
            const T exp_x = std::exp(input);
            return exp_x / (T{1} + exp_x);
        }
    };

    // --- Backward functors (for detail::binary_elementwise) ---

    /** @brief Routes `grad` where `x > 0`, else `0`; propagates `NaN`. */
    struct ReLUBackwardMask
    {
        template <typename T>
        LIGHTER_HOST_DEVICE T operator()(const T grad, const T x) const
        {
            if constexpr (std::is_floating_point_v<T>)
            {
                if (std::isnan(x))
                    return x;
            }
            return x > T{0} ? grad : T{0};
        }
    };

    /** @brief Routes `grad` where `x > 0`, else `alpha * grad`; propagates
     *         `NaN` (floating-point only). */
    struct LeakyReLUBackwardMask
    {
        explicit LeakyReLUBackwardMask(double alpha = 0.01)
            : alpha_(alpha)
        {}

        template <typename T>
        LIGHTER_HOST_DEVICE T operator()(const T grad, const T x) const
        {
            if (std::isnan(x))
                return x;
            return x > T{0} ? grad : static_cast<T>(alpha_) * grad;
        }

    private:
        double alpha_;
    };

    /** @brief Routes `grad` where `x > 0`, else `grad * alpha * exp(x)`;
     *         propagates `NaN` (floating-point only). */
    struct ELUBackwardMask
    {
        explicit ELUBackwardMask(double alpha = 1.0)
            : alpha_(alpha)
        {}

        template <typename T>
        LIGHTER_HOST_DEVICE T operator()(const T grad, const T x) const
        {
            if (std::isnan(x))
                return x;
            return x > T{0} ? grad :
                              grad * static_cast<T>(alpha_) * std::exp(x);
        }

    private:
        double alpha_;
    };
} // namespace lighter::ops::detail
