/**
 * @file activations.hpp
 * @brief Activation function modules for `lighter::nn`.
 */

#pragma once

#include <cstddef>
#include <lighter/core/tensor.hpp>
#include <lighter/nn/module.hpp>
#include <lighter/operations/activations.hpp>

namespace lighter::nn
{
    /**
     * @brief Applies the element-wise Rectified Linear Unit (@ref
     * lighter::relu).
     */
    class ReLU : public Module
    {
    public:
        /**
         * @brief Computes `ReLU(input)`.
         * @param input Input tensor.
         * @return Output tensor with the same shape, dtype, and device as
         *         @p input.
         */
        Tensor forward(const Tensor& input) const
        {
            return lighter::relu(input);
        }
    };

    /**
     * @brief Applies the element-wise Leaky ReLU (@ref lighter::leaky_relu).
     */
    class LeakyReLU : public Module
    {
    public:
        /**
         * @brief Constructs a `LeakyReLU` module.
         * @param alpha Slope applied to negative inputs (defaults to `0.01`).
         */
        explicit LeakyReLU(double alpha = 0.01)
            : alpha_(alpha)
        {}

        /**
         * @brief Computes `LeakyReLU(input)`.
         * @param input Input tensor.
         * @return Output tensor with the same shape, dtype, and device as
         *         @p input.
         */
        Tensor forward(const Tensor& input) const
        {
            return lighter::leaky_relu(input, alpha_);
        }

        /** @brief Returns the slope applied to negative inputs. */
        [[nodiscard]] double alpha() const noexcept { return alpha_; }

    private:
        double alpha_;
    };

    /**
     * @brief Applies the element-wise Exponential Linear Unit
     *        (@ref lighter::elu).
     */
    class ELU : public Module
    {
    public:
        /**
         * @brief Constructs an `ELU` module.
         * @param alpha Scale applied to negative inputs (defaults to `1.0`).
         */
        explicit ELU(double alpha = 1.0)
            : alpha_(alpha)
        {}

        /**
         * @brief Computes `ELU(input)`.
         * @param input Input tensor.
         * @return Output tensor with the same shape, dtype, and device as
         *         @p input.
         */
        Tensor forward(const Tensor& input) const
        {
            return lighter::elu(input, alpha_);
        }

        /** @brief Returns the scale applied to negative inputs. */
        [[nodiscard]] double alpha() const noexcept { return alpha_; }

    private:
        double alpha_;
    };

    /**
     * @brief Applies the element-wise logistic sigmoid (@ref lighter::sigmoid).
     */
    class Sigmoid : public Module
    {
    public:
        /**
         * @brief Computes `sigmoid(input)`.
         * @param input Input tensor.
         * @return Output tensor with the same shape, dtype, and device as
         *         @p input.
         */
        Tensor forward(const Tensor& input) const
        {
            return lighter::sigmoid(input);
        }
    };

    /**
     * @brief Applies softmax along a dimension (@ref lighter::softmax).
     */
    class Softmax : public Module
    {
    public:
        /**
         * @brief Constructs a `Softmax` module.
         * @param dim Dimension along which softmax is computed (defaults to
         *            `-1`).
         */
        explicit Softmax(std::ptrdiff_t dim = -1)
            : dim_(dim)
        {}

        /**
         * @brief Computes `softmax(input, dim)`.
         * @param input Input tensor.
         * @return Output tensor with the same shape, dtype, and device as
         *         @p input.
         * @throws std::invalid_argument If `dim` is out of range.
         */
        Tensor forward(const Tensor& input) const
        {
            return lighter::softmax(input, dim_);
        }

        /** @brief Returns the dimension along which softmax is computed. */
        [[nodiscard]] std::ptrdiff_t dim() const noexcept { return dim_; }

    private:
        std::ptrdiff_t dim_;
    };

    /**
     * @brief Applies log-softmax along a dimension (@ref lighter::log_softmax).
     */
    class LogSoftmax : public Module
    {
    public:
        /**
         * @brief Constructs a `LogSoftmax` module.
         * @param dim Dimension along which log-softmax is computed (defaults
         *            to `-1`).
         */
        explicit LogSoftmax(std::ptrdiff_t dim = -1)
            : dim_(dim)
        {}

        /**
         * @brief Computes `log_softmax(input, dim)`.
         * @param input Input tensor.
         * @return Output tensor with the same shape, dtype, and device as
         *         @p input.
         * @throws std::invalid_argument If `dim` is out of range.
         */
        Tensor forward(const Tensor& input) const
        {
            return lighter::log_softmax(input, dim_);
        }

        /** @brief Returns the dimension along which log-softmax is computed. */
        [[nodiscard]] std::ptrdiff_t dim() const noexcept { return dim_; }

    private:
        std::ptrdiff_t dim_;
    };
} // namespace lighter::nn
