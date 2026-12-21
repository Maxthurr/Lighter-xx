#pragma once

#include "autograd/autograd_node.hpp"
#include "autograd/autograd_tensor_access.hpp"

#include <format>
#include <lighter/core/tensor.hpp>
#include <lighter/operations/arithmetic.hpp>
#include <lighter/operations/reductions.hpp>
#include <optional>
#include <stdexcept>

namespace lighter::autograd::detail
{
    inline Tensor sum_to_input_shape(const Tensor& grad,
                                     const std::vector<std::size_t>& shape)
    {
        return shape.empty() ? grad : sum_to(grad, shape);
    }

    inline void validate_binary_grad_output(const AutogradNode& node,
                                            const Gradients& grad_output)
    {
        if (grad_output.size() != node.output_count())
            throw std::logic_error(
                std::format("Expected {} gradients but got {}",
                            node.output_count(), grad_output.size()));
    }

    class AddBackward : public AutogradNode
    {
    public:
        AddBackward(bool lhs_requires_grad, bool rhs_requires_grad,
                    std::vector<std::size_t> lhs_shape = {},
                    std::vector<std::size_t> rhs_shape = {})
            : AutogradNode()
            , lhs_requires_grad_(lhs_requires_grad)
            , rhs_requires_grad_(rhs_requires_grad)
            , lhs_shape_(std::move(lhs_shape))
            , rhs_shape_(std::move(rhs_shape))
        {}

        Gradients backward(const Gradients& grad_output) override
        {
            validate_binary_grad_output(*this, grad_output);

            const auto& grad = grad_output[0];
            Gradients result;
            if (lhs_requires_grad_)
                result.push_back(grad ?
                                     std::optional<Tensor>(sum_to_input_shape(
                                         *grad, lhs_shape_)) :
                                     std::nullopt);
            if (rhs_requires_grad_)
                result.push_back(grad ?
                                     std::optional<Tensor>(sum_to_input_shape(
                                         *grad, rhs_shape_)) :
                                     std::nullopt);

            return result;
        }

    private:
        bool lhs_requires_grad_;
        bool rhs_requires_grad_;
        std::vector<std::size_t> lhs_shape_;
        std::vector<std::size_t> rhs_shape_;
    };

    class SubBackward : public AutogradNode
    {
    public:
        SubBackward(bool lhs_requires_grad, bool rhs_requires_grad,
                    std::vector<std::size_t> lhs_shape = {},
                    std::vector<std::size_t> rhs_shape = {})
            : AutogradNode()
            , lhs_requires_grad_(lhs_requires_grad)
            , rhs_requires_grad_(rhs_requires_grad)
            , lhs_shape_(std::move(lhs_shape))
            , rhs_shape_(std::move(rhs_shape))
        {}

        Gradients backward(const Gradients& grad_output) override
        {
            validate_binary_grad_output(*this, grad_output);

            const auto& grad = grad_output[0];
            Gradients result;
            if (lhs_requires_grad_)
                result.push_back(grad ?
                                     std::optional<Tensor>(sum_to_input_shape(
                                         *grad, lhs_shape_)) :
                                     std::nullopt);
            if (rhs_requires_grad_)
                result.push_back(grad ?
                                     std::optional<Tensor>(sum_to_input_shape(
                                         -(*grad), rhs_shape_)) :
                                     std::nullopt);

            return result;
        }

    private:
        bool lhs_requires_grad_;
        bool rhs_requires_grad_;
        std::vector<std::size_t> lhs_shape_;
        std::vector<std::size_t> rhs_shape_;
    };

    class MulBackward : public AutogradNode
    {
    public:
        MulBackward(const Tensor& lhs, const Tensor& rhs)
            : AutogradNode()
            , lhs_requires_grad_(lhs.requires_grad())
            , rhs_requires_grad_(rhs.requires_grad())
            , lhs_shape_(lhs.shape())
            , rhs_shape_(rhs.shape())
        {
            if (rhs_requires_grad_)
            {
                lhs_.emplace(lhs);
                save_tensor_version(AutogradTensorAccess::capture_version(lhs));
            }
            if (lhs_requires_grad_)
            {
                rhs_.emplace(rhs);
                save_tensor_version(AutogradTensorAccess::capture_version(rhs));
            }
        }

        Gradients backward(const Gradients& grad_output) override
        {
            validate_binary_grad_output(*this, grad_output);

            const auto& grad = grad_output[0];
            Gradients result;
            if (lhs_requires_grad_)
                result.push_back(grad ?
                                     std::optional<Tensor>(sum_to_input_shape(
                                         (*rhs_) * (*grad), lhs_shape_)) :
                                     std::nullopt);
            if (rhs_requires_grad_)
                result.push_back(grad ?
                                     std::optional<Tensor>(sum_to_input_shape(
                                         (*lhs_) * (*grad), rhs_shape_)) :
                                     std::nullopt);

            return result;
        }

    private:
        bool lhs_requires_grad_;
        bool rhs_requires_grad_;
        std::vector<std::size_t> lhs_shape_;
        std::vector<std::size_t> rhs_shape_;
        std::optional<Tensor> lhs_;
        std::optional<Tensor> rhs_;
    };

    class DivBackward : public AutogradNode
    {
    public:
        DivBackward(const Tensor& lhs, const Tensor& rhs)
            : AutogradNode()
            , lhs_requires_grad_(lhs.requires_grad())
            , rhs_requires_grad_(rhs.requires_grad())
            , lhs_shape_(lhs.shape())
            , rhs_shape_(rhs.shape())
        {
            if (rhs_requires_grad_)
            {
                lhs_.emplace(lhs);
                save_tensor_version(AutogradTensorAccess::capture_version(lhs));
            }
            if (lhs_requires_grad_ || rhs_requires_grad_)
            {
                rhs_.emplace(rhs);
                save_tensor_version(AutogradTensorAccess::capture_version(rhs));
            }
        }

        Gradients backward(const Gradients& grad_output) override
        {
            validate_binary_grad_output(*this, grad_output);

            const auto& grad = grad_output[0];
            Gradients result;
            if (lhs_requires_grad_)
                result.push_back(grad ?
                                     std::optional<Tensor>(sum_to_input_shape(
                                         (*grad) / (*rhs_), lhs_shape_)) :
                                     std::nullopt);
            if (rhs_requires_grad_)
                result.push_back(
                    grad ? std::optional<Tensor>(sum_to_input_shape(
                               -((*grad) * (*lhs_)) / ((*rhs_) * (*rhs_)),
                               rhs_shape_)) :
                           std::nullopt);

            return result;
        }

    private:
        bool lhs_requires_grad_;
        bool rhs_requires_grad_;
        std::vector<std::size_t> lhs_shape_;
        std::vector<std::size_t> rhs_shape_;
        std::optional<Tensor> lhs_;
        std::optional<Tensor> rhs_;
    };
} // namespace lighter::autograd::detail
