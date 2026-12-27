/**
 * @file combine.hpp
 * @brief Autograd backward node for @ref lighter::cat.
 */

#pragma once

#include "autograd/autograd_node.hpp"

#include <cstddef>
#include <lighter/core/tensor.hpp>
#include <utility>
#include <vector>

namespace lighter::autograd::detail
{
    /**
     * @brief Backward node for @ref lighter::cat.
     *
     * Slices `grad_output[0]` along `dim_` back into each input's range
     * `[offset, offset + sizes_[i])`.
     */
    class CatBackward final : public AutogradNode
    {
    public:
        CatBackward(std::size_t dim, std::vector<std::size_t> sizes)
            : AutogradNode()
            , dim_(dim)
            , sizes_(std::move(sizes))
        {}

        Gradients backward(const Gradients& grad_output) override
        {
            validate_grad_output(grad_output);

            const auto& grad = grad_output[0];
            Gradients input_grads(sizes_.size());
            if (!grad.has_value())
                return input_grads;

            std::size_t offset = 0;
            for (std::size_t i = 0; i < sizes_.size(); ++i)
            {
                const std::size_t len = sizes_[i];
                if (should_compute_input_grad(i))
                {
                    // Recover input's shape using slices
                    std::vector<lighter::detail::TensorIndex> indices(
                        grad->ndim(), Slice{std::nullopt, std::nullopt, 1});
                    indices[dim_] =
                        Slice{static_cast<std::ptrdiff_t>(offset),
                              static_cast<std::ptrdiff_t>(offset + len), 1};
                    input_grads[i] =
                        lighter::detail::index_tensor(*grad, indices);
                }
                offset += len;
            }
            return input_grads;
        }

    private:
        std::size_t dim_;
        std::vector<std::size_t> sizes_;
    };
} // namespace lighter::autograd::detail
