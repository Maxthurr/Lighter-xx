#pragma once

#include "autograd/accumulate_grad.hpp"
#include "autograd/autograd_metadata.hpp"
#include "autograd/autograd_node.hpp"

#include <lighter/core/tensor.hpp>
#include <lighter/operations/arithmetic.hpp>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

namespace lighter::autograd::detail
{
    struct AutogradTensorAccess
    {
        static void
        prepare_operation_result(Tensor& result, const Tensor& input,
                                 bool is_view,
                                 std::shared_ptr<AutogradNode> grad_fn = {})
        {
            result.prepare_operation_result(input, is_view, std::move(grad_fn));
        }

        static AutogradMeta& metadata(const Tensor& tensor)
        {
            return tensor.ensure_autograd_meta();
        }

        static std::shared_ptr<AccumulateGrad>
        get_or_create_grad_accumulator(const Tensor& tensor)
        {
            if (!tensor.requires_grad())
                throw std::invalid_argument(
                    "AutogradTensorAccess::get_or_create_grad_accumulator: "
                    "cannot create a gradient accumulator for a tensor that "
                    "does not require gradients");

            auto& meta = metadata(tensor);
            if (!meta.is_leaf || meta.grad_fn)
                throw std::logic_error(
                    "AutogradTensorAccess::get_or_create_grad_accumulator: "
                    "cannot create a gradient accumulator for a non-leaf "
                    "tensor");

            if (auto accumulator = meta.grad_accumulator.lock())
                return accumulator;

            auto accumulator =
                std::make_shared<AccumulateGrad>(tensor.autograd_state_);
            meta.grad_accumulator = accumulator;
            return accumulator;
        }

        static Edge make_edge(const Tensor& tensor)
        {
            if (!tensor.requires_grad())
                return {nullptr, 0};

            if (tensor.is_leaf())
                return {get_or_create_grad_accumulator(tensor), 0};

            return {metadata(tensor).grad_fn, 0};
        }

        static SavedTensorVersion capture_version(const Tensor& tensor)
        {
            const auto& version_counter = tensor.version_counter_;
            return {version_counter, version_counter->count()};
        }

        static Tensor detach_shallow(const Tensor& tensor)
        {
            Tensor detached(tensor);
            detached.autograd_state_ = std::make_shared<AutogradState>();
            return detached;
        }

        static bool has_unique_storage(const Tensor& tensor) noexcept
        {
            return tensor.storage_.use_count() == 1;
        }

        static void bump_version(const Tensor& tensor) noexcept
        {
            tensor.version_counter_->bump();
        }

        static void clear_grad(const Tensor& tensor) noexcept
        {
            if (tensor.autograd_state_ && tensor.autograd_state_->meta)
                tensor.autograd_state_->meta->grad.reset();
        }

        static void accumulate_gradient(std::optional<Tensor>& target,
                                        const Tensor& incoming)
        {
            if (!target.has_value())
            {
                target = incoming;
                return;
            }

            if (has_unique_storage(*target) && target->is_contiguous() &&
                target->shape() == incoming.shape())
                *target += incoming;
            else
                target = add(*target, incoming);
        }
    };
} // namespace lighter::autograd::detail
