#include "autograd/autograd_tensor_access.hpp"
#include "autograd/grad_mode.hpp"
#include "autograd/nodes/unary.hpp"
#include "operations/detail/unary_elementwise.hpp"
#include "operations/functors/unary_functors.hpp"

#include <lighter/operations/arithmetic.hpp>
#include <memory>
#include <utility>

namespace lighter
{
    namespace
    {
        template <typename MakeNode>
        void attach_unary_grad_fn(Tensor& result, const Tensor& input,
                                  MakeNode make_node)
        {
            if (!autograd::detail::get_grad_enabled() || !input.requires_grad())
                return;

            auto grad_fn = make_node();
            grad_fn->add_edge(
                autograd::detail::AutogradTensorAccess::make_edge(input));
            autograd::detail::AutogradTensorAccess::prepare_operation_result(
                result, input, false, std::move(grad_fn));
        }
    } // namespace

    Tensor pos(const Tensor& input)
    {
        return input;
    }

    Tensor neg(const Tensor& input)
    {
        Tensor result = detail::unary_elementwise(input, ops::detail::Neg{});
        attach_unary_grad_fn(result, input, [] {
            return std::make_shared<autograd::detail::NegBackward>();
        });
        return result;
    }
} // namespace lighter
