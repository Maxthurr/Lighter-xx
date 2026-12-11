#include "autograd/grad_mode.hpp"

#include <lighter/autograd/no_grad.hpp>

namespace lighter
{
    namespace autograd
    {
        namespace
        {
            thread_local bool grad_enabled = true;
        } // namespace

        namespace detail
        {
            void set_grad_enabled(bool new_value) noexcept
            {
                grad_enabled = new_value;
            }

            bool get_grad_enabled() noexcept
            {
                return grad_enabled;
            }
        } // namespace detail
    } // namespace autograd

    NoGrad::NoGrad() noexcept
        : previous_state(autograd::detail::get_grad_enabled())
    {
        autograd::detail::set_grad_enabled(false);
    }

    NoGrad::~NoGrad() noexcept
    {
        autograd::detail::set_grad_enabled(previous_state);
    }
} // namespace lighter
