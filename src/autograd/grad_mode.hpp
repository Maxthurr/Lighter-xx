#pragma once

namespace lighter::autograd
{
    namespace detail
    {
        void set_grad_enabled(bool new_value) noexcept;
        bool get_grad_enabled() noexcept;
    } // namespace detail
} // namespace lighter::autograd
