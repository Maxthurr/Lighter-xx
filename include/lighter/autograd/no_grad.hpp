#pragma once

namespace lighter
{
    /**
     * @brief Temporarily disables gradient tracking in the current thread.
     *
     * The previous gradient mode is restored when the guard leaves scope,
     * including when guards are nested.
     *
     * @code{.cpp}
     * {
     *     lighter::NoGrad no_grad;
     *     // Operations in this scope are not recorded for autograd.
     * }
     * @endcode
     */
    class NoGrad
    {
    public:
        /** @brief Saves the current gradient mode and disables tracking. */
        NoGrad() noexcept;
        /** @brief Restores the gradient mode that was active at construction. */
        ~NoGrad() noexcept;
        NoGrad(const NoGrad&) = delete;
        NoGrad& operator=(const NoGrad&) = delete;

    private:
        bool previous_state;
    };
} // namespace lighter
