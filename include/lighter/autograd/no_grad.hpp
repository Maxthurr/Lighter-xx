#pragma once

namespace lighter
{
    class NoGrad
    {
    public:
        NoGrad() noexcept;
        ~NoGrad() noexcept;
        NoGrad(const NoGrad&) = delete;
        NoGrad& operator=(const NoGrad&) = delete;

    private:
        bool previous_state;
    };
} // namespace lighter
