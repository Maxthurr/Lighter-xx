#pragma once

#include <atomic>
#include <cstddef>

namespace lighter::autograd::detail
{
    class VersionCounter
    {
    public:
        void bump() noexcept { count_.fetch_add(1, std::memory_order_relaxed); }
        [[nodiscard]] std::size_t count() const noexcept
        {
            return count_.load(std::memory_order_relaxed);
        }

    private:
        std::atomic<std::size_t> count_{0};
    };
} // namespace lighter::autograd::detail
