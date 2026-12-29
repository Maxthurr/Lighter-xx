#pragma once

#include "backends/cpu/constants.hpp"
#include "core/offset_calculator/offset_calculator.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/parallel_for.h>
#include <stdexcept>
#include <type_traits>

namespace lighter::cpu
{
    template <typename T>
    void gather_forward(const T* input, const std::int64_t* index, T* output,
                        detail::OffsetCalculator<3> offset_calc,
                        std::ptrdiff_t dim_stride, std::size_t dim_size,
                        std::size_t numel)
    {
        for (std::size_t i = 0; i < numel; ++i)
        {
            const auto offsets = offset_calc(i);
            const std::int64_t idx = index[offsets[1]];
            if (idx < 0 || static_cast<std::size_t>(idx) >= dim_size)
                throw std::out_of_range("gather index out of range");
        }

        const tbb::blocked_range<std::size_t> range(
            0, numel, constants::unary_elementwise_grain_size);

        tbb::parallel_for(range, [&](const tbb::blocked_range<std::size_t>& r) {
            for (auto i = r.begin(); i != r.end(); ++i)
            {
                const auto offsets = offset_calc(i);
                const auto idx = static_cast<std::ptrdiff_t>(index[offsets[1]]);
                output[offsets[0]] = input[offsets[2] + idx * dim_stride];
            }
        });
    }

    template <typename T>
    void gather_backward(const T* grad, const std::int64_t* index,
                         T* grad_input, detail::OffsetCalculator<3> offset_calc,
                         std::ptrdiff_t dim_stride, std::size_t dim_size,
                         std::size_t numel, bool unique_indices)
    {
        if constexpr (!std::is_same_v<T, bool>)
        {
            const tbb::blocked_range<std::size_t> range(
                0, numel, constants::unary_elementwise_grain_size);

            if (unique_indices)
            {
                tbb::parallel_for(
                    range, [&](const tbb::blocked_range<std::size_t>& r) {
                        for (auto i = r.begin(); i != r.end(); ++i)
                        {
                            const auto offsets = offset_calc(i);
                            const std::int64_t idx = index[offsets[1]];
                            if (idx >= 0 &&
                                static_cast<std::size_t>(idx) < dim_size)
                                grad_input[offsets[2] +
                                           static_cast<std::ptrdiff_t>(idx) *
                                               dim_stride] = grad[offsets[0]];
                        }
                    });
            }
            else
            {
                tbb::parallel_for(
                    range, [&](const tbb::blocked_range<std::size_t>& r) {
                        for (auto i = r.begin(); i != r.end(); ++i)
                        {
                            const auto offsets = offset_calc(i);
                            const std::int64_t idx = index[offsets[1]];
                            if (idx >= 0 &&
                                static_cast<std::size_t>(idx) < dim_size)
                            {
                                T& dst = grad_input[offsets[2] +
                                                    static_cast<std::ptrdiff_t>(
                                                        idx) *
                                                        dim_stride];
                                std::atomic_ref<T>(dst).fetch_add(
                                    grad[offsets[0]],
                                    std::memory_order_relaxed);
                            }
                        }
                    });
            }
        }
    }

    template <typename T>
    void one_hot_forward(const std::int64_t* indices, T* output,
                         detail::OffsetCalculator<1> in_offset_calc,
                         std::size_t num_classes, std::size_t numel)
    {
        for (std::size_t i = 0; i < numel; ++i)
        {
            const auto offsets = in_offset_calc(i);
            const std::int64_t cls = indices[offsets[0]];
            if (cls < 0 || static_cast<std::size_t>(cls) >= num_classes)
                throw std::out_of_range("one_hot index out of range");
        }

        const tbb::blocked_range<std::size_t> range(
            0, numel, constants::unary_elementwise_grain_size);

        tbb::parallel_for(range, [&](const tbb::blocked_range<std::size_t>& r) {
            for (auto i = r.begin(); i != r.end(); ++i)
            {
                const auto offsets = in_offset_calc(i);
                const auto cls = static_cast<std::size_t>(indices[offsets[0]]);
                output[i * num_classes + cls] = static_cast<T>(1);
            }
        });
    }
} // namespace lighter::cpu
