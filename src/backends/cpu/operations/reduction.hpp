#pragma once

#include "backends/cpu/constants.hpp"
#include "core/offset_calculator/offset_calculator.hpp"

#include <cstddef>
#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/parallel_for.h>
#include <oneapi/tbb/parallel_reduce.h>
#include <type_traits>
#include <vector>

namespace lighter::cpu
{
    namespace
    {
        inline constexpr std::size_t parallel_reduce_max_out_numel = 4096;

        template <typename T> constexpr T combine_sum(T lhs, T rhs) noexcept
        {
            if constexpr (std::is_same_v<T, bool>)
                return lhs || rhs;
            else
                return static_cast<T>(lhs + rhs);
        }

        template <typename T>
        void per_input_kernel(const T* input, T* output,
                              detail::OffsetCalculator<2> in_offset_calc,
                              std::size_t in_numel, std::size_t out_numel)
        {
            const tbb::blocked_range<std::size_t> range(
                0, in_numel, constants::binary_elementwise_grain_size);

            const std::vector<T> reduced = tbb::parallel_reduce(
                range, std::vector<T>(out_numel, T{}),
                [&](const tbb::blocked_range<std::size_t>& subrange,
                    std::vector<T> local) {
                    for (std::size_t in_idx = subrange.begin();
                         in_idx != subrange.end(); ++in_idx)
                    {
                        const auto [out_offset, in_offset] =
                            in_offset_calc(in_idx);
                        local[out_offset] =
                            combine_sum<T>(local[out_offset], input[in_offset]);
                    }
                    return local;
                },
                [](std::vector<T> lhs, const std::vector<T>& rhs) {
                    for (std::size_t i = 0; i < lhs.size(); ++i)
                        lhs[i] = combine_sum<T>(lhs[i], rhs[i]);
                    return lhs;
                });

            for (std::size_t i = 0; i < out_numel; ++i)
                output[i] = reduced[i];
        }

        template <typename T>
        void per_output_kernel(const T* input, T* output,
                               detail::OffsetCalculator<2> out_offset_calc,
                               detail::OffsetCalculator<1> reduce_offset_calc,
                               std::size_t out_numel, std::size_t reduce_numel)
        {
            const tbb::blocked_range<std::size_t> range(
                0, out_numel, constants::binary_elementwise_grain_size);

            tbb::parallel_for(
                range, [&](const tbb::blocked_range<std::size_t>& subrange) {
                    for (std::size_t out_idx = subrange.begin();
                         out_idx != subrange.end(); ++out_idx)
                    {
                        const auto [out_offset, in_base_offset] =
                            out_offset_calc(out_idx);

                        T acc{};
                        for (std::size_t r_idx = 0; r_idx < reduce_numel;
                             ++r_idx)
                        {
                            const std::ptrdiff_t in_offset =
                                in_base_offset + reduce_offset_calc(r_idx)[0];
                            acc = combine_sum(acc, input[in_offset]);
                        }
                        output[out_offset] = acc;
                    }
                });
        }
    } // namespace

    template <typename T>
    void
    sum(const T* input, T* output, detail::OffsetCalculator<2> in_offset_calc,
        detail::OffsetCalculator<2> out_offset_calc,
        detail::OffsetCalculator<1> reduce_offset_calc, std::size_t in_numel,
        std::size_t out_numel, std::size_t reduce_numel)
    {
        // Apply a parallel reduce or a parallel for depending on the input and
        // output sizes
        if (out_numel <= parallel_reduce_max_out_numel && in_numel > out_numel)
            per_input_kernel(input, output, in_offset_calc, in_numel,
                             out_numel);
        else
            per_output_kernel(input, output, out_offset_calc,
                              reduce_offset_calc, out_numel, reduce_numel);
    }
} // namespace lighter::cpu
