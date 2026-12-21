#pragma once

#include "backends/cpu/constants.hpp"
#include "core/offset_calculator/offset_calculator.hpp"

#include <cstddef>
#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/parallel_reduce.h>
#include <type_traits>
#include <vector>

namespace lighter::cpu
{
    template <typename T>
    void sum(const T* input, T* output, detail::OffsetCalculator<2> offset_calc,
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
                    const auto [out_offset, in_offset] = offset_calc(in_idx);
                    if constexpr (std::is_same_v<T, bool>)
                        local[out_offset] =
                            local[out_offset] || input[in_offset];
                    else
                        local[out_offset] = static_cast<T>(local[out_offset] +
                                                           input[in_offset]);
                }
                return local;
            },
            [](std::vector<T> lhs, const std::vector<T>& rhs) {
                for (std::size_t i = 0; i < lhs.size(); ++i)
                {
                    if constexpr (std::is_same_v<T, bool>)
                        lhs[i] = lhs[i] || rhs[i];
                    else
                        lhs[i] = static_cast<T>(lhs[i] + rhs[i]);
                }
                return lhs;
            });

        for (std::size_t i = 0; i < out_numel; ++i)
            output[i] = reduced[i];
    }
} // namespace lighter::cpu
