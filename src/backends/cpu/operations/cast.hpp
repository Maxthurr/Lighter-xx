#pragma once

#include "backends/cpu/constants.hpp"
#include "core/offset_calculator/offset_calculator.hpp"

#include <cstddef>
#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/parallel_for.h>

namespace lighter::cpu
{
    template <typename SrcT, typename DstT>
    void cast_copy(const SrcT* src, DstT* dst,
                   detail::OffsetCalculator<2> offset_calculator,
                   std::size_t numel)
    {
        const tbb::blocked_range<std::size_t> range(
            0, numel, constants::unary_elementwise_grain_size);

        tbb::parallel_for(range, [&](const tbb::blocked_range<std::size_t>& r) {
            for (auto i = r.begin(); i != r.end(); ++i)
            {
                const auto offsets = offset_calculator(i);
                dst[offsets[0]] = static_cast<DstT>(src[offsets[1]]);
            }
        });
    }
} // namespace lighter::cpu
