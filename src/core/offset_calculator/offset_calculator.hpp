#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <lighter/macros.hpp>
#include <vector>

namespace lighter::detail
{
    template <std::size_t NUM_ARGS> class OffsetCalculator
    {
    public:
        // The constructor assumes that the dimensions match and will not check
        // them
        OffsetCalculator(
            const std::vector<std::size_t>& shapes,
            const std::array<std::vector<std::ptrdiff_t>, NUM_ARGS>& strides,
            const std::array<std::ptrdiff_t, NUM_ARGS>& base_offsets = {})

            : ndims_(shapes.size()), base_offsets_(base_offsets)
        {
            std::copy(shapes.begin(), shapes.end(), shapes_.begin());

            for (std::size_t i = 0; i < NUM_ARGS; ++i)
                std::copy(strides[i].begin(), strides[i].end(),
                          strides_[i].begin());
        }

        [[nodiscard]] LIGHTER_HOST_DEVICE
        std::array<std::ptrdiff_t, NUM_ARGS>
        operator()(std::size_t index) const
        {
            std::array<std::ptrdiff_t, NUM_ARGS> offsets = base_offsets_;
            for (std::size_t axis = ndims_; axis > 0; --axis)
            {
                const std::size_t dim = axis - 1;
                const std::size_t coordinate = index % shapes_[dim];
                index /= shapes_[dim];

                for (std::size_t arg = 0; arg < NUM_ARGS; ++arg)
                    offsets[arg] +=
                        static_cast<std::ptrdiff_t>(coordinate) *
                        strides_[arg][dim];
            }

            return offsets;
        }

    private:
        std::size_t ndims_;
        std::array<std::ptrdiff_t, NUM_ARGS> base_offsets_;
        std::array<std::size_t, LIGHTER_MAX_DIMS> shapes_;
        std::array<std::array<std::ptrdiff_t, LIGHTER_MAX_DIMS>, NUM_ARGS>
            strides_;
    };
} // namespace lighter::detail
