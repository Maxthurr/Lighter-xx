#pragma once

#include <cstddef>
#include <lighter/core/tensor.hpp>
#include <vector>

namespace lighter
{
    using ShapeType = std::vector<std::size_t>;
    using StridesType = std::vector<std::ptrdiff_t>;

    struct BroadcastMetadata
    {
        ShapeType output_shape;
        StridesType lhs_strides;
        StridesType rhs_strides;
    };

    namespace detail
    {
        BroadcastMetadata make_broadcast_meta(const ShapeType& lhs_shape,
                                              const StridesType& lhs_strides,
                                              const ShapeType& rhs_shape,
                                              const StridesType& rhs_strides);
    }
} // namespace lighter
