#include "core/broadcast/broadcast.hpp"

#include <algorithm>
#include <cstddef>
#include <lighter/core/tensor.hpp>
#include <stdexcept>

namespace lighter::detail
{
    BroadcastMetadata make_broadcast_meta(const ShapeType& lhs_shape,
                                          const StridesType& lhs_strides,
                                          const ShapeType& rhs_shape,
                                          const StridesType& rhs_strides)
    {
        const std::size_t ndim = std::max(lhs_shape.size(), rhs_shape.size());

        BroadcastMetadata metadata;

        metadata.output_shape.resize(ndim);
        metadata.lhs_strides.resize(ndim);
        metadata.rhs_strides.resize(ndim);

        for (std::size_t i = 0; i < ndim; ++i)
        {
            const std::size_t lhs_dim =
                (i < lhs_shape.size()) ? lhs_shape[lhs_shape.size() - 1 - i] :
                                         1;
            const std::size_t rhs_dim =
                (i < rhs_shape.size()) ? rhs_shape[rhs_shape.size() - 1 - i] :
                                         1;

            const std::ptrdiff_t lhs_stride =
                (i < lhs_strides.size()) ?
                    lhs_strides[lhs_strides.size() - 1 - i] :
                    0;
            const std::ptrdiff_t rhs_stride =
                (i < rhs_strides.size()) ?
                    rhs_strides[rhs_strides.size() - 1 - i] :
                    0;

            std::size_t output_dim;
            if (lhs_dim == rhs_dim)
                output_dim = lhs_dim;
            else if (lhs_dim == 1)
                output_dim = rhs_dim;
            else if (rhs_dim == 1)
                output_dim = lhs_dim;
            else
                throw std::invalid_argument(
                    "make_broadcast_meta: incompatible tensor shapes for "
                    "broadcasting");

            metadata.output_shape[ndim - 1 - i] = output_dim;
            metadata.lhs_strides[ndim - 1 - i] =
                (lhs_dim == 1 && output_dim != 1) ? 0 : lhs_stride;
            metadata.rhs_strides[ndim - 1 - i] =
                (rhs_dim == 1 && output_dim != 1) ? 0 : rhs_stride;
        }

        return metadata;
    }
} // namespace lighter::detail
