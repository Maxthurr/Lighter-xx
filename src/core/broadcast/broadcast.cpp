#include "core/broadcast/broadcast.hpp"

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
        const size_t ndim = std::max(lhs_shape.size(), rhs_shape.size());

        BroadcastMetadata metadata;

        metadata.output_shape.resize(ndim);
        metadata.lhs_strides.resize(ndim);
        metadata.rhs_strides.resize(ndim);

        for (size_t i = 0; i < ndim; ++i)
        {
            const size_t lhs_dim = (i < lhs_shape.size()) ?
                                       lhs_shape[lhs_shape.size() - 1 - i] :
                                       1;
            const size_t rhs_dim = (i < rhs_shape.size()) ?
                                       rhs_shape[rhs_shape.size() - 1 - i] :
                                       1;

            const size_t lhs_stride =
                (i < lhs_strides.size()) ?
                    lhs_strides[lhs_strides.size() - 1 - i] :
                    0;
            const size_t rhs_stride =
                (i < rhs_strides.size()) ?
                    rhs_strides[rhs_strides.size() - 1 - i] :
                    0;

            if (lhs_dim != rhs_dim && lhs_dim != 1 && rhs_dim != 1)
                throw std::invalid_argument(
                    "Incompatible tensor shapes for broadcasting");

            const size_t output_dim = std::max(lhs_dim, rhs_dim);
            metadata.output_shape[ndim - 1 - i] = output_dim;
            metadata.lhs_strides[ndim - 1 - i] =
                (lhs_dim == 1 && output_dim != 1) ? 0 : lhs_stride;
            metadata.rhs_strides[ndim - 1 - i] =
                (rhs_dim == 1 && output_dim != 1) ? 0 : rhs_stride;
        }

        return metadata;
    }
} // namespace lighter::detail
