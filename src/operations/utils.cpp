#include "operations/utils.hpp"

#include <cstddef>
#include <format>
#include <stdexcept>

namespace lighter::ops::detail
{
    std::size_t normalize_dim(std::ptrdiff_t dim, std::size_t rank,
                              const char* op_name)
    {
        const auto signed_rank = static_cast<std::ptrdiff_t>(rank);
        if (dim < -signed_rank || dim >= signed_rank)
            throw std::invalid_argument(
                std::format("{}: dim {} is out of range for tensor of rank {}",
                            op_name, dim, rank));
        return static_cast<std::size_t>(dim < 0 ? dim + signed_rank : dim);
    }
} // namespace lighter::ops::detail
