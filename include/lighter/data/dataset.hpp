/**
 * @file dataset.hpp
 * @brief Base dataset interface and sample container for data loading.
 */

#pragma once

#include <cstddef>
#include <lighter/core/tensor.hpp>

namespace lighter::data
{
    /** @brief A single `(input, target)` pair returned by a @ref Dataset. */
    struct Sample
    {
        Tensor input;
        Tensor target;
    };

    /**
     * @brief Abstract map-style dataset interface indexed by sample position.
     *
     * Custom datasets derive from this class and implement @ref size() and
     * @ref get() for use with @ref DataLoader.
     */
    class Dataset
    {
    public:
        virtual ~Dataset() = default;

        /** @brief Returns the total number of samples in the dataset. */
        virtual std::size_t size() const = 0;

        /**
         * @brief Returns the sample at @p index.
         * @param index Zero-based sample index in `[0, size())`.
         * @throws std::out_of_range If @p index is outside `[0, size())`
         *                           (implementation-defined).
         */
        virtual Sample get(std::size_t index) const = 0;
    };
} // namespace lighter::data
