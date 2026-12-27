/**
 * @file mnist.hpp
 * @brief Dataset implementation for MNIST IDX binary files.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <lighter/data/dataset.hpp>
#include <string>
#include <vector>

namespace lighter::data
{
    /**
     * @brief Loads unzipped MNIST IDX binary files into memory.
     *
     * Expects the standard IDX files inside `root`:
     * - Training (`train = true`): `train-images-idx3-ubyte` and
     *   `train-labels-idx1-ubyte`
     * - Testing (`train = false`): `t10k-images-idx3-ubyte` and
     *   `t10k-labels-idx1-ubyte`
     *
     * Each @ref get() call returns a `{rows * cols}` `FLOAT32` image tensor
     * normalized to `[0, 1]` and a `{10}` one-hot `FLOAT32` target tensor.
     */
    class MNISTDataset : public Dataset
    {
    public:
        /**
         * @brief Constructs and preloads an MNIST dataset split from @p root.
         * @param root Directory containing the unzipped IDX files.
         * @param train If `true`, loads the training split; otherwise test.
         * @throws std::runtime_error If a file cannot be opened, has an invalid
         *         IDX header/magic number, mismatched counts, or is truncated.
         */
        explicit MNISTDataset(const std::string& root, bool train = true);

        /**
         * @brief Returns the number of samples in the dataset.
         * @return Sample count.
         */
        [[nodiscard]] std::size_t size() const override;

        /**
         * @brief Returns the normalized image and one-hot label at @p index.
         * @param index Zero-based sample index.
         * @return @ref Sample with `input` of shape `{rows * cols}` and
         *         `target` of shape `{10}` (both `DType::FLOAT32`).
         * @throws std::out_of_range If `index >= size()`.
         */
        [[nodiscard]] Sample get(std::size_t index) const override;

        /** @brief Returns the image height in pixels. */
        [[nodiscard]] std::size_t rows() const noexcept { return rows_; }

        /** @brief Returns the image width in pixels. */
        [[nodiscard]] std::size_t cols() const noexcept { return cols_; }

    private:
        std::vector<std::uint8_t> images_;
        std::vector<std::uint8_t> labels_;
        std::size_t count_ = 0;
        std::size_t rows_ = 0;
        std::size_t cols_ = 0;
    };
} // namespace lighter::data
