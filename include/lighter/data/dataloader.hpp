/**
 * @file dataloader.hpp
 * @brief Mini-batch iterator and epoch shuffler over a @ref Dataset.
 */

#pragma once

#include <cstddef>
#include <lighter/core/device.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/data/dataset.hpp>
#include <vector>

namespace lighter::data
{
    /** @brief A collated mini-batch of input and target tensors. */
    struct Batch
    {
        Tensor inputs;
        Tensor targets;
    };

    /**
     * @brief Iterates over a @ref Dataset in mini-batches, with optional epoch
     *        shuffling and device transfer.
     */
    class DataLoader
    {
    public:
        /**
         * @brief Constructs a `DataLoader` over @p dataset.
         * @param dataset Non-owning reference to the dataset (must outlive the
         *                loader).
         * @param batch_size Number of samples per batch (must be non-zero).
         * @param shuffle If `true`, shuffles sample order at the start of each
         *                epoch in @ref begin().
         * @param drop_last If `true`, discards the final batch when it has
         *                  fewer than @p batch_size samples.
         * @param device Target device for yielded batch tensors.
         * @throws std::invalid_argument If @p batch_size is zero.
         */
        DataLoader(const Dataset& dataset, std::size_t batch_size,
                   bool shuffle = false, bool drop_last = false,
                   Device device = Device::CPU);

        /** @brief Forward iterator yielding one collated @ref Batch at a time.
         */
        class Iterator
        {
        public:
            Iterator(const DataLoader* loader, std::size_t batch_index);

            Batch operator*() const;
            Iterator& operator++();
            bool operator==(const Iterator& other) const noexcept;
            bool operator!=(const Iterator& other) const noexcept;

        private:
            const DataLoader* loader_;
            std::size_t batch_index_;
        };

        /**
         * @brief Starts a new epoch (shuffling indices if `shuffle` is true)
         *        and returns an iterator to the first batch.
         */
        [[nodiscard]] Iterator begin();

        /** @brief Returns the past-the-end iterator for the current epoch. */
        [[nodiscard]] Iterator end() const noexcept;

        /** @brief Returns the number of batches yielded per epoch. */
        [[nodiscard]] std::size_t size() const noexcept;

        /** @brief Returns the configured batch size. */
        [[nodiscard]] std::size_t batch_size() const noexcept
        {
            return batch_size_;
        }

        /** @brief Reports whether sample indices are shuffled each epoch. */
        [[nodiscard]] bool shuffle() const noexcept { return shuffle_; }

        /** @brief Reports whether an incomplete trailing batch is dropped. */
        [[nodiscard]] bool drop_last() const noexcept { return drop_last_; }

        /** @brief Returns the target device for yielded batches. */
        [[nodiscard]] Device device() const noexcept { return device_; }

    private:
        const Dataset& dataset_;
        std::size_t batch_size_;
        bool shuffle_;
        bool drop_last_;
        Device device_;
        std::vector<std::size_t> indices_;
    };
} // namespace lighter::data
