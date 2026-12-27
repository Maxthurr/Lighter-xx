#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/data/dataloader.hpp>
#include <lighter/operations/random.hpp>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace lighter::data
{
    namespace
    {
        Tensor stack_cpu_tensors(const std::vector<Tensor>& samples)
        {
            const Tensor& first = samples.front();
            const DType dtype = first.dtype();
            const auto& sample_shape = first.shape();
            const std::size_t sample_bytes = first.size() * dtype::size(dtype);

            std::vector<std::size_t> batch_shape;
            batch_shape.reserve(sample_shape.size() + 1);
            batch_shape.push_back(samples.size());
            batch_shape.insert(batch_shape.end(), sample_shape.begin(),
                               sample_shape.end());

            Tensor out = Tensor::empty(batch_shape, dtype, Device::CPU);
            auto* dst = static_cast<std::byte*>(out.data());

            for (std::size_t i = 0; i < samples.size(); ++i)
            {
                const Tensor& sample = samples[i];
                if (sample.shape() != sample_shape)
                    throw std::invalid_argument(
                        "DataLoader samples must all share the same shape");
                if (sample.dtype() != dtype)
                    throw std::invalid_argument(
                        "DataLoader samples must all share the same dtype");
                if (sample.device() != Device::CPU)
                    throw std::invalid_argument(
                        "DataLoader expects dataset samples on CPU");

                const Tensor contiguous =
                    sample.is_contiguous() ? sample : sample.copy();
                if (sample_bytes > 0)
                    std::memcpy(dst + i * sample_bytes, contiguous.data(),
                                sample_bytes);
            }

            return out;
        }
    } // namespace

    DataLoader::Iterator::Iterator(const DataLoader* loader,
                                   std::size_t batch_index)
        : loader_(loader)
        , batch_index_(batch_index)
    {}

    Batch DataLoader::Iterator::operator*() const
    {
        const std::size_t start = batch_index_ * loader_->batch_size_;
        const std::size_t end =
            std::min(start + loader_->batch_size_, loader_->indices_.size());
        const std::size_t count = end - start;

        std::vector<Tensor> inputs;
        std::vector<Tensor> targets;
        inputs.reserve(count);
        targets.reserve(count);

        for (std::size_t i = start; i < end; ++i)
        {
            Sample sample = loader_->dataset_.get(loader_->indices_[i]);
            inputs.push_back(std::move(sample.input));
            targets.push_back(std::move(sample.target));
        }

        // TODO Move stack operation to the Tensor class
        Tensor batch_inputs = stack_cpu_tensors(inputs);
        Tensor batch_targets = stack_cpu_tensors(targets);

        if (loader_->device_ != Device::CPU)
        {
            batch_inputs = batch_inputs.to(loader_->device_);
            batch_targets = batch_targets.to(loader_->device_);
        }

        return {std::move(batch_inputs), std::move(batch_targets)};
    }

    DataLoader::Iterator& DataLoader::Iterator::operator++()
    {
        ++batch_index_;
        return *this;
    }

    bool DataLoader::Iterator::operator==(const Iterator& other) const noexcept
    {
        return loader_ == other.loader_ && batch_index_ == other.batch_index_;
    }

    bool DataLoader::Iterator::operator!=(const Iterator& other) const noexcept
    {
        return !(*this == other);
    }

    DataLoader::DataLoader(const Dataset& dataset, std::size_t batch_size,
                           bool shuffle, bool drop_last, Device device)
        : dataset_(dataset)
        , batch_size_(batch_size)
        , shuffle_(shuffle)
        , drop_last_(drop_last)
        , device_(device)
        , indices_(dataset.size())
    {
        if (batch_size_ == 0)
            throw std::invalid_argument("DataLoader batch_size must be > 0");

        std::iota(indices_.begin(), indices_.end(), std::size_t{0});
    }

    DataLoader::Iterator DataLoader::begin()
    {
        if (shuffle_ && indices_.size() > 1)
        {
            const std::vector<std::int64_t> perm =
                lighter::randperm(indices_.size(), DType::INT64, Device::CPU)
                    .to_vector<std::int64_t>();
            for (std::size_t i = 0; i < indices_.size(); ++i)
                indices_[i] = static_cast<std::size_t>(perm[i]);
        }

        return Iterator(this, 0);
    }

    DataLoader::Iterator DataLoader::end() const noexcept
    {
        return Iterator(this, size());
    }

    std::size_t DataLoader::size() const noexcept
    {
        const std::size_t n = indices_.size();
        if (drop_last_)
            return n / batch_size_;
        return (n + batch_size_ - 1) / batch_size_;
    }
} // namespace lighter::data
