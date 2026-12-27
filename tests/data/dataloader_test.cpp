#include <algorithm>
#include <cstddef>
#include <gtest/gtest.h>
#include <lighter/backend/cuda/availability.hpp>
#include <lighter/core/device.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/data/dataloader.hpp>
#include <lighter/data/dataset.hpp>
#include <lighter/operations/random.hpp>
#include <stdexcept>
#include <vector>

namespace
{
    class IndexDataset final : public lighter::data::Dataset
    {
    public:
        explicit IndexDataset(std::size_t n)
            : n_(n)
        {}

        std::size_t size() const override { return n_; }

        lighter::data::Sample get(std::size_t index) const override
        {
            const float v = static_cast<float>(index);
            return {lighter::Tensor(std::vector<float>{v, v * 10.0f}, {2}),
                    lighter::Tensor(std::vector<float>{v}, {1})};
        }

    private:
        std::size_t n_;
    };
} // namespace

TEST(DataLoaderTest, ValidatesBatchSizeAndBatchesInOrder)
{
    IndexDataset ds(5);
    EXPECT_THROW(lighter::data::DataLoader(ds, 0), std::invalid_argument);

    lighter::data::DataLoader loader(ds, 2, /*shuffle=*/false,
                                     /*drop_last=*/false);
    EXPECT_EQ(loader.size(), 3u);
    EXPECT_EQ(loader.batch_size(), 2u);
    EXPECT_FALSE(loader.shuffle());
    EXPECT_FALSE(loader.drop_last());

    std::vector<std::size_t> batch_sizes;
    std::vector<float> seen_targets;
    for (const auto& [inputs, targets] : loader)
    {
        batch_sizes.push_back(inputs.shape()[0]);
        EXPECT_EQ(inputs.shape()[1], 2u);
        EXPECT_EQ(targets.shape()[1], 1u);
        for (const float v : targets.to_vector<float>())
            seen_targets.push_back(v);
    }

    EXPECT_EQ(batch_sizes, (std::vector<std::size_t>{2, 2, 1}));
    EXPECT_EQ(seen_targets, (std::vector<float>{0, 1, 2, 3, 4}));
}

TEST(DataLoaderTest, DropLastSkipsIncompleteTrailingBatch)
{
    IndexDataset ds(5);
    lighter::data::DataLoader loader(ds, 2, /*shuffle=*/false,
                                     /*drop_last=*/true);
    EXPECT_EQ(loader.size(), 2u);

    std::size_t batches = 0;
    for (const auto& [inputs, targets] : loader)
    {
        EXPECT_EQ(inputs.shape()[0], 2u);
        EXPECT_EQ(targets.shape()[0], 2u);
        ++batches;
    }
    EXPECT_EQ(batches, 2u);
}

TEST(DataLoaderTest, ShuffleUsesManualSeedAndCoversAllSamples)
{
    IndexDataset ds(20);
    lighter::data::DataLoader loader(ds, 4, /*shuffle=*/true);

    lighter::manual_seed(42);
    std::vector<float> epoch1;
    for (const auto& [inputs, targets] : loader)
    {
        (void)inputs;
        const auto t = targets.to_vector<float>();
        epoch1.insert(epoch1.end(), t.begin(), t.end());
    }

    lighter::manual_seed(42);
    std::vector<float> epoch1_repeat;
    for (const auto& [inputs, targets] : loader)
    {
        (void)inputs;
        const auto t = targets.to_vector<float>();
        epoch1_repeat.insert(epoch1_repeat.end(), t.begin(), t.end());
    }

    EXPECT_EQ(epoch1, epoch1_repeat);

    auto sorted = epoch1;
    std::sort(sorted.begin(), sorted.end());
    for (std::size_t i = 0; i < sorted.size(); ++i)
        EXPECT_FLOAT_EQ(sorted[i], static_cast<float>(i));

    // Next epoch without reseeding should produce a different order
    std::vector<float> epoch2;
    for (const auto& [inputs, targets] : loader)
    {
        (void)inputs;
        const auto t = targets.to_vector<float>();
        epoch2.insert(epoch2.end(), t.begin(), t.end());
    }
    EXPECT_NE(epoch1, epoch2);
}

TEST(DataLoaderTest, ToVectorHandlesNonContiguousAndWrongDtype)
{
    const lighter::Tensor mat(std::vector<float>{1, 2, 3, 4, 5, 6}, {2, 3});
    const auto transposed = mat.T();
    EXPECT_FALSE(transposed.is_contiguous());
    EXPECT_EQ(transposed.to_vector<float>(),
              (std::vector<float>{1, 4, 2, 5, 3, 6}));
    EXPECT_THROW(static_cast<void>(mat.to_vector<double>()),
                 std::invalid_argument);
}

#if defined(LIGHTER_ENABLE_CUDA)
TEST(DataLoaderTest, YieldsBatchesOnCuda)
{
    if (!lighter::cuda::is_available())
        GTEST_SKIP() << "CUDA device is not available";

    IndexDataset ds(4);
    lighter::data::DataLoader loader(ds, 2, /*shuffle=*/false,
                                     /*drop_last=*/false,
                                     lighter::Device::CUDA);
    for (const auto& [inputs, targets] : loader)
    {
        EXPECT_EQ(inputs.device(), lighter::Device::CUDA);
        EXPECT_EQ(targets.device(), lighter::Device::CUDA);
        EXPECT_EQ(inputs.shape(), (std::vector<std::size_t>{2, 2}));
        EXPECT_EQ(targets.shape(), (std::vector<std::size_t>{2, 1}));
    }
}
#endif
