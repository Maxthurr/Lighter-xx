#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <lighter/backend/cuda/availability.hpp>
#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/operations/indexing.hpp>
#include <stdexcept>
#include <vector>

using lighter::Device;
using lighter::DType;
using lighter::Tensor;

TEST(IndexingTest, GatherForwardAndBackwardCPU)
{
    Tensor input(std::vector<float>{10, 20, 30, 40, 50, 60}, {2, 3},
                 Device::CPU, true);
    const Tensor index(std::vector<std::int64_t>{2, 0, 1, 1}, {2, 2},
                       Device::CPU);

    Tensor out = lighter::gather(input, 1, index);
    EXPECT_EQ(out.shape(), (std::vector<std::size_t>{2, 2}));
    EXPECT_EQ(out.to_vector<float>(), (std::vector<float>{30, 10, 50, 50}));

    // Backward accumulates duplicate indices (index 1 appears twice in row 1)
    auto loss = out.sum();
    loss.backward();
    ASSERT_TRUE(input.grad().has_value());
    EXPECT_EQ(input.grad()->to_vector<float>(),
              (std::vector<float>{1, 0, 1, 0, 2, 0}));

    // Non-atomic fast path: index.shape()[dim] == 1
    Tensor input_u(std::vector<float>{10, 20, 30, 40, 50, 60}, {2, 3},
                   Device::CPU, true);
    const Tensor index_u(std::vector<std::int64_t>{2, 0}, {2, 1}, Device::CPU);
    auto loss_u = lighter::gather(input_u, 1, index_u).sum();
    loss_u.backward();
    ASSERT_TRUE(input_u.grad().has_value());
    EXPECT_EQ(input_u.grad()->to_vector<float>(),
              (std::vector<float>{0, 0, 1, 1, 0, 0}));
}

TEST(IndexingTest, GatherHandlesNegativeDimStridedAndErrors)
{
    const Tensor matrix(std::vector<float>{1, 2, 3, 4, 5, 6}, {2, 3},
                        Device::CPU);
    const Tensor t = matrix.T(); // {3, 2}: {{1,4},{2,5},{3,6}}
    const Tensor index(std::vector<std::int64_t>{1, 0, 1}, {3, 1}, Device::CPU);

    const Tensor out = lighter::gather(t, -1, index);
    EXPECT_EQ(out.shape(), (std::vector<std::size_t>{3, 1}));
    EXPECT_EQ(out.to_vector<float>(), (std::vector<float>{4, 2, 6}));

    const Tensor bad_index(std::vector<std::int64_t>{0, 3}, {2, 1},
                           Device::CPU);
    EXPECT_THROW((void)lighter::gather(matrix, 1, bad_index),
                 std::out_of_range);

    const Tensor bad_shape(std::vector<std::int64_t>{0}, {1, 1}, Device::CPU);
    EXPECT_THROW((void)lighter::gather(matrix, 1, bad_shape),
                 std::invalid_argument);
}

TEST(IndexingTest, OneHotCPUAndValidation)
{
    const Tensor idx1d(std::vector<std::int64_t>{2, 0, 1}, {3}, Device::CPU);
    const Tensor oh = lighter::one_hot(idx1d, 3);
    EXPECT_EQ(oh.shape(), (std::vector<std::size_t>{3, 3}));
    EXPECT_EQ(oh.dtype(), DType::INT64);
    EXPECT_EQ(oh.to_vector<std::int64_t>(),
              (std::vector<std::int64_t>{0, 0, 1, 1, 0, 0, 0, 1, 0}));

    // 0-D scalar index with FLOAT32 output
    const Tensor scalar_idx(std::vector<std::int32_t>{3}, {}, Device::CPU);
    const Tensor oh_s = lighter::one_hot(scalar_idx, 5, DType::FLOAT32);
    EXPECT_EQ(oh_s.shape(), (std::vector<std::size_t>{5}));
    EXPECT_EQ(oh_s.dtype(), DType::FLOAT32);
    EXPECT_EQ(oh_s.to_vector<float>(), (std::vector<float>{0, 0, 0, 1, 0}));

    EXPECT_THROW((void)lighter::one_hot(idx1d, 2), std::out_of_range);
    EXPECT_THROW((void)lighter::one_hot(idx1d, 0), std::invalid_argument);
}

#if defined(LIGHTER_ENABLE_CUDA)
TEST(IndexingTest, GatherAndOneHotCUDA)
{
    if (!lighter::cuda::is_available())
        GTEST_SKIP() << "CUDA device unavailable";

    Tensor input(std::vector<float>{10, 20, 30, 40, 50, 60}, {2, 3},
                 Device::CUDA, true);
    const Tensor index(std::vector<std::int64_t>{2, 0, 1, 1}, {2, 2},
                       Device::CUDA);

    Tensor out = lighter::gather(input, 1, index);
    EXPECT_EQ(out.device(), Device::CUDA);
    EXPECT_EQ(out.to_vector<float>(), (std::vector<float>{30, 10, 50, 50}));

    auto loss = out.sum();
    loss.backward();
    ASSERT_TRUE(input.grad().has_value());
    EXPECT_EQ(input.grad()->to_vector<float>(),
              (std::vector<float>{1, 0, 1, 0, 2, 0}));

    const Tensor idx1d(std::vector<std::int64_t>{2, 0, 1}, {3}, Device::CUDA);
    const Tensor oh = lighter::one_hot(idx1d, 3, DType::FLOAT32);
    EXPECT_EQ(oh.device(), Device::CUDA);
    EXPECT_EQ(oh.to_vector<float>(),
              (std::vector<float>{0, 0, 1, 1, 0, 0, 0, 1, 0}));

    // scatter_add on CUDA (accumulates into existing values, including dupes)
    const Tensor base(std::vector<float>{1, 1, 1, 2, 2, 2}, {2, 3},
                      Device::CUDA);
    const Tensor src(std::vector<float>{10, 20, 30, 40}, {2, 2}, Device::CUDA);
    const Tensor out_sa = lighter::scatter_add(base, 1, index, src);
    EXPECT_EQ(out_sa.device(), Device::CUDA);
    EXPECT_EQ(out_sa.to_vector<float>(),
              (std::vector<float>{21, 1, 11, 2, 72, 2}));
}
#endif

TEST(IndexingTest, ScatterAddCPUAndValidation)
{
    Tensor base(std::vector<float>{1, 1, 1, 2, 2, 2}, {2, 3}, Device::CPU);
    const Tensor index(std::vector<std::int64_t>{2, 0, 1, 1}, {2, 2},
                       Device::CPU);
    const Tensor src(std::vector<float>{10, 20, 30, 40}, {2, 2}, Device::CPU);

    const Tensor out = lighter::scatter_add(base, 1, index, src);
    EXPECT_EQ(out.to_vector<float>(),
              (std::vector<float>{21, 1, 11, 2, 72, 2}));
    // base unchanged for out-of-place scatter_add
    EXPECT_EQ(base.to_vector<float>(), (std::vector<float>{1, 1, 1, 2, 2, 2}));

    // In-place unique-indices fast path (index.shape()[dim] == 1)
    const Tensor idx_u(std::vector<std::int64_t>{0, 2}, {2, 1}, Device::CPU);
    const Tensor src_u(std::vector<float>{5, 6}, {2, 1}, Device::CPU);
    lighter::scatter_add_(base, 1, idx_u, src_u);
    EXPECT_EQ(base.to_vector<float>(), (std::vector<float>{6, 1, 1, 2, 2, 8}));

    const Tensor bad_index(std::vector<std::int64_t>{0, 3}, {2, 1},
                           Device::CPU);
    EXPECT_THROW((void)lighter::scatter_add_(base, 1, bad_index, src_u),
                 std::out_of_range);

    Tensor leaf(std::vector<float>{1, 2, 3}, {1, 3}, Device::CPU, true);
    const Tensor idx1(std::vector<std::int64_t>{0}, {1, 1}, Device::CPU);
    const Tensor src1(std::vector<float>{1}, {1, 1}, Device::CPU);
    EXPECT_THROW((void)lighter::scatter_add_(leaf, 1, idx1, src1),
                 std::runtime_error);
}
