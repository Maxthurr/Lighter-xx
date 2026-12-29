#include <cstdint>
#include <gtest/gtest.h>
#include <lighter/backend/cuda/availability.hpp>
#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/operations/arithmetic.hpp>
#include <lighter/operations/transfer.hpp>
#include <stdexcept>
#include <vector>

using lighter::Device;
using lighter::DType;
using lighter::Slice;
using lighter::Tensor;

TEST(TransferTest, ToSameDTypeSharesStorage)
{
    Tensor a(std::vector<float>{1.0f, 2.0f, 3.0f}, {3}, Device::CPU);
    Tensor b = a.to(DType::FLOAT32);

    EXPECT_EQ(b.dtype(), DType::FLOAT32);
    EXPECT_EQ(b.device(), Device::CPU);
    EXPECT_EQ(b.data(), a.data());
}

TEST(TransferTest, ToDTypeConvertsValuesOnCPU)
{
    Tensor ints(std::vector<std::int32_t>{-2, 0, 3, 5}, {2, 2}, Device::CPU);

    Tensor floats = ints.to(DType::FLOAT32);
    ASSERT_EQ(floats.dtype(), DType::FLOAT32);
    EXPECT_EQ(floats.to_vector<float>(),
              (std::vector<float>{-2.0f, 0.0f, 3.0f, 5.0f}));

    Tensor bools = ints.to(DType::BOOL);
    ASSERT_EQ(bools.dtype(), DType::BOOL);
    EXPECT_EQ(bools.to_vector<bool>(),
              (std::vector<bool>{true, false, true, true}));

    Tensor f64(std::vector<double>{1.9, -2.7, 0.0}, {3}, Device::CPU);
    Tensor truncated = f64.to(DType::INT64);
    ASSERT_EQ(truncated.dtype(), DType::INT64);
    EXPECT_EQ(truncated.to_vector<std::int64_t>(),
              (std::vector<std::int64_t>{1, -2, 0}));
}

TEST(TransferTest, ToDTypeHandlesNonContiguousViewsAndEmptyTensors)
{
    Tensor matrix(std::vector<std::int32_t>{1, 2, 3, 4, 5, 6}, {2, 3},
                  Device::CPU);
    Tensor transposed = matrix.T();
    ASSERT_FALSE(transposed.is_contiguous());

    Tensor cast_t = transposed.to(DType::FLOAT64);
    EXPECT_TRUE(cast_t.is_contiguous());
    EXPECT_EQ(cast_t.shape(), transposed.shape());
    EXPECT_EQ(cast_t.to_vector<double>(),
              (std::vector<double>{1.0, 4.0, 2.0, 5.0, 3.0, 6.0}));

    Tensor sliced = matrix[Slice{0, 2, 1}, Slice{1, 3, 1}];
    Tensor cast_s = sliced.to(DType::UINT8);
    EXPECT_EQ(cast_s.to_vector<std::uint8_t>(),
              (std::vector<std::uint8_t>{2, 3, 5, 6}));

    Tensor empty = Tensor::empty({0, 3}, DType::INT32, Device::CPU);
    Tensor empty_f = empty.to(DType::FLOAT32);
    EXPECT_EQ(empty_f.size(), std::size_t{0});
    EXPECT_EQ(empty_f.dtype(), DType::FLOAT32);
    EXPECT_EQ(empty_f.shape(), empty.shape());
}

TEST(TransferTest, ToDTypeRejectsUnsupportedAndInvalidDTypes)
{
    Tensor a(std::vector<float>{1.0f, 2.0f}, {2}, Device::CPU);
    EXPECT_THROW((void)a.to(DType::FLOAT16), std::invalid_argument);
    EXPECT_THROW((void)a.to(static_cast<DType>(-1)), std::invalid_argument);
    EXPECT_THROW((void)a.to(Device::CPU, DType::FLOAT16),
                 std::invalid_argument);
}

TEST(TransferTest, ToDTypeBackwardCastsGradientBack)
{
    Tensor x(std::vector<float>{1.0f, 2.0f, 3.0f}, {3}, Device::CPU, true);
    Tensor y = x.to(DType::FLOAT64);
    ASSERT_EQ(y.dtype(), DType::FLOAT64);
    ASSERT_TRUE(y.requires_grad());

    Tensor loss = (y * 2.0).sum();
    loss.backward();

    ASSERT_TRUE(x.grad().has_value());
    EXPECT_EQ(x.grad()->dtype(), DType::FLOAT32);
    EXPECT_EQ(x.grad()->to_vector<float>(),
              (std::vector<float>{2.0f, 2.0f, 2.0f}));
}

#if defined(LIGHTER_ENABLE_CUDA)
TEST(TransferTest, ToDTypeAndDeviceWorkOnCUDA)
{
    if (!lighter::cuda::is_available())
        GTEST_SKIP() << "CUDA device unavailable";

    Tensor x(std::vector<float>{1.0f, 2.5f, -3.5f, 0.0f}, {2, 2}, Device::CPU,
             true);

    // Growing cast (float32 -> float64) across devices
    Tensor y = x.to(Device::CUDA, DType::FLOAT64);
    EXPECT_EQ(y.device(), Device::CUDA);
    EXPECT_EQ(y.dtype(), DType::FLOAT64);
    EXPECT_EQ(y.to_vector<double>(),
              (std::vector<double>{1.0, 2.5, -3.5, 0.0}));

    // Same-device CUDA cast (float64 -> int32)
    Tensor ints = y.to(DType::INT32);
    EXPECT_EQ(ints.device(), Device::CUDA);
    EXPECT_EQ(ints.dtype(), DType::INT32);
    EXPECT_EQ(ints.to_vector<std::int32_t>(),
              (std::vector<std::int32_t>{1, 2, -3, 0}));

    // Backward through combined device + dtype transfer
    Tensor loss = (y * 3.0).sum();
    loss.backward();

    ASSERT_TRUE(x.grad().has_value());
    EXPECT_EQ(x.grad()->device(), Device::CPU);
    EXPECT_EQ(x.grad()->dtype(), DType::FLOAT32);
    EXPECT_EQ(x.grad()->to_vector<float>(),
              (std::vector<float>{3.0f, 3.0f, 3.0f, 3.0f}));

    // Shrinking cast (float64 -> float32) across devices
    Tensor back = y.to(Device::CPU, DType::FLOAT32);
    EXPECT_EQ(back.device(), Device::CPU);
    EXPECT_EQ(back.dtype(), DType::FLOAT32);
    EXPECT_EQ(back.to_vector<float>(),
              (std::vector<float>{1.0f, 2.5f, -3.5f, 0.0f}));
}
#endif
