#include <lighter/core/tensor.hpp>

#include <gtest/gtest.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

#ifdef LIGHTER_ENABLE_CUDA
#include <lighter/backend/cuda/availability.hpp>
#endif

TEST(TensorTest, ComputesSizeAndStrideForOneDimensionalShape)
{
    const lighter::Tensor tensor({5});

    EXPECT_EQ(tensor.size(), 5);
    EXPECT_EQ(tensor.bytes(), 5 * sizeof(float));
    EXPECT_EQ(tensor.strides(), (std::vector<std::ptrdiff_t>{1}));
}

TEST(TensorTest, ComputesContiguousRowMajorStrides)
{
    const lighter::Tensor tensor({2, 3, 4});

    EXPECT_EQ(tensor.size(), 24);
    EXPECT_EQ(tensor.strides(),
              (std::vector<std::ptrdiff_t>{12, 4, 1}));
}

TEST(TensorTest, RejectsEmptyAndZeroSizedDimensions)
{
    EXPECT_THROW(lighter::Tensor(std::vector<std::size_t>{}),
                 std::invalid_argument);
    EXPECT_THROW(lighter::Tensor(std::vector<std::size_t>{2, 0, 3}),
                 std::invalid_argument);
}

TEST(TensorTest, RejectsElementCountOverflow)
{
    const auto max = std::numeric_limits<std::size_t>::max();
    EXPECT_THROW(
        lighter::Tensor(std::vector<std::size_t>{max, 2},
                        lighter::DType::UINT8),
        std::overflow_error);
}

TEST(TensorTest, RejectsByteCountOverflow)
{
    const auto max = std::numeric_limits<std::size_t>::max();
    const std::size_t count = max / sizeof(double) + 1;
    EXPECT_THROW(
        lighter::Tensor(std::vector<std::size_t>{count},
                        lighter::DType::FLOAT64),
        std::overflow_error);
}

#ifdef LIGHTER_ENABLE_CUDA
TEST(TensorTest, RejectsCUDAWhenNoDeviceIsAvailable)
{
    if (lighter::cuda::is_available())
                        GTEST_SKIP() << "A CUDA device is available";

    EXPECT_THROW(
                        lighter::Tensor(std::vector<std::size_t>{1},
                                        lighter::DType::FLOAT32, lighter::Device::CUDA),
                        std::runtime_error);
}
#else
TEST(TensorTest, RejectsCUDAWhenSupportIsNotCompiled)
{
    EXPECT_THROW(
                        lighter::Tensor(std::vector<std::size_t>{1},
                                        lighter::DType::FLOAT32, lighter::Device::CUDA),
                        std::runtime_error);
}
#endif
