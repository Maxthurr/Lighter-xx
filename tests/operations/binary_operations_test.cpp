#include <gtest/gtest.h>
#include <lighter/core/tensor.hpp>
#include <lighter/operations/arithmetic.hpp>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

#ifdef LIGHTER_ENABLE_CUDA
#include <lighter/backend/cuda/availability.hpp>
#include "memory/data_transfer.hpp"
#endif

namespace
{
    void expect_values(const lighter::Tensor& result,
                       const std::vector<float>& expected)
    {
        ASSERT_EQ(result.size(), expected.size());
        std::vector<float> actual(expected.size());
        if (result.device() == lighter::Device::CPU)
        {
            const auto* data = static_cast<const float*>(result.data());
            std::copy(data, data + expected.size(), actual.begin());
        }
#ifdef LIGHTER_ENABLE_CUDA
        else
        {
            lighter::memory::transfer_data(
                result.data(), result.device(), actual.data(),
                lighter::Device::CPU, expected.size() * sizeof(float));
        }
#endif
        for (std::size_t i = 0; i < expected.size(); ++i)
            EXPECT_FLOAT_EQ(actual[i], expected[i]) << "index " << i;
    }

    bool cuda_available()
    {
#ifdef LIGHTER_ENABLE_CUDA
        return lighter::cuda::is_available();
#else
        return false;
#endif
    }

    void test_elementwise(lighter::Device device)
    {
        const lighter::Tensor lhs(std::vector<float>{1.0f, 8.0f, -6.0f, 12.0f},
                                  {4}, device);
        const lighter::Tensor rhs(std::vector<float>{2.0f, 2.0f, 3.0f, -4.0f},
                                  {4}, device);
        expect_values(lighter::add(lhs, rhs), {3.0f, 10.0f, -3.0f, 8.0f});
        expect_values(lighter::sub(lhs, rhs), {-1.0f, 6.0f, -9.0f, 16.0f});
        expect_values(lighter::mul(lhs, rhs), {2.0f, 16.0f, -18.0f, -48.0f});
        expect_values(lighter::div(lhs, rhs), {0.5f, 4.0f, -2.0f, -3.0f});
    }

    void test_broadcast(lighter::Device device)
    {
        const lighter::Tensor matrix(
            std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f},
            {2, 3}, device);
        const lighter::Tensor row(std::vector<float>{10.0f, 20.0f, 30.0f},
                                  {3}, device);
        const lighter::Tensor result = lighter::add(matrix, row);
        EXPECT_EQ(result.shape(), (std::vector<std::size_t>{2, 3}));
        expect_values(result, {11.0f, 22.0f, 33.0f, 14.0f, 25.0f, 36.0f});

        const lighter::Tensor column(std::vector<float>{100.0f, 200.0f},
                                     {2, 1}, device);
        expect_values(lighter::sub(matrix, column), {-99.0f, -98.0f, -97.0f,
                                                     -196.0f, -195.0f, -194.0f});

        const lighter::Tensor scalar(std::vector<float>{2.0f}, {1}, device);
        expect_values(lighter::mul(matrix, scalar),
                      {2.0f, 4.0f, 6.0f, 8.0f, 10.0f, 12.0f});
    }

    void test_edges(lighter::Device device)
    {
        const lighter::Tensor empty_a(std::vector<float>{}, {0, 3}, device);
        const lighter::Tensor empty_b(std::vector<float>{0.0f, 0.0f, 0.0f},
                                      {1, 3}, device);
        const lighter::Tensor empty_result = lighter::add(empty_a, empty_b);
        EXPECT_EQ(empty_result.shape(), (std::vector<std::size_t>{0, 3}));
        EXPECT_EQ(empty_result.size(), 0);

        const lighter::Tensor singleton(std::vector<float>{7.0f}, {1, 1},
                                        device);
        const lighter::Tensor values(std::vector<float>{2.0f, 3.0f, 4.0f},
                                     {1, 3}, device);
        expect_values(lighter::add(singleton, values), {9.0f, 10.0f, 11.0f});

        const lighter::Tensor incompatible(std::vector<float>{1.0f, 2.0f},
                                           {2}, device);
        const lighter::Tensor other(std::vector<float>{1.0f, 2.0f, 3.0f},
                                    {3}, device);
        EXPECT_THROW(lighter::add(incompatible, other), std::invalid_argument);
    }
} // namespace

TEST(BinaryOperationsTest, CPUElementwiseArithmetic)
{
    test_elementwise(lighter::Device::CPU);
}

TEST(BinaryOperationsTest, CPUBroadcasting)
{
    test_broadcast(lighter::Device::CPU);
}

TEST(BinaryOperationsTest, CPUEdgeCases)
{
    test_edges(lighter::Device::CPU);
}

TEST(BinaryOperationsTest, CUDAElementwiseArithmetic)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_elementwise(lighter::Device::CUDA);
}

TEST(BinaryOperationsTest, CUDABroadcasting)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_broadcast(lighter::Device::CUDA);
}

TEST(BinaryOperationsTest, CUDAEdgeCases)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_edges(lighter::Device::CUDA);
}
