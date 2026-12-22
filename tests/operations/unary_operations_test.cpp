#include <gtest/gtest.h>
#include <lighter/autograd/no_grad.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/operations/arithmetic.hpp>
#include <lighter/operations/views.hpp>

#include <algorithm>
#include <cstddef>
#include <vector>

#ifdef LIGHTER_ENABLE_CUDA
#include "memory/data_transfer.hpp"
#include <lighter/backend/cuda/availability.hpp>
#endif

namespace
{
    void expect_values(const lighter::Tensor& result,
                       const std::vector<float>& expected)
    {
        const lighter::Tensor contig =
            result.is_contiguous() ? result : result.copy();
        ASSERT_EQ(contig.size(), expected.size());
        if (contig.size() == 0)
            return;
        std::vector<float> actual(expected.size());
        if (contig.device() == lighter::Device::CPU)
        {
            const auto* data = static_cast<const float*>(contig.data());
            std::copy(data, data + expected.size(), actual.begin());
        }
#ifdef LIGHTER_ENABLE_CUDA
        else
        {
            lighter::memory::transfer_data(
                contig.data(), contig.device(), actual.data(),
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

    void test_pos_and_neg(lighter::Device device)
    {
        const lighter::Tensor x(std::vector<float>{1.0f, -2.5f, 0.0f, 4.0f},
                                {4}, device);
        expect_values(lighter::pos(x), {1.0f, -2.5f, 0.0f, 4.0f});
        expect_values(+x, {1.0f, -2.5f, 0.0f, 4.0f});
        expect_values(lighter::neg(x), {-1.0f, 2.5f, -0.0f, -4.0f});
        expect_values(-x, {-1.0f, 2.5f, -0.0f, -4.0f});

        // 0-D scalar
        const lighter::Tensor scalar(std::vector<float>{3.5f}, {}, device);
        expect_values(+scalar, {3.5f});
        expect_values(-scalar, {-3.5f});

        // Non-contiguous (transposed)
        const lighter::Tensor matrix(
            std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3},
            device);
        const lighter::Tensor transposed = lighter::T(matrix); // {3, 2}
        const lighter::Tensor t_pos = +transposed;
        const lighter::Tensor t_neg = -transposed;
        EXPECT_EQ(t_pos.data(), transposed.data());
        EXPECT_EQ(t_pos.shape(), (std::vector<std::size_t>{3, 2}));
        EXPECT_EQ(t_neg.shape(), (std::vector<std::size_t>{3, 2}));
        expect_values(t_pos, {1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f});
        expect_values(t_neg, {-1.0f, -4.0f, -2.0f, -5.0f, -3.0f, -6.0f});

        // Empty tensor
        const lighter::Tensor empty(std::vector<float>{}, {0, 3}, device);
        const lighter::Tensor empty_pos = +empty;
        const lighter::Tensor empty_neg = -empty;
        EXPECT_EQ(empty_pos.shape(), (std::vector<std::size_t>{0, 3}));
        EXPECT_EQ(empty_pos.size(), 0);
        EXPECT_EQ(empty_neg.shape(), (std::vector<std::size_t>{0, 3}));
        EXPECT_EQ(empty_neg.size(), 0);
    }

    void test_unary_autograd(lighter::Device device)
    {
        // Unary plus is a no-op (shares storage, creates no autograd node)
        lighter::Tensor x(std::vector<float>{1.0f, -2.0f, 3.0f}, {3}, device);
        x.requires_grad_(true);
        lighter::Tensor y = +x;
        EXPECT_TRUE(y.requires_grad());
        EXPECT_TRUE(y.is_leaf());
        EXPECT_EQ(y.data(), x.data());

        // Unary minus negates upstream gradient
        lighter::Tensor a(std::vector<float>{1.0f, -2.0f, 3.0f}, {3}, device);
        a.requires_grad_(true);
        lighter::Tensor b = -a;
        EXPECT_TRUE(b.requires_grad());
        EXPECT_FALSE(b.is_leaf());
        b.backward(
            lighter::Tensor(std::vector<float>{4.0f, 5.0f, 6.0f}, {3}, device));
        ASSERT_TRUE(a.grad().has_value());
        expect_values(*a.grad(), {-4.0f, -5.0f, -6.0f});

        // Chained double negation: -(-c) has gradient +1
        lighter::Tensor c(std::vector<float>{1.0f, -2.0f, 3.0f}, {3}, device);
        c.requires_grad_(true);
        lighter::Tensor d = -(-c);
        d.backward(
            lighter::Tensor(std::vector<float>{2.0f, -3.0f, 7.0f}, {3},
                            device));
        ASSERT_TRUE(c.grad().has_value());
        expect_values(*c.grad(), {2.0f, -3.0f, 7.0f});

        // NoGrad disables tracking for neg
        {
            lighter::NoGrad no_grad;
            lighter::Tensor untracked_neg = -x;
            EXPECT_FALSE(untracked_neg.requires_grad());
            EXPECT_TRUE(untracked_neg.is_leaf());
        }
    }
} // namespace

TEST(UnaryOperationsTest, CPUPosAndNeg)
{
    test_pos_and_neg(lighter::Device::CPU);
}

TEST(UnaryOperationsTest, CUDAPosAndNeg)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_pos_and_neg(lighter::Device::CUDA);
}

TEST(UnaryOperationsTest, CPUUnaryAutograd)
{
    test_unary_autograd(lighter::Device::CPU);
}

TEST(UnaryOperationsTest, CUDAUnaryAutograd)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_unary_autograd(lighter::Device::CUDA);
}
