#include <algorithm>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <lighter/autograd/no_grad.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/operations/arithmetic.hpp>
#include <lighter/operations/views.hpp>
#include <limits>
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
            lighter::memory::transfer_data(contig.data(), contig.device(),
                                           actual.data(), lighter::Device::CPU,
                                           expected.size() * sizeof(float));
        }
#endif
        for (std::size_t i = 0; i < expected.size(); ++i)
            EXPECT_FLOAT_EQ(actual[i], expected[i]) << "index " << i;
    }

    void expect_values_near(const lighter::Tensor& result,
                            const std::vector<float>& expected,
                            float tol = 1e-5f)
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
            lighter::memory::transfer_data(contig.data(), contig.device(),
                                           actual.data(), lighter::Device::CPU,
                                           expected.size() * sizeof(float));
        }
#endif
        for (std::size_t i = 0; i < expected.size(); ++i)
            EXPECT_NEAR(actual[i], expected[i], tol) << "index " << i;
    }

    std::vector<float> read_values(const lighter::Tensor& result)
    {
        const lighter::Tensor contig =
            result.is_contiguous() ? result : result.copy();
        std::vector<float> actual(contig.size());
        if (contig.size() == 0)
            return actual;
        if (contig.device() == lighter::Device::CPU)
        {
            const auto* data = static_cast<const float*>(contig.data());
            std::copy(data, data + contig.size(), actual.begin());
        }
#ifdef LIGHTER_ENABLE_CUDA
        else
        {
            lighter::memory::transfer_data(contig.data(), contig.device(),
                                           actual.data(), lighter::Device::CPU,
                                           contig.size() * sizeof(float));
        }
#endif
        return actual;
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
        d.backward(lighter::Tensor(std::vector<float>{2.0f, -3.0f, 7.0f}, {3},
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

    void test_elementary_and_rounding(lighter::Device device)
    {
        const lighter::Tensor x(
            std::vector<float>{-2.7f, -1.5f, -0.2f, 0.0f, 0.3f, 1.5f, 2.7f},
            {7}, device);

        expect_values(lighter::abs(x),
                      {2.7f, 1.5f, 0.2f, 0.0f, 0.3f, 1.5f, 2.7f});
        expect_values(x.abs(), {2.7f, 1.5f, 0.2f, 0.0f, 0.3f, 1.5f, 2.7f});

        expect_values(lighter::sign(x),
                      {-1.0f, -1.0f, -1.0f, 0.0f, 1.0f, 1.0f, 1.0f});
        expect_values(x.sign(), {-1.0f, -1.0f, -1.0f, 0.0f, 1.0f, 1.0f, 1.0f});

        // Sign preserves NaN and signed zeros
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const lighter::Tensor special(std::vector<float>{-0.0f, +0.0f, nan},
                                      {3}, device);
        const auto special_sign = read_values(lighter::sign(special));
        ASSERT_EQ(special_sign.size(), 3u);
        EXPECT_TRUE(std::signbit(special_sign[0]));
        EXPECT_EQ(special_sign[0], 0.0f);
        EXPECT_FALSE(std::signbit(special_sign[1]));
        EXPECT_EQ(special_sign[1], 0.0f);
        EXPECT_TRUE(std::isnan(special_sign[2]));

        expect_values(lighter::floor(x),
                      {-3.0f, -2.0f, -1.0f, 0.0f, 0.0f, 1.0f, 2.0f});
        expect_values(x.floor(), {-3.0f, -2.0f, -1.0f, 0.0f, 0.0f, 1.0f, 2.0f});

        expect_values(lighter::ceil(x),
                      {-2.0f, -1.0f, -0.0f, 0.0f, 1.0f, 2.0f, 3.0f});
        expect_values(x.ceil(), {-2.0f, -1.0f, -0.0f, 0.0f, 1.0f, 2.0f, 3.0f});

        expect_values(lighter::round(x),
                      {-3.0f, -2.0f, -0.0f, 0.0f, 0.0f, 2.0f, 3.0f});
        expect_values(x.round(), {-3.0f, -2.0f, -0.0f, 0.0f, 0.0f, 2.0f, 3.0f});

        expect_values(lighter::trunc(x),
                      {-2.0f, -1.0f, -0.0f, 0.0f, 0.0f, 1.0f, 2.0f});
        expect_values(x.trunc(), {-2.0f, -1.0f, -0.0f, 0.0f, 0.0f, 1.0f, 2.0f});

        // Non-contiguous (transposed)
        const lighter::Tensor matrix(
            std::vector<float>{-1.2f, 2.3f, -3.4f, 4.5f}, {2, 2}, device);
        const lighter::Tensor t = lighter::T(matrix);
        expect_values(t.abs(), {1.2f, 3.4f, 2.3f, 4.5f});
        expect_values(t.floor(), {-2.0f, -4.0f, 2.0f, 4.0f});

        // Empty tensor
        const lighter::Tensor empty(std::vector<float>{}, {0, 2}, device);
        EXPECT_EQ(empty.abs().size(), 0u);
        EXPECT_EQ(empty.sign().size(), 0u);
        EXPECT_EQ(empty.floor().size(), 0u);
        EXPECT_EQ(empty.ceil().size(), 0u);
        EXPECT_EQ(empty.round().size(), 0u);
        EXPECT_EQ(empty.trunc().size(), 0u);
    }

    void test_math_and_trig(lighter::Device device)
    {
        const lighter::Tensor pos_vals(
            std::vector<float>{1.0f, 2.0f, 4.0f, 9.0f}, {4}, device);

        expect_values_near(
            lighter::log(pos_vals),
            {std::log(1.0f), std::log(2.0f), std::log(4.0f), std::log(9.0f)});
        expect_values_near(pos_vals.log(), {std::log(1.0f), std::log(2.0f),
                                            std::log(4.0f), std::log(9.0f)});

        expect_values_near(
            lighter::exp(pos_vals),
            {std::exp(1.0f), std::exp(2.0f), std::exp(4.0f), std::exp(9.0f)},
            1e-3f);
        expect_values_near(
            pos_vals.exp(),
            {std::exp(1.0f), std::exp(2.0f), std::exp(4.0f), std::exp(9.0f)},
            1e-3f);

        expect_values_near(lighter::sqrt(pos_vals),
                           {1.0f, std::sqrt(2.0f), 2.0f, 3.0f});
        expect_values_near(pos_vals.sqrt(),
                           {1.0f, std::sqrt(2.0f), 2.0f, 3.0f});

        // Trig & hyperbolic
        const lighter::Tensor angles(
            std::vector<float>{-1.0f, 0.0f, 0.5f, 1.5f}, {4}, device);
        expect_values_near(
            lighter::sin(angles),
            {std::sin(-1.0f), std::sin(0.0f), std::sin(0.5f), std::sin(1.5f)});
        expect_values_near(angles.sin(), {std::sin(-1.0f), std::sin(0.0f),
                                          std::sin(0.5f), std::sin(1.5f)});

        expect_values_near(
            lighter::cos(angles),
            {std::cos(-1.0f), std::cos(0.0f), std::cos(0.5f), std::cos(1.5f)});
        expect_values_near(angles.cos(), {std::cos(-1.0f), std::cos(0.0f),
                                          std::cos(0.5f), std::cos(1.5f)});

        expect_values_near(lighter::tanh(angles),
                           {std::tanh(-1.0f), std::tanh(0.0f), std::tanh(0.5f),
                            std::tanh(1.5f)});
        expect_values_near(angles.tanh(), {std::tanh(-1.0f), std::tanh(0.0f),
                                           std::tanh(0.5f), std::tanh(1.5f)});

        // 0-D scalar
        const lighter::Tensor scalar(std::vector<float>{4.0f}, {}, device);
        expect_values_near(scalar.sqrt(), {2.0f});
        expect_values_near(scalar.log().exp(), {4.0f});

        // Non-contiguous (transposed)
        const lighter::Tensor matrix(
            std::vector<float>{1.0f, 4.0f, 9.0f, 16.0f}, {2, 2}, device);
        expect_values_near(lighter::T(matrix).sqrt(), {1.0f, 3.0f, 2.0f, 4.0f});

        // Empty tensor
        const lighter::Tensor empty(std::vector<float>{}, {0, 3}, device);
        EXPECT_EQ(empty.log().size(), 0u);
        EXPECT_EQ(empty.exp().size(), 0u);
        EXPECT_EQ(empty.sqrt().size(), 0u);
        EXPECT_EQ(empty.sin().size(), 0u);
        EXPECT_EQ(empty.cos().size(), 0u);
        EXPECT_EQ(empty.tanh().size(), 0u);
    }

    void test_unary_math_autograd(lighter::Device device)
    {
        const lighter::Tensor upstream(std::vector<float>{2.0f, -3.0f, 0.5f},
                                       {3}, device);

        // abs: d/dx = sign(x)
        {
            lighter::Tensor x(std::vector<float>{-2.0f, 0.0f, 3.0f}, {3},
                              device);
            x.requires_grad_(true);
            x.abs().backward(upstream);
            ASSERT_TRUE(x.grad().has_value());
            expect_values_near(*x.grad(), {-2.0f, 0.0f, 0.5f});
        }

        // Zero-gradient nodes: sign, floor, ceil, round, trunc
        auto check_zero_grad = [&](auto fn) {
            lighter::Tensor x(std::vector<float>{-1.3f, 0.2f, 2.7f}, {3},
                              device);
            x.requires_grad_(true);
            auto y = fn(x);
            EXPECT_TRUE(y.requires_grad());
            EXPECT_FALSE(y.is_leaf());
            y.backward(upstream);
            ASSERT_TRUE(x.grad().has_value());
            expect_values(*x.grad(), {0.0f, 0.0f, 0.0f});
        };
        check_zero_grad([](const lighter::Tensor& t) {
            return t.sign();
        });
        check_zero_grad([](const lighter::Tensor& t) {
            return t.floor();
        });
        check_zero_grad([](const lighter::Tensor& t) {
            return t.ceil();
        });
        check_zero_grad([](const lighter::Tensor& t) {
            return t.round();
        });
        check_zero_grad([](const lighter::Tensor& t) {
            return t.trunc();
        });

        // log: d/dx = 1 / x
        {
            lighter::Tensor x(std::vector<float>{1.0f, 2.0f, 4.0f}, {3},
                              device);
            x.requires_grad_(true);
            x.log().backward(upstream);
            ASSERT_TRUE(x.grad().has_value());
            expect_values_near(*x.grad(), {2.0f, -1.5f, 0.125f});
        }

        // exp: d/dx = exp(x)
        {
            lighter::Tensor x(std::vector<float>{-1.0f, 0.0f, 1.0f}, {3},
                              device);
            x.requires_grad_(true);
            x.exp().backward(upstream);
            ASSERT_TRUE(x.grad().has_value());
            expect_values_near(*x.grad(),
                               {2.0f * std::exp(-1.0f), -3.0f * std::exp(0.0f),
                                0.5f * std::exp(1.0f)});
        }

        // sqrt: d/dx = 1 / (2 * sqrt(x))
        {
            lighter::Tensor x(std::vector<float>{1.0f, 4.0f, 16.0f}, {3},
                              device);
            x.requires_grad_(true);
            x.sqrt().backward(upstream);
            ASSERT_TRUE(x.grad().has_value());
            expect_values_near(*x.grad(),
                               {2.0f / 2.0f, -3.0f / 4.0f, 0.5f / 8.0f});
        }

        // sin: d/dx = cos(x)
        {
            lighter::Tensor x(std::vector<float>{-0.5f, 0.0f, 1.0f}, {3},
                              device);
            x.requires_grad_(true);
            x.sin().backward(upstream);
            ASSERT_TRUE(x.grad().has_value());
            expect_values_near(*x.grad(),
                               {2.0f * std::cos(-0.5f), -3.0f * std::cos(0.0f),
                                0.5f * std::cos(1.0f)});
        }

        // cos: d/dx = -sin(x)
        {
            lighter::Tensor x(std::vector<float>{-0.5f, 0.0f, 1.0f}, {3},
                              device);
            x.requires_grad_(true);
            x.cos().backward(upstream);
            ASSERT_TRUE(x.grad().has_value());
            expect_values_near(*x.grad(),
                               {-2.0f * std::sin(-0.5f), 3.0f * std::sin(0.0f),
                                -0.5f * std::sin(1.0f)});
        }

        // tanh: d/dx = 1 - tanh(x)^2
        {
            lighter::Tensor x(std::vector<float>{-0.5f, 0.0f, 1.0f}, {3},
                              device);
            x.requires_grad_(true);
            x.tanh().backward(upstream);
            ASSERT_TRUE(x.grad().has_value());
            const auto dt = [](float v) {
                const float t = std::tanh(v);
                return 1.0f - t * t;
            };
            expect_values_near(*x.grad(), {2.0f * dt(-0.5f), -3.0f * dt(0.0f),
                                           0.5f * dt(1.0f)});
        }

        // Chained: exp(log(x)) has gradient 1
        {
            lighter::Tensor x(std::vector<float>{1.0f, 2.5f, 4.0f}, {3},
                              device);
            x.requires_grad_(true);
            x.log().exp().backward(upstream);
            ASSERT_TRUE(x.grad().has_value());
            expect_values_near(*x.grad(), {2.0f, -3.0f, 0.5f});
        }

        // NoGrad disables tracking
        {
            lighter::Tensor x(std::vector<float>{1.0f, 2.0f}, {2}, device);
            x.requires_grad_(true);
            lighter::NoGrad no_grad;
            lighter::Tensor y = x.exp();
            EXPECT_FALSE(y.requires_grad());
            EXPECT_TRUE(y.is_leaf());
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

TEST(UnaryOperationsTest, CPUElementaryAndRounding)
{
    test_elementary_and_rounding(lighter::Device::CPU);
}

TEST(UnaryOperationsTest, CUDAElementaryAndRounding)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_elementary_and_rounding(lighter::Device::CUDA);
}

TEST(UnaryOperationsTest, CPUMathAndTrig)
{
    test_math_and_trig(lighter::Device::CPU);
}

TEST(UnaryOperationsTest, CUDAMathAndTrig)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_math_and_trig(lighter::Device::CUDA);
}

TEST(UnaryOperationsTest, CPUUnaryMathAutograd)
{
    test_unary_math_autograd(lighter::Device::CPU);
}

TEST(UnaryOperationsTest, CUDAUnaryMathAutograd)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_unary_math_autograd(lighter::Device::CUDA);
}
