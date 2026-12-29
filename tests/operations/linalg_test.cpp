#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <lighter/autograd/no_grad.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/operations/linalg.hpp>
#include <lighter/operations/reductions.hpp>
#include <lighter/operations/views.hpp>
#include <stdexcept>
#include <vector>

#ifdef LIGHTER_ENABLE_CUDA
#include "memory/data_transfer.hpp"

#include <lighter/backend/cuda/availability.hpp>
#endif

namespace
{
    template <typename T>
    std::vector<T> read_values(const lighter::Tensor& result)
    {
        const lighter::Tensor contig =
            result.is_contiguous() ? result : result.copy();
        std::vector<T> actual(contig.size());
        if (contig.size() == 0)
            return actual;
        if (contig.device() == lighter::Device::CPU)
        {
            const auto* data = static_cast<const T*>(contig.data());
            std::copy(data, data + contig.size(), actual.begin());
        }
#ifdef LIGHTER_ENABLE_CUDA
        else
        {
            lighter::memory::transfer_data(contig.data(), contig.device(),
                                           actual.data(), lighter::Device::CPU,
                                           contig.size() * sizeof(T));
        }
#endif
        return actual;
    }

    template <typename T>
    std::vector<T> ref_matmul(const std::vector<T>& a, const std::vector<T>& b,
                              std::size_t m, std::size_t k, std::size_t n)
    {
        std::vector<T> c(m * n, T{0});
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t p = 0; p < k; ++p)
                for (std::size_t j = 0; j < n; ++j)
                    c[i * n + j] += a[i * k + p] * b[p * n + j];
        return c;
    }

    void expect_near(const lighter::Tensor& result,
                     const std::vector<float>& expected, float tol = 1e-4f)
    {
        const auto actual = read_values<float>(result);
        ASSERT_EQ(actual.size(), expected.size());
        for (std::size_t i = 0; i < expected.size(); ++i)
            EXPECT_NEAR(actual[i], expected[i], tol) << "index " << i;
    }

    bool cuda_available()
    {
#ifdef LIGHTER_ENABLE_CUDA
        return lighter::cuda::is_available();
#else
        return false;
#endif
    }

    void test_basic_and_rectangular(lighter::Device device)
    {
        // (2, 3) @ (3, 2) -> (2, 2)
        const std::vector<float> a_data{1, 2, 3, 4, 5, 6};
        const std::vector<float> b_data{7, 8, 9, 10, 11, 12};
        const lighter::Tensor a(a_data, {2, 3}, device);
        const lighter::Tensor b(b_data, {3, 2}, device);
        const lighter::Tensor c = lighter::matmul(a, b);
        ASSERT_EQ(c.shape(), (std::vector<std::size_t>{2, 2}));
        expect_near(c, {58, 64, 139, 154});
        expect_near(a.matmul(b), {58, 64, 139, 154});
        expect_near(a.mm(b), {58, 64, 139, 154});
    }

    void test_odd_tail_shapes(lighter::Device device)
    {
        // Non-multiple of 4, 6, 16 to exercise scalar fallback + tail loops
        constexpr std::size_t m = 13;
        constexpr std::size_t k = 19;
        constexpr std::size_t n = 35;

        std::vector<float> a_data(m * k);
        std::vector<float> b_data(k * n);
        for (std::size_t i = 0; i < a_data.size(); ++i)
            a_data[i] =
                static_cast<float>(static_cast<std::ptrdiff_t>(i % 7) - 3) *
                0.5f;
        for (std::size_t i = 0; i < b_data.size(); ++i)
            b_data[i] =
                static_cast<float>(static_cast<std::ptrdiff_t>(i % 5) - 2) *
                0.25f;

        const lighter::Tensor a(a_data, {m, k}, device);
        const lighter::Tensor b(b_data, {k, n}, device);
        const lighter::Tensor c = lighter::matmul(a, b);
        ASSERT_EQ(c.shape(), (std::vector<std::size_t>{m, n}));
        expect_near(c, ref_matmul(a_data, b_data, m, k, n));
    }

    void test_large_float_fast_path(lighter::Device device)
    {
        // Large enough to hit AVX2 packed 6x16 on CPU & float4 64x64 on CUDA
        constexpr std::size_t m = 130;
        constexpr std::size_t k = 128;
        constexpr std::size_t n = 144;

        std::vector<float> a_data(m * k);
        std::vector<float> b_data(k * n);
        for (std::size_t i = 0; i < a_data.size(); ++i)
            a_data[i] =
                static_cast<float>(static_cast<std::ptrdiff_t>(i % 11) - 5) *
                0.1f;
        for (std::size_t i = 0; i < b_data.size(); ++i)
            b_data[i] =
                static_cast<float>(static_cast<std::ptrdiff_t>(i % 9) - 4) *
                0.1f;

        const lighter::Tensor a(a_data, {m, k}, device);
        const lighter::Tensor b(b_data, {k, n}, device);
        const lighter::Tensor c = lighter::matmul(a, b);
        ASSERT_EQ(c.shape(), (std::vector<std::size_t>{m, n}));
        expect_near(c, ref_matmul(a_data, b_data, m, k, n), 1e-3f);
    }

    void test_non_contiguous_views(lighter::Device device)
    {
        const std::vector<float> a_data{1, 4, 2, 5, 3, 6};    // (3, 2)
        const std::vector<float> b_data{7, 9, 11, 8, 10, 12}; // (2, 3)
        const lighter::Tensor a(a_data, {3, 2}, device);
        const lighter::Tensor b(b_data, {2, 3}, device);
        // a.T() is (2, 3), b.T() is (3, 2)
        const lighter::Tensor c = lighter::matmul(a.T(), b.T());
        ASSERT_EQ(c.shape(), (std::vector<std::size_t>{2, 2}));
        expect_near(c, {58, 64, 139, 154});
        expect_near(a.T().matmul(b.T()), {58, 64, 139, 154});
        expect_near(a.T().mm(b.T()), {58, 64, 139, 154});
    }

    void test_empty_dimensions(lighter::Device device)
    {
        // k == 0 fills output with zeros
        const lighter::Tensor a0(std::vector<float>{}, {2, 0}, device);
        const lighter::Tensor b0(std::vector<float>{}, {0, 3}, device);
        const lighter::Tensor c0 = lighter::matmul(a0, b0);
        ASSERT_EQ(c0.shape(), (std::vector<std::size_t>{2, 3}));
        expect_near(c0, {0, 0, 0, 0, 0, 0}, 0.0f);

        // m == 0
        const lighter::Tensor am(std::vector<float>{}, {0, 3}, device);
        const lighter::Tensor bm(std::vector<float>{1, 2, 3}, {3, 1}, device);
        const lighter::Tensor cm = lighter::matmul(am, bm);
        ASSERT_EQ(cm.shape(), (std::vector<std::size_t>{0, 1}));
        EXPECT_EQ(cm.size(), 0u);
    }

    void test_other_dtypes(lighter::Device device)
    {
        // double
        const std::vector<double> ad{1.0, 2.0, 3.0, 4.0};
        const std::vector<double> bd{5.0, 6.0, 7.0, 8.0};
        const lighter::Tensor a(ad, {2, 2}, device);
        const lighter::Tensor b(bd, {2, 2}, device);
        const auto cd = read_values<double>(lighter::matmul(a, b));
        EXPECT_EQ(cd, (std::vector<double>{19.0, 22.0, 43.0, 50.0}));

        // int32_t
        const std::vector<std::int32_t> ai{1, 2, 3, 4};
        const std::vector<std::int32_t> bi{2, 0, 1, 2};
        const lighter::Tensor a_i(ai, {2, 2}, device);
        const lighter::Tensor b_i(bi, {2, 2}, device);
        const auto ci = read_values<std::int32_t>(lighter::matmul(a_i, b_i));
        EXPECT_EQ(ci, (std::vector<std::int32_t>{4, 4, 10, 8}));
    }

    void test_autograd(lighter::Device device)
    {
        // C = A @ B, L = sum(C) => G = ones(2, 2)
        // dL/dA = G @ B^T, dL/dB = A^T @ G
        lighter::Tensor a(std::vector<float>{1, 2, 3, 4, 5, 6}, {2, 3}, device);
        lighter::Tensor b(std::vector<float>{7, 8, 9, 10, 11, 12}, {3, 2},
                          device);
        a.requires_grad_(true);
        b.requires_grad_(true);

        lighter::Tensor c = lighter::matmul(a, b);
        lighter::sum(c).backward();

        ASSERT_TRUE(a.grad().has_value());
        ASSERT_TRUE(b.grad().has_value());
        expect_near(*a.grad(), {15, 19, 23, 15, 19, 23});
        expect_near(*b.grad(), {5, 5, 7, 7, 9, 9});

        // One-sided requires_grad (only lhs tracked)
        lighter::Tensor a1(std::vector<float>{1, 2, 3, 4, 5, 6}, {2, 3},
                           device);
        const lighter::Tensor b1(std::vector<float>{7, 8, 9, 10, 11, 12},
                                 {3, 2}, device);
        a1.requires_grad_(true);
        lighter::sum(a1.matmul(b1)).backward();
        ASSERT_TRUE(a1.grad().has_value());
        EXPECT_FALSE(b1.grad().has_value());
        expect_near(*a1.grad(), {15, 19, 23, 15, 19, 23});

        // no_grad skips graph tracking
        {
            lighter::NoGrad guard;
            const lighter::Tensor ng = a.matmul(b);
            EXPECT_FALSE(ng.requires_grad());
        }
    }

    void test_batched_and_broadcasted(lighter::Device device)
    {
        // (2, 2, 3) @ (2, 3, 2) -> (2, 2, 2)
        const std::vector<float> a_data{1, 2, 3, 4, 5, 6, 2, 0, 1, 3, 1, 2};
        const std::vector<float> b_data{7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6};
        const lighter::Tensor a(a_data, {2, 2, 3}, device);
        const lighter::Tensor b(b_data, {2, 3, 2}, device);
        const lighter::Tensor c = lighter::matmul(a, b);
        ASSERT_EQ(c.shape(), (std::vector<std::size_t>{2, 2, 2}));
        expect_near(c, {58, 64, 139, 154, 7, 10, 16, 22});

        // Broadcast 2-D rhs across batch: (2, 2, 3) @ (3, 2) -> (2, 2, 2)
        const std::vector<float> w_data{7, 8, 9, 10, 11, 12};
        lighter::Tensor ab(a_data, {2, 2, 3}, device);
        lighter::Tensor w(w_data, {3, 2}, device);
        ab.requires_grad_(true);
        w.requires_grad_(true);
        const lighter::Tensor cb = ab.matmul(w);
        ASSERT_EQ(cb.shape(), (std::vector<std::size_t>{2, 2, 2}));
        expect_near(cb, {58, 64, 139, 154, 25, 28, 52, 58});

        // Batched + broadcasted autograd: dL/dw sums across batch dim!
        lighter::sum(cb).backward();
        ASSERT_TRUE(ab.grad().has_value());
        ASSERT_TRUE(w.grad().has_value());
        EXPECT_EQ(ab.grad()->shape(), (std::vector<std::size_t>{2, 2, 3}));
        EXPECT_EQ(w.grad()->shape(), (std::vector<std::size_t>{3, 2}));
        expect_near(*ab.grad(),
                    {15, 19, 23, 15, 19, 23, 15, 19, 23, 15, 19, 23});
        // Row sums of (a[0] + a[1]) across batch and M:
        // col0: 1+4+2+3 = 10, col1: 2+5+0+1 = 8, col2: 3+6+1+2 = 12
        expect_near(*w.grad(), {10, 10, 8, 8, 12, 12});

        // 4-D broadcasting: (2, 1, 2, 3) @ (1, 3, 3, 2) -> (2, 3, 2, 2)
        const lighter::Tensor a4(a_data, {2, 1, 2, 3}, device);
        const lighter::Tensor b4(std::vector<float>(18, 1.0f), {1, 3, 3, 2},
                                 device);
        const lighter::Tensor c4 = lighter::matmul(a4, b4);
        ASSERT_EQ(c4.shape(), (std::vector<std::size_t>{2, 3, 2, 2}));
    }
} // namespace

TEST(LinalgTest, BasicCPU)
{
    test_basic_and_rectangular(lighter::Device::CPU);
}

TEST(LinalgTest, OddTailShapesCPU)
{
    test_odd_tail_shapes(lighter::Device::CPU);
}

TEST(LinalgTest, LargeFloatCPU)
{
    test_large_float_fast_path(lighter::Device::CPU);
}

TEST(LinalgTest, NonContiguousViewsCPU)
{
    test_non_contiguous_views(lighter::Device::CPU);
}

TEST(LinalgTest, EmptyDimensionsCPU)
{
    test_empty_dimensions(lighter::Device::CPU);
}

TEST(LinalgTest, OtherDTypesCPU)
{
    test_other_dtypes(lighter::Device::CPU);
}

TEST(LinalgTest, AutogradCPU)
{
    test_autograd(lighter::Device::CPU);
}

TEST(LinalgTest, BatchedAndBroadcastedCPU)
{
    test_batched_and_broadcasted(lighter::Device::CPU);
}

TEST(LinalgTest, RejectsInvalidInputs)
{
    const lighter::Tensor a(std::vector<float>{1, 2, 3, 4}, {2, 2});
    const lighter::Tensor bad_k(std::vector<float>{1, 2, 3, 4, 5, 6}, {3, 2});
    EXPECT_THROW(lighter::matmul(a, bad_k), std::invalid_argument);

    const lighter::Tensor v(std::vector<float>{1, 2}, {2});
    EXPECT_THROW(lighter::matmul(v, v), std::invalid_argument);

    const lighter::Tensor ai(std::vector<std::int32_t>{1, 2, 3, 4}, {2, 2});
    const lighter::Tensor promoted = lighter::matmul(a, ai);
    EXPECT_EQ(promoted.dtype(), lighter::DType::FLOAT32);
    expect_near(promoted, {7.0f, 10.0f, 15.0f, 22.0f});

    const lighter::Tensor ab(std::vector<bool>{true, false, false, true},
                             {2, 2});
    EXPECT_THROW(lighter::matmul(ab, ab), std::invalid_argument);
    EXPECT_THROW(lighter::matmul(a, ab), std::invalid_argument);
}

#ifdef LIGHTER_ENABLE_CUDA
TEST(LinalgTest, BasicCUDA)
{
    if (!cuda_available())
        GTEST_SKIP() << "CUDA device unavailable";
    test_basic_and_rectangular(lighter::Device::CUDA);
}

TEST(LinalgTest, OddTailShapesCUDA)
{
    if (!cuda_available())
        GTEST_SKIP() << "CUDA device unavailable";
    test_odd_tail_shapes(lighter::Device::CUDA);
}

TEST(LinalgTest, LargeFloatCUDA)
{
    if (!cuda_available())
        GTEST_SKIP() << "CUDA device unavailable";
    test_large_float_fast_path(lighter::Device::CUDA);
}

TEST(LinalgTest, NonContiguousViewsCUDA)
{
    if (!cuda_available())
        GTEST_SKIP() << "CUDA device unavailable";
    test_non_contiguous_views(lighter::Device::CUDA);
}

TEST(LinalgTest, EmptyDimensionsCUDA)
{
    if (!cuda_available())
        GTEST_SKIP() << "CUDA device unavailable";
    test_empty_dimensions(lighter::Device::CUDA);
}

TEST(LinalgTest, OtherDTypesCUDA)
{
    if (!cuda_available())
        GTEST_SKIP() << "CUDA device unavailable";
    test_other_dtypes(lighter::Device::CUDA);
}

TEST(LinalgTest, AutogradCUDA)
{
    if (!cuda_available())
        GTEST_SKIP() << "CUDA device unavailable";
    test_autograd(lighter::Device::CUDA);
}

TEST(LinalgTest, BatchedAndBroadcastedCUDA)
{
    if (!cuda_available())
        GTEST_SKIP() << "CUDA device unavailable";
    test_batched_and_broadcasted(lighter::Device::CUDA);
}
#endif
