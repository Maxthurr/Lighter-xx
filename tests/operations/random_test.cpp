#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <lighter/autograd/no_grad.hpp>
#include <lighter/backend/cuda/availability.hpp>
#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/operations/random.hpp>
#include <stdexcept>
#include <vector>

namespace
{
    template <typename T> std::vector<T> to_host_vec(const lighter::Tensor& t)
    {
        const lighter::Tensor cpu_t = t.device() == lighter::Device::CPU ?
                                          t.copy() :
                                          t.to(lighter::Device::CPU);
        const auto* ptr = static_cast<const T*>(cpu_t.data());
        return std::vector<T>(ptr, ptr + cpu_t.size());
    }

    template <typename T>
    void expect_vec_eq(const std::vector<T>& a, const std::vector<T>& b)
    {
        ASSERT_EQ(a.size(), b.size());
        for (std::size_t i = 0; i < a.size(); ++i)
            EXPECT_EQ(a[i], b[i]) << "mismatch at index " << i;
    }
} // namespace

TEST(RandomOpsTest, ManualSeedMakesRandDeterministic)
{
    lighter::manual_seed(42);
    const auto a = lighter::rand({17}, lighter::DType::FLOAT32);

    lighter::manual_seed(42);
    const auto b = lighter::rand({17}, lighter::DType::FLOAT32);

    expect_vec_eq(to_host_vec<float>(a), to_host_vec<float>(b));
}

TEST(RandomOpsTest, ConsecutiveCallsAdvanceOffset)
{
    lighter::manual_seed(123);
    const auto a = lighter::rand({32}, lighter::DType::FLOAT32);
    const auto b = lighter::rand({32}, lighter::DType::FLOAT32);

    const auto va = to_host_vec<float>(a);
    const auto vb = to_host_vec<float>(b);

    bool any_different = false;
    for (std::size_t i = 0; i < va.size(); ++i)
    {
        if (va[i] != vb[i])
        {
            any_different = true;
            break;
        }
    }
    EXPECT_TRUE(any_different);
}

TEST(RandomOpsTest, UniformRespectsRangeAndDtypes)
{
    lighter::manual_seed(7);
    auto f32 = lighter::Tensor::empty({1025}, lighter::DType::FLOAT32);
    lighter::uniform_(f32, -2.5, 3.5);
    for (const float v : to_host_vec<float>(f32))
    {
        EXPECT_GE(v, -2.5f);
        EXPECT_LT(v, 3.5f);
    }

    auto f64 = lighter::Tensor::empty({1023}, lighter::DType::FLOAT64);
    lighter::uniform_(f64, 10.0, 20.0);
    for (const double v : to_host_vec<double>(f64))
    {
        EXPECT_GE(v, 10.0);
        EXPECT_LT(v, 20.0);
    }
}

TEST(RandomOpsTest, RandSupportsRequiresGradAndEmptyTensor)
{
    lighter::manual_seed(99);
    const auto t = lighter::rand({4, 5}, lighter::DType::FLOAT32,
                                 lighter::Device::CPU, true);
    EXPECT_TRUE(t.requires_grad());
    EXPECT_TRUE(t.is_leaf());
    EXPECT_EQ(t.size(), 20u);

    const auto empty = lighter::rand({0}, lighter::DType::FLOAT32);
    EXPECT_EQ(empty.size(), 0u);
}

TEST(RandomOpsTest, UniformValidatesInputs)
{
    auto int_t = lighter::Tensor::empty({4}, lighter::DType::INT32);
    EXPECT_THROW(lighter::uniform_(int_t), std::invalid_argument);
    EXPECT_THROW(lighter::rand({4}, lighter::DType::BOOL),
                 std::invalid_argument);

    auto f32 = lighter::Tensor::empty({4, 4}, lighter::DType::FLOAT32);
    EXPECT_THROW(lighter::uniform_(f32, 2.0, 1.0), std::invalid_argument);

    auto view = f32.T();
    EXPECT_THROW(lighter::uniform_(view), std::logic_error);

    auto leaf = lighter::Tensor::empty({4}, lighter::DType::FLOAT32,
                                       lighter::Device::CPU);
    leaf.requires_grad_(true);
    EXPECT_THROW(lighter::uniform_(leaf), std::runtime_error);
    {
        lighter::NoGrad guard;
        EXPECT_NO_THROW(lighter::uniform_(leaf));
    }
    EXPECT_EQ(leaf.version(), 1u);
}

#if defined(LIGHTER_ENABLE_CUDA)
TEST(RandomOpsTest, CpuAndCudaMatchBitForBit)
{
    if (!lighter::cuda::is_available())
        GTEST_SKIP() << "CUDA device is not available";

    lighter::manual_seed(2026);
    const auto cpu_f32 =
        lighter::rand({4099}, lighter::DType::FLOAT32, lighter::Device::CPU);

    lighter::manual_seed(2026);
    const auto cuda_f32 =
        lighter::rand({4099}, lighter::DType::FLOAT32, lighter::Device::CUDA);

    expect_vec_eq(to_host_vec<float>(cpu_f32), to_host_vec<float>(cuda_f32));

    lighter::manual_seed(4242);
    const auto cpu_f64 =
        lighter::rand({2051}, lighter::DType::FLOAT64, lighter::Device::CPU);

    lighter::manual_seed(4242);
    const auto cuda_f64 =
        lighter::rand({2051}, lighter::DType::FLOAT64, lighter::Device::CUDA);

    expect_vec_eq(to_host_vec<double>(cpu_f64), to_host_vec<double>(cuda_f64));
}

TEST(RandomOpsTest, CpuAndCudaNormalMatch)
{
    if (!lighter::cuda::is_available())
        GTEST_SKIP() << "CUDA device is not available";

    lighter::manual_seed(2026);
    const auto cpu_f32 =
        lighter::randn({4099}, lighter::DType::FLOAT32, lighter::Device::CPU);

    lighter::manual_seed(2026);
    const auto cuda_f32 =
        lighter::randn({4099}, lighter::DType::FLOAT32, lighter::Device::CUDA);

    const auto cf32 = to_host_vec<float>(cpu_f32);
    const auto gf32 = to_host_vec<float>(cuda_f32);
    ASSERT_EQ(cf32.size(), gf32.size());
    for (std::size_t i = 0; i < cf32.size(); ++i)
        EXPECT_NEAR(cf32[i], gf32[i], 1e-5f) << "mismatch at index " << i;

    lighter::manual_seed(4242);
    const auto cpu_f64 =
        lighter::randn({2051}, lighter::DType::FLOAT64, lighter::Device::CPU);

    lighter::manual_seed(4242);
    const auto cuda_f64 =
        lighter::randn({2051}, lighter::DType::FLOAT64, lighter::Device::CUDA);

    const auto cf64 = to_host_vec<double>(cpu_f64);
    const auto gf64 = to_host_vec<double>(cuda_f64);
    ASSERT_EQ(cf64.size(), gf64.size());
    for (std::size_t i = 0; i < cf64.size(); ++i)
        EXPECT_NEAR(cf64[i], gf64[i], 1e-12) << "mismatch at index " << i;
}
#endif

TEST(RandomOpsTest, NormalRespectsMeanStdAndDtypes)
{
    lighter::manual_seed(17);
    auto f32 = lighter::Tensor::empty({20001}, lighter::DType::FLOAT32);
    lighter::normal_(f32, 3.0, 2.0);
    const auto vf32 = to_host_vec<float>(f32);
    double sum = 0.0;
    double sum_sq = 0.0;
    for (const float v : vf32)
    {
        ASSERT_TRUE(std::isfinite(v));
        sum += static_cast<double>(v);
        sum_sq += static_cast<double>(v) * static_cast<double>(v);
    }
    const double n32 = static_cast<double>(vf32.size());
    const double mean32 = sum / n32;
    const double std32 = std::sqrt(sum_sq / n32 - mean32 * mean32);
    EXPECT_NEAR(mean32, 3.0, 0.06);
    EXPECT_NEAR(std32, 2.0, 0.06);

    auto f64 = lighter::Tensor::empty({20001}, lighter::DType::FLOAT64);
    lighter::normal_(f64, -1.5, 0.5);
    const auto vf64 = to_host_vec<double>(f64);
    sum = 0.0;
    sum_sq = 0.0;
    for (const double v : vf64)
    {
        ASSERT_TRUE(std::isfinite(v));
        sum += v;
        sum_sq += v * v;
    }
    const double n64 = static_cast<double>(vf64.size());
    const double mean64 = sum / n64;
    const double std64 = std::sqrt(sum_sq / n64 - mean64 * mean64);
    EXPECT_NEAR(mean64, -1.5, 0.02);
    EXPECT_NEAR(std64, 0.5, 0.02);

    auto zero_std = lighter::Tensor::empty({16}, lighter::DType::FLOAT32);
    lighter::normal_(zero_std, 4.25, 0.0);
    for (const float v : to_host_vec<float>(zero_std))
        EXPECT_FLOAT_EQ(v, 4.25f);
}

TEST(RandomOpsTest, ManualSeedMakesRandnDeterministicAndValidatesInputs)
{
    lighter::manual_seed(555);
    const auto a = lighter::randn({25}, lighter::DType::FLOAT32);
    lighter::manual_seed(555);
    const auto b = lighter::randn({25}, lighter::DType::FLOAT32);
    expect_vec_eq(to_host_vec<float>(a), to_host_vec<float>(b));

    const auto tracked = lighter::randn({3, 4}, lighter::DType::FLOAT32,
                                        lighter::Device::CPU, true);
    EXPECT_TRUE(tracked.requires_grad());
    EXPECT_TRUE(tracked.is_leaf());

    const auto empty = lighter::randn({0}, lighter::DType::FLOAT32);
    EXPECT_EQ(empty.size(), 0u);

    auto int_t = lighter::Tensor::empty({4}, lighter::DType::INT32);
    EXPECT_THROW(lighter::normal_(int_t), std::invalid_argument);
    EXPECT_THROW(lighter::randn({4}, lighter::DType::BOOL),
                 std::invalid_argument);

    auto f32 = lighter::Tensor::empty({4, 4}, lighter::DType::FLOAT32);
    EXPECT_THROW(lighter::normal_(f32, 0.0, -1.0), std::invalid_argument);

    auto view = f32.T();
    EXPECT_THROW(lighter::normal_(view), std::logic_error);

    auto leaf = lighter::Tensor::empty({4}, lighter::DType::FLOAT32,
                                       lighter::Device::CPU);
    leaf.requires_grad_(true);
    EXPECT_THROW(lighter::normal_(leaf), std::runtime_error);
    {
        lighter::NoGrad guard;
        EXPECT_NO_THROW(lighter::normal_(leaf));
    }
    EXPECT_EQ(leaf.version(), 1u);
}

TEST(RandomOpsTest, TensorStaticWrappersMatchFreeFunctions)
{
    lighter::manual_seed(321);
    const auto free_rand = lighter::rand({12}, lighter::DType::FLOAT32);
    lighter::manual_seed(321);
    const auto static_rand =
        lighter::Tensor::rand({12}, lighter::DType::FLOAT32);
    expect_vec_eq(to_host_vec<float>(free_rand),
                  to_host_vec<float>(static_rand));

    lighter::manual_seed(654);
    const auto free_randn = lighter::randn({12}, lighter::DType::FLOAT64);
    lighter::manual_seed(654);
    const auto static_randn =
        lighter::Tensor::randn({12}, lighter::DType::FLOAT64);
    expect_vec_eq(to_host_vec<double>(free_randn),
                  to_host_vec<double>(static_randn));
}

TEST(RandomOpsTest, RandpermProducesValidDeterministicPermutation)
{
    EXPECT_THROW(
        static_cast<void>(lighter::randperm(5, lighter::DType::FLOAT32)),
        std::invalid_argument);
    EXPECT_EQ(lighter::randperm(0).size(), 0u);

    lighter::manual_seed(42);
    const auto p1 = lighter::randperm(25);
    lighter::manual_seed(42);
    const auto p2 = lighter::randperm(25);

    const auto v1 = to_host_vec<std::int64_t>(p1);
    const auto v2 = to_host_vec<std::int64_t>(p2);
    expect_vec_eq(v1, v2);

    auto sorted = v1;
    std::sort(sorted.begin(), sorted.end());
    for (std::size_t i = 0; i < sorted.size(); ++i)
        EXPECT_EQ(sorted[i], static_cast<std::int64_t>(i));

    const auto p3 = lighter::randperm(25);
    EXPECT_NE(v1, to_host_vec<std::int64_t>(p3));

    const auto p32 = lighter::randperm(10, lighter::DType::INT32);
    EXPECT_EQ(p32.dtype(), lighter::DType::INT32);
    EXPECT_EQ(p32.size(), 10u);
}
