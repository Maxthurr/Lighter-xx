#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <lighter/autograd/no_grad.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/operations/arithmetic.hpp>
#include <lighter/operations/reductions.hpp>
#include <lighter/operations/views.hpp>
#include <limits>
#include <stdexcept>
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
        ASSERT_EQ(result.size(), expected.size());
        std::vector<float> actual(expected.size());
        if (result.size() == 0)
            return;
        if (result.device() == lighter::Device::CPU)
        {
            const auto* data = static_cast<const float*>(result.data());
            std::copy(data, data + expected.size(), actual.begin());
        }
#ifdef LIGHTER_ENABLE_CUDA
        else
        {
            lighter::memory::transfer_data(result.data(), result.device(),
                                           actual.data(), lighter::Device::CPU,
                                           expected.size() * sizeof(float));
        }
#endif
        for (std::size_t i = 0; i < expected.size(); ++i)
            EXPECT_FLOAT_EQ(actual[i], expected[i]) << "index " << i;
    }

    void expect_indices(const lighter::Tensor& result,
                        const std::vector<std::int64_t>& expected)
    {
        EXPECT_EQ(result.dtype(), lighter::DType::INT64);
        ASSERT_EQ(result.size(), expected.size());
        const auto actual = result.to_vector<std::int64_t>();
        for (std::size_t i = 0; i < expected.size(); ++i)
            EXPECT_EQ(actual[i], expected[i]) << "index " << i;
    }

    bool cuda_available()
    {
#ifdef LIGHTER_ENABLE_CUDA
        return lighter::cuda::is_available();
#else
        return false;
#endif
    }

    void test_sum_all(lighter::Device device)
    {
        const lighter::Tensor matrix(
            std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3},
            device);
        const lighter::Tensor total = lighter::sum(matrix);
        EXPECT_EQ(total.shape(), (std::vector<std::size_t>{}));
        expect_values(total, {21.0f});

        // 0-D scalar
        const lighter::Tensor scalar(std::vector<float>{7.5f}, {}, device);
        const lighter::Tensor scalar_sum = lighter::sum(scalar);
        EXPECT_EQ(scalar_sum.shape(), (std::vector<std::size_t>{}));
        expect_values(scalar_sum, {7.5f});

        // Non-contiguous (transposed)
        const lighter::Tensor transposed = lighter::T(matrix);
        expect_values(lighter::sum(transposed), {21.0f});

        // Larger full reduction
        std::vector<float> large_data(10000, 1.0f);
        const lighter::Tensor large(large_data, {10000}, device);
        expect_values(lighter::sum(large), {10000.0f});
    }

    void test_sum_dims(lighter::Device device)
    {
        const lighter::Tensor tensor(
            std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3},
            device);

        // Single dim, keepdim = false
        const lighter::Tensor sum0 = lighter::sum(tensor, 0);
        EXPECT_EQ(sum0.shape(), (std::vector<std::size_t>{3}));
        expect_values(sum0, {5.0f, 7.0f, 9.0f});

        // Negative dim, keepdim = true
        const lighter::Tensor sum1 = lighter::sum(tensor, -1, true);
        EXPECT_EQ(sum1.shape(), (std::vector<std::size_t>{2, 1}));
        expect_values(sum1, {6.0f, 15.0f});

        // Multiple dims
        const lighter::Tensor tensor3d(
            std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f},
            {2, 2, 2}, device);
        const lighter::Tensor multi =
            lighter::sum(tensor3d, std::vector<std::ptrdiff_t>{0, 2}, false);
        EXPECT_EQ(multi.shape(), (std::vector<std::size_t>{2}));
        expect_values(multi, {14.0f, 22.0f});

        const lighter::Tensor multi_keep =
            lighter::sum(tensor3d, std::vector<std::ptrdiff_t>{0, 2}, true);
        EXPECT_EQ(multi_keep.shape(), (std::vector<std::size_t>{1, 2, 1}));
        expect_values(multi_keep, {14.0f, 22.0f});

        // Non-contiguous input
        const lighter::Tensor transposed = lighter::T(tensor); // {3, 2}
        const lighter::Tensor t_sum = lighter::sum(transposed, 1);
        EXPECT_EQ(t_sum.shape(), (std::vector<std::size_t>{3}));
        expect_values(t_sum, {5.0f, 7.0f, 9.0f});

        // Empty reduced dimension yields zeros
        const lighter::Tensor empty_in(std::vector<float>{}, {0, 3}, device);
        const lighter::Tensor empty_sum = lighter::sum(empty_in, 0);
        EXPECT_EQ(empty_sum.shape(), (std::vector<std::size_t>{3}));
        expect_values(empty_sum, {0.0f, 0.0f, 0.0f});

        // Large output count (> 4096) exercises parallel_for-over-outputs path
        std::vector<float> many_out_data(5000 * 2, 1.5f);
        const lighter::Tensor many_out(many_out_data, {5000, 2}, device);
        const lighter::Tensor many_out_sum = lighter::sum(many_out, 1);
        EXPECT_EQ(many_out_sum.shape(), (std::vector<std::size_t>{5000}));
        expect_values(many_out_sum, std::vector<float>(5000, 3.0f));

        // Errors
        EXPECT_THROW(lighter::sum(tensor, 2), std::invalid_argument);
        EXPECT_THROW(lighter::sum(tensor, -3), std::invalid_argument);
        EXPECT_THROW(lighter::sum(tensor, std::vector<std::ptrdiff_t>{0, -2}),
                     std::invalid_argument);
    }

    void test_sum_to(lighter::Device device)
    {
        const lighter::Tensor matrix(
            std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3},
            device);

        // Same shape
        const lighter::Tensor same = lighter::sum_to(matrix, {2, 3});
        EXPECT_EQ(same.shape(), (std::vector<std::size_t>{2, 3}));
        expect_values(same, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});

        // Broadcasted row {3} -> {2, 3}
        const lighter::Tensor to_row = lighter::sum_to(matrix, {3});
        EXPECT_EQ(to_row.shape(), (std::vector<std::size_t>{3}));
        expect_values(to_row, {5.0f, 7.0f, 9.0f});

        // Broadcasted column {2, 1} -> {2, 3}
        const lighter::Tensor to_col = lighter::sum_to(matrix, {2, 1});
        EXPECT_EQ(to_col.shape(), (std::vector<std::size_t>{2, 1}));
        expect_values(to_col, {6.0f, 15.0f});

        // Broadcasted scalar {} -> {2, 3}
        const lighter::Tensor to_scalar = lighter::sum_to(matrix, {});
        EXPECT_EQ(to_scalar.shape(), (std::vector<std::size_t>{}));
        expect_values(to_scalar, {21.0f});

        // Leading singleton removal {1, 3} -> {3}
        const lighter::Tensor row_1x3(std::vector<float>{10.0f, 20.0f, 30.0f},
                                      {1, 3}, device);
        const lighter::Tensor squeezed = lighter::sum_to(row_1x3, {3});
        EXPECT_EQ(squeezed.shape(), (std::vector<std::size_t>{3}));
        expect_values(squeezed, {10.0f, 20.0f, 30.0f});

        // Invalid target shapes
        EXPECT_THROW(lighter::sum_to(matrix, {1, 2, 3}), std::invalid_argument);
        EXPECT_THROW(lighter::sum_to(matrix, {2, 2}), std::invalid_argument);
        EXPECT_THROW(lighter::sum_to(matrix, {2}), std::invalid_argument);
    }

    void test_sum_autograd(lighter::Device device)
    {
        // Full reduction: y = sum(x * 2) -> dy/dx = 2
        lighter::Tensor x(
            std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3},
            device);
        x.requires_grad_(true);
        const lighter::Tensor two(std::vector<float>{2.0f}, {1}, device);
        lighter::Tensor scaled = x * two;
        lighter::Tensor total = lighter::sum(scaled);
        EXPECT_TRUE(total.requires_grad());
        EXPECT_FALSE(total.is_leaf());
        total.backward();
        ASSERT_TRUE(x.grad().has_value());
        EXPECT_EQ(x.grad()->shape(), (std::vector<std::size_t>{2, 3}));
        expect_values(*x.grad(), {2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f});

        // Dim reduction (keepdim = false) with non-unit incoming grad
        lighter::Tensor a(
            std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3},
            device);
        a.requires_grad_(true);
        lighter::Tensor row_sum = lighter::sum(a, 0); // shape {3}
        row_sum.backward(lighter::Tensor(
            std::vector<float>{10.0f, 20.0f, 30.0f}, {3}, device));
        ASSERT_TRUE(a.grad().has_value());
        expect_values(*a.grad(), {10.0f, 20.0f, 30.0f, 10.0f, 20.0f, 30.0f});

        // Dim reduction (keepdim = true)
        lighter::Tensor b(
            std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3},
            device);
        b.requires_grad_(true);
        lighter::Tensor col_sum = lighter::sum(b, 1, true); // shape {2, 1}
        col_sum.backward(
            lighter::Tensor(std::vector<float>{3.0f, 5.0f}, {2, 1}, device));
        ASSERT_TRUE(b.grad().has_value());
        expect_values(*b.grad(), {3.0f, 3.0f, 3.0f, 5.0f, 5.0f, 5.0f});

        // sum_to autograd
        lighter::Tensor c(
            std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3},
            device);
        c.requires_grad_(true);
        lighter::Tensor reduced = lighter::sum_to(c, {3});
        reduced.backward(
            lighter::Tensor(std::vector<float>{7.0f, 8.0f, 9.0f}, {3}, device));
        ASSERT_TRUE(c.grad().has_value());
        expect_values(*c.grad(), {7.0f, 8.0f, 9.0f, 7.0f, 8.0f, 9.0f});

        // NoGrad disables gradient tracking
        {
            lighter::NoGrad no_grad;
            lighter::Tensor untracked = lighter::sum(x);
            EXPECT_FALSE(untracked.requires_grad());
            EXPECT_TRUE(untracked.is_leaf());
        }
    }

    void test_mean_all(lighter::Device device)
    {
        const lighter::Tensor matrix(
            std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3},
            device);
        const lighter::Tensor avg = lighter::mean(matrix);
        EXPECT_EQ(avg.shape(), (std::vector<std::size_t>{}));
        expect_values(avg, {3.5f});

        // Member method
        expect_values(matrix.mean(), {3.5f});

        // 0-D scalar
        const lighter::Tensor scalar(std::vector<float>{7.5f}, {}, device);
        const lighter::Tensor scalar_mean = lighter::mean(scalar);
        EXPECT_EQ(scalar_mean.shape(), (std::vector<std::size_t>{}));
        expect_values(scalar_mean, {7.5f});

        // Non-contiguous (transposed)
        const lighter::Tensor transposed = lighter::T(matrix);
        expect_values(lighter::mean(transposed), {3.5f});

        // Empty tensor throws
        const lighter::Tensor empty(std::vector<float>{}, {0, 3}, device);
        EXPECT_THROW(lighter::mean(empty), std::invalid_argument);
    }

    void test_mean_dims(lighter::Device device)
    {
        const lighter::Tensor tensor(
            std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3},
            device);

        // Single dim, keepdim = false
        const lighter::Tensor mean0 = lighter::mean(tensor, 0);
        EXPECT_EQ(mean0.shape(), (std::vector<std::size_t>{3}));
        expect_values(mean0, {2.5f, 3.5f, 4.5f});

        // Negative dim, keepdim = true
        const lighter::Tensor mean1 = tensor.mean(-1, true);
        EXPECT_EQ(mean1.shape(), (std::vector<std::size_t>{2, 1}));
        expect_values(mean1, {2.0f, 5.0f});

        // Multiple dims
        const lighter::Tensor tensor3d(
            std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f},
            {2, 2, 2}, device);
        const lighter::Tensor multi =
            lighter::mean(tensor3d, std::vector<std::ptrdiff_t>{0, 2}, false);
        EXPECT_EQ(multi.shape(), (std::vector<std::size_t>{2}));
        expect_values(multi, {3.5f, 5.5f});

        const lighter::Tensor multi_keep =
            tensor3d.mean(std::vector<std::ptrdiff_t>{0, 2}, true);
        EXPECT_EQ(multi_keep.shape(), (std::vector<std::size_t>{1, 2, 1}));
        expect_values(multi_keep, {3.5f, 5.5f});

        // Non-contiguous input
        const lighter::Tensor transposed = lighter::T(tensor); // {3, 2}
        const lighter::Tensor t_mean = lighter::mean(transposed, 1);
        EXPECT_EQ(t_mean.shape(), (std::vector<std::size_t>{3}));
        expect_values(t_mean, {2.5f, 3.5f, 4.5f});

        // Empty reduced dimension throws
        const lighter::Tensor empty_in(std::vector<float>{}, {0, 3}, device);
        EXPECT_THROW(lighter::mean(empty_in, 0), std::invalid_argument);

        // Invalid dims throw
        EXPECT_THROW(lighter::mean(tensor, 2), std::invalid_argument);
        EXPECT_THROW(lighter::mean(tensor, -3), std::invalid_argument);
        EXPECT_THROW(lighter::mean(tensor, std::vector<std::ptrdiff_t>{0, -2}),
                     std::invalid_argument);
    }

    void test_mean_autograd(lighter::Device device)
    {
        // Full reduction: y = mean(x * 2) -> dy/dx = 2 / 6 = 1/3
        lighter::Tensor x(
            std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3},
            device);
        x.requires_grad_(true);
        lighter::Tensor scaled = x * 2.0;
        lighter::Tensor avg = lighter::mean(scaled);
        EXPECT_TRUE(avg.requires_grad());
        EXPECT_FALSE(avg.is_leaf());
        avg.backward();
        ASSERT_TRUE(x.grad().has_value());
        EXPECT_EQ(x.grad()->shape(), (std::vector<std::size_t>{2, 3}));
        expect_values(*x.grad(), std::vector<float>(6, 2.0f / 6.0f));

        // Dim reduction (keepdim = false) with non-unit incoming grad
        lighter::Tensor a(
            std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3},
            device);
        a.requires_grad_(true);
        lighter::Tensor row_mean = lighter::mean(a, 0); // shape {3}
        row_mean.backward(lighter::Tensor(
            std::vector<float>{10.0f, 20.0f, 30.0f}, {3}, device));
        ASSERT_TRUE(a.grad().has_value());
        expect_values(*a.grad(), {5.0f, 10.0f, 15.0f, 5.0f, 10.0f, 15.0f});

        // Dim reduction (keepdim = true)
        lighter::Tensor b(
            std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3},
            device);
        b.requires_grad_(true);
        lighter::Tensor col_mean = lighter::mean(b, 1, true); // shape {2, 1}
        col_mean.backward(
            lighter::Tensor(std::vector<float>{3.0f, 6.0f}, {2, 1}, device));
        ASSERT_TRUE(b.grad().has_value());
        expect_values(*b.grad(), {1.0f, 1.0f, 1.0f, 2.0f, 2.0f, 2.0f});

        // NoGrad disables gradient tracking
        {
            lighter::NoGrad no_grad;
            lighter::Tensor untracked = lighter::mean(x);
            EXPECT_FALSE(untracked.requires_grad());
            EXPECT_TRUE(untracked.is_leaf());
        }
    }

    void test_argmax_all(lighter::Device device)
    {
        const lighter::Tensor matrix(
            std::vector<float>{1.0f, 5.0f, 3.0f, 5.0f, 2.0f, 4.0f}, {2, 3},
            device);
        const lighter::Tensor idx = lighter::argmax(matrix);
        EXPECT_EQ(idx.shape(), (std::vector<std::size_t>{}));
        EXPECT_EQ(idx.device(), device);
        expect_indices(idx, {1}); // first occurrence of 5.0f

        // Member method
        expect_indices(matrix.argmax(), {1});

        // 0-D scalar
        const lighter::Tensor scalar(std::vector<float>{7.5f}, {}, device);
        const lighter::Tensor scalar_idx = lighter::argmax(scalar);
        EXPECT_EQ(scalar_idx.shape(), (std::vector<std::size_t>{}));
        expect_indices(scalar_idx, {0});

        // Non-contiguous (transposed): logical order is {1, 5, 5, 2, 3, 4}
        const lighter::Tensor transposed = lighter::T(matrix);
        expect_indices(lighter::argmax(transposed), {1});

        // NaN propagation (returns first NaN)
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const lighter::Tensor with_nan(
            std::vector<float>{1.0f, 9.0f, nan, 2.0f, nan}, {5}, device);
        expect_indices(lighter::argmax(with_nan), {2});

        // Large tensor (exercises CUDA block-reduce path)
        std::vector<float> large_data(200, 1.0f);
        large_data[137] = 42.0f;
        const lighter::Tensor large(large_data, {200}, device);
        expect_indices(lighter::argmax(large), {137});

        // Not differentiable
        lighter::Tensor req(std::vector<float>{1.0f, 3.0f, 2.0f}, {3}, device);
        req.requires_grad_(true);
        const lighter::Tensor req_idx = lighter::argmax(req);
        EXPECT_FALSE(req_idx.requires_grad());

        // Empty tensor throws
        const lighter::Tensor empty(std::vector<float>{}, {0, 3}, device);
        EXPECT_THROW(lighter::argmax(empty), std::invalid_argument);
    }

    void test_argmax_dim(lighter::Device device)
    {
        const lighter::Tensor matrix(
            std::vector<float>{1.0f, 5.0f, 3.0f, 5.0f, 2.0f, 5.0f}, {2, 3},
            device);

        const lighter::Tensor idx0 = lighter::argmax(matrix, 0);
        EXPECT_EQ(idx0.shape(), (std::vector<std::size_t>{3}));
        EXPECT_EQ(idx0.device(), device);
        expect_indices(idx0, {1, 0, 1});

        // Negative dim, keepdim = true, member method
        const lighter::Tensor idx1 = matrix.argmax(-1, true);
        EXPECT_EQ(idx1.shape(), (std::vector<std::size_t>{2, 1}));
        expect_indices(idx1, {1, 0}); // row 1 ties at index 0 and 2 -> first

        // Non-contiguous (transposed) {3, 2}: {{1,5}, {5,2}, {3,5}}
        const lighter::Tensor transposed = lighter::T(matrix);
        expect_indices(lighter::argmax(transposed, 1), {1, 0, 1});

        // NaN propagation
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const lighter::Tensor with_nan(
            std::vector<float>{1.0f, 9.0f, nan, 2.0f, 3.0f, 4.0f}, {2, 3},
            device);
        expect_indices(lighter::argmax(with_nan, 1), {2, 2});

        // Large reduce_numel (>= 64) exercises CUDA block-per-output kernel
        std::vector<float> large_data(3 * 128, 0.0f);
        large_data[0 * 128 + 10] = 5.0f;
        large_data[1 * 128 + 99] = 5.0f;
        large_data[1 * 128 + 120] = 5.0f; // tie, should pick 99
        large_data[2 * 128 + 127] = 5.0f;
        const lighter::Tensor large(large_data, {3, 128}, device);
        expect_indices(lighter::argmax(large, 1), {10, 99, 127});

        // Not differentiable
        lighter::Tensor req(std::vector<float>{1.0f, 3.0f, 2.0f, 4.0f}, {2, 2},
                            device);
        req.requires_grad_(true);
        EXPECT_FALSE(lighter::argmax(req, 1).requires_grad());

        // Errors
        const lighter::Tensor empty(std::vector<float>{}, {0, 3}, device);
        EXPECT_THROW(lighter::argmax(empty, 0), std::invalid_argument);
        EXPECT_THROW(lighter::argmax(matrix, 2), std::invalid_argument);
        EXPECT_THROW(lighter::argmax(matrix, -3), std::invalid_argument);
    }

    void test_argmin_all(lighter::Device device)
    {
        const lighter::Tensor matrix(
            std::vector<float>{5.0f, -2.0f, 3.0f, -2.0f, 2.0f, 4.0f}, {2, 3},
            device);
        const lighter::Tensor idx = lighter::argmin(matrix);
        EXPECT_EQ(idx.shape(), (std::vector<std::size_t>{}));
        EXPECT_EQ(idx.device(), device);
        expect_indices(idx, {1}); // first occurrence of -2.0f

        // Member method
        expect_indices(matrix.argmin(), {1});

        // 0-D scalar
        const lighter::Tensor scalar(std::vector<float>{7.5f}, {}, device);
        const lighter::Tensor scalar_idx = lighter::argmin(scalar);
        EXPECT_EQ(scalar_idx.shape(), (std::vector<std::size_t>{}));
        expect_indices(scalar_idx, {0});

        // Non-contiguous (transposed): logical order is {5, -2, -2, 2, 3, 4}
        const lighter::Tensor transposed = lighter::T(matrix);
        expect_indices(lighter::argmin(transposed), {1});

        // NaN propagation (returns first NaN)
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const lighter::Tensor with_nan(
            std::vector<float>{1.0f, -9.0f, nan, 2.0f, nan}, {5}, device);
        expect_indices(lighter::argmin(with_nan), {2});

        // Large tensor (exercises CUDA block-reduce path)
        std::vector<float> large_data(200, 1.0f);
        large_data[63] = -42.0f;
        const lighter::Tensor large(large_data, {200}, device);
        expect_indices(lighter::argmin(large), {63});

        // Not differentiable
        lighter::Tensor req(std::vector<float>{1.0f, 3.0f, 2.0f}, {3}, device);
        req.requires_grad_(true);
        const lighter::Tensor req_idx = lighter::argmin(req);
        EXPECT_FALSE(req_idx.requires_grad());

        // Empty tensor throws
        const lighter::Tensor empty(std::vector<float>{}, {0, 3}, device);
        EXPECT_THROW(lighter::argmin(empty), std::invalid_argument);
    }

    void test_argmin_dim(lighter::Device device)
    {
        const lighter::Tensor matrix(
            std::vector<float>{5.0f, 1.0f, 3.0f, 1.0f, 2.0f, 1.0f}, {2, 3},
            device);

        const lighter::Tensor idx0 = lighter::argmin(matrix, 0);
        EXPECT_EQ(idx0.shape(), (std::vector<std::size_t>{3}));
        EXPECT_EQ(idx0.device(), device);
        expect_indices(idx0, {1, 0, 1});

        // Negative dim, keepdim = true, member method
        const lighter::Tensor idx1 = matrix.argmin(-1, true);
        EXPECT_EQ(idx1.shape(), (std::vector<std::size_t>{2, 1}));
        expect_indices(idx1, {1, 0}); // row 1 ties at index 0 and 2 -> first

        // Non-contiguous (transposed) {3, 2}: {{5,1}, {1,2}, {3,1}}
        const lighter::Tensor transposed = lighter::T(matrix);
        expect_indices(lighter::argmin(transposed, 1), {1, 0, 1});

        // NaN propagation
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const lighter::Tensor with_nan(
            std::vector<float>{1.0f, -9.0f, nan, 2.0f, 3.0f, 4.0f}, {2, 3},
            device);
        expect_indices(lighter::argmin(with_nan, 1), {2, 0});

        // Large reduce_numel (>= 64) exercises CUDA block-per-output kernel
        std::vector<float> large_data(3 * 128, 0.0f);
        large_data[0 * 128 + 10] = -5.0f;
        large_data[1 * 128 + 99] = -5.0f;
        large_data[1 * 128 + 120] = -5.0f; // tie, should pick 99
        large_data[2 * 128 + 127] = -5.0f;
        const lighter::Tensor large(large_data, {3, 128}, device);
        expect_indices(lighter::argmin(large, 1), {10, 99, 127});

        // Not differentiable
        lighter::Tensor req(std::vector<float>{1.0f, 3.0f, 2.0f, 4.0f}, {2, 2},
                            device);
        req.requires_grad_(true);
        EXPECT_FALSE(lighter::argmin(req, 1).requires_grad());

        // Errors
        const lighter::Tensor empty(std::vector<float>{}, {0, 3}, device);
        EXPECT_THROW(lighter::argmin(empty, 0), std::invalid_argument);
        EXPECT_THROW(lighter::argmin(matrix, 2), std::invalid_argument);
        EXPECT_THROW(lighter::argmin(matrix, -3), std::invalid_argument);
    }
} // namespace

TEST(ReductionsTest, CPUSumAll)
{
    test_sum_all(lighter::Device::CPU);
}

TEST(ReductionsTest, CPUSumDims)
{
    test_sum_dims(lighter::Device::CPU);
}

TEST(ReductionsTest, CPUSumTo)
{
    test_sum_to(lighter::Device::CPU);
}

TEST(ReductionsTest, CUDASumAll)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_sum_all(lighter::Device::CUDA);
}

TEST(ReductionsTest, CUDASumDims)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_sum_dims(lighter::Device::CUDA);
}

TEST(ReductionsTest, CUDASumTo)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_sum_to(lighter::Device::CUDA);
}

TEST(ReductionsTest, CPUSumAutograd)
{
    test_sum_autograd(lighter::Device::CPU);
}

TEST(ReductionsTest, CUDASumAutograd)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_sum_autograd(lighter::Device::CUDA);
}

TEST(ReductionsTest, CPUMeanAll)
{
    test_mean_all(lighter::Device::CPU);
}

TEST(ReductionsTest, CPUMeanDims)
{
    test_mean_dims(lighter::Device::CPU);
}

TEST(ReductionsTest, CPUMeanAutograd)
{
    test_mean_autograd(lighter::Device::CPU);
}

TEST(ReductionsTest, CUDAMeanAll)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_mean_all(lighter::Device::CUDA);
}

TEST(ReductionsTest, CUDAMeanDims)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_mean_dims(lighter::Device::CUDA);
}

TEST(ReductionsTest, CUDAMeanAutograd)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_mean_autograd(lighter::Device::CUDA);
}

TEST(ReductionsTest, CPUArgmaxAll)
{
    test_argmax_all(lighter::Device::CPU);
}

TEST(ReductionsTest, CPUArgmaxDim)
{
    test_argmax_dim(lighter::Device::CPU);
}

TEST(ReductionsTest, CPUArgminAll)
{
    test_argmin_all(lighter::Device::CPU);
}

TEST(ReductionsTest, CPUArgminDim)
{
    test_argmin_dim(lighter::Device::CPU);
}

TEST(ReductionsTest, CUDAArgmaxAll)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_argmax_all(lighter::Device::CUDA);
}

TEST(ReductionsTest, CUDAArgmaxDim)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_argmax_dim(lighter::Device::CUDA);
}

TEST(ReductionsTest, CUDAArgminAll)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_argmin_all(lighter::Device::CUDA);
}

TEST(ReductionsTest, CUDAArgminDim)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_argmin_dim(lighter::Device::CUDA);
}

TEST(ReductionsTest, DTypePromotionAndBoolMeanRejection)
{
    // sum widens bool/int inputs to INT64
    const lighter::Tensor bools(std::vector<bool>{true, false, true, true}, {4},
                                lighter::Device::CPU);
    const lighter::Tensor bool_sum = lighter::sum(bools);
    EXPECT_EQ(bool_sum.dtype(), lighter::DType::INT64);
    EXPECT_EQ(bool_sum.item<std::int64_t>(), 3);

    const lighter::Tensor ints(std::vector<std::int8_t>{100, 100, 100}, {3},
                               lighter::Device::CPU);
    const lighter::Tensor int_sum = lighter::sum(ints);
    EXPECT_EQ(int_sum.dtype(), lighter::DType::INT64);
    EXPECT_EQ(int_sum.item<std::int64_t>(), 300);

    // mean rejects bool, promotes integers to FLOAT32
    EXPECT_THROW((void)lighter::mean(bools), std::invalid_argument);

    const lighter::Tensor int_mean = lighter::mean(lighter::Tensor(
        std::vector<std::int32_t>{1, 2, 3, 4}, {4}, lighter::Device::CPU));
    EXPECT_EQ(int_mean.dtype(), lighter::DType::FLOAT32);
    EXPECT_FLOAT_EQ(int_mean.item<float>(), 2.5f);
}
