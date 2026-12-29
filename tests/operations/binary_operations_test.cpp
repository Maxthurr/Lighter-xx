#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <lighter/autograd/no_grad.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/operations/activations.hpp>
#include <lighter/operations/arithmetic.hpp>
#include <lighter/operations/comparison.hpp>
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

    void expect_values_near(const lighter::Tensor& result,
                            const std::vector<float>& expected,
                            float tol = 1e-5f)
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
            lighter::memory::transfer_data(result.data(), result.device(),
                                           actual.data(), lighter::Device::CPU,
                                           expected.size() * sizeof(float));
        }
#endif
        for (std::size_t i = 0; i < expected.size(); ++i)
            EXPECT_NEAR(actual[i], expected[i], tol) << "index " << i;
    }

    void expect_bools(const lighter::Tensor& result,
                      const std::vector<bool>& expected)
    {
        EXPECT_EQ(result.dtype(), lighter::DType::BOOL);
        ASSERT_EQ(result.size(), expected.size());
        const auto actual = result.to_vector<bool>();
        for (std::size_t i = 0; i < expected.size(); ++i)
            EXPECT_EQ(actual[i], expected[i]) << "index " << i;
    }

    void test_comparisons(lighter::Device device)
    {
        const lighter::Tensor lhs(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f},
                                  {4}, device);
        const lighter::Tensor rhs(std::vector<float>{4.0f, 2.0f, 1.0f, 4.0f},
                                  {4}, device);

        // Named functions and operators
        expect_bools(lighter::eq(lhs, rhs), {false, true, false, true});
        expect_bools(lhs == rhs, {false, true, false, true});
        expect_bools(lighter::ne(lhs, rhs), {true, false, true, false});
        expect_bools(lhs != rhs, {true, false, true, false});
        expect_bools(lighter::lt(lhs, rhs), {true, false, false, false});
        expect_bools(lhs < rhs, {true, false, false, false});
        expect_bools(lighter::le(lhs, rhs), {true, true, false, true});
        expect_bools(lhs <= rhs, {true, true, false, true});
        expect_bools(lighter::gt(lhs, rhs), {false, false, true, false});
        expect_bools(lhs > rhs, {false, false, true, false});
        expect_bools(lighter::ge(lhs, rhs), {false, true, true, true});
        expect_bools(lhs >= rhs, {false, true, true, true});

        // Scalar overloads (both lhs and rhs)
        expect_bools(lhs == 2.0, {false, true, false, false});
        expect_bools(2.0 == lhs, {false, true, false, false});
        expect_bools(lhs != 2.0, {true, false, true, true});
        expect_bools(2.0 != lhs, {true, false, true, true});
        expect_bools(lhs < 3.0, {true, true, false, false});
        expect_bools(3.0 < lhs, {false, false, false, true});
        expect_bools(lhs <= 3.0, {true, true, true, false});
        expect_bools(3.0 <= lhs, {false, false, true, true});
        expect_bools(lhs > 2.0, {false, false, true, true});
        expect_bools(2.0 > lhs, {true, false, false, false});
        expect_bools(lhs >= 2.0, {false, true, true, true});
        expect_bools(2.0 >= lhs, {true, true, false, false});

        // Broadcasting
        const lighter::Tensor matrix(
            std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3},
            device);
        const lighter::Tensor row(std::vector<float>{1.0f, 5.0f, 3.0f}, {3},
                                  device);
        const lighter::Tensor eq_bcast = matrix == row;
        EXPECT_EQ(eq_bcast.shape(), (std::vector<std::size_t>{2, 3}));
        expect_bools(eq_bcast, {true, false, true, false, true, false});

        // Non-contiguous (transposed)
        const lighter::Tensor t =
            lighter::T(matrix); // {3, 2}: {{1,4},{2,5},{3,6}}
        expect_bools(t > 3.0, {false, true, false, true, false, true});

        // INT64 dtype
        const lighter::Tensor i_lhs(std::vector<std::int64_t>{1, 2, 3}, {3},
                                    device);
        const lighter::Tensor i_rhs(std::vector<std::int64_t>{1, 0, 5}, {3},
                                    device);
        expect_bools(i_lhs == i_rhs, {true, false, false});
        expect_bools(i_lhs < i_rhs, {false, false, true});

        // NaN IEEE 754 semantics
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const lighter::Tensor a_nan(std::vector<float>{nan, 1.0f}, {2}, device);
        const lighter::Tensor b_nan(std::vector<float>{nan, 1.0f}, {2}, device);
        expect_bools(a_nan == b_nan, {false, true});
        expect_bools(a_nan != b_nan, {true, false});
        expect_bools(a_nan < b_nan, {false, false});
        expect_bools(a_nan <= b_nan, {false, true});
        expect_bools(a_nan > b_nan, {false, false});
        expect_bools(a_nan >= b_nan, {false, true});

        // Not differentiable
        lighter::Tensor req(std::vector<float>{1.0f, 2.0f}, {2}, device);
        req.requires_grad_(true);
        EXPECT_FALSE((req == req).requires_grad());

        // Empty tensor
        const lighter::Tensor empty(std::vector<float>{}, {0, 3}, device);
        const lighter::Tensor empty_out = empty == 0.0;
        EXPECT_EQ(empty_out.shape(), (std::vector<std::size_t>{0, 3}));
        EXPECT_EQ(empty_out.dtype(), lighter::DType::BOOL);
        EXPECT_EQ(empty_out.size(), 0);

        // Mixed dtype promotes to common type (INT64 + FLOAT32 -> FLOAT32)
        const lighter::Tensor f_same(std::vector<float>{1.0f, 5.0f, 3.0f}, {3},
                                     device);
        expect_bools(f_same == i_lhs, {true, false, true});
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
            std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3},
            device);
        const lighter::Tensor row(std::vector<float>{10.0f, 20.0f, 30.0f}, {3},
                                  device);
        const lighter::Tensor result = lighter::add(matrix, row);
        EXPECT_EQ(result.shape(), (std::vector<std::size_t>{2, 3}));
        expect_values(result, {11.0f, 22.0f, 33.0f, 14.0f, 25.0f, 36.0f});

        const lighter::Tensor column(std::vector<float>{100.0f, 200.0f}, {2, 1},
                                     device);
        expect_values(lighter::sub(matrix, column),
                      {-99.0f, -98.0f, -97.0f, -196.0f, -195.0f, -194.0f});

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

        const lighter::Tensor incompatible(std::vector<float>{1.0f, 2.0f}, {2},
                                           device);
        const lighter::Tensor other(std::vector<float>{1.0f, 2.0f, 3.0f}, {3},
                                    device);
        EXPECT_THROW(lighter::add(incompatible, other), std::invalid_argument);
    }

    void test_inplace_elementwise(lighter::Device device)
    {
        lighter::Tensor lhs(std::vector<float>{1.0f, 8.0f, -6.0f, 12.0f}, {4},
                            device);
        const lighter::Tensor rhs(std::vector<float>{2.0f, 2.0f, 3.0f, -4.0f},
                                  {4}, device);

        EXPECT_EQ(&(lhs += rhs), &lhs);
        expect_values(lhs, {3.0f, 10.0f, -3.0f, 8.0f});
        EXPECT_EQ(lhs.version(), 1);

        EXPECT_EQ(&(lhs -= rhs), &lhs);
        expect_values(lhs, {1.0f, 8.0f, -6.0f, 12.0f});
        EXPECT_EQ(lhs.version(), 2);

        EXPECT_EQ(&(lhs *= rhs), &lhs);
        expect_values(lhs, {2.0f, 16.0f, -18.0f, -48.0f});
        EXPECT_EQ(lhs.version(), 3);

        EXPECT_EQ(&(lhs /= rhs), &lhs);
        expect_values(lhs, {1.0f, 8.0f, -6.0f, 12.0f});
        EXPECT_EQ(lhs.version(), 4);
    }

    void test_inplace_broadcast(lighter::Device device)
    {
        lighter::Tensor matrix(
            std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3},
            device);
        const lighter::Tensor row(std::vector<float>{10.0f, 20.0f, 30.0f}, {3},
                                  device);
        matrix += row;
        expect_values(matrix, {11.0f, 22.0f, 33.0f, 14.0f, 25.0f, 36.0f});

        const lighter::Tensor column(std::vector<float>{1.0f, 2.0f}, {2, 1},
                                     device);
        matrix -= column;
        expect_values(matrix, {10.0f, 21.0f, 32.0f, 12.0f, 23.0f, 34.0f});

        const lighter::Tensor scalar(std::vector<float>{2.0f}, {1}, device);
        matrix *= scalar;
        expect_values(matrix, {20.0f, 42.0f, 64.0f, 24.0f, 46.0f, 68.0f});

        matrix /= scalar;
        expect_values(matrix, {10.0f, 21.0f, 32.0f, 12.0f, 23.0f, 34.0f});
    }

    void test_inplace_errors(lighter::Device device)
    {
        lighter::Tensor small(std::vector<float>{1.0f, 2.0f, 3.0f}, {3},
                              device);
        const lighter::Tensor larger(
            std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3},
            device);
        EXPECT_THROW(small += larger, std::invalid_argument);
        EXPECT_THROW(small -= larger, std::invalid_argument);
        EXPECT_THROW(small *= larger, std::invalid_argument);
        EXPECT_THROW(small /= larger, std::invalid_argument);

        lighter::Tensor matrix(
            std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3},
            device);
        lighter::Tensor non_contiguous = lighter::T(matrix);
        const lighter::Tensor other(
            std::vector<float>{1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f}, {3, 2},
            device);
        EXPECT_THROW(non_contiguous += other, std::logic_error);
        EXPECT_THROW(non_contiguous -= other, std::logic_error);
        EXPECT_THROW(non_contiguous *= other, std::logic_error);
        EXPECT_THROW(non_contiguous /= other, std::logic_error);

        lighter::Tensor wrong_dtype(std::vector<int32_t>{1, 2, 3}, {3}, device);
        EXPECT_THROW(small += wrong_dtype, std::invalid_argument);

        lighter::Tensor leaf(std::vector<float>{1.0f, 2.0f, 3.0f}, {3}, device);
        leaf.requires_grad_(true);
        const lighter::Tensor ones(std::vector<float>{1.0f, 1.0f, 1.0f}, {3},
                                   device);
        EXPECT_THROW(leaf += ones, std::runtime_error);
        EXPECT_THROW(leaf -= ones, std::runtime_error);
        EXPECT_THROW(leaf *= ones, std::runtime_error);
        EXPECT_THROW(leaf /= ones, std::runtime_error);
        EXPECT_EQ(leaf.version(), 0);

        {
            lighter::NoGrad no_grad;
            leaf += ones;
            expect_values(leaf, {2.0f, 3.0f, 4.0f});
            EXPECT_EQ(leaf.version(), 1);
        }

        lighter::Tensor empty(std::vector<float>{}, {0, 3}, device);
        const lighter::Tensor empty_rhs(std::vector<float>{1.0f, 2.0f, 3.0f},
                                        {1, 3}, device);
        empty += empty_rhs;
        EXPECT_EQ(empty.size(), 0);
        EXPECT_EQ(empty.version(), 1);
    }

    void test_autograd_graph(lighter::Device device)
    {
        lighter::Tensor x(std::vector<float>{6.0f}, {1}, device);
        x.requires_grad_(true);
        lighter::Tensor y(std::vector<float>{2.0f}, {1}, device);
        y.requires_grad_(true);
        const lighter::Tensor z(std::vector<float>{4.0f}, {1}, device);

        // f(x, y) = ((x + y) * (x - y)) / z = (x^2 - y^2) / z
        // df/dx = 2x / z = 12 / 4 = 3
        // df/dy = -2y / z = -4 / 4 = -1
        lighter::Tensor sum = lighter::add(x, y);
        lighter::Tensor diff = lighter::sub(x, y);
        lighter::Tensor prod = lighter::mul(sum, diff);
        lighter::Tensor out = lighter::div(prod, z);

        EXPECT_TRUE(sum.requires_grad());
        EXPECT_FALSE(sum.is_leaf());
        EXPECT_TRUE(out.requires_grad());
        EXPECT_FALSE(out.is_leaf());

        out.backward();
        ASSERT_TRUE(x.grad().has_value());
        ASSERT_TRUE(y.grad().has_value());
        EXPECT_FALSE(z.grad().has_value());
        expect_values(*x.grad(), {3.0f});
        expect_values(*y.grad(), {-1.0f});

        // Only rhs requires grad
        lighter::Tensor w(std::vector<float>{3.0f}, {1}, device);
        w.requires_grad_(true);
        lighter::Tensor rhs_only = z / w;
        EXPECT_TRUE(rhs_only.requires_grad());
        EXPECT_FALSE(rhs_only.is_leaf());
        rhs_only.backward();
        ASSERT_TRUE(w.grad().has_value());
        // d(4/w)/dw at w=3 is -4/9
        expect_values(*w.grad(), {-4.0f / 9.0f});

        // NoGrad disables gradient tracking on operation results
        {
            lighter::NoGrad no_grad;
            lighter::Tensor untracked = lighter::add(x, y);
            EXPECT_FALSE(untracked.requires_grad());
            EXPECT_TRUE(untracked.is_leaf());
        }

        // In-place modification of saved non-tracked operand invalidates
        // backward
        lighter::Tensor a(std::vector<float>{2.0f}, {1}, device);
        a.requires_grad_(true);
        lighter::Tensor b(std::vector<float>{5.0f}, {1}, device);
        lighter::Tensor product = a * b;
        b += lighter::Tensor(std::vector<float>{1.0f}, {1}, device);
        EXPECT_THROW(product.backward(), std::runtime_error);
    }

    void test_broadcast_autograd(lighter::Device device)
    {
        const std::vector<float> matrix_values{2.0f, 4.0f,  6.0f,
                                               8.0f, 10.0f, 12.0f};
        const std::vector<float> column_values{2.0f, 4.0f};
        const std::vector<float> ones(6, 1.0f);
        auto matrix = [&] {
            lighter::Tensor value(matrix_values, {2, 3}, device);
            value.requires_grad_(true);
            return value;
        };
        auto column = [&] {
            lighter::Tensor value(column_values, {2, 1}, device);
            value.requires_grad_(true);
            return value;
        };
        auto backward_with_ones = [&](lighter::Tensor& output) {
            output.backward(lighter::Tensor(ones, {2, 3}, device));
        };

        {
            auto lhs = matrix();
            auto rhs = column();
            auto output = lhs + rhs;
            backward_with_ones(output);
            expect_values(*lhs.grad(), ones);
            expect_values(*rhs.grad(), {3.0f, 3.0f});
        }
        {
            auto lhs = matrix();
            auto rhs = column();
            auto output = lhs - rhs;
            backward_with_ones(output);
            expect_values(*lhs.grad(), ones);
            expect_values(*rhs.grad(), {-3.0f, -3.0f});
        }
        {
            auto lhs = matrix();
            auto rhs = column();
            auto output = lhs * rhs;
            backward_with_ones(output);
            expect_values(*lhs.grad(), {2.0f, 2.0f, 2.0f, 4.0f, 4.0f, 4.0f});
            expect_values(*rhs.grad(), {12.0f, 30.0f});
        }
        {
            auto lhs = matrix();
            auto rhs = column();
            auto output = lhs / rhs;
            backward_with_ones(output);
            expect_values(*lhs.grad(), {0.5f, 0.5f, 0.5f, 0.25f, 0.25f, 0.25f});
            expect_values(*rhs.grad(), {-3.0f, -1.875f});
        }
    }

    void test_scalar_arithmetic(lighter::Device device)
    {
        const lighter::Tensor tensor(
            std::vector<float>{1.0f, 2.0f, -4.0f, 8.0f}, {2, 2}, device);

        expect_values(lighter::add(tensor, 2.5), {3.5f, 4.5f, -1.5f, 10.5f});
        expect_values(lighter::add(2.5, tensor), {3.5f, 4.5f, -1.5f, 10.5f});
        expect_values(tensor + 2.5, {3.5f, 4.5f, -1.5f, 10.5f});
        expect_values(2.5 + tensor, {3.5f, 4.5f, -1.5f, 10.5f});

        expect_values(lighter::sub(tensor, 2.0), {-1.0f, 0.0f, -6.0f, 6.0f});
        expect_values(lighter::sub(2.0, tensor), {1.0f, 0.0f, 6.0f, -6.0f});
        expect_values(tensor - 2.0, {-1.0f, 0.0f, -6.0f, 6.0f});
        expect_values(2.0 - tensor, {1.0f, 0.0f, 6.0f, -6.0f});

        expect_values(lighter::mul(tensor, 3.0), {3.0f, 6.0f, -12.0f, 24.0f});
        expect_values(lighter::mul(3.0, tensor), {3.0f, 6.0f, -12.0f, 24.0f});
        expect_values(tensor * 3.0, {3.0f, 6.0f, -12.0f, 24.0f});
        expect_values(3.0 * tensor, {3.0f, 6.0f, -12.0f, 24.0f});

        expect_values(lighter::div(tensor, 2.0), {0.5f, 1.0f, -2.0f, 4.0f});
        expect_values(lighter::div(8.0, tensor), {8.0f, 4.0f, -2.0f, 1.0f});
        expect_values(tensor / 2.0, {0.5f, 1.0f, -2.0f, 4.0f});
        expect_values(8.0 / tensor, {8.0f, 4.0f, -2.0f, 1.0f});

        const lighter::Tensor empty(std::vector<float>{}, {0, 3}, device);
        const lighter::Tensor empty_out = empty + 5.0;
        EXPECT_EQ(empty_out.shape(), (std::vector<std::size_t>{0, 3}));
        EXPECT_EQ(empty_out.size(), 0);
    }

    void test_scalar_inplace_and_autograd(lighter::Device device)
    {
        lighter::Tensor tensor(std::vector<float>{2.0f, 4.0f, 6.0f, 8.0f},
                               {2, 2}, device);
        EXPECT_EQ(&(tensor += 3.0), &tensor);
        expect_values(tensor, {5.0f, 7.0f, 9.0f, 11.0f});
        EXPECT_EQ(tensor.version(), 1);

        EXPECT_EQ(&(tensor -= 1.0), &tensor);
        expect_values(tensor, {4.0f, 6.0f, 8.0f, 10.0f});
        EXPECT_EQ(tensor.version(), 2);

        EXPECT_EQ(&(tensor *= 2.0), &tensor);
        expect_values(tensor, {8.0f, 12.0f, 16.0f, 20.0f});
        EXPECT_EQ(tensor.version(), 3);

        EXPECT_EQ(&(tensor /= 4.0), &tensor);
        expect_values(tensor, {2.0f, 3.0f, 4.0f, 5.0f});
        EXPECT_EQ(tensor.version(), 4);

        lighter::Tensor non_contiguous = lighter::T(tensor);
        EXPECT_THROW(non_contiguous += 1.0, std::logic_error);
        EXPECT_THROW(non_contiguous -= 1.0, std::logic_error);
        EXPECT_THROW(non_contiguous *= 1.0, std::logic_error);
        EXPECT_THROW(non_contiguous /= 1.0, std::logic_error);

        lighter::Tensor leaf(std::vector<float>{2.0f, 4.0f}, {2}, device);
        leaf.requires_grad_(true);
        EXPECT_THROW(leaf += 1.0, std::runtime_error);
        EXPECT_THROW(leaf -= 1.0, std::runtime_error);
        EXPECT_THROW(leaf *= 2.0, std::runtime_error);
        EXPECT_THROW(leaf /= 2.0, std::runtime_error);
        EXPECT_EQ(leaf.version(), 0);

        {
            lighter::NoGrad no_grad;
            leaf += 1.0;
            expect_values(leaf, {3.0f, 5.0f});
            EXPECT_EQ(leaf.version(), 1);
        }

        // Autograd with scalar on both lhs and rhs
        lighter::Tensor x(std::vector<float>{3.0f}, {1}, device);
        x.requires_grad_(true);
        // f(x) = ((2.0 + x) * 3.0 - 1.0) / 2.0 = (3x + 5) / 2 => df/dx = 1.5
        lighter::Tensor out = (((2.0 + x) * 3.0) - 1.0) / 2.0;
        EXPECT_TRUE(out.requires_grad());
        EXPECT_FALSE(out.is_leaf());
        out.backward();
        ASSERT_TRUE(x.grad().has_value());
        expect_values(*x.grad(), {1.5f});

        lighter::Tensor y(std::vector<float>{2.0f}, {1}, device);
        y.requires_grad_(true);
        // g(y) = 12.0 / (5.0 - y) => dg/dy = 12 / (5 - y)^2 = 12 / 9 = 4/3
        lighter::Tensor out2 = 12.0 / (5.0 - y);
        out2.backward();
        ASSERT_TRUE(y.grad().has_value());
        expect_values(*y.grad(), {4.0f / 3.0f});
    }

    void test_max_min(lighter::Device device)
    {
        const lighter::Tensor lhs(std::vector<float>{1.0f, 5.0f, -2.0f, 3.0f},
                                  {4}, device);
        const lighter::Tensor rhs(std::vector<float>{4.0f, 2.0f, -2.0f, -1.0f},
                                  {4}, device);
        expect_values(lighter::max(lhs, rhs), {4.0f, 5.0f, -2.0f, 3.0f});
        expect_values(lighter::min(lhs, rhs), {1.0f, 2.0f, -2.0f, -1.0f});

        // Scalar overloads
        expect_values(lighter::max(lhs, 2.0), {2.0f, 5.0f, 2.0f, 3.0f});
        expect_values(lighter::max(2.0, lhs), {2.0f, 5.0f, 2.0f, 3.0f});
        expect_values(lighter::min(lhs, 2.0), {1.0f, 2.0f, -2.0f, 2.0f});
        expect_values(lighter::min(2.0, lhs), {1.0f, 2.0f, -2.0f, 2.0f});

        // Broadcasting
        const lighter::Tensor matrix(
            std::vector<float>{1.0f, 4.0f, 2.0f, 0.0f, 5.0f, 3.0f}, {2, 3},
            device);
        const lighter::Tensor row(std::vector<float>{2.0f, 3.0f, 2.0f}, {3},
                                  device);
        expect_values(lighter::max(matrix, row),
                      {2.0f, 4.0f, 2.0f, 2.0f, 5.0f, 3.0f});
        expect_values(lighter::min(matrix, row),
                      {1.0f, 3.0f, 2.0f, 0.0f, 3.0f, 2.0f});

        // NaN propagation
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const lighter::Tensor a(std::vector<float>{nan, 1.0f}, {2}, device);
        const lighter::Tensor b(std::vector<float>{2.0f, nan}, {2}, device);
        auto check_all_nan = [&](const lighter::Tensor& t) {
            std::vector<float> vals(2);
            if (t.device() == lighter::Device::CPU)
            {
                const auto* data = static_cast<const float*>(t.data());
                std::copy(data, data + 2, vals.begin());
            }
#ifdef LIGHTER_ENABLE_CUDA
            else
            {
                lighter::memory::transfer_data(
                    t.data(), t.device(), vals.data(), lighter::Device::CPU,
                    2 * sizeof(float));
            }
#endif
            EXPECT_TRUE(std::isnan(vals[0]));
            EXPECT_TRUE(std::isnan(vals[1]));
        };
        check_all_nan(lighter::max(a, b));
        check_all_nan(lighter::min(a, b));
    }

    void test_max_min_autograd(lighter::Device device)
    {
        const lighter::Tensor upstream(std::vector<float>{2.0f, 4.0f, 6.0f},
                                       {3}, device);

        // max: lhs wins idx 0, tie idx 1 (0.5/0.5), rhs wins idx 2
        {
            lighter::Tensor lhs(std::vector<float>{5.0f, 2.0f, -1.0f}, {3},
                                device);
            lighter::Tensor rhs(std::vector<float>{1.0f, 2.0f, 3.0f}, {3},
                                device);
            lhs.requires_grad_(true);
            rhs.requires_grad_(true);
            lighter::max(lhs, rhs).backward(upstream);
            ASSERT_TRUE(lhs.grad().has_value());
            ASSERT_TRUE(rhs.grad().has_value());
            expect_values(*lhs.grad(), {2.0f, 2.0f, 0.0f});
            expect_values(*rhs.grad(), {0.0f, 2.0f, 6.0f});
        }

        // min: rhs wins idx 0, tie idx 1 (0.5/0.5), lhs wins idx 2
        {
            lighter::Tensor lhs(std::vector<float>{5.0f, 2.0f, -1.0f}, {3},
                                device);
            lighter::Tensor rhs(std::vector<float>{1.0f, 2.0f, 3.0f}, {3},
                                device);
            lhs.requires_grad_(true);
            rhs.requires_grad_(true);
            lighter::min(lhs, rhs).backward(upstream);
            ASSERT_TRUE(lhs.grad().has_value());
            ASSERT_TRUE(rhs.grad().has_value());
            expect_values(*lhs.grad(), {0.0f, 2.0f, 6.0f});
            expect_values(*rhs.grad(), {2.0f, 2.0f, 0.0f});
        }

        // Broadcasted max backward
        {
            lighter::Tensor matrix(std::vector<float>{1.0f, 5.0f, 3.0f, 2.0f},
                                   {2, 2}, device);
            lighter::Tensor row(std::vector<float>{2.0f, 3.0f}, {2}, device);
            matrix.requires_grad_(true);
            row.requires_grad_(true);
            lighter::max(matrix, row).sum().backward();
            ASSERT_TRUE(matrix.grad().has_value());
            ASSERT_TRUE(row.grad().has_value());
            expect_values(*matrix.grad(), {0.0f, 1.0f, 1.0f, 0.0f});
            expect_values(*row.grad(), {1.0f, 1.0f});
        }
    }

    void test_pow(lighter::Device device)
    {
        const lighter::Tensor base(std::vector<float>{2.0f, 3.0f, 4.0f, 9.0f},
                                   {4}, device);
        const lighter::Tensor exp(std::vector<float>{3.0f, 2.0f, 0.5f, -0.5f},
                                  {4}, device);
        const std::vector<float> expected{8.0f, 9.0f, 2.0f, 1.0f / 3.0f};
        expect_values_near(lighter::pow(base, exp), expected);
        expect_values_near(base.pow(exp), expected);

        // Scalar overloads (free function and member)
        const lighter::Tensor small(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f},
                                    {4}, device);
        expect_values_near(lighter::pow(small, 2.0), {1.0f, 4.0f, 9.0f, 16.0f});
        expect_values_near(small.pow(2.0), {1.0f, 4.0f, 9.0f, 16.0f});
        expect_values_near(lighter::pow(2.0, small), {2.0f, 4.0f, 8.0f, 16.0f});

        // Broadcasting
        const lighter::Tensor matrix(std::vector<float>{2.0f, 3.0f, 4.0f, 5.0f},
                                     {2, 2}, device);
        const lighter::Tensor row(std::vector<float>{2.0f, 3.0f}, {2}, device);
        const lighter::Tensor bcast = lighter::pow(matrix, row);
        EXPECT_EQ(bcast.shape(), (std::vector<std::size_t>{2, 2}));
        expect_values_near(bcast, {4.0f, 27.0f, 16.0f, 125.0f});

        // Edge cases
        const lighter::Tensor edge_base(std::vector<float>{0.0f, -2.0f, 5.0f},
                                        {3}, device);
        const lighter::Tensor edge_exp(std::vector<float>{0.0f, 3.0f, 0.0f},
                                       {3}, device);
        expect_values_near(lighter::pow(edge_base, edge_exp),
                           {1.0f, -8.0f, 1.0f});

        const lighter::Tensor empty_a(std::vector<float>{}, {0, 2}, device);
        const lighter::Tensor empty_b(std::vector<float>{1.0f, 2.0f}, {1, 2},
                                      device);
        const lighter::Tensor empty_out = lighter::pow(empty_a, empty_b);
        EXPECT_EQ(empty_out.shape(), (std::vector<std::size_t>{0, 2}));
        EXPECT_EQ(empty_out.size(), 0);

        const lighter::Tensor bad_a(std::vector<float>{1.0f, 2.0f}, {2},
                                    device);
        const lighter::Tensor bad_b(std::vector<float>{1.0f, 2.0f, 3.0f}, {3},
                                    device);
        EXPECT_THROW(lighter::pow(bad_a, bad_b), std::invalid_argument);
    }

    void test_pow_autograd(lighter::Device device)
    {
        // Both operands require grad with non-trivial upstream gradient
        {
            lighter::Tensor lhs(std::vector<float>{2.0f, 3.0f, 4.0f}, {3},
                                device);
            lighter::Tensor rhs(std::vector<float>{3.0f, 2.0f, 0.5f}, {3},
                                device);
            const lighter::Tensor upstream(std::vector<float>{1.0f, 2.0f, 4.0f},
                                           {3}, device);
            lhs.requires_grad_(true);
            rhs.requires_grad_(true);

            lighter::pow(lhs, rhs).backward(upstream);
            ASSERT_TRUE(lhs.grad().has_value());
            ASSERT_TRUE(rhs.grad().has_value());
            expect_values_near(*lhs.grad(), {12.0f, 12.0f, 1.0f});
            expect_values_near(*rhs.grad(),
                               {8.0f * std::log(2.0f), 18.0f * std::log(3.0f),
                                8.0f * std::log(4.0f)});
        }

        // Only lhs requires grad (tensor and scalar exponent)
        {
            lighter::Tensor lhs(std::vector<float>{2.0f, 3.0f, 4.0f}, {3},
                                device);
            const lighter::Tensor rhs(std::vector<float>{3.0f, 2.0f, 1.0f}, {3},
                                      device);
            lhs.requires_grad_(true);
            lighter::pow(lhs, rhs).sum().backward();
            ASSERT_TRUE(lhs.grad().has_value());
            expect_values_near(*lhs.grad(), {12.0f, 6.0f, 1.0f});

            lighter::Tensor x(std::vector<float>{1.0f, 2.0f, 3.0f}, {3},
                              device);
            x.requires_grad_(true);
            x.pow(2.0).sum().backward();
            ASSERT_TRUE(x.grad().has_value());
            expect_values_near(*x.grad(), {2.0f, 4.0f, 6.0f});
        }

        // Only rhs requires grad (scalar base)
        {
            lighter::Tensor rhs(std::vector<float>{1.0f, 2.0f, 3.0f}, {3},
                                device);
            rhs.requires_grad_(true);
            lighter::pow(2.0, rhs).sum().backward();
            ASSERT_TRUE(rhs.grad().has_value());
            expect_values_near(*rhs.grad(),
                               {2.0f * std::log(2.0f), 4.0f * std::log(2.0f),
                                8.0f * std::log(2.0f)});
        }

        // Broadcasted pow backward
        {
            lighter::Tensor matrix(std::vector<float>{2.0f, 3.0f, 4.0f, 5.0f},
                                   {2, 2}, device);
            lighter::Tensor row(std::vector<float>{2.0f, 3.0f}, {2}, device);
            matrix.requires_grad_(true);
            row.requires_grad_(true);

            lighter::pow(matrix, row).sum().backward();
            ASSERT_TRUE(matrix.grad().has_value());
            ASSERT_TRUE(row.grad().has_value());
            EXPECT_EQ(matrix.grad()->shape(), (std::vector<std::size_t>{2, 2}));
            EXPECT_EQ(row.grad()->shape(), (std::vector<std::size_t>{2}));
            expect_values_near(*matrix.grad(), {4.0f, 27.0f, 8.0f, 75.0f});
            expect_values_near(
                *row.grad(),
                {4.0f * std::log(2.0f) + 16.0f * std::log(4.0f),
                 27.0f * std::log(3.0f) + 125.0f * std::log(5.0f)});
        }

        // NoGrad disables tracking
        {
            lighter::Tensor a(std::vector<float>{2.0f, 3.0f}, {2}, device);
            a.requires_grad_(true);
            lighter::NoGrad no_grad;
            lighter::Tensor untracked = a.pow(3.0);
            EXPECT_FALSE(untracked.requires_grad());
            EXPECT_TRUE(untracked.is_leaf());
        }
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

TEST(BinaryOperationsTest, CPUBroadcastAwareGradients)
{
    test_broadcast_autograd(lighter::Device::CPU);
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

TEST(BinaryOperationsTest, CPUInPlaceArithmetic)
{
    test_inplace_elementwise(lighter::Device::CPU);
}

TEST(BinaryOperationsTest, CPUInPlaceBroadcasting)
{
    test_inplace_broadcast(lighter::Device::CPU);
}

TEST(BinaryOperationsTest, CPUInPlaceErrorsAndAutograd)
{
    test_inplace_errors(lighter::Device::CPU);
}

TEST(BinaryOperationsTest, CUDAInPlaceArithmetic)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_inplace_elementwise(lighter::Device::CUDA);
}

TEST(BinaryOperationsTest, CUDAInPlaceBroadcasting)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_inplace_broadcast(lighter::Device::CUDA);
}

TEST(BinaryOperationsTest, CUDAInPlaceErrorsAndAutograd)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_inplace_errors(lighter::Device::CUDA);
}

TEST(BinaryOperationsTest, CPUAutogradGraph)
{
    test_autograd_graph(lighter::Device::CPU);
}

TEST(BinaryOperationsTest, CUDAAutogradGraph)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_autograd_graph(lighter::Device::CUDA);
}

TEST(BinaryOperationsTest, CPUScalarArithmetic)
{
    test_scalar_arithmetic(lighter::Device::CPU);
}

TEST(BinaryOperationsTest, CPUScalarInPlaceAndAutograd)
{
    test_scalar_inplace_and_autograd(lighter::Device::CPU);
}

TEST(BinaryOperationsTest, CUDAScalarArithmetic)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_scalar_arithmetic(lighter::Device::CUDA);
}

TEST(BinaryOperationsTest, CUDAScalarInPlaceAndAutograd)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_scalar_inplace_and_autograd(lighter::Device::CUDA);
}

TEST(BinaryOperationsTest, CPUMaxMin)
{
    test_max_min(lighter::Device::CPU);
}

TEST(BinaryOperationsTest, CUDAMaxMin)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_max_min(lighter::Device::CUDA);
}

TEST(BinaryOperationsTest, CPUMaxMinAutograd)
{
    test_max_min_autograd(lighter::Device::CPU);
}

TEST(BinaryOperationsTest, CUDAMaxMinAutograd)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_max_min_autograd(lighter::Device::CUDA);
}

TEST(BinaryOperationsTest, CPUPow)
{
    test_pow(lighter::Device::CPU);
}

TEST(BinaryOperationsTest, CUDAPow)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_pow(lighter::Device::CUDA);
}

TEST(BinaryOperationsTest, CPUPowAutograd)
{
    test_pow_autograd(lighter::Device::CPU);
}

TEST(BinaryOperationsTest, CUDAPowAutograd)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_pow_autograd(lighter::Device::CUDA);
}

TEST(BinaryOperationsTest, CPUComparisons)
{
    test_comparisons(lighter::Device::CPU);
}

TEST(BinaryOperationsTest, CUDAComparisons)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_comparisons(lighter::Device::CUDA);
}

TEST(BinaryOperationsTest, MixedDTypePromotionCPUAndAutograd)
{
    lighter::Tensor ints(std::vector<std::int32_t>{1, 2, 3}, {3},
                         lighter::Device::CPU);
    lighter::Tensor floats(std::vector<float>{0.5f, 1.5f, 2.5f}, {3},
                           lighter::Device::CPU, true);

    lighter::Tensor sum = ints + floats;
    EXPECT_EQ(sum.dtype(), lighter::DType::FLOAT32);
    EXPECT_EQ(sum.to_vector<float>(), (std::vector<float>{1.5f, 3.5f, 5.5f}));

    // Integer division promotes to FLOAT32
    lighter::Tensor denom(std::vector<std::int32_t>{2, 4, 2}, {3},
                          lighter::Device::CPU);
    lighter::Tensor quot = ints / denom;
    EXPECT_EQ(quot.dtype(), lighter::DType::FLOAT32);
    EXPECT_EQ(quot.to_vector<float>(), (std::vector<float>{0.5f, 0.5f, 1.5f}));

    // In-place safe cast succeeds (INT8 -> FLOAT32)
    lighter::Tensor dst(std::vector<float>{1.0f, 2.0f, 3.0f}, {3},
                        lighter::Device::CPU);
    lighter::Tensor safe_src(std::vector<std::int8_t>{10, 20, 30}, {3},
                             lighter::Device::CPU);
    dst += safe_src;
    EXPECT_EQ(dst.dtype(), lighter::DType::FLOAT32);
    EXPECT_EQ(dst.to_vector<float>(),
              (std::vector<float>{11.0f, 22.0f, 33.0f}));

    // Autograd through promoted float32 + float64 -> float64 casts grad back
    lighter::Tensor f64(std::vector<double>{2.0, 3.0, 4.0}, {3},
                        lighter::Device::CPU, true);
    lighter::Tensor prod = (floats * f64).sum();
    EXPECT_EQ(prod.dtype(), lighter::DType::FLOAT64);
    prod.backward();

    ASSERT_TRUE(floats.grad().has_value());
    EXPECT_EQ(floats.grad()->dtype(), lighter::DType::FLOAT32);
    EXPECT_EQ(floats.grad()->to_vector<float>(),
              (std::vector<float>{2.0f, 3.0f, 4.0f}));
    ASSERT_TRUE(f64.grad().has_value());
    EXPECT_EQ(f64.grad()->dtype(), lighter::DType::FLOAT64);
    EXPECT_EQ(f64.grad()->to_vector<double>(),
              (std::vector<double>{0.5, 1.5, 2.5}));

    // Unary float-math ops and sigmoid promote integer inputs to FLOAT32
    EXPECT_EQ(ints.log().dtype(), lighter::DType::FLOAT32);
    EXPECT_EQ(ints.exp().dtype(), lighter::DType::FLOAT32);
    EXPECT_EQ(ints.sqrt().dtype(), lighter::DType::FLOAT32);
    EXPECT_EQ(ints.sin().dtype(), lighter::DType::FLOAT32);
    EXPECT_EQ(ints.cos().dtype(), lighter::DType::FLOAT32);
    EXPECT_EQ(ints.tanh().dtype(), lighter::DType::FLOAT32);
    EXPECT_EQ(lighter::leaky_relu(ints).dtype(), lighter::DType::FLOAT32);
    EXPECT_EQ(lighter::elu(ints).dtype(), lighter::DType::FLOAT32);
    EXPECT_EQ(lighter::sigmoid(ints).dtype(), lighter::DType::FLOAT32);
    EXPECT_EQ(lighter::softmax(ints, -1).dtype(), lighter::DType::FLOAT32);
    EXPECT_EQ(lighter::log_softmax(ints, -1).dtype(), lighter::DType::FLOAT32);
    EXPECT_EQ(lighter::relu(ints).dtype(), lighter::DType::INT32);
}
