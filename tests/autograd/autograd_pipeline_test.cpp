#include <gtest/gtest.h>
#include <lighter/autograd/no_grad.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/operations/arithmetic.hpp>
#include <lighter/operations/reductions.hpp>
#include <lighter/operations/transfer.hpp>
#include <lighter/operations/views.hpp>

#include <algorithm>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <vector>

#ifdef LIGHTER_ENABLE_CUDA
#include "memory/data_transfer.hpp"
#include <lighter/backend/cuda/availability.hpp>
#endif

namespace
{
    bool cuda_available()
    {
#ifdef LIGHTER_ENABLE_CUDA
        return lighter::cuda::is_available();
#else
        return false;
#endif
    }

    std::vector<float> read_values(const lighter::Tensor& tensor)
    {
        const lighter::Tensor contiguous = tensor.copy();
        std::vector<float> values(contiguous.size());
        if (contiguous.size() == 0)
            return values;

        if (contiguous.device() == lighter::Device::CPU)
        {
            const auto* data = static_cast<const float*>(contiguous.data());
            std::copy(data, data + contiguous.size(), values.begin());
        }
#ifdef LIGHTER_ENABLE_CUDA
        else
        {
            lighter::memory::transfer_data(
                contiguous.data(), contiguous.device(), values.data(),
                lighter::Device::CPU, contiguous.size() * sizeof(float));
        }
#endif
        return values;
    }

    void expect_grad(const lighter::Tensor& leaf,
                     const std::vector<std::size_t>& expected_shape,
                     lighter::Device expected_device,
                     const std::vector<float>& expected_values)
    {
        const auto grad = leaf.grad();
        ASSERT_TRUE(grad.has_value());
        EXPECT_EQ(grad->shape(), expected_shape);
        EXPECT_EQ(grad->device(), expected_device);
        const auto actual = read_values(*grad);
        ASSERT_EQ(actual.size(), expected_values.size());
        for (std::size_t i = 0; i < expected_values.size(); ++i)
            EXPECT_NEAR(actual[i], expected_values[i], 1e-4f) << "index " << i;
    }

    void test_view_chain_backward(lighter::Device device)
    {
        lighter::Tensor x(
            std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3},
            device, true);
        lighter::Tensor w(
            std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {6}, device,
            true);

        // x {2,3} -> unsqueeze -> squeeze -> T {3,2} -> reshape copy {2,3}
        //         -> flatten {6} gives {1, 4, 2, 5, 3, 6}
        lighter::Tensor y =
            x.unsqueeze(1).squeeze(1).T().reshape({2, 3}).flatten();
        lighter::Tensor loss = (y * w).sum();
        loss.backward();

        expect_grad(x, {2, 3}, device,
                    {1.0f, 3.0f, 5.0f, 2.0f, 4.0f, 6.0f});
        expect_grad(w, {6}, device, {1.0f, 4.0f, 2.0f, 5.0f, 3.0f, 6.0f});
    }

    void test_indexing_and_slice_backward(lighter::Device device)
    {
        lighter::Tensor x(
            std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f},
            {2, 4}, device, true);

        // a = {{1, 3}, {5, 7}}
        lighter::Tensor a = x[lighter::Slice{}, lighter::Slice{0, 4, 2}];
        // b = {{4, 2}, {8, 6}} (negative step)
        lighter::Tensor b =
            x[lighter::Slice{},
              lighter::Slice{std::nullopt, std::nullopt, -2}];
        // c = {{6, 7}} (integer index + NewAxis + slice)
        lighter::Tensor c = x[1, lighter::NewAxis{}, lighter::Slice{1, 3}];
        // empty slice contributes zero gradient
        lighter::Tensor empty = x[lighter::Slice{}, lighter::Slice{2, 2}];

        lighter::Tensor loss =
            ((a * 2.0 + b * 3.0) * c).sum() + empty.sum();
        loss.backward();

        expect_grad(x, {2, 4}, device,
                    {12.0f, 21.0f, 14.0f, 18.0f, 12.0f, 69.0f, 58.0f, 18.0f});
    }

    void test_full_pipeline_backward(lighter::Device device)
    {
        lighter::Tensor x(
            std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3},
            device, true);
        lighter::Tensor bias(std::vector<float>{0.5f, -1.0f, 2.0f}, {3}, device,
                             true);
        lighter::Tensor scale(std::vector<float>{2.0f}, {1}, device, true);
        const lighter::Tensor constant(std::vector<float>(6, 1.0f), {2, 3},
                                       device, false);

        lighter::Tensor h = (x + bias) * scale;
        lighter::Tensor h_copy = h.copy();
        lighter::Tensor row_sum = h_copy.sum(1, true);
        lighter::Tensor centered = h_copy - (row_sum / 3.0);
        lighter::Tensor sq = centered * centered;
        lighter::Tensor folded = sq.T().reshape({2, 3}) + constant;
        lighter::Tensor loss = folded.sum() + (row_sum * 0.5).sum();
        loss.backward();

        expect_grad(x, {2, 3}, device,
                    {-7.0f, -11.0f, 21.0f, -7.0f, -11.0f, 21.0f});
        expect_grad(bias, {3}, device, {-14.0f, -22.0f, 42.0f});
        expect_grad(scale, {1}, device, {88.0f});
        EXPECT_FALSE(constant.grad().has_value());
    }

    void test_sum_to_and_multi_branch_accumulation(lighter::Device device)
    {
        lighter::Tensor x(
            std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3},
            device, true);

        lighter::Tensor b1 = lighter::sum_to(x, {3}) * 3.0;
        lighter::Tensor b2 = lighter::sum_to(x, {1, 3}) * 2.0;
        lighter::Tensor b3 = x.sum(std::vector<std::ptrdiff_t>{0}, true) / 2.0;

        lighter::Tensor loss = (b1 + b2 + b3).sum();
        loss.backward();

        expect_grad(x, {2, 3}, device,
                    {5.5f, 5.5f, 5.5f, 5.5f, 5.5f, 5.5f});
    }

    void test_pipeline_errors(lighter::Device device)
    {
        // Backward on tensor that does not require gradients
        lighter::Tensor untracked(
            std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f}, {2, 2}, device, false);
        lighter::Tensor untracked_loss = untracked.sum();
        EXPECT_THROW(untracked_loss.backward(), std::runtime_error);
        EXPECT_THROW(untracked.backward(lighter::Tensor::ones_like(untracked)),
                     std::runtime_error);

        // Implicit backward on non-scalar and empty tensors
        lighter::Tensor x(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f}, {2, 2},
                          device, true);
        EXPECT_THROW(x.backward(), std::invalid_argument);

        lighter::Tensor empty(std::vector<float>{}, {0, 2}, device, true);
        EXPECT_THROW(empty.backward(), std::invalid_argument);

        // Explicit backward with mismatched shape or dtype
        EXPECT_THROW(x.backward(lighter::Tensor::ones({4}, lighter::DType::FLOAT32,
                                                      device)),
                     std::invalid_argument);
        EXPECT_THROW(x.backward(lighter::Tensor::ones(
                         {2, 2}, lighter::DType::FLOAT64, device)),
                     std::invalid_argument);

        // In-place modification of a leaf requiring grad
        EXPECT_THROW(x += 1.0, std::runtime_error);
        EXPECT_EQ(x.version(), 0);

        // In-place modification of a saved non-tracked operand invalidates
        // backward through the pipeline
        lighter::Tensor a(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f}, {2, 2},
                          device, true);
        lighter::Tensor b(std::vector<float>{2.0f, 3.0f, 4.0f, 5.0f}, {2, 2},
                          device, false);
        lighter::Tensor loss = (a * b).T().reshape({4}).sum();
        b += 1.0;
        EXPECT_THROW(loss.backward(), std::runtime_error);

        // Pipeline built under NoGrad cannot run backward
        {
            lighter::NoGrad no_grad;
            lighter::Tensor no_grad_loss = (a.T().copy() * 2.0).sum();
            EXPECT_FALSE(no_grad_loss.requires_grad());
            EXPECT_TRUE(no_grad_loss.is_leaf());
            EXPECT_THROW(no_grad_loss.backward(), std::runtime_error);
        }
    }
} // namespace

TEST(AutogradPipelineTest, CPUViewChainBackward)
{
    test_view_chain_backward(lighter::Device::CPU);
}

TEST(AutogradPipelineTest, CUDAViewChainBackward)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_view_chain_backward(lighter::Device::CUDA);
}

TEST(AutogradPipelineTest, CPUIndexingAndSliceBackward)
{
    test_indexing_and_slice_backward(lighter::Device::CPU);
}

TEST(AutogradPipelineTest, CUDAIndexingAndSliceBackward)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_indexing_and_slice_backward(lighter::Device::CUDA);
}

TEST(AutogradPipelineTest, CPUFullPipelineBackward)
{
    test_full_pipeline_backward(lighter::Device::CPU);
}

TEST(AutogradPipelineTest, CUDAFullPipelineBackward)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_full_pipeline_backward(lighter::Device::CUDA);
}

TEST(AutogradPipelineTest, CPUSumToAndMultiBranchAccumulation)
{
    test_sum_to_and_multi_branch_accumulation(lighter::Device::CPU);
}

TEST(AutogradPipelineTest, CUDASumToAndMultiBranchAccumulation)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_sum_to_and_multi_branch_accumulation(lighter::Device::CUDA);
}

TEST(AutogradPipelineTest, CrossDeviceTransferBackward)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";

    lighter::Tensor x_cpu(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f}, {2, 2},
                          lighter::Device::CPU, true);
    lighter::Tensor w_cuda(std::vector<float>{5.0f, 6.0f, 7.0f, 8.0f}, {2, 2},
                           lighter::Device::CUDA, true);

    lighter::Tensor prod = (x_cpu.to(lighter::Device::CUDA) * w_cuda).T();
    lighter::Tensor loss = (prod.to(lighter::Device::CPU) * 2.0).sum();
    loss.backward();

    expect_grad(x_cpu, {2, 2}, lighter::Device::CPU,
                {10.0f, 12.0f, 14.0f, 16.0f});
    expect_grad(w_cuda, {2, 2}, lighter::Device::CUDA,
                {2.0f, 4.0f, 6.0f, 8.0f});
}

TEST(AutogradPipelineTest, CPUPipelineErrors)
{
    test_pipeline_errors(lighter::Device::CPU);
}

TEST(AutogradPipelineTest, CUDAPipelineErrors)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";
    test_pipeline_errors(lighter::Device::CUDA);
}

TEST(AutogradPipelineTest, CrossDeviceBackwardError)
{
    if (!cuda_available())
        GTEST_SKIP() << "No CUDA device available or CUDA support is disabled";

    lighter::Tensor x_cpu(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f}, {2, 2},
                          lighter::Device::CPU, true);
    lighter::Tensor grad_cuda =
        lighter::Tensor::ones({2, 2}, lighter::DType::FLOAT32,
                              lighter::Device::CUDA);
    EXPECT_THROW(x_cpu.backward(grad_cuda), std::invalid_argument);
}
