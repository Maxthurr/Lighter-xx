#include "autograd/autograd_metadata.hpp"
#include "autograd/autograd_node.hpp"
#include "autograd/autograd_tensor_access.hpp"
#include "autograd/version_counter.hpp"
#include "memory/data_transfer.hpp"

#include <algorithm>
#include <cstddef>
#include <gtest/gtest.h>
#include <initializer_list>
#include <lighter/core/tensor.hpp>
#include <lighter/operations/arithmetic.hpp>
#include <lighter/operations/views.hpp>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef LIGHTER_ENABLE_CUDA
#include <lighter/backend/cuda/availability.hpp>
#endif

namespace lighter
{
    struct TensorTestAccess
    {
        static void set_grad(Tensor& tensor, Tensor grad)
        {
            tensor.ensure_autograd_meta().grad = std::move(grad);
        }

        static bool has_autograd_metadata(const Tensor& tensor)
        {
            return tensor.autograd_state_->meta != nullptr;
        }

        static bool shares_autograd_state(const Tensor& lhs, const Tensor& rhs)
        {
            return lhs.autograd_state_ == rhs.autograd_state_;
        }

        static void set_is_leaf(Tensor& tensor, bool is_leaf)
        {
            tensor.ensure_autograd_meta().is_leaf = is_leaf;
        }

        static void bump_version(Tensor& tensor)
        {
            tensor.version_counter_->bump();
        }

        static Tensor make_view(const Tensor& tensor,
                                std::vector<std::size_t> shape,
                                std::vector<std::ptrdiff_t> strides,
                                std::ptrdiff_t storage_offset = 0)
        {
            Tensor view = tensor;
            view.prepare_operation_result(tensor, true);
            std::size_t size = 1;
            for (const std::size_t dim : shape)
                size *= dim;

            view.metadata_ = {std::move(shape), std::move(strides), size,
                              storage_offset};
            view.update_contiguity();
            return view;
        }
    };
} // namespace lighter

namespace
{
    class TestAutogradNode final
        : public lighter::autograd::detail::AutogradNode
    {
    public:
        lighter::autograd::detail::Gradients
        backward(const lighter::autograd::detail::Gradients&) override
        {
            return {};
        }
    };

    void expect_flattened_view_copy(lighter::Device device,
                                    const std::vector<float>& source,
                                    std::vector<std::size_t> view_shape,
                                    std::vector<std::ptrdiff_t> view_strides,
                                    std::size_t view_offset,
                                    const std::vector<float>& expected)
    {
        lighter::Tensor backing({source.size()});
        auto* backing_data = static_cast<float*>(backing.data());
        std::copy(source.begin(), source.end(), backing_data);

        if (device != lighter::Device::CPU)
            backing = backing.to(device);

        const lighter::Tensor view = lighter::TensorTestAccess::make_view(
            backing, std::move(view_shape), std::move(view_strides),
            view_offset);

        try
        {
            const lighter::Tensor flattened = lighter::flatten(view);
            EXPECT_EQ(flattened.shape(),
                      (std::vector<std::size_t>{expected.size()}));
            EXPECT_EQ(flattened.strides(), (std::vector<std::ptrdiff_t>{1}));
            EXPECT_NE(flattened.data(), view.data());

            std::vector<float> actual(expected.size());
            if (device == lighter::Device::CPU)
            {
                std::copy_n(static_cast<const float*>(flattened.data()),
                            actual.size(), actual.begin());
            }
#ifdef LIGHTER_ENABLE_CUDA
            else
            {
                lighter::memory::transfer_data(
                    flattened.data(), device, actual.data(),
                    lighter::Device::CPU, actual.size() * sizeof(float));
            }
#endif
            EXPECT_EQ(actual, expected);
        }
        catch (const std::exception& error)
        {
            ADD_FAILURE() << "flatten threw: " << error.what();
        }
    }

#ifdef LIGHTER_ENABLE_CUDA
    void require_cuda_device()
    {
        if (!lighter::cuda::is_available())
            GTEST_SKIP() << "No CUDA device available";
    }
#endif
} // namespace

TEST(TensorTest, ComputesSizeAndStrideForOneDimensionalShape)
{
    const lighter::Tensor tensor({5});

    EXPECT_EQ(tensor.size(), 5);
    EXPECT_EQ(tensor.bytes(), 5 * sizeof(float));
    EXPECT_EQ(tensor.strides(), (std::vector<std::ptrdiff_t>{1}));
    EXPECT_TRUE(tensor.is_contiguous());
}

TEST(TensorTest, TracksContiguityAcrossViewOperations)
{
    const lighter::Tensor tensor({2, 3});
    EXPECT_TRUE(tensor.is_contiguous());

    const lighter::Tensor transposed = lighter::T(tensor);
    EXPECT_FALSE(transposed.is_contiguous());
    EXPECT_TRUE(lighter::T(transposed).is_contiguous());

    const lighter::Tensor strided =
        tensor[lighter::Slice{}, lighter::Slice{std::nullopt, std::nullopt, 2}];
    EXPECT_FALSE(strided.is_contiguous());
    EXPECT_TRUE(lighter::flatten(strided).is_contiguous());

    EXPECT_TRUE(lighter::unsqueeze(tensor, 0).is_contiguous());
    EXPECT_TRUE(lighter::squeeze(tensor).is_contiguous());
}

TEST(TensorTest, RequiresGradDefaultsToFalseAndCanBeEnabled)
{
    const lighter::Tensor default_tensor({2, 3});
    const lighter::Tensor gradient_tensor({2, 3}, lighter::DType::FLOAT32,
                                          lighter::Device::CPU, true);

    EXPECT_FALSE(default_tensor.requires_grad());
    EXPECT_FALSE(
        lighter::TensorTestAccess::has_autograd_metadata(default_tensor));
    EXPECT_TRUE(gradient_tensor.requires_grad());
    EXPECT_TRUE(
        lighter::TensorTestAccess::has_autograd_metadata(gradient_tensor));
}

TEST(TensorTest, IsLeafDefaultsToTrueAndCanRepresentOperationResults)
{
    lighter::Tensor tensor({2});
    EXPECT_TRUE(tensor.is_leaf());

    tensor.requires_grad_();
    EXPECT_TRUE(tensor.is_leaf());

    lighter::TensorTestAccess::set_is_leaf(tensor, false);
    EXPECT_FALSE(tensor.is_leaf());
}

TEST(TensorTest, VersionCounterIsAllocatedAndSharedByShallowCopiesAndViews)
{
    lighter::Tensor tensor({2, 3});
    EXPECT_EQ(tensor.version(), 0);

    lighter::Tensor shallow_copy = tensor;
    lighter::Tensor view = lighter::T(tensor);
    lighter::Tensor deep_copy = tensor.copy();

    lighter::TensorTestAccess::bump_version(view);

    EXPECT_EQ(tensor.version(), 1);
    EXPECT_EQ(shallow_copy.version(), 1);
    EXPECT_EQ(view.version(), 1);
    EXPECT_EQ(deep_copy.version(), 0);
}

TEST(TensorTest, AutogradAccessAttachesHistoryAndCachesLeafAccumulator)
{
    using lighter::autograd::detail::AutogradTensorAccess;

    lighter::Tensor leaf({2}, lighter::DType::FLOAT32, lighter::Device::CPU,
                         true);
    const auto accumulator =
        AutogradTensorAccess::get_or_create_grad_accumulator(leaf);

    ASSERT_NE(accumulator, nullptr);
    EXPECT_EQ(AutogradTensorAccess::metadata(leaf).grad_accumulator.lock(),
              accumulator);
    EXPECT_EQ(AutogradTensorAccess::get_or_create_grad_accumulator(leaf),
              accumulator);

    const lighter::Tensor input({2}, lighter::DType::FLOAT32,
                                lighter::Device::CPU, true);
    lighter::Tensor result({2});
    const auto grad_fn = std::make_shared<TestAutogradNode>();
    AutogradTensorAccess::prepare_operation_result(result, input, false,
                                                   grad_fn);

    EXPECT_FALSE(result.is_leaf());
    EXPECT_TRUE(result.requires_grad());
    EXPECT_EQ(AutogradTensorAccess::metadata(result).grad_fn, grad_fn);
}

TEST(TensorTest, AutogradNodeDetectsSavedTensorVersionChanges)
{
    using lighter::autograd::detail::AutogradTensorAccess;

    lighter::Tensor tensor({2});
    TestAutogradNode node;
    node.save_tensor_version(AutogradTensorAccess::capture_version(tensor));

    EXPECT_NO_THROW(node.validate_saved_tensor_versions());
    lighter::TensorTestAccess::bump_version(tensor);
    EXPECT_THROW(node.validate_saved_tensor_versions(), std::runtime_error);
}

TEST(TensorTest, SavedVersionCounterOutlivesItsTensor)
{
    using lighter::autograd::detail::AutogradTensorAccess;

    TestAutogradNode node;
    {
        const lighter::Tensor tensor({2});
        node.save_tensor_version(AutogradTensorAccess::capture_version(tensor));
    }

    EXPECT_NO_THROW(node.validate_saved_tensor_versions());
}

TEST(TensorTest, RequiresGradCanBeChangedAfterConstruction)
{
    lighter::Tensor tensor({2});

    tensor.requires_grad_();
    EXPECT_TRUE(tensor.requires_grad());

    tensor.requires_grad_(false);
    EXPECT_FALSE(tensor.requires_grad());
}

TEST(TensorTest, RequiresGradChangesAreSharedByCopiesWithMetadata)
{
    lighter::Tensor tensor({2});
    tensor.requires_grad_();

    lighter::Tensor copy = tensor;
    copy.requires_grad_(false);

    EXPECT_FALSE(tensor.requires_grad());
    EXPECT_FALSE(copy.requires_grad());
}

TEST(TensorTest, EnablingRequiresGradUpdatesCopyMadeBeforeMetadata)
{
    lighter::Tensor tensor({2});
    lighter::Tensor copy = tensor;

    tensor.requires_grad_();

    EXPECT_TRUE(tensor.requires_grad());
    EXPECT_TRUE(copy.requires_grad());
    EXPECT_TRUE(lighter::TensorTestAccess::shares_autograd_state(tensor, copy));

    copy.requires_grad_(false);
    EXPECT_FALSE(tensor.requires_grad());
}

TEST(TensorTest, ViewsHaveIndependentAutogradMetadata)
{
    lighter::Tensor tensor({2, 3}, lighter::DType::FLOAT32,
                           lighter::Device::CPU, true);
    lighter::Tensor view = lighter::T(tensor);

    EXPECT_TRUE(tensor.requires_grad());
    EXPECT_TRUE(view.requires_grad());
    EXPECT_TRUE(tensor.is_leaf());
    EXPECT_FALSE(view.is_leaf());
    EXPECT_FALSE(
        lighter::TensorTestAccess::shares_autograd_state(tensor, view));
    EXPECT_EQ(tensor.version(), view.version());

    view.requires_grad_(false);
    EXPECT_TRUE(tensor.requires_grad());
    EXPECT_FALSE(view.requires_grad());
}

TEST(TensorTest, DeepCopyIsAnIndependentDifferentiableResult)
{
    lighter::Tensor tensor({2}, lighter::DType::FLOAT32, lighter::Device::CPU,
                           true);

    const lighter::Tensor copied = tensor.copy();

    EXPECT_TRUE(copied.requires_grad());
    EXPECT_FALSE(copied.is_leaf());
    EXPECT_TRUE(tensor.is_leaf());

    lighter::TensorTestAccess::bump_version(tensor);
    EXPECT_EQ(tensor.version(), 1);
    EXPECT_EQ(copied.version(), 0);
}

TEST(TensorTest, DataConstructorInitializesRequiresGrad)
{
    const lighter::Tensor tensor(std::vector<float>{1.0f, 2.0f}, {2},
                                 lighter::Device::CPU, true);

    EXPECT_TRUE(tensor.requires_grad());
}

TEST(TensorTest, GradGetterReturnsNullUntilGradientIsSet)
{
    lighter::Tensor tensor({2}, lighter::DType::FLOAT32, lighter::Device::CPU,
                           true);

    EXPECT_FALSE(tensor.grad().has_value());

    lighter::TensorTestAccess::set_grad(
        tensor, lighter::Tensor(std::vector<float>{3.0f, 5.0f}, {2}));

    const auto grad = tensor.grad();
    ASSERT_TRUE(grad.has_value());
    EXPECT_EQ(grad->shape(), (std::vector<std::size_t>{2}));
    EXPECT_FLOAT_EQ(static_cast<const float*>(grad->data())[0], 3.0f);
    EXPECT_FLOAT_EQ(static_cast<const float*>(grad->data())[1], 5.0f);
}

TEST(TensorTest, ComputesContiguousRowMajorStrides)
{
    const lighter::Tensor tensor({2, 3, 4});

    EXPECT_EQ(tensor.size(), 24);
    EXPECT_EQ(tensor.strides(), (std::vector<std::ptrdiff_t>{12, 4, 1}));
}

TEST(TensorTest, ZerosInitializesTensorData)
{
    const lighter::Tensor tensor = lighter::Tensor::zeros({2, 3});

    EXPECT_EQ(tensor.shape(), (std::vector<std::size_t>{2, 3}));
    EXPECT_EQ(tensor.size(), 6);
    for (std::size_t i = 0; i < tensor.size(); ++i)
        EXPECT_FLOAT_EQ(static_cast<const float*>(tensor.data())[i], 0.0f);
}

TEST(TensorTest, OnesAndFullInitializeAllSupportedDtypes)
{
    const auto ones = lighter::Tensor::ones({3});
    for (std::size_t i = 0; i < ones.size(); ++i)
        EXPECT_FLOAT_EQ(static_cast<const float*>(ones.data())[i], 1.0f);

    const auto full = lighter::Tensor::full({2}, 2.5, lighter::DType::FLOAT64);
    for (std::size_t i = 0; i < full.size(); ++i)
        EXPECT_DOUBLE_EQ(static_cast<const double*>(full.data())[i], 2.5);

    const auto integers =
        lighter::Tensor::full({2}, 3.9, lighter::DType::INT32);
    EXPECT_EQ(static_cast<const std::int32_t*>(integers.data())[0], 3);
    EXPECT_EQ(static_cast<const std::int32_t*>(integers.data())[1], 3);
}

TEST(TensorTest, FullRejectsInvalidIntegerFillValuesAndFloat16)
{
    EXPECT_THROW(lighter::Tensor::full({1}, 128, lighter::DType::INT8),
                 std::out_of_range);
    EXPECT_THROW(lighter::Tensor::full({1},
                                       std::numeric_limits<double>::infinity(),
                                       lighter::DType::INT32),
                 std::invalid_argument);
    EXPECT_THROW(lighter::Tensor::ones({1}, lighter::DType::FLOAT16),
                 std::invalid_argument);
}

TEST(TensorTest, LikeFactoriesPreserveShapeDtypeAndDeviceByDefault)
{
    const lighter::Tensor input({2, 3}, lighter::DType::FLOAT64);
    const auto empty = lighter::Tensor::empty_like(input);
    const auto zeros = lighter::Tensor::zeros_like(input);
    const auto ones = lighter::Tensor::ones_like(input);
    const auto full = lighter::Tensor::full_like(input, 4.25);

    for (const auto* result : {&empty, &zeros, &ones, &full})
    {
        EXPECT_EQ(result->shape(), input.shape());
        EXPECT_EQ(result->dtype(), input.dtype());
        EXPECT_EQ(result->device(), input.device());
    }

    for (std::size_t i = 0; i < input.size(); ++i)
    {
        EXPECT_DOUBLE_EQ(static_cast<const double*>(zeros.data())[i], 0.0);
        EXPECT_DOUBLE_EQ(static_cast<const double*>(ones.data())[i], 1.0);
        EXPECT_DOUBLE_EQ(static_cast<const double*>(full.data())[i], 4.25);
    }
}

TEST(TensorTest, LikeFactoriesAllowDtypeAndDeviceOverrides)
{
    const lighter::Tensor input({2}, lighter::DType::FLOAT32);
    const auto result = lighter::Tensor::full_like(
        input, 7, lighter::DType::INT64, lighter::Device::CPU);

    EXPECT_EQ(result.shape(), input.shape());
    EXPECT_EQ(result.dtype(), lighter::DType::INT64);
    EXPECT_EQ(result.device(), lighter::Device::CPU);
    EXPECT_EQ(static_cast<const std::int64_t*>(result.data())[0], 7);
    EXPECT_EQ(static_cast<const std::int64_t*>(result.data())[1], 7);
}

TEST(TensorTest, SupportsZeroDimensionalScalar)
{
    lighter::Tensor scalar(std::vector<std::size_t>{});

    EXPECT_EQ(scalar.ndim(), 0);
    EXPECT_TRUE(scalar.shape().empty());
    EXPECT_TRUE(scalar.strides().empty());
    EXPECT_EQ(scalar.size(), 1);
    EXPECT_EQ(scalar.bytes(), scalar.itemsize());

    *static_cast<float*>(scalar.data()) = 3.5f;
    const lighter::Tensor copied = scalar.copy();
    EXPECT_FLOAT_EQ(static_cast<const float*>(copied.data())[0], 3.5f);

    const lighter::Tensor transposed = lighter::T(scalar);
    EXPECT_EQ(transposed.ndim(), 0);
    EXPECT_EQ(transposed.size(), 1);
    EXPECT_EQ(transposed.data(), scalar.data());

    const lighter::Tensor flattened = lighter::flatten(scalar);
    EXPECT_EQ(flattened.shape(), (std::vector<std::size_t>{1}));
    EXPECT_EQ(flattened.data(), scalar.data());
}

TEST(TensorTest, FlattenContiguousTensorReturnsSharedOneDimensionalView)
{
    lighter::Tensor tensor({2, 3});
    auto* original_data = static_cast<float*>(tensor.data());
    for (std::size_t i = 0; i < tensor.size(); ++i)
        original_data[i] = static_cast<float>(i);

    lighter::Tensor flattened = lighter::flatten(tensor);

    EXPECT_EQ(flattened.shape(), (std::vector<std::size_t>{6}));
    EXPECT_EQ(flattened.strides(), (std::vector<std::ptrdiff_t>{1}));
    EXPECT_EQ(flattened.data(), tensor.data());
    for (std::size_t i = 0; i < flattened.size(); ++i)
        EXPECT_EQ(static_cast<const float*>(flattened.data())[i],
                  static_cast<float>(i));

    static_cast<float*>(flattened.data())[2] = 42.0f;
    EXPECT_EQ(original_data[2], 42.0f);
}

TEST(TensorTest, FlattenSkipsSingletonDimensions)
{
    lighter::Tensor tensor({1, 2, 1, 3});

    const lighter::Tensor flattened = lighter::flatten(tensor);

    EXPECT_EQ(flattened.shape(), (std::vector<std::size_t>{6}));
    EXPECT_EQ(flattened.strides(), (std::vector<std::ptrdiff_t>{1}));
    EXPECT_EQ(flattened.data(), tensor.data());
}

TEST(TensorTest, FlattenSingleElementTensor)
{
    lighter::Tensor tensor({1, 1});

    const lighter::Tensor flattened = lighter::flatten(tensor);

    EXPECT_EQ(flattened.shape(), (std::vector<std::size_t>{1}));
    EXPECT_EQ(flattened.strides(), (std::vector<std::ptrdiff_t>{1}));
    EXPECT_EQ(flattened.data(), tensor.data());
}

TEST(TensorTest, TLeavesOneDimensionalViewUnchanged)
{
    const lighter::Tensor backing({6});
    const lighter::Tensor view =
        lighter::TensorTestAccess::make_view(backing, {3}, {2}, 1);

    const lighter::Tensor transposed = lighter::T(view);

    EXPECT_EQ(transposed.shape(), view.shape());
    EXPECT_EQ(transposed.strides(), view.strides());
    EXPECT_EQ(transposed.storage_offset(), view.storage_offset());
    EXPECT_EQ(transposed.data(), view.data());
}

TEST(TensorTest, TSwapsTwoDimensionalShapeAndStrides)
{
    const lighter::Tensor tensor({2, 3});

    const lighter::Tensor transposed = lighter::T(tensor);

    EXPECT_EQ(transposed.shape(), (std::vector<std::size_t>{3, 2}));
    EXPECT_EQ(transposed.strides(), (std::vector<std::ptrdiff_t>{1, 3}));
    EXPECT_EQ(transposed.data(), tensor.data());

    const lighter::Tensor restored = lighter::T(transposed);
    EXPECT_EQ(restored.shape(), tensor.shape());
    EXPECT_EQ(restored.strides(), tensor.strides());
    EXPECT_EQ(restored.data(), tensor.data());
}

TEST(TensorTest, TReversesAllDimensionsAndPreservesOffset)
{
    const lighter::Tensor backing({30});
    const lighter::Tensor view =
        lighter::TensorTestAccess::make_view(backing, {2, 3, 4}, {12, 4, 1}, 2);

    const lighter::Tensor transposed = lighter::T(view);

    EXPECT_EQ(transposed.shape(), (std::vector<std::size_t>{4, 3, 2}));
    EXPECT_EQ(transposed.strides(), (std::vector<std::ptrdiff_t>{1, 4, 12}));
    EXPECT_EQ(transposed.storage_offset(), view.storage_offset());
    EXPECT_EQ(transposed.data(), view.data());
}

TEST(TensorTest, TTransposesNoncontiguousOffsetViewLogically)
{
    lighter::Tensor backing({8});
    auto* values = static_cast<float*>(backing.data());
    for (std::size_t i = 0; i < backing.size(); ++i)
        values[i] = static_cast<float>(i);

    const lighter::Tensor view =
        lighter::TensorTestAccess::make_view(backing, {2, 3}, {4, 1}, 1);
    const lighter::Tensor transposed = lighter::T(view);

    EXPECT_EQ(transposed.shape(), (std::vector<std::size_t>{3, 2}));
    EXPECT_EQ(transposed.strides(), (std::vector<std::ptrdiff_t>{1, 4}));
    EXPECT_EQ(transposed.storage_offset(), view.storage_offset());
    EXPECT_EQ(transposed.data(), view.data());

    const lighter::Tensor copied = transposed.copy();
    EXPECT_EQ(std::vector<float>(static_cast<const float*>(copied.data()),
                                 static_cast<const float*>(copied.data()) +
                                     copied.size()),
              (std::vector<float>{1.0f, 5.0f, 2.0f, 6.0f, 3.0f, 7.0f}));
}

TEST(TensorTest, CopyContiguousViewHonorsStorageOffset)
{
    lighter::Tensor backing({8});
    auto* values = static_cast<float*>(backing.data());
    for (std::size_t i = 0; i < backing.size(); ++i)
        values[i] = static_cast<float>(i);

    const lighter::Tensor view =
        lighter::TensorTestAccess::make_view(backing, {2, 3}, {3, 1}, 1);
    const lighter::Tensor copied = view.copy();

    EXPECT_EQ(copied.shape(), view.shape());
    EXPECT_NE(copied.data(), view.data());
    EXPECT_EQ(static_cast<const float*>(copied.data())[0], 1.0f);
    EXPECT_EQ(static_cast<const float*>(copied.data())[5], 6.0f);
}

TEST(TensorTest, CopyNoncontiguousOneDimensionalViewUsesStride)
{
    lighter::Tensor backing({6});
    auto* values = static_cast<float*>(backing.data());
    for (std::size_t i = 0; i < backing.size(); ++i)
        values[i] = static_cast<float>(i);

    const lighter::Tensor view =
        lighter::TensorTestAccess::make_view(backing, {3}, {2}, 1);
    const lighter::Tensor copied = view.copy();

    EXPECT_EQ(copied.shape(), view.shape());
    EXPECT_NE(copied.data(), view.data());
    EXPECT_EQ(std::vector<float>(static_cast<const float*>(copied.data()),
                                 static_cast<const float*>(copied.data()) + 3),
              (std::vector<float>{1.0f, 3.0f, 5.0f}));
}

#ifdef LIGHTER_ENABLE_CUDA
TEST(TensorTest, ToCopiesOffsetAndNoncontiguousViews)
{
    require_cuda_device();

    lighter::Tensor backing(std::vector<float>{0, 1, 2, 3, 4, 5, 6, 7}, {8});
    const lighter::Tensor offset_view =
        lighter::TensorTestAccess::make_view(backing, {2, 3}, {3, 1}, 1);
    const lighter::Tensor transposed_view =
        lighter::TensorTestAccess::make_view(backing, {2, 3}, {1, 2});

    const auto offset_copy =
        offset_view.to(lighter::Device::CUDA).to(lighter::Device::CPU);
    const auto transposed_copy =
        transposed_view.to(lighter::Device::CUDA).to(lighter::Device::CPU);

    EXPECT_EQ(std::vector<float>(static_cast<const float*>(offset_copy.data()),
                                 static_cast<const float*>(offset_copy.data()) +
                                     offset_copy.size()),
              (std::vector<float>{1, 2, 3, 4, 5, 6}));
    EXPECT_EQ(
        std::vector<float>(static_cast<const float*>(transposed_copy.data()),
                           static_cast<const float*>(transposed_copy.data()) +
                               transposed_copy.size()),
        (std::vector<float>{0, 2, 4, 1, 3, 5}));
}
#endif

TEST(TensorTest, FlattenGappedViewCopiesLogicalElements)
{
    expect_flattened_view_copy(lighter::Device::CPU, {0, 1, 2, 3, 4, 5, 6, 7},
                               {2, 3}, {4, 1}, 1, {1, 2, 3, 5, 6, 7});
}

TEST(TensorTest, FlattenTransposedViewCopiesLogicalElements)
{
    expect_flattened_view_copy(lighter::Device::CPU, {0, 1, 2, 3, 4, 5}, {2, 3},
                               {1, 2}, 0, {0, 2, 4, 1, 3, 5});
}

TEST(TensorTest, SupportsZeroSizedDimensions)
{
    const lighter::Tensor tensor({2, 0, 3});

    EXPECT_EQ(tensor.shape(), (std::vector<std::size_t>{2, 0, 3}));
    EXPECT_EQ(tensor.strides(), (std::vector<std::ptrdiff_t>{0, 3, 1}));
    EXPECT_EQ(tensor.size(), 0);
    EXPECT_EQ(tensor.bytes(), 0);
}

TEST(TensorTest, IntegerIndexRemovesAxisAndUpdatesOffset)
{
    const lighter::Tensor tensor({3, 4});

    const lighter::Tensor view = tensor[1];

    EXPECT_EQ(view.shape(), (std::vector<std::size_t>{4}));
    EXPECT_EQ(view.strides(), (std::vector<std::ptrdiff_t>{1}));
    EXPECT_EQ(view.storage_offset(), 4);
    EXPECT_EQ(view.size(), 4);
}

TEST(TensorTest, IntegerIndexSupportsNegativeIndices)
{
    const lighter::Tensor tensor({3, 4});

    const lighter::Tensor view = tensor[-1];

    EXPECT_EQ(view.shape(), (std::vector<std::size_t>{4}));
    EXPECT_EQ(view.storage_offset(), 8);
}

TEST(TensorTest, MultipleIntegerIndicesProduceScalarView)
{
    const lighter::Tensor tensor({3, 4});

    const lighter::Tensor view = tensor[1, 2];

    EXPECT_TRUE(view.shape().empty());
    EXPECT_TRUE(view.strides().empty());
    EXPECT_EQ(view.storage_offset(), 6);
    EXPECT_EQ(view.size(), 1);
}

TEST(TensorTest, IntegerIndexRejectsOutOfBoundsValues)
{
    const lighter::Tensor tensor({3});

    EXPECT_THROW((tensor[3]), std::out_of_range);
    EXPECT_THROW((tensor[-4]), std::out_of_range);
    EXPECT_THROW((tensor[std::numeric_limits<std::size_t>::max()]),
                 std::out_of_range);
}

TEST(TensorTest, RejectsMoreConsumingIndicesThanDimensions)
{
    const lighter::Tensor tensor({2, 3});

    EXPECT_THROW((tensor[0, 0, 0]), std::out_of_range);
    EXPECT_THROW((tensor[0, 0, lighter::Slice{}]), std::out_of_range);
}

TEST(TensorTest, NewAxisInsertsDimensionAtRequestedPosition)
{
    const lighter::Tensor tensor({2, 3});

    const lighter::Tensor leading_axis = tensor[lighter::NewAxis{}, 1];
    EXPECT_EQ(leading_axis.shape(), (std::vector<std::size_t>{1, 3}));
    EXPECT_EQ(leading_axis.strides(), (std::vector<std::ptrdiff_t>{6, 1}));
    EXPECT_EQ(leading_axis.storage_offset(), 3);

    const lighter::Tensor middle_axis = tensor[1, lighter::NewAxis{}];
    EXPECT_EQ(middle_axis.shape(), (std::vector<std::size_t>{1, 3}));
    EXPECT_EQ(middle_axis.strides(), (std::vector<std::ptrdiff_t>{3, 1}));
    EXPECT_EQ(middle_axis.storage_offset(), 3);

    const lighter::Tensor trailing_axis = tensor[1, 2, lighter::NewAxis{}];
    EXPECT_EQ(trailing_axis.shape(), (std::vector<std::size_t>{1}));
    EXPECT_EQ(trailing_axis.strides(), (std::vector<std::ptrdiff_t>{1}));
    EXPECT_EQ(trailing_axis.storage_offset(), 5);
}

TEST(TensorTest, SqueezeWithoutDimensionRemovesAllSingletonDimensions)
{
    const lighter::Tensor tensor({1, 2, 1, 3});

    const lighter::Tensor view = lighter::squeeze(tensor);

    EXPECT_EQ(view.shape(), (std::vector<std::size_t>{2, 3}));
    EXPECT_EQ(view.strides(), (std::vector<std::ptrdiff_t>{3, 1}));
    EXPECT_EQ(view.size(), tensor.size());
    EXPECT_EQ(view.data(), tensor.data());
}

TEST(TensorTest, UnsqueezeInsertsDimensionAndStride)
{
    const lighter::Tensor tensor({2, 3});

    const lighter::Tensor leading = lighter::unsqueeze(tensor, 0);
    EXPECT_EQ(leading.shape(), (std::vector<std::size_t>{1, 2, 3}));
    EXPECT_EQ(leading.strides(), (std::vector<std::ptrdiff_t>{6, 3, 1}));

    const lighter::Tensor middle = lighter::unsqueeze(tensor, 1);
    EXPECT_EQ(middle.shape(), (std::vector<std::size_t>{2, 1, 3}));
    EXPECT_EQ(middle.strides(), (std::vector<std::ptrdiff_t>{3, 3, 1}));

    const lighter::Tensor trailing = lighter::unsqueeze(tensor, 2);
    EXPECT_EQ(trailing.shape(), (std::vector<std::size_t>{2, 3, 1}));
    EXPECT_EQ(trailing.strides(), (std::vector<std::ptrdiff_t>{3, 1, 1}));

    const lighter::Tensor negative_trailing = lighter::unsqueeze(tensor, -1);
    EXPECT_EQ(negative_trailing.shape(), trailing.shape());
    EXPECT_EQ(negative_trailing.strides(), trailing.strides());

    const lighter::Tensor negative_leading = lighter::unsqueeze(tensor, -3);
    EXPECT_EQ(negative_leading.shape(), leading.shape());
    EXPECT_EQ(negative_leading.strides(), leading.strides());

    EXPECT_EQ(trailing.data(), tensor.data());
}

TEST(TensorTest, UnsqueezeRejectsDimensionsOutsideValidRange)
{
    const lighter::Tensor tensor({2, 3});

    EXPECT_THROW(lighter::unsqueeze(tensor, -4), std::invalid_argument);
    EXPECT_THROW(lighter::unsqueeze(tensor, 3), std::invalid_argument);
}

TEST(TensorTest, SliceUsesClampedBoundsAndStep)
{
    const lighter::Tensor tensor({4, 5});

    const lighter::Tensor view = tensor[lighter::Slice{1, 100, 2}];

    EXPECT_EQ(view.shape(), (std::vector<std::size_t>{2, 5}));
    EXPECT_EQ(view.strides(), (std::vector<std::ptrdiff_t>{10, 1}));
    EXPECT_EQ(view.storage_offset(), 5);
    EXPECT_EQ(view.size(), 10);
}

TEST(TensorTest, SliceSupportsNegativeStep)
{
    const lighter::Tensor tensor({4});

    const lighter::Tensor view =
        tensor[lighter::Slice{std::nullopt, std::nullopt, -1}];

    EXPECT_EQ(view.shape(), (std::vector<std::size_t>{4}));
    EXPECT_EQ(view.strides(), (std::vector<std::ptrdiff_t>{-1}));
    EXPECT_EQ(view.storage_offset(), 3);
}

TEST(TensorTest, SliceNormalizesNegativeBoundsAndRoundsUpLength)
{
    const lighter::Tensor tensor({6});

    const lighter::Tensor view = tensor[lighter::Slice{-5, -1, 2}];

    EXPECT_EQ(view.shape(), (std::vector<std::size_t>{2}));
    EXPECT_EQ(view.strides(), (std::vector<std::ptrdiff_t>{2}));
    EXPECT_EQ(view.storage_offset(), 1);
}

TEST(TensorTest, SliceRejectsZeroStep)
{
    const lighter::Tensor tensor({4});

    EXPECT_THROW((tensor[lighter::Slice{0, 4, 0}]), std::invalid_argument);
}

TEST(TensorTest, SliceCanProduceEmptyView)
{
    const lighter::Tensor tensor({4});

    const lighter::Tensor view = tensor[lighter::Slice{3, 1}];

    EXPECT_EQ(view.shape(), (std::vector<std::size_t>{0}));
    EXPECT_EQ(view.strides(), (std::vector<std::ptrdiff_t>{1}));
    EXPECT_EQ(view.size(), 0);
}

TEST(TensorTest, CopiesZeroSizedTensor)
{
    const lighter::Tensor tensor({2, 0, 3});

    const lighter::Tensor copied = tensor.copy();

    EXPECT_EQ(copied.shape(), tensor.shape());
    EXPECT_EQ(copied.size(), 0);
    EXPECT_EQ(copied.bytes(), 0);
}

TEST(TensorTest, RejectsElementCountOverflow)
{
    const auto max = std::numeric_limits<std::size_t>::max();
    EXPECT_THROW(lighter::Tensor({max, 2}, lighter::DType::UINT8),
                 std::overflow_error);
}

TEST(TensorTest, RejectsByteCountOverflow)
{
    const auto max = std::numeric_limits<std::size_t>::max();
    const std::size_t count = max / sizeof(double) + 1;
    EXPECT_THROW(lighter::Tensor({count}, lighter::DType::FLOAT64),
                 std::overflow_error);
}

#ifdef LIGHTER_ENABLE_CUDA
TEST(TensorTest, RejectsCUDAWhenNoDeviceIsAvailable)
{
    if (lighter::cuda::is_available())
        GTEST_SKIP() << "A CUDA device is available";

    EXPECT_THROW(
        lighter::Tensor({1}, lighter::DType::FLOAT32, lighter::Device::CUDA),
        std::runtime_error);
}

TEST(TensorTest, FlattenCUDAContiguousTensorReturnsSharedView)
{
    if (!lighter::cuda::is_available())
        GTEST_SKIP() << "No CUDA device available";

    lighter::Tensor tensor({2, 3}, lighter::DType::FLOAT32,
                           lighter::Device::CUDA);
    const lighter::Tensor flattened = lighter::flatten(tensor);

    EXPECT_EQ(flattened.shape(), (std::vector<std::size_t>{6}));
    EXPECT_EQ(flattened.strides(), (std::vector<std::ptrdiff_t>{1}));
    EXPECT_EQ(flattened.device(), lighter::Device::CUDA);
    EXPECT_EQ(flattened.data(), tensor.data());
}

TEST(TensorTest, FlattenGappedCUDAViewCopiesLogicalElements)
{
    require_cuda_device();
    expect_flattened_view_copy(lighter::Device::CUDA, {0, 1, 2, 3, 4, 5, 6, 7},
                               {2, 3}, {4, 1}, 1, {1, 2, 3, 5, 6, 7});
}

TEST(TensorTest, FlattenTransposedCUDAViewCopiesLogicalElements)
{
    require_cuda_device();
    expect_flattened_view_copy(lighter::Device::CUDA, {0, 1, 2, 3, 4, 5},
                               {2, 3}, {1, 2}, 0, {0, 2, 4, 1, 3, 5});
}
#else
TEST(TensorTest, RejectsCUDAWhenSupportIsNotCompiled)
{
    EXPECT_THROW(
        lighter::Tensor({1}, lighter::DType::FLOAT32, lighter::Device::CUDA),
        std::runtime_error);
}
#endif

TEST(TensorTest, ReshapeContiguousAndInferredDimensionsReturnView)
{
    const lighter::Tensor tensor(
        std::vector<float>{0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f}, {2, 3});

    const lighter::Tensor reshaped = lighter::reshape(tensor, {3, 2});
    EXPECT_EQ(reshaped.shape(), (std::vector<std::size_t>{3, 2}));
    EXPECT_EQ(reshaped.strides(), (std::vector<std::ptrdiff_t>{2, 1}));
    EXPECT_EQ(reshaped.data(), tensor.data());

    const lighter::Tensor inferred = lighter::reshape(tensor, {-1, 2});
    EXPECT_EQ(inferred.shape(), (std::vector<std::size_t>{3, 2}));
    EXPECT_EQ(inferred.data(), tensor.data());

    const lighter::Tensor flat = lighter::reshape(tensor, {-1});
    EXPECT_EQ(flat.shape(), (std::vector<std::size_t>{6}));
    EXPECT_EQ(flat.data(), tensor.data());

    const lighter::Tensor single(std::vector<float>{42.0f}, {1, 1});
    const lighter::Tensor scalar = lighter::reshape(single, {});
    EXPECT_EQ(scalar.ndim(), 0);
    EXPECT_EQ(scalar.size(), 1);
    EXPECT_EQ(scalar.data(), single.data());
}

TEST(TensorTest, ReshapeNonContiguousViewAndCopyFallback)
{
    const lighter::Tensor backing(
        std::vector<float>{0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f},
        {8});
    const lighter::Tensor gapped =
        lighter::TensorTestAccess::make_view(backing, {2, 3}, {4, 1}, 1);

    // Compatible with non-contiguous strides: returns view
    const lighter::Tensor view_compatible = lighter::reshape(gapped, {2, 1, 3});
    EXPECT_EQ(view_compatible.shape(), (std::vector<std::size_t>{2, 1, 3}));
    EXPECT_EQ(view_compatible.strides(),
              (std::vector<std::ptrdiff_t>{4, 3, 1}));
    EXPECT_EQ(view_compatible.data(), gapped.data());

    // Incompatible with non-contiguous strides: copies elements logically
    const lighter::Tensor copied = lighter::reshape(gapped, {3, 2});
    EXPECT_EQ(copied.shape(), (std::vector<std::size_t>{3, 2}));
    EXPECT_TRUE(copied.is_contiguous());
    EXPECT_NE(copied.data(), gapped.data());
    const std::vector<float> expected{1.0f, 2.0f, 3.0f, 5.0f, 6.0f, 7.0f};
    for (std::size_t i = 0; i < expected.size(); ++i)
        EXPECT_FLOAT_EQ(static_cast<const float*>(copied.data())[i],
                        expected[i]);
}

TEST(TensorTest, ReshapeEmptyAndInvalidShapes)
{
    const lighter::Tensor empty(std::vector<float>{}, {0, 3});
    const lighter::Tensor empty_reshaped = lighter::reshape(empty, {2, 0, 3});
    EXPECT_EQ(empty_reshaped.shape(), (std::vector<std::size_t>{2, 0, 3}));
    EXPECT_EQ(empty_reshaped.size(), 0);

    const lighter::Tensor tensor(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f},
                                 {2, 2});
    EXPECT_THROW(lighter::reshape(tensor, {-1, -1}), std::invalid_argument);
    EXPECT_THROW(lighter::reshape(tensor, {2, -2}), std::invalid_argument);
    EXPECT_THROW(lighter::reshape(tensor, {3, 2}), std::invalid_argument);
    EXPECT_THROW(lighter::reshape(tensor, {-1, 3}), std::invalid_argument);
    EXPECT_THROW(lighter::reshape(empty, {0, -1}), std::invalid_argument);
}
