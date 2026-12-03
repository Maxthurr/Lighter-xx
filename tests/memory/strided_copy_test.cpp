#include "memory/data_transfer.hpp"
#include "memory/strided_copy.hpp"

#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/memory/storage.hpp>

#include <gtest/gtest.h>

#include <cstddef>
#include <exception>
#include <vector>

#ifdef LIGHTER_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

namespace
{
    struct StridedCopyCase
    {
        std::vector<float> source;
        std::vector<std::size_t> shape;
        std::vector<std::ptrdiff_t> strides;
        std::size_t src_offset;
        std::vector<float> expected;
    };

    void expect_strided_copy(lighter::Device device,
                             const StridedCopyCase& test_case)
    {
        std::vector<float> destination(test_case.expected.size(), -1.0f);

        if (device == lighter::Device::CPU)
        {
            lighter::memory::strided_copy(
                test_case.source.data(), destination.data(), test_case.shape,
                test_case.strides, test_case.src_offset,
                lighter::DType::FLOAT32, device);
        }
        else
        {
            lighter::memory::Storage device_source(
                test_case.source.size() * sizeof(float), device);
            lighter::memory::Storage device_destination(
                destination.size() * sizeof(float), device);

            lighter::memory::transfer_data(
                test_case.source.data(), lighter::Device::CPU,
                device_source.data(), device, test_case.source.size() *
                                                   sizeof(float));

            try
            {
                lighter::memory::strided_copy(
                    device_source.data(), device_destination.data(),
                    test_case.shape, test_case.strides, test_case.src_offset,
                    lighter::DType::FLOAT32, device);
            }
            catch (const std::exception& error)
            {
                ADD_FAILURE() << "strided_copy threw: " << error.what();
                return;
            }

            lighter::memory::transfer_data(
                device_destination.data(), device, destination.data(),
                lighter::Device::CPU, destination.size() * sizeof(float));
        }

        EXPECT_EQ(destination, test_case.expected);
    }

#ifdef LIGHTER_ENABLE_CUDA
    bool cuda_device_available()
    {
        int count = 0;
        const cudaError_t status = cudaGetDeviceCount(&count);
        if (status != cudaSuccess)
        {
            cudaGetLastError();
            return false;
        }
        return count > 0;
    }

    void require_cuda_device()
    {
        if (!cuda_device_available())
            GTEST_SKIP() << "No CUDA device available";
    }
#endif
} // namespace

TEST(CpuStridedCopyTest, CopiesOneContiguousChunkWithSourceOffset)
{
    const StridedCopyCase test_case{
        .source = {0, 1, 2, 3, 4, 5, 6, 7},
        .shape = {2, 3},
        .strides = {3, 1},
        .src_offset = 1,
        .expected = {1, 2, 3, 4, 5, 6},
    };

    expect_strided_copy(lighter::Device::CPU, test_case);
}

TEST(CpuStridedCopyTest, CopiesContiguousRowsAcrossGaps)
{
    const StridedCopyCase test_case{
        .source = {0, 1, 2, 3, 4, 5, 6, 7, 8},
        .shape = {2, 3},
        .strides = {5, 1},
        .src_offset = 1,
        .expected = {1, 2, 3, 6, 7, 8},
    };

    expect_strided_copy(lighter::Device::CPU, test_case);
}

TEST(CpuStridedCopyTest, CopiesElementsWithNonUnitInnerStride)
{
    const StridedCopyCase test_case{
        .source = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
        .shape = {2, 3},
        .strides = {6, 2},
        .src_offset = 1,
        .expected = {1, 3, 5, 7, 9, 11},
    };

    expect_strided_copy(lighter::Device::CPU, test_case);
}

TEST(CpuStridedCopyTest, IgnoresSingletonDimensionStride)
{
    const StridedCopyCase test_case{
        .source = {0, 1, 2, 3, 4, 5, 6, 7},
        .shape = {2, 1, 3},
        .strides = {5, 99, 1},
        .src_offset = 0,
        .expected = {0, 1, 2, 5, 6, 7},
    };

    expect_strided_copy(lighter::Device::CPU, test_case);
}

TEST(CpuStridedCopyTest, CopiesAcrossMultipleParallelRanges)
{
    constexpr std::size_t rows = 32769;
    StridedCopyCase test_case{
        .source = std::vector<float>(rows * 3),
        .shape = {rows, 2},
        .strides = {3, 2},
        .src_offset = 0,
        .expected = {},
    };

    for (std::size_t i = 0; i < test_case.source.size(); ++i)
        test_case.source[i] = static_cast<float>(i);

    test_case.expected.reserve(rows * 2);
    for (std::size_t row = 0; row < rows; ++row)
    {
        test_case.expected.push_back(static_cast<float>(row * 3));
        test_case.expected.push_back(static_cast<float>(row * 3 + 2));
    }

    expect_strided_copy(lighter::Device::CPU, test_case);
}

#ifdef LIGHTER_ENABLE_CUDA
TEST(CUDAStridedCopyTest, CopiesOneContiguousChunkWithSourceOffset)
{
    require_cuda_device();
    const StridedCopyCase test_case{
        .source = {0, 1, 2, 3, 4, 5, 6, 7},
        .shape = {2, 3},
        .strides = {3, 1},
        .src_offset = 1,
        .expected = {1, 2, 3, 4, 5, 6},
    };

    expect_strided_copy(lighter::Device::CUDA, test_case);
}

TEST(CUDAStridedCopyTest, CopiesContiguousRowsAcrossGaps)
{
    require_cuda_device();
    const StridedCopyCase test_case{
        .source = {0, 1, 2, 3, 4, 5, 6, 7, 8},
        .shape = {2, 3},
        .strides = {5, 1},
        .src_offset = 1,
        .expected = {1, 2, 3, 6, 7, 8},
    };

    expect_strided_copy(lighter::Device::CUDA, test_case);
}

TEST(CUDAStridedCopyTest, CopiesElementsWithNonUnitInnerStride)
{
    require_cuda_device();
    const StridedCopyCase test_case{
        .source = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
        .shape = {2, 3},
        .strides = {6, 2},
        .src_offset = 1,
        .expected = {1, 3, 5, 7, 9, 11},
    };

    expect_strided_copy(lighter::Device::CUDA, test_case);
}

TEST(CUDAStridedCopyTest, IgnoresSingletonDimensionStride)
{
    require_cuda_device();
    const StridedCopyCase test_case{
        .source = {0, 1, 2, 3, 4, 5, 6, 7},
        .shape = {2, 1, 3},
        .strides = {5, 99, 1},
        .src_offset = 0,
        .expected = {0, 1, 2, 5, 6, 7},
    };

    expect_strided_copy(lighter::Device::CUDA, test_case);
}
#endif
