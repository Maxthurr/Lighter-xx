#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <lighter/data/mnist.hpp>
#include <stdexcept>
#include <vector>

namespace
{
    void write_be_u32(std::ofstream& out, std::uint32_t value)
    {
        if constexpr (std::endian::native == std::endian::little)
            value = std::byteswap(value);
        out.write(reinterpret_cast<const char*>(&value), sizeof(value));
    }

    struct TempDir
    {
        std::filesystem::path path;

        explicit TempDir(const char* name)
            : path(std::filesystem::temp_directory_path() / name)
        {
            std::filesystem::remove_all(path);
            std::filesystem::create_directories(path);
        }

        ~TempDir() { std::filesystem::remove_all(path); }
    };

    void write_fake_mnist(const std::filesystem::path& dir, bool train,
                          std::uint32_t img_magic = 2051u,
                          std::uint32_t lbl_magic = 2049u)
    {
        std::ofstream images(dir / (train ? "train-images-idx3-ubyte" :
                                            "t10k-images-idx3-ubyte"),
                             std::ios::binary);
        write_be_u32(images, img_magic);
        write_be_u32(images, 2u); // count
        write_be_u32(images, 2u); // rows
        write_be_u32(images, 2u); // cols
        const std::uint8_t pixel_bytes[] = {0, 255, 128, 64, 10, 20, 30, 40};
        images.write(reinterpret_cast<const char*>(pixel_bytes),
                     sizeof(pixel_bytes));

        std::ofstream labels(dir / (train ? "train-labels-idx1-ubyte" :
                                            "t10k-labels-idx1-ubyte"),
                             std::ios::binary);
        write_be_u32(labels, lbl_magic);
        write_be_u32(labels, 2u);
        const std::uint8_t label_bytes[] = {3, 7};
        labels.write(reinterpret_cast<const char*>(label_bytes),
                     sizeof(label_bytes));
    }

    std::vector<float> to_vec(const lighter::Tensor& t)
    {
        const auto* ptr = static_cast<const float*>(t.data());
        return std::vector<float>(ptr, ptr + t.size());
    }
} // namespace

TEST(MNISTDatasetTest, LoadsNormalizesAndOneHotEncodes)
{
    TempDir tmp("lighter_mnist_test_valid");
    write_fake_mnist(tmp.path, true);

    lighter::data::MNISTDataset ds(tmp.path.string(), true);
    EXPECT_EQ(ds.size(), 2u);
    EXPECT_EQ(ds.rows(), 2u);
    EXPECT_EQ(ds.cols(), 2u);

    const auto s0 = ds.get(0);
    EXPECT_EQ(s0.input.shape(), (std::vector<std::size_t>{4}));
    EXPECT_EQ(s0.target.shape(), (std::vector<std::size_t>{}));
    EXPECT_EQ(s0.target.dtype(), lighter::DType::INT64);

    const auto p0 = to_vec(s0.input);
    EXPECT_FLOAT_EQ(p0[0], 0.0f);
    EXPECT_FLOAT_EQ(p0[1], 1.0f);
    EXPECT_NEAR(p0[2], 128.0f / 255.0f, 1e-6f);
    EXPECT_NEAR(p0[3], 64.0f / 255.0f, 1e-6f);

    EXPECT_EQ(s0.target.item<std::int64_t>(), 3);

    const auto s1 = ds.get(1);
    EXPECT_EQ(s1.target.shape(), (std::vector<std::size_t>{}));
    EXPECT_EQ(s1.target.dtype(), lighter::DType::INT64);
    EXPECT_EQ(s1.target.item<std::int64_t>(), 7);

    EXPECT_THROW(static_cast<void>(ds.get(2)), std::out_of_range);
}

TEST(MNISTDatasetTest, RejectsMissingOrCorruptFiles)
{
    TempDir missing("lighter_mnist_test_missing");
    EXPECT_THROW(lighter::data::MNISTDataset(missing.path.string(), true),
                 std::runtime_error);

    TempDir bad_magic("lighter_mnist_test_bad_magic");
    write_fake_mnist(bad_magic.path, false, 9999u, 2049u);
    EXPECT_THROW(lighter::data::MNISTDataset(bad_magic.path.string(), false),
                 std::runtime_error);
}
