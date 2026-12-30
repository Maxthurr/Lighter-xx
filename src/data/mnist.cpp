#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/data/mnist.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace lighter::data
{
    namespace
    {
        constexpr std::uint32_t idx_images_magic = 2051u;
        constexpr std::uint32_t idx_labels_magic = 2049u;
        constexpr std::size_t num_classes = 10;

        std::uint32_t read_be_u32(std::ifstream& file, const std::string& path)
        {
            std::uint32_t value = 0;
            if (!file.read(reinterpret_cast<char*>(&value), sizeof(value)))
                throw std::runtime_error(std::format(
                    "MNISTDataset: failed to read IDX header from '{}'", path));

            if constexpr (std::endian::native == std::endian::little)
                value = std::byteswap(value);
            return value;
        }

        std::ifstream open_idx_file(const std::filesystem::path& path,
                                    std::uint32_t expected_magic,
                                    const char* kind)
        {
            std::ifstream file(path, std::ios::binary);
            if (!file)
                throw std::runtime_error(std::format(
                    "MNISTDataset: failed to open MNIST {} file '{}'", kind,
                    path.string()));

            const std::uint32_t magic = read_be_u32(file, path.string());
            if (magic != expected_magic)
                throw std::runtime_error(std::format(
                    "MNISTDataset: invalid MNIST {} magic number {} in '{}' "
                    "(expected {})",
                    kind, magic, path.string(), expected_magic));

            return file;
        }

        std::vector<std::uint8_t> read_bytes(std::ifstream& file,
                                             std::size_t count,
                                             const std::filesystem::path& path,
                                             const char* kind)
        {
            std::vector<std::uint8_t> buffer(count);
            if (count > 0 && !file.read(reinterpret_cast<char*>(buffer.data()),
                                        static_cast<std::streamsize>(count)))
                throw std::runtime_error(std::format(
                    "MNISTDataset: unexpected EOF reading MNIST {} from '{}'",
                    kind, path.string()));
            return buffer;
        }
    } // namespace

    MNISTDataset::MNISTDataset(const std::string& root, bool train)
    {
        // Resolve split file paths
        const std::filesystem::path dir(root);
        const std::filesystem::path images_path =
            dir /
            (train ? "train-images-idx3-ubyte" : "t10k-images-idx3-ubyte");
        const std::filesystem::path labels_path =
            dir /
            (train ? "train-labels-idx1-ubyte" : "t10k-labels-idx1-ubyte");

        // Open files and read IDX header metadata
        std::ifstream images_file =
            open_idx_file(images_path, idx_images_magic, "images");
        const std::uint32_t img_count =
            read_be_u32(images_file, images_path.string());
        rows_ = read_be_u32(images_file, images_path.string());
        cols_ = read_be_u32(images_file, images_path.string());

        std::ifstream labels_file =
            open_idx_file(labels_path, idx_labels_magic, "labels");
        const std::uint32_t lbl_count =
            read_be_u32(labels_file, labels_path.string());

        // Validate that image and label files agree
        if (img_count != lbl_count)
            throw std::runtime_error(
                std::format("MNISTDataset: image count ({}) does not match "
                            "label count ({})",
                            img_count, lbl_count));

        // Preload raw bytes into memory
        count_ = img_count;
        images_ = read_bytes(images_file, count_ * rows_ * cols_, images_path,
                             "images");
        labels_ = read_bytes(labels_file, count_, labels_path, "labels");
    }

    std::size_t MNISTDataset::size() const
    {
        return count_;
    }

    Sample MNISTDataset::get(std::size_t index) const
    {
        if (index >= count_)
            throw std::out_of_range(
                std::format("MNISTDataset::get: index {} out of range (size "
                            "{})",
                            index, count_));

        const std::size_t num_pixels = rows_ * cols_;
        const std::size_t offset = index * num_pixels;

        std::vector<float> pixels(num_pixels);
        constexpr float inv_255 = 1.0f / 255.0f;
        for (std::size_t i = 0; i < num_pixels; ++i)
            pixels[i] = static_cast<float>(images_[offset + i]) * inv_255;

        const std::uint8_t label = labels_[index];
        if (label >= num_classes)
            throw std::runtime_error(std::format(
                "MNISTDataset::get: invalid MNIST label {} at index {} "
                "(expected 0..9)",
                label, index));

        return {
            Tensor(std::move(pixels), {num_pixels}, Device::CPU),
            Tensor(std::vector<std::int64_t>{static_cast<std::int64_t>(label)},
                   {}, Device::CPU)};
    }
} // namespace lighter::data
