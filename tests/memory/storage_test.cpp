#include <lighter/core/device.hpp>
#include <lighter/memory/storage.hpp>

#include <gtest/gtest.h>

TEST(StorageTest, ConstructsAllocatedCPUStorage)
{
    lighter::memory::Storage storage(64);

    EXPECT_EQ(storage.size(), 64);
    EXPECT_EQ(storage.device(), lighter::Device::CPU);
    EXPECT_NE(storage.data(), nullptr);
    EXPECT_FALSE(storage.empty());
    EXPECT_EQ(storage.use_count(), 1);
}

TEST(StorageTest, ConstructsZeroSizedStorage)
{
    lighter::memory::Storage storage(0);

    EXPECT_EQ(storage.size(), 0);
    EXPECT_EQ(storage.data(), nullptr);
    EXPECT_TRUE(storage.empty());
}

TEST(StorageTest, CopySharesBackingStorage)
{
    lighter::memory::Storage original(16);
    lighter::memory::Storage copy(original);

    EXPECT_EQ(copy.data(), original.data());
    EXPECT_EQ(copy.size(), original.size());
    EXPECT_EQ(copy.device(), original.device());
    EXPECT_EQ(original.use_count(), 2);
    EXPECT_EQ(copy.use_count(), 2);
}

TEST(StorageTest, CopyAssignmentSharesBackingStorage)
{
    lighter::memory::Storage original(16);
    lighter::memory::Storage copy(32);

    copy = original;

    EXPECT_EQ(copy.data(), original.data());
    EXPECT_EQ(copy.size(), original.size());
    EXPECT_EQ(copy.device(), original.device());
    EXPECT_EQ(original.use_count(), 2);
}

TEST(StorageTest, MoveTransfersBackingStorage)
{
    lighter::memory::Storage original(16);
    void* original_data = original.data();

    lighter::memory::Storage moved(std::move(original));

    EXPECT_EQ(moved.data(), original_data);
    EXPECT_EQ(moved.size(), 16);
    EXPECT_EQ(original.data(), nullptr);
    EXPECT_EQ(original.size(), 16);
}

TEST(StorageTest, MoveAssignmentTransfersBackingStorage)
{
    lighter::memory::Storage original(16);
    lighter::memory::Storage moved(32);
    void* original_data = original.data();

    moved = std::move(original);

    EXPECT_EQ(moved.data(), original_data);
    EXPECT_EQ(moved.size(), 16);
    EXPECT_EQ(original.data(), nullptr);
}

TEST(StorageTest, SwapExchangesAllState)
{
    lighter::memory::Storage first(8);
    lighter::memory::Storage second(32);
    void* first_data = first.data();
    void* second_data = second.data();

    first.swap(second);

    EXPECT_EQ(first.size(), 32);
    EXPECT_EQ(first.data(), second_data);
    EXPECT_EQ(second.size(), 8);
    EXPECT_EQ(second.data(), first_data);
}

TEST(StorageTest, ResetReleasesStorageAndRestoresDefaultState)
{
    lighter::memory::Storage storage(24);
    storage.reset();

    EXPECT_EQ(storage.size(), 0);
    EXPECT_EQ(storage.device(), lighter::Device::CPU);
    EXPECT_EQ(storage.data(), nullptr);
    EXPECT_TRUE(storage.empty());
    EXPECT_EQ(storage.use_count(), 0);
}

TEST(StorageTest, ConstDataReturnsBackingStorage)
{
    const lighter::memory::Storage storage(4);
    EXPECT_NE(storage.data(), nullptr);
}
