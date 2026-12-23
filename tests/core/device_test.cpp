#include <gtest/gtest.h>
#include <lighter/core/device.hpp>

TEST(DeviceTest, NamesAllSupportedDevices)
{
    EXPECT_EQ(lighter::device::name(lighter::Device::CPU), "cpu");
    EXPECT_EQ(lighter::device::name(lighter::Device::CUDA), "cuda");
}

TEST(DeviceTest, InvalidDeviceThrows)
{
    EXPECT_THROW((void)lighter::device::name(static_cast<lighter::Device>(-1)),
                 std::invalid_argument);
}
