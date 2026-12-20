#pragma once

namespace lighter::cuda
{
    /**
     * @brief Checks whether the CUDA runtime can see at least one device.
     *
     * Returns false if the runtime query fails or no CUDA device is available.
     */
    [[nodiscard]] bool is_available();
} // namespace lighter::cuda
