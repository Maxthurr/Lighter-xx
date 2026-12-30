/**
 * @file saved_variable.hpp
 * @brief Cycle-free saved tensor snapshot for reverse-mode autograd nodes.
 */

#pragma once

#include "autograd/autograd_node.hpp"
#include "autograd/autograd_tensor_access.hpp"

#include <lighter/core/tensor.hpp>
#include <stdexcept>

namespace lighter::autograd::detail
{
    /**
     * @brief Stores a detached shallow copy of a tensor alongside the version
     *        snapshot observed when it was saved.
     *
     * Because the stored tensor has a fresh, empty `AutogradState`, saving a
     * forward operation's output inside its own backward node does not create
     * a strong `shared_ptr` cycle through `grad_fn`. Storage and the version
     * counter remain shared (zero-copy), so in-place mutations are detected on
     * @ref unpack().
     */
    class SavedVariable
    {
    public:
        /**
         * @brief Saves a detached shallow copy of @p tensor and records its
         *        current @ref SavedTensorVersion.
         * @param tensor Tensor to save for use during `backward()`.
         */
        explicit SavedVariable(const Tensor& tensor)
            : data_(AutogradTensorAccess::detach_shallow(tensor))
            , saved_version_(AutogradTensorAccess::capture_version(tensor))
        {}

        /**
         * @brief Validates the saved version counter and returns the detached
         *        tensor.
         * @throws std::logic_error If no tensor was saved.
         * @throws std::runtime_error If the saved tensor was modified in place
         *                            since construction.
         */
        [[nodiscard]] Tensor unpack() const
        {
            if (saved_version_.version_counter->count() !=
                saved_version_.expected_version)
                throw std::runtime_error(
                    "SavedVariable::unpack: a tensor needed for gradient "
                    "computation was modified in place");

            return data_;
        }

    private:
        Tensor data_;
        SavedTensorVersion saved_version_;
    };
} // namespace lighter::autograd::detail
