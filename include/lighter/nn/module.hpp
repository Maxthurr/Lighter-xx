/**
 * @file module.hpp
 * @brief Base class for neural network modules in `lighter::nn`.
 */

#pragma once

#include <concepts>
#include <format>
#include <lighter/core/device.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/nn/ordered_dict.hpp>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace lighter::nn
{
    /**
     * @brief Base class for neural network layers and models.
     *
     * Tracks registered parameters and child modules in insertion order, and
     * provides recursive helpers for parameter collection, device migration,
     * gradient clearing, and train/eval mode switching.
     *
     * Subclasses define their own `forward(...)` method with whatever signature
     * fits the layer; @ref operator()() automatically forwards to it using
     * C++23 deducing `this`.
     */
    class Module
    {
    public:
        Module() = default;

        Module(const Module&) = delete;
        Module& operator=(const Module&) = delete;

        Module(Module&&) = default;
        Module& operator=(Module&&) = default;

        virtual ~Module() = default;

        /**
         * @brief Returns registered parameter handles in insertion order.
         * @param recurse If `true`, includes parameters from all nested child
         *                modules.
         * @return Vector of shared handles to the collected parameters.
         */
        std::vector<std::shared_ptr<Tensor>>
        parameters(bool recurse = true) const;

        /**
         * @brief Returns registered parameters keyed by name in insertion
         *        order.
         * @param recurse If `true`, includes parameters from nested child
         *                modules using dotted paths (e.g. `"fc1.weight"`).
         * @return Insertion-ordered map from parameter name to shared handle.
         */
        OrderedDict<std::shared_ptr<Tensor>>
        named_parameters(bool recurse = true) const;

        /**
         * @brief Returns a map of all named tensors in this module tree.
         * @return Insertion-ordered map from dotted tensor name to shared
         *         handle.
         *
         * Currently equivalent to `named_parameters(true)` (until non-trainable
         * buffers are added).
         */
        OrderedDict<std::shared_ptr<Tensor>> state_dict() const;

        /**
         * @brief Moves all registered parameters and child modules to @p device
         *        in place.
         * @param device Target storage device.
         * @return Reference to this module.
         *
         * Parameter transfers run under @ref NoGrad and preserve each
         * parameter's `requires_grad` flag as a leaf tensor. Existing `.grad()`
         * tensors on moved parameters are dropped. Parameters already on
         * @p device are skipped.
         */
        Module& to(Device device);

        /**
         * @brief Clears gradients on all registered parameters and child
         *        modules recursively.
         *
         * Resets each parameter's optional gradient tensor (equivalent to
         * PyTorch's `set_to_none=True`).
         */
        void zero_grad();

        /**
         * @brief Sets training mode for this module and all child modules.
         * @param mode `true` for training mode, `false` for evaluation mode.
         */
        void train(bool mode = true)
        {
            training_ = mode;
            for (const auto& child : modules_)
                child.value->train(mode);
        }

        /**
         * @brief Switches this module and all child modules to evaluation mode.
         *
         * Equivalent to calling `train(false)`.
         */
        void eval() { train(false); }

        /**
         * @brief Reports whether this module is currently in training mode.
         * @return `true` if in training mode, `false` if in evaluation mode.
         */
        [[nodiscard]] bool is_training() const noexcept { return training_; }

        /**
         * @brief Invokes the concrete subclass's `forward(...)` method.
         *
         * Requires the static type of @p self to be a subclass defining a
         * matching `forward(...)` overload.
         */
        template <typename Self, typename... Args>
        decltype(auto) operator()(this Self&& self, Args&&... args)
        {
            return std::forward<Self>(self).forward(
                std::forward<Args>(args)...);
        }

    protected:
        /**
         * @brief Registers a trainable parameter on this module.
         * @param name Unique parameter name within this module.
         * @param tensor Tensor to store behind a shared handle.
         * @return Shared handle to the registered parameter.
         * @throws std::invalid_argument If a parameter with @p name already
         *         exists in this module.
         */
        std::shared_ptr<Tensor> register_parameter(std::string name,
                                                   Tensor tensor);

        /**
         * @brief Registers a child module on this module.
         * @tparam T Concrete subclass of @ref Module.
         * @param name Unique child module name within this module.
         * @param module Non-null shared pointer to the child module.
         * @return The registered @p module handle.
         * @throws std::invalid_argument If @p module is null or a module with
         *         @p name already exists in this module.
         */
        template <typename T>
        std::shared_ptr<T> register_module(std::string name,
                                           std::shared_ptr<T> module)
            requires(std::derived_from<T, Module>)
        {
            if (!module)
                throw std::invalid_argument(std::format(
                    "Module::register_module: cannot register null module with "
                    "name '{}'",
                    name));

            if (!modules_.insert(name, module))
                throw std::invalid_argument(std::format(
                    "Module::register_module: a module with name '{}' already "
                    "exists in this module",
                    name));

            return module;
        }

    private:
        bool training_ = true;
        OrderedDict<std::shared_ptr<Tensor>> state_dict_;
        OrderedDict<std::shared_ptr<Module>> modules_;
    };
} // namespace lighter::nn
