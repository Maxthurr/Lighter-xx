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
    class Module
    {
    public:
        Module() = default;
        Module(const Module&) = delete;
        Module& operator=(const Module&) = delete;
        Module(Module&&) = delete;
        Module& operator=(Module&&) = delete;
        virtual ~Module() = default;

        std::vector<std::shared_ptr<Tensor>>
        parameters(bool recurse = true) const;
        OrderedDict<std::shared_ptr<Tensor>>
        named_parameters(bool recurse = true) const;

        Module& to(Device device);

        void zero_grad();

        void train(bool mode = true)
        {
            training_ = mode;
            for (const auto& child : modules_)
                child.value->train(mode);
        }

        void eval() { train(false); }

        [[nodiscard]] bool is_training() const noexcept { return training_; }

        template <typename Self, typename... Args>
        decltype(auto) operator()(this Self&& self, Args&&... args)
        {
            return std::forward<Self>(self).forward(
                std::forward<Args>(args)...);
        }

    protected:
        std::shared_ptr<Tensor> register_parameter(std::string name,
                                                   Tensor tensor);
        template <typename T>
        std::shared_ptr<T> register_module(std::string name,
                                           std::shared_ptr<T> module)
            requires(std::derived_from<T, Module>)
        {
            if (!module)
                throw std::invalid_argument(std::format(
                    "Cannot register null module with name '{}'", name));

            if (!modules_.insert(name, module))
                throw std::invalid_argument(std::format(
                    "A module with name '{}' already exists in this module",
                    name));

            return module;
        }

    private:
        bool training_ = true;
        OrderedDict<std::shared_ptr<Tensor>> state_dict_;
        OrderedDict<std::shared_ptr<Module>> modules_;
    };
} // namespace lighter::nn
