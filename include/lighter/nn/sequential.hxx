#pragma once

#include <lighter/nn/sequential.hpp>
#include <string>
#include <utility>

namespace lighter::nn
{
    template <typename M> struct Sequential::Holder final : HolderBase
    {
        explicit Holder(std::shared_ptr<M> mod)
            : module(std::move(mod))
        {}

        Tensor forward(const Tensor& input) const override
        {
            return module->forward(input);
        }

        std::shared_ptr<M> module;
    };

    template <typename... Args>
        requires((sizeof...(Args) > 0) &&
                 (UnaryModule<std::remove_cvref_t<Args>> && ...) &&
                 (std::move_constructible<std::remove_cvref_t<Args>> && ...))
    Sequential::Sequential(Args&&... args)
    {
        layers_.reserve(sizeof...(Args));
        (push_back(std::forward<Args>(args)), ...);
    }

    template <typename M>
        requires UnaryModule<std::remove_cvref_t<M>>
    Sequential& Sequential::push_back(M&& module)
    {
        using DecayM = std::remove_cvref_t<M>;
        return push_back(std::make_shared<DecayM>(std::forward<M>(module)));
    }

    template <typename M>
        requires UnaryModule<M>
    Sequential& Sequential::push_back(std::shared_ptr<M> module)
    {
        auto registered =
            register_module(std::to_string(layers_.size()), module);
        layers_.push_back(std::make_unique<Holder<M>>(std::move(registered)));
        return *this;
    }
} // namespace lighter::nn
