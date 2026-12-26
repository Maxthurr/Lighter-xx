#pragma once

#include <concepts>
#include <lighter/core/device.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/nn/ordered_dict.hpp>
#include <memory>
#include <string>

namespace lighter::nn
{
    class Module
    {
    public:
        virtual ~Module() = default;

        std::vector<std::shared_ptr<Tensor>>
        parameters(bool recurse = true) const;
        OrderedDict<std::shared_ptr<Tensor>>
        named_parameters(bool recurse = true) const;

        Module& to(Device device);

        void zero_grad();

        void train(bool mode = true);
        void eval();
        bool is_training() const;

    protected:
        Tensor& register_parameter(std::string name, Tensor tensor);
        template <typename T>
        std::shared_ptr<Module> register_module(std::string name, T module)
            requires(std::derived_from<T, Module>);

    private:
        bool traning_ = true;
        OrderedDict<std::shared_ptr<Tensor>> state_dict_;
        OrderedDict<std::shared_ptr<Module>> modules_;
    };
} // namespace lighter::nn
