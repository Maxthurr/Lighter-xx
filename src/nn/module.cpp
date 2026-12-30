#include "autograd/autograd_tensor_access.hpp"

#include <format>
#include <lighter/autograd/no_grad.hpp>
#include <lighter/core/device.hpp>
#include <lighter/core/tensor.hpp>
#include <lighter/nn/module.hpp>
#include <lighter/nn/ordered_dict.hpp>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace lighter::nn
{
    std::vector<std::shared_ptr<Tensor>> Module::parameters(bool recurse) const
    {
        std::vector<std::shared_ptr<Tensor>> params;
        params.reserve(state_dict_.size());

        for (const auto& item : state_dict_)
            params.push_back(item.value);

        if (recurse)
        {
            for (const auto& child : modules_)
            {
                auto sub_params = child.value->parameters(true);
                params.insert(params.end(), sub_params.begin(),
                              sub_params.end());
            }
        }

        return params;
    }

    OrderedDict<std::shared_ptr<Tensor>>
    Module::named_parameters(bool recurse) const
    {
        OrderedDict<std::shared_ptr<Tensor>> params;

        for (const auto& item : state_dict_)
            params.insert(item.key, item.value);

        if (recurse)
        {
            for (const auto& child : modules_)
            {
                const auto sub_params = child.value->named_parameters(true);
                for (const auto& sub_item : sub_params)
                    params.insert(child.key + "." + sub_item.key,
                                  sub_item.value);
            }
        }

        return params;
    }

    OrderedDict<std::shared_ptr<Tensor>> Module::state_dict() const
    {
        return named_parameters(true);
    }

    Module& Module::to(Device device)
    {
        NoGrad guard;

        for (const auto& item : state_dict_)
        {
            if (item.value->device() == device)
                continue;

            const bool requires_grad = item.value->requires_grad();
            *item.value = item.value->to(device);
            if (requires_grad)
                item.value->requires_grad_(true);
        }

        for (const auto& child : modules_)
            child.value->to(device);

        return *this;
    }

    void Module::zero_grad()
    {
        for (const auto& item : state_dict_)
            autograd::detail::AutogradTensorAccess::clear_grad(*item.value);

        for (const auto& child : modules_)
            child.value->zero_grad();
    }

    std::shared_ptr<Tensor> Module::register_parameter(std::string name,
                                                       Tensor tensor)
    {
        auto ptr = std::make_shared<Tensor>(std::move(tensor));
        if (!state_dict_.insert(name, ptr))
            throw std::invalid_argument(std::format(
                "Module::register_parameter: a parameter with key '{}' already "
                "exists in this module",
                name));

        return ptr;
    }

} // namespace lighter::nn
