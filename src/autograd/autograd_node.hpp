#pragma once

#include "autograd/autograd_edge.hpp"
#include "autograd/version_counter.hpp"

#include <lighter/core/tensor.hpp>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace lighter::autograd::detail
{
    using Gradients = std::vector<std::optional<Tensor>>;

    struct SavedTensorVersion
    {
        std::shared_ptr<VersionCounter> version_counter;
        std::size_t expected_version;
    };

    class AutogradNode
    {
    public:
        virtual ~AutogradNode() = default;

        virtual Gradients backward(const Gradients& grad_output) = 0;

        void save_tensor_version(SavedTensorVersion version)
        {
            if (!version.version_counter)
                throw std::invalid_argument(
                    "Cannot save a null tensor version counter");

            saved_tensor_versions_.push_back(std::move(version));
        }

        void validate_saved_tensor_versions() const
        {
            for (const auto& saved_version : saved_tensor_versions_)
            {
                if (saved_version.version_counter->count() !=
                    saved_version.expected_version)
                    throw std::runtime_error(
                        "A tensor needed for gradient computation was "
                        "modified in place");
            }
        }

        [[nodiscard]] const std::vector<Edge>& edges() const noexcept
        {
            return edges_;
        }

        void add_edge(struct Edge edge) { edges_.push_back(edge); }

    private:
        std::vector<Edge> edges_;
        std::vector<SavedTensorVersion> saved_tensor_versions_;
    };
} // namespace lighter::autograd::detail
