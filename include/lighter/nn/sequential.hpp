/**
 * @file sequential.hpp
 * @brief Sequential container module for chaining single-tensor layers.
 */

#pragma once

#include <concepts>
#include <cstddef>
#include <lighter/core/tensor.hpp>
#include <lighter/nn/module.hpp>
#include <memory>
#include <type_traits>
#include <vector>

namespace lighter::nn
{
    /**
     * @brief Concept matching modules usable inside @ref Sequential.
     *
     * Requires @p T to derive from @ref Module and expose
     * `forward(const Tensor&) const` returning a @ref Tensor.
     */
    template <typename T>
    concept UnaryModule = std::derived_from<T, Module> &&
                          requires(const T& module, const Tensor& input) {
                              { module.forward(input) } -> std::same_as<Tensor>;
                          };

    /**
     * @brief Container module that passes an input tensor sequentially through
     *        each child module in insertion order.
     *
     * Example:
     * @code{.cpp}
     * nn::Sequential net{nn::Linear(784, 128), nn::ReLU(),
     *                    nn::Linear(128, 10)};
     * Tensor logits = net(images);
     * @endcode
     */
    class Sequential : public Module
    {
    public:
        /** @brief Constructs an empty `Sequential` container. */
        Sequential() = default;

        /**
         * @brief Constructs a `Sequential` container by moving the given layers
         *        into owned child modules.
         * @param args Concrete @ref UnaryModule instances to chain in order.
         */
        template <typename... Args>
            requires((sizeof...(Args) > 0) &&
                     (UnaryModule<std::remove_cvref_t<Args>> && ...) &&
                     (std::move_constructible<std::remove_cvref_t<Args>> &&
                      ...))
        explicit Sequential(Args&&... args);

        /**
         * @brief Appends a concrete module by moving it into a `shared_ptr`.
         * @tparam M Concrete @ref UnaryModule type.
         * @param module Module instance to append.
         * @return Reference to this container.
         */
        template <typename M>
            requires UnaryModule<std::remove_cvref_t<M>>
        Sequential& push_back(M&& module);

        /**
         * @brief Appends an existing shared module handle.
         * @tparam M Concrete @ref UnaryModule type.
         * @param module Non-null shared pointer to the module to append.
         * @return Reference to this container.
         * @throws std::invalid_argument If @p module is null.
         */
        template <typename M>
            requires UnaryModule<M>
        Sequential& push_back(std::shared_ptr<M> module);

        /**
         * @brief Passes @p input sequentially through every registered layer.
         * @param input Input tensor passed to the first layer.
         * @return Output tensor produced by the last layer.
         * @throws std::logic_error If the container has no layers.
         */
        Tensor forward(const Tensor& input) const;

        /** @brief Returns the number of layers in the container. */
        [[nodiscard]] std::size_t size() const noexcept
        {
            return layers_.size();
        }

        /** @brief Reports whether the container has no layers. */
        [[nodiscard]] bool empty() const noexcept { return layers_.empty(); }

    private:
        struct HolderBase
        {
            virtual ~HolderBase() = default;
            virtual Tensor forward(const Tensor& input) const = 0;
        };

        template <typename M> struct Holder;

        std::vector<std::unique_ptr<HolderBase>> layers_;
    };
} // namespace lighter::nn

#include <lighter/nn/sequential.hxx>
