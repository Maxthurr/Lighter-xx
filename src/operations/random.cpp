#include "autograd/autograd_tensor_access.hpp"
#include "autograd/grad_mode.hpp"
#include "backends/cpu/operations/random.hpp"
#if defined(LIGHTER_ENABLE_CUDA)
#include "backends/cuda/operations/random.cuh"
#endif
#include "backends/random.hpp"

#include <cstddef>
#include <cstdint>
#include <format>
#include <lighter/autograd/no_grad.hpp>
#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/operations/random.hpp>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace lighter
{
    namespace
    {
        struct RngState
        {
            std::uint64_t seed = 0;
            std::uint64_t offset = 0;
        };

        std::mutex rng_mutex;
        RngState rng_state{};

        RngState reserve_blocks(std::size_t num_blocks)
        {
            std::lock_guard<std::mutex> lock(rng_mutex);
            const RngState current = rng_state;
            rng_state.offset += num_blocks;
            return current;
        }

        std::size_t elements_per_block_for(DType dtype, const char* op_name)
        {
            switch (dtype)
            {
            case DType::FLOAT32:
                return random::elements_per_block<float>();
            case DType::FLOAT64:
                return random::elements_per_block<double>();
            default:
                throw std::invalid_argument(std::format(
                    "{} only supports FLOAT32 and FLOAT64 tensors", op_name));
            }
        }

        void validate_inplace_random(const Tensor& tensor, const char* op_name)
        {
            if (autograd::detail::get_grad_enabled() &&
                tensor.requires_grad() && tensor.is_leaf())
                throw std::runtime_error(
                    "A leaf tensor that requires gradients cannot be modified "
                    "in place");

            if (!tensor.is_contiguous())
                throw std::logic_error(std::format(
                    "In-place {} requires a contiguous tensor", op_name));
        }
    } // namespace

    void manual_seed(std::uint64_t seed)
    {
        std::lock_guard<std::mutex> lock(rng_mutex);
        rng_state.seed = seed;
        rng_state.offset = 0;
    }

    Tensor& uniform_(Tensor& tensor, double low, double high)
    {
        validate_inplace_random(tensor, "uniform_");

        if (low > high)
            throw std::invalid_argument(
                "uniform_ requires low to be less than or equal to high");

        const std::size_t elems_per_block =
            elements_per_block_for(tensor.dtype(), "uniform_");
        const std::size_t count = tensor.size();
        if (count == 0)
        {
            autograd::detail::AutogradTensorAccess::bump_version(tensor);
            return tensor;
        }

        const std::size_t num_blocks =
            (count + elems_per_block - 1) / elems_per_block;
        const RngState state = reserve_blocks(num_blocks);

        switch (tensor.device())
        {
        case Device::CPU:
            random::cpu::fill_uniform(tensor.data(), tensor.dtype(), count, low,
                                      high, state.seed, state.offset);
            break;
        case Device::CUDA:
#if defined(LIGHTER_ENABLE_CUDA)
            random::cuda::fill_uniform(tensor.data(), tensor.dtype(), count,
                                       low, high, state.seed, state.offset);
            break;
#else
            throw std::invalid_argument(
                "CUDA is not available in this Lighter++ version");
#endif
        default:
            throw std::invalid_argument("Invalid device");
        }

        autograd::detail::AutogradTensorAccess::bump_version(tensor);
        return tensor;
    }

    Tensor& normal_(Tensor& tensor, double mean, double std)
    {
        validate_inplace_random(tensor, "normal_");

        if (std < 0.0)
            throw std::invalid_argument(
                "normal_ requires std to be non-negative");

        const std::size_t elems_per_block =
            elements_per_block_for(tensor.dtype(), "normal_");
        const std::size_t count = tensor.size();
        if (count == 0)
        {
            autograd::detail::AutogradTensorAccess::bump_version(tensor);
            return tensor;
        }

        const std::size_t num_blocks =
            (count + elems_per_block - 1) / elems_per_block;
        const RngState state = reserve_blocks(num_blocks);

        switch (tensor.device())
        {
        case Device::CPU:
            random::cpu::fill_normal(tensor.data(), tensor.dtype(), count, mean,
                                     std, state.seed, state.offset);
            break;
        case Device::CUDA:
#if defined(LIGHTER_ENABLE_CUDA)
            random::cuda::fill_normal(tensor.data(), tensor.dtype(), count,
                                      mean, std, state.seed, state.offset);
            break;
#else
            throw std::invalid_argument(
                "CUDA is not available in this Lighter++ version");
#endif
        default:
            throw std::invalid_argument("Invalid device");
        }

        autograd::detail::AutogradTensorAccess::bump_version(tensor);
        return tensor;
    }

    Tensor rand(const std::vector<std::size_t>& shape, DType dtype,
                Device device, bool requires_grad)
    {
        elements_per_block_for(dtype, "rand");

        Tensor out = Tensor::empty(shape, dtype, device);
        {
            NoGrad guard;
            uniform_(out, 0.0, 1.0);
        }

        if (requires_grad)
            out.requires_grad_(true);

        return out;
    }

    Tensor randn(const std::vector<std::size_t>& shape, DType dtype,
                 Device device, bool requires_grad)
    {
        elements_per_block_for(dtype, "randn");

        Tensor out = Tensor::empty(shape, dtype, device);
        {
            NoGrad guard;
            normal_(out, 0.0, 1.0);
        }

        if (requires_grad)
            out.requires_grad_(true);

        return out;
    }

    Tensor Tensor::rand(std::vector<std::size_t> shape, DType dtype,
                        Device device, bool requires_grad)
    {
        return lighter::rand(shape, dtype, device, requires_grad);
    }

    Tensor Tensor::randn(std::vector<std::size_t> shape, DType dtype,
                         Device device, bool requires_grad)
    {
        return lighter::randn(shape, dtype, device, requires_grad);
    }
} // namespace lighter
