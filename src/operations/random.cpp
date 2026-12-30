#include "backends/cpu/operations/random.hpp"

#include "autograd/autograd_tensor_access.hpp"
#include "autograd/grad_mode.hpp"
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
#include <utility>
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
                    "{}: only supports FLOAT32 and FLOAT64 tensors", op_name));
            }
        }

        void validate_inplace_random(const Tensor& tensor, const char* op_name)
        {
            if (autograd::detail::get_grad_enabled() &&
                tensor.requires_grad() && tensor.is_leaf())
                throw std::runtime_error(std::format(
                    "{}: a leaf tensor that requires gradients cannot be "
                    "modified in place",
                    op_name));

            if (!tensor.is_contiguous())
                throw std::logic_error(
                    std::format("{}: requires a contiguous tensor", op_name));
        }
        template <typename FillCpu, typename FillCuda>
        Tensor& fill_random_inplace(Tensor& tensor, const char* op_name,
                                    double p1, double p2, FillCpu&& fill_cpu,
                                    FillCuda&& fill_cuda)
        {
            const std::size_t elems_per_block =
                elements_per_block_for(tensor.dtype(), op_name);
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
                fill_cpu(tensor.data(), tensor.dtype(), count, p1, p2,
                         state.seed, state.offset);
                break;
            case Device::CUDA:
#if defined(LIGHTER_ENABLE_CUDA)
                fill_cuda(tensor.data(), tensor.dtype(), count, p1, p2,
                          state.seed, state.offset);
                break;
#else
                throw std::invalid_argument(
                    "random: CUDA is not available in this Lighter++ version");
#endif
            default:
                throw std::invalid_argument("random: invalid device");
            }

            autograd::detail::AutogradTensorAccess::bump_version(tensor);
            return tensor;
        }

        template <typename FillFn>
        Tensor make_random(const std::vector<std::size_t>& shape, DType dtype,
                           Device device, bool requires_grad,
                           const char* op_name, FillFn&& fill)
        {
            elements_per_block_for(dtype, op_name);

            Tensor out = Tensor::empty(shape, dtype, device);
            {
                NoGrad guard;
                fill(out);
            }

            if (requires_grad)
                out.requires_grad_(true);

            return out;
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
                "uniform_: requires low to be less than or equal to high");

        return fill_random_inplace(tensor, "uniform_", low, high,
                                   random::cpu::fill_uniform,
#if defined(LIGHTER_ENABLE_CUDA)
                                   random::cuda::fill_uniform
#else
                                   [](void*, DType, std::size_t, double, double,
                                      std::uint64_t, std::uint64_t) {
                                   }
#endif
        );
    }

    Tensor& normal_(Tensor& tensor, double mean, double std)
    {
        validate_inplace_random(tensor, "normal_");
        if (std < 0.0)
            throw std::invalid_argument(
                "normal_: requires std to be non-negative");

        return fill_random_inplace(tensor, "normal_", mean, std,
                                   random::cpu::fill_normal,
#if defined(LIGHTER_ENABLE_CUDA)
                                   random::cuda::fill_normal
#else
                                   [](void*, DType, std::size_t, double, double,
                                      std::uint64_t, std::uint64_t) {
                                   }
#endif
        );
    }

    Tensor rand(const std::vector<std::size_t>& shape, DType dtype,
                Device device, bool requires_grad)
    {
        return make_random(shape, dtype, device, requires_grad, "rand",
                           [](Tensor& out) {
                               uniform_(out, 0.0, 1.0);
                           });
    }

    Tensor randn(const std::vector<std::size_t>& shape, DType dtype,
                 Device device, bool requires_grad)
    {
        return make_random(shape, dtype, device, requires_grad, "randn",
                           [](Tensor& out) {
                               normal_(out, 0.0, 1.0);
                           });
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

    namespace
    {
        struct PhiloxStream
        {
            random::Uint32x2 key;
            std::uint64_t next_block;
            random::Uint32x4 buffer{};
            std::size_t pos = 4;

            std::uint32_t next_u32() noexcept
            {
                if (pos == 4)
                {
                    buffer = random::philox4x32_10(
                        random::make_counter(next_block++), key);
                    pos = 0;
                }
                const std::size_t idx = pos++;
                switch (idx)
                {
                case 0:
                    return buffer.x;
                case 1:
                    return buffer.y;
                case 2:
                    return buffer.z;
                default:
                    return buffer.w;
                }
            }

            std::uint64_t next_u64() noexcept
            {
                const std::uint64_t lo = next_u32();
                const std::uint64_t hi = next_u32();
                return lo | (hi << 32);
            }

            // Unbiased uniform integer in [0, bound) via rejection sampling.
            std::size_t next_index(std::size_t bound) noexcept
            {
                const std::uint64_t limit = static_cast<std::uint64_t>(bound);
                const std::uint64_t threshold = (0ull - limit) % limit;
                while (true)
                {
                    const std::uint64_t r = next_u64();
                    if (r >= threshold)
                        return static_cast<std::size_t>(r % limit);
                }
            }
        };

        template <typename T> void fill_randperm(T* data, std::size_t n)
        {
            for (std::size_t i = 0; i < n; ++i)
                data[i] = static_cast<T>(i);

            if (n <= 1)
                return;

            // Reserve a block range large enough for Fisher-Yates draws.
            // Each step takes 2 u32s on average; reserve n blocks (4*n u32s).
            const RngState state = reserve_blocks(n);
            PhiloxStream rng{random::make_key(state.seed), state.offset};

            for (std::size_t i = n - 1; i > 0; --i)
            {
                const std::size_t j = rng.next_index(i + 1);
                std::swap(data[i], data[j]);
            }
        }
    } // namespace

    Tensor randperm(std::size_t n, DType dtype, Device device)
    {
        if (dtype != DType::INT64 && dtype != DType::INT32)
            throw std::invalid_argument(
                "randperm: only supports INT64 and INT32 tensors");

        Tensor out = Tensor::empty({n}, dtype, Device::CPU);
        if (n > 0)
        {
            if (dtype == DType::INT64)
                fill_randperm(static_cast<std::int64_t*>(out.data()), n);
            else
                fill_randperm(static_cast<std::int32_t*>(out.data()), n);
        }

        if (device != Device::CPU)
            out = out.to(device);

        return out;
    }
} // namespace lighter
