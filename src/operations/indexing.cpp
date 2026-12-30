#include "autograd/nodes/indexing.hpp"

#include "autograd/autograd_tensor_access.hpp"
#include "autograd/grad_mode.hpp"
#include "backends/cpu/operations/indexing.hpp"
#if defined(LIGHTER_ENABLE_CUDA)
#include "backends/cuda/operations/indexing.cuh"
#endif
#include "core/offset_calculator/offset_calculator.hpp"
#include "operations/utils.hpp"

#include <cstddef>
#include <cstdint>
#include <format>
#include <lighter/autograd/no_grad.hpp>
#include <lighter/core/device.hpp>
#include <lighter/core/dtype.hpp>
#include <lighter/operations/indexing.hpp>
#include <lighter/operations/transfer.hpp>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace lighter
{
    namespace
    {
        const Tensor& ensure_dtype(const Tensor& tensor, DType target,
                                   std::optional<Tensor>& storage)
        {
            if (tensor.dtype() == target)
                return tensor;
            NoGrad guard;
            storage.emplace(tensor.to(target));
            return *storage;
        }

        std::size_t validate_indexed_op(const Tensor& base,
                                        std::ptrdiff_t raw_dim,
                                        const Tensor& index,
                                        const char* op_name)
        {
            if (base.device() != index.device())
                throw std::invalid_argument(std::format(
                    "{}: inputs must be on the same device", op_name));
            if (base.ndim() == 0)
                throw std::invalid_argument(
                    std::format("{}: requires rank >= 1", op_name));
            if (!dtype::is_integral(index.dtype()))
                throw std::invalid_argument(std::format(
                    "{}: index must have an integral dtype", op_name));

            const std::size_t dim =
                ops::detail::normalize_dim(raw_dim, base.ndim(), op_name);
            if (index.ndim() != base.ndim())
                throw std::invalid_argument(std::format(
                    "{}: index must have the same rank as input", op_name));

            for (std::size_t d = 0; d < base.ndim(); ++d)
            {
                if (d != dim && index.shape()[d] != base.shape()[d])
                    throw std::invalid_argument(std::format(
                        "{}: index shape must match input shape on all "
                        "dimensions except dim",
                        op_name));
            }
            return dim;
        }

        detail::OffsetCalculator<3>
        make_indexed_offset_calc(const Tensor& packed, const Tensor& index,
                                 const Tensor& indexed, std::size_t dim)
        {
            std::vector<std::ptrdiff_t> indexed_strides = indexed.strides();
            indexed_strides[dim] = 0;
            return detail::OffsetCalculator<3>(
                packed.shape(),
                {packed.strides(), index.strides(), indexed_strides},
                {packed.storage_offset(), index.storage_offset(),
                 indexed.storage_offset()});
        }

        std::size_t validate_scatter_add(const Tensor& self,
                                         std::ptrdiff_t raw_dim,
                                         const Tensor& index, const Tensor& src)
        {
            if (autograd::detail::get_grad_enabled() && self.requires_grad() &&
                self.is_leaf())
                throw std::runtime_error(
                    "scatter_add_: a leaf tensor that requires gradients "
                    "cannot be modified in place");

            const std::size_t dim =
                validate_indexed_op(self, raw_dim, index, "scatter_add_");
            if (self.device() != src.device())
                throw std::invalid_argument(
                    "scatter_add_: inputs must be on the same device");
            if (index.shape() != src.shape())
                throw std::invalid_argument(
                    "scatter_add_: index and src must share the same shape");
            if (src.dtype() != self.dtype() &&
                !dtype::is_safe_cast(src.dtype(), self.dtype()))
                throw std::invalid_argument(
                    "scatter_add_: cannot safely cast src dtype to self dtype");
            return dim;
        }

        void dispatch_scatter_add(Tensor& self, std::size_t dim,
                                  const Tensor& index_i64, const Tensor& src)
        {
            const auto offset_calc =
                make_indexed_offset_calc(src, index_i64, self, dim);
            const std::ptrdiff_t dim_stride = self.strides()[dim];
            const std::size_t dim_size = self.shape()[dim];
            const bool unique_indices = index_i64.shape()[dim] == 1;

            dtype::dispatch(self.dtype(), [&]<typename T>() {
                const auto* src_ptr = static_cast<const T*>(src.data());
                const auto* idx_ptr =
                    static_cast<const std::int64_t*>(index_i64.data());
                auto* dst_ptr = static_cast<T*>(self.data());

                if (self.device() == Device::CPU)
                    cpu::scatter_add<T>(src_ptr, idx_ptr, dst_ptr, offset_calc,
                                        dim_stride, dim_size, src.size(),
                                        unique_indices);
                else if (self.device() == Device::CUDA)
                {
#if defined(LIGHTER_ENABLE_CUDA)
                    cuda::scatter_add<T>(src_ptr, idx_ptr, dst_ptr, offset_calc,
                                         dim_stride, dim_size, src.size(),
                                         unique_indices);
#else
                    throw std::logic_error(
                        "scatter_add_: CUDA is not enabled");
#endif
                }
            });
        }
    } // namespace

    Tensor gather(const Tensor& input, std::ptrdiff_t raw_dim,
                  const Tensor& index)
    {
        const std::size_t dim =
            validate_indexed_op(input, raw_dim, index, "gather");

        std::optional<Tensor> cast_index;
        const Tensor& index_i64 = ensure_dtype(index, DType::INT64, cast_index);

        Tensor output =
            Tensor::empty(index_i64.shape(), input.dtype(), input.device());
        if (output.size() > 0)
        {
            const auto offset_calc =
                make_indexed_offset_calc(output, index_i64, input, dim);
            const std::ptrdiff_t dim_stride = input.strides()[dim];
            const std::size_t dim_size = input.shape()[dim];

            dtype::dispatch(input.dtype(), [&]<typename T>() {
                const auto* in_ptr = static_cast<const T*>(input.data());
                const auto* idx_ptr =
                    static_cast<const std::int64_t*>(index_i64.data());
                auto* out_ptr = static_cast<T*>(output.data());

                if (output.device() == Device::CPU)
                    cpu::gather_forward<T>(in_ptr, idx_ptr, out_ptr,
                                           offset_calc, dim_stride, dim_size,
                                           output.size());
                else if (output.device() == Device::CUDA)
                {
#if defined(LIGHTER_ENABLE_CUDA)
                    cuda::gather_forward<T>(in_ptr, idx_ptr, out_ptr,
                                            offset_calc, dim_stride, dim_size,
                                            output.size());
#else
                    throw std::logic_error("gather: CUDA is not enabled");
#endif
                }
            });
        }

        ops::detail::attach_unary_grad_fn(output, input, [&] {
            return std::make_shared<autograd::detail::GatherBackward>(
                index_i64, input.shape(), dim);
        });
        return output;
    }

    Tensor& scatter_add_(Tensor& self, std::ptrdiff_t raw_dim,
                         const Tensor& index, const Tensor& src)
    {
        const std::size_t dim = validate_scatter_add(self, raw_dim, index, src);

        std::optional<Tensor> cast_src;
        std::optional<Tensor> cast_index;
        const Tensor& src_t = ensure_dtype(src, self.dtype(), cast_src);
        const Tensor& index_i64 = ensure_dtype(index, DType::INT64, cast_index);

        if (src_t.size() > 0)
            dispatch_scatter_add(self, dim, index_i64, src_t);

        autograd::detail::AutogradTensorAccess::bump_version(self);
        return self;
    }

    Tensor scatter_add(const Tensor& input, std::ptrdiff_t dim,
                       const Tensor& index, const Tensor& src)
    {
        Tensor out = input.copy();
        NoGrad guard;
        scatter_add_(out, dim, index, src);
        return out;
    }

    Tensor one_hot(const Tensor& indices, std::size_t num_classes, DType dtype)
    {
        if (!dtype::is_integral(indices.dtype()))
            throw std::invalid_argument(
                "one_hot: requires an integral index tensor");
        if (num_classes == 0)
            throw std::invalid_argument(
                "one_hot: requires num_classes to be at least 1");
        if (!dtype::is_supported(dtype))
            throw std::invalid_argument("one_hot: unsupported dtype");

        std::optional<Tensor> cast_indices;
        const Tensor& indices_i64 =
            ensure_dtype(indices, DType::INT64, cast_indices);

        std::vector<std::size_t> out_shape = indices_i64.shape();
        out_shape.push_back(num_classes);

        Tensor output = Tensor::zeros(out_shape, dtype, indices_i64.device());
        if (indices_i64.size() > 0)
        {
            const detail::OffsetCalculator<1> in_calc(
                indices_i64.shape(), {indices_i64.strides()},
                {indices_i64.storage_offset()});

            dtype::dispatch(dtype, [&]<typename T>() {
                const auto* idx_ptr =
                    static_cast<const std::int64_t*>(indices_i64.data());
                auto* out_ptr = static_cast<T*>(output.data());

                if (output.device() == Device::CPU)
                    cpu::one_hot_forward<T>(idx_ptr, out_ptr, in_calc,
                                            num_classes, indices_i64.size());
                else if (output.device() == Device::CUDA)
                {
#if defined(LIGHTER_ENABLE_CUDA)
                    cuda::one_hot_forward<T>(idx_ptr, out_ptr, in_calc,
                                             num_classes, indices_i64.size());
#else
                    throw std::logic_error("one_hot: CUDA is not enabled");
#endif
                }
            });
        }

        return output;
    }

    Tensor Tensor::gather(std::ptrdiff_t dim, const Tensor& index) const
    {
        return lighter::gather(*this, dim, index);
    }

    Tensor& Tensor::scatter_add_(std::ptrdiff_t dim, const Tensor& index,
                                 const Tensor& src)
    {
        return lighter::scatter_add_(*this, dim, index, src);
    }

    Tensor Tensor::scatter_add(std::ptrdiff_t dim, const Tensor& index,
                               const Tensor& src) const
    {
        return lighter::scatter_add(*this, dim, index, src);
    }

} // namespace lighter
