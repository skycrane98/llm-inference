// Kernels around the state: they prepare each head's query, key and two factors, and scale what the
// head found.

#include "kernels/deltanet/deltanet.h"
#include "kernels/linear/linear.h"

namespace llm {
namespace {

// out = x / sqrt(sum(x * x) + eps) * scale, for each row of x: every row gets the length `scale`.
//
// One thread handles one row.
__global__ void l2_norm_kernel(const float* x, float* out, std::size_t rows, std::size_t size,
                               float eps, float scale) {
    const std::size_t row = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    x += row * size;
    out += row * size;

    float sum = 0;
    for (std::size_t i = 0; i < size; ++i) {
        sum += x[i] * x[i];
    }
    const float factor = rsqrtf(sum + eps) * scale;  // rsqrt = 1 / sqrt
    for (std::size_t i = 0; i < size; ++i) {
        out[i] = x[i] * factor;
    }
}

// out = x / sqrt(mean(x * x) + eps) * weight, for each row of x.
//
// This is rms_norm with one difference: the weights here are the factors themselves, and not
// differences from 1. One thread handles one row.
__global__ void head_norm_kernel(const float* x, const std::uint16_t* weight, float* out,
                                 std::size_t rows, std::size_t size, float eps) {
    const std::size_t row = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    x += row * size;
    out += row * size;

    float sum = 0;
    for (std::size_t i = 0; i < size; ++i) {
        sum += x[i] * x[i];
    }
    const float factor = rsqrtf(sum / static_cast<float>(size) + eps);
    for (std::size_t i = 0; i < size; ++i) {
        out[i] = x[i] * factor * bf16_to_float(weight[i]);
    }
}

// out = 1 / (1 + exp(-x)), between 0 and 1. One thread per element.
__global__ void sigmoid_kernel(const float* x, float* out, std::size_t n) {
    const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = 1.0f / (1.0f + expf(-x[i]));
    }
}

// out = exp(-exp(a_log) * softplus(x + dt_bias)): the part of its table that a head keeps, 0 to 1.
// softplus(y) = log(1 + exp(y)) is a smooth version of max(y, 0). One thread per head.
__global__ void decay_factor_kernel(const float* x, const std::uint16_t* a_log,
                                    const std::uint16_t* dt_bias, float* out, std::size_t heads) {
    const std::size_t head = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (head >= heads) {
        return;
    }
    const float y = x[head] + bf16_to_float(dt_bias[head]);
    // The same value as log(1 + exp(y)), but exp() of a large y does not fit into FP32. log1p(z) is
    // log(1 + z), and stays exact when z is tiny.
    const float softplus = fmaxf(y, 0.0f) + log1pf(expf(-fabsf(y)));
    out[head] = expf(-expf(bf16_to_float(a_log[head])) * softplus);
}

}  // namespace

void l2_norm_simple(const KernelArgs& args, cudaStream_t stream) {
    const auto& x = args.tensors[0].shape;
    require(x.size() == 2 && args.tensors[0].count() > 0, "l2_norm: x must be [heads, size]");
    require(args.tensors[1].shape == x, "l2_norm: out must have the shape of x");
    l2_norm_kernel<<<blocks_for(x[0]), kThreadsPerBlock, 0, stream>>>(
        args.data<const float>(0), args.data<float>(1), x[0], x[1],
        static_cast<float>(args.numbers[0]), static_cast<float>(args.numbers[1]));
}

void head_norm_simple(const KernelArgs& args, cudaStream_t stream) {
    const auto& x = args.tensors[0].shape;
    require(x.size() == 2 && args.tensors[0].count() > 0, "head_norm: x must be [heads, size]");
    require(args.tensors[1].count() == x[1], "head_norm: weight needs one number per column of x");
    require(args.tensors[2].shape == x, "head_norm: out must have the shape of x");
    head_norm_kernel<<<blocks_for(x[0]), kThreadsPerBlock, 0, stream>>>(
        args.data<const float>(0), args.data<const std::uint16_t>(1), args.data<float>(2), x[0],
        x[1], static_cast<float>(args.numbers[0]));
}

void sigmoid_simple(const KernelArgs& args, cudaStream_t stream) {
    const std::size_t n = args.tensors[0].count();
    require(n > 0 && args.tensors[1].count() == n, "sigmoid: both arrays need the same size");
    sigmoid_kernel<<<blocks_for(n), kThreadsPerBlock, 0, stream>>>(args.data<const float>(0),
                                                                   args.data<float>(1), n);
}

void decay_factor_simple(const KernelArgs& args, cudaStream_t stream) {
    const std::size_t heads = args.tensors[0].count();
    require(heads > 0 && args.tensors[1].count() == heads && args.tensors[2].count() == heads &&
                args.tensors[3].count() == heads,
            "decay_factor: all arrays need one number per head");
    decay_factor_kernel<<<blocks_for(heads), kThreadsPerBlock, 0, stream>>>(
        args.data<const float>(0), args.data<const std::uint16_t>(1),
        args.data<const std::uint16_t>(2), args.data<float>(3), heads);
}

}  // namespace llm
