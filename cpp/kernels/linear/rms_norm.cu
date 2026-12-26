#include "kernels/linear/linear.h"

namespace llm {
namespace {

// BF16 is the upper half of an FP32 number, so shifting it back is an exact conversion.
__device__ float from_bf16(std::uint16_t bits) {
    return __uint_as_float(static_cast<unsigned>(bits) << 16);
}

// out = x / sqrt(mean(x * x) + eps) * (1 + weight), for each row of x.
//
// One thread handles one whole vector. For the norms between the layers there is only one, so this
// GPU with thousands of threads uses a single one. That is slow, but easy to check.
__global__ void rms_norm_kernel(const float* x, const std::uint16_t* weight, float* out,
                                std::size_t vectors, std::size_t size, float eps) {
    const std::size_t v = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (v >= vectors) {
        return;
    }
    x += v * size;
    out += v * size;

    float sum = 0;
    for (std::size_t i = 0; i < size; ++i) {
        sum += x[i] * x[i];
    }
    const float scale = rsqrtf(sum / static_cast<float>(size) + eps);  // 1 / sqrt(...)
    for (std::size_t i = 0; i < size; ++i) {
        // The stored weights are differences from 1.
        out[i] = x[i] * scale * (1.0f + from_bf16(weight[i]));
    }
}

}  // namespace

void rms_norm_simple(const KernelArgs& args, cudaStream_t stream) {
    const auto& x = args.tensors[0].shape;
    require(x.size() == 2 && x[0] > 0 && x[1] > 0, "rms_norm: x must be [vectors, size]");
    require(args.tensors[1].count() == x[1], "rms_norm: weight needs one number per column of x");
    require(args.tensors[2].shape == x, "rms_norm: out must have the shape of x");
    rms_norm_kernel<<<blocks_for(x[0]), kThreadsPerBlock, 0, stream>>>(
        args.data<const float>(0), args.data<const std::uint16_t>(1), args.data<float>(2), x[0],
        x[1], static_cast<float>(args.numbers[0]));
}

}  // namespace llm
