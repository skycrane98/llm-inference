// The start of a DeltaNet layer: mix each number with the same number of the few tokens before it.

#include "kernels/deltanet/deltanet.h"
#include "kernels/linear/linear.h"

namespace llm {
namespace {

// out = weight[0] * oldest input + ... + weight[last] * x, separately for each channel.
//
// One thread handles one channel. Only this thread touches the channel's history, so it can also
// move it up by one token: the oldest input drops out, and x becomes the newest.
__global__ void conv_step_kernel(const float* x, const std::uint16_t* weight, float* history,
                                 float* out, std::size_t channels, std::size_t earlier) {
    const std::size_t channel = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (channel >= channels) {
        return;
    }
    weight += channel * (earlier + 1);
    history += channel;  // the same channel of the next token is `channels` numbers further

    float sum = 0;
    for (std::size_t t = 0; t < earlier; ++t) {
        sum += bf16_to_float(weight[t]) * history[t * channels];
    }
    out[channel] = sum + bf16_to_float(weight[earlier]) * x[channel];

    for (std::size_t t = 0; t + 1 < earlier; ++t) {
        history[t * channels] = history[(t + 1) * channels];
    }
    history[(earlier - 1) * channels] = x[channel];
}

// out = x * sigmoid(x) = x / (1 + exp(-x)). One thread per element.
__global__ void silu_kernel(const float* x, float* out, std::size_t n) {
    const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = x[i] / (1.0f + expf(-x[i]));
    }
}

}  // namespace

void conv_step_simple(const KernelArgs& args, cudaStream_t stream) {
    const auto& history = args.tensors[2].shape;
    require(history.size() == 2 && args.tensors[2].count() > 0,
            "conv_step: history must be [earlier tokens, channels]");
    const std::size_t earlier = history[0], channels = history[1];
    require(args.tensors[0].count() == channels && args.tensors[3].count() == channels,
            "conv_step: x and out need one number per channel");
    require(args.tensors[1].shape == std::vector<std::size_t>{channels, 1, earlier + 1},
            "conv_step: weight must be [channels, 1, earlier tokens + 1]");
    conv_step_kernel<<<blocks_for(channels), kThreadsPerBlock, 0, stream>>>(
        args.data<const float>(0), args.data<const std::uint16_t>(1), args.data<float>(2),
        args.data<float>(3), channels, earlier);
}

void silu_simple(const KernelArgs& args, cudaStream_t stream) {
    const std::size_t n = args.tensors[0].count();
    require(n > 0 && args.tensors[1].count() == n, "silu: both arrays need the same size");
    silu_kernel<<<blocks_for(n), kThreadsPerBlock, 0, stream>>>(args.data<const float>(0),
                                                                args.data<float>(1), n);
}

}  // namespace llm
