#include "kernels/linear/linear.h"
#include "kernels/prefill/prefill.h"

namespace llm {
namespace {

// silu_gate for many tokens. The matrix product returns gate and up of a token side by side.
// One thread per number of the result.
__global__ void silu_gate_batch_kernel(const float* gate_up, float* out, std::size_t tokens,
                                       std::size_t size) {
    const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i < tokens * size) {
        const float* row = gate_up + i / size * 2 * size;
        const float gate = row[i % size], up = row[size + i % size];
        out[i] = gate / (1.0f + expf(-gate)) * up;
    }
}

}  // namespace

void silu_gate_batch_simple(const KernelArgs& args, cudaStream_t stream) {
    const auto &in = args.tensors[0].shape, &out = args.tensors[1].shape;
    require(out.size() == 2 && args.tensors[1].count() > 0,
            "silu_gate_batch: out must be [tokens, size]");
    require(in == std::vector<std::size_t>{out[0], 2 * out[1]},
            "silu_gate_batch: gate_up must be [tokens, 2 * size]");
    silu_gate_batch_kernel<<<blocks_for(out[0] * out[1]), kThreadsPerBlock, 0, stream>>>(
        args.data<const float>(0), args.data<float>(1), out[0], out[1]);
}

}  // namespace llm
