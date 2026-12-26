// Kernels where every output depends on one position of the inputs. One thread per element.

#include "kernels/linear/linear.h"

namespace llm {
namespace {

// out = silu(gate) * up, where silu(g) = g / (1 + exp(-g)). For a strongly negative gate this is
// almost 0, which switches the element off.
__global__ void silu_gate_kernel(const float* gate, const float* up, float* out, std::size_t n) {
    const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = gate[i] / (1.0f + expf(-gate[i])) * up[i];
    }
}

// out = x + change
__global__ void residual_add_kernel(const float* x, const float* change, float* out,
                                    std::size_t n) {
    const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = x[i] + change[i];
    }
}

// Both kernels have two inputs and one output, all of the same size.
std::size_t common_size(const KernelArgs& args, const char* message) {
    const std::size_t n = args.tensors[0].count();
    require(n > 0 && args.tensors[1].count() == n && args.tensors[2].count() == n, message);
    return n;
}

}  // namespace

void silu_gate_simple(const KernelArgs& args, cudaStream_t stream) {
    const std::size_t n = common_size(args, "silu_gate: all arrays need the same size");
    silu_gate_kernel<<<blocks_for(n), kThreadsPerBlock, 0, stream>>>(
        args.data<const float>(0), args.data<const float>(1), args.data<float>(2), n);
}

void residual_add_simple(const KernelArgs& args, cudaStream_t stream) {
    const std::size_t n = common_size(args, "residual_add: all arrays need the same size");
    residual_add_kernel<<<blocks_for(n), kThreadsPerBlock, 0, stream>>>(
        args.data<const float>(0), args.data<const float>(1), args.data<float>(2), n);
}

}  // namespace llm
