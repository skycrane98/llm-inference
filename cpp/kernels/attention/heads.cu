// Kernels that prepare the heads before the attention, and gate them after it. One thread per
// element.

#include "kernels/attention/attention.h"
#include "kernels/linear/linear.h"

namespace llm {
namespace {

// The projection returns the query and the gate of each head side by side: q0 g0 q1 g1 q2 g2 ...
// The later kernels need all queries together.
__global__ void split_query_gate_kernel(const float* projected, float* queries, float* gate,
                                        std::size_t heads, std::size_t head_dim) {
    const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i >= heads * head_dim) {
        return;
    }
    const std::size_t head = i / head_dim, d = i % head_dim;
    const float* both = projected + head * 2 * head_dim;
    queries[i] = both[d];
    gate[i] = both[head_dim + d];
}

// Rotary position embedding. The first numbers of each head are taken as pairs, and each pair is
// rotated like a point around the origin. The angle is position * frequency, so it tells the
// attention where in the text a token is. The other numbers of the head stay as they are.
//
// With n frequencies, number d is paired with number d + n, and not with its neighbour.
__global__ void rope_kernel(const float* x, const float* frequencies, float* out, std::size_t heads,
                            std::size_t head_dim, std::size_t n, float position) {
    const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i >= heads * head_dim) {
        return;
    }
    const std::size_t d = i % head_dim;
    if (d >= 2 * n) {
        out[i] = x[i];
        return;
    }
    const float angle = position * frequencies[d % n];
    if (d < n) {
        out[i] = x[i] * cosf(angle) - x[i + n] * sinf(angle);
    } else {
        out[i] = x[i] * cosf(angle) + x[i - n] * sinf(angle);
    }
}

// out = x * sigmoid(gate), where sigmoid(g) = 1 / (1 + exp(-g)) is between 0 and 1.
__global__ void output_gate_kernel(const float* x, const float* gate, float* out, std::size_t n) {
    const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = x[i] / (1.0f + expf(-gate[i]));
    }
}

}  // namespace

void split_query_gate_simple(const KernelArgs& args, cudaStream_t stream) {
    const auto& queries = args.tensors[1].shape;
    require(queries.size() == 2 && args.tensors[1].count() > 0,
            "split_query_gate: queries must be [heads, head size]");
    const std::size_t heads = queries[0], head_dim = queries[1];
    require(args.tensors[2].shape == queries,
            "split_query_gate: gate must have the queries' shape");
    require(args.tensors[0].count() == 2 * heads * head_dim,
            "split_query_gate: projected needs a query and a gate for each head");
    split_query_gate_kernel<<<blocks_for(heads * head_dim), kThreadsPerBlock, 0, stream>>>(
        args.data<const float>(0), args.data<float>(1), args.data<float>(2), heads, head_dim);
}

void rope_simple(const KernelArgs& args, cudaStream_t stream) {
    const auto& x = args.tensors[0].shape;
    require(x.size() == 2 && args.tensors[0].count() > 0, "rope: x must be [heads, head size]");
    const std::size_t n = args.tensors[1].count();
    require(n > 0 && 2 * n <= x[1], "rope: needs 1 to head size / 2 frequencies");
    require(args.tensors[2].shape == x, "rope: out must have the shape of x");
    require(args.numbers[0] >= 0, "rope: position must not be negative");
    rope_kernel<<<blocks_for(x[0] * x[1]), kThreadsPerBlock, 0, stream>>>(
        args.data<const float>(0), args.data<const float>(1), args.data<float>(2), x[0], x[1], n,
        static_cast<float>(args.numbers[0]));
}

void output_gate_simple(const KernelArgs& args, cudaStream_t stream) {
    const std::size_t n = args.tensors[0].count();
    require(n > 0 && args.tensors[1].count() == n && args.tensors[2].count() == n,
            "output_gate: all arrays need the same size");
    output_gate_kernel<<<blocks_for(n), kThreadsPerBlock, 0, stream>>>(
        args.data<const float>(0), args.data<const float>(1), args.data<float>(2), n);
}

}  // namespace llm
