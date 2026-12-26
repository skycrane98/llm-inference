#include <cuda_fp16.h>

#include <string>

#include "kernels/attention/attention.h"
#include "kernels/linear/linear.h"

namespace llm {
namespace {

// Stores the keys or the values of one token behind those of the earlier tokens. The cache is
// [heads, max context, head size], so the token gets one row in each head. One thread per number.
__global__ void kv_append_kernel(const float* x, __half* cache, std::size_t heads,
                                 std::size_t max_context, std::size_t head_dim,
                                 std::size_t position) {
    const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i >= heads * head_dim) {
        return;
    }
    const std::size_t head = i / head_dim, d = i % head_dim;
    cache[(head * max_context + position) * head_dim + d] = __float2half(x[i]);
}

}  // namespace

void kv_append_simple(const KernelArgs& args, cudaStream_t stream) {
    const auto& cache = args.tensors[1].shape;
    require(cache.size() == 3 && args.tensors[1].count() > 0,
            "kv_append: cache must be [heads, max context, head size]");
    const std::size_t heads = cache[0], max_context = cache[1], head_dim = cache[2];
    require(args.tensors[0].shape == std::vector<std::size_t>{heads, head_dim},
            "kv_append: x must be [heads, head size] of the cache");
    require(args.numbers[0] >= 0, "kv_append: position must not be negative");
    const auto position = static_cast<std::size_t>(args.numbers[0]);
    // Without this check, a token too many would overwrite the first token of the next head, and
    // the model would continue with a wrong memory.
    if (position >= max_context) {
        throw std::invalid_argument("kv_append: the context is full, it has room for " +
                                    std::to_string(max_context) + " tokens");
    }
    kv_append_kernel<<<blocks_for(heads * head_dim), kThreadsPerBlock, 0, stream>>>(
        args.data<const float>(0), args.data<__half>(1), heads, max_context, head_dim, position);
}

}  // namespace llm
