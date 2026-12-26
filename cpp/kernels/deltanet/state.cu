// The memory of a DeltaNet layer: one table per value head, [key size, value size]. For each token,
// four kernels go over it, in this order:
//
//   state_decay    forget a little of everything
//   state_read     with the key: what does the table already give for it?
//   state_update   write the difference to the new value
//   state_read     with the query: the result
//
// Several value heads share one query/key head: with 48 and 16 heads, value heads 0 to 2 use
// query/key head 0, heads 3 to 5 use head 1, and so on.

#include "kernels/deltanet/deltanet.h"
#include "kernels/linear/linear.h"

namespace llm {
namespace {

// memory[head] *= decay[head]. One thread per element of the tables.
__global__ void state_decay_kernel(float* memory, const float* decay, std::size_t count,
                                   std::size_t table_size) {
    const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i < count) {
        memory[i] *= decay[i / table_size];
    }
}

// out[head, v] = sum over k of memory[head, k, v] * vector[k]
//
// One thread calculates one output. It walks down one column of the table.
__global__ void state_read_kernel(const float* memory, const float* vector, float* out,
                                  std::size_t heads, std::size_t sharing, std::size_t key_dim,
                                  std::size_t value_dim) {
    const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i >= heads * value_dim) {
        return;
    }
    const std::size_t head = i / value_dim, v = i % value_dim;
    memory += head * key_dim * value_dim;
    vector += head / sharing * key_dim;

    float sum = 0;
    for (std::size_t k = 0; k < key_dim; ++k) {
        sum += memory[k * value_dim + v] * vector[k];
    }
    out[i] = sum;
}

// memory[head, k, v] += key[k] * (value[v] - remembered[v]) * beta[head]
//
// One thread per element of the tables.
__global__ void state_update_kernel(float* memory, const float* key, const float* value,
                                    const float* remembered, const float* beta, std::size_t heads,
                                    std::size_t sharing, std::size_t key_dim,
                                    std::size_t value_dim) {
    const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i >= heads * key_dim * value_dim) {
        return;
    }
    const std::size_t head = i / (key_dim * value_dim);
    const std::size_t k = i / value_dim % key_dim, v = i % value_dim;
    const std::size_t column = head * value_dim + v;
    const float correction = (value[column] - remembered[column]) * beta[head];
    memory[i] += key[head / sharing * key_dim + k] * correction;
}

// The checks that read and update have in common. `per_key_head` is a query or key,
// [key heads, key size], and `per_value_head` is [value heads, value size].
void check_shapes(const Tensor& memory, const Tensor& per_key_head, const Tensor& per_value_head) {
    require(memory.shape.size() == 3 && memory.count() > 0,
            "state: memory must be [value heads, key size, value size]");
    require(per_key_head.shape.size() == 2 && per_key_head.count() > 0 &&
                per_key_head.shape[1] == memory.shape[1],
            "state: queries and keys must be [key heads, key size]");
    require(memory.shape[0] % per_key_head.shape[0] == 0,
            "state: every key head must serve the same number of value heads");
    require(per_value_head.shape == std::vector<std::size_t>{memory.shape[0], memory.shape[2]},
            "state: values and results must be [value heads, value size]");
}

}  // namespace

void state_decay_simple(const KernelArgs& args, cudaStream_t stream) {
    const Tensor& memory = args.tensors[0];
    require(memory.shape.size() == 3 && memory.count() > 0,
            "state: memory must be [value heads, key size, value size]");
    require(args.tensors[1].count() == memory.shape[0], "state: decay needs one number per head");
    state_decay_kernel<<<blocks_for(memory.count()), kThreadsPerBlock, 0, stream>>>(
        args.data<float>(0), args.data<const float>(1), memory.count(),
        memory.shape[1] * memory.shape[2]);
}

void state_read_simple(const KernelArgs& args, cudaStream_t stream) {
    const Tensor &memory = args.tensors[0], &vector = args.tensors[1], &out = args.tensors[2];
    check_shapes(memory, vector, out);
    state_read_kernel<<<blocks_for(out.count()), kThreadsPerBlock, 0, stream>>>(
        args.data<const float>(0), args.data<const float>(1), args.data<float>(2), memory.shape[0],
        memory.shape[0] / vector.shape[0], memory.shape[1], memory.shape[2]);
}

void state_update_simple(const KernelArgs& args, cudaStream_t stream) {
    const Tensor &memory = args.tensors[0], &key = args.tensors[1], &value = args.tensors[2];
    check_shapes(memory, key, value);
    require(args.tensors[3].shape == value.shape, "state: remembered must have the shape of value");
    require(args.tensors[4].count() == memory.shape[0], "state: beta needs one number per head");
    state_update_kernel<<<blocks_for(memory.count()), kThreadsPerBlock, 0, stream>>>(
        args.data<float>(0), args.data<const float>(1), args.data<const float>(2),
        args.data<const float>(3), args.data<const float>(4), memory.shape[0],
        memory.shape[0] / key.shape[0], memory.shape[1], memory.shape[2]);
}

}  // namespace llm
