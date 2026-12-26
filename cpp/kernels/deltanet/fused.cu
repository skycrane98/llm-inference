// All small kernels of a DeltaNet layer in two. They calculate the same as conv.cu, heads.cu,
// state.cu and silu_gate, but go over the state less often, and there are 10 fewer launches.

#include "kernels/deltanet/deltanet.h"
#include "kernels/linear/linear.h"

namespace llm {
namespace {

__device__ float silu(float x) { return x / (1.0f + expf(-x)); }

// conv_step, followed by silu. One thread per channel, and only it touches the channel's history.
__global__ void conv_silu_kernel(const float* x, const std::uint16_t* weight, float* history,
                                 float* out, std::size_t channels, std::size_t earlier) {
    const std::size_t channel = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (channel >= channels) {
        return;
    }
    weight += channel * (earlier + 1);
    history += channel;  // the same channel of the next token is `channels` numbers further

    const float newest = x[channel];
    float sum = bf16_to_float(weight[earlier]) * newest;
    for (std::size_t t = 0; t < earlier; ++t) {
        const float input = history[t * channels];
        sum += bf16_to_float(weight[t]) * input;
        if (t > 0) {
            history[(t - 1) * channels] = input;  // move up by one token
        }
    }
    history[(earlier - 1) * channels] = newest;
    out[channel] = silu(sum);
}

// Adds up one number of each thread of the block. Every thread gets the result.
// `sums` is shared memory with one number per warp.
__device__ float block_sum(float value, float* sums) {
    const unsigned warp = threadIdx.x / kWarp;
    value = warp_sum(value);
    if (threadIdx.x % kWarp == 0) {
        sums[warp] = value;
    }
    __syncthreads();
    float total = 0;
    for (unsigned w = 0; w < blockDim.x / kWarp; ++w) {
        total += sums[w];
    }
    __syncthreads();  // only now may the next call overwrite `sums`
    return total;
}

// Copies a query or key to shared memory with the length `scale`.
__device__ void load_unit(const float* from, float* to, std::size_t size, float eps, float scale,
                          float* sums) {
    float squares = 0;
    for (std::size_t i = threadIdx.x; i < size; i += blockDim.x) {
        to[i] = from[i];
        squares += to[i] * to[i];
    }
    const float factor = rsqrtf(block_sum(squares, sums) + eps) * scale;
    for (std::size_t i = threadIdx.x; i < size; i += blockDim.x) {
        to[i] *= factor;
    }
}

struct HeadInputs {
    const float *query, *key, *value, *a, *b, *gate;
    const std::uint16_t *a_log, *dt_bias, *norm_weight;
};

// One block handles one value head, and each thread one column v of its table S. For the column:
//
//   delta = (value - decay * sum(S[k] * key[k])) * beta
//   S[k]  = decay * S[k] + key[k] * delta
//   found = sum(S[k] * query[k])            with the new S
//
// Written out, the last line needs only the old S, so both sums share one pass over the table:
//
//   found = decay * sum(old S[k] * query[k]) + sum(key[k] * query[k]) * delta
__global__ void state_step_kernel(float* memory, HeadInputs in, float* out, std::size_t sharing,
                                  std::size_t key_dim, std::size_t value_dim, float l2_eps,
                                  float norm_eps) {
    extern __shared__ float shared[];
    float *key = shared, *query = key + key_dim, *sums = query + key_dim;

    const std::size_t head = blockIdx.x, v = threadIdx.x;
    const std::size_t key_start = head / sharing * key_dim;
    load_unit(in.key + key_start, key, key_dim, l2_eps, 1.0f, sums);
    load_unit(in.query + key_start, query, key_dim, l2_eps, rsqrtf(static_cast<float>(key_dim)),
              sums);
    float key_times_query = 0;
    for (std::size_t k = v; k < key_dim; k += blockDim.x) {
        key_times_query += key[k] * query[k];
    }
    key_times_query = block_sum(key_times_query, sums);

    // See decay_factor_kernel.
    const float y = in.a[head] + bf16_to_float(in.dt_bias[head]);
    const float softplus = fmaxf(y, 0.0f) + log1pf(expf(-fabsf(y)));
    const float decay = expf(-expf(bf16_to_float(in.a_log[head])) * softplus);
    const float beta = 1.0f / (1.0f + expf(-in.b[head]));

    // A block has a multiple of 32 threads. Those without a column only take part in the sums.
    const bool has_column = v < value_dim;
    const std::size_t i = head * value_dim + v;
    memory += head * key_dim * value_dim + v;
    float found = 0;
    if (has_column) {
        float with_key = 0, with_query = 0;
        for (std::size_t k = 0; k < key_dim; ++k) {
            const float s = memory[k * value_dim];
            with_key += s * key[k];
            with_query += s * query[k];
        }
        const float delta = (in.value[i] - decay * with_key) * beta;
        found = decay * with_query + key_times_query * delta;
        // The table of one head is 64 KB in the 27B. It should still be in the cluster's own cache,
        // which has 128 KB.
        for (std::size_t k = 0; k < key_dim; ++k) {
            memory[k * value_dim] = decay * memory[k * value_dim] + key[k] * delta;
        }
    }

    // See head_norm_kernel and silu_gate_kernel.
    const float mean = block_sum(found * found, sums) / static_cast<float>(value_dim);
    if (has_column) {
        const float normed = found * rsqrtf(mean + norm_eps) * bf16_to_float(in.norm_weight[v]);
        out[i] = silu(in.gate[i]) * normed;
    }
}

}  // namespace

void conv_silu_simple(const KernelArgs& args, cudaStream_t stream) {
    const auto& history = args.tensors[2].shape;
    require(history.size() == 2 && args.tensors[2].count() > 0,
            "conv_silu: history must be [earlier tokens, channels]");
    const std::size_t earlier = history[0], channels = history[1];
    require(args.tensors[0].count() == channels && args.tensors[3].count() == channels,
            "conv_silu: x and out need one number per channel");
    require(args.tensors[1].shape == std::vector<std::size_t>{channels, 1, earlier + 1},
            "conv_silu: weight must be [channels, 1, earlier tokens + 1]");
    conv_silu_kernel<<<blocks_for(channels), kThreadsPerBlock, 0, stream>>>(
        args.data<const float>(0), args.data<const std::uint16_t>(1), args.data<float>(2),
        args.data<float>(3), channels, earlier);
}

void state_step_simple(const KernelArgs& args, cudaStream_t stream) {
    const auto& t = args.tensors;
    const auto& memory = t[0].shape;
    require(memory.size() == 3 && t[0].count() > 0,
            "state_step: memory must be [value heads, key size, value size]");
    const std::size_t heads = memory[0], key_dim = memory[1], value_dim = memory[2];
    require(value_dim <= 1024, "state_step: at most 1024 numbers per value");
    require(t[1].shape.size() == 2 && t[1].count() > 0 && t[1].shape[1] == key_dim &&
                t[2].shape == t[1].shape,
            "state_step: query and key must be [key heads, key size]");
    require(heads % t[1].shape[0] == 0,
            "state_step: every key head must serve the same number of value heads");
    const std::vector<std::size_t> per_value{heads, value_dim};
    require(t[3].shape == per_value && t[9].shape == per_value && t[10].shape == per_value,
            "state_step: value, gate and out must be [value heads, value size]");
    for (const int i : {4, 5, 6, 7}) {
        require(t[i].count() == heads, "state_step: a, b, a_log and dt_bias need one per head");
    }
    require(t[8].count() == value_dim, "state_step: norm_weight needs one number per column");

    const HeadInputs in{.query = args.data<const float>(1),
                        .key = args.data<const float>(2),
                        .value = args.data<const float>(3),
                        .a = args.data<const float>(4),
                        .b = args.data<const float>(5),
                        .gate = args.data<const float>(9),
                        .a_log = args.data<const std::uint16_t>(6),
                        .dt_bias = args.data<const std::uint16_t>(7),
                        .norm_weight = args.data<const std::uint16_t>(8)};
    const std::size_t warps = (value_dim + kWarp - 1) / kWarp;
    const std::size_t shared_bytes = (2 * key_dim + warps) * sizeof(float);
    state_step_kernel<<<static_cast<int>(heads), static_cast<int>(warps * kWarp), shared_bytes,
                        stream>>>(
        args.data<float>(0), in, args.data<float>(10), heads / t[1].shape[0], key_dim, value_dim,
        static_cast<float>(args.numbers[0]), static_cast<float>(args.numbers[1]));
}

}  // namespace llm
