// The two DeltaNet kernels of deltanet/fused.cu, for many tokens at once.

#include "kernels/linear/linear.h"
#include "kernels/prefill/prefill.h"
#include "runtime/gpu.h"

namespace llm {
namespace {

__device__ float silu(float x) { return x / (1.0f + expf(-x)); }

// One thread calculates one channel of one token. The inputs of the tokens before it are in x, or
// for the first tokens in the history.
__global__ void conv_silu_batch_kernel(const float* x, const std::uint16_t* weight,
                                       const float* history, float* out, std::size_t tokens,
                                       std::size_t width, std::size_t channels,
                                       std::size_t earlier) {
    const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i >= tokens * channels) {
        return;
    }
    const std::size_t token = i / channels, channel = i % channels;
    weight += channel * (earlier + 1);
    float sum = 0;
    for (std::size_t e = 0; e <= earlier; ++e) {
        // The input of the token `earlier - e` places before this one.
        const std::size_t place = token + e;
        const float input = place < earlier ? history[place * channels + channel]
                                            : x[(place - earlier) * width + channel];
        sum += bf16_to_float(weight[e]) * input;
    }
    out[i] = silu(sum);
}

// The last inputs become the new history. One thread per channel.
__global__ void conv_history_kernel(const float* x, float* history, std::size_t tokens,
                                    std::size_t width, std::size_t channels, std::size_t earlier) {
    const std::size_t channel = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (channel >= channels) {
        return;
    }
    for (std::size_t e = 0; e < earlier; ++e) {  // in this order, no number is needed later
        const std::size_t place = tokens + e;
        history[e * channels + channel] = place < earlier ? history[place * channels + channel]
                                                          : x[(place - earlier) * width + channel];
    }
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

struct Sizes {
    std::size_t tokens, width, channels, heads, sharing, key_dim, value_dim;
};

// state_step for one token after the other. Every token needs the table that the one before it left
// behind, so this cannot be done at the same time. But the table of a head stays in shared memory
// until all tokens are finished. See state_step_kernel for the formulas.
//
// `active` is [tokens, query keys, key keys, values], and `projected` is [tokens, width], where z,
// a and b follow after the channels of the convolution.
__global__ void state_steps_kernel(float* memory, const float* active, const float* projected,
                                   const std::uint16_t* a_log, const std::uint16_t* dt_bias,
                                   const std::uint16_t* norm_weight, float* out, Sizes n,
                                   float l2_eps, float norm_eps) {
    extern __shared__ float shared[];
    float *table = shared, *key = table + n.key_dim * n.value_dim, *query = key + n.key_dim,
          *sums = query + n.key_dim;

    const std::size_t head = blockIdx.x, v = threadIdx.x;
    const std::size_t values = n.heads * n.value_dim, keys = n.heads / n.sharing * n.key_dim;
    const std::size_t key_start = head / n.sharing * n.key_dim;
    const bool has_column = v < n.value_dim;
    memory += head * n.key_dim * n.value_dim;
    if (has_column) {
        for (std::size_t k = 0; k < n.key_dim; ++k) {
            table[k * n.value_dim + v] = memory[k * n.value_dim + v];
        }
    }
    const float head_a_log = expf(bf16_to_float(a_log[head]));
    const float head_dt_bias = bf16_to_float(dt_bias[head]);
    const float weight = has_column ? bf16_to_float(norm_weight[v]) : 0.0f;
    const float query_scale = rsqrtf(static_cast<float>(n.key_dim));

    for (std::size_t token = 0; token < n.tokens; ++token) {
        const float* token_active = active + token * n.channels;
        const float* z = projected + token * n.width + n.channels;
        load_unit(token_active + key_start, query, n.key_dim, l2_eps, query_scale, sums);
        load_unit(token_active + keys + key_start, key, n.key_dim, l2_eps, 1.0f, sums);
        float key_times_query = 0;
        for (std::size_t k = v; k < n.key_dim; k += blockDim.x) {
            key_times_query += key[k] * query[k];
        }
        key_times_query = block_sum(key_times_query, sums);

        const float y = z[values + head] + head_dt_bias;
        const float softplus = fmaxf(y, 0.0f) + log1pf(expf(-fabsf(y)));
        const float decay = expf(-head_a_log * softplus);
        const float beta = 1.0f / (1.0f + expf(-z[values + n.heads + head]));

        const std::size_t i = head * n.value_dim + v;
        float found = 0;
        if (has_column) {
            float with_key = 0, with_query = 0;
            for (std::size_t k = 0; k < n.key_dim; ++k) {
                const float s = table[k * n.value_dim + v];
                with_key += s * key[k];
                with_query += s * query[k];
            }
            const float delta = (token_active[2 * keys + i] - decay * with_key) * beta;
            found = decay * with_query + key_times_query * delta;
            for (std::size_t k = 0; k < n.key_dim; ++k) {
                float& s = table[k * n.value_dim + v];
                s = decay * s + key[k] * delta;
            }
        }
        const float mean = block_sum(found * found, sums) / static_cast<float>(n.value_dim);
        if (has_column) {
            out[token * values + i] = silu(z[i]) * (found * rsqrtf(mean + norm_eps) * weight);
        }
    }

    if (has_column) {
        for (std::size_t k = 0; k < n.key_dim; ++k) {
            memory[k * n.value_dim + v] = table[k * n.value_dim + v];
        }
    }
}

}  // namespace

void conv_silu_batch_simple(const KernelArgs& args, cudaStream_t stream) {
    const auto &x = args.tensors[0].shape, &history = args.tensors[2].shape;
    require(history.size() == 2 && args.tensors[2].count() > 0,
            "conv_silu_batch: history must be [earlier tokens, channels]");
    const std::size_t earlier = history[0], channels = history[1];
    require(x.size() == 2 && x[0] > 0 && x[1] >= channels,
            "conv_silu_batch: x must be [tokens, channels or more]");
    require(args.tensors[1].shape == std::vector<std::size_t>{channels, 1, earlier + 1},
            "conv_silu_batch: weight must be [channels, 1, earlier tokens + 1]");
    require(args.tensors[3].shape == std::vector<std::size_t>{x[0], channels},
            "conv_silu_batch: out must be [tokens, channels]");
    conv_silu_batch_kernel<<<blocks_for(x[0] * channels), kThreadsPerBlock, 0, stream>>>(
        args.data<const float>(0), args.data<const std::uint16_t>(1), args.data<const float>(2),
        args.data<float>(3), x[0], x[1], channels, earlier);
    conv_history_kernel<<<blocks_for(channels), kThreadsPerBlock, 0, stream>>>(
        args.data<const float>(0), args.data<float>(2), x[0], x[1], channels, earlier);
}

void state_steps_simple(const KernelArgs& args, cudaStream_t stream) {
    const auto& t = args.tensors;
    const auto &memory = t[0].shape, &active = t[1].shape, &projected = t[2].shape;
    require(memory.size() == 3 && t[0].count() > 0,
            "state_steps: memory must be [value heads, key size, value size]");
    const std::size_t heads = memory[0], key_dim = memory[1], value_dim = memory[2];
    const std::size_t values = heads * value_dim;
    require(value_dim <= 1024, "state_steps: at most 1024 numbers per value");
    require(active.size() == 2 && active[0] > 0 && active[1] > values,
            "state_steps: active must be [tokens, queries, keys and values]");
    const std::size_t both = active[1] - values;  // queries and keys
    require(both % (2 * key_dim) == 0 && heads % (both / (2 * key_dim)) == 0,
            "state_steps: every key head must serve the same number of value heads");
    require(projected.size() == 2 && projected[0] == active[0] &&
                projected[1] == active[1] + values + 2 * heads,
            "state_steps: projected must be [tokens, channels, z, a and b]");
    require(t[3].count() == heads && t[4].count() == heads,
            "state_steps: a_log and dt_bias need one number per head");
    require(t[5].count() == value_dim, "state_steps: norm_weight needs one number per column");
    require(t[6].shape == std::vector<std::size_t>{active[0], values},
            "state_steps: out must be [tokens, values]");

    const Sizes sizes{.tokens = active[0],
                      .width = projected[1],
                      .channels = active[1],
                      .heads = heads,
                      .sharing = heads / (both / (2 * key_dim)),
                      .key_dim = key_dim,
                      .value_dim = value_dim};
    const std::size_t warps = (value_dim + kWarp - 1) / kWarp;
    const std::size_t shared_bytes = (key_dim * value_dim + 2 * key_dim + warps) * sizeof(float);
    // More than the 48 KB that a block gets without asking.
    check(cudaFuncSetAttribute(state_steps_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(shared_bytes)),
          "reserve shared memory for state_steps");
    state_steps_kernel<<<static_cast<int>(heads), static_cast<int>(warps * kWarp), shared_bytes,
                         stream>>>(
        args.data<float>(0), args.data<const float>(1), args.data<const float>(2),
        args.data<const std::uint16_t>(3), args.data<const std::uint16_t>(4),
        args.data<const std::uint16_t>(5), args.data<float>(6), sizes,
        static_cast<float>(args.numbers[0]), static_cast<float>(args.numbers[1]));
}

}  // namespace llm
