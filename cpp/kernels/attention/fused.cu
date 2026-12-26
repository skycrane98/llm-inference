// All small kernels of an attention layer in three. They calculate the same as attention.cu,
// heads.cu, kv_cache.cu and rms_norm:
//
//   attention_prepare   norm, rotation, and the new token's place in the cache
//   attention_chunks    scores, softmax and mix, separately for each chunk of the tokens so far
//   attention_finish    puts the chunks together, and applies the gate

#include <cuda_fp16.h>

#include "kernels/attention/attention.h"
#include "kernels/linear/linear.h"

namespace llm {
namespace {

constexpr int kMaxSharing = 8;  // query heads that share one key/value head
constexpr int kMaxParts = 8;    // numbers of a head that one thread of a warp handles
constexpr int kWarps = 8;       // of a block in attention_chunks
constexpr float kInfinity = __builtin_huge_valf();

struct PrepareInputs {
    const float *projected, *keys, *values, *frequencies;
    const std::uint16_t *q_norm, *k_norm;
};

// One block handles one query head, or one key/value head. One thread handles one number of it.
__global__ void attention_prepare_kernel(PrepareInputs in, __half* key_cache, __half* value_cache,
                                         float* queries, std::size_t heads, std::size_t max_context,
                                         std::size_t head_dim, std::size_t rotated,
                                         std::size_t position, float eps) {
    extern __shared__ float shared[];
    float *normed = shared, *sums = normed + head_dim;

    const bool is_query = blockIdx.x < heads;
    const std::size_t d = threadIdx.x;
    const std::size_t head = is_query ? blockIdx.x : blockIdx.x - heads;
    // The projection returns the query and the gate of each head side by side: q0 g0 q1 g1 ...
    const float x = is_query ? in.projected[2 * head * head_dim + d] : in.keys[head * head_dim + d];
    const float weight = bf16_to_float(is_query ? in.q_norm[d] : in.k_norm[d]);
    const float mean = block_sum(x * x, sums) / static_cast<float>(head_dim);
    normed[d] = x * rsqrtf(mean + eps) * (1.0f + weight);
    __syncthreads();

    // See rope_kernel. `rotated` is the number of frequencies.
    float result = normed[d];
    if (d < 2 * rotated) {
        const float angle = static_cast<float>(position) * in.frequencies[d % rotated];
        result = result * cosf(angle) +
                 (d < rotated ? -normed[d + rotated] : normed[d - rotated]) * sinf(angle);
    }
    if (is_query) {
        queries[head * head_dim + d] = result;
        return;
    }
    const std::size_t place = (head * max_context + position) * head_dim + d;
    key_cache[place] = __float2half(result);
    value_cache[place] = __float2half(in.values[head * head_dim + d]);
}

// Softmax needs the largest score of all tokens before it can calculate the first share. We do not
// know it while we read the tokens. So we use the largest one so far, and when a larger one comes,
// everything that was added up until then is scaled down. In the end, the result is the same, and
// the keys and values are read only once.
//
// One block handles one key/value head, all query heads that share it, and one chunk of the tokens.
// Each warp takes every 8th token of the chunk, and each thread `parts` numbers of its key and
// value. The result for each chunk and query head is a row of head_dim + 2 numbers: the sum of
// share * value, then the largest score, then the sum of the shares.
__global__ void attention_chunks_kernel(const float* queries, const __half* keys,
                                        const __half* values, float* out, std::size_t chunks,
                                        std::size_t kv_heads, int sharing, std::size_t tokens,
                                        std::size_t max_context, int parts) {
    __shared__ float warp_largest[kMaxSharing][kWarps], warp_total[kMaxSharing][kWarps];
    __shared__ float warp_mixed[kWarps][kMaxParts * kWarp];

    const std::size_t kv_head = blockIdx.x % kv_heads, chunk = blockIdx.x / kv_heads;
    const std::size_t begin = chunk * tokens / chunks, end = (chunk + 1) * tokens / chunks;
    const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp;
    const std::size_t head_dim = parts * kWarp;
    const std::size_t first_head = kv_head * sharing;
    keys += kv_head * max_context * head_dim + lane;
    values += kv_head * max_context * head_dim + lane;

    // Loops up to a fixed number, so that the compiler can unroll them. Only then can these arrays
    // be in registers.
    float query[kMaxSharing][kMaxParts], mixed[kMaxSharing][kMaxParts];
    float largest[kMaxSharing], total[kMaxSharing];
    const float scale = rsqrtf(static_cast<float>(head_dim));
#pragma unroll
    for (int h = 0; h < kMaxSharing; ++h) {
        largest[h] = -kInfinity;
        total[h] = 0;
#pragma unroll
        for (int p = 0; p < kMaxParts; ++p) {
            const bool used = h < sharing && p < parts;
            query[h][p] =
                used ? queries[(first_head + h) * head_dim + p * kWarp + lane] * scale : 0.0f;
            mixed[h][p] = 0;
        }
    }

    for (std::size_t token = begin + warp; token < end; token += kWarps) {
        float key[kMaxParts], value[kMaxParts];
#pragma unroll
        for (int p = 0; p < kMaxParts; ++p) {
            const std::size_t place = token * head_dim + p * kWarp;
            key[p] = p < parts ? __half2float(keys[place]) : 0.0f;
            value[p] = p < parts ? __half2float(values[place]) : 0.0f;
        }
#pragma unroll
        for (int h = 0; h < kMaxSharing; ++h) {
            if (h < sharing) {
                float score = 0;
#pragma unroll
                for (int p = 0; p < kMaxParts; ++p) {
                    score += query[h][p] * key[p];
                }
                score = warp_sum(score);
                const float now_largest = fmaxf(largest[h], score);
                const float shrink = expf(largest[h] - now_largest);  // 1 if it is still the same
                const float share = expf(score - now_largest);
                largest[h] = now_largest;
                total[h] = total[h] * shrink + share;
#pragma unroll
                for (int p = 0; p < kMaxParts; ++p) {
                    mixed[h][p] = mixed[h][p] * shrink + share * value[p];
                }
            }
        }
    }

    // Put the warps together, in the same way.
#pragma unroll
    for (int h = 0; h < kMaxSharing; ++h) {
        if (h < sharing) {
            if (lane == 0) {
                warp_largest[h][warp] = largest[h];
                warp_total[h][warp] = total[h];
            }
            __syncthreads();
            float block_largest = warp_largest[h][0];
            for (int w = 1; w < kWarps; ++w) {
                block_largest = fmaxf(block_largest, warp_largest[h][w]);
            }
            const float shrink = expf(largest[h] - block_largest);  // 0 for a warp without a token
#pragma unroll
            for (int p = 0; p < kMaxParts; ++p) {
                warp_mixed[warp][p * kWarp + lane] = mixed[h][p] * shrink;
            }
            __syncthreads();
            float* row = out + (chunk * kv_heads * sharing + first_head + h) * (head_dim + 2);
            if (threadIdx.x < head_dim) {
                float sum = 0;
                for (int w = 0; w < kWarps; ++w) {
                    sum += warp_mixed[w][threadIdx.x];
                }
                row[threadIdx.x] = sum;
            }
            if (threadIdx.x == 0) {
                float sum = 0;
                for (int w = 0; w < kWarps; ++w) {
                    sum += warp_total[h][w] * expf(warp_largest[h][w] - block_largest);
                }
                row[head_dim] = block_largest;
                row[head_dim + 1] = sum;
            }
            __syncthreads();  // only now may the next head overwrite warp_mixed
        }
    }
}

// One block handles one query head, and one thread one number of it.
__global__ void attention_finish_kernel(const float* in, const float* projected, float* out,
                                        std::size_t chunks, std::size_t heads,
                                        std::size_t head_dim) {
    const std::size_t head = blockIdx.x, d = threadIdx.x;
    const std::size_t next_chunk = heads * (head_dim + 2);
    in += head * (head_dim + 2);

    float largest = in[head_dim];
    for (std::size_t c = 1; c < chunks; ++c) {
        largest = fmaxf(largest, in[c * next_chunk + head_dim]);
    }
    float mixed = 0, total = 0;
    for (std::size_t c = 0; c < chunks; ++c) {
        const float* row = in + c * next_chunk;
        const float shrink = expf(row[head_dim] - largest);
        mixed += row[d] * shrink;
        total += row[head_dim + 1] * shrink;
    }
    const float gate = projected[(2 * head + 1) * head_dim + d];
    out[head * head_dim + d] = mixed / total / (1.0f + expf(-gate));
}

void check_head_size(std::size_t head_dim) {
    require(head_dim > 0 && head_dim % kWarp == 0 && head_dim <= kMaxParts * kWarp,
            "attention: the head size must be a multiple of 32, and at most 256");
}

}  // namespace

void attention_prepare_simple(const KernelArgs& args, cudaStream_t stream) {
    const auto& t = args.tensors;
    const auto &cache = t[6].shape, &queries = t[8].shape;
    require(cache.size() == 3 && t[6].count() > 0 && t[7].shape == cache,
            "attention_prepare: both caches must be [heads, max context, head size]");
    const std::size_t kv_heads = cache[0], max_context = cache[1], head_dim = cache[2];
    check_head_size(head_dim);
    require(queries.size() == 2 && queries[0] > 0 && queries[1] == head_dim,
            "attention_prepare: queries must be [heads, head size]");
    const std::vector<std::size_t> per_key{kv_heads, head_dim};
    require(t[0].count() == 2 * queries[0] * head_dim,
            "attention_prepare: projected needs a query and a gate for each head");
    require(t[1].shape == per_key && t[2].shape == per_key,
            "attention_prepare: keys and values must be [key/value heads, head size]");
    require(t[3].count() == head_dim && t[4].count() == head_dim,
            "attention_prepare: a norm needs one number per column");
    const std::size_t rotated = t[5].count();
    require(rotated > 0 && 2 * rotated <= head_dim,
            "attention_prepare: needs 1 to head size / 2 frequencies");
    require(args.numbers[0] >= 0 && args.numbers[0] < static_cast<double>(max_context),
            "attention_prepare: the position is outside of the context");

    const PrepareInputs in{.projected = args.data<const float>(0),
                           .keys = args.data<const float>(1),
                           .values = args.data<const float>(2),
                           .frequencies = args.data<const float>(5),
                           .q_norm = args.data<const std::uint16_t>(3),
                           .k_norm = args.data<const std::uint16_t>(4)};
    const std::size_t shared_bytes = (head_dim + head_dim / kWarp) * sizeof(float);
    attention_prepare_kernel<<<static_cast<int>(queries[0] + kv_heads), static_cast<int>(head_dim),
                               shared_bytes, stream>>>(
        in, args.data<__half>(6), args.data<__half>(7), args.data<float>(8), queries[0],
        max_context, head_dim, rotated, static_cast<std::size_t>(args.numbers[0]),
        static_cast<float>(args.numbers[1]));
}

void attention_chunks_simple(const KernelArgs& args, cudaStream_t stream) {
    const auto &queries = args.tensors[0].shape, &cache = args.tensors[1].shape;
    const auto& out = args.tensors[3].shape;
    require(cache.size() == 3 && args.tensors[1].count() > 0 && args.tensors[2].shape == cache,
            "attention_chunks: both caches must be [heads, max context, head size]");
    const std::size_t kv_heads = cache[0], max_context = cache[1], head_dim = cache[2];
    check_head_size(head_dim);
    require(queries.size() == 2 && queries[0] > 0 && queries[1] == head_dim &&
                queries[0] % kv_heads == 0 && queries[0] / kv_heads <= kMaxSharing,
            "attention_chunks: 1 to 8 query heads must share each key/value head");
    require(args.numbers[0] >= 1 && args.numbers[0] <= static_cast<double>(max_context),
            "attention_chunks: tokens must be between 1 and the size of the cache");
    const auto tokens = static_cast<std::size_t>(args.numbers[0]);
    require(out.size() == 3 && out[0] > 0 && out[1] == queries[0] && out[2] == head_dim + 2,
            "attention_chunks: out must be [chunks, heads, head size + 2]");
    require(out[0] <= tokens, "attention_chunks: a chunk needs at least one token");

    attention_chunks_kernel<<<static_cast<int>(out[0] * kv_heads), static_cast<int>(kWarps * kWarp),
                              0, stream>>>(args.data<const float>(0), args.data<const __half>(1),
                                           args.data<const __half>(2), args.data<float>(3), out[0],
                                           kv_heads, static_cast<int>(queries[0] / kv_heads),
                                           tokens, max_context, static_cast<int>(head_dim / kWarp));
}

void attention_finish_simple(const KernelArgs& args, cudaStream_t stream) {
    const auto &in = args.tensors[0].shape, &out = args.tensors[2].shape;
    require(out.size() == 2 && args.tensors[2].count() > 0,
            "attention_finish: out must be [heads, head size]");
    const std::size_t heads = out[0], head_dim = out[1];
    check_head_size(head_dim);
    require(in.size() == 3 && in[0] > 0 && in[1] == heads && in[2] == head_dim + 2,
            "attention_finish: chunks must be [chunks, heads, head size + 2]");
    require(args.tensors[1].count() == 2 * heads * head_dim,
            "attention_finish: projected needs a query and a gate for each head");
    attention_finish_kernel<<<static_cast<int>(heads), static_cast<int>(head_dim), 0, stream>>>(
        args.data<const float>(0), args.data<const float>(1), args.data<float>(2), in[0], heads,
        head_dim);
}

}  // namespace llm
