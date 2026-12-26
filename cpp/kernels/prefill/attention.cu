// The attention kernels of attention/fused.cu, for many tokens at once.

#include <cuda_fp16.h>

#include "kernels/linear/linear.h"
#include "kernels/prefill/prefill.h"

namespace llm {
namespace {

constexpr int kMaxSharing = 8;  // query heads that share one key/value head
constexpr int kWarps = 8;       // of a block in attention_batch, one prompt token for each
constexpr int kPiece = 32;      // tokens of the cache that are in shared memory at the same time
constexpr float kInfinity = __builtin_huge_valf();

struct PrepareSizes {
    std::size_t width, heads, kv_heads, max_context, head_dim, rotated, position;
};

// See attention_prepare_kernel. One block handles one head of one token. A row of `projected` holds
// the queries and gates (q0 g0 q1 g1 ...), then the keys, then the values.
__global__ void attention_prepare_batch_kernel(const float* projected, const std::uint16_t* q_norm,
                                               const std::uint16_t* k_norm,
                                               const float* frequencies, __half* key_cache,
                                               __half* value_cache, float* queries, PrepareSizes n,
                                               float eps) {
    extern __shared__ float shared[];
    float *normed = shared, *sums = normed + n.head_dim;

    const std::size_t all_heads = n.heads + n.kv_heads, d = threadIdx.x;
    const std::size_t token = blockIdx.x / all_heads, index = blockIdx.x % all_heads;
    const bool is_query = index < n.heads;
    const std::size_t head = is_query ? index : index - n.heads;
    const float* row = projected + token * n.width;
    const float* keys = row + 2 * n.heads * n.head_dim;
    const float* values = keys + n.kv_heads * n.head_dim;

    const float x = is_query ? row[2 * head * n.head_dim + d] : keys[head * n.head_dim + d];
    const float weight = bf16_to_float(is_query ? q_norm[d] : k_norm[d]);
    const float mean = block_sum(x * x, sums) / static_cast<float>(n.head_dim);
    normed[d] = x * rsqrtf(mean + eps) * (1.0f + weight);
    __syncthreads();

    float result = normed[d];
    if (d < 2 * n.rotated) {
        const float angle = static_cast<float>(n.position + token) * frequencies[d % n.rotated];
        result = result * cosf(angle) +
                 (d < n.rotated ? -normed[d + n.rotated] : normed[d - n.rotated]) * sinf(angle);
    }
    if (is_query) {
        queries[(token * n.heads + head) * n.head_dim + d] = result;
        return;
    }
    const std::size_t place = (head * n.max_context + n.position + token) * n.head_dim + d;
    key_cache[place] = __float2half(result);
    value_cache[place] = __float2half(values[head * n.head_dim + d]);
}

struct AttentionSizes {
    std::size_t tokens, width, kv_heads, sharing, max_context, position;
};

// Loads the numbers of one thread: kParts neighbours of a key or value.
template <int kParts>
__device__ void load(float (&to)[kParts], const __half* from) {
    if constexpr (kParts == 8) {  // all with one instruction
        const uint4 four = *reinterpret_cast<const uint4*>(from);
        const unsigned words[4] = {four.x, four.y, four.z, four.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 pair = __half22float2(*reinterpret_cast<const __half2*>(&words[i]));
            to[2 * i] = pair.x;
            to[2 * i + 1] = pair.y;
        }
    } else {
#pragma unroll
        for (int i = 0; i < kParts; ++i) {
            to[i] = __half2float(from[i]);
        }
    }
}

// Attention of many prompt tokens. A block handles one key/value head, all query heads that share
// it, and 8 tokens, one for each warp. It goes through the cache in pieces of 32 tokens. All 8
// tokens use the same piece, so it is read from the GPU's memory only once.
//
// A token may only look at the tokens before it, and at itself. So each warp stops at another
// place. The running softmax is explained in attention_chunks_kernel.
template <int kParts>
__global__ void attention_batch_kernel(const float* queries, const __half* keys,
                                       const __half* values, const float* projected, float* out,
                                       AttentionSizes n) {
    constexpr int kHeadDim = kParts * static_cast<int>(kWarp);
    __shared__ __align__(16) __half piece_keys[kPiece][kHeadDim], piece_values[kPiece][kHeadDim];

    const std::size_t kv_head = blockIdx.x % n.kv_heads;
    const std::size_t first_token = blockIdx.x / n.kv_heads * kWarps;
    const std::size_t warp = threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    const std::size_t token = first_token + warp;
    const std::size_t heads = n.kv_heads * n.sharing, first_head = kv_head * n.sharing;
    // How many tokens of the cache this warp may see, and how many the last warp may see.
    const std::size_t visible = token < n.tokens ? n.position + token + 1 : 0;
    const std::size_t end = n.position + min(first_token + kWarps, n.tokens);
    keys += kv_head * n.max_context * kHeadDim;
    values += kv_head * n.max_context * kHeadDim;

    float query[kMaxSharing][kParts], mixed[kMaxSharing][kParts];
    float largest[kMaxSharing], total[kMaxSharing];
    const float scale = rsqrtf(static_cast<float>(kHeadDim));
#pragma unroll
    for (int h = 0; h < kMaxSharing; ++h) {
        largest[h] = -kInfinity;
        total[h] = 0;
        const bool used = visible > 0 && h < static_cast<int>(n.sharing);
#pragma unroll
        for (int p = 0; p < kParts; ++p) {
            const std::size_t place =
                (token * heads + first_head + h) * kHeadDim + lane * kParts + p;
            query[h][p] = used ? queries[place] * scale : 0.0f;
            mixed[h][p] = 0;
        }
    }

    for (std::size_t start = 0; start < end; start += kPiece) {
        const int count = static_cast<int>(min(end - start, std::size_t{kPiece}));
        // 16 bytes at once. The piece has kPiece * kHeadDim / 8 of them.
        const auto* from_keys = reinterpret_cast<const uint4*>(keys + start * kHeadDim);
        const auto* from_values = reinterpret_cast<const uint4*>(values + start * kHeadDim);
        for (int i = threadIdx.x; i < count * kHeadDim / 8; i += blockDim.x) {
            reinterpret_cast<uint4*>(piece_keys)[i] = from_keys[i];
            reinterpret_cast<uint4*>(piece_values)[i] = from_values[i];
        }
        __syncthreads();
        for (int i = 0; i < count && start + i < visible; ++i) {
            float key[kParts], value[kParts];
            load<kParts>(key, &piece_keys[i][lane * kParts]);
            load<kParts>(value, &piece_values[i][lane * kParts]);
#pragma unroll
            for (int h = 0; h < kMaxSharing; ++h) {
                if (h < static_cast<int>(n.sharing)) {
                    float score = 0;
#pragma unroll
                    for (int p = 0; p < kParts; ++p) {
                        score += query[h][p] * key[p];
                    }
                    score = warp_sum(score);
                    const float now_largest = fmaxf(largest[h], score);
                    const float shrink = expf(largest[h] - now_largest);
                    const float share = expf(score - now_largest);
                    largest[h] = now_largest;
                    total[h] = total[h] * shrink + share;
#pragma unroll
                    for (int p = 0; p < kParts; ++p) {
                        mixed[h][p] = mixed[h][p] * shrink + share * value[p];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (visible == 0) {
        return;
    }
#pragma unroll
    for (int h = 0; h < kMaxSharing; ++h) {
        if (h < static_cast<int>(n.sharing)) {
            const std::size_t head = first_head + h;
            const float* gate = projected + token * n.width + (2 * head + 1) * kHeadDim;
#pragma unroll
            for (int p = 0; p < kParts; ++p) {
                const int d = lane * kParts + p;
                out[(token * heads + head) * kHeadDim + d] =
                    mixed[h][p] / total[h] / (1.0f + expf(-gate[d]));
            }
        }
    }
}

}  // namespace

void attention_prepare_batch_simple(const KernelArgs& args, cudaStream_t stream) {
    const auto& t = args.tensors;
    const auto &projected = t[0].shape, &cache = t[4].shape, &queries = t[6].shape;
    require(cache.size() == 3 && t[4].count() > 0 && t[5].shape == cache,
            "attention_prepare_batch: both caches must be [heads, max context, head size]");
    const std::size_t kv_heads = cache[0], max_context = cache[1], head_dim = cache[2];
    require(head_dim % kWarp == 0 && head_dim <= 1024,
            "attention_prepare_batch: the head size must be a multiple of 32");
    require(queries.size() == 3 && queries[0] > 0 && queries[1] > 0 && queries[2] == head_dim,
            "attention_prepare_batch: queries must be [tokens, heads, head size]");
    const std::size_t tokens = queries[0], heads = queries[1];
    require(projected == std::vector<std::size_t>{tokens, 2 * (heads + kv_heads) * head_dim},
            "attention_prepare_batch: projected must be [tokens, queries, gates, keys, values]");
    require(t[1].count() == head_dim && t[2].count() == head_dim,
            "attention_prepare_batch: a norm needs one number per column");
    const std::size_t rotated = t[3].count();
    require(rotated > 0 && 2 * rotated <= head_dim,
            "attention_prepare_batch: needs 1 to head size / 2 frequencies");
    require(args.numbers[0] >= 0 &&
                args.numbers[0] + static_cast<double>(tokens) <= static_cast<double>(max_context),
            "attention_prepare_batch: the tokens do not fit into the context");
    const PrepareSizes sizes{.width = projected[1],
                             .heads = heads,
                             .kv_heads = kv_heads,
                             .max_context = max_context,
                             .head_dim = head_dim,
                             .rotated = rotated,
                             .position = static_cast<std::size_t>(args.numbers[0])};
    const std::size_t shared_bytes = (head_dim + head_dim / kWarp) * sizeof(float);
    attention_prepare_batch_kernel<<<static_cast<int>(tokens * (heads + kv_heads)),
                                     static_cast<int>(head_dim), shared_bytes, stream>>>(
        args.data<const float>(0), args.data<const std::uint16_t>(1),
        args.data<const std::uint16_t>(2), args.data<const float>(3), args.data<__half>(4),
        args.data<__half>(5), args.data<float>(6), sizes, static_cast<float>(args.numbers[1]));
}

void attention_batch_simple(const KernelArgs& args, cudaStream_t stream) {
    const auto& t = args.tensors;
    const auto &queries = t[0].shape, &cache = t[1].shape;
    require(cache.size() == 3 && t[1].count() > 0 && t[2].shape == cache,
            "attention_batch: both caches must be [heads, max context, head size]");
    const std::size_t kv_heads = cache[0], max_context = cache[1], head_dim = cache[2];
    require(queries.size() == 3 && queries[0] > 0 && queries[1] > 0 && queries[2] == head_dim &&
                queries[1] % kv_heads == 0 && queries[1] / kv_heads <= kMaxSharing,
            "attention_batch: 1 to 8 query heads must share each key/value head");
    const std::size_t tokens = queries[0], heads = queries[1];
    require(
        t[3].shape.size() == 2 && t[3].shape[0] == tokens && t[3].shape[1] >= 2 * heads * head_dim,
        "attention_batch: projected must be [tokens, queries and gates, ...]");
    require(t[4].shape == std::vector<std::size_t>{tokens, heads * head_dim},
            "attention_batch: out must be [tokens, heads * head size]");
    require(args.numbers[0] >= 0 &&
                args.numbers[0] + static_cast<double>(tokens) <= static_cast<double>(max_context),
            "attention_batch: the tokens do not fit into the context");
    const AttentionSizes sizes{.tokens = tokens,
                               .width = t[3].shape[1],
                               .kv_heads = kv_heads,
                               .sharing = heads / kv_heads,
                               .max_context = max_context,
                               .position = static_cast<std::size_t>(args.numbers[0])};
    const auto start = [&](auto* kernel) {
        kernel<<<static_cast<int>((tokens + kWarps - 1) / kWarps * kv_heads),
                 static_cast<int>(kWarps * kWarp), 0, stream>>>(
            args.data<const float>(0), args.data<const __half>(1), args.data<const __half>(2),
            args.data<const float>(3), args.data<float>(4), sizes);
    };
    switch (head_dim) {
        case 32:
            return start(attention_batch_kernel<1>);
        case 64:
            return start(attention_batch_kernel<2>);
        case 128:
            return start(attention_batch_kernel<4>);
        case 256:
            return start(attention_batch_kernel<8>);
        default:
            require(false, "attention_batch: the head size must be 32, 64, 128 or 256");
    }
}

}  // namespace llm
