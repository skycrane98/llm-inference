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
    if constexpr (kParts % 8 == 0) {  // 8 with one instruction
#pragma unroll
        for (int k = 0; k < kParts; k += 8) {
            const uint4 four = *reinterpret_cast<const uint4*>(from + k);
            const unsigned words[4] = {four.x, four.y, four.z, four.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 pair = __half22float2(*reinterpret_cast<const __half2*>(&words[i]));
                to[k + 2 * i] = pair.x;
                to[k + 2 * i + 1] = pair.y;
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < kParts; ++i) {
            to[i] = __half2float(from[i]);
        }
    }
}

// Loads one number for each query head, 4 with one instruction. There is always room for 8.
template <int kCount>
__device__ void load_floats(float (&to)[8], const float* from) {
#pragma unroll
    for (int i = 0; i < kCount; i += 4) {
        const float4 four = *reinterpret_cast<const float4*>(from + i);
        to[i] = four.x;
        to[i + 1] = four.y;
        to[i + 2] = four.z;
        to[i + 3] = four.w;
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

constexpr int kTokenThreads = 16;  // of a block in attention_tiles, for one prompt token
constexpr int kSeen = 128;         // tokens of the cache that are handled together
constexpr int kSeenPart = kSeen / kTokenThreads;
constexpr int kSlice = 32;  // numbers per key, or tokens of the cache, in shared memory at once

// The sum or maximum over the 16 threads of a prompt token.
template <typename Combine>
__device__ float over_token(float x, Combine combine) {
#pragma unroll
    for (int distance = 1; distance < kTokenThreads; distance *= 2) {
        x = combine(x, __shfl_xor_sync(0xffffffff, x, distance));
    }
    return x;
}

// The same as attention_batch_kernel, but as two matrix products.
//
// There, a thread has a few numbers of each key, so every single score is a sum over 32 threads.
// Here, a thread calculates the scores of 8 tokens of the cache alone, from the first number of
// the keys to the last. Then the scores of 128 tokens become shares. Only for this, the threads of
// a prompt token must exchange numbers. After that, each thread mixes a few columns of the values,
// again alone.
//
// Hidden tokens get the share 0. If a value there is infinite in FP16, 0 * infinity is NaN, unlike
// in attention_batch_kernel. Then the prompt is broken anyway.
//
// A block handles one key/value head and 8 prompt tokens. Each token has 16 threads, and each
// thread handles all query heads of its token. kSharing may be larger than the real number of
// query heads. Then the queries of the others are 0, and their results are not stored.
template <int kSharing, int kParts>
__global__ void attention_tiles_kernel(const float* queries, const __half* keys,
                                       const __half* values, const float* projected, float* out,
                                       AttentionSizes n) {
    constexpr int kHeadDim = kParts * kTokenThreads;
    // First for slices of the queries and keys, then for slices of the values.
    __shared__ __align__(16) unsigned char slices[kSlice * 512];
    auto* slice_queries = reinterpret_cast<float (*)[kWarps][8]>(slices);
    auto* slice_keys = reinterpret_cast<__half(*)[kSeen]>(slices + sizeof(float) * kSlice * 64);
    auto* slice_values = reinterpret_cast<__half(*)[kHeadDim]>(slices);
    __shared__ __align__(16) float shares[kSeen][kWarps][8];

    const std::size_t kv_head = blockIdx.x % n.kv_heads;
    const std::size_t first_token = blockIdx.x / n.kv_heads * kWarps;
    const int thread = threadIdx.x;
    const int my_token = thread / kTokenThreads, part = thread % kTokenThreads;
    const std::size_t token = first_token + my_token;
    const std::size_t heads = n.kv_heads * n.sharing, first_head = kv_head * n.sharing;
    // How many tokens of the cache this thread's token may see, and how many the last one may see.
    const std::size_t visible = token < n.tokens ? n.position + token + 1 : 0;
    const std::size_t end = n.position + min(first_token + kWarps, n.tokens);
    keys += kv_head * n.max_context * kHeadDim;
    values += kv_head * n.max_context * kHeadDim;
    const uint4 zeros = make_uint4(0, 0, 0, 0);

    float mixed[kSharing][kParts], largest[kSharing], total[kSharing];
#pragma unroll
    for (int h = 0; h < kSharing; ++h) {
        largest[h] = -kInfinity;
        total[h] = 0;
#pragma unroll
        for (int p = 0; p < kParts; ++p) {
            mixed[h][p] = 0;
        }
    }
    const float scale = rsqrtf(static_cast<float>(kHeadDim));

    for (std::size_t start = 0; start < end; start += kSeen) {
        float scores[kSharing][kSeenPart];
#pragma unroll
        for (int h = 0; h < kSharing; ++h) {
#pragma unroll
            for (int s = 0; s < kSeenPart; ++s) {
                scores[h][s] = 0;
            }
        }
        for (int first = 0; first < kHeadDim; first += kSlice) {
            // Both slices are turned: neighbours in shared memory are different query heads, or
            // different tokens of the cache. So a thread loads all it needs with few instructions.
            for (int i = thread; i < kWarps * kSharing * kSlice / 4; i += blockDim.x) {
                const int row = i / (kSlice / 4), d = i % (kSlice / 4) * 4;
                const std::size_t t = first_token + row / kSharing, h = row % kSharing;
                float4 four = make_float4(0, 0, 0, 0);
                if (t < n.tokens && h < n.sharing) {
                    four = *reinterpret_cast<const float4*>(
                        &queries[(t * heads + first_head + h) * kHeadDim + first + d]);
                }
                slice_queries[d][row / kSharing][h] = four.x;
                slice_queries[d + 1][row / kSharing][h] = four.y;
                slice_queries[d + 2][row / kSharing][h] = four.z;
                slice_queries[d + 3][row / kSharing][h] = four.w;
            }
            for (int i = thread; i < kSeen * kSlice / 8; i += blockDim.x) {
                const int s = i / (kSlice / 8), d = i % (kSlice / 8) * 8;
                const uint4 eight =
                    start + s < end
                        ? *reinterpret_cast<const uint4*>(&keys[(start + s) * kHeadDim + first + d])
                        : zeros;
                const auto* numbers = reinterpret_cast<const __half*>(&eight);
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    slice_keys[d + k][s] = numbers[k];
                }
            }
            __syncthreads();
#pragma unroll 4
            for (int d = 0; d < kSlice; ++d) {
                float query[8], key[kSeenPart];
                load_floats<kSharing>(query, slice_queries[d][my_token]);
                load<kSeenPart>(key, &slice_keys[d][part * kSeenPart]);
#pragma unroll
                for (int h = 0; h < kSharing; ++h) {
#pragma unroll
                    for (int s = 0; s < kSeenPart; ++s) {
                        scores[h][s] += query[h] * key[s];
                    }
                }
            }
            __syncthreads();
        }

        // The running softmax, as in attention_chunks_kernel, but for 128 tokens at once.
#pragma unroll
        for (int h = 0; h < kSharing; ++h) {
            float now_largest = -kInfinity;
#pragma unroll
            for (int s = 0; s < kSeenPart; ++s) {
                const bool hidden = start + part * kSeenPart + s >= visible;
                scores[h][s] = hidden ? -kInfinity : scores[h][s] * scale;
                now_largest = fmaxf(now_largest, scores[h][s]);
            }
            now_largest = over_token(now_largest, [](float a, float b) { return fmaxf(a, b); });
            now_largest = fmaxf(now_largest, largest[h]);
            const float shrink = expf(largest[h] - now_largest);
            largest[h] = now_largest;
            float sum = 0;
#pragma unroll
            for (int s = 0; s < kSeenPart; ++s) {
                const float share = expf(scores[h][s] - now_largest);
                shares[part * kSeenPart + s][my_token][h] = share;
                sum += share;
            }
            sum = over_token(sum, [](float a, float b) { return a + b; });
            total[h] = total[h] * shrink + sum;
#pragma unroll
            for (int p = 0; p < kParts; ++p) {
                mixed[h][p] *= shrink;
            }
        }
        __syncthreads();

        for (int first = 0; first < kSeen && start + first < end; first += kSlice) {
            for (int i = thread; i < kSlice * kHeadDim / 8; i += blockDim.x) {
                const std::size_t s = start + first + i / (kHeadDim / 8);
                reinterpret_cast<uint4*>(slice_values)[i] =
                    s < end
                        ? reinterpret_cast<const uint4*>(values + s * kHeadDim)[i % (kHeadDim / 8)]
                        : zeros;
            }
            __syncthreads();
#pragma unroll 4
            for (int s = 0; s < kSlice; ++s) {
                float share[8], value[kParts];
                load_floats<kSharing>(share, shares[first + s][my_token]);
                load<kParts>(value, &slice_values[s][part * kParts]);
#pragma unroll
                for (int h = 0; h < kSharing; ++h) {
#pragma unroll
                    for (int p = 0; p < kParts; ++p) {
                        mixed[h][p] += share[h] * value[p];
                    }
                }
            }
            __syncthreads();
        }
    }

    if (visible == 0) {
        return;
    }
#pragma unroll
    for (int h = 0; h < kSharing; ++h) {
        if (h < static_cast<int>(n.sharing)) {
            const std::size_t head = first_head + h;
            const float* gate = projected + token * n.width + (2 * head + 1) * kHeadDim;
#pragma unroll
            for (int p = 0; p < kParts; ++p) {
                const int d = part * kParts + p;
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

namespace {

using AttentionKernel = void (*)(const float*, const __half*, const __half*, const float*, float*,
                                 AttentionSizes);

template <int kSharing>
AttentionKernel tiles_for(std::size_t head_dim) {
    switch (head_dim) {
        case 32:
            return attention_tiles_kernel<kSharing, 2>;
        case 64:
            return attention_tiles_kernel<kSharing, 4>;
        case 128:
            return attention_tiles_kernel<kSharing, 8>;
        case 256:
            return attention_tiles_kernel<kSharing, 16>;
        default:
            return nullptr;
    }
}

AttentionKernel batch_for(std::size_t head_dim) {
    switch (head_dim) {
        case 32:
            return attention_batch_kernel<1>;
        case 64:
            return attention_batch_kernel<2>;
        case 128:
            return attention_batch_kernel<4>;
        case 256:
            return attention_batch_kernel<8>;
        default:
            return nullptr;
    }
}

void start_attention(const KernelArgs& args, cudaStream_t stream, bool tiles) {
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
    const auto choose = [&]() -> AttentionKernel {
        if (!tiles) {
            return batch_for(head_dim);
        }
        // Every size needs its own copy of the kernel. 6 is for the 27B.
        return sizes.sharing <= 4   ? tiles_for<4>(head_dim)
               : sizes.sharing <= 6 ? tiles_for<6>(head_dim)
                                    : tiles_for<8>(head_dim);
    };
    const AttentionKernel kernel = choose();
    require(kernel != nullptr, "attention_batch: the head size must be 32, 64, 128 or 256");
    const int blocks = static_cast<int>((tokens + kWarps - 1) / kWarps * kv_heads);
    const int threads = kWarps * (tiles ? kTokenThreads : static_cast<int>(kWarp));
    kernel<<<blocks, threads, 0, stream>>>(args.data<const float>(0), args.data<const __half>(1),
                                           args.data<const __half>(2), args.data<const float>(3),
                                           args.data<float>(4), sizes);
}

}  // namespace

void attention_batch_simple(const KernelArgs& args, cudaStream_t stream) {
    start_attention(args, stream, false);
}

void attention_batch_tiles(const KernelArgs& args, cudaStream_t stream) {
    start_attention(args, stream, true);
}

}  // namespace llm
