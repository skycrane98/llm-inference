// DeltaNet's table for 64 tokens at once. python/llm_inference/reference/deltanet_chunked.py
// derives the formulas, and docs/steps/20-prefill-deltanet.md explains them.

#include "kernels/linear/linear.h"
#include "kernels/prefill/prefill.h"

namespace llm {
namespace {

constexpr int kChunk = 64;                  // tokens
constexpr int kRows = 2 * kChunk;           // the keys of a chunk, then its queries
constexpr int kSlice = 32;                  // numbers per key, or tokens, in shared memory at once
constexpr int kMaxKey = 128;                // numbers per key
constexpr int kColumns = 32;                // of the table, for one block
constexpr int kThreads = 128;               // per block
constexpr int kRowParts = kRows / 8;        // a thread handles 8 rows at once
constexpr int kColumnParts = kColumns / 4;  // and 4 columns

struct ChunkSizes {
    std::size_t tokens, width, channels, heads, sharing, key_dim, value_dim;

    std::size_t keys() const { return heads / sharing * key_dim; }
};

// What chunk_matrices_kernel prepares for one head and one chunk. W and R are turned: a row belongs
// to a column of the matrix, so that threads can load neighbours.
struct Prepared {
    float w[kChunk][kChunk], r[kChunk][kChunk];
    float scale[kRows];       // for every key and query: to its right length, times D(t)
    float end_scale[kChunk];  // for every key: to length 1, times D(end) / D(t)
    float faded_end[kChunk];  // only the first is used: D(end)
};

// Copies the numbers from `first` on of all keys and queries of a chunk to shared memory, turned.
// Rows without a token are 0.
__device__ void load_rows(float (&to)[kSlice][kRows], const float* active, const float* scale,
                          const ChunkSizes& n, std::size_t keys, std::size_t first_token,
                          std::size_t key_start, int first) {
    for (int i = threadIdx.x; i < kRows * kSlice / 4; i += blockDim.x) {
        const int row = i / (kSlice / 4), d = i % (kSlice / 4) * 4;
        const std::size_t token = first_token + row % kChunk;
        float4 four = make_float4(0, 0, 0, 0);
        if (token < n.tokens) {
            // The queries come before the keys in `active`.
            four = *reinterpret_cast<const float4*>(
                &active[token * n.channels + (row < kChunk ? keys : 0) + key_start + first + d]);
        }
        to[d][row] = four.x * scale[row];
        to[d + 1][row] = four.y * scale[row];
        to[d + 2][row] = four.z * scale[row];
        to[d + 3][row] = four.w * scale[row];
    }
}

template <int kCount>
__device__ void load_fours(float (&to)[kCount], const float* from) {
#pragma unroll
    for (int i = 0; i < kCount; i += 4) {
        const float4 four = *reinterpret_cast<const float4*>(from + i);
        to[i] = four.x;
        to[i + 1] = four.y;
        to[i + 2] = four.z;
        to[i + 3] = four.w;
    }
}

// Everything that does not need the table. One block per head and chunk, all at the same time.
__global__ void chunk_matrices_kernel(const float* active, const float* projected,
                                      const std::uint16_t* a_log, const std::uint16_t* dt_bias,
                                      Prepared* prepared, ChunkSizes n, std::size_t keys,
                                      float l2_eps) {
    __shared__ __align__(16) float slice[kSlice][kRows];
    __shared__ __align__(16) float a[kChunk][kChunk];
    __shared__ float length[kRows], decay_log[kChunk], beta[kChunk];

    const std::size_t head = blockIdx.x % n.heads, first_token = blockIdx.x / n.heads * kChunk;
    const std::size_t key_start = head / n.sharing * n.key_dim;
    Prepared& to = prepared[blockIdx.x];
    const int thread = threadIdx.x, t = thread % kChunk;
    const bool is_key = thread < kChunk, has_token = first_token + t < n.tokens;

    float squares = 0;
    if (has_token) {
        const float* row =
            active + (first_token + t) * n.channels + (is_key ? keys : 0) + key_start;
        for (std::size_t d = 0; d < n.key_dim; d += 4) {
            const float4 four = *reinterpret_cast<const float4*>(row + d);
            squares += four.x * four.x + four.y * four.y + four.z * four.z + four.w * four.w;
        }
    }
    const float right_length = is_key ? 1.0f : rsqrtf(static_cast<float>(n.key_dim));
    length[thread] = rsqrtf(squares + l2_eps) * right_length;
    if (is_key) {
        // A chunk with missing tokens goes on without forgetting and correcting.
        decay_log[t] = 0;
        beta[t] = 0;
        if (has_token) {
            const float* z = projected + (first_token + t) * n.width + n.channels;
            const float* ab = z + n.heads * n.value_dim;
            const float y = ab[head] + bf16_to_float(dt_bias[head]);
            const float softplus = fmaxf(y, 0.0f) + log1pf(expf(-fabsf(y)));
            decay_log[t] = -expf(bf16_to_float(a_log[head])) * softplus;
            beta[t] = 1.0f / (1.0f + expf(-ab[n.heads + head]));
        }
    }
    __syncthreads();
    // D(t) / D(i) is the product of the decays after i, up to t. Only their logarithms are added
    // up, here and below. The difference of two sums from the start of the chunk would be simpler.
    // But after some tokens that forget very fast, both sums are large, and the last digits of the
    // slow decays are lost.
    float until_log = 0, after_log = 0;
    for (int i = 0; i < kChunk; ++i) {
        (i <= t ? until_log : after_log) += decay_log[i];
    }
    if (is_key) {
        to.end_scale[t] = length[thread] * expf(after_log);
        to.faded_end[t] = expf(until_log + after_log);
    }
    to.scale[thread] = length[thread] * expf(until_log);

    // key(t) @ key(i) and query(t) @ key(i): 8 rows and 8 keys per thread.
    const int row_part = thread / 8 * 8, key_part = thread % 8 * 8;
    float sums[8][8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sums[r][i] = 0;
        }
    }
    for (int first = 0; first < static_cast<int>(n.key_dim); first += kSlice) {
        load_rows(slice, active, length, n, keys, first_token, key_start, first);
        __syncthreads();
#pragma unroll 4
        for (int d = 0; d < kSlice; ++d) {
            float row[8], key[8];
            load_fours(row, &slice[d][row_part]);
            load_fours(key, &slice[d][key_part]);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sums[r][i] += row[r] * key[i];
                }
            }
        }
        __syncthreads();
    }
    const int first_row = row_part % kChunk;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = key_part + k;
        float between_log = 0;
        for (int j = i + 1; j < first_row; ++j) {
            between_log += decay_log[j];
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = first_row + r;
            if (row > i) {
                between_log += decay_log[row];
            }
            const float faded = i <= row ? sums[r][k] * expf(between_log) : 0.0f;
            if (row_part < kChunk) {
                a[row][i] = faded;
            } else {
                to.r[i][row] = faded;
            }
        }
    }
    __syncthreads();

    // W = (1 + beta * A)^-1 * beta. Each thread solves one column alone, from top to bottom.
    if (is_key) {
        auto* w = reinterpret_cast<float (*)[kChunk]>(slice);
        for (int row = 0; row < kChunk; ++row) {
            float sum = row == t ? 1.0f : 0.0f;
            for (int i = t; i < row; ++i) {
                sum -= a[row][i] * w[i][t];
            }
            w[row][t] = row < t ? 0.0f : sum * beta[row];
            to.w[t][row] = w[row][t];
        }
    }
}

// Goes through all chunks of a head, for 32 columns of its table. Columns never need each other.
//
// The steps for each chunk, with the names of the derivation:
//   remainder = value - D * key @ S          read = D * query @ S
//   correction = W @ remainder               found = read + R @ correction
//   S = D(end) * S + sum of D(end) / D(t) * key(t) * correction(t)
__global__ void state_chunks_kernel(float* memory, const float* active, const Prepared* prepared,
                                    float* found, ChunkSizes n, std::size_t keys) {
    __shared__ __align__(16) float slice[kSlice][kRows];
    __shared__ __align__(16) float table[kMaxKey][kColumns];
    __shared__ __align__(16) float remainder[kChunk][kColumns], read[kChunk][kColumns];
    auto* matrix = reinterpret_cast<float (*)[kChunk]>(slice);

    const std::size_t column_blocks = n.value_dim / kColumns;
    const std::size_t head = blockIdx.x / column_blocks;
    const std::size_t first_column = blockIdx.x % column_blocks * kColumns;
    const std::size_t key_start = head / n.sharing * n.key_dim;
    const int key_dim = static_cast<int>(n.key_dim), thread = threadIdx.x;
    const int column = thread % kColumnParts * 4;  // the first of 4
    const int eight = thread / kColumnParts * 8;   // the first of 8 rows
    const int four = thread / kColumnParts * 4;    // the first of 4 tokens
    memory += head * n.key_dim * n.value_dim + first_column;
    found += head * n.value_dim + first_column;

    for (int i = thread; i < key_dim * kColumns; i += kThreads) {
        table[i / kColumns][i % kColumns] = memory[i / kColumns * n.value_dim + i % kColumns];
    }
    __syncthreads();

    for (std::size_t first_token = 0; first_token < n.tokens; first_token += kChunk) {
        const Prepared& from = prepared[first_token / kChunk * n.heads + head];

        float sums[8][4];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                sums[r][c] = 0;
            }
        }
        for (int first = 0; first < key_dim; first += kSlice) {
            load_rows(slice, active, from.scale, n, keys, first_token, key_start, first);
            __syncthreads();
#pragma unroll 4
            for (int d = 0; d < kSlice; ++d) {
                float row[8], s[4];
                load_fours(row, &slice[d][eight]);
                load_fours(s, &table[first + d][column]);
#pragma unroll
                for (int r = 0; r < 8; ++r) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        sums[r][c] += row[r] * s[c];
                    }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const std::size_t token = first_token + (eight + r) % kChunk;
            const float* value =
                active + token * n.channels + 2 * keys + head * n.value_dim + first_column + column;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (eight >= kChunk) {
                    read[eight + r - kChunk][column + c] = sums[r][c];
                } else {
                    remainder[eight + r][column + c] =
                        token < n.tokens ? value[c] - sums[r][c] : 0.0f;
                }
            }
        }

        // Two products with 64 x 64 matrices. The first one's result replaces the remainder.
        for (int product = 0; product < 2; ++product) {
            const float* numbers = product == 0 ? &from.w[0][0] : &from.r[0][0];
            for (int i = thread; i < kChunk * kChunk / 4; i += kThreads) {
                reinterpret_cast<float4*>(slice)[i] = reinterpret_cast<const float4*>(numbers)[i];
            }
            float result[4][4];
            __syncthreads();
#pragma unroll
            for (int t = 0; t < 4; ++t) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    result[t][c] = product == 0 ? 0.0f : read[four + t][column + c];
                }
            }
#pragma unroll 4
            for (int i = 0; i < kChunk; ++i) {
                float m[4], x[4];
                load_fours(m, &matrix[i][four]);
                load_fours(x, &remainder[i][column]);
#pragma unroll
                for (int t = 0; t < 4; ++t) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        result[t][c] += m[t] * x[c];
                    }
                }
            }
            __syncthreads();
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const std::size_t token = first_token + four + t;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (product == 0) {
                        remainder[four + t][column + c] = result[t][c];
                    } else if (token < n.tokens) {
                        found[token * n.heads * n.value_dim + column + c] = result[t][c];
                    }
                }
            }
        }

        // The new table: 8 of its rows per thread.
        const float faded_end = from.faded_end[0];
        const bool has_rows = eight < key_dim;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                sums[r][c] = has_rows ? table[eight + r][column + c] * faded_end : 0.0f;
            }
        }
        for (int first = 0; first < kChunk; first += kSlice) {
            for (int i = thread; i < kSlice * key_dim / 4; i += kThreads) {
                const int t = first + i / (key_dim / 4), d = i % (key_dim / 4) * 4;
                const std::size_t token = first_token + t;
                float4 key = make_float4(0, 0, 0, 0);
                if (token < n.tokens) {
                    key = *reinterpret_cast<const float4*>(
                        &active[token * n.channels + keys + key_start + d]);
                }
                const float scale = from.end_scale[t];
                *reinterpret_cast<float4*>(&slice[t - first][d]) =
                    make_float4(key.x * scale, key.y * scale, key.z * scale, key.w * scale);
            }
            __syncthreads();
            if (has_rows) {
#pragma unroll 4
                for (int t = 0; t < kSlice; ++t) {
                    float key[8], correction[4];
                    load_fours(key, &slice[t][eight]);
                    load_fours(correction, &remainder[first + t][column]);
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            sums[r][c] += key[r] * correction[c];
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (has_rows) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    table[eight + r][column + c] = sums[r][c];
                }
            }
        }
        __syncthreads();
    }

    for (int i = thread; i < key_dim * kColumns; i += kThreads) {
        memory[i / kColumns * n.value_dim + i % kColumns] = table[i / kColumns][i % kColumns];
    }
}

// Normalizes what each token found in each head, and applies the gate. One warp per token and head.
__global__ void gated_norm_kernel(const float* projected, const std::uint16_t* norm_weight,
                                  float* out, ChunkSizes n, float eps) {
    const std::size_t index = std::size_t{blockIdx.x} * (blockDim.x / kWarp) + threadIdx.x / kWarp;
    if (index >= n.tokens * n.heads) {
        return;
    }
    const std::size_t token = index / n.heads, head = index % n.heads;
    const float* z = projected + token * n.width + n.channels + head * n.value_dim;
    out += index * n.value_dim;
    float squares = 0;
    for (std::size_t v = threadIdx.x % kWarp; v < n.value_dim; v += kWarp) {
        squares += out[v] * out[v];
    }
    const float mean = warp_sum(squares) / static_cast<float>(n.value_dim);
    const float factor = rsqrtf(mean + eps);
    for (std::size_t v = threadIdx.x % kWarp; v < n.value_dim; v += kWarp) {
        const float gate = z[v] / (1.0f + expf(-z[v]));
        out[v] = gate * (out[v] * factor * bf16_to_float(norm_weight[v]));
    }
}

}  // namespace

std::size_t chunk_matrices_size() { return sizeof(Prepared) / sizeof(float); }

void state_chunks_simple(const KernelArgs& args, cudaStream_t stream) {
    const auto& t = args.tensors;
    const auto &memory = t[0].shape, &active = t[1].shape, &projected = t[2].shape;
    require(memory.size() == 3 && t[0].count() > 0,
            "state_chunks: memory must be [value heads, key size, value size]");
    const std::size_t heads = memory[0], key_dim = memory[1], value_dim = memory[2];
    const std::size_t values = heads * value_dim;
    require(key_dim % kSlice == 0 && key_dim <= kMaxKey && value_dim % kColumns == 0,
            "state_chunks: key and value size must be multiples of 32, the key size at most 128");
    require(active.size() == 2 && active[0] > 0 && active[1] > values,
            "state_chunks: active must be [tokens, queries, keys and values]");
    const std::size_t tokens = active[0], both = active[1] - values;  // queries and keys
    require(both % (2 * key_dim) == 0 && heads % (both / (2 * key_dim)) == 0,
            "state_chunks: every key head must serve the same number of value heads");
    require(projected == std::vector<std::size_t>{tokens, active[1] + values + 2 * heads},
            "state_chunks: projected must be [tokens, channels, z, a and b]");
    require(t[3].count() == heads && t[4].count() == heads,
            "state_chunks: a_log and dt_bias need one number per head");
    require(t[5].count() == value_dim, "state_chunks: norm_weight needs one number per column");
    const std::size_t chunks = (tokens + kChunk - 1) / kChunk;
    require(t[6].shape == std::vector<std::size_t>{chunks * heads, chunk_matrices_size()},
            "state_chunks: matrices must be [chunks * heads, chunk_matrices_size()]");
    require(t[7].shape == std::vector<std::size_t>{tokens, values},
            "state_chunks: out must be [tokens, values]");

    const ChunkSizes n{.tokens = tokens,
                       .width = projected[1],
                       .channels = active[1],
                       .heads = heads,
                       .sharing = heads / (both / (2 * key_dim)),
                       .key_dim = key_dim,
                       .value_dim = value_dim};
    auto* prepared = args.data<Prepared>(6);
    chunk_matrices_kernel<<<static_cast<int>(chunks * heads), kThreads, 0, stream>>>(
        args.data<const float>(1), args.data<const float>(2), args.data<const std::uint16_t>(3),
        args.data<const std::uint16_t>(4), prepared, n, n.keys(),
        static_cast<float>(args.numbers[0]));
    state_chunks_kernel<<<static_cast<int>(heads * value_dim / kColumns), kThreads, 0, stream>>>(
        args.data<float>(0), args.data<const float>(1), prepared, args.data<float>(7), n, n.keys());
    gated_norm_kernel<<<blocks_for(tokens * heads * kWarp), kThreadsPerBlock, 0, stream>>>(
        args.data<const float>(2), args.data<const std::uint16_t>(5), args.data<float>(7), n,
        static_cast<float>(args.numbers[1]));
}

}  // namespace llm
