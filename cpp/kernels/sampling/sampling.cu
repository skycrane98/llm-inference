// Chooses a token from the scores of the whole vocabulary, with the rules of runtime/sampling.cpp.
//
// The difficult part is "the best k" and "the most likely ones until together they reach p". The
// CPU version sorts. Here we look for the score of the last token that is kept. A score is written
// as a whole number of 32 bits that has the same order. Then we find its 4 bytes one after the
// other, from the highest: count how many tokens (or how much share) there are for each value of
// the byte, and walk down from the largest value until there is enough.
//
// Shares are whole numbers, too: 2^45 is the share of the best token. Whole numbers can be added in
// any order and the sum is always the same. With FP32, the result would depend on which thread
// comes first.
//
// Infinite scores and NaN are not supported: the model does not calculate them.

#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "kernels/linear/linear.h"
#include "kernels/sampling/sampling.h"
#include "runtime/gpu.h"

namespace llm {
namespace {

using Share = unsigned long long;

constexpr int kThreads = 512;  // and tokens per block
constexpr int kValues = 256;   // of one byte
constexpr double kWhole = 0x1p45;
constexpr std::size_t kMaxScores = (1 << 19) - 1;  // so that all shares together fit into a Share

// What the kernels tell each other.
struct Work {
    int token;
    unsigned key;             // of the last token that is kept, as far as it is known
    unsigned long long best;  // the key of the best token, then its number with all bits flipped
    Share total;              // of all shares
    Share missing;            // how much is still needed from the tokens with exactly this key
    Share found[kValues];     // for each value of the byte: number of tokens, or their shares
};

// The sums of one block of tokens: those better than the last one that is kept, and those equal.
struct BlockSum {
    Share above;
    Share equal;
};

// A larger score has a larger key. Negative numbers are stored as a sign and a size, so their order
// must be turned around.
__device__ unsigned key_of(float score) {
    const unsigned bits = __float_as_uint(score + 0.0f);  // -0 becomes 0
    return bits & 0x80000000u ? ~bits : bits | 0x80000000u;
}

__device__ float score_of(unsigned key) {
    return __uint_as_float(key & 0x80000000u ? key & 0x7fffffffu : ~key);
}

__device__ Share share_of(float score, const Work& work, double temperature) {
    const double best = score_of(static_cast<unsigned>(work.best >> 32));
    const auto share = static_cast<Share>(exp((score - best) / temperature) * kWhole);
    return share > 0 ? share : 1;  // very unlikely, but not impossible
}

__global__ void find_best_kernel(const float* scores, unsigned count, Work* work) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long best = 0;
    if (i < count) {
        // Of equal scores, the first one wins, because its flipped number is the largest.
        best = static_cast<unsigned long long>(key_of(scores[i])) << 32 | ~i;
    }
    for (int distance = kWarp / 2; distance > 0; distance /= 2) {
        const auto other = __shfl_xor_sync(0xffffffff, best, distance);
        best = other > best ? other : best;
    }
    if (threadIdx.x % kWarp == 0) {
        atomicMax(&work->best, best);
    }
}

__global__ void take_best_kernel(Work* work) {
    work->token = static_cast<int>(~static_cast<unsigned>(work->best));
}

// Tokens that top_k removes get 0.
__global__ void shares_kernel(const float* scores, Share* shares, unsigned count,
                              double temperature, bool top_k, Work* work) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    Share share = 0;
    if (i < count) {
        share =
            top_k && key_of(scores[i]) < work->key ? 0 : share_of(scores[i], *work, temperature);
        shares[i] = share;
    }
    for (int distance = kWarp / 2; distance > 0; distance /= 2) {
        share += __shfl_xor_sync(0xffffffff, share, distance);
    }
    if (threadIdx.x % kWarp == 0) {
        atomicAdd(&work->total, share);
    }
}

// Adds up the tokens for each value of one byte of their key, if the bytes above it are right.
// Without `shares`, every token counts as 1.
__global__ void count_byte_kernel(const float* scores, const Share* shares, unsigned count,
                                  int shift, Work* work) {
    __shared__ Share found[kValues];
    if (threadIdx.x < kValues) {
        found[threadIdx.x] = 0;
    }
    __syncthreads();
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const unsigned long long key = key_of(scores[i]);
        const unsigned long long known = work->key;
        if (key >> (shift + 8) == known >> (shift + 8)) {
            atomicAdd(&found[key >> shift & 255], shares == nullptr ? 1 : shares[i]);
        }
    }
    __syncthreads();
    if (threadIdx.x < kValues && found[threadIdx.x] > 0) {
        atomicAdd(&work->found[threadIdx.x], found[threadIdx.x]);
    }
}

// Walks down from the largest value of the byte until there is enough. One block. The threads load
// everything into shared memory, because a single thread would wait for each number.
__global__ void choose_byte_kernel(int shift, Work* work) {
    __shared__ Share found[kValues];
    found[threadIdx.x] = work->found[threadIdx.x];
    work->found[threadIdx.x] = 0;  // for the next byte
    __syncthreads();
    if (threadIdx.x == 0) {
        Share missing = work->missing;
        int value = kValues - 1;
        while (value > 0 && found[value] < missing) {
            missing -= found[value];
            --value;
        }
        work->missing = missing;
        work->key |= static_cast<unsigned>(value) << shift;
    }
}

__global__ void want_tokens_kernel(Work* work, Share tokens) {
    work->key = 0;
    work->missing = tokens;
}

__global__ void want_share_kernel(Work* work, double part) {
    const Share wanted = static_cast<Share>(ceil(part * static_cast<double>(work->total)));
    work->key = 0;
    work->missing = wanted < 1 ? 1 : wanted > work->total ? work->total : wanted;
}

__global__ void sum_blocks_kernel(const float* scores, const Share* shares, unsigned count,
                                  bool top_p, const Work* work, BlockSum* sums) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ Share above[kThreads / kWarp], equal[kThreads / kWarp];
    Share mine[2] = {0, 0};
    if (i < count) {
        const unsigned key = key_of(scores[i]);
        if (!top_p || key > work->key) {
            mine[0] = shares[i];
        } else if (key == work->key) {
            mine[1] = 1;
        }
    }
    for (int distance = kWarp / 2; distance > 0; distance /= 2) {
        mine[0] += __shfl_xor_sync(0xffffffff, mine[0], distance);
        mine[1] += __shfl_xor_sync(0xffffffff, mine[1], distance);
    }
    if (threadIdx.x % kWarp == 0) {
        above[threadIdx.x / kWarp] = mine[0];
        equal[threadIdx.x / kWarp] = mine[1];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        BlockSum sum{0, 0};
        for (int warp = 0; warp < kThreads / static_cast<int>(kWarp); ++warp) {
            sum.above += above[warp];
            sum.equal += equal[warp];
        }
        sums[blockIdx.x] = sum;
    }
}

// Lays the shares side by side on a line, and looks where the random number falls: first in which
// block of tokens, then at which token. One block.
__global__ void choose_token_kernel(const float* scores, const Share* shares, unsigned count,
                                    const BlockSum* sums, unsigned blocks, bool top_p,
                                    double temperature, double random, Work* work) {
    extern __shared__ BlockSum loaded[];
    __shared__ unsigned chosen_block;
    __shared__ Share target, equal_left, share_of_equal;
    __shared__ Share kept[kThreads];
    __shared__ bool is_equal[kThreads];

    for (unsigned b = threadIdx.x; b < blocks; b += blockDim.x) {
        loaded[b] = sums[b];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        // Of the tokens equal to the last one, only as many are kept as needed, the first ones.
        Share equal = 0, line = 0;
        for (unsigned b = 0; b < blocks; ++b) {
            line += loaded[b].above;
            equal += loaded[b].equal;
        }
        share_of_equal = 0;
        Share left = 0;
        if (top_p) {
            share_of_equal = share_of(score_of(work->key), *work, temperature);
            left = share_of_equal == 0 ? 0 : (work->missing + share_of_equal - 1) / share_of_equal;
            left = left < equal ? left : equal;
            line += left * share_of_equal;
        }
        Share distance = static_cast<Share>(random * static_cast<double>(line));
        distance = distance < line ? distance : line - 1;

        unsigned b = 0;
        for (; b + 1 < blocks; ++b) {
            const Share equal_here = loaded[b].equal < left ? loaded[b].equal : left;
            const Share here = loaded[b].above + equal_here * share_of_equal;
            if (distance < here) {
                break;
            }
            distance -= here;
            left -= equal_here;
        }
        chosen_block = b;
        target = distance;
        equal_left = left;
    }
    __syncthreads();

    const unsigned first = chosen_block * kThreads, i = first + threadIdx.x;
    kept[threadIdx.x] = 0;
    is_equal[threadIdx.x] = false;
    if (i < count) {
        const unsigned key = key_of(scores[i]);
        is_equal[threadIdx.x] = top_p && key == work->key;
        kept[threadIdx.x] = !top_p || key >= work->key ? shares[i] : 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        Share distance = target, left = equal_left;
        for (int t = 0; t < kThreads; ++t) {
            Share here = kept[t];
            if (is_equal[t]) {
                here = left > 0 ? here : 0;
                left -= left > 0 ? 1 : 0;
            }
            if (distance < here) {
                work->token = static_cast<int>(first + t);
                break;
            }
            distance -= here;
        }
    }
}

// Where the arrays are in the memory that the caller provides.
struct Layout {
    std::size_t blocks, shares, sums, bytes;
    explicit Layout(std::size_t count)
        : blocks((count + kThreads - 1) / kThreads),
          shares(align_up(sizeof(Work))),
          sums(shares + align_up(count * sizeof(Share))),
          bytes(sums + align_up(blocks * sizeof(BlockSum))) {}
};

}  // namespace

std::size_t sampling_memory(std::size_t scores) { return Layout(scores).bytes; }

void choose_token_on_gpu(const float* scores, std::size_t scores_count,
                         const SamplingParams& sampling, double random, void* memory,
                         cudaStream_t stream) {
    require(scores_count > 0 && scores_count <= kMaxScores,
            "choose_token: at least 1 and fewer than 2^19 scores");
    const Layout layout(scores_count);
    const auto count = static_cast<unsigned>(scores_count);
    const int blocks = static_cast<int>(layout.blocks);
    auto* start = static_cast<std::byte*>(memory);
    auto* work = reinterpret_cast<Work*>(start);
    auto* shares = reinterpret_cast<Share*>(start + layout.shares);
    auto* sums = reinterpret_cast<BlockSum*>(start + layout.sums);

    check(cudaMemsetAsync(work, 0, sizeof(Work), stream), "clear the memory for sampling");
    find_best_kernel<<<blocks, kThreads, 0, stream>>>(scores, count, work);
    take_best_kernel<<<1, 1, 0, stream>>>(work);  // also the result if a rule keeps no token
    if (sampling.temperature == 0) {
        return;
    }

    const auto find_key = [&](const Share* weights) {
        for (int shift = 24; shift >= 0; shift -= 8) {
            count_byte_kernel<<<blocks, kThreads, 0, stream>>>(scores, weights, count, shift, work);
            choose_byte_kernel<<<1, kValues, 0, stream>>>(shift, work);
        }
    };
    const bool top_k = sampling.top_k > 0 && sampling.top_k < scores_count;
    const bool top_p = sampling.top_p < 1;
    if (top_k) {
        want_tokens_kernel<<<1, 1, 0, stream>>>(work, sampling.top_k);
        find_key(nullptr);
    }
    shares_kernel<<<blocks, kThreads, 0, stream>>>(scores, shares, count, sampling.temperature,
                                                   top_k, work);
    if (top_p) {
        want_share_kernel<<<1, 1, 0, stream>>>(work, sampling.top_p);
        find_key(shares);
    }
    sum_blocks_kernel<<<blocks, kThreads, 0, stream>>>(scores, shares, count, top_p, work, sums);
    choose_token_kernel<<<1, kThreads, layout.blocks * sizeof(BlockSum), stream>>>(
        scores, shares, count, sums, static_cast<unsigned>(blocks), top_p, sampling.temperature,
        random, work);
}

}  // namespace llm
