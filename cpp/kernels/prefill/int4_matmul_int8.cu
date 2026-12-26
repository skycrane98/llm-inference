// The matrix product for many tokens, with inputs that are rounded to INT8. One instruction (dp4a)
// then multiplies 4 pairs of small whole numbers and adds them up. With FP32, that takes 4.

#include <cuda_fp16.h>

#include "kernels/linear/linear.h"
#include "kernels/prefill/prefill.h"

namespace llm {
namespace {

constexpr int kGroup = 32;  // neighbouring weights of a row that share one scale
constexpr int kWords = 8;   // of 4 inputs each, in a group

// The bits of the FP32 number 1.5 * 2^23. Adding a whole number n to these bits (with less than 22
// bits) gives exactly the FP32 number 1.5 * 2^23 + n. This replaces a slow conversion.
constexpr int kMagicBits = 0x4B400000;
constexpr float kMagic = 12582912.0f;

// Rounds each group of 32 inputs of a token to whole numbers from -127 to 127 with a common scale.
//
// The weights are packed in pairs: a word of 8 codes holds the columns 0, 2, 4, 6 in the low halves
// of its bytes, and 1, 3, 5, 7 in the high halves. The rounded inputs get the same order, so that
// they fit to the unpacked weights.
//
// The codes go from 0 to 15 and mean code - 8. So the sum of code * input is too large by
// 8 * (sum of the inputs). `starts` corrects that: every sum starts with it.
__global__ void round_inputs_kernel(const float* x, unsigned* rounded, float* scales, int* starts,
                                    std::size_t count) {
    const std::size_t index = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    x += index * kGroup;
    float largest = 0;
    for (int i = 0; i < kGroup; ++i) {
        largest = fmaxf(largest, fabsf(x[i]));
    }
    const float scale = largest / 127;
    const float inverse = largest > 0 ? 127 / largest : 0.0f;
    int sum = 0;
    for (int word = 0; word < kWords; ++word) {
        unsigned packed = 0;
        for (int byte = 0; byte < 4; ++byte) {
            const int value = __float2int_rn(x[word / 2 * 8 + byte * 2 + word % 2] * inverse);
            packed |= (static_cast<unsigned>(value) & 255) << (8 * byte);
            sum += value;
        }
        rounded[index * kWords + word] = packed;
    }
    scales[index] = scale;
    starts[index] = kMagicBits - 8 * sum;
}

// A block calculates a tile of the result: kTileRows rows for 128 tokens. Each thread calculates
// some neighbouring rows for 16 tokens.
constexpr int kTileTokens = 128;
constexpr int kPartRows = 4, kPartTokens = 16;
constexpr int kPartsOfTokens = kTileTokens / kPartTokens;
constexpr int kThreads = 256;
constexpr int kTileRows = kThreads / kPartsOfTokens * kPartRows;

// The packed weights of one group, for all rows of a thread.
struct Weights {
    uint4 codes[kPartRows];
    float scales[kPartRows];
};

__device__ void load(Weights& to, const uint4* codes, const __half* scales, std::size_t first_row,
                     std::size_t rows, std::size_t groups, std::size_t group) {
#pragma unroll
    for (int r = 0; r < kPartRows; ++r) {
        const std::size_t row = min(first_row + r, rows - 1);  // rows too many are not stored
        to.codes[r] = codes[row * groups + group];
        to.scales[r] = __half2float(scales[row * groups + group]);
    }
}

// The rounded inputs of one group, for one token.
struct Inputs {
    uint4 low, high;
    float scale;
    int start;
};

__device__ void load(Inputs& to, const uint4* rounded, const float* scales, const int* starts,
                     std::size_t index) {
    to.low = rounded[2 * index];
    to.high = rounded[2 * index + 1];
    to.scale = scales[index];
    to.start = starts[index];
}

__global__ void int4_matmul_int8_kernel(const uint4* rounded, const float* input_scales,
                                        const int* starts, const uint4* codes, const __half* scales,
                                        float* out, std::size_t tokens, std::size_t rows,
                                        std::size_t groups) {
    __shared__ __align__(16) unsigned inputs[kWords][kTileTokens];
    __shared__ __align__(16) float shared_scales[kTileTokens];
    __shared__ __align__(16) int shared_starts[kTileTokens];

    const std::size_t row_tiles = (rows + kTileRows - 1) / kTileRows;
    const std::size_t first_token = blockIdx.x / row_tiles * kTileTokens;
    const int thread = threadIdx.x;
    const std::size_t my_token = first_token + thread;
    const std::size_t part_row =
        blockIdx.x % row_tiles * kTileRows + thread / kPartsOfTokens * kPartRows;
    // See int4_matmul.cu: the threads of a warp must read neighbouring numbers.
    const int part_token = thread % kPartsOfTokens * 4;
    constexpr int kStep = 4 * kPartsOfTokens;

    float sums[kPartRows][kPartTokens];
#pragma unroll
    for (int r = 0; r < kPartRows; ++r) {
#pragma unroll
        for (int t = 0; t < kPartTokens; ++t) {
            sums[r][t] = 0;
        }
    }

    // The next weights and inputs are always on their way while the current ones are used.
    const bool has_token = thread < kTileTokens && my_token < tokens;
    Weights next;
    Inputs next_inputs{make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0), 0, kMagicBits};
    load(next, codes, scales, part_row, rows, groups, 0);
    if (has_token) {
        load(next_inputs, rounded, input_scales, starts, my_token * groups);
    }
    for (std::size_t group = 0; group < groups; ++group) {
        if (thread < kTileTokens) {
            const unsigned words[kWords] = {
                next_inputs.low.x,  next_inputs.low.y,  next_inputs.low.z,  next_inputs.low.w,
                next_inputs.high.x, next_inputs.high.y, next_inputs.high.z, next_inputs.high.w};
#pragma unroll
            for (int w = 0; w < kWords; ++w) {
                inputs[w][thread] = words[w];
            }
            shared_scales[thread] = next_inputs.scale;
            shared_starts[thread] = next_inputs.start;
        }
        const Weights now = next;
        if (group + 1 < groups) {
            load(next, codes, scales, part_row, rows, groups, group + 1);
            if (has_token) {
                load(next_inputs, rounded, input_scales, starts, my_token * groups + group + 1);
            }
        }
        __syncthreads();

        {
            int whole[kPartRows][kPartTokens];
#pragma unroll
            for (int q = 0; q < kPartTokens; q += 4) {
                const int4 four =
                    *reinterpret_cast<const int4*>(&shared_starts[part_token + q / 4 * kStep]);
#pragma unroll
                for (int r = 0; r < kPartRows; ++r) {
                    whole[r][q] = four.x;
                    whole[r][q + 1] = four.y;
                    whole[r][q + 2] = four.z;
                    whole[r][q + 3] = four.w;
                }
            }
#pragma unroll
            for (int w = 0; w < kWords; ++w) {
                unsigned input[kPartTokens];
#pragma unroll
                for (int q = 0; q < kPartTokens; q += 4) {
                    const uint4 four =
                        *reinterpret_cast<const uint4*>(&inputs[w][part_token + q / 4 * kStep]);
                    input[q] = four.x;
                    input[q + 1] = four.y;
                    input[q + 2] = four.z;
                    input[q + 3] = four.w;
                }
#pragma unroll
                for (int r = 0; r < kPartRows; ++r) {
                    const unsigned packed[4] = {now.codes[r].x, now.codes[r].y, now.codes[r].z,
                                                now.codes[r].w};
                    const unsigned weights = packed[w / 2] >> (4 * (w % 2)) & 0x0f0f0f0fu;
#pragma unroll
                    for (int t = 0; t < kPartTokens; ++t) {
                        whole[r][t] = __dp4a(static_cast<int>(weights), static_cast<int>(input[t]),
                                             whole[r][t]);
                    }
                }
            }
#pragma unroll
            for (int q = 0; q < kPartTokens; q += 4) {
                const float4 four =
                    *reinterpret_cast<const float4*>(&shared_scales[part_token + q / 4 * kStep]);
                const float input_scale[4] = {four.x, four.y, four.z, four.w};
#pragma unroll
                for (int r = 0; r < kPartRows; ++r) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float sum = __int_as_float(whole[r][q + i]) - kMagic;
                        sums[r][q + i] += sum * (now.scales[r] * input_scale[i]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int t = 0; t < kPartTokens; ++t) {
#pragma unroll
        for (int r = 0; r < kPartRows; ++r) {
            const std::size_t token = first_token + part_token + t / 4 * kStep + t % 4;
            if (token < tokens && part_row + r < rows) {
                out[token * rows + part_row + r] = sums[r][t];
            }
        }
    }
}

}  // namespace

void round_inputs_simple(const KernelArgs& args, cudaStream_t stream) {
    const auto& x = args.tensors[0].shape;
    require(x.size() == 2 && args.tensors[0].count() > 0 && x[1] % kGroup == 0,
            "round_inputs: x must be [tokens, columns], with a multiple of 32 columns");
    const std::vector<std::size_t> groups{x[0], x[1] / kGroup};
    require(args.tensors[1].shape == x, "round_inputs: rounded must have the shape of x");
    require(args.tensors[2].shape == groups && args.tensors[3].shape == groups,
            "round_inputs: scales and starts must be [tokens, columns / 32]");
    const std::size_t count = groups[0] * groups[1];
    round_inputs_kernel<<<blocks_for(count), kThreadsPerBlock, 0, stream>>>(
        args.data<const float>(0), args.data<unsigned>(1), args.data<float>(2), args.data<int>(3),
        count);
}

void int4_matmul_int8_simple(const KernelArgs& args, cudaStream_t stream) {
    const auto &x = args.tensors[0].shape, &codes = args.tensors[3].shape;
    require(codes.size() == 2 && codes[0] > 0 && codes[1] > 0 && codes[1] * 2 % kGroup == 0,
            "int4_matmul_int8: codes must be [rows, columns / 2], with a multiple of 32 columns");
    const std::size_t rows = codes[0], columns = codes[1] * 2, groups = columns / kGroup;
    require(args.tensors[4].shape == std::vector<std::size_t>{rows, groups},
            "int4_matmul_int8: scales must be [rows, columns / 32]");
    require(x.size() == 2 && x[0] > 0 && x[1] == columns,
            "int4_matmul_int8: rounded must be [tokens, columns]");
    const std::vector<std::size_t> per_group{x[0], groups};
    require(args.tensors[1].shape == per_group && args.tensors[2].shape == per_group,
            "int4_matmul_int8: input_scales and starts must be [tokens, columns / 32]");
    require(args.tensors[5].shape == std::vector<std::size_t>{x[0], rows},
            "int4_matmul_int8: out must be [tokens, rows]");
    const std::size_t blocks =
        ((rows + kTileRows - 1) / kTileRows) * ((x[0] + kTileTokens - 1) / kTileTokens);
    int4_matmul_int8_kernel<<<static_cast<int>(blocks), kThreads, 0, stream>>>(
        args.data<const uint4>(0), args.data<const float>(1), args.data<const int>(2),
        args.data<const uint4>(3), args.data<const __half>(4), args.data<float>(5), x[0], rows,
        groups);
}

}  // namespace llm
