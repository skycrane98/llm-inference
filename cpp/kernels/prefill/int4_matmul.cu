// The matrix product for many tokens at once. With one token, the GPU mostly waits for the weights.
// With many, every weight is read once and used for all of them, so the time goes into calculating.

#include <cuda_fp16.h>

#include "kernels/linear/linear.h"
#include "kernels/prefill/prefill.h"

namespace llm {
namespace {

constexpr int kGroup = 32;  // neighbouring weights of a row that share one scale

// A block calculates a tile of the result, 128 rows of the matrix for 128 tokens. Each of its 128
// threads calculates 8 rows for 16 tokens, and keeps these 128 sums in registers.
constexpr int kTileRows = 128, kTileTokens = 128;
constexpr int kPartRows = 8, kPartTokens = 16;
constexpr int kPartsOfTokens = kTileTokens / kPartTokens;
constexpr int kThreads = kTileRows / kPartRows * kPartsOfTokens;

// One weight, (code - 8) * scale, without a slow conversion from a whole number to FP32. The code
// is written directly into the bits of an FP32 number, which then is 16 + code. Nothing is rounded.
__device__ float unpack(unsigned word, int place, float scale) {
    constexpr int kTop = 19;  // where the 4 bits must be
    const unsigned moved =
        4 * place < kTop ? word << (kTop - 4 * place) : word >> (4 * place - kTop);
    return fmaf(__uint_as_float((moved & 0x00780000u) | 0x41800000u), scale, -24 * scale);
}

// out[token, row] = sum over the columns of matrix[row, column] * x[token, column]
//
// The tile goes through the matrix in groups of 32 columns. The inputs of a group are loaded into
// shared memory, because all threads with the same tokens need them. The packed weights stay in the
// registers of each thread: 8 rows with 16 bytes. A thread unpacks a weight and uses it for all of
// its 16 tokens at once.
__global__ void int4_matmul_kernel(const float* x, const uint4* codes, const __half* scales,
                                   float* out, std::size_t tokens, std::size_t rows,
                                   std::size_t columns) {
    // Tokens of one part are neighbours, so that a thread can load 4 of them at once.
    __shared__ __align__(16) float inputs[kGroup][kTileTokens];

    const std::size_t row_tiles = (rows + kTileRows - 1) / kTileRows;
    const std::size_t first_token = blockIdx.x / row_tiles * kTileTokens;
    const int thread = threadIdx.x;
    const std::size_t my_token = first_token + thread;
    const bool has_token = my_token < tokens;
    const std::size_t part_row =
        blockIdx.x % row_tiles * kTileRows + thread / kPartsOfTokens * kPartRows;
    // A thread takes 4 neighbouring tokens, then the next 4 after those of the other threads, and
    // so on. The threads of a warp then read 128 neighbouring bytes at once. With 16 neighbours for
    // each thread, they would wait for the same few banks of the shared memory.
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

    const std::size_t groups = columns / kGroup;
    for (std::size_t group = 0; group < groups; ++group) {
        const float* from = x + my_token * columns + group * kGroup;
#pragma unroll
        for (int c = 0; c < kGroup && thread < kTileTokens; c += 4) {
            const float4 four =
                has_token ? *reinterpret_cast<const float4*>(from + c) : make_float4(0, 0, 0, 0);
            inputs[c][thread] = four.x;
            inputs[c + 1][thread] = four.y;
            inputs[c + 2][thread] = four.z;
            inputs[c + 3][thread] = four.w;
        }
        unsigned packed[kPartRows][4];
        float scale[kPartRows];
#pragma unroll
        for (int r = 0; r < kPartRows; ++r) {
            const std::size_t row = min(part_row + r, rows - 1);  // rows too many are not stored
            const uint4 four = codes[row * groups + group];
            packed[r][0] = four.x;
            packed[r][1] = four.y;
            packed[r][2] = four.z;
            packed[r][3] = four.w;
            scale[r] = __half2float(scales[row * groups + group]);
        }
        __syncthreads();

#pragma unroll
        for (int c = 0; c < kGroup; ++c) {
            float input[kPartTokens];
#pragma unroll
            for (int t = 0; t < kPartTokens; t += 4) {
                const float4 four =
                    *reinterpret_cast<const float4*>(&inputs[c][part_token + t / 4 * kStep]);
                input[t] = four.x;
                input[t + 1] = four.y;
                input[t + 2] = four.z;
                input[t + 3] = four.w;
            }
#pragma unroll
            for (int r = 0; r < kPartRows; ++r) {
                const float weight = unpack(packed[r][c / 8], c % 8, scale[r]);
#pragma unroll
                for (int t = 0; t < kPartTokens; ++t) {
                    sums[r][t] += weight * input[t];
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int t = 0; t < kPartTokens; ++t) {
#pragma unroll
        for (int r = 0; r < kPartRows; ++r) {
            const std::size_t token = first_token + part_token + t / 4 * kStep + t % 4,
                              row = part_row + r;
            if (token < tokens && row < rows) {
                out[token * rows + row] = sums[r][t];
            }
        }
    }
}

}  // namespace

void int4_matmul_tiles(const KernelArgs& args, cudaStream_t stream) {
    const auto &x = args.tensors[0].shape, &codes = args.tensors[1].shape;
    require(codes.size() == 2 && codes[0] > 0 && codes[1] > 0,
            "int4_matmul: codes must be [rows, columns / 2]");
    const std::size_t rows = codes[0], columns = codes[1] * 2;
    require(columns % kGroup == 0, "int4_matmul: the matrix needs a multiple of 32 columns");
    require(args.tensors[2].shape == std::vector<std::size_t>{rows, columns / kGroup},
            "int4_matmul: scales must be [rows, columns / 32]");
    require(x.size() == 2 && x[0] > 0 && x[1] == columns,
            "int4_matmul: x must be [tokens, columns]");
    require(args.tensors[3].shape == std::vector<std::size_t>{x[0], rows},
            "int4_matmul: out must be [tokens, rows]");
    const std::size_t blocks =
        ((rows + kTileRows - 1) / kTileRows) * ((x[0] + kTileTokens - 1) / kTileTokens);
    int4_matmul_kernel<<<static_cast<int>(blocks), kThreads, 0, stream>>>(
        args.data<const float>(0), args.data<const uint4>(1), args.data<const __half>(2),
        args.data<float>(3), x[0], rows, columns);
}

}  // namespace llm
