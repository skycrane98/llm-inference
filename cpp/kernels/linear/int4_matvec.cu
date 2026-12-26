#include <cuda_fp16.h>

#include <algorithm>

#include "kernels/linear/linear.h"
#include "runtime/gpu.h"

namespace llm {
namespace {

constexpr std::size_t kGroup = 32;  // neighbouring weights of a row that share one scale
constexpr std::size_t kMaxSharedBytes = 32 << 10;  // of one block
constexpr std::size_t kWarp = 32;                  // threads that run in step

// out = matrix * x, where a weight of the matrix is (code - 8) * scale.
//
// One thread calculates one output: it walks along its row of the matrix, unpacks one weight after
// the other, multiplies it by the matching input and adds the result to its sum.
__global__ void int4_matvec_kernel(const float* x, const std::uint8_t* codes, const __half* scales,
                                   float* out, std::size_t rows, std::size_t columns) {
    const std::size_t row = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    codes += row * (columns / 2);
    scales += row * (columns / kGroup);

    float sum = 0;
    for (std::size_t group = 0; group < columns / kGroup; ++group) {
        const float scale = __half2float(scales[group]);
        for (std::size_t i = 0; i < kGroup; i += 2) {
            const std::size_t column = group * kGroup + i;
            const int pair = codes[column / 2];  // two weights: the even column is in the low half
            const float even = static_cast<float>((pair & 15) - 8) * scale;
            const float odd = static_cast<float>((pair >> 4) - 8) * scale;
            sum += even * x[column];
            sum += odd * x[column + 1];
        }
    }
    out[row] = sum;
}

// --- Faster versions: many threads share a row ---
//
// A row is cut into groups of 32 weights, and every thread of a block takes one group. So a block
// has columns / 32 threads (rounded up to whole warps of 32), and handles several rows, one after
// the other. A thread keeps its columns for all rows, so it needs only 32 numbers of x.

// The sum of one group, without its scale. One byte is read after the other.
__device__ float group_sum(const float* x, const std::uint8_t* codes) {
    float sum = 0;
    for (std::size_t i = 0; i < kGroup; i += 2) {
        const int pair = codes[i / 2];
        sum += static_cast<float>((pair & 15) - 8) * x[i];
        sum += static_cast<float>((pair >> 4) - 8) * x[i + 1];
    }
    return sum;
}

// The same, but all 16 bytes of the group are read at once. A warp then reads 512 neighbouring
// bytes with one instruction.
__device__ float group_sum(const float (&x)[kGroup], const uint4& codes) {
    const unsigned words[4] = {codes.x, codes.y, codes.z, codes.w};
    float sum = 0;
#pragma unroll
    for (std::size_t i = 0; i < kGroup; ++i) {
        const int code = static_cast<int>((words[i / 8] >> (4 * (i % 8))) & 15);
        sum += static_cast<float>(code - 8) * x[i];
    }
    return sum;
}

// Adds up one number of each of the 32 threads of a warp. Every thread gets the result.
__device__ float warp_sum(float value) {
    for (int distance = kWarp / 2; distance > 0; distance /= 2) {
        value += __shfl_xor_sync(0xffffffff, value, distance);
    }
    return value;
}

template <bool kWide>
__global__ void int4_matvec_split_kernel(const float* x, const std::uint8_t* codes,
                                         const __half* scales, float* out, std::size_t rows,
                                         std::size_t columns, std::size_t rows_per_block) {
    extern __shared__ float warp_sums[];  // [rows of this block, warps]
    const std::size_t group = threadIdx.x, groups = columns / kGroup;
    const std::size_t warps = blockDim.x / kWarp, warp = group / kWarp;
    const std::size_t first = blockIdx.x * rows_per_block;
    const std::size_t count = min(rows_per_block, rows - first);
    const bool has_group = group < groups;  // the last warp may have threads without work

    x += has_group ? group * kGroup : 0;
    float inputs[kGroup];
    if constexpr (kWide) {
#pragma unroll
        for (std::size_t i = 0; i < kGroup; ++i) {
            inputs[i] = x[i];
        }
    }

    for (std::size_t i = 0; i < count; ++i) {
        float sum = 0;
        if (has_group) {
            const std::size_t index = (first + i) * groups + group;
            const std::uint8_t* group_codes = codes + index * (kGroup / 2);
            if constexpr (kWide) {
                sum = group_sum(inputs, *reinterpret_cast<const uint4*>(group_codes));
            } else {
                sum = group_sum(x, group_codes);
            }
            sum *= __half2float(scales[index]);
        }
        sum = warp_sum(sum);
        if (group % kWarp == 0) {
            warp_sums[i * warps + warp] = sum;
        }
    }
    __syncthreads();

    // Always in the same order, so that the same input gives exactly the same output.
    for (std::size_t i = group; i < count; i += blockDim.x) {
        float sum = 0;
        for (std::size_t w = 0; w < warps; ++w) {
            sum += warp_sums[i * warps + w];
        }
        out[first + i] = sum;
    }
}

struct MatrixSize {
    std::size_t rows, columns;
};

MatrixSize check_sizes(const KernelArgs& args) {
    const auto& codes = args.tensors[1].shape;
    require(codes.size() == 2 && codes[0] > 0 && codes[1] > 0,
            "int4_matvec: codes must be [rows, columns / 2]");
    const std::size_t rows = codes[0], columns = codes[1] * 2;
    require(columns % kGroup == 0, "int4_matvec: the matrix needs a multiple of 32 columns");
    require(args.tensors[2].shape == std::vector<std::size_t>{rows, columns / kGroup},
            "int4_matvec: scales must be [rows, columns / 32]");
    require(args.tensors[0].count() == columns, "int4_matvec: x needs one number per column");
    require(args.tensors[3].count() == rows, "int4_matvec: out needs one number per row");
    return {rows, columns};
}

// The GPU consists of these ("streaming multiprocessors"), and each block runs on one of them.
std::size_t core_clusters() {
    static const int count = [] {
        int device = 0, clusters = 0;
        check(cudaGetDevice(&device), "find the GPU");
        check(cudaDeviceGetAttribute(&clusters, cudaDevAttrMultiProcessorCount, device),
              "count the core clusters");
        return clusters;
    }();
    return static_cast<std::size_t>(count);
}

// More blocks keep the GPU busy, but every block first has to load x, and more threads at a time
// compete for space. Measured in the whole model (docs/steps/14-opt-int4-gemv.md): 3 blocks per
// cluster are best for blocks of 160 to 192 threads, and 2 for the MLP's blocks of 544.
template <bool kWide>
void launch_split(const KernelArgs& args, cudaStream_t stream) {
    const auto [rows, columns] = check_sizes(args);
    const std::size_t warps = (columns / kGroup + kWarp - 1) / kWarp;
    require(warps <= 32, "int4_matvec: more than 32,768 columns do not fit into one block");
    // Rounded up, so that there are never a few blocks too many: they would start last, and the
    // whole GPU would wait for them.
    const std::size_t wanted = core_clusters() * (warps <= 8 ? 3 : 2);
    // A GPU with few clusters would get very large blocks, and their sums must fit into the shared
    // memory. This GPU stays below the limit.
    const std::size_t rows_that_fit = kMaxSharedBytes / (warps * sizeof(float));
    const std::size_t rows_per_block = std::min((rows + wanted - 1) / wanted, rows_that_fit);
    const std::size_t blocks = (rows + rows_per_block - 1) / rows_per_block;
    int4_matvec_split_kernel<kWide>
        <<<blocks, warps * kWarp, rows_per_block * warps * sizeof(float), stream>>>(
            args.data<const float>(0), args.data<const std::uint8_t>(1), args.data<const __half>(2),
            args.data<float>(3), rows, columns, rows_per_block);
}

}  // namespace

void int4_matvec_simple(const KernelArgs& args, cudaStream_t stream) {
    const auto [rows, columns] = check_sizes(args);
    int4_matvec_kernel<<<blocks_for(rows), kThreadsPerBlock, 0, stream>>>(
        args.data<const float>(0), args.data<const std::uint8_t>(1), args.data<const __half>(2),
        args.data<float>(3), rows, columns);
}

void int4_matvec_split(const KernelArgs& args, cudaStream_t stream) {
    launch_split<false>(args, stream);
}

void int4_matvec_wide(const KernelArgs& args, cudaStream_t stream) {
    launch_split<true>(args, stream);
}

}  // namespace llm
