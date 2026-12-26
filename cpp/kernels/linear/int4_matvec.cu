#include <cuda_fp16.h>

#include "kernels/linear/linear.h"

namespace llm {
namespace {

constexpr std::size_t kGroup = 32;  // neighbouring weights of a row that share one scale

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

}  // namespace

void int4_matvec_simple(const KernelArgs& args, cudaStream_t stream) {
    const auto& codes = args.tensors[1].shape;
    require(codes.size() == 2 && codes[0] > 0 && codes[1] > 0,
            "int4_matvec: codes must be [rows, columns / 2]");
    const std::size_t rows = codes[0], columns = codes[1] * 2;
    require(columns % kGroup == 0, "int4_matvec: the matrix needs a multiple of 32 columns");
    require(args.tensors[2].shape == std::vector<std::size_t>{rows, columns / kGroup},
            "int4_matvec: scales must be [rows, columns / 32]");
    require(args.tensors[0].count() == columns, "int4_matvec: x needs one number per column");
    require(args.tensors[3].count() == rows, "int4_matvec: out needs one number per row");
    int4_matvec_kernel<<<blocks_for(rows), kThreadsPerBlock, 0, stream>>>(
        args.data<const float>(0), args.data<const std::uint8_t>(1), args.data<const __half>(2),
        args.data<float>(3), rows, columns);
}

}  // namespace llm
