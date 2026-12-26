#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "runtime/kernel.h"

namespace llm {

// Each of these starts one kernel. register.cu lists their parameters.
void rms_norm_simple(const KernelArgs& args, cudaStream_t stream);
void rms_norm_parallel(const KernelArgs& args, cudaStream_t stream);
void int4_matvec_simple(const KernelArgs& args, cudaStream_t stream);
void int4_matvec_split(const KernelArgs& args, cudaStream_t stream);
void int4_matvec_wide(const KernelArgs& args, cudaStream_t stream);
void silu_gate_simple(const KernelArgs& args, cudaStream_t stream);
void residual_add_simple(const KernelArgs& args, cudaStream_t stream);

constexpr int kThreadsPerBlock = 256;
constexpr std::size_t kWarp = 32;  // threads that run in step

// Blocks needed for this many threads. The last block usually has threads without work.
inline int blocks_for(std::size_t threads) {
    return static_cast<int>((threads + kThreadsPerBlock - 1) / kThreadsPerBlock);
}

// Adds up one number of each of the 32 threads of a warp. Every thread gets the result.
inline __device__ float warp_sum(float value) {
    for (int distance = kWarp / 2; distance > 0; distance /= 2) {
        value += __shfl_xor_sync(0xffffffff, value, distance);
    }
    return value;
}

// Adds up one number of each thread of the block. Every thread gets the result.
// `sums` is shared memory with one number per warp.
inline __device__ float block_sum(float value, float* sums) {
    const unsigned warp = threadIdx.x / kWarp;
    value = warp_sum(value);
    if (threadIdx.x % kWarp == 0) {
        sums[warp] = value;
    }
    __syncthreads();
    float total = 0;
    for (unsigned w = 0; w < blockDim.x / kWarp; ++w) {
        total += sums[w];
    }
    __syncthreads();  // only now may the next call overwrite `sums`
    return total;
}

// BF16 is the upper half of an FP32 number, so shifting it back is an exact conversion.
inline __device__ float bf16_to_float(std::uint16_t bits) {
    return __uint_as_float(static_cast<unsigned>(bits) << 16);
}

// A kernel that gets arrays of the wrong size reads foreign memory and returns wrong numbers
// without any error. So every launch checks the shapes first.
inline void require(bool condition, const char* message) {
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

}  // namespace llm
