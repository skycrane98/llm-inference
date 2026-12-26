#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>

#include "runtime/kernel.h"

namespace llm {

// Each of these starts one kernel. register.cu lists their parameters.
void rms_norm_simple(const KernelArgs& args, cudaStream_t stream);
void int4_matvec_simple(const KernelArgs& args, cudaStream_t stream);
void int4_matvec_split(const KernelArgs& args, cudaStream_t stream);
void int4_matvec_wide(const KernelArgs& args, cudaStream_t stream);
void silu_gate_simple(const KernelArgs& args, cudaStream_t stream);
void residual_add_simple(const KernelArgs& args, cudaStream_t stream);

constexpr int kThreadsPerBlock = 256;

// Blocks needed for this many threads. The last block usually has threads without work.
inline int blocks_for(std::size_t threads) {
    return static_cast<int>((threads + kThreadsPerBlock - 1) / kThreadsPerBlock);
}

// A kernel that gets arrays of the wrong size reads foreign memory and returns wrong numbers
// without any error. So every launch checks the shapes first.
inline void require(bool condition, const char* message) {
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

}  // namespace llm
