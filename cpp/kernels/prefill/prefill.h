#pragma once

#include <cuda_runtime.h>

#include "runtime/kernel.h"

namespace llm {

// Kernels that process many tokens of a prompt at once. Each of these starts one kernel.
// register.cu lists their parameters.
void int4_matmul_tiles(const KernelArgs& args, cudaStream_t stream);
void round_inputs_simple(const KernelArgs& args, cudaStream_t stream);
void int4_matmul_int8_simple(const KernelArgs& args, cudaStream_t stream);

}  // namespace llm
