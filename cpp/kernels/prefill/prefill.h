#pragma once

#include <cuda_runtime.h>

#include "runtime/kernel.h"

namespace llm {

// Kernels that process many tokens of a prompt at once. Each of these starts one kernel.
// register.cu lists their parameters.
void int4_matmul_tiles(const KernelArgs& args, cudaStream_t stream);

}  // namespace llm
