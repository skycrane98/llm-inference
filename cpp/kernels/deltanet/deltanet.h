#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "runtime/kernel.h"

namespace llm {

// Each of these starts one kernel. register.cu lists their parameters.
void conv_step_simple(const KernelArgs& args, cudaStream_t stream);
void silu_simple(const KernelArgs& args, cudaStream_t stream);
void l2_norm_simple(const KernelArgs& args, cudaStream_t stream);
void sigmoid_simple(const KernelArgs& args, cudaStream_t stream);
void decay_factor_simple(const KernelArgs& args, cudaStream_t stream);
void state_decay_simple(const KernelArgs& args, cudaStream_t stream);
void state_read_simple(const KernelArgs& args, cudaStream_t stream);
void state_update_simple(const KernelArgs& args, cudaStream_t stream);
void head_norm_simple(const KernelArgs& args, cudaStream_t stream);
void conv_silu_simple(const KernelArgs& args, cudaStream_t stream);
void state_step_simple(const KernelArgs& args, cudaStream_t stream);

}  // namespace llm
