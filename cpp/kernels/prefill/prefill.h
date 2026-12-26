#pragma once

#include <cuda_runtime.h>

#include "runtime/kernel.h"

namespace llm {

// Kernels that process many tokens of a prompt at once. Each of these starts one kernel.
// register.cu lists their parameters.
void int4_matmul_tiles(const KernelArgs& args, cudaStream_t stream);
void round_inputs_simple(const KernelArgs& args, cudaStream_t stream);
void int4_matmul_int8_simple(const KernelArgs& args, cudaStream_t stream);
void silu_gate_batch_simple(const KernelArgs& args, cudaStream_t stream);
void conv_silu_batch_simple(const KernelArgs& args, cudaStream_t stream);
void state_steps_simple(const KernelArgs& args, cudaStream_t stream);
void state_chunks_simple(const KernelArgs& args, cudaStream_t stream);
// How many numbers state_chunks prepares for each head and chunk of 64 tokens.
std::size_t chunk_matrices_size();
void attention_prepare_batch_simple(const KernelArgs& args, cudaStream_t stream);
void attention_batch_simple(const KernelArgs& args, cudaStream_t stream);
void attention_batch_tiles(const KernelArgs& args, cudaStream_t stream);

}  // namespace llm
