#pragma once

#include <cuda_runtime.h>

#include "runtime/kernel.h"

namespace llm {

// Each of these starts one kernel. register.cu lists their parameters.
void split_query_gate_simple(const KernelArgs& args, cudaStream_t stream);
void rope_simple(const KernelArgs& args, cudaStream_t stream);
void kv_append_simple(const KernelArgs& args, cudaStream_t stream);
void attention_scores_simple(const KernelArgs& args, cudaStream_t stream);
void softmax_simple(const KernelArgs& args, cudaStream_t stream);
void attention_mix_simple(const KernelArgs& args, cudaStream_t stream);
void output_gate_simple(const KernelArgs& args, cudaStream_t stream);
void attention_prepare_simple(const KernelArgs& args, cudaStream_t stream);
void attention_chunks_simple(const KernelArgs& args, cudaStream_t stream);
void attention_finish_simple(const KernelArgs& args, cudaStream_t stream);

}  // namespace llm
