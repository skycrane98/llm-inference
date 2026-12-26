#pragma once

#include <cuda_runtime.h>

#include <cstddef>

#include "runtime/sampling.h"

namespace llm {

// GPU memory that choose_token_on_gpu needs for this many scores.
std::size_t sampling_memory(std::size_t scores);

// The same choice as choose_token, but on the GPU. Returns without waiting. After that, the chosen
// token is the first int in `memory`, which must have sampling_memory(count) bytes.
void choose_token_on_gpu(const float* scores, std::size_t count, const SamplingParams& sampling,
                         double random, void* memory, cudaStream_t stream);

}  // namespace llm
