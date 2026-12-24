#pragma once

#include <cstddef>

namespace llm {

// Computes out[i] = a[i] + b[i] on the GPU. All pointers are ordinary CPU memory.
// Throws std::runtime_error if any CUDA call fails.
void add(const float* a, const float* b, float* out, std::size_t n);

}  // namespace llm
