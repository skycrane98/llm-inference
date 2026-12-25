#pragma once

#include <vector>

#include "runtime/kernel.h"

namespace llm {

// Runs one kernel on arrays in CPU memory, for tests. Copies all arrays to the GPU, runs the kernel
// once, and copies those that it may change back into the same CPU memory. Returns the GPU time in
// seconds.
//
// Throws std::runtime_error if the kernel writes just before or after one of its arrays. Nothing
// else would notice: the GPU lets a kernel write into any memory of its own process.
double run_kernel(const Kernel& kernel, const std::vector<Tensor>& cpu_tensors,
                  const std::vector<double>& numbers);

}  // namespace llm
