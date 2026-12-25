#include "runtime/kernel.h"

namespace llm {

// Kernels of this area: RMSNorm, matrix-vector products, SiLU gating and residual add.
// None yet. cpp/runtime/test_kernels.cu shows how to add one.
void register_linear(KernelRegistry&) {}

}  // namespace llm
