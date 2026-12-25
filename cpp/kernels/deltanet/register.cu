#include "runtime/kernel.h"

namespace llm {

// Kernels of this area: convolution step, L2 norm, decay, update, readout and gated norm.
// None yet. cpp/runtime/test_kernels.cu shows how to add one.
void register_deltanet(KernelRegistry&) {}

}  // namespace llm
