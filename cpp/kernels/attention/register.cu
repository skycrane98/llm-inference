#include "runtime/kernel.h"

namespace llm {

// Kernels of this area: head norms, RoPE, KV cache, attention and output gate.
// None yet. cpp/runtime/test_kernels.cu shows how to add one.
void register_attention(KernelRegistry&) {}

}  // namespace llm
