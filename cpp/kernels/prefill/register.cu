#include "kernels/prefill/prefill.h"

namespace llm {

// Kernels of this area: the same calculations as in the other areas, but for many prompt tokens at
// once. The first dimension of their arrays is the token.
void register_prefill(KernelRegistry& registry) {
    constexpr Access kIn = Access::kIn;
    constexpr Access kOut = Access::kOut;

    registry.add({"int4_matmul",
                  "simple",
                  {{"x", DType::kF32, kIn},
                   {"codes", DType::kU8, kIn},
                   {"scales", DType::kF16, kIn},
                   {"out", DType::kF32, kOut}},
                  {},
                  int4_matmul_tiles});
}

}  // namespace llm
