#include "kernels/linear/linear.h"

namespace llm {

// Kernels of this area: RMSNorm, matrix-vector products, SiLU gating and residual add. Together
// they are the MLP half of a layer. All of them calculate in FP32.
void register_linear(KernelRegistry& registry) {
    constexpr Access kIn = Access::kIn;
    constexpr Access kOut = Access::kOut;

    const std::vector<TensorParam> rms_norm = {
        {"x", DType::kF32, kIn}, {"weight", DType::kBF16, kIn}, {"out", DType::kF32, kOut}};
    registry.add({"rms_norm", "simple", rms_norm, {"eps"}, rms_norm_simple});
    registry.add({"rms_norm", "parallel", rms_norm, {"eps"}, rms_norm_parallel});
    const std::vector<TensorParam> int4_matvec = {{"x", DType::kF32, kIn},
                                                  {"codes", DType::kU8, kIn},
                                                  {"scales", DType::kF16, kIn},
                                                  {"out", DType::kF32, kOut}};
    registry.add({"int4_matvec", "simple", int4_matvec, {}, int4_matvec_simple});
    registry.add({"int4_matvec", "split", int4_matvec, {}, int4_matvec_split});
    registry.add({"int4_matvec", "wide", int4_matvec, {}, int4_matvec_wide});
    registry.add(
        {"silu_gate",
         "simple",
         {{"gate", DType::kF32, kIn}, {"up", DType::kF32, kIn}, {"out", DType::kF32, kOut}},
         {},
         silu_gate_simple});
    registry.add(
        {"residual_add",
         "simple",
         {{"x", DType::kF32, kIn}, {"change", DType::kF32, kIn}, {"out", DType::kF32, kOut}},
         {},
         residual_add_simple});
}

}  // namespace llm
