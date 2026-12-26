#include "kernels/deltanet/deltanet.h"

namespace llm {

// Kernels of this area: everything that Gated DeltaNet needs besides the matrix products and
// silu_gate of the linear area. All of them calculate in FP32, and the state is FP32 too.
void register_deltanet(KernelRegistry& registry) {
    constexpr Access kIn = Access::kIn;
    constexpr Access kOut = Access::kOut;
    constexpr Access kInOut = Access::kInOut;

    registry.add({"conv_step",
                  "simple",
                  {{"x", DType::kF32, kIn},
                   {"weight", DType::kBF16, kIn},
                   {"history", DType::kF32, kInOut},
                   {"out", DType::kF32, kOut}},
                  {},
                  conv_step_simple});
    registry.add(
        {"silu", "simple", {{"x", DType::kF32, kIn}, {"out", DType::kF32, kOut}}, {}, silu_simple});
    registry.add({"l2_norm",
                  "simple",
                  {{"x", DType::kF32, kIn}, {"out", DType::kF32, kOut}},
                  {"eps", "scale"},
                  l2_norm_simple});
    registry.add({"sigmoid",
                  "simple",
                  {{"x", DType::kF32, kIn}, {"out", DType::kF32, kOut}},
                  {},
                  sigmoid_simple});
    registry.add({"decay_factor",
                  "simple",
                  {{"x", DType::kF32, kIn},
                   {"a_log", DType::kBF16, kIn},
                   {"dt_bias", DType::kBF16, kIn},
                   {"out", DType::kF32, kOut}},
                  {},
                  decay_factor_simple});
    registry.add({"state_decay",
                  "simple",
                  {{"memory", DType::kF32, kInOut}, {"decay", DType::kF32, kIn}},
                  {},
                  state_decay_simple});
    registry.add(
        {"state_read",
         "simple",
         {{"memory", DType::kF32, kIn}, {"vector", DType::kF32, kIn}, {"out", DType::kF32, kOut}},
         {},
         state_read_simple});
    registry.add({"state_update",
                  "simple",
                  {{"memory", DType::kF32, kInOut},
                   {"key", DType::kF32, kIn},
                   {"value", DType::kF32, kIn},
                   {"remembered", DType::kF32, kIn},
                   {"beta", DType::kF32, kIn}},
                  {},
                  state_update_simple});
    registry.add(
        {"head_norm",
         "simple",
         {{"x", DType::kF32, kIn}, {"weight", DType::kBF16, kIn}, {"out", DType::kF32, kOut}},
         {"eps"},
         head_norm_simple});

    // Two kernels that do the work of all the others, plus silu_gate.
    registry.add({"conv_silu",
                  "simple",
                  {{"x", DType::kF32, kIn},
                   {"weight", DType::kBF16, kIn},
                   {"history", DType::kF32, kInOut},
                   {"out", DType::kF32, kOut}},
                  {},
                  conv_silu_simple});
    registry.add({"state_step",
                  "simple",
                  {{"memory", DType::kF32, kInOut},
                   {"query", DType::kF32, kIn},
                   {"key", DType::kF32, kIn},
                   {"value", DType::kF32, kIn},
                   {"a", DType::kF32, kIn},
                   {"b", DType::kF32, kIn},
                   {"a_log", DType::kBF16, kIn},
                   {"dt_bias", DType::kBF16, kIn},
                   {"norm_weight", DType::kBF16, kIn},
                   {"gate", DType::kF32, kIn},
                   {"out", DType::kF32, kOut}},
                  {"l2_eps", "norm_eps"},
                  state_step_simple});
}

}  // namespace llm
