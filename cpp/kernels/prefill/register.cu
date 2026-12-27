#include "kernels/prefill/prefill.h"

namespace llm {

// Kernels of this area: the same calculations as in the other areas, but for many prompt tokens at
// once. The first dimension of their arrays is the token.
void register_prefill(KernelRegistry& registry) {
    constexpr Access kIn = Access::kIn;
    constexpr Access kOut = Access::kOut;
    constexpr Access kInOut = Access::kInOut;

    registry.add({"int4_matmul",
                  "simple",
                  {{"x", DType::kF32, kIn},
                   {"codes", DType::kU8, kIn},
                   {"scales", DType::kF16, kIn},
                   {"out", DType::kF32, kOut}},
                  {},
                  int4_matmul_tiles});
    registry.add({"round_inputs",
                  "simple",
                  {{"x", DType::kF32, kIn},
                   {"rounded", DType::kU8, kOut},
                   {"scales", DType::kF32, kOut},
                   {"starts", DType::kI32, kOut}},
                  {},
                  round_inputs_simple});
    registry.add({"int4_matmul_int8",
                  "simple",
                  {{"rounded", DType::kU8, kIn},
                   {"input_scales", DType::kF32, kIn},
                   {"starts", DType::kI32, kIn},
                   {"codes", DType::kU8, kIn},
                   {"scales", DType::kF16, kIn},
                   {"out", DType::kF32, kOut}},
                  {},
                  int4_matmul_int8_simple});
    registry.add({"silu_gate_batch",
                  "simple",
                  {{"gate_up", DType::kF32, kIn}, {"out", DType::kF32, kOut}},
                  {},
                  silu_gate_batch_simple});
    registry.add({"conv_silu_batch",
                  "simple",
                  {{"x", DType::kF32, kIn},
                   {"weight", DType::kBF16, kIn},
                   {"history", DType::kF32, kInOut},
                   {"out", DType::kF32, kOut}},
                  {},
                  conv_silu_batch_simple});
    registry.add({"state_steps",
                  "simple",
                  {{"memory", DType::kF32, kInOut},
                   {"active", DType::kF32, kIn},
                   {"projected", DType::kF32, kIn},
                   {"a_log", DType::kBF16, kIn},
                   {"dt_bias", DType::kBF16, kIn},
                   {"norm_weight", DType::kBF16, kIn},
                   {"out", DType::kF32, kOut}},
                  {"l2_eps", "norm_eps"},
                  state_steps_simple});
    registry.add({"state_chunks",
                  "simple",
                  {{"memory", DType::kF32, kInOut},
                   {"active", DType::kF32, kIn},
                   {"projected", DType::kF32, kIn},
                   {"a_log", DType::kBF16, kIn},
                   {"dt_bias", DType::kBF16, kIn},
                   {"norm_weight", DType::kBF16, kIn},
                   {"matrices", DType::kF32, kOut},
                   {"out", DType::kF32, kOut}},
                  {"l2_eps", "norm_eps"},
                  state_chunks_simple});
    registry.add({"attention_prepare_batch",
                  "simple",
                  {{"projected", DType::kF32, kIn},
                   {"q_norm", DType::kBF16, kIn},
                   {"k_norm", DType::kBF16, kIn},
                   {"frequencies", DType::kF32, kIn},
                   {"key_cache", DType::kF16, kInOut},
                   {"value_cache", DType::kF16, kInOut},
                   {"queries", DType::kF32, kOut}},
                  {"position", "eps"},
                  attention_prepare_batch_simple});
    registry.add({"attention_batch",
                  "simple",
                  {{"queries", DType::kF32, kIn},
                   {"key_cache", DType::kF16, kIn},
                   {"value_cache", DType::kF16, kIn},
                   {"projected", DType::kF32, kIn},
                   {"out", DType::kF32, kOut}},
                  {"position"},
                  attention_batch_simple});
    registry.add({"attention_batch",
                  "tiles",
                  {{"queries", DType::kF32, kIn},
                   {"key_cache", DType::kF16, kIn},
                   {"value_cache", DType::kF16, kIn},
                   {"projected", DType::kF32, kIn},
                   {"out", DType::kF32, kOut}},
                  {"position"},
                  attention_batch_tiles});
}

}  // namespace llm
