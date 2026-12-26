#include "kernels/attention/attention.h"

namespace llm {

// Kernels of this area: everything that attention needs besides the matrix products and norms of
// the linear area. All of them calculate in FP32. Only the KV cache is FP16.
void register_attention(KernelRegistry& registry) {
    constexpr Access kIn = Access::kIn;
    constexpr Access kOut = Access::kOut;
    constexpr Access kInOut = Access::kInOut;

    registry.add({"split_query_gate",
                  "simple",
                  {{"projected", DType::kF32, kIn},
                   {"queries", DType::kF32, kOut},
                   {"gate", DType::kF32, kOut}},
                  {},
                  split_query_gate_simple});
    registry.add(
        {"rope",
         "simple",
         {{"x", DType::kF32, kIn}, {"frequencies", DType::kF32, kIn}, {"out", DType::kF32, kOut}},
         {"position"},
         rope_simple});
    registry.add({"kv_append",
                  "simple",
                  {{"x", DType::kF32, kIn}, {"cache", DType::kF16, kInOut}},
                  {"position"},
                  kv_append_simple});
    registry.add(
        {"attention_scores",
         "simple",
         {{"queries", DType::kF32, kIn}, {"keys", DType::kF16, kIn}, {"scores", DType::kF32, kOut}},
         {},
         attention_scores_simple});
    registry.add({"softmax",
                  "simple",
                  {{"scores", DType::kF32, kIn}, {"out", DType::kF32, kOut}},
                  {},
                  softmax_simple});
    registry.add({"attention_mix",
                  "simple",
                  {{"attention", DType::kF32, kIn},
                   {"values", DType::kF16, kIn},
                   {"out", DType::kF32, kOut}},
                  {},
                  attention_mix_simple});
    registry.add({"output_gate",
                  "simple",
                  {{"x", DType::kF32, kIn}, {"gate", DType::kF32, kIn}, {"out", DType::kF32, kOut}},
                  {},
                  output_gate_simple});

    // Three kernels that do the work of all the others, plus the norms of queries and keys.
    registry.add({"attention_prepare",
                  "simple",
                  {{"projected", DType::kF32, kIn},
                   {"keys", DType::kF32, kIn},
                   {"values", DType::kF32, kIn},
                   {"q_norm", DType::kBF16, kIn},
                   {"k_norm", DType::kBF16, kIn},
                   {"frequencies", DType::kF32, kIn},
                   {"key_cache", DType::kF16, kInOut},
                   {"value_cache", DType::kF16, kInOut},
                   {"queries", DType::kF32, kOut}},
                  {"position", "eps"},
                  attention_prepare_simple});
    registry.add({"attention_chunks",
                  "simple",
                  {{"queries", DType::kF32, kIn},
                   {"key_cache", DType::kF16, kIn},
                   {"value_cache", DType::kF16, kIn},
                   {"out", DType::kF32, kOut}},
                  {"tokens"},
                  attention_chunks_simple});
    registry.add({"attention_finish",
                  "simple",
                  {{"chunks", DType::kF32, kIn},
                   {"projected", DType::kF32, kIn},
                   {"out", DType::kF32, kOut}},
                  {},
                  attention_finish_simple});
}

}  // namespace llm
