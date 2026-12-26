#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace llm {

enum class LayerType { kAttention, kDeltaNet };

// The sizes that decide how much a model remembers. They come from its config.json.
struct ModelShape {
    std::vector<LayerType> layers;
    // Attention
    std::size_t kv_heads = 0;
    std::size_t head_dim = 0;
    // Gated DeltaNet
    std::size_t value_heads = 0;
    std::size_t key_dim = 0;
    std::size_t value_dim = 0;
    std::size_t conv_channels = 0;
    std::size_t conv_history = 0;  // earlier tokens that the convolution looks at

    std::size_t layer_count(LayerType type) const;
};

enum class WeightFormat {
    kBF16,
    kInt4,  // codes and scales, see WeightSpec::codes_shape and scales_shape
};

struct WeightSpec {
    std::string name;
    std::vector<std::size_t> shape;
    WeightFormat format = WeightFormat::kBF16;
    // The embedding table can stay in CPU memory: a token needs only one of its rows.
    bool on_gpu = true;

    // INT4: two 4-bit codes per byte, and one FP16 scale for every 32 weights of a row.
    static constexpr std::size_t kGroup = 32;
    std::vector<std::size_t> codes_shape() const { return {shape[0], shape[1] / 2}; }
    std::vector<std::size_t> scales_shape() const { return {shape[0], shape[1] / kGroup}; }
};

// Where a weight begins, within GPU or CPU weights. BF16 weights have only the first part.
struct WeightPlace {
    std::size_t codes = 0;
    std::size_t scales = 0;
};

// Where every byte goes. It is calculated completely before anything is allocated.
struct MemoryPlan {
    std::size_t max_context = 0;
    // One per weight. INT4 matrices that follow each other and have the same number of columns lie
    // directly behind each other: first the codes of all of them, then their scales. Together they
    // look like one matrix with more rows, so one kernel can multiply all of them.
    std::vector<WeightPlace> weight_places;

    std::size_t gpu_weights = 0;
    std::size_t kv_cache = 0;
    std::size_t recurrent_state = 0;
    std::size_t conv_state = 0;
    std::size_t scratch = 0;  // results that live only while one token is calculated

    std::size_t cpu_weights = 0;

    std::size_t kv_cache_per_token = 0;

    std::size_t gpu_total() const {
        return gpu_weights + kv_cache + recurrent_state + conv_state + scratch;
    }
};

// Bytes of one layer's keys, or of its values. Rounded up, so that the next array is aligned.
std::size_t kv_half_bytes(const ModelShape& shape, std::size_t max_context);
std::size_t recurrent_layer_bytes(const ModelShape& shape);
std::size_t conv_layer_bytes(const ModelShape& shape);

// Throws std::invalid_argument for impossible sizes.
MemoryPlan plan_memory(const ModelShape& shape, const std::vector<WeightSpec>& weights,
                       std::size_t max_context, std::size_t scratch);

// The plan as a table, compared with the free GPU memory.
std::string describe(const MemoryPlan& plan, std::size_t free_bytes);

// Throws std::runtime_error with the table and the largest possible context if it does not fit.
void require_fit(const MemoryPlan& plan, std::size_t free_bytes);

}  // namespace llm
