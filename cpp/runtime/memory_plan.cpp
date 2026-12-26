#include "runtime/memory_plan.h"

#include <algorithm>
#include <format>
#include <stdexcept>
#include <string_view>

#include "runtime/gpu.h"

namespace llm {
namespace {

std::size_t count(const std::vector<std::size_t>& shape) {
    std::size_t n = 1;
    for (const std::size_t size : shape) {
        n *= size;
    }
    return n;
}

void check_weight(const WeightSpec& weight) {
    if (weight.shape.empty() || count(weight.shape) == 0) {
        throw std::invalid_argument(weight.name + ": a weight needs at least one element");
    }
    if (weight.format == WeightFormat::kInt4 &&
        (weight.shape.size() != 2 || weight.shape[1] % WeightSpec::kGroup != 0)) {
        throw std::invalid_argument(weight.name +
                                    ": INT4 needs a matrix with a multiple of 32 columns");
    }
}

bool can_be_one_matrix(const WeightSpec& a, const WeightSpec& b) {
    return a.format == WeightFormat::kInt4 && b.format == WeightFormat::kInt4 &&
           a.on_gpu == b.on_gpu && a.shape[1] == b.shape[1];
}

// The largest context that fits, or 0 if even one token does not.
std::size_t largest_context(const MemoryPlan& plan, std::size_t free_bytes) {
    const std::size_t fixed = plan.gpu_total() - plan.kv_cache;
    if (plan.kv_cache_per_token == 0 || free_bytes <= fixed) {
        return 0;
    }
    return (free_bytes - fixed) / plan.kv_cache_per_token;
}

}  // namespace

std::size_t ModelShape::layer_count(LayerType type) const {
    return static_cast<std::size_t>(std::ranges::count(layers, type));
}

std::size_t kv_half_bytes(const ModelShape& shape, std::size_t max_context) {
    return align_up(shape.kv_heads * max_context * shape.head_dim * 2);  // FP16
}

std::size_t recurrent_layer_bytes(const ModelShape& shape) {
    return align_up(shape.value_heads * shape.key_dim * shape.value_dim * 4);  // FP32
}

std::size_t conv_layer_bytes(const ModelShape& shape) {
    return align_up(shape.conv_history * shape.conv_channels * 4);  // FP32
}

MemoryPlan plan_memory(const ModelShape& shape, const std::vector<WeightSpec>& weights,
                       std::size_t max_context, std::size_t scratch) {
    if (max_context == 0) {
        throw std::invalid_argument("max_context must be at least 1");
    }
    MemoryPlan plan;
    plan.max_context = max_context;
    std::ranges::for_each(weights, check_weight);
    plan.weight_places.resize(weights.size());
    for (std::size_t first = 0, next = 0; first < weights.size(); first = next) {
        next = first + 1;
        while (next < weights.size() && can_be_one_matrix(weights[first], weights[next])) {
            ++next;
        }
        std::size_t& end = weights[first].on_gpu ? plan.gpu_weights : plan.cpu_weights;
        if (weights[first].format == WeightFormat::kBF16) {
            plan.weight_places[first].codes = end;
            end += align_up(count(weights[first].shape) * 2);
            continue;
        }
        for (std::size_t i = first; i < next; ++i) {
            plan.weight_places[i].codes = end;
            end += count(weights[i].codes_shape());
        }
        end = align_up(end);
        for (std::size_t i = first; i < next; ++i) {
            plan.weight_places[i].scales = end;
            end += count(weights[i].scales_shape()) * 2;  // FP16
        }
        end = align_up(end);
    }
    const std::size_t attention_layers = shape.layer_count(LayerType::kAttention);
    const std::size_t deltanet_layers = shape.layer_count(LayerType::kDeltaNet);
    plan.kv_cache = attention_layers * 2 * kv_half_bytes(shape, max_context);
    plan.kv_cache_per_token = attention_layers * 2 * shape.kv_heads * shape.head_dim * 2;
    plan.recurrent_state = deltanet_layers * recurrent_layer_bytes(shape);
    plan.conv_state = deltanet_layers * conv_layer_bytes(shape);
    plan.scratch = align_up(scratch);
    return plan;
}

std::string describe(const MemoryPlan& plan, std::size_t free_bytes) {
    std::string text;
    const auto line = [&](std::string_view label, std::size_t bytes) {
        const double mib = static_cast<double>(bytes) / (1 << 20);
        text += std::format("  {:<20}{:>10.1f} MiB\n", label, mib);
    };
    text += std::format("GPU memory for {} tokens of context\n", plan.max_context);
    line("Weights", plan.gpu_weights);
    line("KV cache", plan.kv_cache);
    line("DeltaNet memory", plan.recurrent_state);
    line("Convolution inputs", plan.conv_state);
    line("Scratch", plan.scratch);
    line("Total", plan.gpu_total());
    line("Free now", free_bytes);
    text += std::format("Longest context that the memory allows: {} tokens\n",
                        largest_context(plan, free_bytes));
    if (plan.cpu_weights > 0) {
        text += "CPU memory\n";
        line("Embedding table", plan.cpu_weights);
    }
    return text;
}

void require_fit(const MemoryPlan& plan, std::size_t free_bytes) {
    if (plan.gpu_total() > free_bytes) {
        throw std::runtime_error(
            std::format("{} tokens of context do not fit into the GPU memory.\n{}",
                        plan.max_context, describe(plan, free_bytes)));
    }
}

}  // namespace llm
