#include "runtime/model_memory.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace llm {
namespace {

std::string to_text(const Tensor& tensor) {
    std::string text = std::string(name_of(tensor.dtype)) + " [";
    for (std::size_t i = 0; i < tensor.shape.size(); ++i) {
        text += (i > 0 ? ", " : "") + std::to_string(tensor.shape[i]);
    }
    return text + "]";
}

std::vector<Tensor> parts_at(const WeightSpec& spec, std::byte* start, const WeightPlace& place) {
    if (spec.format == WeightFormat::kBF16) {
        return {{start + place.codes, DType::kBF16, spec.shape}};
    }
    return {{start + place.codes, DType::kU8, spec.codes_shape()},
            {start + place.scales, DType::kF16, spec.scales_shape()}};
}

constexpr cudaMemcpyKind kCpuToGpu = cudaMemcpyHostToDevice;
constexpr cudaMemcpyKind kGpuToCpu = cudaMemcpyDeviceToHost;
constexpr cudaMemcpyKind kCpuToCpu = cudaMemcpyHostToHost;

// Copies arrays one by one, after checking that types and shapes agree. `what` is for the errors.
void copy_parts(const std::string& what, const std::vector<Tensor>& to,
                const std::vector<Tensor>& from, cudaMemcpyKind direction) {
    if (to.size() != from.size()) {
        throw std::invalid_argument(what + ": expected " + std::to_string(to.size()) +
                                    " array(s), got " + std::to_string(from.size()));
    }
    for (std::size_t i = 0; i < to.size(); ++i) {
        if (to[i].dtype != from[i].dtype || to[i].shape != from[i].shape) {
            throw std::invalid_argument(what + ": cannot copy " + to_text(from[i]) + " to " +
                                        to_text(to[i]));
        }
    }
    for (std::size_t i = 0; i < to.size(); ++i) {
        check(cudaMemcpy(to[i].data, from[i].data, to[i].bytes(), direction),
              ("copy " + what).c_str());
    }
}

}  // namespace

ModelMemory::ModelMemory(ModelShape shape, std::vector<WeightSpec> weights, std::size_t max_context,
                         std::size_t scratch)
    : shape_(std::move(shape)), plan_(plan_memory(shape_, weights, max_context, scratch)) {
    // On Windows, cudaMalloc does not fail when the GPU is full. It continues in CPU memory, which
    // the GPU reads about 30 times slower (tests/runtime/measure_full_gpu.py). Without this check,
    // a model that is slightly too large would load and then run very slowly.
    require_fit(plan_, free_gpu_memory());

    gpu_weights_ = GpuBuffer(plan_.gpu_weights);
    kv_cache_ = GpuBuffer(plan_.kv_cache);
    recurrent_state_ = GpuBuffer(plan_.recurrent_state);
    conv_state_ = GpuBuffer(plan_.conv_state);
    scratch_ = GpuBuffer(plan_.scratch);
    // "for_overwrite": not set to zero first, because the upload replaces everything.
    cpu_weights_ = std::make_unique_for_overwrite<std::byte[]>(plan_.cpu_weights);

    for (std::size_t i = 0; i < weights.size(); ++i) {
        const WeightSpec& spec = weights[i];
        std::byte* base = spec.on_gpu ? gpu_weights_.data() : cpu_weights_.get();
        Weight weight{parts_at(spec, base, plan_.weight_places[i]), spec.on_gpu, false};
        if (!weights_.emplace(spec.name, std::move(weight)).second) {
            throw std::invalid_argument(spec.name + " is listed twice");
        }
        names_.push_back(spec.name);
    }
    reset_state();
}

void ModelMemory::upload(const std::string& name, const std::vector<Tensor>& cpu_parts) {
    const Weight& weight = find(name);
    copy_parts(name, weight.parts, cpu_parts, weight.on_gpu ? kCpuToGpu : kCpuToCpu);
    weights_.at(name).uploaded = true;
}

void ModelMemory::read_back(const std::string& name, const std::vector<Tensor>& cpu_parts) const {
    const Weight& weight = find(name);
    copy_parts(name, cpu_parts, weight.parts, weight.on_gpu ? kGpuToCpu : kCpuToCpu);
}

const std::vector<Tensor>& ModelMemory::weight(const std::string& name) const {
    return find(name).parts;
}

std::vector<std::string> ModelMemory::missing_weights() const {
    std::vector<std::string> missing;
    for (const std::string& name : names_) {
        if (!weights_.at(name).uploaded) {
            missing.push_back(name);
        }
    }
    return missing;
}

const ModelMemory::Weight& ModelMemory::find(const std::string& name) const {
    const auto entry = weights_.find(name);
    if (entry == weights_.end()) {
        throw std::invalid_argument("the model has no weight " + name);
    }
    return entry->second;
}

std::vector<Tensor> ModelMemory::state(std::size_t layer) const {
    if (layer >= shape_.layers.size()) {
        throw std::invalid_argument("the model has no layer " + std::to_string(layer));
    }
    const LayerType type = shape_.layers[layer];
    // Position of this layer among the layers of the same type.
    const auto index = static_cast<std::size_t>(
        std::count(shape_.layers.begin(), shape_.layers.begin() + layer, type));

    if (type == LayerType::kAttention) {
        const std::size_t half = kv_half_bytes(shape_, plan_.max_context);
        std::byte* keys = kv_cache_.data() + 2 * index * half;
        const std::vector<std::size_t> size = {shape_.kv_heads, plan_.max_context, shape_.head_dim};
        return {{keys, DType::kF16, size}, {keys + half, DType::kF16, size}};
    }
    return {{recurrent_state_.data() + index * recurrent_layer_bytes(shape_),
             DType::kF32,
             {shape_.value_heads, shape_.key_dim, shape_.value_dim}},
            {conv_state_.data() + index * conv_layer_bytes(shape_),
             DType::kF32,
             {shape_.conv_history, shape_.conv_channels}}};
}

void ModelMemory::read_state(std::size_t layer, const std::vector<Tensor>& cpu_parts) const {
    copy_parts("state of layer " + std::to_string(layer), cpu_parts, state(layer), kGpuToCpu);
}

void ModelMemory::write_state(std::size_t layer, const std::vector<Tensor>& cpu_parts) {
    copy_parts("state of layer " + std::to_string(layer), state(layer), cpu_parts, kCpuToGpu);
}

void ModelMemory::reset_state() {
    const auto clear = [](const GpuBuffer& buffer, std::size_t bytes) {
        if (bytes > 0) {
            check(cudaMemset(buffer.data(), 0, bytes), "clear the model's state");
        }
    };
    clear(recurrent_state_, plan_.recurrent_state);
    clear(conv_state_, plan_.conv_state);
}

}  // namespace llm
