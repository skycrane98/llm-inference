#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "runtime/gpu.h"
#include "runtime/kernel.h"
#include "runtime/memory_plan.h"

namespace llm {

// All memory of one loaded model: weights, everything it remembers, and scratch space. Allocated
// once, when the object is created, and freed with it. Nothing is allocated while generating.
class ModelMemory {
   public:
    // Throws std::runtime_error with the memory table, before allocating anything, if the model
    // does not fit.
    ModelMemory(ModelShape shape, std::vector<WeightSpec> weights, std::size_t max_context,
                std::size_t scratch);

    // Copies one weight from CPU memory. BF16 weights have one part, INT4 weights have two: codes
    // and scales. Throws std::invalid_argument if type or shape are not the expected ones.
    void upload(const std::string& name, const std::vector<Tensor>& cpu_parts);

    // Copies one weight back into CPU arrays of the right type and shape.
    void read_back(const std::string& name, const std::vector<Tensor>& cpu_parts) const;

    // Where a weight is: one or two arrays, as in `upload`.
    const std::vector<Tensor>& weight(const std::string& name) const;

    // Weights that were never uploaded. They would contain whatever was in the memory before.
    std::vector<std::string> missing_weights() const;

    // What one layer remembers, always two arrays. `layer` counts all layers of the model.
    //   Attention: keys and values, both FP16 [kv heads, max context, head size]
    //   DeltaNet:  memory, FP32 [value heads, key size, value size], and the inputs of the
    //              convolution, FP32 [earlier tokens, channels]
    std::vector<Tensor> state(std::size_t layer) const;

    // Copy the state of one layer to and from CPU arrays, for tests.
    void read_state(std::size_t layer, const std::vector<Tensor>& cpu_parts) const;
    void write_state(std::size_t layer, const std::vector<Tensor>& cpu_parts);

    // Forgets all tokens. The KV cache is not cleared: entries behind the current position are
    // never read.
    void reset_state();

    const ModelShape& shape() const { return shape_; }
    std::byte* scratch() const { return scratch_.data(); }
    const MemoryPlan& plan() const { return plan_; }

   private:
    struct Weight {
        std::vector<Tensor> parts;
        bool on_gpu = true;
        bool uploaded = false;
    };
    const Weight& find(const std::string& name) const;

    ModelShape shape_;
    MemoryPlan plan_;
    std::vector<std::string> names_;  // in the order of the model
    std::unordered_map<std::string, Weight> weights_;

    GpuBuffer gpu_weights_;
    GpuBuffer kv_cache_;
    GpuBuffer recurrent_state_;
    GpuBuffer conv_state_;
    GpuBuffer scratch_;
    std::unique_ptr<std::byte[]> cpu_weights_;
};

}  // namespace llm
