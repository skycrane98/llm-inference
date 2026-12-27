// The part of the engine that processes many prompt tokens at once. All arrays between the kernels
// have one row per token. The state after it is the same as after one token at a time, apart from
// rounding.

#include <algorithm>
#include <stdexcept>

#include "kernels/prefill/prefill.h"
#include "runtime/engine.h"
#include "runtime/gpu.h"

namespace llm {
namespace {

// Tokens at once. On the 27B, 256 are 2% slower. The arrays below need 175 MiB for 512.
constexpr std::size_t kMaxBatch = 512;
constexpr std::size_t kChunk = 64;  // tokens at once in state_chunks
constexpr std::size_t kGroup = 32;  // inputs that share one scale, see round_inputs

// The first rows of a larger array, with another shape.
Tensor first(const Tensor& tensor, std::vector<std::size_t> shape) {
    return part(tensor, 0, std::move(shape));
}

}  // namespace

void Engine::reserve_batch() {
    const std::size_t head_dim = memory_.shape().head_dim;
    if (head_dim != 32 && head_dim != 64 && head_dim != 128 && head_dim != 256) {
        // Fail now, and not in the middle of the first long prompt.
        throw std::invalid_argument("batch_prompts needs a head size of 32, 64, 128 or 256");
    }
    const std::size_t tokens = std::min(kMaxBatch, memory_.plan().max_context);
    std::size_t widest_result = 0, widest_input = hidden_size_, gated = 0, active = 0;
    for (const Layer& layer : layers_) {
        widest_result = std::max(widest_result, layer.gate_up.rows());
        gated = std::max(gated, layer.gate_proj.rows());
        if (const auto* a = std::get_if<Attention>(&layer.mixer)) {
            const std::size_t queries = a->q_proj.rows() / 2;
            widest_result = std::max(widest_result, a->qkv.rows());
            gated = std::max(gated, queries);
            active = std::max(active, queries);
        } else {
            const auto& d = std::get<DeltaNet>(layer.mixer);
            widest_result = std::max(widest_result, d.in_proj_all.rows());
            gated = std::max(gated, d.in_proj_z.rows());
            active = std::max(active, d.in_proj_qkv.rows());
        }
    }
    widest_input = std::max(widest_input, gated);
    batch_ = {.tokens = tokens,
              .x = scratch({tokens, hidden_size_}),
              .normed = scratch({tokens, hidden_size_}),
              .change = scratch({tokens, hidden_size_}),
              .projected = scratch({tokens, widest_result}),
              .active = scratch({tokens, active}),
              .gated = scratch({tokens, gated}),
              .rounded = scratch({tokens, widest_input / 4}),  // INT8 instead of FP32
              .input_scales = scratch({tokens, widest_input / kGroup}),
              .starts = scratch({tokens, widest_input / kGroup})};
    if (settings_.chunk_deltanet) {
        std::size_t heads = 0;
        for (const Layer& layer : layers_) {
            if (const auto* d = std::get_if<DeltaNet>(&layer.mixer)) {
                const auto& table = d->memory.shape;
                if (table[1] % 32 != 0 || table[1] > 128 || table[2] % 32 != 0) {
                    throw std::invalid_argument(
                        "chunk_deltanet needs keys of 32, 64, 96 or 128 numbers, and values with a "
                        "multiple of 32");
                }
                heads = std::max(heads, table[0]);
            }
        }
        if (heads > 0) {
            const std::size_t chunks = (tokens + kChunk - 1) / kChunk;
            batch_.chunk_matrices = scratch({chunks * heads, chunk_matrices_size()});
        }
    }
    embedded_.resize(tokens * hidden_size_);
}

void Engine::multiply_many(const Matrix& matrix, const Tensor& x, const Tensor& out) {
    if (!settings_.round_prompt_inputs) {
        run("int4_matmul", {x, matrix.codes, matrix.scales, out});
        return;
    }
    const std::size_t tokens = x.shape[0], columns = x.shape[1];
    const Tensor rounded{batch_.rounded.data, DType::kU8, {tokens, columns}};
    const Tensor scales = first(batch_.input_scales, {tokens, columns / kGroup});
    const Tensor starts{batch_.starts.data, DType::kI32, {tokens, columns / kGroup}};
    run("round_inputs", {x, rounded, scales, starts});
    run("int4_matmul_int8", {rounded, scales, starts, matrix.codes, matrix.scales, out});
}

void Engine::add_many(std::span<const int> tokens, bool with_scores) {
    has_scores_ = false;
    const std::size_t count = tokens.size();
    const double eps = settings_.norm_eps, position = static_cast<double>(position_);
    const Tensor x = first(batch_.x, {count, hidden_size_});
    const Tensor normed = first(batch_.normed, {count, hidden_size_});
    const Tensor change = first(batch_.change, {count, hidden_size_});
    // The later code and layer_outputs() expect the results of the last token in x_.
    const Tensor last = part(batch_.x, (count - 1) * hidden_size_, {1, hidden_size_});
    const auto keep_last = [&](std::size_t i) {
        check(cudaMemcpyAsync(x_[i].data, last.data, last.bytes(), cudaMemcpyDeviceToDevice,
                              stream_.get()),
              "copy the last token");
    };

    look_up(tokens, x);
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        const Layer& layer = layers_[i];
        run("rms_norm", {x, layer.input_norm, normed}, {eps});
        if (const auto* a = std::get_if<Attention>(&layer.mixer)) {
            const std::size_t head_dim = memory_.shape().head_dim, size = a->q_proj.rows() / 2;
            const Tensor projected = first(batch_.projected, {count, a->qkv.rows()});
            const Tensor queries = first(batch_.active, {count, size / head_dim, head_dim});
            const Tensor gated = first(batch_.gated, {count, size});
            multiply_many(a->qkv, normed, projected);
            run("attention_prepare_batch",
                {projected, a->q_norm, a->k_norm, frequencies_, a->keys, a->values, queries},
                {position, eps});
            run("attention_batch", {queries, a->keys, a->values, projected, gated}, {position});
            multiply_many(a->o_proj, gated, change);
        } else {
            const auto& d = std::get<DeltaNet>(layer.mixer);
            const Tensor projected = first(batch_.projected, {count, d.in_proj_all.rows()});
            const Tensor active = first(batch_.active, {count, d.in_proj_qkv.rows()});
            const Tensor gated = first(batch_.gated, {count, d.in_proj_z.rows()});
            multiply_many(d.in_proj_all, normed, projected);
            run("conv_silu_batch", {projected, d.conv, d.conv_inputs, active});
            if (settings_.chunk_deltanet) {
                const std::size_t chunks = (count + kChunk - 1) / kChunk;
                const Tensor matrices = first(batch_.chunk_matrices,
                                              {chunks * d.memory.shape[0], chunk_matrices_size()});
                run("state_chunks",
                    {d.memory, active, projected, d.a_log, d.dt_bias, d.norm, matrices, gated},
                    {kL2Eps, eps});
            } else {
                run("state_steps", {d.memory, active, projected, d.a_log, d.dt_bias, d.norm, gated},
                    {kL2Eps, eps});
            }
            multiply_many(d.out_proj, gated, change);
        }
        run("residual_add", {x, change, x});

        run("rms_norm", {x, layer.mlp_norm, normed}, {eps});
        const Tensor gate_up = first(batch_.projected, {count, layer.gate_up.rows()});
        const Tensor gated = first(batch_.gated, {count, layer.gate_proj.rows()});
        multiply_many(layer.gate_up, normed, gate_up);
        run("silu_gate_batch", {gate_up, gated});
        multiply_many(layer.down_proj, gated, change);
        run("residual_add", {x, change, x});
        keep_last(i + 1);
    }
    finish(count, with_scores, nullptr);
}

}  // namespace llm
