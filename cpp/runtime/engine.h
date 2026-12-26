#pragma once

#include <cstddef>
#include <functional>
#include <initializer_list>
#include <span>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include "runtime/gpu.h"
#include "runtime/kernel.h"
#include "runtime/model_memory.h"
#include "runtime/sampling.h"

namespace llm {

// What the engine must know about a model besides the shapes of its weights.
struct EngineSettings {
    double norm_eps = 0;
    std::vector<float> rope_frequencies;
    // Kernel name -> variant. All kernels that are not listed use "simple".
    std::unordered_map<std::string, std::string> kernel_variants;
};

enum class StopReason { kMaxTokens, kStopToken, kCallback, kContextFull };

// Everything the model remembers after some tokens, in CPU memory.
struct EngineSnapshot {
    std::size_t position = 0;
    std::vector<std::byte> state;  // of all layers, one after the other
    std::vector<float> scores;     // empty if they were not calculated
};

// Runs a model with INT4 weights, one token at a time. It launches every kernel of a token without
// waiting: the stream keeps them in order. The CPU waits once, at the end of the token.
//
// If a method throws in the middle of a token, call `reset` or `restore` before continuing.
class Engine {
   public:
    // All weights must be uploaded. `memory` must live longer than the engine.
    Engine(ModelMemory& memory, EngineSettings settings);

    void reset();

    // Adds prompt tokens to the state. `after_token` is called after each one, and may throw to
    // interrupt a long prompt. Throws std::invalid_argument, without changing the state, if there
    // are no tokens, if they do not fit, or if one is not in the vocabulary.
    void prefill(std::span<const int> tokens, const std::function<void()>& after_token);

    // Generates up to `max_tokens`. Every token is in the state before `on_token` gets it.
    StopReason decode(std::size_t max_tokens, const SamplingParams& sampling,
                      std::span<const int> stop_tokens, const std::function<bool(int)>& on_token);

    // The scores for the next token. Throws std::logic_error if there was no prompt.
    const std::vector<float>& scores() const;

    EngineSnapshot snapshot() const;
    void restore(const EngineSnapshot& snapshot);

    std::size_t position() const { return position_; }

    // What each layer returned for the last token, [layers, hidden size]. For tests.
    Tensor layer_outputs() const;

   private:
    struct Matrix {
        Tensor codes, scales;
        std::size_t rows() const { return codes.shape[0]; }
    };
    struct Attention {
        Matrix q_proj, k_proj, v_proj, o_proj;
        Tensor q_norm, k_norm;
        Tensor keys, values;  // the KV cache
    };
    struct DeltaNet {
        Matrix in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj;
        Tensor conv, a_log, dt_bias, norm;
        Tensor memory, conv_inputs;  // the state
    };
    struct Layer {
        Tensor input_norm, mlp_norm;
        std::variant<Attention, DeltaNet> mixer;
        Matrix gate_proj, up_proj, down_proj;
    };

    Matrix matrix(const std::string& name) const;
    Tensor small_weight(const std::string& name) const;
    Layer find_layer(std::size_t index) const;

    // A new array in scratch memory, for results that live only while one token is calculated.
    Tensor scratch(std::vector<std::size_t> shape);

    // Adds one token to the state. The scores are only calculated if they are needed.
    void add(int token, bool with_scores);
    void look_up(int token, const Tensor& out);
    // Each returns where its result is.
    Tensor attention(const Attention& layer, const Tensor& x);
    Tensor deltanet(const DeltaNet& layer, const Tensor& x);
    Tensor mlp(const Layer& layer, const Tensor& x);

    // Starts one kernel, with its arguments in the order of its register.cu.
    void run(const char* kernel, std::initializer_list<Tensor> tensors,
             std::initializer_list<double> numbers = {});
    void multiply(const Matrix& matrix, const Tensor& x, const Tensor& out);

    // Calls `copy(gpu, gpu row distance, rows, bytes per row)` for every used part of the state.
    template <typename Copy>
    void for_each_state_part(std::size_t tokens, const Copy& copy) const;

    ModelMemory& memory_;
    EngineSettings settings_;
    std::unordered_map<std::string, const Kernel*> kernels_;
    Stream stream_;

    std::vector<Layer> layers_;
    std::vector<Tensor> embedding_;  // codes and scales, in CPU memory
    Tensor final_norm_;
    Matrix output_layer_;

    std::size_t hidden_size_ = 0;
    std::size_t scratch_used_ = 0;
    Tensor frequencies_;
    std::vector<Tensor> x_;  // the input of each layer, and at the end the output of the last

    // Results within a layer. Every layer overwrites those of the layer before it.
    struct {
        Tensor normed, change, after_mixer;
        Tensor gate, up;
    } mlp_;
    struct {
        Tensor projected, queries, gate, keys, values, normed_queries, normed_keys;
        Tensor rotated_queries, rotated_keys, scores, shares, mixed, gated;
    } attention_;
    struct {
        Tensor projected, mixed, active, queries, keys, a, b, decay, beta;
        Tensor remembered, found, normed, z, gated;
    } deltanet_;
    Tensor scores_on_gpu_;

    std::size_t position_ = 0;  // tokens in the state
    std::vector<float> embedded_;
    std::vector<float> scores_;
    bool has_scores_ = false;
};

}  // namespace llm
