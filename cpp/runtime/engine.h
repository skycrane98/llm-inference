#pragma once

#include <cstddef>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include "runtime/gpu.h"
#include "runtime/kernel.h"
#include "runtime/kernel_graph.h"
#include "runtime/model_memory.h"
#include "runtime/sampling.h"

namespace llm {

// A batch takes as long as 128 tokens at once, because the matrix products calculate whole tiles.
// Fewer tokens than this are faster one at a time. Without round_prompt_inputs, a batch takes twice
// as long, so there it would be 21. That version is only for comparison.
constexpr std::size_t kMinBatch = 10;
constexpr double kL2Eps = 1e-6;  // written into Hugging Face's code, not in config.json

// What the engine must know about a model besides the shapes of its weights.
struct EngineSettings {
    double norm_eps = 0;
    std::vector<float> rope_frequencies;
    // Kernel name -> variant. All kernels that are not listed use "simple".
    std::unordered_map<std::string, std::string> kernel_variants;
    // Multiply all matrices of a layer that have the same input with one kernel.
    bool merge_matrices = false;
    // Do everything between the matrices of a DeltaNet layer with two kernels instead of 12.
    bool fuse_deltanet = false;
    // The same for attention layers, with three kernels instead of 11.
    bool fuse_attention = false;
    // Record the kernels of all layers once, and start them with a single call for every token.
    bool use_graph = false;
    // Choose the next token on the GPU. The scores then stay there until somebody asks for them.
    bool sample_on_gpu = false;
    // Process many prompt tokens at once.
    bool batch_prompts = false;
    // Round the inputs of the matrices to INT8 while doing that.
    bool round_prompt_inputs = false;
    // Update DeltaNet's table for 64 prompt tokens at once.
    bool chunk_deltanet = false;
};

enum class StopReason { kMaxTokens, kStopToken, kCallback, kContextFull };

// Everything the model remembers after some tokens, in CPU memory.
struct EngineSnapshot {
    std::size_t position = 0;
    std::vector<std::byte> state;  // of all layers, one after the other
    std::vector<float> scores;     // empty if they were not calculated
};

// Runs a model with INT4 weights: one token at a time, or many prompt tokens at once. It launches
// all kernels without waiting: the stream keeps them in order. The CPU waits once, at the end of
// the token or batch.
//
// If a method throws in the middle of that, call `reset` or `restore` before continuing.
class Engine {
   public:
    // All weights must be uploaded. `memory` must live longer than the engine.
    Engine(ModelMemory& memory, EngineSettings settings);

    void reset();

    // Adds prompt tokens to the state. `after_batch` is called after every token or batch, and may
    // throw to interrupt a long prompt. Throws std::invalid_argument, without changing the state,
    // if there are no tokens, if they do not fit, or if one is not in the vocabulary.
    void prefill(std::span<const int> tokens, const std::function<void()>& after_batch);

    // Generates up to `max_tokens`. Every token is in the state before `on_token` gets it. The next
    // one may be chosen already then, so `on_token` must not change the state.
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
        Matrix qkv;  // the first three as one matrix
        Tensor q_norm, k_norm;
        Tensor keys, values;  // the KV cache
    };
    struct DeltaNet {
        Matrix in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj;
        Matrix in_proj_all;  // the first four as one matrix
        Tensor conv, a_log, dt_bias, norm;
        Tensor memory, conv_inputs;  // the state
    };
    struct Layer {
        Tensor input_norm, mlp_norm;
        std::variant<Attention, DeltaNet> mixer;
        Matrix gate_proj, up_proj, down_proj;
        Matrix gate_up;  // the first two as one matrix
    };

    Matrix matrix(const std::string& name) const;
    static Matrix joined(std::initializer_list<Matrix> matrices);
    Tensor small_weight(const std::string& name) const;
    Layer find_layer(std::size_t index) const;

    // A new array in scratch memory, for results that live only while one token is calculated.
    Tensor scratch(std::vector<std::size_t> shape);

    // Adds one token to the state. The scores are only calculated if they are needed. `sampling`
    // also chooses the token after it, on the GPU, and returns it.
    int add(int token, bool with_scores, const SamplingParams* sampling = nullptr);
    // Starts choosing the token for this position, and copying it to chosen_.
    void start_choice(const SamplingParams& sampling, std::size_t position);
    void require_scores() const;
    // The rows of the embedding table for these tokens.
    void look_up(std::span<const int> tokens, const Tensor& out);
    // The rest of add and add_many, after the last layer: scores, waiting, and the new position.
    int finish(std::size_t count, bool with_scores, const SamplingParams* sampling);

    // In engine_prefill.cpp:
    void reserve_batch();
    void add_many(std::span<const int> tokens, bool with_scores);
    void multiply_many(const Matrix& matrix, const Tensor& x, const Tensor& out);

    // All kernels from the embedding to the output of the last layer.
    void run_layers();
    // Makes graph_ ready for a token at this position.
    void prepare_graph(std::size_t position);
    // Each returns where its result is.
    Tensor attention(const Attention& layer, const Tensor& x);
    Tensor deltanet(const DeltaNet& layer, const Tensor& x);
    // Everything between the matrices, with the fused kernels. Only these know the position.
    void attention_steps(const Attention& layer, std::size_t position);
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
    std::unique_ptr<KernelGraph> graph_;
    std::optional<std::size_t> graph_position_;  // the token that graph_ is ready for
    KernelGraph* recording_ = nullptr;           // the graph that is being recorded now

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
        Tensor gate_up, gate, up;  // the first one is the other two together
    } mlp_;
    struct {
        Tensor qkv, projected, keys, values;  // the first one is the other three together
        Tensor queries, gate, normed_queries, normed_keys;
        Tensor rotated_queries, rotated_keys, scores, shares, mixed, gated;
        Tensor chunks;  // see attention_chunks
    } attention_;
    struct {
        Tensor all, projected, z, a, b;  // the first one is the other four together
        Tensor mixed, active, queries, keys, decay, beta;
        Tensor remembered, found, normed, gated;
    } deltanet_;
    // Results for many prompt tokens at once, with one row per token.
    struct {
        std::size_t tokens = 0;  // how many fit
        Tensor x, normed, change, projected, active, gated;
        Tensor rounded, input_scales, starts;  // see round_inputs
        Tensor chunk_matrices;                 // see state_chunks
    } batch_;
    Tensor scores_on_gpu_;

    std::size_t position_ = 0;  // tokens in the state
    std::vector<float> embedded_;
    Tensor sampling_memory_;
    int chosen_ = 0;  // where the GPU writes the token to
    mutable std::vector<float> scores_;
    mutable bool scores_are_here_ = false;  // or only on the GPU
    bool has_scores_ = false;
};

}  // namespace llm
