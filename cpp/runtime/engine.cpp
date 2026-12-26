#include "runtime/engine.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>

#include "kernels/sampling/sampling.h"
#include "runtime/launch.h"

namespace llm {
namespace {

using Shape = std::vector<std::size_t>;

// attention_chunks splits the tokens so far into chunks of 16. Smaller ones were not faster. With
// more than 80 * 16 tokens, the chunks grow instead: with the 4 key/value heads of the 27B, 80
// chunks are 320 blocks, about 4 for each of the GPU's 82 core clusters.
constexpr std::size_t kChunk = 16, kMaxChunks = 80;

// The same memory with another shape.
Tensor reshaped(const Tensor& tensor, Shape shape) {
    Tensor result{tensor.data, tensor.dtype, std::move(shape)};
    if (result.count() != tensor.count()) {
        throw std::logic_error("a new shape must have the same number of elements");
    }
    return result;
}

}  // namespace

Engine::Engine(ModelMemory& memory, EngineSettings settings)
    : memory_(memory), settings_(std::move(settings)) {
    if ((settings_.fuse_deltanet || settings_.fuse_attention) && !settings_.merge_matrices) {
        throw std::invalid_argument("the fused kernels need merge_matrices");
    }
    if (settings_.batch_prompts && !settings_.merge_matrices) {
        throw std::invalid_argument("batch_prompts needs merge_matrices");
    }
    if (settings_.use_graph && !settings_.fuse_attention) {
        throw std::invalid_argument("use_graph needs fuse_attention");
    }
    if (const auto missing = memory.missing_weights(); !missing.empty()) {
        throw std::invalid_argument("weight " + missing.front() + " was not uploaded");
    }
    for (const Kernel& kernel : kernel_registry().all()) {
        if (kernel.variant == "simple") {
            kernels_[kernel.name] = &kernel;
        }
    }
    for (const auto& [name, variant] : settings_.kernel_variants) {
        kernels_[name] = &kernel_registry().find(name, variant);  // an error if it does not exist
    }

    const ModelShape& shape = memory.shape();
    embedding_ = memory.weight("embed_tokens.weight");
    final_norm_ = small_weight("norm.weight");
    output_layer_ = matrix("lm_head.weight");
    hidden_size_ = final_norm_.count();
    for (std::size_t i = 0; i < shape.layers.size(); ++i) {
        layers_.push_back(find_layer(i));
    }

    const std::size_t hidden = hidden_size_, vocabulary = output_layer_.rows();
    embedded_.resize(hidden);
    scores_.resize(vocabulary);
    scores_on_gpu_ = scratch({vocabulary});
    sampling_memory_ = scratch({sampling_memory(vocabulary) / sizeof(float)});
    // One array for all, so that the outputs of the layers can be read with one copy.
    const Tensor all = scratch({layers_.size() + 1, hidden});
    for (std::size_t i = 0; i <= layers_.size(); ++i) {
        x_.push_back(part(all, i * hidden, {1, hidden}));
    }

    const std::size_t inner = layers_.at(0).gate_proj.rows();
    const Tensor gate_up = scratch({2 * inner});
    mlp_ = {.normed = scratch({1, hidden}),
            .change = scratch({1, hidden}),
            .after_mixer = scratch({1, hidden}),
            .gate_up = gate_up,
            .gate = part(gate_up, 0, {inner}),
            .up = part(gate_up, inner, {inner})};

    for (const Layer& layer : layers_) {
        if (const auto* a = std::get_if<Attention>(&layer.mixer); a && !attention_.projected.data) {
            const std::size_t heads = a->q_proj.rows() / 2 / shape.head_dim;
            const Shape query{heads, shape.head_dim}, key{shape.kv_heads, shape.head_dim};
            const Shape per_token{heads, memory.plan().max_context};
            const std::size_t queries = a->q_proj.rows(), keys = a->k_proj.rows();
            const Tensor qkv = scratch({queries + 2 * keys});
            attention_ = {.qkv = qkv,
                          .projected = part(qkv, 0, {queries}),
                          .keys = part(qkv, queries, key),
                          .values = part(qkv, queries + keys, key),
                          .queries = scratch(query),
                          .gate = scratch(query),
                          .normed_queries = scratch(query),
                          .normed_keys = scratch(key),
                          .rotated_queries = scratch(query),
                          .rotated_keys = scratch(key),
                          .scores = scratch(per_token),
                          .shares = scratch(per_token),
                          .mixed = scratch(query),
                          .gated = scratch(query),
                          .chunks = scratch({kMaxChunks, heads, shape.head_dim + 2})};
        }
        if (const auto* d = std::get_if<DeltaNet>(&layer.mixer); d && !deltanet_.projected.data) {
            const std::size_t channels = shape.conv_channels, heads = shape.value_heads;
            const Shape value{heads, shape.value_dim};
            const std::size_t keys = (channels - heads * shape.value_dim) / 2;
            const Shape key{keys / shape.key_dim, shape.key_dim};
            const std::size_t z = heads * shape.value_dim;
            const Tensor all = scratch({channels + z + 2 * heads});  // in the order of the weights
            deltanet_ = {.all = all,
                         .projected = part(all, 0, {channels}),
                         .z = part(all, channels, value),
                         .a = part(all, channels + z, {heads}),
                         .b = part(all, channels + z + heads, {heads}),
                         .mixed = scratch({channels}),
                         .active = scratch({channels}),
                         .queries = scratch(key),
                         .keys = scratch(key),
                         .decay = scratch({heads}),
                         .beta = scratch({heads}),
                         .remembered = scratch(value),
                         .found = scratch(value),
                         .normed = scratch(value),
                         .gated = scratch(value)};
        }
    }

    frequencies_ = scratch({settings_.rope_frequencies.size()});
    check(cudaMemcpy(frequencies_.data, settings_.rope_frequencies.data(), frequencies_.bytes(),
                     cudaMemcpyHostToDevice),
          "copy the RoPE frequencies");
    reset();
    if (settings_.batch_prompts) {
        reserve_batch();
    }
    if (settings_.use_graph) {
        prepare_graph(0);  // it needs GPU memory: if there is too little, fail now, not later
    }
}

Engine::Matrix Engine::matrix(const std::string& name) const {
    const std::vector<Tensor>& parts = memory_.weight(name);
    if (parts.size() != 2) {
        throw std::invalid_argument(name + ": the engine needs INT4 matrices");
    }
    return {parts[0], parts[1]};
}

// Matrices that lie directly behind each other (see MemoryPlan), as one matrix with all their rows.
Engine::Matrix Engine::joined(std::initializer_list<Matrix> matrices) {
    Matrix all = *matrices.begin();
    for (auto next = matrices.begin() + 1; next != matrices.end(); ++next) {
        const auto append = [](Tensor& to, const Tensor& from) {
            if (static_cast<std::byte*>(to.data) + to.bytes() != from.data ||
                to.shape[1] != from.shape[1]) {
                throw std::logic_error("these matrices are not neighbours in memory");
            }
            to.shape[0] += from.shape[0];
        };
        append(all.codes, next->codes);
        append(all.scales, next->scales);
    }
    return all;
}

Tensor Engine::small_weight(const std::string& name) const { return memory_.weight(name).at(0); }

Engine::Layer Engine::find_layer(std::size_t index) const {
    const std::string layer = "layers." + std::to_string(index) + ".";
    const std::vector<Tensor> state = memory_.state(index);
    const auto mixer = [&]() -> std::variant<Attention, DeltaNet> {
        if (memory_.shape().layers[index] == LayerType::kAttention) {
            const std::string prefix = layer + "self_attn.";
            Attention result{.q_proj = matrix(prefix + "q_proj.weight"),
                             .k_proj = matrix(prefix + "k_proj.weight"),
                             .v_proj = matrix(prefix + "v_proj.weight"),
                             .o_proj = matrix(prefix + "o_proj.weight"),
                             .qkv = {},
                             .q_norm = small_weight(prefix + "q_norm.weight"),
                             .k_norm = small_weight(prefix + "k_norm.weight"),
                             .keys = state[0],
                             .values = state[1]};
            result.qkv = joined({result.q_proj, result.k_proj, result.v_proj});
            return result;
        }
        const std::string prefix = layer + "linear_attn.";
        DeltaNet result{.in_proj_qkv = matrix(prefix + "in_proj_qkv.weight"),
                        .in_proj_z = matrix(prefix + "in_proj_z.weight"),
                        .in_proj_a = matrix(prefix + "in_proj_a.weight"),
                        .in_proj_b = matrix(prefix + "in_proj_b.weight"),
                        .out_proj = matrix(prefix + "out_proj.weight"),
                        .in_proj_all = {},
                        .conv = small_weight(prefix + "conv1d.weight"),
                        .a_log = small_weight(prefix + "A_log"),
                        .dt_bias = small_weight(prefix + "dt_bias"),
                        .norm = small_weight(prefix + "norm.weight"),
                        .memory = state[0],
                        .conv_inputs = state[1]};
        result.in_proj_all =
            joined({result.in_proj_qkv, result.in_proj_z, result.in_proj_a, result.in_proj_b});
        return result;
    };
    Layer result{.input_norm = small_weight(layer + "input_layernorm.weight"),
                 .mlp_norm = small_weight(layer + "post_attention_layernorm.weight"),
                 .mixer = mixer(),
                 .gate_proj = matrix(layer + "mlp.gate_proj.weight"),
                 .up_proj = matrix(layer + "mlp.up_proj.weight"),
                 .down_proj = matrix(layer + "mlp.down_proj.weight"),
                 .gate_up = {}};
    result.gate_up = joined({result.gate_proj, result.up_proj});
    return result;
}

Tensor Engine::scratch(Shape shape) {
    Tensor tensor{memory_.scratch() + scratch_used_, DType::kF32, std::move(shape)};
    scratch_used_ += align_up(tensor.bytes());
    if (scratch_used_ > memory_.plan().scratch) {
        throw std::invalid_argument("the scratch memory is too small for this model and context");
    }
    return tensor;
}

void Engine::run(const char* kernel, std::initializer_list<Tensor> tensors,
                 std::initializer_list<double> numbers) {
    const auto entry = kernels_.find(kernel);
    if (entry == kernels_.end()) {
        throw std::invalid_argument("no kernel " + std::string(kernel));
    }
    launch(*entry->second, {tensors, numbers}, stream_.get());
}

void Engine::multiply(const Matrix& matrix, const Tensor& x, const Tensor& out) {
    run("int4_matvec", {x, matrix.codes, matrix.scales, out});
}

void Engine::reset() {
    memory_.reset_state();
    position_ = 0;
    has_scores_ = false;
}

void Engine::prefill(std::span<const int> tokens, const std::function<void()>& after_batch) {
    if (tokens.empty()) {
        throw std::invalid_argument("prefill needs at least one token");
    }
    const std::size_t room = memory_.plan().max_context;
    if (tokens.size() > room - position_) {
        throw std::invalid_argument(std::to_string(tokens.size()) +
                                    " tokens do not fit: " + std::to_string(position_) + " of " +
                                    std::to_string(room) + " are in use");
    }
    // A wrong number would read foreign memory.
    const auto vocabulary = static_cast<int>(scores_.size());
    if (!std::ranges::all_of(tokens, [&](int t) { return t >= 0 && t < vocabulary; })) {
        throw std::invalid_argument("tokens must be from 0 to " + std::to_string(vocabulary - 1));
    }
    while (!tokens.empty()) {
        std::size_t count = settings_.batch_prompts ? std::min(tokens.size(), batch_.tokens) : 1;
        if (count < kMinBatch) {
            count = 1;
            add(tokens[0], tokens.size() == 1);
        } else {
            add_many(tokens.first(count), tokens.size() == count);
        }
        tokens = tokens.subspan(count);
        after_batch();
    }
}

StopReason Engine::decode(std::size_t max_tokens, const SamplingParams& sampling,
                          std::span<const int> stop_tokens,
                          const std::function<bool(int)>& on_token) {
    require_scores();
    int next = 0;
    if (settings_.sample_on_gpu && max_tokens > 0) {
        start_choice(sampling, position_);
        stream_.wait();
        next = chosen_;
    }
    for (std::size_t generated = 0; generated < max_tokens; ++generated) {
        const int token =
            settings_.sample_on_gpu
                ? next
                : choose_token(scores(), sampling, random_number(sampling.seed, position_));
        if (!sampling.ignore_stop_tokens && std::ranges::count(stop_tokens, token) > 0) {
            return StopReason::kStopToken;
        }
        if (position_ == memory_.plan().max_context) {
            return StopReason::kContextFull;
        }
        next = add(token, true, settings_.sample_on_gpu ? &sampling : nullptr);
        if (!on_token(token)) {
            return StopReason::kCallback;
        }
    }
    return StopReason::kMaxTokens;
}

void Engine::start_choice(const SamplingParams& sampling, std::size_t position) {
    choose_token_on_gpu(static_cast<const float*>(scores_on_gpu_.data), scores_on_gpu_.count(),
                        sampling, random_number(sampling.seed, position), sampling_memory_.data,
                        stream_.get());
    check(cudaMemcpyAsync(&chosen_, sampling_memory_.data, sizeof(chosen_), cudaMemcpyDeviceToHost,
                          stream_.get()),
          "copy the chosen token");
}

void Engine::require_scores() const {
    if (!has_scores_) {
        throw std::logic_error("call prefill() first");
    }
}

const std::vector<float>& Engine::scores() const {
    require_scores();
    if (!scores_are_here_) {
        check(cudaMemcpy(scores_.data(), scores_on_gpu_.data, scores_on_gpu_.bytes(),
                         cudaMemcpyDeviceToHost),
              "copy the scores");
        scores_are_here_ = true;
    }
    return scores_;
}

int Engine::add(int token, bool with_scores, const SamplingParams* sampling) {
    has_scores_ = false;
    look_up({&token, 1}, x_[0]);
    if (settings_.use_graph) {
        prepare_graph(position_);
        graph_->launch(stream_.get());
    } else {
        run_layers();
    }
    return finish(1, with_scores, sampling);
}

int Engine::finish(std::size_t count, bool with_scores, const SamplingParams* sampling) {
    const std::size_t next = position_ + count;
    if (with_scores) {
        run("rms_norm", {x_.back(), final_norm_, mlp_.normed}, {settings_.norm_eps});
        multiply(output_layer_, mlp_.normed, scores_on_gpu_);
    }
    if (settings_.use_graph && next < memory_.plan().max_context) {
        // While the GPU is busy, so it costs no time. This must come before the copies: the CPU
        // usually waits there until the GPU has finished.
        prepare_graph(next);
    }
    if (with_scores && !settings_.sample_on_gpu) {
        check(cudaMemcpyAsync(scores_.data(), scores_on_gpu_.data, scores_on_gpu_.bytes(),
                              cudaMemcpyDeviceToHost, stream_.get()),
              "copy the scores");
    } else if (sampling != nullptr) {
        start_choice(*sampling, next);
    }
    stream_.wait();
    position_ = next;
    has_scores_ = with_scores;
    scores_are_here_ = with_scores && !settings_.sample_on_gpu;
    return chosen_;
}

void Engine::run_layers() {
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        const Layer& layer = layers_[i];
        const Tensor& x = x_[i];
        run("rms_norm", {x, layer.input_norm, mlp_.normed}, {settings_.norm_eps});
        const Tensor mixed = std::holds_alternative<Attention>(layer.mixer)
                                 ? attention(std::get<Attention>(layer.mixer), mlp_.normed)
                                 : deltanet(std::get<DeltaNet>(layer.mixer), mlp_.normed);
        run("residual_add", {x, mixed, mlp_.after_mixer});
        run("rms_norm", {mlp_.after_mixer, layer.mlp_norm, mlp_.normed}, {settings_.norm_eps});
        run("residual_add", {mlp_.after_mixer, mlp(layer, mlp_.normed), x_[i + 1]});
    }
}

void Engine::prepare_graph(std::size_t position) {
    if (graph_position_ == position) {
        return;
    }
    const auto record = [&](KernelGraph& graph, const std::function<void()>& launches) {
        recording_ = &graph;
        try {
            graph.record(stream_.get(), launches);
        } catch (...) {
            recording_ = nullptr;
            throw;
        }
        recording_ = nullptr;
    };
    graph_position_.reset();  // in case something fails halfway
    if (!graph_) {
        auto graph = std::make_unique<KernelGraph>();
        record(*graph, [&] { run_layers(); });
        graph->prepare();
        graph_ = std::move(graph);  // only now, so that a failure leaves nothing half done
    }
    KernelGraph changes;
    record(changes, [&] {
        for (const Layer& layer : layers_) {
            if (const auto* attention = std::get_if<Attention>(&layer.mixer)) {
                attention_steps(*attention, position);
            }
        }
    });
    graph_->update(changes);
    graph_position_ = position;
}

// The embedding table is in CPU memory. Only a few rows are needed: unpack them here and copy
// them.
void Engine::look_up(std::span<const int> tokens, const Tensor& out) {
    float* to = embedded_.data();
    for (const int token : tokens) {
        const auto row = static_cast<std::size_t>(token);
        const auto* codes = static_cast<const std::uint8_t*>(embedding_[0].data);
        const auto* scales = static_cast<const __half*>(embedding_[1].data);
        codes += row * embedding_[0].shape[1];
        scales += row * embedding_[1].shape[1];
        for (std::size_t i = 0; i < hidden_size_; ++i) {
            const int pair = codes[i / 2];
            const int code = i % 2 == 0 ? pair & 15 : pair >> 4;
            *to++ = static_cast<float>(code - 8) * __half2float(scales[i / WeightSpec::kGroup]);
        }
    }
    check(cudaMemcpyAsync(out.data, embedded_.data(), out.bytes(), cudaMemcpyHostToDevice,
                          stream_.get()),
          "copy the embedding");
}

Tensor Engine::attention(const Attention& layer, const Tensor& x) {
    const auto& t = attention_;
    const double eps = settings_.norm_eps, position = static_cast<double>(position_);
    if (settings_.merge_matrices) {
        multiply(layer.qkv, x, t.qkv);
    } else {
        multiply(layer.q_proj, x, t.projected);
    }
    if (settings_.fuse_attention) {
        attention_steps(layer, position_);
        multiply(layer.o_proj, t.gated, mlp_.change);
        return mlp_.change;
    }
    run("split_query_gate", {t.projected, t.queries, t.gate});
    if (!settings_.merge_matrices) {
        multiply(layer.k_proj, x, t.keys);
        multiply(layer.v_proj, x, t.values);
    }

    run("rms_norm", {t.queries, layer.q_norm, t.normed_queries}, {eps});
    run("rms_norm", {t.keys, layer.k_norm, t.normed_keys}, {eps});
    run("rope", {t.normed_queries, frequencies_, t.rotated_queries}, {position});
    run("rope", {t.normed_keys, frequencies_, t.rotated_keys}, {position});
    run("kv_append", {t.rotated_keys, layer.keys}, {position});
    run("kv_append", {t.values, layer.values}, {position});

    // One number per head for every token so far, including this one.
    const Shape per_token{t.queries.shape[0], position_ + 1};
    const Tensor scores = part(t.scores, 0, per_token), shares = part(t.shares, 0, per_token);
    run("attention_scores", {t.rotated_queries, layer.keys, scores});
    run("softmax", {scores, shares});
    run("attention_mix", {shares, layer.values, t.mixed});
    run("output_gate", {t.mixed, t.gate, t.gated});
    multiply(layer.o_proj, t.gated, mlp_.change);
    return mlp_.change;
}

void Engine::attention_steps(const Attention& layer, std::size_t position) {
    const auto& t = attention_;
    const auto run_marked = [&](const char* kernel, std::initializer_list<Tensor> tensors,
                                std::initializer_list<double> numbers) {
        run(kernel, tensors, numbers);
        if (recording_ != nullptr) {
            recording_->mark_last(stream_.get());
        }
    };
    run_marked("attention_prepare",
               {t.projected, t.keys, t.values, layer.q_norm, layer.k_norm, frequencies_, layer.keys,
                layer.values, t.rotated_queries},
               {static_cast<double>(position), settings_.norm_eps});
    const std::size_t tokens = position + 1;
    const std::size_t count = std::min((tokens + kChunk - 1) / kChunk, kMaxChunks);
    const Tensor chunks = part(t.chunks, 0, {count, t.chunks.shape[1], t.chunks.shape[2]});
    run_marked("attention_chunks", {t.rotated_queries, layer.keys, layer.values, chunks},
               {static_cast<double>(tokens)});
    run_marked("attention_finish", {chunks, t.projected, t.gated}, {});
}

Tensor Engine::deltanet(const DeltaNet& layer, const Tensor& x) {
    const auto& t = deltanet_;
    if (settings_.merge_matrices) {
        multiply(layer.in_proj_all, x, t.all);
    } else {
        // Each of the other three follows directly before its result is needed.
        multiply(layer.in_proj_qkv, x, t.projected);
    }
    // Query, key and value lie one after the other. Nothing is copied.
    const std::size_t size = t.queries.count();
    const Tensor query = part(t.active, 0, t.queries.shape);
    const Tensor key = part(t.active, size, t.keys.shape);
    const Tensor value = part(t.active, 2 * size, t.found.shape);
    if (settings_.fuse_deltanet) {
        run("conv_silu", {t.projected, layer.conv, layer.conv_inputs, t.active});
        run("state_step",
            {layer.memory, query, key, value, t.a, t.b, layer.a_log, layer.dt_bias, layer.norm, t.z,
             t.gated},
            {kL2Eps, settings_.norm_eps});
        multiply(layer.out_proj, t.gated, mlp_.change);
        return mlp_.change;
    }

    run("conv_step", {t.projected, layer.conv, layer.conv_inputs, t.mixed});
    run("silu", {t.mixed, t.active});
    run("l2_norm", {query, t.queries},
        {kL2Eps, 1 / std::sqrt(static_cast<double>(t.queries.shape[1]))});
    run("l2_norm", {key, t.keys}, {kL2Eps, 1});
    if (!settings_.merge_matrices) {
        multiply(layer.in_proj_b, x, t.b);
    }
    run("sigmoid", {t.b, t.beta});
    if (!settings_.merge_matrices) {
        multiply(layer.in_proj_a, x, t.a);
    }
    run("decay_factor", {t.a, layer.a_log, layer.dt_bias, t.decay});

    // The order matters: forget, correct, and only then read.
    run("state_decay", {layer.memory, t.decay});
    run("state_read", {layer.memory, t.keys, t.remembered});
    run("state_update", {layer.memory, t.keys, value, t.remembered, t.beta});
    run("state_read", {layer.memory, t.queries, t.found});

    run("head_norm", {t.found, layer.norm, t.normed}, {settings_.norm_eps});
    if (!settings_.merge_matrices) {
        multiply(layer.in_proj_z, x, t.z);
    }
    run("silu_gate", {t.z, t.normed, t.gated});
    multiply(layer.out_proj, t.gated, mlp_.change);
    return mlp_.change;
}

Tensor Engine::mlp(const Layer& layer, const Tensor& x) {
    if (settings_.merge_matrices) {
        multiply(layer.gate_up, x, mlp_.gate_up);
    } else {
        multiply(layer.gate_proj, x, mlp_.gate);
        multiply(layer.up_proj, x, mlp_.up);
    }
    run("silu_gate", {mlp_.gate, mlp_.up, mlp_.up});  // in place: `up` is not needed again
    multiply(layer.down_proj, mlp_.up, mlp_.change);
    return mlp_.change;
}

template <typename Copy>
void Engine::for_each_state_part(std::size_t tokens, const Copy& copy) const {
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        const bool cache = memory_.shape().layers[i] == LayerType::kAttention;
        for (const Tensor& tensor : memory_.state(i)) {
            // A cache is [heads, max context, head size]. Only the first tokens of a head are used.
            const std::size_t rows = cache ? tensor.shape[0] : 1;
            const std::size_t distance = tensor.bytes() / rows;
            const std::size_t used = cache ? distance / tensor.shape[1] * tokens : distance;
            copy(static_cast<std::byte*>(tensor.data), distance, rows, used);
        }
    }
}

EngineSnapshot Engine::snapshot() const {
    std::size_t bytes = 0;
    for_each_state_part(position_, [&](std::byte*, std::size_t, std::size_t rows,
                                       std::size_t used) { bytes += rows * used; });
    EngineSnapshot result{.position = position_, .state = std::vector<std::byte>(bytes)};
    if (has_scores_) {
        result.scores = scores();
    }
    std::byte* cpu = result.state.data();
    for_each_state_part(position_, [&](const std::byte* gpu, std::size_t distance, std::size_t rows,
                                       std::size_t used) {
        if (used > 0) {
            check(cudaMemcpy2D(cpu, used, gpu, distance, used, rows, cudaMemcpyDeviceToHost),
                  "copy the state");
        }
        cpu += rows * used;
    });
    return result;
}

void Engine::restore(const EngineSnapshot& snapshot) {
    if (snapshot.position > memory_.plan().max_context) {
        throw std::invalid_argument("this snapshot does not fit in max_context");
    }
    std::size_t bytes = 0;
    for_each_state_part(snapshot.position, [&](std::byte*, std::size_t, std::size_t rows,
                                               std::size_t used) { bytes += rows * used; });
    if (bytes != snapshot.state.size()) {
        throw std::invalid_argument("this snapshot was made with a different model");
    }
    const std::byte* cpu = snapshot.state.data();
    for_each_state_part(snapshot.position, [&](std::byte* gpu, std::size_t distance,
                                               std::size_t rows, std::size_t used) {
        if (used > 0) {
            check(cudaMemcpy2D(gpu, distance, cpu, used, used, rows, cudaMemcpyHostToDevice),
                  "copy the state");
        }
        cpu += rows * used;
    });
    position_ = snapshot.position;
    has_scores_ = !snapshot.scores.empty();
    if (has_scores_) {
        scores_ = snapshot.scores;
        scores_are_here_ = true;
        check(cudaMemcpy(scores_on_gpu_.data, scores_.data(), scores_on_gpu_.bytes(),
                         cudaMemcpyHostToDevice),
              "copy the scores");
    }
}

Tensor Engine::layer_outputs() const {
    return {x_.at(1).data, DType::kF32, {layers_.size(), hidden_size_}};
}

}  // namespace llm
