#include "bindings/engine.h"

#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/vector.h>

#include <cstring>
#include <memory>
#include <vector>

#include "kernels/sampling/sampling.h"
#include "runtime/engine.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using FloatArray = nb::ndarray<nb::numpy, float>;
using Scores = nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// A new NumPy array. `fill` writes its contents.
template <typename Fill>
FloatArray new_array(const std::vector<std::size_t>& shape, const Fill& fill) {
    std::size_t count = 1;
    for (const std::size_t size : shape) {
        count *= size;
    }
    auto memory = std::make_unique<float[]>(count);
    fill(memory.get(), count * sizeof(float));
    // The capsule gives NumPy ownership: the memory is freed when the array is.
    nb::capsule owner(memory.get(), [](void* p) noexcept { delete[] static_cast<float*>(p); });
    float* data = memory.release();
    return FloatArray(data, shape.size(), shape.data(), owner);
}

void prefill(llm::Engine& engine, const std::vector<int>& tokens) {
    nb::gil_scoped_release release;
    engine.prefill(tokens, [] {
        // A long prompt takes minutes. This lets Ctrl+C interrupt it.
        nb::gil_scoped_acquire acquire;
        if (PyErr_CheckSignals() != 0) {
            throw nb::python_error();
        }
    });
}

llm::StopReason decode(llm::Engine& engine, std::size_t max_tokens,
                       const llm::SamplingParams& sampling, const std::vector<int>& stop_tokens,
                       const nb::callable& on_token) {
    // Other Python threads can run while the GPU works.
    nb::gil_scoped_release release;
    return engine.decode(max_tokens, sampling, stop_tokens, [&](int token) {
        nb::gil_scoped_acquire acquire;
        return nb::cast<bool>(on_token(token));
    });
}

FloatArray scores(const llm::Engine& engine) {
    const std::vector<float>& values = engine.scores();
    return new_array({values.size()}, [&](float* out, std::size_t bytes) {
        std::memcpy(out, values.data(), bytes);
    });
}

FloatArray layer_outputs(const llm::Engine& engine) {
    const llm::Tensor outputs = engine.layer_outputs();
    return new_array(outputs.shape, [&](float* out, std::size_t bytes) {
        llm::check(cudaMemcpy(out, outputs.data, bytes, cudaMemcpyDeviceToHost),
                   "copy the outputs of the layers");
    });
}

int choose_token(const Scores& scores, const llm::SamplingParams& sampling, double random) {
    return llm::choose_token({scores.data(), scores.size()}, sampling, random);
}

int choose_token_on_gpu(const Scores& scores, const llm::SamplingParams& sampling, double random) {
    const llm::GpuBuffer on_gpu(scores.size() * sizeof(float));
    const llm::GpuBuffer memory(llm::sampling_memory(scores.size()));
    const llm::Stream stream;
    llm::check(cudaMemcpy(on_gpu.data(), scores.data(), scores.size() * sizeof(float),
                          cudaMemcpyHostToDevice),
               "copy the scores");
    llm::choose_token_on_gpu(reinterpret_cast<const float*>(on_gpu.data()), scores.size(), sampling,
                             random, memory.data(), stream.get());
    stream.wait();
    int token = 0;
    llm::check(cudaMemcpy(&token, memory.data(), sizeof(token), cudaMemcpyDeviceToHost),
               "copy the chosen token");
    return token;
}

}  // namespace

void bind_engine(nb::module_& m) {
    nb::enum_<llm::StopReason>(m, "StopReason")
        .value("MAX_TOKENS", llm::StopReason::kMaxTokens)
        .value("STOP_TOKEN", llm::StopReason::kStopToken)
        .value("CALLBACK", llm::StopReason::kCallback)
        .value("CONTEXT_FULL", llm::StopReason::kContextFull);

    nb::class_<llm::SamplingParams>(m, "SamplingParams")
        .def(
            "__init__",
            [](llm::SamplingParams* self, double temperature, std::size_t top_k, double top_p,
               std::uint64_t seed, bool ignore_stop_tokens) {
                new (self) llm::SamplingParams{temperature, top_k, top_p, seed, ignore_stop_tokens};
            },
            "temperature"_a, "top_k"_a, "top_p"_a, "seed"_a, "ignore_stop_tokens"_a);
    m.def("choose_token", &choose_token, "scores"_a.noconvert(), "sampling"_a, "random"_a,
          "Choose a token. `random`, from 0 to 1, decides between the likely ones.");
    m.def("choose_token_on_gpu", &choose_token_on_gpu, "scores"_a.noconvert(), "sampling"_a,
          "random"_a, "The same as choose_token, on the GPU. For tests.");
    m.def("random_number", &llm::random_number, "seed"_a, "position"_a);

    nb::class_<llm::EngineSnapshot>(m, "EngineSnapshot")
        .def_ro("position", &llm::EngineSnapshot::position);

    nb::class_<llm::Engine>(m, "Engine")
        .def(
            "__init__",
            [](llm::Engine* self, llm::ModelMemory& memory, double norm_eps,
               std::vector<float> rope_frequencies,
               std::unordered_map<std::string, std::string> kernel_variants, bool merge_matrices,
               bool fuse_deltanet, bool fuse_attention, bool use_graph, bool sample_on_gpu,
               bool batch_prompts, bool round_prompt_inputs, bool chunk_deltanet) {
                new (self) llm::Engine(
                    memory, {norm_eps, std::move(rope_frequencies), std::move(kernel_variants),
                             merge_matrices, fuse_deltanet, fuse_attention, use_graph,
                             sample_on_gpu, batch_prompts, round_prompt_inputs, chunk_deltanet});
            },
            "memory"_a, "norm_eps"_a, "rope_frequencies"_a, "kernel_variants"_a, "merge_matrices"_a,
            "fuse_deltanet"_a, "fuse_attention"_a, "use_graph"_a, "sample_on_gpu"_a,
            "batch_prompts"_a, "round_prompt_inputs"_a, "chunk_deltanet"_a,
            nb::keep_alive<1, 2>())  // the memory lives as long as the engine
        .def("reset", &llm::Engine::reset)
        .def("prefill", &prefill, "tokens"_a)
        .def("decode", &decode, "max_tokens"_a, "sampling"_a, "stop_tokens"_a, "on_token"_a)
        .def("scores", &scores, "The scores for the next token.")
        .def("snapshot", &llm::Engine::snapshot)
        .def("restore", &llm::Engine::restore, "snapshot"_a)
        .def("layer_outputs", &layer_outputs,
             "What each layer returned for the last token, [layers, hidden size]. For tests.")
        .def_prop_ro("position", &llm::Engine::position, "Number of tokens in the state.");
}
