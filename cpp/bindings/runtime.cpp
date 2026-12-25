#include "bindings/runtime.h"

#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "runtime/model_memory.h"
#include "runtime/run_kernel.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

// Contiguous arrays in CPU memory only: the C++ code sees plain pointers.
using Input = nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>;
using Output = nb::ndarray<nb::numpy>;

// NumPy has no bfloat16. We pass such numbers as uint16 with the same bits.
nb::dlpack::dtype numpy_type(llm::DType dtype) {
    switch (dtype) {
        case llm::DType::kF32:
            return nb::dtype<float>();
        case llm::DType::kF16: {
            nb::dlpack::dtype half = nb::dtype<float>();
            half.bits = 16;
            return half;
        }
        case llm::DType::kBF16:
            return nb::dtype<std::uint16_t>();
        case llm::DType::kU8:
            return nb::dtype<std::uint8_t>();
        case llm::DType::kI32:
            return nb::dtype<std::int32_t>();
    }
    throw std::logic_error("unknown data type");
}

// A view of the NumPy array. The caller must keep the array alive.
llm::Tensor view(const Input& array, llm::DType dtype, const std::string& name) {
    if (array.dtype() != numpy_type(dtype)) {
        const char* hint = dtype == llm::DType::kBF16 ? " (as uint16 with the same bits)" : "";
        throw nb::type_error(
            (name + ": expected an array of " + llm::name_of(dtype) + hint).c_str());
    }
    llm::Tensor tensor{const_cast<void*>(array.data()), dtype, {}};
    for (std::size_t i = 0; i < array.ndim(); ++i) {
        tensor.shape.push_back(array.shape(i));
    }
    return tensor;
}

// A new NumPy array, and a view of it.
std::pair<Output, llm::Tensor> new_array(llm::DType dtype, const std::vector<std::size_t>& shape) {
    llm::Tensor tensor{nullptr, dtype, shape};
    auto memory = std::make_unique<std::byte[]>(tensor.bytes());
    tensor.data = memory.get();
    // The capsule gives NumPy ownership: the memory is freed when the array is.
    nb::capsule owner(tensor.data, [](void* p) noexcept { delete[] static_cast<std::byte*>(p); });
    memory.release();
    Output array(tensor.data, shape.size(), shape.data(), owner, nullptr, numpy_type(dtype));
    return {array, tensor};
}

nb::tuple run_kernel(const std::string& name, const std::string& variant, const nb::dict& tensors,
                     const nb::dict& numbers) {
    const llm::Kernel& kernel = llm::kernel_registry().find(name, variant);
    const auto require_names = [&](const nb::dict& given, std::size_t expected) {
        if (given.size() != expected) {
            throw nb::value_error(("wrong number of arguments for kernel " + name).c_str());
        }
    };
    require_names(tensors, kernel.tensors.size());
    require_names(numbers, kernel.numbers.size());

    std::vector<Input> inputs;  // keeps the arrays alive while the kernel runs
    std::vector<llm::Tensor> views;
    nb::dict outputs;
    for (const llm::TensorParam& param : kernel.tensors) {
        // No conversion: it would hide that a test passes the wrong type.
        inputs.push_back(nb::cast<Input>(tensors[param.name.c_str()], false));
        llm::Tensor tensor = view(inputs.back(), param.dtype, param.name);
        if (param.access != llm::Access::kIn) {
            // Results go into a new array, so that the caller's arrays never change.
            auto [array, result] = new_array(param.dtype, tensor.shape);
            std::memcpy(result.data, tensor.data, tensor.bytes());
            outputs[param.name.c_str()] = array;
            tensor = result;
        }
        views.push_back(tensor);
    }
    std::vector<double> values;
    for (const std::string& number : kernel.numbers) {
        values.push_back(nb::cast<double>(numbers[number.c_str()]));
    }

    double seconds = 0;
    {
        nb::gil_scoped_release release;
        seconds = llm::run_kernel(kernel, views, values);
    }
    return nb::make_tuple(outputs, seconds);
}

std::vector<std::pair<std::string, std::string>> kernel_names() {
    std::vector<std::pair<std::string, std::string>> names;
    for (const llm::Kernel& kernel : llm::kernel_registry().all()) {
        names.emplace_back(kernel.name, kernel.variant);
    }
    return names;
}

// Views of Python arrays that must have the types of `parts`, plus the arrays themselves: they must
// stay alive while the views are used.
std::pair<std::vector<Input>, std::vector<llm::Tensor>> views_like(
    const std::vector<llm::Tensor>& parts, const nb::args& arrays, const std::string& what) {
    if (arrays.size() != parts.size()) {
        throw nb::value_error(
            (what + ": expected " + std::to_string(parts.size()) + " array(s)").c_str());
    }
    std::vector<Input> inputs;
    std::vector<llm::Tensor> views;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        inputs.push_back(nb::cast<Input>(arrays[i], false));
        views.push_back(view(inputs.back(), parts[i].dtype, what));
    }
    return {std::move(inputs), std::move(views)};
}

// New arrays with the types and shapes of `parts`, and views to fill them.
std::pair<nb::list, std::vector<llm::Tensor>> arrays_like(const std::vector<llm::Tensor>& parts) {
    nb::list arrays;
    std::vector<llm::Tensor> views;
    for (const llm::Tensor& part : parts) {
        auto [array, tensor] = new_array(part.dtype, part.shape);
        arrays.append(array);
        views.push_back(tensor);
    }
    return {arrays, views};
}

void upload(llm::ModelMemory& memory, const std::string& name, const nb::args& arrays) {
    const auto [inputs, views] = views_like(memory.weight(name), arrays, name);
    nb::gil_scoped_release release;
    memory.upload(name, views);
}

nb::list read_back(const llm::ModelMemory& memory, const std::string& name) {
    const auto [arrays, views] = arrays_like(memory.weight(name));
    memory.read_back(name, views);
    return arrays;
}

void write_state(llm::ModelMemory& memory, std::size_t layer, const nb::args& arrays) {
    const auto [inputs, views] = views_like(memory.state(layer), arrays, "state");
    memory.write_state(layer, views);
}

nb::list read_state(const llm::ModelMemory& memory, std::size_t layer) {
    const auto [arrays, views] = arrays_like(memory.state(layer));
    memory.read_state(layer, views);
    return arrays;
}

}  // namespace

void bind_runtime(nb::module_& m) {
    m.def("run_kernel", &run_kernel, "name"_a, "variant"_a, "tensors"_a, "numbers"_a,
          "Run one kernel on NumPy arrays. Returns the changed arrays and the GPU seconds.");
    m.def("kernel_names", &kernel_names, "All registered kernels as (name, variant).");
    m.def("free_gpu_memory", &llm::free_gpu_memory, "Free GPU memory in bytes.");

    nb::enum_<llm::LayerType>(m, "LayerType")
        .value("ATTENTION", llm::LayerType::kAttention)
        .value("DELTANET", llm::LayerType::kDeltaNet);
    nb::enum_<llm::WeightFormat>(m, "WeightFormat")
        .value("BF16", llm::WeightFormat::kBF16)
        .value("INT4", llm::WeightFormat::kInt4);

    nb::class_<llm::ModelShape>(m, "ModelShape")
        .def(nb::init<>())
        .def_rw("layers", &llm::ModelShape::layers)
        .def_rw("kv_heads", &llm::ModelShape::kv_heads)
        .def_rw("head_dim", &llm::ModelShape::head_dim)
        .def_rw("value_heads", &llm::ModelShape::value_heads)
        .def_rw("key_dim", &llm::ModelShape::key_dim)
        .def_rw("value_dim", &llm::ModelShape::value_dim)
        .def_rw("conv_channels", &llm::ModelShape::conv_channels)
        .def_rw("conv_history", &llm::ModelShape::conv_history);

    nb::class_<llm::WeightSpec>(m, "WeightSpec")
        .def(
            "__init__",
            [](llm::WeightSpec* self, std::string name, std::vector<std::size_t> shape,
               llm::WeightFormat format, bool on_gpu) {
                new (self) llm::WeightSpec{std::move(name), std::move(shape), format, on_gpu};
            },
            "name"_a, "shape"_a, "format"_a, "on_gpu"_a = true)
        .def_ro("name", &llm::WeightSpec::name)
        .def_ro("shape", &llm::WeightSpec::shape)
        .def_ro("format", &llm::WeightSpec::format)
        .def_ro("on_gpu", &llm::WeightSpec::on_gpu);

    nb::class_<llm::MemoryPlan>(m, "MemoryPlan")
        .def_ro("gpu_weights", &llm::MemoryPlan::gpu_weights)
        .def_ro("cpu_weights", &llm::MemoryPlan::cpu_weights)
        .def_ro("kv_cache", &llm::MemoryPlan::kv_cache)
        .def_ro("recurrent_state", &llm::MemoryPlan::recurrent_state)
        .def_ro("conv_state", &llm::MemoryPlan::conv_state)
        .def_ro("scratch", &llm::MemoryPlan::scratch)
        .def_prop_ro("gpu_total", &llm::MemoryPlan::gpu_total);
    m.def("plan_memory", &llm::plan_memory, "shape"_a, "weights"_a, "max_context"_a, "scratch"_a,
          "Calculate all sizes without allocating anything.");
    m.def("require_fit", &llm::require_fit, "plan"_a, "free_bytes"_a,
          "Raise RuntimeError, showing the plan, if it needs more than this.");
    m.def("describe_plan", &llm::describe, "plan"_a, "free_bytes"_a, "The plan as a table.");

    nb::class_<llm::ModelMemory>(m, "ModelMemory")
        .def(nb::init<llm::ModelShape, std::vector<llm::WeightSpec>, std::size_t, std::size_t>(),
             "shape"_a, "weights"_a, "max_context"_a, "scratch"_a)
        .def("upload", &upload, "name"_a, "arrays"_a,
             "Copy a weight: one array for BF16, codes and scales for INT4.")
        .def("read_back", &read_back, "name"_a)
        .def("write_state", &write_state, "layer"_a, "arrays"_a)
        .def("read_state", &read_state, "layer"_a,
             "Keys and values, or DeltaNet memory and convolution inputs.")
        .def("missing_weights", &llm::ModelMemory::missing_weights)
        .def("reset_state", &llm::ModelMemory::reset_state)
        .def_prop_ro("plan", &llm::ModelMemory::plan);
}
