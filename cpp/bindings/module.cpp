#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <memory>
#include <stdexcept>

#include "kernels/example/add.h"

namespace nb = nanobind;

namespace {

// Accepts only one-dimensional, contiguous float32 arrays in CPU memory. The kernel gets plain
// pointers, so any other layout would be read incorrectly.
using InputArray = nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using OutputArray = nb::ndarray<nb::numpy, float, nb::ndim<1>>;

OutputArray add(const InputArray& a, const InputArray& b) {
    const std::size_t n = a.shape(0);
    if (b.shape(0) != n) {
        throw std::invalid_argument("add: arrays must have the same length");
    }

    auto result = std::make_unique<float[]>(n);
    {
        // Other Python threads can run while the GPU works.
        nb::gil_scoped_release release;
        llm::add(a.data(), b.data(), result.get(), n);
    }

    // The capsule gives NumPy ownership: the memory is freed when the array is.
    float* data = result.get();
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<float*>(p); });
    result.release();
    return OutputArray(data, {n}, owner);
}

}  // namespace

NB_MODULE(_native, m) {
    m.doc() = "Compiled CUDA code of llm_inference";
    // noconvert: reject other types such as float64 instead of silently copying them.
    m.def("add", &add, nb::arg("a").noconvert(), nb::arg("b").noconvert(),
          "Add two float32 arrays on the GPU. Example kernel that proves the build works.");
}
