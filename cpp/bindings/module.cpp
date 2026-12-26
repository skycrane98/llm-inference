#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <memory>
#include <stdexcept>

#include "bindings/engine.h"
#include "bindings/runtime.h"
#include "kernels/bandwidth/bandwidth.h"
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

// Runs one bandwidth test and returns the seconds it took. Wrong data means that the kernel did not
// read what we think it read, so its time would be worthless.
template <llm::BandwidthRun (*Measure)(std::size_t, int)>
double bandwidth_seconds(std::size_t bytes, int passes) {
    // Other Python threads can run while the GPU works: one of them records clocks and power.
    nb::gil_scoped_release release;
    const llm::BandwidthRun run = Measure(bytes, passes);
    if (run.checksum != llm::expected_checksum(bytes)) {
        throw std::runtime_error("bandwidth: the data that arrived is wrong");
    }
    return run.seconds;
}

}  // namespace

NB_MODULE(_native, m) {
    m.doc() = "Compiled CUDA code of llm_inference";
    bind_runtime(m);
    bind_engine(m);
    // noconvert: reject other types such as float64 instead of silently copying them.
    m.def("add", &add, nb::arg("a").noconvert(), nb::arg("b").noconvert(),
          "Add two float32 arrays on the GPU. Example kernel that proves the build works.");
    m.def("read_seconds", &bandwidth_seconds<llm::measure_read>, nb::arg("bytes"),
          nb::arg("passes"), "Seconds to read a GPU buffer of this many bytes, several times.");
    m.def("copy_seconds", &bandwidth_seconds<llm::measure_copy>, nb::arg("bytes"),
          nb::arg("passes"), "Seconds to copy a GPU buffer of this many bytes, several times.");
}
