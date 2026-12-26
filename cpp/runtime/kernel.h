#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace llm {

enum class DType { kF32, kF16, kBF16, kU8, kI32 };

std::size_t size_of(DType dtype);
const char* name_of(DType dtype);

// An array that lives somewhere else: this does not own the memory. In GPU memory, unless a comment
// says otherwise.
struct Tensor {
    void* data = nullptr;
    DType dtype = DType::kF32;
    std::vector<std::size_t> shape;

    std::size_t count() const;  // number of elements
    std::size_t bytes() const { return count() * size_of(dtype); }
};

// A piece of an FP32 array, starting at element `start`, with its own shape. Nothing is copied.
Tensor part(const Tensor& tensor, std::size_t start, std::vector<std::size_t> shape);

// What every kernel receives, in the order in which the kernel declared it.
struct KernelArgs {
    std::vector<Tensor> tensors;
    std::vector<double> numbers;

    template <typename T>
    T* data(std::size_t i) const {
        return static_cast<T*>(tensors[i].data);
    }
};

enum class Access { kIn, kOut, kInOut };

struct TensorParam {
    std::string name;
    DType dtype;
    Access access;
};

// One version of one kernel. All variants of a kernel take the same parameters, so that one can
// replace the other.
struct Kernel {
    std::string name;     // what it calculates, such as "rms_norm"
    std::string variant;  // how, such as "simple"
    std::vector<TensorParam> tensors;
    std::vector<std::string> numbers;
    // Starts the kernel and returns without waiting for it.
    void (*launch)(const KernelArgs& args, cudaStream_t stream);
};

class KernelRegistry {
   public:
    // Throws std::logic_error if the variant exists already, or if its parameters differ from those
    // of the other variants.
    void add(Kernel kernel);

    // Throws std::invalid_argument, listing what exists, if there is no such kernel.
    const Kernel& find(std::string_view name, std::string_view variant) const;

    const std::vector<Kernel>& all() const { return kernels_; }

   private:
    std::vector<Kernel> kernels_;
};

// All kernels of the engine. The list is built on the first call.
const KernelRegistry& kernel_registry();

}  // namespace llm
