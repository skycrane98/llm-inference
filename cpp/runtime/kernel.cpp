#include "runtime/kernel.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace llm {

// Each kernel area lists its kernels in cpp/kernels/<area>/register.cu. A new area needs one line
// here and one in kernel_registry.
void register_linear(KernelRegistry& registry);
void register_attention(KernelRegistry& registry);
void register_deltanet(KernelRegistry& registry);
void register_prefill(KernelRegistry& registry);
void register_test_kernels(KernelRegistry& registry);

Tensor part(const Tensor& tensor, std::size_t start, std::vector<std::size_t> shape) {
    Tensor result{static_cast<float*>(tensor.data) + start, tensor.dtype, std::move(shape)};
    if (start + result.count() > tensor.count()) {
        throw std::logic_error("a part must be inside of its array");
    }
    return result;
}

const KernelRegistry& kernel_registry() {
    static const KernelRegistry registry = [] {
        KernelRegistry r;
        register_linear(r);
        register_attention(r);
        register_deltanet(r);
        register_prefill(r);
        register_test_kernels(r);
        return r;
    }();
    return registry;
}

namespace {

bool same_parameters(const Kernel& a, const Kernel& b) {
    const auto same = [](const TensorParam& x, const TensorParam& y) {
        return x.name == y.name && x.dtype == y.dtype && x.access == y.access;
    };
    return a.numbers == b.numbers &&
           std::equal(a.tensors.begin(), a.tensors.end(), b.tensors.begin(), b.tensors.end(), same);
}

}  // namespace

void KernelRegistry::add(Kernel kernel) {
    for (const Kernel& other : kernels_) {
        if (other.name != kernel.name) {
            continue;
        }
        const std::string label = kernel.name + "/" + kernel.variant;
        if (other.variant == kernel.variant) {
            throw std::logic_error("kernel " + label + " is registered twice");
        }
        if (!same_parameters(other, kernel)) {
            throw std::logic_error("kernel " + label + " has other parameters than " + other.name +
                                   "/" + other.variant);
        }
    }
    kernels_.push_back(std::move(kernel));
}

const Kernel& KernelRegistry::find(std::string_view name, std::string_view variant) const {
    std::string known;
    for (const Kernel& kernel : kernels_) {
        if (kernel.name == name && kernel.variant == variant) {
            return kernel;
        }
        known += " " + kernel.name + "/" + kernel.variant;
    }
    throw std::invalid_argument("no kernel " + std::string(name) + "/" + std::string(variant) +
                                ". Available:" + known);
}

std::size_t size_of(DType dtype) {
    switch (dtype) {
        case DType::kF32:
        case DType::kI32:
            return 4;
        case DType::kF16:
        case DType::kBF16:
            return 2;
        case DType::kU8:
            return 1;
    }
    throw std::logic_error("unknown data type");
}

const char* name_of(DType dtype) {
    switch (dtype) {
        case DType::kF32:
            return "float32";
        case DType::kF16:
            return "float16";
        case DType::kBF16:
            return "bfloat16";
        case DType::kU8:
            return "uint8";
        case DType::kI32:
            return "int32";
    }
    throw std::logic_error("unknown data type");
}

std::size_t Tensor::count() const {
    std::size_t n = 1;
    for (const std::size_t size : shape) {
        n *= size;
    }
    return n;
}

}  // namespace llm
