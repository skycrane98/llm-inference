// Tiny kernels that test the runtime itself. They also show the pattern for real ones: a kernel, a
// function that starts it, and an entry in the area's register function.

#include "runtime/kernel.h"

namespace llm {
namespace {

constexpr int kThreadsPerBlock = 256;

// sum[i] += a[i], then out[i] = sum[i]
__global__ void accumulate_kernel(const float* a, float* sum, float* out, std::size_t n) {
    const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i < n) {
        sum[i] += a[i];
        out[i] = sum[i];
    }
}

// Extra is added to the number of elements that the kernel handles. Anything but 0 is a mistake.
template <int Extra>
void accumulate(const KernelArgs& args, cudaStream_t stream) {
    const std::size_t n = args.tensors[0].count() + static_cast<std::size_t>(Extra);
    const int blocks = static_cast<int>((n + kThreadsPerBlock - 1) / kThreadsPerBlock);
    accumulate_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
        args.data<const float>(0), args.data<float>(1), args.data<float>(2), n);
}

__global__ void scale_kernel(const float* x, float* out, std::size_t n, float factor) {
    const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = x[i] * factor;
    }
}

void scale(const KernelArgs& args, cudaStream_t stream) {
    const std::size_t n = args.tensors[0].count();
    const int blocks = static_cast<int>((n + kThreadsPerBlock - 1) / kThreadsPerBlock);
    scale_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
        args.data<const float>(0), args.data<float>(1), n, static_cast<float>(args.numbers[0]));
}

}  // namespace

void register_test_kernels(KernelRegistry& registry) {
    const std::vector<TensorParam> tensors = {{"a", DType::kF32, Access::kIn},
                                              {"sum", DType::kF32, Access::kInOut},
                                              {"out", DType::kF32, Access::kOut}};
    registry.add({"test_accumulate", "simple", tensors, {}, accumulate<0>});
    registry.add({"test_accumulate", "one_too_many", tensors, {}, accumulate<1>});
    registry.add({"test_accumulate", "one_too_few", tensors, {}, accumulate<-1>});
    registry.add({"test_scale",
                  "simple",
                  {{"x", DType::kF32, Access::kIn}, {"out", DType::kF32, Access::kOut}},
                  {"factor"},
                  scale});
}

}  // namespace llm
