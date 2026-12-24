#include <cuda_runtime.h>

#include <limits>
#include <stdexcept>
#include <string>

#include "kernels/example/add.h"

namespace llm {
namespace {

// CUDA reports errors through return codes. Turning them into exceptions means a failure
// reaches Python as an error, instead of silently producing wrong numbers.
void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

// Owns one GPU allocation and frees it even when a later step throws.
class GpuBuffer {
   public:
    explicit GpuBuffer(std::size_t bytes) { check(cudaMalloc(&data_, bytes), "cudaMalloc"); }
    ~GpuBuffer() { cudaFree(data_); }
    GpuBuffer(const GpuBuffer&) = delete;
    GpuBuffer& operator=(const GpuBuffer&) = delete;

    float* get() const { return static_cast<float*>(data_); }

   private:
    void* data_ = nullptr;
};

constexpr int kThreadsPerBlock = 256;

// Every GPU thread runs this function once and handles one element.
__global__ void add_kernel(const float* a, const float* b, float* out, std::size_t n) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    // Threads start in whole blocks, so the last block usually has threads past the end.
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}

}  // namespace

void add(const float* a, const float* b, float* out, std::size_t n) {
    if (n == 0) {
        return;  // Launching zero blocks is an error in CUDA.
    }

    const std::size_t blocks = (n + kThreadsPerBlock - 1) / kThreadsPerBlock;
    if (blocks > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("add: array is too large for one kernel launch");
    }

    const std::size_t bytes = n * sizeof(float);
    GpuBuffer gpu_a(bytes);
    GpuBuffer gpu_b(bytes);
    GpuBuffer gpu_out(bytes);

    check(cudaMemcpy(gpu_a.get(), a, bytes, cudaMemcpyHostToDevice), "copy a to the GPU");
    check(cudaMemcpy(gpu_b.get(), b, bytes, cudaMemcpyHostToDevice), "copy b to the GPU");

    add_kernel<<<static_cast<int>(blocks), kThreadsPerBlock>>>(gpu_a.get(), gpu_b.get(),
                                                               gpu_out.get(), n);
    // A launch returns nothing, so launch errors must be asked for.
    check(cudaGetLastError(), "launch add_kernel");

    // This copy also waits for the kernel to finish.
    check(cudaMemcpy(out, gpu_out.get(), bytes, cudaMemcpyDeviceToHost), "copy result to the CPU");
}

}  // namespace llm
