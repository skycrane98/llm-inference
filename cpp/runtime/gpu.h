#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace llm {

// CUDA reports errors through return codes. This turns them into a std::runtime_error, which
// reaches Python as an exception. `what` says what we were doing.
void check(cudaError_t status, const char* what);

// Every array on the GPU starts at a multiple of this many bytes. It is what cudaMalloc guarantees,
// and more than any load instruction needs.
constexpr std::size_t kAlignment = 256;

constexpr std::size_t align_up(std::size_t bytes) {
    return (bytes + kAlignment - 1) / kAlignment * kAlignment;
}

// One GPU allocation. It is freed when the object is destroyed, also after an exception.
class GpuBuffer {
   public:
    GpuBuffer() = default;
    explicit GpuBuffer(std::size_t bytes);
    ~GpuBuffer();
    GpuBuffer(GpuBuffer&& other) noexcept;
    GpuBuffer& operator=(GpuBuffer&& other) noexcept;

    std::byte* data() const { return data_; }

   private:
    std::byte* data_ = nullptr;
};

// A queue of GPU work. Kernels in one stream run one after the other, in the order of launching.
class Stream {
   public:
    Stream();
    ~Stream();
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;

    cudaStream_t get() const { return stream_; }
    void wait() const;  // until all work in this stream has finished

   private:
    cudaStream_t stream_ = nullptr;
};

std::size_t free_gpu_memory();

}  // namespace llm
