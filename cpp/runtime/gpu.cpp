#include "runtime/gpu.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace llm {

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

GpuBuffer::GpuBuffer(std::size_t bytes) {
    if (bytes == 0) {
        return;  // a model without attention layers, for example, has no KV cache
    }
    void* data = nullptr;
    const std::string what = "allocate " + std::to_string(bytes) + " bytes on the GPU";
    check(cudaMalloc(&data, bytes), what.c_str());
    data_ = static_cast<std::byte*>(data);
}

GpuBuffer::~GpuBuffer() { cudaFree(data_); }  // does nothing for nullptr

GpuBuffer::GpuBuffer(GpuBuffer&& other) noexcept : data_(std::exchange(other.data_, nullptr)) {}

GpuBuffer& GpuBuffer::operator=(GpuBuffer&& other) noexcept {
    std::swap(data_, other.data_);  // `other` frees our old memory
    return *this;
}

Stream::Stream() { check(cudaStreamCreate(&stream_), "create a stream"); }

Stream::~Stream() { cudaStreamDestroy(stream_); }

void Stream::wait() const { check(cudaStreamSynchronize(stream_), "wait for the GPU"); }

std::size_t free_gpu_memory() {
    std::size_t free = 0;
    std::size_t total = 0;
    check(cudaMemGetInfo(&free, &total), "read the free GPU memory");
    return free;
}

}  // namespace llm
