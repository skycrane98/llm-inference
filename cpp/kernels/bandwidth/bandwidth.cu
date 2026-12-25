#include <cuda_runtime.h>

#include <chrono>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/bandwidth/bandwidth.h"

namespace llm {
namespace {

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

template <typename T>
class GpuArray {
   public:
    explicit GpuArray(std::size_t count) {
        check(cudaMalloc(&data_, count * sizeof(T)), "cudaMalloc");
    }
    ~GpuArray() { cudaFree(data_); }
    GpuArray(const GpuArray&) = delete;
    GpuArray& operator=(const GpuArray&) = delete;

    T* get() const { return static_cast<T*>(data_); }

   private:
    void* data_ = nullptr;
};

// uint4 is four 32-bit words, 16 bytes: the most that one thread can load at once.
constexpr std::size_t kThreads = 256;
constexpr std::size_t kLoadsPerThread = kBandwidthPiece / (kThreads * sizeof(uint4));

// In each step of the loop, the 256 threads of a block together access 4 KiB without gaps.
__device__ std::size_t element(std::size_t step) {
    return (blockIdx.x * kLoadsPerThread + step) * kThreads + threadIdx.x;
}

// Every word holds its own position, so the correct sum is known in advance.
__global__ void fill_kernel(uint4* data) {
    for (std::size_t step = 0; step < kLoadsPerThread; ++step) {
        const std::size_t i = element(step);
        const auto word = static_cast<unsigned>(4 * i);
        data[i] = make_uint4(word, word + 1, word + 2, word + 3);
    }
}

// The compiler removes loads whose result is never used. Adding everything up and storing the sum
// keeps them. The sums are 8 bytes for every 4 KiB read, too few to affect the result.
//
// The sum needs 64 bits. In 32 bits, every piece of 1 MiB adds the same amount, because the
// differences are multiples of 2^32. Reading one piece again and again would then look correct.
__global__ void read_kernel(const uint4* data, std::uint64_t* sums) {
    std::uint64_t sum = 0;
    for (std::size_t step = 0; step < kLoadsPerThread; ++step) {
        const uint4 value = data[element(step)];
        sum += std::uint64_t{value.x} + value.y + value.z + value.w;
    }
    sums[blockIdx.x * kThreads + threadIdx.x] = sum;
}

__global__ void copy_kernel(const uint4* from, uint4* to) {
    for (std::size_t step = 0; step < kLoadsPerThread; ++step) {
        const std::size_t i = element(step);
        to[i] = from[i];
    }
}

int block_count(std::size_t bytes, int passes) {
    if (bytes == 0 || bytes % kBandwidthPiece != 0) {
        throw std::invalid_argument("bandwidth: bytes must be a positive multiple of 1 MiB");
    }
    if (passes < 1) {
        throw std::invalid_argument("bandwidth: passes must be at least 1");
    }
    // Above this size, the position of a word no longer fits into the word.
    if (bytes > std::size_t{16} << 30) {
        throw std::invalid_argument("bandwidth: bytes must be at most 16 GiB");
    }
    return static_cast<int>(bytes / kBandwidthPiece);
}

// Calls `launch` once per pass and returns the seconds until the GPU has finished all of them.
template <typename Launch>
double time_passes(int passes, Launch launch) {
    check(cudaDeviceSynchronize(), "wait for earlier work");
    const auto start = std::chrono::steady_clock::now();
    for (int pass = 0; pass < passes; ++pass) {
        launch();
    }
    check(cudaGetLastError(), "launch bandwidth kernel");
    check(cudaDeviceSynchronize(), "wait for bandwidth kernel");
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

std::uint64_t add_up(const GpuArray<std::uint64_t>& sums, std::size_t count) {
    std::vector<std::uint64_t> values(count);
    check(cudaMemcpy(values.data(), sums.get(), count * sizeof(std::uint64_t),
                     cudaMemcpyDeviceToHost),
          "copy sums to the CPU");
    return std::accumulate(values.begin(), values.end(), std::uint64_t{0});
}

}  // namespace

BandwidthRun measure_read(std::size_t bytes, int passes) {
    const int blocks = block_count(bytes, passes);
    GpuArray<uint4> data(bytes / sizeof(uint4));
    GpuArray<std::uint64_t> sums(blocks * kThreads);

    fill_kernel<<<blocks, kThreads>>>(data.get());
    const double seconds =
        time_passes(passes, [&] { read_kernel<<<blocks, kThreads>>>(data.get(), sums.get()); });
    return {seconds, add_up(sums, blocks * kThreads)};
}

BandwidthRun measure_copy(std::size_t bytes, int passes) {
    const int blocks = block_count(bytes, passes);
    GpuArray<uint4> from(bytes / sizeof(uint4));
    GpuArray<uint4> to(bytes / sizeof(uint4));
    GpuArray<std::uint64_t> sums(blocks * kThreads);

    fill_kernel<<<blocks, kThreads>>>(from.get());
    // New GPU memory can still hold the result of an earlier run, which would look correct.
    check(cudaMemset(to.get(), 0, bytes), "clear the target buffer");
    const double seconds =
        time_passes(passes, [&] { copy_kernel<<<blocks, kThreads>>>(from.get(), to.get()); });

    read_kernel<<<blocks, kThreads>>>(to.get(), sums.get());
    check(cudaGetLastError(), "launch checksum kernel");
    return {seconds, add_up(sums, blocks * kThreads)};
}

std::uint64_t expected_checksum(std::size_t bytes) {
    // 0 + 1 + ... + (n - 1) = n * (n - 1) / 2. At 16 GiB, n is 2^32, so 64 bits are enough.
    const std::uint64_t n = bytes / sizeof(std::uint32_t);
    return n * (n - 1) / 2;
}

}  // namespace llm
