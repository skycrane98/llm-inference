#pragma once

#include <cuda_runtime.h>

#include <string>
#include <vector>

#include "runtime/kernel.h"

namespace llm {

struct KernelTime {
    std::string kernel;  // name/variant
    double seconds;      // on the GPU
};

// Measures how long kernels run on the GPU. CUDA events are markers in the stream: the GPU notes
// the time when it reaches one. The CPU does not wait, so the order and overlap of work stay the
// same.
class KernelTimer {
   public:
    KernelTimer() = default;
    ~KernelTimer();
    KernelTimer(const KernelTimer&) = delete;
    KernelTimer& operator=(const KernelTimer&) = delete;

    void start(const std::string& kernel, cudaStream_t stream);
    void stop(cudaStream_t stream);

    // Waits for the measured kernels and returns one entry per launch, in order. The timer is empty
    // afterwards.
    std::vector<KernelTime> collect();

   private:
    struct Span {
        std::string kernel;
        cudaEvent_t begin = nullptr;
        cudaEvent_t end = nullptr;
    };
    void clear();

    std::vector<Span> spans_;
};

// The one way to start a kernel, in the engine and in tests. Errors name the kernel. Without a
// timer, nothing is measured and nothing is added to the stream.
void launch(const Kernel& kernel, const KernelArgs& args, cudaStream_t stream,
            KernelTimer* timer = nullptr);

}  // namespace llm
