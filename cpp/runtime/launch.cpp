#include "runtime/launch.h"

#include <stdexcept>

#include "runtime/gpu.h"

namespace llm {

KernelTimer::~KernelTimer() { clear(); }

void KernelTimer::clear() {
    for (const Span& span : spans_) {
        if (span.begin != nullptr) cudaEventDestroy(span.begin);
        if (span.end != nullptr) cudaEventDestroy(span.end);
    }
    spans_.clear();
}

void KernelTimer::start(const std::string& kernel, cudaStream_t stream) {
    Span& span = spans_.emplace_back();
    span.kernel = kernel;
    check(cudaEventCreate(&span.begin), "create a timer event");
    check(cudaEventCreate(&span.end), "create a timer event");
    check(cudaEventRecord(span.begin, stream), "record a timer event");
}

void KernelTimer::stop(cudaStream_t stream) {
    check(cudaEventRecord(spans_.back().end, stream), "record a timer event");
}

std::vector<KernelTime> KernelTimer::collect() {
    std::vector<KernelTime> times;
    for (const Span& span : spans_) {
        check(cudaEventSynchronize(span.end), "wait for a timer event");
        float milliseconds = 0;
        check(cudaEventElapsedTime(&milliseconds, span.begin, span.end), "read a timer event");
        times.push_back({span.kernel, milliseconds / 1000.0});
    }
    clear();
    return times;
}

void launch(const Kernel& kernel, const KernelArgs& args, cudaStream_t stream, KernelTimer* timer) {
    // Built only when needed: the engine launches hundreds of kernels for every token.
    const auto label = [&] { return kernel.name + "/" + kernel.variant; };
    if (args.tensors.size() != kernel.tensors.size() ||
        args.numbers.size() != kernel.numbers.size()) {
        throw std::invalid_argument("wrong number of arguments for kernel " + label());
    }
    if (timer != nullptr) {
        timer->start(label(), stream);
    }
    kernel.launch(args, stream);
    // A launch returns nothing, so launch errors must be asked for.
    if (const cudaError_t status = cudaGetLastError(); status != cudaSuccess) {
        check(status, ("launch kernel " + label()).c_str());
    }
    if (timer != nullptr) {
        timer->stop(stream);
    }
}

}  // namespace llm
