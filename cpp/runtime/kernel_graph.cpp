#include "runtime/kernel_graph.h"

#include <cstddef>
#include <stdexcept>

#include "runtime/gpu.h"

namespace llm {

KernelGraph::~KernelGraph() {
    if (ready_ != nullptr) {
        cudaGraphExecDestroy(ready_);
    }
    if (recording_ != nullptr) {
        cudaGraphDestroy(recording_);
    }
}

void KernelGraph::record(cudaStream_t stream, const std::function<void()>& launches) {
    if (recording_ != nullptr) {
        throw std::logic_error("this graph has a recording already");
    }
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "start a recording");
    try {
        launches();
    } catch (...) {
        // Otherwise the stream would go on recording, and never run a kernel again.
        cudaStreamEndCapture(stream, &recording_);
        throw;
    }
    check(cudaStreamEndCapture(stream, &recording_), "finish a recording");
}

void KernelGraph::mark_last(cudaStream_t stream) {
    // The next kernel in this stream would have to wait for exactly one: the last one.
    cudaStreamCaptureStatus status{};
    const cudaGraphNode_t* last = nullptr;
    std::size_t count = 0;
    check(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &last, nullptr, &count),
          "find the last recorded kernel");
    if (status != cudaStreamCaptureStatusActive || count != 1) {
        throw std::logic_error("there is no recorded kernel to mark");
    }
    marked_.push_back(last[0]);
}

void KernelGraph::prepare() {
    check(cudaGraphInstantiate(&ready_, recording_, 0), "prepare a graph");
}

void KernelGraph::update(const KernelGraph& changes) {
    if (changes.marked_.size() != marked_.size()) {
        throw std::logic_error("the two graphs have different marked kernels");
    }
    for (std::size_t i = 0; i < marked_.size(); ++i) {
        cudaKernelNodeParams params{};
        check(cudaGraphKernelNodeGetParams(changes.marked_[i], &params), "read new arguments");
        check(cudaGraphExecKernelNodeSetParams(ready_, marked_[i], &params), "set new arguments");
    }
}

void KernelGraph::launch(cudaStream_t stream) const {
    check(cudaGraphLaunch(ready_, stream), "launch a graph");
}

}  // namespace llm
