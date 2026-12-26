#pragma once

#include <cuda_runtime.h>

#include <functional>
#include <vector>

namespace llm {

// Many kernel launches, recorded once and then started with a single call. The GPU then knows the
// next kernel before the one before it has finished, so the gaps between them become short.
//
// The recording contains the arguments and sizes of every launch. Kernels where these change must
// be marked. Before a launch, their new arguments can be copied from a second, smaller recording.
class KernelGraph {
   public:
    KernelGraph() = default;
    ~KernelGraph();
    KernelGraph(const KernelGraph&) = delete;
    KernelGraph& operator=(const KernelGraph&) = delete;

    // Calls `launches`, but the kernels that it puts into the stream are recorded and do not run.
    // Only for an empty graph.
    void record(cudaStream_t stream, const std::function<void()>& launches);
    // To be called while recording: the arguments of the last kernel change from time to time.
    void mark_last(cudaStream_t stream);

    // Makes the recording ready to launch. It takes a few milliseconds.
    void prepare();
    // The marked kernels get the arguments of the marked kernels in `changes`, in the same order.
    // A launch that is still running is not affected.
    void update(const KernelGraph& changes);
    // Starts everything and returns without waiting.
    void launch(cudaStream_t stream) const;

    bool is_ready() const { return ready_ != nullptr; }

   private:
    cudaGraph_t recording_ = nullptr;
    cudaGraphExec_t ready_ = nullptr;
    std::vector<cudaGraphNode_t> marked_;
};

}  // namespace llm
