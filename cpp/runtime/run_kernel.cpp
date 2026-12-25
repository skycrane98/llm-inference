#include "runtime/run_kernel.h"

#include <algorithm>
#include <stdexcept>

#include "runtime/gpu.h"
#include "runtime/launch.h"

namespace llm {
namespace {

constexpr int kGuardValue = 0xA5;

// A copy of a CPU array in GPU memory, with a guard zone of known bytes on both sides.
class GuardedCopy {
   public:
    explicit GuardedCopy(const Tensor& cpu)
        : bytes_(cpu.bytes()), buffer_(bytes_ + 2 * kAlignment) {
        check(cudaMemset(buffer_.data(), kGuardValue, bytes_ + 2 * kAlignment), "fill guard zones");
        check(cudaMemcpy(data(), cpu.data, bytes_, cudaMemcpyHostToDevice), "copy to the GPU");
    }

    std::byte* data() const { return buffer_.data() + kAlignment; }

    void copy_back(const Tensor& cpu) const {
        check(cudaMemcpy(cpu.data, data(), bytes_, cudaMemcpyDeviceToHost), "copy to the CPU");
    }

    bool guards_intact() const {
        std::vector<std::byte> guards(2 * kAlignment);
        check(cudaMemcpy(guards.data(), buffer_.data(), kAlignment, cudaMemcpyDeviceToHost),
              "read a guard zone");
        check(cudaMemcpy(guards.data() + kAlignment, data() + bytes_, kAlignment,
                         cudaMemcpyDeviceToHost),
              "read a guard zone");
        return std::ranges::all_of(guards, [](std::byte b) { return b == std::byte{kGuardValue}; });
    }

   private:
    std::size_t bytes_;
    GpuBuffer buffer_;
};

}  // namespace

double run_kernel(const Kernel& kernel, const std::vector<Tensor>& cpu_tensors,
                  const std::vector<double>& numbers) {
    std::vector<GuardedCopy> copies;
    KernelArgs args{.tensors = cpu_tensors, .numbers = numbers};
    for (Tensor& tensor : args.tensors) {
        tensor.data = copies.emplace_back(tensor).data();
    }

    Stream stream;
    KernelTimer timer;
    launch(kernel, args, stream.get(), &timer);
    stream.wait();

    for (std::size_t i = 0; i < copies.size(); ++i) {
        const TensorParam& param = kernel.tensors[i];
        if (!copies[i].guards_intact()) {
            throw std::runtime_error("kernel " + kernel.name + "/" + kernel.variant +
                                     " writes outside of '" + param.name + "'");
        }
        if (param.access != Access::kIn) {
            copies[i].copy_back(cpu_tensors[i]);
        }
    }
    return timer.collect().front().seconds;
}

}  // namespace llm
