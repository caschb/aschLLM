#include "aschllm/kernels/spin.h"

#include "aschllm/core/stream.h"

#include <cstdio>

namespace AschLLM::Kernels {
namespace {
__global__ void spin_kernel(size_t cycles) {
  auto initial_cycles = clock64();

  while (clock64() - initial_cycles < cycles) {
  }
}
} // namespace
void spin(size_t cycles, Stream &stream) {
  spin_kernel<<<1, 1, 0, stream.get_cuda_stream()>>>(cycles);
}
} // namespace AschLLM::Kernels
