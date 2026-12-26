#include "aschllm/kernels/copy.h"

namespace AschLLM::Kernels {
namespace {
__global__ void copy_kernel_scalar(size_t total_elements,
                                   float *__restrict__ dst,
                                   const float *__restrict__ src) {
  auto idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx < total_elements) {
    dst[idx] = src[idx];
  }
}
} // namespace

void copy(AschLLM::DeviceSpan<float> dst, AschLLM::DeviceSpan<float> src,
          AschLLM::Stream &stream, CopyConfig config) {}
} // namespace AschLLM::Kernels
