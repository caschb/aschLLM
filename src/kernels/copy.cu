#include "aschllm/kernels/copy.h"

#include "aschllm/core/device_info.h"
#include "aschllm/core/error_handling.h"

#include "spdlog/spdlog.h"

#include <driver_types.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace AschLLM::Kernels {
namespace {

constexpr int blocksPerSm = 4;

template <int BlockSize>
__global__ void __launch_bounds__(BlockSize)
    copy_kernel_scalar(size_t total_elements, float *__restrict__ dst,
                       const float *__restrict__ src) {
  static_assert(BlockSize % 32 == 0 && BlockSize <= 1024);
  const auto stride = gridDim.x * BlockSize;

  for (auto idx = blockIdx.x * BlockSize + threadIdx.x; idx < total_elements;
       idx += stride) {
    dst[idx] = src[idx];
  }
}

template <int BlockSize>
void launch(CopyVariant variant, float *dst, float *src, size_t total_elements,
            cudaStream_t stream) {
  auto dev_info = DeviceInfo(0);
  const auto work = total_elements;
  const auto needed = (work + BlockSize - 1) / BlockSize;
  const auto cap =
      std::size_t(dev_info.getSharedMultiprocessorCount()) * blocksPerSm;
  const auto grid = std::min(needed, cap);

  spdlog::debug("Work: {} Needed: {} Cap: {} Grid: {}", work, needed, cap,
                grid);

  switch (variant) {

  case Scalar:
    copy_kernel_scalar<BlockSize>
        <<<grid, BlockSize, 0, stream>>>(total_elements, dst, src);
    break;
  }

  CUDA_CHECK_LAUNCH();
}
} // namespace

void copy(DeviceSpan<float> dst, DeviceSpan<float> src, Stream &stream,
          CopyConfig config) {

  SIZE_CHECK(dst.length, src.length);

  switch (config.block_size) {
  case 128:
    launch<128>(config.variant, dst.buffer_dev, src.buffer_dev, src.length,
                stream.get_cuda_stream());
    break;
  case 256:
    launch<256>(config.variant, dst.buffer_dev, src.buffer_dev, src.length,
                stream.get_cuda_stream());
    break;
  case 512:
    launch<512>(config.variant, dst.buffer_dev, src.buffer_dev, src.length,
                stream.get_cuda_stream());
    break;
  case 1024:
    launch<1024>(config.variant, dst.buffer_dev, src.buffer_dev, src.length,
                 stream.get_cuda_stream());
    break;
  default:
    throw std::invalid_argument("copy: unsupported block_size");
  }
}
} // namespace AschLLM::Kernels
