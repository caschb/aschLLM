#pragma once
#include "aschllm/core/device_buffer.h"
#include "aschllm/core/stream.h"

#include <cstddef>

namespace AschLLM::Kernels {

enum CopyVariant { Scalar };

struct CopyConfig {
  CopyVariant variant;
  size_t block_size = 32;
};

void copy(AschLLM::DeviceSpan<float> dst, AschLLM::DeviceSpan<float> src,
          AschLLM::Stream &stream, CopyConfig config = {});
} // namespace AschLLM::Kernels
