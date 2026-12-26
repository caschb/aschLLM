#pragma once
#include <cstddef>
#include "aschllm/core/device_buffer.h"
#include "aschllm/core/stream.h"

namespace AschLLM::Kernels {

    enum CopyVariant { Scalar };

    struct CopyConfig {
        CopyVariant variant;
        size_t block_size = 32;
    };

    void copy(AschLLM::DeviceSpan<float> dst, AschLLM::DeviceSpan<float> src, AschLLM::Stream &stream, CopyConfig config = {});
}