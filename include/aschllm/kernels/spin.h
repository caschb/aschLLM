#pragma once

#include "aschllm/core/stream.h"
namespace AschLLM::Kernels {

void spin(size_t cycles, Stream &stream);

} // namespace AschLLM::Kernels
