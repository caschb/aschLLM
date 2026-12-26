#include "l2_flusher.h"

namespace AschLLM::Bench
{
    void L2Flusher::flush_stream(const AschLLM::Stream &stream)
    {
        l2buffer.memset_async(10, stream);
    }
} // namespace AschLLMBench
