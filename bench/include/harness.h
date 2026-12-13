#pragma once

#include "run_info.h"
#include <string>

namespace AschLLMBench
{
    class Harness
    {
    public:
        struct Spec
        {
            std::string name;
        };
        Harness();
        RunInfo operator()(const Spec spec, auto &&kernel_launcher) const;
    };
} // namespace AschLLMBench
