#include "aschllm/core/device_info.h"
#include "aschllm/kernels/copy.h"

#include "spdlog/spdlog.h"

#include <cstdlib>
#include <vector>

auto main(int argc, char **argv) -> int {
  if (argc != 3) {
    spdlog::error("Usage {} <threads_per_block> <total_elements>", argv[0]);
    exit(EXIT_FAILURE);
  }

  auto threads_per_block = strtol(argv[1], nullptr, 10);
  auto total_elements = strtol(argv[0], nullptr, 10);

  std::vector<float> x(total_elements);
  std::vector<float> y(total_elements, 0.);

  AschLLM::DeviceInfo dev{0};

  spdlog::info("GPU#0 {}", dev.getDeviceName());
  spdlog::info("GPU#0 Clock Rate {} kHz", dev.getClockRate());
  spdlog::info("GPU#0 L2 Cache Size {} B", dev.getL2CacheSize());
  spdlog::info("GPU#0 Max Shared Memory Per Block {}",
               dev.getMaxSharedMemoryPerBlock());
  spdlog::info("GPU#0 Memory Bus Width {}", dev.getMemoryBusWidth());
  spdlog::info("GPU#0 Memory Clock Rate {}", dev.getMemoryClockRate());
  spdlog::info("GPU#0 Shared Multiprocessor Count {}",
               dev.getSharedMultiprocessorCount());
  spdlog::info("GPU#0 Async Engine Count {}", dev.getAsyncEngineCount());
  spdlog::debug("Running with: threads_per_block={}, total_elements={}",
                threads_per_block, total_elements);

  for (auto i = 0l; i < total_elements; ++i) {
    x[i] = 10. * (i + 1);
  }

  AschLLM::DeviceBuffer<float> x_dev(x.size());
  AschLLM::DeviceBuffer<float> y_dev(y.size());
  x_dev.copy_host_to_dev(x);
  AschLLM::Stream stream;

  AschLLM::Kernels::copy(y_dev.as_span(), x_dev.as_span(), stream);

  stream.synchronize();

  y_dev.copy_dev_to_host(y);

  auto msm = std::mismatch(x.begin(), x.end(), y.begin());
  if (msm.first != x.end()) {
    spdlog::error("Mismatch! x: {}, y: {}", *msm.first, *msm.second);
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
