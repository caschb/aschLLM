#include "aschllm/core/device_info.h"
#include "aschllm/kernels/copy.h"
#include "aschllm/kernels/spin.h"
#include "aschllmbench/stats.h"
#include "aschllmbench/timer.h"

#include "spdlog/cfg/env.h"
#include "spdlog/spdlog.h"

#include <cstdlib>
#include <vector>

auto main(int argc, char **argv) -> int {
  if (argc != 4) {
    spdlog::error("Usage {} <total_elements> <cycles> <repeats>", argv[0]);
    exit(EXIT_FAILURE);
  }

  auto total_elements = strtol(argv[1], nullptr, 10);
  auto cycles = strtol(argv[2], nullptr, 10);
  auto repeats = strtol(argv[3], nullptr, 10);

  std::vector<float> x(total_elements);
  std::vector<float> y(total_elements, 0.);

  AschLLM::DeviceInfo dev{0};

  spdlog::cfg::load_env_levels();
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

  spdlog::debug("Level is debug");

  for (auto i = 0l; i < total_elements; ++i) {
    x[i] = 10. * (i + 1);
  }

  AschLLM::DeviceBuffer<float> x_dev(x.size());
  AschLLM::DeviceBuffer<float> y_dev(y.size());
  x_dev.copy_host_to_dev(x);
  AschLLM::Stream stream;

  std::vector<AschLLM::Bench::Timer> timers;
  for (auto i = 0l; i < repeats; ++i) {

    AschLLM::Bench::Timer timer;
    timer.start_timer(stream);
    AschLLM::Kernels::copy(y_dev.as_span(), x_dev.as_span(), stream);
    timer.stop_timer(stream);
    stream.synchronize();

    timers.push_back(std::move(timer));
  }

  y_dev.copy_dev_to_host(y);

  auto msm = std::mismatch(x.begin(), x.end(), y.begin());
  if (msm.first != x.end()) {
    spdlog::error("Mismatch! x: {}, y: {}", *msm.first, *msm.second);
    return EXIT_FAILURE;
  }

  auto stats = AschLLM::Bench::Stats::compute_stats(timers);

  spdlog::info("Median duration: {}", stats.median);

  timers.clear();

  for (auto i = 0l; i < repeats; ++i) {

    AschLLM::Bench::Timer timer;
    timer.start_timer(stream);
    AschLLM::Kernels::spin(cycles, stream);

    timer.stop_timer(stream);
    stream.synchronize();

    timers.push_back(std::move(timer));
  }
  stats = AschLLM::Bench::Stats::compute_stats(timers);

  spdlog::info("Median duration: {}", stats.median);

  return EXIT_SUCCESS;
}
