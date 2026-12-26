add_library(aschLLMBench_lib src/l2_flusher.cpp src/timer.cpp
    src/stats.cpp
    src/writer.cpp
    src/run_info.cpp
    src/harness.cpp)

target_include_directories(aschLLMBench_lib PUBLIC include)
target_link_libraries(aschLLMBench_lib PUBLIC aschLLM_lib aschLLM_kernels)

add_executable(aschLLMBench bench.cpp )

target_link_libraries(aschLLMBench PRIVATE aschLLMBench_lib)
