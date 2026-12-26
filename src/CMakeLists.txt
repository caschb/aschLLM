find_package(CUDAToolkit)

add_library(aschLLM_lib STATIC
    core/error_handling.cpp core/stream.cpp core/device_info.cpp core/event.cpp)

add_library(aschLLM_kernels STATIC kernels/copy.cu kernels/spin.cu)

option(ASCHLLM_SYNC_AFTER_LAUNCH "Sync after every kernel launch" OFF)

target_compile_definitions(aschLLM_lib PUBLIC
    $<$<BOOL:${ASCHLLM_SYNC_AFTER_LAUNCH}>:ASCHLLM_SYNC_AFTER_LAUNCH>)

target_link_libraries(aschLLM_lib PUBLIC aschLLM_flags CUDA::cudart spdlog::spdlog_header_only)
target_link_libraries(aschLLM_kernels PUBLIC aschLLM_flags CUDA::cudart aschLLM_lib)
