# DeepSeek-V4.1 attention, compute side: the query path, sparse MQA with the sink, the grouped output.
add_library(deepseek41_attn STATIC
  src/models/deepseek41/kernels/attn_mqa.cu
  src/models/deepseek41/kernels/q_path.cu
  src/models/deepseek41/kernels/attn_out.cu
  src/models/deepseek41/kernels/attn_out_grouped.cu
  src/models/deepseek41/kernels/prefill_attn.cu)
target_include_directories(deepseek41_attn PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(deepseek41_attn PUBLIC kernels ${_gpu_runtime_target})
set_target_properties(deepseek41_attn PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})

if(BUILD_TESTING)
  add_executable(ds41_attn_mqa_parity src/models/deepseek41/kernels/attn_mqa_parity.cpp)
  target_include_directories(ds41_attn_mqa_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(ds41_attn_mqa_parity PRIVATE deepseek41_attn ${_gpu_runtime_target})
  basalt_gpu_test(NAME ds41_attn_mqa_parity COMMAND ds41_attn_mqa_parity)
  add_executable(ds41_attn_out_parity src/models/deepseek41/kernels/attn_out_parity.cpp)
  target_include_directories(ds41_attn_out_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(ds41_attn_out_parity PRIVATE deepseek41_attn ${_gpu_runtime_target})
  basalt_gpu_test(NAME ds41_attn_out_parity COMMAND ds41_attn_out_parity)
  add_executable(ds41_q_path_parity src/models/deepseek41/kernels/q_path_parity.cpp)
  target_include_directories(ds41_q_path_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(ds41_q_path_parity PRIVATE deepseek41_attn ${_gpu_runtime_target})
  basalt_gpu_test(NAME ds41_q_path_parity COMMAND ds41_q_path_parity)
  add_executable(ds41_prefill_attn_parity src/models/deepseek41/kernels/prefill_attn_parity.cpp)
  target_include_directories(ds41_prefill_attn_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(ds41_prefill_attn_parity PRIVATE deepseek41_attn ${_gpu_runtime_target})
  basalt_gpu_test(NAME ds41_prefill_attn_parity COMMAND ds41_prefill_attn_parity)
endif()

if(BUILD_TESTING)
# The kernels these tests drive are built for the Blackwell card alone (the ARCH_A deepseek41_attn lib): on an
# older card the tests skip (the probe in each main returns the skip code).
set_tests_properties(ds41_attn_mqa_parity ds41_attn_out_parity ds41_q_path_parity
    ds41_prefill_attn_parity
    PROPERTIES SKIP_RETURN_CODE 77)
endif()
