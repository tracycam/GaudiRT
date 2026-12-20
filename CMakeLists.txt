cmake_minimum_required(VERSION 3.20)
project(GaudiRT VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Strictly bare-metal: ONLY libhl-thunk.so + libscal.so.
# ZERO libSynapse.so, ZERO libSynapseMme.so, ZERO libhcl.so, ZERO libTPCFuser.so, ZERO libtorch.
option(GAUDIRT_BUILD_DEVICE "Build Gaudi2 device runtime and silicon tests (requires hl-thunk/scal)" ON)

enable_testing()
find_package(Threads REQUIRED)

# Guard 1 (host-only): Public include/gaudirt/ headers (L0/L1 + L2 ops + L3a C11 ABI) must NEVER leak vendor/HW/Synapse/Torch/Python headers.
add_test(
  NAME test_00_clean_public_headers
  COMMAND sh -c "! grep -rnE 'scal\\.h|hlthunk|gaudi2_|tpc_regs|synapse|hccl|torch|Python\\.h|pybind11' ${CMAKE_CURRENT_SOURCE_DIR}/include/gaudirt/"
)

# Guard 1a (host-only): L3a C11 ABI headers must parse cleanly under a strict C11 compiler.
add_test(
  NAME test_00_clean_c_api_header
  COMMAND sh -c "! grep -rnE 'namespace ' ${CMAKE_CURRENT_SOURCE_DIR}/include/gaudirt/c_api.h ${CMAKE_CURRENT_SOURCE_DIR}/include/gaudirt/c_ops.h && cc -std=c11 -Wall -Wextra -Werror -I${CMAKE_CURRENT_SOURCE_DIR}/include -x c -fsyntax-only ${CMAKE_CURRENT_SOURCE_DIR}/include/gaudirt/c_api.h && cc -std=c11 -Wall -Wextra -Werror -I${CMAKE_CURRENT_SOURCE_DIR}/include -x c -fsyntax-only ${CMAKE_CURRENT_SOURCE_DIR}/include/gaudirt/c_ops.h"
)

# Guard 1c (host-only): Zero upper-layer framework or model-family names in GaudiRT headers, sources, or kernels.
add_test(
  NAME test_00_no_upper_layer_pollution
  COMMAND sh -c "! grep -rniE 'sglang|vllm|flashinfer|deepseek|qwen|mixtral|llama|dspark|engram|mamba|kimi|gemma|eagle|ngram' ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/kernels"
)

# Guard 1b (host-only): Negative/positive self-test of ELF dependency guard script.
add_test(
  NAME test_00_elf_dep_guard_selftest
  COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_elf_deps.sh" --self-test
)

# Guard 2 (host-only): Numerical verifier + HazardEngine + MME descriptor + SyncPool + CommProtocol unit tests (zero SDK required).
add_executable(test_00_host_unit
  tests/test_00_host_unit.cpp
  src/sram_arena.cpp
  src/mme_desc.cpp
  src/hw/sync_pool.cpp
  src/ops/vliw/vliw_program.cpp
)
target_include_directories(test_00_host_unit PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/tests
)
target_link_libraries(test_00_host_unit PRIVATE Threads::Threads)
target_compile_definitions(test_00_host_unit PRIVATE GAUDIRT_HOST_ONLY=1)
target_compile_options(test_00_host_unit PRIVATE -Wall -Wextra)
add_test(NAME test_00_host_unit COMMAND test_00_host_unit)

# Guard 2b (host-only): L2 pure-host SHA-256 + TPC-C Codegen IR/emitter + FlashInfer AttentionPlan + KernelCache pipe tests.
add_executable(test_00_ops_host_unit
  tests/test_00_ops_host_unit.cpp
  src/sram_arena.cpp
  src/mme_desc.cpp
  src/ops/sha256.cpp
  src/ops/codegen.cpp
  src/ops/vliw/vliw_program.cpp
  src/ops/vliw/vliw_dag.cpp
  src/ops/vliw/gaudi2_vliw_math.cpp
  src/ops/vliw/codegen_vliw_backend.cpp
  src/ops/vliw/indexing_vliw.cpp
  src/ops/attention_plan.cpp
  src/ops/moe_plan.cpp
  src/ops/linear_attn_plan.cpp
  src/ops/kernel_cache.cpp
)
target_include_directories(test_00_ops_host_unit PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/src/ops
  ${CMAKE_CURRENT_SOURCE_DIR}/tests
)
target_link_libraries(test_00_ops_host_unit PRIVATE Threads::Threads)
target_compile_definitions(test_00_ops_host_unit PRIVATE
  GAUDIRT_DEFAULT_AOT_KERNEL_DIR="${CMAKE_CURRENT_BINARY_DIR}/aot_kernels"
  GAUDIRT_DEFAULT_KERNEL_INCLUDE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/kernels/common"
)
target_compile_options(test_00_ops_host_unit PRIVATE -Wall -Wextra)
add_test(NAME test_00_ops_host_unit COMMAND test_00_ops_host_unit)

if(GAUDIRT_BUILD_DEVICE)

  find_path(HLTHUNK_INCLUDE_DIR
    NAMES hlthunk.h
    PATHS /usr/include/habanalabs
    REQUIRED
  )

  find_library(HLTHUNK_LIB
    NAMES hl-thunk
    PATHS /usr/lib/habanalabs
    REQUIRED
  )

  find_library(SCAL_LIB
    NAMES scal
    PATHS /usr/lib/habanalabs
    REQUIRED
  )

  find_path(HBLDV_INCLUDE_DIR
    NAMES infiniband/hbldv.h
    PATHS
      /opt/habanalabs/rdma-core/src/build/include
      /opt/habanalabs/rdma-core/include
      /usr/include/habanalabs
      /usr/include
    REQUIRED
  )

  add_library(gaudirt SHARED
    src/device.cpp
    src/sram_arena.cpp
    src/stream.cpp
    src/profiler.cpp
    src/tpc_elf.cpp
    src/mme_desc.cpp
    src/graph.cpp
    src/hw/sync_pool.cpp
    src/ops/vliw/vliw_program.cpp
    src/comm/hbl_transport.cpp
    src/comm/comm.cpp
  )

  # Public include surface is 100% pure C++20 (zero scal/hlthunk/HW/verbs header leakage).
  target_include_directories(gaudirt
    PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
    SYSTEM PRIVATE
      ${HLTHUNK_INCLUDE_DIR}
      ${HBLDV_INCLUDE_DIR}
      /usr/include/drm
      /usr/include/libdrm
  )

  target_link_libraries(gaudirt
    PRIVATE
      ${HLTHUNK_LIB}
      ${SCAL_LIB}
      ${CMAKE_DL_LIBS}
      Threads::Threads
  )

  target_compile_options(gaudirt PRIVATE -Wall -Wextra)

  # L2 Operator Library + TPC-C Fusion Codegen + KernelCache.
  # Strict architectural boundary: links ONLY public `gaudirt` (zero src/ internals, zero scal/hlthunk).
  add_library(gaudirt_ops SHARED
    src/ops/sha256.cpp
    src/ops/codegen.cpp
    src/ops/vliw/vliw_dag.cpp
    src/ops/vliw/gaudi2_vliw_math.cpp
    src/ops/vliw/codegen_vliw_backend.cpp
    src/ops/vliw/indexing_vliw.cpp
    src/ops/attention_plan.cpp
    src/ops/moe_plan.cpp
    src/ops/linear_attn_plan.cpp
    src/ops/kernel_cache.cpp
    src/ops/graph_vliw_fusion.cpp
    src/ops/ops.cpp
    src/ops/ops_indexing.cpp
    src/ops/moe.cpp
    src/ops/conv1d.cpp
    src/ops/linear_attn.cpp
  )
  target_link_libraries(gaudirt_ops PUBLIC gaudirt)
  target_compile_definitions(gaudirt_ops PRIVATE
    GAUDIRT_DEFAULT_AOT_KERNEL_DIR="${CMAKE_CURRENT_BINARY_DIR}/aot_kernels"
    GAUDIRT_DEFAULT_KERNEL_INCLUDE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/kernels/common"
  )
  target_compile_options(gaudirt_ops PRIVATE -Wall -Wextra)

  # L3a Shared Native Execution Runtime C11 ABI (Context/Buffer/Graph/Lease/ExternalPin/Ops/Codegen).
  # Strict architectural boundary: links ONLY public `gaudirt_ops` + `gaudirt` (zero Torch, zero Python, zero SCAL/hl-thunk).
  add_library(gaudirt_c SHARED
    src/c_api/gaudirt_c.cpp
    src/c_api/gaudirt_ops_c.cpp
    src/c_api/gaudirt_moe_plan_c.cpp
  )
  target_include_directories(gaudirt_c PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(gaudirt_c PUBLIC gaudirt_ops gaudirt)
  target_compile_options(gaudirt_c PRIVATE -Wall -Wextra)

  # Guard 3: libgaudirt.so, libgaudirt_ops.so, and libgaudirt_c.so must NEVER link Synapse, HCL, TPCFuser, Torch, Python, or compile-time RDMA verbs.
  # Additionally, libgaudirt_ops.so and libgaudirt_c.so must NEVER directly link libscal/libhl-thunk.
  add_test(
    NAME test_00_ldd_zero_synapse
    COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_elf_deps.sh"
      $<TARGET_FILE:gaudirt>
      --forbid-ldd "libSynapse|libhcl|libTPCFuser|libComplexGuid|libtorch|libpython|libibverbshl|libhbl"
      --forbid-needed "libSynapse|libhcl|libTPCFuser|libComplexGuid|libtorch|libpython|libibverbshl|libhbl"
  )
  add_test(
    NAME test_00_ldd_ops_zero_synapse
    COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_elf_deps.sh"
      $<TARGET_FILE:gaudirt_ops>
      --forbid-ldd "libSynapse|libhcl|libTPCFuser|libComplexGuid|libtorch|libpython"
      --forbid-needed "libSynapse|libhcl|libTPCFuser|libComplexGuid|libtorch|libpython|libscal|libhl-thunk"
      --require-needed "libgaudirt\\.so"
  )
  add_test(
    NAME test_00_ldd_c_zero_synapse
    COMMAND sh "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_elf_deps.sh"
      $<TARGET_FILE:gaudirt_c>
      --forbid-ldd "libSynapse|libhcl|libTPCFuser|libComplexGuid|libtorch|libpython"
      --forbid-needed "libSynapse|libhcl|libTPCFuser|libComplexGuid|libtorch|libpython|libscal|libhl-thunk"
      --require-needed "libgaudirt_ops\\.so"
      --require-needed "libgaudirt\\.so"
  )

  set(GAUDIRT_TEST_MODULE_ID "2" CACHE STRING "Gaudi2 module_id used by CTest hardware tests")

  add_executable(test_01_device_pdma tests/test_01_device_pdma.cpp)
  target_link_libraries(test_01_device_pdma PRIVATE gaudirt)
  target_compile_options(test_01_device_pdma PRIVATE -Wall -Wextra)
  add_test(NAME test_01_device_pdma COMMAND test_01_device_pdma ${GAUDIRT_TEST_MODULE_ID})

  add_executable(test_01_c_api_contract tests/test_01_c_api_contract.cpp)
  target_link_libraries(test_01_c_api_contract PRIVATE gaudirt_c)
  target_compile_options(test_01_c_api_contract PRIVATE -Wall -Wextra -Werror)
  add_test(NAME test_01_c_api_contract COMMAND test_01_c_api_contract ${GAUDIRT_TEST_MODULE_ID})

  # Real-production LD_PRELOAD fault-injection suite (tests unmodified libgaudirt.so + libgaudirt_c.so
  # without touching /dev/accel/* or adding test-only branches to production code).
  add_library(gaudirt_test_mock_scal SHARED tests/test_mock_scal.cpp)
  target_include_directories(gaudirt_test_mock_scal
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${CMAKE_CURRENT_SOURCE_DIR}/tests
    SYSTEM PRIVATE
      ${HLTHUNK_INCLUDE_DIR}
      /usr/include/drm
      /usr/include/libdrm
  )
  target_link_libraries(gaudirt_test_mock_scal PRIVATE Threads::Threads)
  target_compile_options(gaudirt_test_mock_scal PRIVATE -Wall -Wextra)

  add_executable(test_00_l0_mock_fault tests/test_00_l0_mock_fault.cpp)
  target_include_directories(test_00_l0_mock_fault PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_link_libraries(test_00_l0_mock_fault PRIVATE gaudirt_c ${CMAKE_DL_LIBS} Threads::Threads)
  target_compile_options(test_00_l0_mock_fault PRIVATE -Wall -Wextra -Werror)
  add_test(NAME test_00_l0_mock_fault COMMAND test_00_l0_mock_fault)
  set_tests_properties(test_00_l0_mock_fault PROPERTIES
    ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:gaudirt_test_mock_scal>"
  )

  # Compile bare-metal TPC-C kernels with tpc-clang when available
  find_program(TPC_CLANG_BIN NAMES tpc-clang PATHS /opt/habanalabs/bin)

  set(GAUDIRT_TPC_COMMON_HEADERS
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/common/tpc_math_safe.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/common/tpc_kv_codec.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/common/norm_math.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/common/topk_stream_vlm.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/sampling/argmax_parts.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/quant/tpc_transpose_u8_common.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/moe/tpc_moe_n128_mac.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/moe/tpc_moe_mxfp4.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/conv1d/causal_conv1d_common.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/linear_attn/tpc_delta_common.h"
  )

  function(gaudirt_add_tpc_kernel target_var src_rel out_rel)
    set(src_abs "${CMAKE_CURRENT_SOURCE_DIR}/${src_rel}")
    set(obj_abs "${CMAKE_CURRENT_BINARY_DIR}/${out_rel}")
    get_filename_component(obj_dir "${obj_abs}" DIRECTORY)
    set(extra_flags ${ARGN})
    add_custom_command(
      OUTPUT "${obj_abs}"
      COMMAND ${CMAKE_COMMAND} -E make_directory "${obj_dir}"
      COMMAND ${TPC_CLANG_BIN} -O2 -fno-builtin -ffp-contract=off -mcpu=gaudi2
              -I"${CMAKE_CURRENT_SOURCE_DIR}/kernels/common"
              ${extra_flags}
              -c "${src_abs}" -o "${obj_abs}"
      DEPENDS "${src_abs}" ${GAUDIRT_TPC_COMMON_HEADERS}
      COMMENT "Compiling Gaudi2 TPC-C kernel ${src_rel} -> ${out_rel}"
    )
    set(${target_var} "${obj_abs}" PARENT_SCOPE)
  endfunction()

  add_executable(test_02_tpc_kernel tests/test_02_tpc_kernel.cpp)
  target_link_libraries(test_02_tpc_kernel PRIVATE gaudirt)
  target_include_directories(test_02_tpc_kernel PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_compile_options(test_02_tpc_kernel PRIVATE -Wall -Wextra)

  add_executable(test_03_mme_sram_fused tests/test_03_mme_sram_fused.cpp)
  target_link_libraries(test_03_mme_sram_fused PRIVATE gaudirt)
  target_include_directories(test_03_mme_sram_fused PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_compile_options(test_03_mme_sram_fused PRIVATE -Wall -Wextra)

  add_executable(test_04_eager_capture_patch tests/test_04_eager_capture_patch.cpp)
  target_link_libraries(test_04_eager_capture_patch PRIVATE gaudirt)
  target_include_directories(test_04_eager_capture_patch PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_compile_options(test_04_eager_capture_patch PRIVATE -Wall -Wextra)

  add_executable(test_05_stage2_mme_edma tests/test_05_stage2_mme_edma.cpp)
  target_link_libraries(test_05_stage2_mme_edma PRIVATE gaudirt)
  target_include_directories(test_05_stage2_mme_edma PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_compile_options(test_05_stage2_mme_edma PRIVATE -Wall -Wextra)

  add_executable(test_06_stage2_5a_ops_transformer tests/test_06_stage2_5a_ops_transformer.cpp)
  target_link_libraries(test_06_stage2_5a_ops_transformer PRIVATE gaudirt_ops)
  target_include_directories(test_06_stage2_5a_ops_transformer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_compile_options(test_06_stage2_5a_ops_transformer PRIVATE -Wall -Wextra)

  add_executable(test_07_stage2_5b_moe tests/test_07_stage2_5b_moe.cpp)
  target_link_libraries(test_07_stage2_5b_moe PRIVATE gaudirt_ops)
  target_include_directories(test_07_stage2_5b_moe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_compile_options(test_07_stage2_5b_moe PRIVATE -Wall -Wextra)

  add_executable(test_08_stage2_5b_linear_ssm tests/test_08_stage2_5b_linear_ssm.cpp)
  target_link_libraries(test_08_stage2_5b_linear_ssm PRIVATE gaudirt_ops)
  target_include_directories(test_08_stage2_5b_linear_ssm PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_compile_options(test_08_stage2_5b_linear_ssm PRIVATE -Wall -Wextra)

  add_executable(test_09_stage3_comm_2card tests/test_09_stage3_comm_2card.cpp)
  target_link_libraries(test_09_stage3_comm_2card PRIVATE gaudirt_ops Threads::Threads)
  target_include_directories(test_09_stage3_comm_2card PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_compile_options(test_09_stage3_comm_2card PRIVATE -Wall -Wextra)

  add_executable(test_10_stage3_comm_multicard tests/test_10_stage3_comm_multicard.cpp)
  target_link_libraries(test_10_stage3_comm_multicard PRIVATE gaudirt_ops Threads::Threads)
  target_include_directories(test_10_stage3_comm_multicard PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_compile_options(test_10_stage3_comm_multicard PRIVATE -Wall -Wextra)

  add_executable(test_11_static_pred_corerange tests/test_11_static_pred_corerange.cpp)
  target_link_libraries(test_11_static_pred_corerange PRIVATE gaudirt)
  target_include_directories(test_11_static_pred_corerange PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_compile_options(test_11_static_pred_corerange PRIVATE -Wall -Wextra)

  add_executable(test_12_profiler_json tests/test_12_profiler_json.cpp)
  target_link_libraries(test_12_profiler_json PRIVATE gaudirt_ops)
  target_include_directories(test_12_profiler_json PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_compile_options(test_12_profiler_json PRIVATE -Wall -Wextra)

  if(TPC_CLANG_BIN)
    # L0/L1 test kernels
    gaudirt_add_tpc_kernel(VEC_ADD_OBJ tests/kernels/vec_add_f32.c vec_add_f32.o)
    gaudirt_add_tpc_kernel(VEC_SCALE_OBJ tests/kernels/vec_scale_f32.c vec_scale_f32.o)
    gaudirt_add_tpc_kernel(BF16_EPILOGUE_OBJ tests/kernels/bf16_scale_bias.c bf16_scale_bias.o)
    add_custom_target(gaudirt_test_kernels ALL
      DEPENDS "${VEC_ADD_OBJ}" "${VEC_SCALE_OBJ}" "${BF16_EPILOGUE_OBJ}"
    )

    # L2 Curated Tier-1 AOT Gaudi2 Kernels
    set(AOT_OBJS "")
    macro(gaudirt_aot_kernel src_rel out_sub)
      set(_obj "")
      gaudirt_add_tpc_kernel(_obj "${src_rel}" "aot_kernels/${out_sub}" ${ARGN})
      list(APPEND AOT_OBJS "${_obj}")
    endmacro()

    gaudirt_aot_kernel(kernels/common/embedding_bf16.c              common/embedding_bf16.o)
    gaudirt_aot_kernel(kernels/common/quantized_embedding_gather.c  common/quantized_embedding_gather_bf16.o  -DGATHER_QUANT_MODE=0)
    gaudirt_aot_kernel(kernels/common/quantized_embedding_gather.c  common/quantized_embedding_gather_fp8.o   -DGATHER_QUANT_MODE=1)
    gaudirt_aot_kernel(kernels/common/quantized_embedding_gather.c  common/quantized_embedding_gather_mxfp4.o -DGATHER_QUANT_MODE=2)
    gaudirt_aot_kernel(kernels/common/quantized_embedding_gather.c  common/quantized_embedding_gather_fp8fn.o -DGATHER_QUANT_MODE=3)
    gaudirt_aot_kernel(kernels/common/stream_mix.c                  common/stream_mix_combine_bf16.o          -DSTREAM_MIX_OP=0)
    gaudirt_aot_kernel(kernels/common/stream_mix.c                  common/stream_mix_post_bf16.o             -DSTREAM_MIX_OP=1)
    gaudirt_aot_kernel(kernels/common/stream_mix.c                  common/stream_mix_proj_f32.o              -DSTREAM_MIX_OP=2)
    gaudirt_aot_kernel(kernels/common/stream_mix.c                  common/stream_mix_sinkhorn_f32.o          -DSTREAM_MIX_OP=3)
    gaudirt_aot_kernel(kernels/common/stream_mix.c                  common/stream_mix_split_w_bf16.o          -DSTREAM_MIX_OP=4)
    gaudirt_aot_kernel(kernels/common/gated_norm_residual_bf16.c    common/gated_norm_residual_bf16.o)
    gaudirt_aot_kernel(kernels/common/row_span_scatter.c           common/row_span_scatter.o)
    gaudirt_aot_kernel(kernels/common/topk.c                        common/topk_leaves.o                      -DSORT_LEAVES)
    gaudirt_aot_kernel(kernels/common/topk.c                        common/topk_merge.o)
    gaudirt_aot_kernel(kernels/common/topk_radix.c                  common/topk_radix.o)
    gaudirt_aot_kernel(kernels/common/index_cast.c                  common/i32_to_i64.o                       -DWIDEN=1)
    gaudirt_aot_kernel(kernels/common/index_cast.c                  common/i64_to_i32.o                       -DWIDEN=0)
    gaudirt_aot_kernel(kernels/common/arange.c                      common/arange_i32.o                       -DWIDE=0)
    gaudirt_aot_kernel(kernels/common/arange.c                      common/arange_i64.o                       -DWIDE=1)
    gaudirt_aot_kernel(kernels/common/i32_ops.c                     common/i32_binary.o                       -DI32_OP_MODE=0)
    gaudirt_aot_kernel(kernels/common/i32_ops.c                     common/i32_where.o                        -DI32_OP_MODE=1)
    gaudirt_aot_kernel(kernels/common/i32_ops.c                     common/i32_cmp.o                          -DI32_OP_MODE=2)
    gaudirt_aot_kernel(kernels/common/i64_binary.c                  common/i64_binary.o                       -DI64_OP_MODE=0)
    gaudirt_aot_kernel(kernels/common/i64_binary.c                  common/i64_cmp.o                          -DI64_OP_MODE=1)
    gaudirt_aot_kernel(kernels/common/i64_binary.c                  common/i64_to_f32.o                       -DI64_OP_MODE=2)
    gaudirt_aot_kernel(kernels/common/flatten_2d_checked.c          common/flatten_2d_checked_i32_i32.o       -DI0_WIDE=0 -DI1_WIDE=0)
    gaudirt_aot_kernel(kernels/common/flatten_2d_checked.c          common/flatten_2d_checked_i32_i64.o       -DI0_WIDE=0 -DI1_WIDE=1)
    gaudirt_aot_kernel(kernels/common/flatten_2d_checked.c          common/flatten_2d_checked_i64_i32.o       -DI0_WIDE=1 -DI1_WIDE=0)
    gaudirt_aot_kernel(kernels/common/flatten_2d_checked.c          common/flatten_2d_checked_i64_i64.o       -DI0_WIDE=1 -DI1_WIDE=1)
    gaudirt_aot_kernel(kernels/common/bool_u8_ops.c                 common/bool_u8_1d.o                       -DBYTE_LOGIC_MODE=0)
    gaudirt_aot_kernel(kernels/common/bool_u8_ops.c                 common/bool_u8_row_bcast.o                -DBYTE_LOGIC_MODE=1)
    gaudirt_aot_kernel(kernels/common/reduce_small_k.c              common/reduce_small_k.o)
    gaudirt_aot_kernel(kernels/common/weighted_relu_reduce.c        common/weighted_relu_reduce.o)
    gaudirt_aot_kernel(kernels/common/fp8_e4m3fn_cast.c             common/f32_to_fp8_e4m3fn.o                -DTO_FP8=1)
    gaudirt_aot_kernel(kernels/common/fp8_e4m3fn_cast.c             common/fp8_e4m3fn_to_f32.o                -DTO_FP8=0)
    gaudirt_aot_kernel(kernels/common/transpose_batched.c           common/transpose_batched_u16.o            -DELEM_BYTES=2)
    gaudirt_aot_kernel(kernels/common/transpose_batched.c           common/transpose_batched_u32.o            -DELEM_BYTES=4)
    gaudirt_aot_kernel(kernels/common/transpose_packed_u32.c        common/transpose_packed_u32.o)
    gaudirt_aot_kernel(kernels/common/transpose_batched.c           common/transpose_batched_u64.o            -DELEM_BYTES=8)
    gaudirt_aot_kernel(kernels/common/transpose_batched.c           common/transpose_batched_u128.o           -DELEM_BYTES=16)
    gaudirt_aot_kernel(kernels/common/searchsorted.c                common/searchsorted_f32.o                 -DDATA_MODE=0)
    gaudirt_aot_kernel(kernels/common/searchsorted.c                common/searchsorted_bf16.o                -DDATA_MODE=1)
    gaudirt_aot_kernel(kernels/common/searchsorted.c                common/searchsorted_i32.o                 -DDATA_MODE=2)
    gaudirt_aot_kernel(kernels/common/searchsorted.c                common/searchsorted_i64.o                 -DDATA_MODE=3)
    gaudirt_aot_kernel(kernels/common/scatter_axis.c                common/scatter_axis.o)
    gaudirt_aot_kernel(kernels/common/scatter_add_axis.c            common/scatter_add_axis_f32.o             -DDATA_MODE=0)
    gaudirt_aot_kernel(kernels/common/scatter_add_axis.c            common/scatter_add_axis_bf16.o            -DDATA_MODE=1)
    gaudirt_aot_kernel(kernels/common/scatter_add_axis.c            common/scatter_add_axis_i32.o             -DDATA_MODE=2)
    gaudirt_aot_kernel(kernels/common/scatter_add_axis.c            common/scatter_add_axis_i64.o             -DDATA_MODE=3)
    gaudirt_aot_kernel(kernels/common/gather_axis_block.c           common/gather_axis_block.o)
    gaudirt_aot_kernel(kernels/common/bcast_row_u64.c               common/bcast_row_u64.o)
    gaudirt_aot_kernel(kernels/common/slice_copy_dynamic.c          common/slice_copy_dynamic.o)
    gaudirt_aot_kernel(kernels/common/scan_last_dim.c               common/scan_last_dim_f32.o                -DSCAN_DTYPE=0)
    gaudirt_aot_kernel(kernels/common/scan_last_dim.c               common/scan_last_dim_bf16.o               -DSCAN_DTYPE=1)
    gaudirt_aot_kernel(kernels/common/scan_last_dim.c               common/scan_last_dim_i32.o                -DSCAN_DTYPE=2)
    gaudirt_aot_kernel(kernels/common/scan_last_dim.c               common/scan_last_dim_i64.o                -DSCAN_DTYPE=3)
    gaudirt_aot_kernel(kernels/common/scan_last_dim.c               common/scan_last_dim_u8.o                 -DSCAN_DTYPE=4)
    gaudirt_aot_kernel(kernels/common/reduce_axis.c                 common/reduce_axis_f32.o                  -DREDUCE_DTYPE=0)
    gaudirt_aot_kernel(kernels/common/reduce_axis.c                 common/reduce_axis_bf16.o                 -DREDUCE_DTYPE=1)
    gaudirt_aot_kernel(kernels/common/reduce_axis.c                 common/reduce_axis_i32.o                  -DREDUCE_DTYPE=2)
    gaudirt_aot_kernel(kernels/common/reduce_axis.c                 common/reduce_axis_i64.o                  -DREDUCE_DTYPE=3)
    gaudirt_aot_kernel(kernels/common/gather_strided_2d.c           common/gather_strided_2d.o)
    gaudirt_aot_kernel(kernels/common/paged_block_expand_2d.c       common/paged_block_expand_2d.o)
    gaudirt_aot_kernel(kernels/common/gather_sort_pairs_i32.c       common/gather_sort_pairs_i32.o)
    gaudirt_aot_kernel(kernels/common/topk_dynamic_len.c            common/topk_dynamic_len.o)
    gaudirt_aot_kernel(kernels/common/paged_score_topk_merge.c      common/paged_score_topk_merge.o)
    gaudirt_aot_kernel(kernels/common/paged_score_pred_prep.c       common/paged_score_pred_prep.o)
    gaudirt_aot_kernel(kernels/common/paged_score_short_circuit.c   common/paged_score_short_circuit.o)
    gaudirt_aot_kernel(kernels/common/paged_score_online_merge.c    common/paged_score_online_merge.o)
    gaudirt_aot_kernel(kernels/common/paged_k_gather_bf16.c         common/paged_k_gather_bf16.o -DKV_FORMAT=0)
    gaudirt_aot_kernel(kernels/common/paged_k_gather_bf16.c         common/paged_k_gather_fp8.o -DKV_FORMAT=1)
    gaudirt_aot_kernel(kernels/common/paged_k_gather_bf16.c         common/paged_k_gather_mxfp4.o -DKV_FORMAT=2)
    gaudirt_aot_kernel(kernels/common/paged_mme_reduce_f32.c        common/paged_mme_reduce_f32.o)
    gaudirt_aot_kernel(kernels/norm/rms_norm_bf16.c                 norm/rms_norm_bf16.o)
    gaudirt_aot_kernel(kernels/norm/fused_add_rms_norm_bf16.c       norm/fused_add_rms_norm_bf16.o)
    gaudirt_aot_kernel(kernels/norm/rms_norm_gated_bf16.c           norm/rms_norm_gated_bf16.o)
    gaudirt_aot_kernel(kernels/norm/rms_norm_gated_bf16.c           norm/rms_norm_gated_bf16_wf32.o -DRMS_NORM_W_F32)
    gaudirt_aot_kernel(kernels/quant/fp8_row_quant_bf16.c           quant/fp8_row_quant_bf16.o)
    gaudirt_aot_kernel(kernels/quant/pack_ue8m0_linear_fp8.c        quant/pack_ue8m0_linear_fp8.o)
    gaudirt_aot_kernel(kernels/quant/fp8_group_quant_bf16.c         quant/fp8_group_quant_bf16.o)
    gaudirt_aot_kernel(kernels/quant/fp8_pow2_quant_bf16.c              quant/fp8_pow2_quant_bf16.o)
    gaudirt_aot_kernel(kernels/quant/fp8_linear_epilogue.c               quant/fp8_linear_epilogue.o)
    gaudirt_aot_kernel(kernels/quant/block_fp8_scale_acc.c          quant/block_fp8_scale_acc.o)
    gaudirt_aot_kernel(kernels/quant/transpose_u8_batched.c         quant/transpose_u8_batched.o)
    gaudirt_aot_kernel(kernels/quant/mxfp4_repack_nk_to_kn.c        quant/mxfp4_repack_nk_to_kn.o)
    gaudirt_aot_kernel(kernels/quant/fp4_fake_quant.c               quant/fp4_fake_quant_bf16.o -DDATA_BF16=1)
    gaudirt_aot_kernel(kernels/quant/fp4_fake_quant.c               quant/fp4_fake_quant_f32.o  -DDATA_BF16=0)
    gaudirt_aot_kernel(kernels/attention/rotary_pos_bf16.c          attention/rotary_pos_bf16.o)
    gaudirt_aot_kernel(kernels/attention/rotary_pos_tail_bf16.c     attention/rotary_pos_tail_bf16.o)
    gaudirt_aot_kernel(kernels/attention/sparse_kv_gather_bf16.c    attention/sparse_kv_gather_bf16.o -DKV_FORMAT=0)
    gaudirt_aot_kernel(kernels/attention/sparse_kv_gather_bf16.c    attention/sparse_kv_gather_fp8.o -DKV_FORMAT=1)
    gaudirt_aot_kernel(kernels/attention/sparse_kv_gather_bf16.c    attention/sparse_kv_gather_mxfp4.o -DKV_FORMAT=2)
    gaudirt_aot_kernel(kernels/attention/sparse_attn_softmax_bf16.c attention/sparse_attn_softmax_bf16.o)
    gaudirt_aot_kernel(kernels/attention/banded_swa_gather_bf16.c   attention/banded_swa_gather_bf16.o -DKV_FORMAT=0)
    gaudirt_aot_kernel(kernels/attention/banded_swa_gather_bf16.c   attention/banded_swa_gather_fp8.o -DKV_FORMAT=1)
    gaudirt_aot_kernel(kernels/attention/banded_swa_gather_bf16.c   attention/banded_swa_gather_mxfp4.o -DKV_FORMAT=2)
    gaudirt_aot_kernel(kernels/attention/banded_swa_softmax_bf16.c  attention/banded_swa_softmax_bf16.o)
    gaudirt_aot_kernel(kernels/attention/pack_lse_chunk_f32.c       attention/pack_lse_chunk_f32.o)
    gaudirt_aot_kernel(kernels/attention/merge_attn_out_bf16.c      attention/merge_attn_out_bf16.o)
    gaudirt_aot_kernel(kernels/attention/kv_store_rows.c            attention/kv_store_rows_bf16.o -DKV_FORMAT=0)
    gaudirt_aot_kernel(kernels/attention/kv_store_rows.c            attention/kv_store_rows_fp8.o -DKV_FORMAT=1)
    gaudirt_aot_kernel(kernels/attention/kv_store_rows.c            attention/kv_store_rows_mxfp4.o -DKV_FORMAT=2)
    gaudirt_aot_kernel(kernels/attention/kv_gather_rows.c           attention/kv_gather_rows_bf16.o -DKV_FORMAT=0)
    gaudirt_aot_kernel(kernels/attention/kv_gather_rows.c           attention/kv_gather_rows_fp8.o -DKV_FORMAT=1)
    gaudirt_aot_kernel(kernels/attention/kv_gather_rows.c           attention/kv_gather_rows_mxfp4.o -DKV_FORMAT=2)
    gaudirt_aot_kernel(kernels/attention/kv_store_inplace_bf16.c    attention/kv_store_inplace_bf16.o -DKV_FORMAT=0)
    gaudirt_aot_kernel(kernels/attention/kv_store_inplace_bf16.c    attention/kv_store_inplace_fp8.o -DKV_FORMAT=1)
    gaudirt_aot_kernel(kernels/attention/kv_store_inplace_bf16.c    attention/kv_store_inplace_mxfp4.o -DKV_FORMAT=2)
    gaudirt_aot_kernel(kernels/attention/kv_gather_3d_bf16.c        attention/kv_gather_3d_bf16.o)
    gaudirt_aot_kernel(kernels/attention/kv_gather_paged_bf16.c     attention/kv_gather_paged_bf16.o -DKV_FORMAT=0)
    gaudirt_aot_kernel(kernels/attention/kv_gather_paged_bf16.c     attention/kv_gather_paged_fp8.o -DKV_FORMAT=1)
    gaudirt_aot_kernel(kernels/attention/kv_gather_paged_bf16.c     attention/kv_gather_paged_mxfp4.o -DKV_FORMAT=2)
    gaudirt_aot_kernel(kernels/attention/sram_pack_tile_bf16.c      attention/sram_pack_tile_bf16.o)
    gaudirt_aot_kernel(kernels/attention/sram_online_softmax_bf16.c attention/sram_online_softmax_bf16.o)
    gaudirt_aot_kernel(kernels/attention/sram_online_softmax_bf16.c attention/sram_online_softmax_softcap_bf16.o -DSOFTMAX_SOFTCAP)
    gaudirt_aot_kernel(kernels/attention/sram_online_softmax_bf16.c attention/sram_online_softmax_dyn_bf16.o -DDYN_KV_META)
    gaudirt_aot_kernel(kernels/attention/sram_online_softmax_bf16.c attention/sram_online_softmax_dyn_softcap_bf16.o -DDYN_KV_META -DSOFTMAX_SOFTCAP)
    gaudirt_aot_kernel(kernels/attention/sram_online_merge_f32.c    attention/sram_online_merge_f32.o)
    gaudirt_aot_kernel(kernels/attention/sram_online_finalize_bf16.c attention/sram_online_finalize_bf16.o)
    gaudirt_aot_kernel(kernels/sampling/argmax_parts_bf16.c         sampling/argmax_parts_bf16.o)
    gaudirt_aot_kernel(kernels/sampling/argmax_parts_f32.c          sampling/argmax_parts_f32.o)
    gaudirt_aot_kernel(kernels/sampling/argmax_finish_i32.c         sampling/argmax_finish_i32.o)
    gaudirt_aot_kernel(kernels/sampling/apply_vocab_bitmask.c       sampling/apply_vocab_bitmask_f32.o)
    gaudirt_aot_kernel(kernels/sampling/apply_vocab_bitmask.c       sampling/apply_vocab_bitmask_bf16.o -DBITMASK_BF16)
    gaudirt_aot_kernel(kernels/sampling/sample_vocab.c              sampling/sample_vocab_bf16.o -DSAMPLE_BF16)
    gaudirt_aot_kernel(kernels/sampling/sample_vocab.c              sampling/sample_vocab_f32.o)
    gaudirt_aot_kernel(kernels/sampling/renorm_probs.c              sampling/renorm_probs_f32.o)
    gaudirt_aot_kernel(kernels/sampling/renorm_probs.c              sampling/renorm_probs_bf16.o -DRENORM_BF16)
    gaudirt_aot_kernel(kernels/sampling/spec_tree_ops.c             sampling/build_verify_tree_i32.o -DTREE_OP=0)
    gaudirt_aot_kernel(kernels/sampling/spec_tree_ops.c             sampling/verify_tree_greedy_i32.o -DTREE_OP=1)
    gaudirt_aot_kernel(kernels/sampling/spec_tree_ops.c             sampling/verify_tree_sample_f32.o -DTREE_OP=2)
    gaudirt_aot_kernel(kernels/sampling/philox_gumbel_argmax.c      sampling/philox_gumbel_partial_bf16.o -DPG_MODE=0 -DBASE_BF16=1)
    gaudirt_aot_kernel(kernels/sampling/philox_gumbel_argmax.c      sampling/philox_gumbel_partial_f32.o  -DPG_MODE=0 -DBASE_BF16=0)
    gaudirt_aot_kernel(kernels/sampling/philox_gumbel_argmax.c      sampling/philox_gumbel_finish.o       -DPG_MODE=1)
    # L2 Curated Stage 2.5b MoE AOT Gaudi2 Kernels (all 0-LUT)
    gaudirt_aot_kernel(kernels/moe/moe_router_gemv_t1_bf16.c        moe/moe_router_gemv_t1_bf16.o)
    gaudirt_aot_kernel(kernels/moe/moe_router_topk.c                moe/moe_router_topk_f32.o)
    gaudirt_aot_kernel(kernels/moe/moe_router_topk.c                moe/moe_router_topk_bf16.o -DMOE_TOPK_BF16)
    gaudirt_aot_kernel(kernels/moe/moe_router_topk.c                moe/moe_router_topk_group_t1_f32.o -DMOE_TOPK_FUSE_GROUP_T1)
    gaudirt_aot_kernel(kernels/moe/moe_group_pairs_i32.c            moe/moe_group_pairs_i32.o)
    gaudirt_aot_kernel(kernels/moe/moe_stream_up_act.c              moe/moe_stream_up_act_bf16.o -DMOE_QUANT_MODE=0)
    gaudirt_aot_kernel(kernels/moe/moe_stream_up_act.c              moe/moe_stream_up_act_fp8.o -DMOE_QUANT_MODE=1)
    gaudirt_aot_kernel(kernels/moe/moe_stream_up_act.c              moe/moe_stream_up_act_mxfp4.o -DMOE_QUANT_MODE=2)
    gaudirt_aot_kernel(kernels/moe/moe_stream_up_mxfp4.c            moe/moe_stream_up_mxfp4.o)
    gaudirt_aot_kernel(kernels/moe/moe_vpu_act_quant_mxfp4.c        moe/moe_vpu_act_quant_mxfp4.o)
    gaudirt_aot_kernel(kernels/moe/moe_stream_down_acc.c            moe/moe_stream_down_acc_bf16.o -DMOE_QUANT_MODE=0)
    gaudirt_aot_kernel(kernels/moe/moe_stream_down_acc.c            moe/moe_stream_down_acc_fp8.o -DMOE_QUANT_MODE=1)
    gaudirt_aot_kernel(kernels/moe/moe_stream_down_acc.c            moe/moe_stream_down_acc_mxfp4.o -DMOE_QUANT_MODE=2)
    gaudirt_aot_kernel(kernels/moe/moe_group_acc.c                  moe/moe_group_acc_bf16.o)
    gaudirt_aot_kernel(kernels/moe/moe_group_acc.c                  moe/moe_group_acc_f32.o -DMOE_ACC_F32)
    gaudirt_aot_kernel(kernels/moe/moe_ep_dispatch_plan_i32.c       moe/moe_ep_dispatch_plan_i32.o)
    gaudirt_aot_kernel(kernels/moe/moe_ep_dispatch_pack_bf16.c      moe/moe_ep_dispatch_pack_bf16.o)
    gaudirt_aot_kernel(kernels/moe/moe_ep_combine_unpack_bf16.c     moe/moe_ep_combine_unpack_bf16.o)
    gaudirt_aot_kernel(kernels/moe/moe_hybrid_route_exp_i32.c       moe/moe_hybrid_route_exp_i32.o)
    gaudirt_aot_kernel(kernels/moe/moe_hybrid_pair_map_i32.c        moe/moe_hybrid_pair_map_i32.o)
    gaudirt_aot_kernel(kernels/moe/moe_hybrid_ovf_pack_i32.c        moe/moe_hybrid_ovf_pack_i32.o)
    gaudirt_aot_kernel(kernels/moe/moe_hybrid_vtile_count_i32.c     moe/moe_hybrid_vtile_count_i32.o)
    gaudirt_aot_kernel(kernels/moe/moe_hybrid_vtile_assign_i32.c    moe/moe_hybrid_vtile_assign_i32.o)
    gaudirt_aot_kernel(kernels/moe/moe_hybrid_vtile_scatter_i32.c   moe/moe_hybrid_vtile_scatter_i32.o)
    gaudirt_aot_kernel(kernels/moe/moe_hybrid_pair_map_i32.c        moe/moe_hybrid_pair_map_vtile_i32.o -DMOE_PAIR_MAP_VTILE)
    gaudirt_aot_kernel(kernels/moe/moe_hybrid_ovf_pack_i32.c        moe/moe_hybrid_ovf_pack_vtile_i32.o -DMOE_OVF_VTILE)
    gaudirt_aot_kernel(kernels/moe/moe_chunk_pred_prep.c            moe/moe_chunk_pred_prep.o)
    gaudirt_aot_kernel(kernels/moe/moe_mme_gather_bf16.c            moe/moe_mme_gather_bf16.o)
    gaudirt_aot_kernel(kernels/moe/moe_mme_gather_fp8.c             moe/moe_mme_gather_fp8.o)
    gaudirt_aot_kernel(kernels/moe/moe_mme_act_f32_to_bf16.c        moe/moe_mme_act_f32_to_bf16.o)
    gaudirt_aot_kernel(kernels/moe/moe_mme_act_f32_to_fp8.c         moe/moe_mme_act_f32_to_fp8.o)
    gaudirt_aot_kernel(kernels/moe/moe_mme_scatter_acc.c            moe/moe_mme_scatter_acc_f32.o -DMOE_SCATTER_MODE=0)
    gaudirt_aot_kernel(kernels/moe/moe_mme_scatter_acc.c            moe/moe_mme_scatter_final_bf16.o -DMOE_SCATTER_MODE=1)
    gaudirt_aot_kernel(kernels/moe/moe_mme_scatter_acc.c            moe/moe_mme_scatter_final_f32.o -DMOE_SCATTER_MODE=2)
    gaudirt_aot_kernel(kernels/moe/moe_mme_scatter_acc.c            moe/moe_mme_scatter_fp8_acc_f32.o -DMOE_SCATTER_MODE=0 -DMOE_SCATTER_FP8_SCALE)
    gaudirt_aot_kernel(kernels/moe/moe_mme_scatter_acc.c            moe/moe_mme_scatter_fp8_final_bf16.o -DMOE_SCATTER_MODE=1 -DMOE_SCATTER_FP8_SCALE)
    gaudirt_aot_kernel(kernels/moe/moe_mme_scatter_acc.c            moe/moe_mme_scatter_fp8_final_f32.o -DMOE_SCATTER_MODE=2 -DMOE_SCATTER_FP8_SCALE)
    gaudirt_aot_kernel(kernels/moe/moe_dequant_fp8_to_fp8.c         moe/moe_dequant_fp8_to_fp8.o)
    gaudirt_aot_kernel(kernels/moe/moe_mxfp4_scan_scales.c          moe/moe_mxfp4_scan_scales.o)
    gaudirt_aot_kernel(kernels/moe/moe_dequant_mxfp4_to_fp8.c       moe/moe_dequant_mxfp4_to_fp8.o)
    gaudirt_aot_kernel(kernels/moe/moe_cast_bf16_to_f32_ovf.c       moe/moe_cast_bf16_to_f32_ovf.o)
    gaudirt_aot_kernel(kernels/moe/moe_quant_bf16_to_fp8_ovf.c      moe/moe_quant_bf16_to_fp8_ovf.o)
    # L2 Curated Stage 2.5b Causal Conv1d AOT Gaudi2 Kernels (all 0-LUT)
    gaudirt_aot_kernel(kernels/conv1d/causal_conv1d_prefill.c       conv1d/causal_conv1d_prefill_wf32.o)
    gaudirt_aot_kernel(kernels/conv1d/causal_conv1d_prefill.c       conv1d/causal_conv1d_prefill_wbf16.o -DCONV_W_BF16)
    gaudirt_aot_kernel(kernels/conv1d/causal_conv1d_update.c        conv1d/causal_conv1d_update_wf32.o)
    gaudirt_aot_kernel(kernels/conv1d/causal_conv1d_update.c        conv1d/causal_conv1d_update_wbf16.o -DCONV_W_BF16)
    gaudirt_aot_kernel(kernels/conv1d/causal_conv1d_verify.c        conv1d/causal_conv1d_verify_wf32.o)
    gaudirt_aot_kernel(kernels/conv1d/causal_conv1d_verify.c        conv1d/causal_conv1d_verify_wbf16.o -DCONV_W_BF16)
    # L2 Curated Stage 2.5b DeltaRule Recurrence & Scalar WY Prefill AOT Gaudi2 Kernels (all 0-LUT)
    gaudirt_aot_kernel(kernels/linear_attn/tpc_delta_recurrent.c    linear_attn/delta_rule_scalar_f32.o -DDELTA_IS_PERKEY=0)
    gaudirt_aot_kernel(kernels/linear_attn/tpc_delta_recurrent.c    linear_attn/delta_rule_scalar_bf16.o -DDELTA_IS_PERKEY=0 -DDELTA_STATE_BF16)
    gaudirt_aot_kernel(kernels/linear_attn/tpc_delta_recurrent.c    linear_attn/delta_rule_perkey_f32.o -DDELTA_IS_PERKEY=1)
    gaudirt_aot_kernel(kernels/linear_attn/tpc_delta_recurrent.c    linear_attn/delta_rule_perkey_bf16.o -DDELTA_IS_PERKEY=1 -DDELTA_STATE_BF16)
    gaudirt_aot_kernel(kernels/linear_attn/tpc_delta_verify.c       linear_attn/delta_rule_verify_scalar_f32.o -DDELTA_IS_PERKEY=0)
    gaudirt_aot_kernel(kernels/linear_attn/tpc_delta_verify.c       linear_attn/delta_rule_verify_scalar_bf16.o -DDELTA_IS_PERKEY=0 -DDELTA_STATE_BF16)
    gaudirt_aot_kernel(kernels/linear_attn/tpc_delta_verify.c       linear_attn/delta_rule_verify_perkey_f32.o -DDELTA_IS_PERKEY=1)
    gaudirt_aot_kernel(kernels/linear_attn/tpc_delta_verify.c       linear_attn/delta_rule_verify_perkey_bf16.o -DDELTA_IS_PERKEY=1 -DDELTA_STATE_BF16)
    gaudirt_aot_kernel(kernels/linear_attn/tpc_state_pool_spec_commit.c linear_attn/state_pool_spec_commit.o)
    gaudirt_aot_kernel(kernels/linear_attn/delta_wy_prep.c          linear_attn/delta_wy_prep.o)
    gaudirt_aot_kernel(kernels/linear_attn/delta_wy_solve64.c       linear_attn/delta_wy_solve64.o)
    gaudirt_aot_kernel(kernels/linear_attn/delta_wy_scan.c          linear_attn/delta_wy_scan_f32.o)
    gaudirt_aot_kernel(kernels/linear_attn/delta_wy_scan.c          linear_attn/delta_wy_scan_bf16.o -DDELTA_STATE_BF16)
    gaudirt_aot_kernel(kernels/linear_attn/delta_wy_state_io.c      linear_attn/delta_wy_state_io_f32.o)
    gaudirt_aot_kernel(kernels/linear_attn/delta_wy_state_io.c      linear_attn/delta_wy_state_io_bf16.o -DDELTA_STATE_BF16)
    gaudirt_aot_kernel(kernels/linear_attn/delta_wy_mme_pre.c       linear_attn/delta_wy_mme_pre.o)
    gaudirt_aot_kernel(kernels/linear_attn/delta_wy_mme_post.c      linear_attn/delta_wy_mme_post.o)

    add_custom_target(gaudirt_aot_kernels ALL DEPENDS ${AOT_OBJS})
    add_dependencies(gaudirt_ops gaudirt_aot_kernels)

    add_test(NAME test_02_tpc_kernel
      COMMAND test_02_tpc_kernel "${VEC_ADD_OBJ}" "${VEC_SCALE_OBJ}" ${GAUDIRT_TEST_MODULE_ID}
    )
    add_test(NAME test_03_mme_sram_fused
      COMMAND test_03_mme_sram_fused "${BF16_EPILOGUE_OBJ}" ${GAUDIRT_TEST_MODULE_ID}
    )
    add_test(NAME test_04_eager_capture_patch
      COMMAND test_04_eager_capture_patch "${VEC_ADD_OBJ}" "${BF16_EPILOGUE_OBJ}" ${GAUDIRT_TEST_MODULE_ID}
    )
    add_test(NAME test_05_stage2_mme_edma
      COMMAND test_05_stage2_mme_edma "${BF16_EPILOGUE_OBJ}" ${GAUDIRT_TEST_MODULE_ID}
    )
    add_test(NAME test_06_stage2_5a_ops_transformer
      COMMAND test_06_stage2_5a_ops_transformer ${GAUDIRT_TEST_MODULE_ID}
    )
    add_test(NAME test_07_stage2_5b_moe
      COMMAND test_07_stage2_5b_moe ${GAUDIRT_TEST_MODULE_ID}
    )
    add_test(NAME test_08_stage2_5b_linear_ssm
      COMMAND test_08_stage2_5b_linear_ssm ${GAUDIRT_TEST_MODULE_ID}
    )
    add_test(NAME test_11_static_pred_corerange
      COMMAND test_11_static_pred_corerange "${VEC_ADD_OBJ}" "${VEC_SCALE_OBJ}" ${GAUDIRT_TEST_MODULE_ID}
    )
    add_test(NAME test_12_profiler_json
      COMMAND test_12_profiler_json ${GAUDIRT_TEST_MODULE_ID}
    )
  endif()
endif()
