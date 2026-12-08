cmake_minimum_required(VERSION 3.20)
project(GaudiRT VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Strictly bare-metal: ONLY libhl-thunk.so + libscal.so.
# ZERO libSynapse.so, ZERO libSynapseMme.so, ZERO libhcl.so, ZERO libTPCFuser.so, ZERO libtorch.
option(GAUDIRT_BUILD_DEVICE "Build Gaudi2 device runtime and silicon tests (requires hl-thunk/scal)" ON)

enable_testing()

# Guard 1 (host-only): Public include/gaudirt/ headers must NEVER leak vendor/HW/Synapse headers.
add_test(
  NAME test_00_clean_public_headers
  COMMAND sh -c "! grep -rnE 'scal\\.h|hlthunk|gaudi2_|tpc_regs|synapse|hccl|torch' ${CMAKE_CURRENT_SOURCE_DIR}/include/gaudirt/"
)

# Guard 2 (host-only): Numerical verifier + HazardEngine + MME descriptor unit tests (zero SDK required).
add_executable(test_00_host_unit tests/test_00_host_unit.cpp src/mme_desc.cpp)
target_include_directories(test_00_host_unit PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/tests
)
target_compile_options(test_00_host_unit PRIVATE -Wall -Wextra)
add_test(NAME test_00_host_unit COMMAND test_00_host_unit)

if(GAUDIRT_BUILD_DEVICE)
  find_package(Threads REQUIRED)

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

  add_library(gaudirt SHARED
    src/device.cpp
    src/stream.cpp
    src/tpc_elf.cpp
    src/mme_desc.cpp
    src/graph.cpp
  )

  # Public include surface is 100% pure C++20 (zero scal/hlthunk/HW header leakage).
  target_include_directories(gaudirt
    PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
    SYSTEM PRIVATE
      ${HLTHUNK_INCLUDE_DIR}
      /usr/include/drm
      /usr/include/libdrm
  )

  target_link_libraries(gaudirt
    PRIVATE
      ${HLTHUNK_LIB}
      ${SCAL_LIB}
      Threads::Threads
  )

  target_compile_options(gaudirt PRIVATE -Wall -Wextra)

  # Guard 3: libgaudirt.so must NEVER link Synapse, HCL, TPCFuser, or Torch.
  add_test(
    NAME test_00_ldd_zero_synapse
    COMMAND sh -c "out=\$(ldd $<TARGET_FILE:gaudirt>); echo \"\$out\"; ! echo \"\$out\" | grep -iE 'libSynapse|libhcl|libTPCFuser|libComplexGuid|libtorch'"
  )

  set(GAUDIRT_TEST_MODULE_ID "2" CACHE STRING "Gaudi2 module_id used by CTest hardware tests")

  add_executable(test_01_device_pdma tests/test_01_device_pdma.cpp)
  target_link_libraries(test_01_device_pdma PRIVATE gaudirt)
  target_compile_options(test_01_device_pdma PRIVATE -Wall -Wextra)
  add_test(NAME test_01_device_pdma COMMAND test_01_device_pdma ${GAUDIRT_TEST_MODULE_ID})

  # Compile bare-metal TPC-C test kernels with tpc-clang when available
  find_program(TPC_CLANG_BIN NAMES tpc-clang PATHS /opt/habanalabs/bin)

  function(gaudirt_add_tpc_kernel target_var src_rel out_name)
    set(src_abs "${CMAKE_CURRENT_SOURCE_DIR}/${src_rel}")
    set(obj_abs "${CMAKE_CURRENT_BINARY_DIR}/${out_name}")
    add_custom_command(
      OUTPUT "${obj_abs}"
      COMMAND ${TPC_CLANG_BIN} -O2 -ffp-contract=off -mcpu=gaudi2 -c "${src_abs}" -o "${obj_abs}"
      DEPENDS "${src_abs}"
      COMMENT "Compiling Gaudi2 TPC-C kernel ${src_rel}"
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

  if(TPC_CLANG_BIN)
    gaudirt_add_tpc_kernel(VEC_ADD_OBJ tests/kernels/vec_add_f32.c vec_add_f32.o)
    gaudirt_add_tpc_kernel(VEC_SCALE_OBJ tests/kernels/vec_scale_f32.c vec_scale_f32.o)
    gaudirt_add_tpc_kernel(BF16_EPILOGUE_OBJ tests/kernels/bf16_scale_bias.c bf16_scale_bias.o)
    add_custom_target(gaudirt_test_kernels ALL
      DEPENDS "${VEC_ADD_OBJ}" "${VEC_SCALE_OBJ}" "${BF16_EPILOGUE_OBJ}"
    )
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
  endif()
endif()
