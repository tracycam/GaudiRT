cmake_minimum_required(VERSION 3.20)
project(GaudiRT VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_compile_options(-O3 -Wall -Wextra -pthread)

set(HABANA_INC_DIR "/usr/include/habanalabs" CACHE PATH "Habana SDK include directory")
set(HABANA_LIB_DIR "/usr/lib/habanalabs" CACHE PATH "Habana SDK library directory")

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${HABANA_INC_DIR}
)
link_directories(${HABANA_LIB_DIR})
add_link_options(-Wl,-rpath,${HABANA_LIB_DIR})

add_library(gaudirt STATIC
    src/block_caching_allocator.cpp
    src/dma_transfer.cpp
    src/device_runtime.cpp
    src/pinned_host_pool.cpp
    src/recipe_cache.cpp
    src/sha256.cpp
    src/bridge/graph_builder.cpp
    src/bridge/part_ops.cpp
    src/bridge/parts/sparse_attention.cpp
    src/bridge/parts/window_keys.cpp
    src/bridge/parts/experts.cpp
    src/bridge/parts/index_select.cpp
    src/bridge/parts/dense.cpp
    src/bridge/parts/compressor.cpp
    src/bridge/parts/key_source.cpp
)
target_link_libraries(gaudirt PUBLIC Synapse pthread ${CMAKE_DL_LIBS})
# The parameter-layout checks in graph_builder.cpp hold for the real SDK headers;
# the torch-free unit tests compile that file against tests/mock_synapse instead.
target_compile_definitions(gaudirt PRIVATE GAUDIRT_REAL_SYNAPSE)

option(GAUDIRT_BUILD_KERNELS "Build bundled Gaudi2 TPC kernel library" ON)
if(GAUDIRT_BUILD_KERNELS)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    find_program(TPC_CLANG_EXECUTABLE NAMES tpc-clang HINTS /opt/habanalabs/bin REQUIRED)
    set(GAUDIRT_KERNEL_BUNDLE "${CMAKE_BINARY_DIR}/libgaudi_kernels_bundle.so")
    add_custom_target(gaudi_kernels_bundle ALL
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/kernels/tools/build_generic_dense_bundle.py
            --output-dir ${CMAKE_BINARY_DIR}/kernels_obj
            --output ${GAUDIRT_KERNEL_BUNDLE}
            --tpc-clang ${TPC_CLANG_EXECUTABLE}
            --glue-include ${HABANA_INC_DIR}
        COMMENT "Building bundled Gaudi2 TPC kernels (incremental)"
        VERBATIM
    )
    target_compile_definitions(gaudirt PUBLIC
        GAUDIRT_DEFAULT_KERNEL_BUNDLE_PATH="${GAUDIRT_KERNEL_BUNDLE}"
    )
endif()

option(GAUDIRT_BUILD_TORCH "Build the generic PrivateUse1 extension" OFF)
if(GAUDIRT_BUILD_TORCH)
    find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(Torch REQUIRED)
    find_library(TORCH_PYTHON_LIBRARY torch_python PATHS "${TORCH_INSTALL_PREFIX}/lib" REQUIRED NO_DEFAULT_PATH)
    add_library(_gaudirt_C MODULE
        src/bridge/generic_private_use1.cpp
        src/bridge/context.cpp
        src/bridge/context_allocator.cpp
        src/bridge/layout_copy.cpp
        src/bridge/paged_metadata.cpp
        src/bridge/attention_plan.cpp
        src/bridge/paged_attention.cpp
        src/bridge/paged_attention_tiles.cpp
        src/bridge/paged_kv_pool.cpp
        src/bridge/paged_slot_allocator.cpp
        src/bridge/eager_copy.cpp
        src/bridge/eager_ops.cpp
        src/bridge/eager_index.cpp
        src/bridge/eager_scheduler.cpp
        src/bridge/argmax_vocab.cpp
        src/bridge/sampler_vocab.cpp
        src/bridge/bucket_program.cpp
        src/bridge/fx_op_lowering.cpp
        src/bridge/segmented_runner.cpp
        src/bridge/communicator.cpp
        src/bridge/collective_gather.cpp
        src/bridge/process_group.cpp
        src/bridge/tensor_spec.cpp
        src/bridge/fx_node.cpp
        src/bridge/fx_geometry.cpp
        src/bridge/graph_builder.cpp
        src/bridge/cold_recipe.cpp
        src/bridge/moe_ops.cpp
        src/bridge/gdn_ops.cpp
        src/bridge/sdpa_ops.cpp
        src/bridge/conv_ops.cpp
        src/bridge/dsv4_ops.cpp
    )
    target_compile_definitions(_gaudirt_C PRIVATE TORCH_EXTENSION_NAME=_gaudirt_C GAUDIRT_TORCH_ERRORS)
    target_compile_options(_gaudirt_C PRIVATE ${TORCH_CXX_FLAGS})
    target_link_libraries(_gaudirt_C PRIVATE gaudirt hcl ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARY} Python3::Module)
    set_target_properties(_gaudirt_C PROPERTIES PREFIX "")

    # Test-only module: the multi-rank collective test submits the production
    # all_gather() between two graph launches from Python, on addresses and a
    # stream it obtains from tensors. It is built from the same source file the
    # runner uses and forms its own HCCL group, so it neither needs nor adds
    # anything to the extension's public surface.
    add_library(_gaudirt_collective_test MODULE
        tests/collective_step_module.cpp
        src/bridge/collective_gather.cpp
    )
    target_include_directories(_gaudirt_collective_test PRIVATE ${TORCH_INCLUDE_DIRS})
    target_link_libraries(_gaudirt_collective_test PRIVATE hcl Synapse Python3::Module)
    set_target_properties(_gaudirt_collective_test PROPERTIES PREFIX "")

    add_executable(block_fp8_hybrid_lowering_unit_test
        src/bridge/bucket_program.cpp
        src/bridge/fx_op_lowering.cpp
        src/bridge/parts/experts.cpp
        src/bridge/parts/key_source.cpp
        src/bridge/parts/index_select.cpp
        src/bridge/parts/window_keys.cpp
        src/bridge/parts/sparse_attention.cpp
        src/bridge/parts/compressor.cpp
        src/bridge/parts/dense.cpp
        src/bridge/part_ops.cpp
        src/bridge/fx_geometry.cpp
        src/bridge/fx_node.cpp
        src/bridge/tensor_spec.cpp
        src/bridge/graph_builder.cpp
        src/block_caching_allocator.cpp
        src/sha256.cpp
        tests/block_fp8_hybrid_lowering_unit_test.cpp
    )
    target_include_directories(block_fp8_hybrid_lowering_unit_test BEFORE PRIVATE tests/mock_synapse src/bridge)
    target_compile_options(block_fp8_hybrid_lowering_unit_test PRIVATE ${TORCH_CXX_FLAGS} -UNDEBUG)
    target_link_libraries(block_fp8_hybrid_lowering_unit_test PRIVATE ${TORCH_LIBRARIES})

    add_executable(multitile_paged_attention_unit_test
        tests/multitile_paged_attention_unit_test.cpp
        src/bridge/attention_plan.cpp
        src/bridge/paged_attention.cpp
        src/bridge/paged_attention_tiles.cpp
        src/bridge/paged_metadata.cpp
        src/bridge/paged_kv_pool.cpp
        src/bridge/context.cpp
        src/bridge/layout_copy.cpp
        src/dma_transfer.cpp
        src/bridge/graph_builder.cpp
        src/block_caching_allocator.cpp
        src/device_runtime.cpp
        src/pinned_host_pool.cpp
        src/recipe_cache.cpp
        src/sha256.cpp
    )
    target_include_directories(multitile_paged_attention_unit_test BEFORE PRIVATE tests/mock_synapse src/bridge)
    target_compile_options(multitile_paged_attention_unit_test PRIVATE ${TORCH_CXX_FLAGS} -UNDEBUG)
    target_link_libraries(multitile_paged_attention_unit_test PRIVATE ${TORCH_LIBRARIES} pthread)
endif()

add_executable(gaudirt_runtime_unit_tests tests/runtime_unit_tests.cpp)
target_compile_options(gaudirt_runtime_unit_tests PRIVATE -UNDEBUG)
target_link_libraries(gaudirt_runtime_unit_tests PRIVATE gaudirt)

add_executable(graph_content_key_unit_test
    src/bridge/graph_builder.cpp
    src/recipe_cache.cpp
    src/sha256.cpp
    tests/graph_content_key_unit_test.cpp
)
target_include_directories(graph_content_key_unit_test BEFORE PRIVATE tests/mock_synapse src/bridge)
# -O2 so the cost measurement reflects a production build of the builder.
target_compile_options(graph_content_key_unit_test PRIVATE -UNDEBUG -O2)
target_link_libraries(graph_content_key_unit_test PRIVATE ${CMAKE_DL_LIBS})

add_executable(part_harness_unit_test tests/part_harness_unit_test.cpp)
target_link_libraries(part_harness_unit_test PRIVATE gaudirt)

add_executable(block_allocator_fences_unit_test
    src/block_caching_allocator.cpp tests/block_allocator_fences_unit_test.cpp)
target_include_directories(block_allocator_fences_unit_test BEFORE PRIVATE tests/mock_synapse)
target_compile_options(block_allocator_fences_unit_test PRIVATE -UNDEBUG)

add_executable(host_policy_inherit_test tests/host_policy_inherit_test.cpp)
target_include_directories(host_policy_inherit_test PRIVATE include)

add_executable(recipe_cache_fingerprint_test tests/recipe_cache_fingerprint_test.cpp)
target_link_libraries(recipe_cache_fingerprint_test PRIVATE gaudirt)

add_executable(dynamic_pool_descriptor_device_test tests/dynamic_pool_descriptor_device_test.cpp)
target_link_libraries(dynamic_pool_descriptor_device_test PRIVATE gaudirt)

add_executable(fixed_kv_descriptor_device_test tests/fixed_kv_descriptor_device_test.cpp)
target_link_libraries(fixed_kv_descriptor_device_test PRIVATE gaudirt)

add_executable(fixed_tile_paged_attention_device_test tests/fixed_tile_paged_attention_device_test.cpp)
target_link_libraries(fixed_tile_paged_attention_device_test PRIVATE gaudirt)

add_executable(fused_paged_decode_device_test tests/fused_paged_decode_device_test.cpp)
target_link_libraries(fused_paged_decode_device_test PRIVATE gaudirt)

add_executable(attention_tile_indices_device_test tests/attention_tile_indices_device_test.cpp)
target_link_libraries(attention_tile_indices_device_test PRIVATE gaudirt)

add_executable(direct_softmax_device_test tests/direct_softmax_device_test.cpp)
target_link_libraries(direct_softmax_device_test PRIVATE gaudirt)
add_executable(moe_router_sentinel_device_test tests/moe_router_sentinel_device_test.cpp)
target_link_libraries(moe_router_sentinel_device_test PRIVATE gaudirt)
add_executable(sparse_attention_device_test tests/sparse_attention_device_test.cpp)
target_link_libraries(sparse_attention_device_test PRIVATE gaudirt)
add_executable(window_keys_device_test tests/window_keys_device_test.cpp)
target_link_libraries(window_keys_device_test PRIVATE gaudirt)
add_executable(token_wide_dense_device_test tests/token_wide_dense_device_test.cpp)
target_link_libraries(token_wide_dense_device_test PRIVATE gaudirt)
add_executable(copy_ordering_device_test tests/copy_ordering_device_test.cpp)
target_link_libraries(copy_ordering_device_test PRIVATE gaudirt)
add_executable(gather_rows_device_test tests/gather_rows_device_test.cpp)
target_link_libraries(gather_rows_device_test PRIVATE gaudirt)
add_executable(step_gather_pair_device_test tests/step_gather_pair_device_test.cpp)
target_link_libraries(step_gather_pair_device_test PRIVATE gaudirt)
add_executable(expert_scale_device_test tests/expert_scale_device_test.cpp src/bridge/parts/experts.cpp)
target_link_libraries(expert_scale_device_test PRIVATE gaudirt)

add_executable(indexer_topk_device_test tests/indexer_topk_device_test.cpp)
target_link_libraries(indexer_topk_device_test PRIVATE gaudirt)
add_executable(indexer_score_device_test tests/indexer_score_device_test.cpp)
target_link_libraries(indexer_score_device_test PRIVATE gaudirt)

add_executable(act_qdq_device_test tests/act_qdq_device_test.cpp)
target_link_libraries(act_qdq_device_test PRIVATE gaudirt)

add_executable(act_qdq_fp4_device_test tests/act_qdq_fp4_device_test.cpp)
target_link_libraries(act_qdq_fp4_device_test PRIVATE gaudirt)

add_executable(act_fp8_fold_device_test tests/act_fp8_fold_device_test.cpp)
target_link_libraries(act_fp8_fold_device_test PRIVATE gaudirt)

add_executable(folded_linear_device_test tests/folded_linear_device_test.cpp)
target_link_libraries(folded_linear_device_test PRIVATE gaudirt)
add_executable(on_chip_arena_device_test tests/on_chip_arena_device_test.cpp)
target_link_libraries(on_chip_arena_device_test PRIVATE gaudirt)
add_executable(compressor_device_test tests/compressor_device_test.cpp)
target_link_libraries(compressor_device_test PRIVATE gaudirt)
add_executable(swiglu_tail_device_test tests/swiglu_tail_device_test.cpp)
target_link_libraries(swiglu_tail_device_test PRIVATE gaudirt)

add_executable(block_fp8_device_test tests/block_fp8_device_test.cpp)
target_link_libraries(block_fp8_device_test PRIVATE gaudirt)

add_executable(compensated_qkv_reduce_device_test tests/compensated_qkv_reduce_device_test.cpp)
target_link_libraries(compensated_qkv_reduce_device_test PRIVATE gaudirt)

add_executable(stream_event_reuse_device_test tests/stream_event_reuse_device_test.cpp)
target_link_libraries(stream_event_reuse_device_test PRIVATE gaudirt)

add_executable(allocator_event_reuse_device_test tests/allocator_event_reuse_device_test.cpp)
target_link_libraries(allocator_event_reuse_device_test PRIVATE gaudirt)

add_executable(pinned_host_dma_device_test tests/pinned_host_dma_device_test.cpp)
target_link_libraries(pinned_host_dma_device_test PRIVATE gaudirt)

add_executable(pinned_host_fence_coalescing_device_test tests/pinned_host_fence_coalescing_device_test.cpp)
target_link_libraries(pinned_host_fence_coalescing_device_test PRIVATE gaudirt ${CMAKE_DL_LIBS})

add_executable(block_allocator_device_test tests/block_allocator_device_test.cpp)
target_link_libraries(block_allocator_device_test PRIVATE gaudirt)

add_library(gaudirt_synapse_call_counter SHARED tests/synapse_node_count_interposer.cpp)
target_link_libraries(gaudirt_synapse_call_counter PRIVATE ${CMAKE_DL_LIBS})
