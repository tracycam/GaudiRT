// Validate access axes and the Synapse layout entry point for generic kernels.
#include <tpc_kernel_lib_interface.h>

#include <dlfcn.h>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace tpc_lib_api;

static Tensor tensor(TensorDataType type, std::initializer_list<uint64_t> sizes) {
  Tensor result{};
  result.geometry.dataType = type;
  result.geometry.dims = sizes.size();
  unsigned dim = 0;
  for (const auto size : sizes) {
    result.geometry.minSizes[dim] = result.geometry.maxSizes[dim] = size;
    ++dim;
  }
  return result;
}

static void check_patterns(const std::vector<Tensor>& tensors,
                           const std::vector<TensorAccessPattern>& patterns,
                           const HabanaKernelInstantiation& instance) {
  for (unsigned i = 0; i < tensors.size(); ++i) {
    const auto& access = patterns[i];
    if (access.allRequired) continue;
    bool used[MAX_TENSOR_DIM]{};
    for (unsigned dim = 0; dim < tensors[i].geometry.dims; ++dim) {
      const auto& map = access.mapping[dim];
      const unsigned axis = map.indexSpaceDim;
      if (axis >= instance.indexSpaceRank || used[axis])
        throw std::runtime_error("tensor dimensions share an index-space axis");
      used[axis] = true;
      if (map.a == 0 && (instance.indexSpaceGeometry[axis] != 1 || map.start_b != 0 ||
                         map.end_b != tensors[i].geometry.maxSizes[dim] - 1))
        throw std::runtime_error("full-width tensor dimension has an invalid access range");
    }
  }
}

static void check_kernel(pfnInstantiateTpcKernel instantiate, pfnGetSupportedDataLayout layouts,
                         const char* guid, std::vector<Tensor> inputs, std::vector<Tensor> outputs,
                         void* scalar, bool sparse_pool_reuse = false, uint32_t scalar_size = 4) {
  HabanaKernelParams params{};
  std::strcpy(params.guid.name, guid);
  params.inputTensorNr = inputs.size();
  params.outputTensorNr = outputs.size();
  params.inputTensors = inputs.data();
  params.outputTensors = outputs.data();
  if (scalar) {
    params.nodeParams.nodeParams = scalar;
    params.nodeParams.nodeParamsSize = scalar_size;
  }

  uint32_t count = 0;
  if (layouts(&params, nullptr, &count) != GLUE_SUCCESS || count != 1)
    throw std::runtime_error(std::string(guid) + ": layout count failed");
  std::vector<TensorDataLayout> in_layouts(inputs.size()), out_layouts(outputs.size());
  NodeDataLayouts supported{};
  supported.inputs = in_layouts.data();
  supported.outputs = out_layouts.data();
  supported.inputTensorNr = inputs.size();
  supported.outputTensorNr = outputs.size();
  if (layouts(&params, &supported, &count) != GLUE_SUCCESS || count != 1)
    throw std::runtime_error(std::string(guid) + ": layout query failed");
  for (const auto& layout : in_layouts)
    for (char axis : layout.layout)
      if (axis != 'x') throw std::runtime_error("unexpected input layout");
  for (const auto& layout : out_layouts)
    for (char axis : layout.layout)
      if (axis != 'x') throw std::runtime_error("unexpected output layout");

  std::vector<TensorAccessPattern> in_patterns(inputs.size()), out_patterns(outputs.size());
  HabanaKernelInstantiation instance{};
  instance.inputTensorAccessPattern = in_patterns.data();
  instance.outputTensorAccessPattern = out_patterns.data();
  if (instantiate(&params, &instance) != GLUE_INSUFFICIENT_ELF_BUFFER || !instance.kernel.elfSize)
    throw std::runtime_error(std::string(guid) + ": instantiation failed");
  check_patterns(inputs, in_patterns, instance);
  check_patterns(outputs, out_patterns, instance);
  if (sparse_pool_reuse) {
    if (instance.kernel.paramsNr != 0)
      throw std::runtime_error("sparse KV store has unexpected scalar parameters");
    const auto& access = out_patterns.at(0);
    if (out_patterns.size() != 1 || !access.sparseAccess || !access.inputReusabilityBinding ||
        access.inputsReusability != (1u << 4))
      throw std::runtime_error("sparse KV output does not require reuse of its pool input");
    params.inputTensorNr = 4;
    if (instantiate(&params, &instance) != GLUE_INCOMPATIBLE_INPUT_COUNT)
      throw std::runtime_error("sparse KV store accepted the wrong tensor ABI");
    params.inputTensorNr = 5;
    params.outputTensorNr = 2;
    if (instantiate(&params, &instance) != GLUE_INCOMPATIBLE_OUTPUT_COUNT)
      throw std::runtime_error("sparse KV store accepted the wrong output ABI");
    params.outputTensorNr = 1;
    inputs[3] = tensor(DATA_I32, {1});
    if (instantiate(&params, &instance) != GLUE_INCOMPATIBLE_INPUT_SIZE)
      throw std::runtime_error("sparse KV store accepted incomplete metadata");
  }
}

int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::invalid_argument("expected provider shared library path");
    void* library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!library) throw std::runtime_error(dlerror());
    const auto instantiate = reinterpret_cast<pfnInstantiateTpcKernel>(dlsym(library, "InstantiateTpcKernel"));
    const auto layouts = reinterpret_cast<pfnGetSupportedDataLayout>(dlsym(library, "GetSupportedDataLayouts"));
    using GetShapeInfFn = GlueCodeReturn (*)(DeviceId, const ShapeInferenceParams*, ShapeInferenceOutput*);
    const auto infer_shape = reinterpret_cast<GetShapeInfFn>(dlsym(library, "GetShapeInference"));
    if (!instantiate || !layouts || !infer_shape) throw std::runtime_error("required provider entry point missing");

    // Distinct token rows must not share a 256-byte output cache line.
    for (unsigned k : {128u, 256u, 384u, 512u}) {
      std::vector<Tensor> in{tensor(DATA_BF16,{k,2})};
      std::vector<Tensor> out{tensor(DATA_F8_143,{k,2}),tensor(DATA_F32,{64,2})};
      std::vector<TensorAccessPattern> ip(1),op(2); HabanaKernelParams p{};
      std::strcpy(p.guid.name,"gk_act_quant_fp8_fold_v1");p.inputTensorNr=1;p.outputTensorNr=2;p.inputTensors=in.data();p.outputTensors=out.data();
      HabanaKernelInstantiation inst{};inst.inputTensorAccessPattern=ip.data();inst.outputTensorAccessPattern=op.data();
      auto rc=instantiate(&p,&inst);
      if (rc!=(k%256?GLUE_INCOMPATIBLE_INPUT_SIZE:GLUE_INSUFFICIENT_ELF_BUFFER))
        throw std::runtime_error("fold K alignment contract failed");
    }
    for (unsigned n : {64u, 128u, 129u, 256u}) {
      std::vector<Tensor> in{tensor(DATA_F32,{n,2}),tensor(DATA_F32,{64,2}),tensor(DATA_F32,{n})};
      std::vector<Tensor> out{tensor(DATA_BF16,{n,2})};
      std::vector<TensorAccessPattern> ip(3),op(1); HabanaKernelParams p{};
      std::strcpy(p.guid.name,"gk_scale_rows_cols_bf16_v1");p.inputTensorNr=3;p.outputTensorNr=1;p.inputTensors=in.data();p.outputTensors=out.data();
      HabanaKernelInstantiation inst{};inst.inputTensorAccessPattern=ip.data();inst.outputTensorAccessPattern=op.data();
      auto rc=instantiate(&p,&inst);
      if (rc!=(n%128?GLUE_INCOMPATIBLE_INPUT_SIZE:GLUE_INSUFFICIENT_ELF_BUFFER))
        throw std::runtime_error("epilogue N alignment contract failed");
    }

    const auto row = tensor(DATA_BF16, {64, 4});
    const auto gamma = tensor(DATA_BF16, {64});
    float epsilon = 1e-6f;
    check_kernel(instantiate, layouts, "gk_rms_norm_bf16_v1", {row, gamma}, {row}, &epsilon);
    check_kernel(instantiate, layouts, "gk_fused_add_rms_norm_bf16_v1",
                 {row, row, gamma}, {row, row}, &epsilon);

    const auto scores = tensor(DATA_F32, {128, 4, 4});
    const auto probabilities = tensor(DATA_BF16, {128, 4, 4});
    const auto stats = tensor(DATA_F32, {64, 4});
    const auto data = tensor(DATA_F32, {64, 4, 4});
    const auto data_bf16 = tensor(DATA_BF16, {64, 4, 4});
    float scale = 0.125f;
    check_kernel(instantiate, layouts, "gk_attn_tile_softmax_bf16_v1",
                 {scores, tensor(DATA_I32, {4}), tensor(DATA_I32, {3})},
                 {probabilities, stats, stats}, &scale);
    check_kernel(instantiate, layouts, "gk_attn_tile_softmax_bf16_v1",
                 {tensor(DATA_F32, {512, 256, 56}), tensor(DATA_I32, {256}), tensor(DATA_I32, {3})},
                 {tensor(DATA_BF16, {512, 256, 56}), tensor(DATA_F32, {256, 56}), tensor(DATA_F32, {256, 56})},
                 &scale);
    check_kernel(instantiate, layouts, "gk_attn_online_merge_f32_v1",
                 {stats, stats, data, stats, stats, data}, {stats, stats, data}, nullptr);
    check_kernel(instantiate, layouts, "gk_attn_online_finalize_bf16_v1",
                 {stats, data}, {data_bf16}, nullptr);
    check_kernel(instantiate, layouts, "gk_attn_direct_softmax_bf16_v1",
                 {scores, tensor(DATA_I32, {4}), tensor(DATA_I32, {3})}, {probabilities}, &scale);

    const auto scores4d = tensor(DATA_F32, {512, 512, 8, 8});
    const auto probs4d = tensor(DATA_BF16, {512, 512, 8, 8});
    const auto stats4d = tensor(DATA_F32, {512, 8, 8});
    const auto data4d = tensor(DATA_F32, {128, 512, 8, 8});
    const auto data4d_bf16 = tensor(DATA_BF16, {128, 512, 8, 8});
    check_kernel(instantiate, layouts, "gk_attn_tile_softmax_bf16_v1",
                 {scores4d, tensor(DATA_I32, {512}), tensor(DATA_I32, {3})},
                 {probs4d, stats4d, stats4d}, &scale);
    check_kernel(instantiate, layouts, "gk_attn_direct_softmax_bf16_v1",
                 {scores4d, tensor(DATA_I32, {512}), tensor(DATA_I32, {3})},
                 {probs4d}, &scale);
    int32_t prev_unscaled = 1;
    check_kernel(instantiate, layouts, "gk_attn_online_merge_f32_v1",
                 {stats4d, stats4d, data4d, stats4d, stats4d, data4d},
                 {stats4d, stats4d, data4d}, nullptr);
    check_kernel(instantiate, layouts, "gk_attn_online_merge_f32_v1",
                 {stats4d, stats4d, data4d, stats4d, stats4d, data4d},
                 {stats4d, stats4d, data4d}, &prev_unscaled);
    check_kernel(instantiate, layouts, "gk_attn_online_finalize_bf16_v1",
                 {stats4d, data4d}, {data4d_bf16}, nullptr);
    const auto source_kv = tensor(DATA_BF16, {1024, 4});
    const auto head_major_pool = tensor(DATA_BF16, {128, 2 * 131072 * 8});
    check_kernel(instantiate, layouts, "gk_kv_store_head_major_bf16_v1",
                 {source_kv, source_kv, tensor(DATA_I32, {4}), tensor(DATA_I32, {3}), head_major_pool},
                 {head_major_pool}, nullptr, true);
    const auto source_kv64 = tensor(DATA_BF16, {128, 4});
    const auto head_major_pool64 = tensor(DATA_BF16, {64, 2 * 131072 * 2});
    check_kernel(instantiate, layouts, "gk_kv_store_head_major_bf16_v1",
                 {source_kv64, source_kv64, tensor(DATA_I32, {4}), tensor(DATA_I32, {3}), head_major_pool64},
                 {head_major_pool64}, nullptr, true);
    for (const auto [keys, heads] : {std::pair{1024u, 56u}, std::pair{8192u, 4u},
                                      std::pair{8192u, 32u}, std::pair{8192u, 256u}}) {
      const auto decode_scores = tensor(DATA_F32, {keys, 1, heads});
      const auto decode_stats = tensor(DATA_F32, {64, heads});
      const auto decode_probs = tensor(DATA_BF16, {keys, 1, heads});
      check_kernel(instantiate, layouts, "gk_attn_decode_exp_f32_v1",
                   {decode_scores, tensor(DATA_I32, {1}), tensor(DATA_I32, {3})},
                   {decode_scores, decode_stats}, &scale);
      check_kernel(instantiate, layouts, "gk_attn_decode_normalize_bf16_v1",
                   {decode_scores, decode_stats}, {decode_probs}, nullptr);
    }
    {
      std::vector<Tensor> inputs{tensor(DATA_F32, {8320, 1, 4}), tensor(DATA_I32, {1}),
                                 tensor(DATA_I32, {3})};
      std::vector<Tensor> outputs{tensor(DATA_F32, {8320, 1, 4}), tensor(DATA_F32, {64, 4})};
      HabanaKernelParams params{};
      std::strcpy(params.guid.name, "gk_attn_decode_exp_f32_v1");
      params.inputTensorNr = inputs.size();
      params.outputTensorNr = outputs.size();
      params.inputTensors = inputs.data();
      params.outputTensors = outputs.data();
      params.nodeParams.nodeParams = &scale;
      params.nodeParams.nodeParamsSize = sizeof(scale);
      HabanaKernelInstantiation instance{};
      if (instantiate(&params, &instance) != GLUE_INCOMPATIBLE_INPUT_SIZE)
        throw std::runtime_error("decode accepted a KV tile beyond 8192");
    }
    auto dynamic_map = tensor(DATA_I32, {131072});
    dynamic_map.geometry.minSizes[0] = 1;
    check_kernel(instantiate, layouts, "gk_attn_tile_indices_i32_v1",
                 {dynamic_map, tensor(DATA_I32, {8}), tensor(DATA_I32, {4, 16}),
                  tensor(DATA_I32, {1})}, {tensor(DATA_I32, {64, 16})}, nullptr);
    check_kernel(instantiate, layouts, "gk_fp8_act_row_scale_f32_v1",
                 {tensor(DATA_BF16, {256, 128})}, {tensor(DATA_F32, {1, 128})}, nullptr);
    check_kernel(instantiate, layouts, "gk_fp8_weight_blk_scale_f32_v1",
                 {tensor(DATA_F32, {2, 4})}, {tensor(DATA_F32, {1, 4})}, nullptr);
    check_kernel(instantiate, layouts, "gk_fp8_quant_act_fp16_1k_v1",
                 {tensor(DATA_BF16, {256, 128}), tensor(DATA_F32, {1, 128})},
                 {tensor(DATA_F16, {256, 128})}, nullptr);
    check_kernel(instantiate, layouts, "gk_fp8_dequant_weight_fp16_1k_v1",
                 {tensor(DATA_F8_143, {128, 512, 2}), tensor(DATA_F32, {2, 4}), tensor(DATA_F32, {1, 4})},
                 {tensor(DATA_F16, {256, 512})}, nullptr);
    check_kernel(instantiate, layouts, "gk_fp8_epilogue_bf16_v1",
                 {tensor(DATA_F32, {512, 128}), tensor(DATA_F32, {1, 128}),
                  tensor(DATA_F32, {1, 4})},
                 {tensor(DATA_BF16, {512, 128})}, nullptr);
    check_kernel(instantiate, layouts, "gk_fp8_epilogue_bias_bf16_v1",
                 {tensor(DATA_F32, {512, 128}), tensor(DATA_F32, {1, 128}),
                  tensor(DATA_F32, {1, 4}), tensor(DATA_F32, {512})},
                 {tensor(DATA_BF16, {512, 128})}, nullptr);
    {
      const auto get_guids = reinterpret_cast<pfnGetKernelGuids>(dlsym(library, "GetKernelGuids"));
      const auto infer = reinterpret_cast<pfnGetShapeInference>(dlsym(library, "GetShapeInference"));
      if (!get_guids || !infer) throw std::runtime_error("dynamic rotary entry point missing");
      uint32_t count = 0;
      if (get_guids(DEVICE_ID_GAUDI2, &count, nullptr) != GLUE_SUCCESS)
        throw std::runtime_error("GUID count failed");
      std::vector<GuidInfo> guids(count);
      if (get_guids(DEVICE_ID_GAUDI2, &count, guids.data()) != GLUE_SUCCESS)
        throw std::runtime_error("GUID query failed");
      const GuidInfo* rotary_guid = nullptr;
      for (const auto& guid : guids)
        if (std::strcmp(guid.name, "gk_rotary_bf16_v1") == 0) rotary_guid = &guid;
      if (!rotary_guid || !rotary_guid->supportsDynamicShapes || !rotary_guid->nameHash.Value)
        throw std::runtime_error("rotary dynamic shape support is not advertised");
      auto cache = tensor(DATA_BF16, {64, 131072});
      cache.geometry.minSizes[1] = 1;
      std::vector<Tensor> inputs{tensor(DATA_BF16, {128, 4}), tensor(DATA_BF16, {64, 4}),
                                 tensor(DATA_I32, {4}), cache, tensor(DATA_I32, {1})};
      std::vector<Tensor> outputs{inputs[0], inputs[1]};
      int32_t rotary_params[]{64, 64, 1};
      HabanaKernelParams params{};
      std::strcpy(params.guid.name, rotary_guid->name);
      params.inputTensorNr = inputs.size(); params.inputTensors = inputs.data();
      params.outputTensorNr = outputs.size(); params.outputTensors = outputs.data();
      params.nodeParams.nodeParams = rotary_params; params.nodeParams.nodeParamsSize = sizeof(rotary_params);
      std::vector<TensorAccessPattern> in_patterns(inputs.size()), out_patterns(outputs.size());
      HabanaKernelInstantiation instance{};
      instance.inputTensorAccessPattern = in_patterns.data();
      instance.outputTensorAccessPattern = out_patterns.data();
      if (instantiate(&params, &instance) != GLUE_INSUFFICIENT_ELF_BUFFER)
        throw std::runtime_error("rotary rejected dynamic cache length");
      inputs[3].geometry.minSizes[1] = 0;
      if (instantiate(&params, &instance) != GLUE_INCOMPATIBLE_INPUT_SIZE)
        throw std::runtime_error("rotary accepted zero cache length");
      TensorShapeInfo q_shape{}, k_shape{}, q_result{}, k_result{};
      q_shape.geometry = inputs[0].geometry; k_shape.geometry = inputs[1].geometry;
      TensorShapeInfo* shape_inputs[]{&q_shape, &k_shape, &q_shape, &q_shape, &q_shape};
      TensorShapeInfo* shape_outputs[]{&q_result, &k_result};
      ShapeInferenceParams shape_params{};
      std::strcpy(shape_params.guid.name, rotary_guid->name);
      shape_params.inputTensors = shape_inputs; shape_params.inputTensorsNr = 5;
      shape_params.outputTensorsNr = 2;
      ShapeInferenceOutput shape_result{}; shape_result.outputTensors = shape_outputs;
      if (infer(DEVICE_ID_GAUDI2, &shape_params, &shape_result) != GLUE_SUCCESS ||
          q_result.geometry.maxSizes[0] != 128 || k_result.geometry.maxSizes[0] != 64 ||
          q_result.geometry.maxSizes[1] != 4 || k_result.geometry.maxSizes[1] != 4)
        throw std::runtime_error("rotary output shape inference failed");
    }
    // Extended Track A contracts: norm weight_offset + width=576, head_major d=64/192/256,
    // online d=256, decode_normalize d=64, SWA+softcap params, paged_free bitset,
    // rotary_pos, ewise_unary, gelu_and_mul, sample_vocab.
    {
      struct { float eps; float offset; } norm2{1e-5f, 1.0f};
      const auto r576 = tensor(DATA_BF16, {576, 3});
      const auto g576 = tensor(DATA_BF16, {576});
      check_kernel(instantiate, layouts, "gk_rms_norm_bf16_v1", {r576, g576}, {r576}, &norm2,
                   false);
      // Verify 8-byte nodeParams via raw call too.
      {
        std::vector<Tensor> ins{r576, g576}, outs{r576};
        std::vector<TensorAccessPattern> ip(2), op(1);
        HabanaKernelParams p{};
        std::strcpy(p.guid.name, "gk_fused_add_rms_norm_bf16_v1");
        ins.push_back(g576);
        std::vector<Tensor> ins3{r576, r576, g576}, outs2{r576, r576};
        ip.resize(3); op.resize(2);
        p.inputTensorNr = 3; p.outputTensorNr = 2;
        p.inputTensors = ins3.data(); p.outputTensors = outs2.data();
        p.nodeParams.nodeParams = &norm2; p.nodeParams.nodeParamsSize = sizeof(norm2);
        HabanaKernelInstantiation inst{};
        inst.inputTensorAccessPattern = ip.data();
        inst.outputTensorAccessPattern = op.data();
        if (instantiate(&p, &inst) != GLUE_INSUFFICIENT_ELF_BUFFER || inst.kernel.paramsNr != 2)
          throw std::runtime_error("fused_add_rms_norm 8-byte params failed");
      }

      // kv_store_head_major width=192 (3 heads * 64) and d=256
      check_kernel(instantiate, layouts, "gk_kv_store_head_major_bf16_v1",
                   {tensor(DATA_BF16, {192, 4}), tensor(DATA_BF16, {192, 4}),
                    tensor(DATA_I32, {4}), tensor(DATA_I32, {3}),
                    tensor(DATA_BF16, {64, 2 * 1024 * 3})},
                   {tensor(DATA_BF16, {64, 2 * 1024 * 3})}, nullptr, true);
      check_kernel(instantiate, layouts, "gk_kv_store_head_major_bf16_v1",
                   {tensor(DATA_BF16, {512, 4}), tensor(DATA_BF16, {512, 4}),
                    tensor(DATA_I32, {4}), tensor(DATA_I32, {3}),
                    tensor(DATA_BF16, {256, 2 * 1024 * 2})},
                   {tensor(DATA_BF16, {256, 2 * 1024 * 2})}, nullptr, true);

      // online merge/finalize width=256 + decode_normalize keys=64
      const auto data256 = tensor(DATA_F32, {256, 4, 4});
      const auto data256_bf16 = tensor(DATA_BF16, {256, 4, 4});
      check_kernel(instantiate, layouts, "gk_attn_online_merge_f32_v1",
                   {stats, stats, data256, stats, stats, data256}, {stats, stats, data256}, nullptr);
      check_kernel(instantiate, layouts, "gk_attn_online_finalize_bf16_v1",
                   {stats, data256}, {data256_bf16}, nullptr);
      check_kernel(instantiate, layouts, "gk_attn_decode_normalize_bf16_v1",
                   {tensor(DATA_F32, {64, 1, 4}), tensor(DATA_F32, {64, 4})},
                   {tensor(DATA_BF16, {64, 1, 4})}, nullptr);

      // SWA + Softcap 12-byte params
      struct { float scale; float softcap; int32_t swa; } sm{0.125f, 50.0f, 128};
      for (const char* guid : {"gk_attn_tile_softmax_bf16_v1", "gk_attn_direct_softmax_bf16_v1",
                               "gk_attn_decode_exp_f32_v1"}) {
        const bool is_tile = std::strcmp(guid, "gk_attn_tile_softmax_bf16_v1") == 0;
        const bool is_dec = std::strcmp(guid, "gk_attn_decode_exp_f32_v1") == 0;
        const auto sc = is_dec ? tensor(DATA_F32, {1024, 1, 4}) : scores;
        const auto pr = is_dec ? tensor(DATA_F32, {1024, 1, 4}) : probabilities;
        const auto pos = tensor(DATA_I32, {is_dec ? 1UL : 4UL});
        std::vector<Tensor> ins{sc, pos, tensor(DATA_I32, {3})};
        std::vector<Tensor> outs = is_tile ? std::vector<Tensor>{pr, stats, stats}
                                 : is_dec ? std::vector<Tensor>{pr, stats}
                                          : std::vector<Tensor>{pr};
        std::vector<TensorAccessPattern> ip(ins.size()), op(outs.size());
        HabanaKernelParams p{};
        std::strcpy(p.guid.name, guid);
        p.inputTensorNr = ins.size(); p.outputTensorNr = outs.size();
        p.inputTensors = ins.data(); p.outputTensors = outs.data();
        p.nodeParams.nodeParams = &sm; p.nodeParams.nodeParamsSize = sizeof(sm);
        HabanaKernelInstantiation inst{};
        inst.inputTensorAccessPattern = ip.data();
        inst.outputTensorAccessPattern = op.data();
        if (instantiate(&p, &inst) != GLUE_INSUFFICIENT_ELF_BUFFER)
          throw std::runtime_error(std::string(guid) + ": 12-byte softcap/SWA failed");
      }

      // paged_free with bitset + arbitrary page_size
      {
        int32_t page_size = 32;
        std::vector<Tensor> ins{tensor(DATA_I32, {2, 256}), tensor(DATA_I32, {3}),
                                tensor(DATA_I32, {1024})};
        std::vector<Tensor> outs{tensor(DATA_I32, {2, 256}), tensor(DATA_I32, {1})};
        std::vector<TensorAccessPattern> ip(3), op(2);
        HabanaKernelParams p{};
        std::strcpy(p.guid.name, "gk_paged_free_i32_v1");
        p.inputTensorNr = 3; p.outputTensorNr = 2;
        p.inputTensors = ins.data(); p.outputTensors = outs.data();
        p.nodeParams.nodeParams = &page_size; p.nodeParams.nodeParamsSize = sizeof(page_size);
        HabanaKernelInstantiation inst{};
        inst.inputTensorAccessPattern = ip.data();
        inst.outputTensorAccessPattern = op.data();
        if (instantiate(&p, &inst) != GLUE_INSUFFICIENT_ELF_BUFFER)
          throw std::runtime_error("paged_free bitset/page_size=32 failed");
      }

      // rotary_pos_bf16
      {
        auto cache = tensor(DATA_BF16, {64, 131072});
        cache.geometry.minSizes[1] = 1;
        std::vector<Tensor> ins{tensor(DATA_BF16, {128, 4}), tensor(DATA_BF16, {64, 4}),
                                tensor(DATA_I32, {4}), cache};
        std::vector<Tensor> outs{ins[0], ins[1]};
        int32_t rp[]{64, 64, 0};
        std::vector<TensorAccessPattern> ip(4), op(2);
        HabanaKernelParams p{};
        std::strcpy(p.guid.name, "gk_rotary_pos_bf16_v1");
        p.inputTensorNr = 4; p.outputTensorNr = 2;
        p.inputTensors = ins.data(); p.outputTensors = outs.data();
        p.nodeParams.nodeParams = rp; p.nodeParams.nodeParamsSize = sizeof(rp);
        HabanaKernelInstantiation inst{};
        inst.inputTensorAccessPattern = ip.data();
        inst.outputTensorAccessPattern = op.data();
        if (instantiate(&p, &inst) != GLUE_INSUFFICIENT_ELF_BUFFER)
          throw std::runtime_error("rotary_pos_bf16 failed");
        if (inst.indexSpaceRank != 2 || inst.indexSpaceGeometry[0] != 4 ||
            inst.indexSpaceGeometry[1] != 1 || op[0].allRequired || op[1].allRequired ||
            ip[0].allRequired || ip[1].allRequired || ip[2].allRequired || !ip[3].allRequired)
          throw std::runtime_error("rotary_pos_bf16 must partition across rows without output allRequired");
      }

      // ewise_unary_bf16 / f32
      for (const auto [guid, dt] : {std::pair{"gk_ewise_unary_bf16_v1", DATA_BF16},
                                    std::pair{"gk_ewise_unary_f32_v1", DATA_F32}}) {
        struct { int32_t op; float a; float b; } ep{6, 30.0f, 0.0f};
        std::vector<Tensor> ins{tensor(dt, {577, 5})}, outs{tensor(dt, {577, 5})};
        std::vector<TensorAccessPattern> ip(1), op(1);
        HabanaKernelParams p{};
        std::strcpy(p.guid.name, guid);
        p.inputTensorNr = 1; p.outputTensorNr = 1;
        p.inputTensors = ins.data(); p.outputTensors = outs.data();
        p.nodeParams.nodeParams = &ep; p.nodeParams.nodeParamsSize = sizeof(ep);
        HabanaKernelInstantiation inst{};
        inst.inputTensorAccessPattern = ip.data();
        inst.outputTensorAccessPattern = op.data();
        if (instantiate(&p, &inst) != GLUE_INSUFFICIENT_ELF_BUFFER)
          throw std::runtime_error(std::string(guid) + " failed");
      }

      // gelu_and_mul_bf16
      {
        check_kernel(instantiate, layouts, "gk_gelu_and_mul_bf16_v1",
                     {tensor(DATA_BF16, {1152, 4})}, {tensor(DATA_BF16, {576, 4})}, nullptr);
      }

      // sample_vocab_bf16 / f32
      for (const auto [guid, dt] : {std::pair{"gk_sample_vocab_bf16_v1", DATA_BF16},
                                    std::pair{"gk_sample_vocab_f32_v1", DATA_F32}}) {
        struct { int32_t vocab; int32_t nan_mask; } sp{1000, 1};
        const unsigned long R = 8;
        std::vector<Tensor> ins{tensor(dt, {1024, R}), tensor(DATA_F32, {R}), tensor(DATA_F32, {R}),
                                tensor(DATA_I32, {R}), tensor(DATA_F32, {R}), tensor(DATA_I32, {2, R})};
        std::vector<Tensor> outs{tensor(DATA_I32, {R})};
        std::vector<TensorAccessPattern> ip(6), op(1);
        HabanaKernelParams p{};
        std::strcpy(p.guid.name, guid);
        p.inputTensorNr = 6; p.outputTensorNr = 1;
        p.inputTensors = ins.data(); p.outputTensors = outs.data();
        p.nodeParams.nodeParams = &sp; p.nodeParams.nodeParamsSize = sizeof(sp);
        HabanaKernelInstantiation inst{};
        inst.inputTensorAccessPattern = ip.data();
        inst.outputTensorAccessPattern = op.data();
        if (instantiate(&p, &inst) != GLUE_INSUFFICIENT_ELF_BUFFER)
          throw std::runtime_error(std::string(guid) + " failed");
      }

      // 12B sliding_window=-1 on direct_softmax & decode_exp, plus 16B TileSoftmaxParameters
      {
        struct { float scale; float softcap; int32_t swa; } sm_disabled{0.125f, 0.0f, -1};
        for (const char* guid : {"gk_attn_direct_softmax_bf16_v1", "gk_attn_decode_exp_f32_v1"}) {
          const bool is_dec = std::strcmp(guid, "gk_attn_decode_exp_f32_v1") == 0;
          const auto sc = is_dec ? tensor(DATA_F32, {1024, 1, 4}) : scores;
          const auto pr = is_dec ? tensor(DATA_F32, {1024, 1, 4}) : probabilities;
          const auto pos = tensor(DATA_I32, {is_dec ? 1UL : 4UL});
          std::vector<Tensor> ins{sc, pos, tensor(DATA_I32, {3})};
          std::vector<Tensor> outs = is_dec ? std::vector<Tensor>{pr, stats} : std::vector<Tensor>{pr};
          std::vector<TensorAccessPattern> ip(ins.size()), op(outs.size());
          HabanaKernelParams p{};
          std::strcpy(p.guid.name, guid);
          p.inputTensorNr = ins.size(); p.outputTensorNr = outs.size();
          p.inputTensors = ins.data(); p.outputTensors = outs.data();
          p.nodeParams.nodeParams = &sm_disabled; p.nodeParams.nodeParamsSize = sizeof(sm_disabled);
          HabanaKernelInstantiation inst{};
          inst.inputTensorAccessPattern = ip.data();
          inst.outputTensorAccessPattern = op.data();
          if (instantiate(&p, &inst) != GLUE_INSUFFICIENT_ELF_BUFFER)
            throw std::runtime_error(std::string(guid) + ": 12-byte sliding_window=-1 failed");
        }
        struct { float scale; int32_t rows; float softcap; int32_t swa; } tile16{0.125f, 4, 50.0f, -1};
        std::vector<Tensor> ins{scores, tensor(DATA_I32, {4}), tensor(DATA_I32, {3})};
        std::vector<Tensor> outs{probabilities, stats, stats};
        std::vector<TensorAccessPattern> ip(3), op(3);
        HabanaKernelParams p{};
        std::strcpy(p.guid.name, "gk_attn_tile_softmax_bf16_v1");
        p.inputTensorNr = 3; p.outputTensorNr = 3;
        p.inputTensors = ins.data(); p.outputTensors = outs.data();
        p.nodeParams.nodeParams = &tile16; p.nodeParams.nodeParamsSize = sizeof(tile16);
        HabanaKernelInstantiation inst{};
        inst.inputTensorAccessPattern = ip.data();
        inst.outputTensorAccessPattern = op.data();
        if (instantiate(&p, &inst) != GLUE_INSUFFICIENT_ELF_BUFFER || inst.kernel.paramsNr != 4)
          throw std::runtime_error("gk_attn_tile_softmax_bf16_v1: 16-byte TileSoftmaxParameters failed");
      }

      // paged_alloc dynamic buckets (slots=512, pages=8, result=8192, page_size=32)
      {
        int32_t page_size = 32;
        std::vector<Tensor> ins{tensor(DATA_I32, {2, 512}), tensor(DATA_I32, {2, 8}),
                                tensor(DATA_I32, {4, 512})};
        std::vector<Tensor> outs{tensor(DATA_I32, {2, 8192})};
        std::vector<TensorAccessPattern> ip(3), op(1);
        HabanaKernelParams p{};
        std::strcpy(p.guid.name, "gk_paged_alloc_i32_v1");
        p.inputTensorNr = 3; p.outputTensorNr = 1;
        p.inputTensors = ins.data(); p.outputTensors = outs.data();
        p.nodeParams.nodeParams = &page_size; p.nodeParams.nodeParamsSize = sizeof(page_size);
        HabanaKernelInstantiation inst{};
        inst.inputTensorAccessPattern = ip.data();
        inst.outputTensorAccessPattern = op.data();
        if (instantiate(&p, &inst) != GLUE_INSUFFICIENT_ELF_BUFFER)
          throw std::runtime_error("paged_alloc dynamic buckets failed");
      }

      // 8192-row bucket checks on kv_store_head_major & fp8_act_row_scale
      check_kernel(instantiate, layouts, "gk_kv_store_head_major_bf16_v1",
                   {tensor(DATA_BF16, {1024, 8192}), tensor(DATA_BF16, {1024, 8192}),
                    tensor(DATA_I32, {8192}), tensor(DATA_I32, {3}), head_major_pool},
                   {head_major_pool}, nullptr, true);
      check_kernel(instantiate, layouts, "gk_fp8_act_row_scale_f32_v1",
                   {tensor(DATA_BF16, {256, 8192})}, {tensor(DATA_F32, {1, 8192})}, nullptr);

      // apply_vocab_bitmask positive & negative contracts
      for (const char* guid : {"gk_apply_vocab_bitmask_bf16_v1", "gk_apply_vocab_bitmask_f32_v1"}) {
        const auto dtype = std::strcmp(guid, "gk_apply_vocab_bitmask_bf16_v1") == 0 ? DATA_BF16 : DATA_F32;
        auto call_inst = [&](std::vector<Tensor> ins, std::vector<Tensor> outs, int32_t active_cols, int32_t mask_tail) {
          struct { int32_t active_cols; int32_t mask_tail; } bp{active_cols, mask_tail};
          std::vector<TensorAccessPattern> ip(ins.size()), op(outs.size());
          HabanaKernelParams p{};
          std::strcpy(p.guid.name, guid);
          p.inputTensorNr = ins.size(); p.outputTensorNr = outs.size();
          p.inputTensors = ins.data(); p.outputTensors = outs.data();
          p.nodeParams.nodeParams = &bp; p.nodeParams.nodeParamsSize = sizeof(bp);
          HabanaKernelInstantiation inst{};
          inst.inputTensorAccessPattern = ip.data();
          inst.outputTensorAccessPattern = op.data();
          return std::pair{instantiate(&p, &inst), inst.kernel.paramsNr};
        };
        if (auto [rc, nr] = call_inst({tensor(dtype, {166912, 8}), tensor(DATA_I32, {5216, 8})},
                                      {tensor(dtype, {166912, 8})}, 166912, 0);
            rc != GLUE_INSUFFICIENT_ELF_BUFFER || nr != 3)
          throw std::runtime_error(std::string(guid) + ": valid contract failed");
        if (call_inst({tensor(dtype, {40, 2}), tensor(DATA_I32, {1, 2})},
                      {tensor(dtype, {40, 2})}, 32, 1).first != GLUE_INSUFFICIENT_ELF_BUFFER)
          throw std::runtime_error(std::string(guid) + ": padded vocab contract failed");
        if (call_inst({tensor(dtype, {40, 2}), tensor(DATA_I32, {1, 2})},
                      {tensor(dtype, {40, 2})}, 41, 1).first != GLUE_INCOMPATIBLE_INPUT_SIZE)
          throw std::runtime_error(std::string(guid) + ": accepted active_cols > vocab_cols");
        if (call_inst({tensor(dtype, {40, 2}), tensor(DATA_I32, {1, 2})},
                      {tensor(dtype, {40, 2})}, 32, 2).first != GLUE_UNSUPPORTED_LAYER_CONFIGURATION)
          throw std::runtime_error(std::string(guid) + ": accepted invalid mask_tail");
      }

      // rank_sum positive (dynamic shapes + GetShapeInference) & negative contracts
      for (const char* guid : {"gk_rank_sum_bf16_v1", "gk_rank_sum_f32_v1"}) {
        const auto dtype = std::strcmp(guid, "gk_rank_sum_bf16_v1") == 0 ? DATA_BF16 : DATA_F32;
        int32_t world_size = 4;
        auto dyn_in = tensor(dtype, {16384});
        dyn_in.geometry.minSizes[0] = static_cast<uint64_t>(world_size);
        auto dyn_out = tensor(dtype, {4096});
        dyn_out.geometry.minSizes[0] = 1;
        check_kernel(instantiate, layouts, guid, {dyn_in}, {dyn_out}, &world_size);

        TensorShapeInfo in_shape{}, out_shape{};
        in_shape.geometry = dyn_in.geometry;
        TensorShapeInfo* in_ptrs[1] = {&in_shape};
        TensorShapeInfo* out_ptrs[1] = {&out_shape};
        ShapeInferenceParams sp{};
        std::strcpy(sp.guid.name, guid);
        sp.pGuid = &sp.guid;
        sp.inputTensors = in_ptrs;
        sp.inputTensorsNr = 1;
        sp.outputTensorsNr = 1;
        sp.nodeParams.nodeParams = &world_size;
        sp.nodeParams.nodeParamsSize = sizeof(world_size);
        ShapeInferenceOutput so{};
        so.outputTensors = out_ptrs;
        if (infer_shape(DEVICE_ID_GAUDI2, &sp, &so) != GLUE_SUCCESS ||
            out_shape.geometry.dims != 1 || out_shape.geometry.maxSizes[0] != 4096 ||
            out_shape.geometry.minSizes[0] != 1)
          throw std::runtime_error(std::string(guid) + ": GetShapeInference failed");
        in_shape.geometry.strides[0] = 1;
        out_shape = {};
        if (infer_shape(DEVICE_ID_GAUDI2, &sp, &so) != GLUE_SUCCESS ||
            out_shape.geometry.dims != 1 || out_shape.geometry.maxSizes[0] != 4096)
          throw std::runtime_error(std::string(guid) + ": stride-union GetShapeInference failed");

        auto call_rs = [&](Tensor in_t, Tensor out_t, int32_t ws) {
          std::vector<TensorAccessPattern> ip(1), op(1);
          HabanaKernelParams p{};
          std::strcpy(p.guid.name, guid);
          p.inputTensorNr = 1; p.outputTensorNr = 1;
          p.inputTensors = &in_t; p.outputTensors = &out_t;
          p.nodeParams.nodeParams = &ws; p.nodeParams.nodeParamsSize = sizeof(ws);
          HabanaKernelInstantiation inst{};
          inst.inputTensorAccessPattern = ip.data();
          inst.outputTensorAccessPattern = op.data();
          return instantiate(&p, &inst);
        };
        if (call_rs(dyn_in, dyn_out, 1) != GLUE_UNSUPPORTED_LAYER_CONFIGURATION ||
            call_rs(dyn_in, dyn_out, 9) != GLUE_UNSUPPORTED_LAYER_CONFIGURATION)
          throw std::runtime_error(std::string(guid) + ": accepted invalid world_size");
        if (call_rs(tensor(dtype, {8192}), dyn_out, 4) != GLUE_INCOMPATIBLE_INPUT_SIZE)
          throw std::runtime_error(std::string(guid) + ": accepted mismatched gathered size");
      }

      // Phase 6 MoE, Quantization & Gated DeltaNet contracts (11 new GUIDs)
      {
        struct { int32_t top_k; int32_t scoring_mode; int32_t renormalize; int32_t has_bias; float routed_scale; } rp{8, 1, 1, 1, 1.0f};
        for (const char* guid : {"gk_moe_router_topk_f32_v2", "gk_moe_router_topk_bf16_v2"}) {
          const auto dt = std::strcmp(guid, "gk_moe_router_topk_bf16_v2") == 0 ? DATA_BF16 : DATA_F32;
          check_kernel(instantiate, layouts, guid,
                       {tensor(dt, {128, 32}), tensor(DATA_F32, {128})},
                       {tensor(DATA_F32, {8, 32}), tensor(DATA_I32, {8, 32})}, &rp, false, sizeof(rp));
          rp.scoring_mode = 2;
          check_kernel(instantiate, layouts, guid,
                       {tensor(dt, {128, 32}), tensor(DATA_F32, {128})},
                       {tensor(DATA_F32, {8, 32}), tensor(DATA_I32, {8, 32})}, &rp, false, sizeof(rp));
          rp.scoring_mode = 1;
        }
        int32_t tile_off = 0;
        check_kernel(instantiate, layouts, "gk_mxfp4_dequant_bf16_v1",
                     {tensor(DATA_U8, {1024, 512}), tensor(DATA_U8, {64, 512})},
                     {tensor(DATA_BF16, {2048, 512})}, nullptr);
        check_kernel(instantiate, layouts, "gk_bf16_gather_3d_v1",
                     {tensor(DATA_BF16, {512, 2048, 16}), tensor(DATA_I32, {64})},
                     {tensor(DATA_BF16, {512, 2048, 8})}, &tile_off, false, sizeof(tile_off));
        check_kernel(instantiate, layouts, "gk_silu_and_mul_bf16_v1",
                     {tensor(DATA_BF16, {1024, 64, 8})},
                     {tensor(DATA_BF16, {512, 64, 8})}, nullptr);
        int32_t approx_mode = 1;
        check_kernel(instantiate, layouts, "gk_gelu_and_mul_bf16_v1",
                     {tensor(DATA_BF16, {1024, 64, 8})},
                     {tensor(DATA_BF16, {512, 64, 8})}, &approx_mode, false, sizeof(approx_mode));
        check_kernel(instantiate, layouts, "gk_fp8_gather_dequant_bf16_v1",
                     {tensor(DATA_F8_143, {512, 2048, 16}), tensor(DATA_F32, {4, 16, 16}), tensor(DATA_I32, {64})},
                     {tensor(DATA_BF16, {512, 2048, 8})}, &tile_off, false, sizeof(tile_off));
        struct { float epsilon; int32_t gate_mode; int32_t norm_before_gate; } np{1e-6f, 0, 1};
        check_kernel(instantiate, layouts, "gk_rms_norm_gated_bf16_v1",
                     {tensor(DATA_BF16, {128, 32}), tensor(DATA_BF16, {128, 32}), tensor(DATA_BF16, {128})},
                     {tensor(DATA_BF16, {128, 32})}, &np, false, sizeof(np));
        check_kernel(instantiate, layouts, "gk_rms_norm_gated_w32_bf16_v1",
                     {tensor(DATA_BF16, {128, 32}), tensor(DATA_BF16, {128, 32}), tensor(DATA_F32, {128})},
                     {tensor(DATA_BF16, {128, 32})}, &np, false, sizeof(np));

        auto check_rmw_contract = [&](const char* guid, std::vector<Tensor> ins, std::vector<Tensor> outs,
                                      void* sp, uint32_t sp_size, unsigned state_input_idx) {
          check_kernel(instantiate, layouts, guid, ins, outs, sp, false, sp_size);
          std::vector<TensorAccessPattern> ip(ins.size()), op(outs.size());
          HabanaKernelParams p{};
          std::strcpy(p.guid.name, guid);
          p.inputTensorNr = ins.size(); p.outputTensorNr = outs.size();
          p.inputTensors = ins.data(); p.outputTensors = outs.data();
          p.nodeParams.nodeParams = sp; p.nodeParams.nodeParamsSize = sp_size;
          HabanaKernelInstantiation inst{};
          inst.inputTensorAccessPattern = ip.data();
          inst.outputTensorAccessPattern = op.data();
          if (instantiate(&p, &inst) != GLUE_INSUFFICIENT_ELF_BUFFER)
            throw std::runtime_error(std::string(guid) + ": rmw instantiate failed");
          const auto& st = op[0];
          if (!st.sparseAccess || st.inputReusabilityBinding != 1 ||
              st.inputsReusability != (1u << state_input_idx))
            throw std::runtime_error(std::string(guid) + ": missing inputsReusability/sparseAccess");
        };

        struct { int32_t has_bias; int32_t apply_silu; int32_t pad_slot_id; } cup{1, 1, -1};
        check_rmw_contract("gk_causal_conv1d_update_bf16_v1",
                           {tensor(DATA_BF16, {256, 8}), tensor(DATA_F32, {256, 4}), tensor(DATA_F32, {256}),
                            tensor(DATA_I32, {8}), tensor(DATA_BF16, {3, 256, 16})},
                           {tensor(DATA_BF16, {3, 256, 16}), tensor(DATA_BF16, {256, 8})},
                           &cup, sizeof(cup), 4);
        struct { int32_t batch_size; int32_t has_bias; int32_t apply_silu; int32_t pad_slot_id; } cfp{4, 1, 1, -1};
        check_rmw_contract("gk_causal_conv1d_fn_bf16_v1",
                           {tensor(DATA_BF16, {256, 32}), tensor(DATA_F32, {256, 4}), tensor(DATA_F32, {256}),
                            tensor(DATA_I32, {9}), tensor(DATA_I32, {8}), tensor(DATA_I32, {8}),
                            tensor(DATA_BF16, {3, 256, 16})},
                           {tensor(DATA_BF16, {3, 256, 16}), tensor(DATA_BF16, {256, 32})},
                           &cfp, sizeof(cfp), 6);
        struct { int32_t batch_size; int32_t fuse_gating; int32_t pad_slot_id; float q_scale; } gp{4, 1, -1, 0.0883883f};
        for (const char* guid : {"gk_gdn_recurrent_f32_v1", "gk_gdn_recurrent_bf16_v1"}) {
          const auto st_dt = std::strcmp(guid, "gk_gdn_recurrent_bf16_v1") == 0 ? DATA_BF16 : DATA_F32;
          check_rmw_contract(guid,
                             {tensor(DATA_BF16, {128, 4, 32}), tensor(DATA_BF16, {128, 4, 32}),
                              tensor(DATA_BF16, {128, 8, 32}), tensor(DATA_F32, {8, 32}), tensor(DATA_F32, {8, 32}),
                              tensor(DATA_F32, {8}), tensor(DATA_F32, {8}), tensor(DATA_I32, {9}),
                              tensor(DATA_I32, {8}), tensor(DATA_I32, {8}), tensor(st_dt, {128, 128, 8, 16})},
                             {tensor(st_dt, {128, 128, 8, 16}), tensor(DATA_BF16, {128, 8, 32})},
                             &gp, sizeof(gp), 10);
        }

        // Chunkwise WY Parallel Gated DeltaNet contracts
        struct { int32_t batch_size; int32_t fuse_gating; int32_t pad_slot_id; int32_t num_slots; float q_scale; } wyp{4, 1, -1, 16, 0.0883883f};
        check_kernel(instantiate, layouts, "gk_gdn_wy_prep_v1",
                     {tensor(DATA_BF16, {128, 4, 128}), tensor(DATA_BF16, {128, 4, 128}),
                      tensor(DATA_BF16, {128, 8, 128}), tensor(DATA_F32, {8, 128}), tensor(DATA_F32, {8, 128}),
                      tensor(DATA_F32, {8}), tensor(DATA_F32, {8}), tensor(DATA_I32, {9}), tensor(DATA_I32, {8})},
                     {tensor(DATA_BF16, {128, 64, 16}), tensor(DATA_BF16, {128, 64, 16}),
                      tensor(DATA_BF16, {128, 64, 16}), tensor(DATA_F32, {128, 64, 16}),
                      tensor(DATA_F32, {128, 64, 16}), tensor(DATA_F32, {64, 4, 16}),
                      tensor(DATA_I32, {64, 2, 16})},
                     &wyp, false, sizeof(wyp));
        check_kernel(instantiate, layouts, "gk_gdn_wy_prep_m_v1",
                     {tensor(DATA_F32, {64, 64, 16}), tensor(DATA_F32, {64, 64, 16}),
                      tensor(DATA_F32, {64, 4, 16}), tensor(DATA_I32, {64, 2, 16})},
                     {tensor(DATA_F32, {64, 64, 16}), tensor(DATA_BF16, {64, 64, 16})},
                     nullptr);
        check_kernel(instantiate, layouts, "gk_gdn_wy_solve64_v1",
                     {tensor(DATA_F32, {64, 64, 16}), tensor(DATA_F32, {64, 4, 16}),
                      tensor(DATA_I32, {64, 2, 16})},
                     {tensor(DATA_BF16, {64, 64, 16}), tensor(DATA_BF16, {64, 64, 16})},
                     nullptr);
        struct { int32_t batch_size; int32_t pad_slot_id; int32_t n_chunks; } wysp{4, -1, 2};
        for (const char* guid : {"gk_gdn_wy_scan_f32_v1", "gk_gdn_wy_scan_bf16_v1"}) {
          const auto st_dt = std::strcmp(guid, "gk_gdn_wy_scan_bf16_v1") == 0 ? DATA_BF16 : DATA_F32;
          check_rmw_contract(guid,
                             {tensor(DATA_F32, {128, 64, 16}), tensor(DATA_F32, {128, 64, 16}),
                              tensor(DATA_F32, {128, 64, 16}), tensor(DATA_F32, {128, 64, 16}),
                              tensor(DATA_F32, {128, 64, 16}), tensor(DATA_F32, {64, 4, 16}),
                              tensor(DATA_I32, {9}), tensor(DATA_I32, {8}), tensor(DATA_I32, {8}),
                              tensor(st_dt, {128, 128, 8, 16})},
                             {tensor(st_dt, {128, 128, 8, 16}),
                              tensor(DATA_BF16, {128, 8, 128})},
                             &wysp, sizeof(wysp), 9);
        }

        // Canonical {N, K, E} N-128 grouped stream MoE + zero-sync 3D batch_gemm table/overflow contracts
        struct { int32_t local_begin; int32_t local_experts; } gpp{0, 8};
        check_kernel(instantiate, layouts, "gk_moe_group_pairs_i32_v1",
                     {tensor(DATA_I32, {2, 4})},
                     {tensor(DATA_I32, {32}), tensor(DATA_I32, {64, 8}), tensor(DATA_I32, {2, 4})},
                     &gpp, false, sizeof(gpp));

        int32_t act_mode = 0;
        check_kernel(instantiate, layouts, "gk_moe_stream_up_act_bf16_v1",
                     {tensor(DATA_F32, {1024, 4}), tensor(DATA_BF16, {512, 1024, 8}),
                      tensor(DATA_F32, {1}), tensor(DATA_I32, {64, 8})},
                     {tensor(DATA_F32, {256, 32})}, &act_mode, false, sizeof(act_mode));
        check_kernel(instantiate, layouts, "gk_moe_stream_up_act_fp8_v1",
                     {tensor(DATA_F32, {1024, 4}), tensor(DATA_F8_143, {512, 1024, 8}),
                      tensor(DATA_F32, {4, 8, 8}), tensor(DATA_I32, {64, 8})},
                     {tensor(DATA_F32, {256, 32})}, &act_mode, false, sizeof(act_mode));

        int32_t valid_inter = 256;
        check_kernel(instantiate, layouts, "gk_moe_stream_down_acc_bf16_v1",
                     {tensor(DATA_F32, {256, 32}), tensor(DATA_BF16, {1024, 256, 8}),
                      tensor(DATA_F32, {1}), tensor(DATA_I32, {64, 8}), tensor(DATA_F32, {2, 4})},
                     {tensor(DATA_F32, {1024, 32})}, &valid_inter, false, sizeof(valid_inter));
        check_kernel(instantiate, layouts, "gk_moe_stream_down_acc_fp8_v1",
                     {tensor(DATA_F32, {256, 32}), tensor(DATA_F8_143, {1024, 256, 8}),
                      tensor(DATA_F32, {8, 2, 8}), tensor(DATA_I32, {64, 8}), tensor(DATA_F32, {2, 4})},
                     {tensor(DATA_F32, {1024, 32})}, &valid_inter, false, sizeof(valid_inter));

        check_kernel(instantiate, layouts, "gk_moe_group_acc_bf16_v1",
                     {tensor(DATA_F32, {1024, 32}), tensor(DATA_I32, {2, 4})},
                     {tensor(DATA_BF16, {1024, 4})}, nullptr);

        struct { int32_t local_begin; int32_t local_experts; int32_t num_stripes; } msp_prep{0, 128, 16};
        check_kernel(instantiate, layouts, "gk_moe_stripe_prepare_i32_v1",
                     {tensor(DATA_I32, {8, 1024})},
                     {tensor(DATA_I32, {192, 16})},
                     &msp_prep, false, sizeof(msp_prep));
        struct { int32_t local_experts; int32_t p_cap; int32_t num_stripes; int32_t n_tiles; } mtp_plan{128, 64, 16, 256};
        check_kernel(instantiate, layouts, "gk_moe_tile_plan_i32_v1",
                     {tensor(DATA_I32, {192, 16})},
                     {tensor(DATA_I32, {192}), tensor(DATA_I32, {256})},
                     &mtp_plan, false, sizeof(mtp_plan));
        struct { int32_t local_begin; int32_t local_experts; int32_t p_cap; int32_t num_stripes; int32_t n_tiles; } mtp_bld{0, 128, 64, 16, 256};
        check_kernel(instantiate, layouts, "gk_moe_build_tables_i32_v1",
                     {tensor(DATA_I32, {8, 1024}), tensor(DATA_I32, {192, 16}), tensor(DATA_I32, {192})},
                     {tensor(DATA_I32, {16384}), tensor(DATA_I32, {8, 1024})},
                     &mtp_bld, false, sizeof(mtp_bld));

        int32_t active_mme_rows = 16384;
        check_kernel(instantiate, layouts, "gk_moe_final_acc_bf16_v1",
                     {tensor(DATA_BF16, {2048, 16384}), tensor(DATA_I32, {8, 1024}), tensor(DATA_F32, {8, 1024})},
                     {tensor(DATA_BF16, {2048, 1024})}, &active_mme_rows, false, sizeof(active_mme_rows));

        struct { int32_t tile_offset; int32_t tile_tag; } dq3d{0, 0};
        check_kernel(instantiate, layouts, "gk_mxfp4_dequant_3d_lut_fp8_v1",
                     {tensor(DATA_U8, {512, 128, 4}), tensor(DATA_U8, {512, 8, 4}),
                      tensor(DATA_BF16, {512}), tensor(DATA_I32, {16}), tensor(DATA_U8, {512, 4})},
                     {tensor(DATA_F8_143, {512, 256, 4})}, &dq3d, false, sizeof(dq3d));
        check_kernel(instantiate, layouts, "gk_mxfp4_col_exp_u8_v1",
                     {tensor(DATA_U8, {512, 8, 4})},
                     {tensor(DATA_U8, {512, 4})}, nullptr);
        check_kernel(instantiate, layouts, "gk_fp8_row_quant_bf16_v1",
                     {tensor(DATA_BF16, {5120, 16})},
                     {tensor(DATA_F8_143, {5120, 16}), tensor(DATA_F32, {64, 16})}, nullptr);
        float rq_max_val = 224.0f;
        check_kernel(instantiate, layouts, "gk_fp8_row_quant_bf16_v1",
                     {tensor(DATA_BF16, {5120, 16})},
                     {tensor(DATA_F8_143, {5120, 16}), tensor(DATA_F32, {64, 16})},
                     &rq_max_val, false, sizeof(rq_max_val));
        check_kernel(instantiate, layouts, "gk_fp8_row_col_scale_bf16_v1",
                     {tensor(DATA_BF16, {5120, 16384}), tensor(DATA_F32, {64, 16384}),
                      tensor(DATA_F32, {5120})},
                     {tensor(DATA_BF16, {5120, 16384})}, nullptr);
        check_kernel(instantiate, layouts, "gk_fp8_row_col_scale_bias_bf16_v1",
                     {tensor(DATA_BF16, {384, 13}), tensor(DATA_F32, {64, 13}),
                      tensor(DATA_F32, {384}), tensor(DATA_F32, {384})},
                     {tensor(DATA_BF16, {384, 13})}, nullptr);
        struct { int32_t act_mode; float clamp_limit; int32_t p_cap; int32_t tile_offset; } saq{3, 10.0f, 4, 0};
        check_kernel(instantiate, layouts, "gk_moe_scale_act_quant_fp8_v1",
                     {tensor(DATA_BF16, {512, 16}), tensor(DATA_F32, {64, 8}),
                      tensor(DATA_I32, {32}), tensor(DATA_U8, {512, 4}), tensor(DATA_I32, {8}),
                      tensor(DATA_I32, {64, 2}), tensor(DATA_I32, {64})},
                     {tensor(DATA_F8_143, {256, 16}), tensor(DATA_F32, {64, 16})},
                     &saq, false, sizeof(saq));
        struct { int32_t total_mme; int32_t p_cap; } fac{32, 4};
        check_kernel(instantiate, layouts, "gk_moe_final_acc_scaled_f32_v1",
                     {tensor(DATA_BF16, {512, 32}), tensor(DATA_F32, {64, 32}),
                      tensor(DATA_U8, {512, 4}), tensor(DATA_I32, {8}),
                      tensor(DATA_I32, {6, 8}), tensor(DATA_F32, {6, 8})},
                     {tensor(DATA_F32, {512, 8})}, &fac, false, sizeof(fac));
        check_kernel(instantiate, layouts, "gk_moe_final_acc_scaled_bf16_v1",
                     {tensor(DATA_BF16, {512, 32}), tensor(DATA_F32, {64, 32}),
                      tensor(DATA_U8, {512, 4}), tensor(DATA_I32, {8}),
                      tensor(DATA_I32, {6, 8}), tensor(DATA_F32, {6, 8})},
                     {tensor(DATA_BF16, {512, 8})}, &fac, false, sizeof(fac));

        struct { int32_t valid_count; int32_t mode; int32_t parallel_layers; } msp{4, 1, 1};
        struct { int32_t world_size; int32_t use_row_count; } rs2d{4, 1};
        check_kernel(instantiate, layouts, "gk_rank_sum_2d_bf16_v1",
                     {tensor(DATA_BF16, {512, 64}), tensor(DATA_I32, {1})},
                     {tensor(DATA_BF16, {512, 16})}, &rs2d, false, sizeof(rs2d));
        check_kernel(instantiate, layouts, "gk_rank_sum_2d_f32_v1",
                     {tensor(DATA_F32, {512, 64}), tensor(DATA_I32, {1})},
                     {tensor(DATA_F32, {512, 16})}, &rs2d, false, sizeof(rs2d));
        struct { float epsilon; int32_t shift_chunk; int32_t scale_chunk; int32_t has_gamma; } adaln_p{1e-5f, 0, 1, 0};
        check_kernel(instantiate, layouts, "gk_adaln_modulate_bf16_v1",
                     {tensor(DATA_BF16, {5376, 17}), tensor(DATA_BF16, {32256, 9}),
                      tensor(DATA_I32, {17}), tensor(DATA_BF16, {1})},
                     {tensor(DATA_BF16, {5376, 17})}, &adaln_p, false, sizeof(adaln_p));
        adaln_p.has_gamma = 1;
        check_kernel(instantiate, layouts, "gk_adaln_modulate_bf16_v1",
                     {tensor(DATA_BF16, {1024, 8}), tensor(DATA_BF16, {6144, 4}),
                      tensor(DATA_I32, {8}), tensor(DATA_BF16, {1024})},
                     {tensor(DATA_BF16, {1024, 8})}, &adaln_p, false, sizeof(adaln_p));
        int32_t gate_chunk = 2;
        check_kernel(instantiate, layouts, "gk_gated_residual_add_bf16_v1",
                     {tensor(DATA_BF16, {5376, 17}), tensor(DATA_BF16, {5376, 17}),
                      tensor(DATA_BF16, {32256, 9}), tensor(DATA_I32, {17})},
                     {tensor(DATA_BF16, {5376, 17})}, &gate_chunk, false, sizeof(gate_chunk));
        for (const char* guid : {"gk_mamba_slot_op_f32_v1", "gk_mamba_slot_op_bf16_v1"}) {
          const auto dt = std::strcmp(guid, "gk_mamba_slot_op_bf16_v1") == 0 ? DATA_BF16 : DATA_F32;
          check_rmw_contract(guid,
                             {tensor(DATA_I32, {16}), tensor(dt, {256, 16, 4}), tensor(dt, {256, 8, 4})},
                             {tensor(dt, {256, 8, 4})}, &msp, sizeof(msp), 2);
          struct { int32_t valid_count; int32_t mode; int32_t parallel_layers; } mgp{16, 2, 1};
          std::vector<Tensor> ins{tensor(DATA_I32, {16}), tensor(dt, {1, 1, 1}), tensor(dt, {256, 8, 4})};
          std::vector<Tensor> outs{tensor(dt, {256, 16, 4})};
          std::vector<TensorAccessPattern> ip(3), op(1);
          HabanaKernelParams p{};
          std::strcpy(p.guid.name, guid);
          p.inputTensorNr = ins.size();
          p.outputTensorNr = outs.size();
          p.inputTensors = ins.data();
          p.outputTensors = outs.data();
          p.nodeParams.nodeParams = &mgp;
          p.nodeParams.nodeParamsSize = sizeof(mgp);
          HabanaKernelInstantiation inst{};
          inst.inputTensorAccessPattern = ip.data();
          inst.outputTensorAccessPattern = op.data();
          if (instantiate(&p, &inst) != GLUE_INSUFFICIENT_ELF_BUFFER)
            throw std::runtime_error(std::string(guid) + ": mode=2 instantiate failed");
          if (!op[0].sparseAccess || op[0].inputsReusability != 0 || op[0].inputReusabilityBinding != 0)
            throw std::runtime_error(std::string(guid) + ": mode=2 unexpected alias flags");
        }
      }
    }
    dlclose(library);
    std::cout << "generic norm and attention access axes and layouts passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
