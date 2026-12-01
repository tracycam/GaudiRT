// Verify the generic provider exposes only the supported dense primitives.
#include <tpc_kernel_lib_interface.h>

#include <dlfcn.h>
#include <cstring>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  using namespace tpc_lib_api;
  try {
    if (argc != 2) throw std::invalid_argument("expected the provider shared library path");
    void* library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!library) throw std::runtime_error(dlerror());
    using GetGuids = GlueCodeReturn (*)(DeviceId, uint32_t*, GuidInfo*);
    const auto get = reinterpret_cast<GetGuids>(dlsym(library, "GetKernelGuids"));
    if (!get) throw std::runtime_error("GetKernelGuids is missing");
    uint32_t non_g2_count = 1;
    if (get(DEVICE_ID_GAUDI, &non_g2_count, nullptr) != GLUE_SUCCESS || non_g2_count != 0)
      throw std::runtime_error("provider advertised GUIDs for non-Gaudi2 device");
    uint32_t count = 0;
    if (get(DEVICE_ID_GAUDI2, &count, nullptr) != GLUE_SUCCESS || !count)
      throw std::runtime_error("provider count failed");
    std::vector<GuidInfo> guids(count);
    if (get(DEVICE_ID_GAUDI2, &count, guids.data()) != GLUE_SUCCESS)
      throw std::runtime_error("provider enumeration failed");
    using Instantiate = GlueCodeReturn (*)(HabanaKernelParams*, HabanaKernelInstantiation*);
    const auto instantiate = reinterpret_cast<Instantiate>(dlsym(library, "InstantiateTpcKernel"));
    if (!instantiate) throw std::runtime_error("InstantiateTpcKernel is missing");

    const std::set<std::string> dynamic_guids{
        "gk_attn_tile_indices_i32_v1",
        "gk_rank_sum_bf16_v1",
        "gk_rank_sum_f32_v1",
        "gk_rotary_bf16_v1",
        "gk_rotary_pos_bf16_v1",
        "gk_index_put_i64_v1",
    };
    std::set<std::string> names;
    for (const auto& guid : guids) {
      const std::string name(guid.name);
      if (name.rfind("gk_", 0) != 0)
        throw std::runtime_error("unexpected non-gk provider GUID: " + name);
      if (!names.insert(name).second)
        throw std::runtime_error("duplicate provider GUID: " + name);
      if (dynamic_guids.count(name) && (!guid.supportsDynamicShapes || !guid.nameHash.Value))
        throw std::runtime_error(name + " did not advertise dynamic input shapes and nameHash");
      HabanaKernelParams probe{};
      std::strcpy(probe.guid.name, guid.name);
      HabanaKernelInstantiation probe_out{};
      if (instantiate(&probe, &probe_out) == GLUE_NODE_NOT_FOUND)
        throw std::runtime_error(name + " exported by GetKernelGuids but missing in InstantiateTpcKernel");
    }
    for (const auto& req : dynamic_guids) {
      if (!names.count(req))
        throw std::runtime_error("missing required dynamic-shape GUID: " + req);
    }
    {
      HabanaKernelParams unknown{};
      std::strcpy(unknown.guid.name, "gk_nonexistent_kernel_v0");
      HabanaKernelInstantiation unknown_out{};
      if (instantiate(&unknown, &unknown_out) != GLUE_NODE_NOT_FOUND)
        throw std::runtime_error("InstantiateTpcKernel did not reject unknown GUID");
    }
    Tensor inputs[5]{}, outputs[1]{};
    const auto shape = [](Tensor& tensor, TensorDataType type, uint64_t width, uint64_t rows) {
      tensor.geometry.dataType = type;
      tensor.geometry.dims = rows ? 2 : 1;
      tensor.geometry.maxSizes[0] = tensor.geometry.minSizes[0] = width;
      if (rows) tensor.geometry.maxSizes[1] = tensor.geometry.minSizes[1] = rows;
    };
    shape(inputs[2], DATA_I32, 8, 0);
    shape(inputs[3], DATA_I32, 3, 0);
    HabanaKernelParams params{};
    std::strcpy(params.guid.name, "gk_kv_store_head_major_bf16_v1");
    params.inputTensorNr = 5;
    params.inputTensors = inputs;
    params.outputTensorNr = 1;
    params.outputTensors = outputs;
    for (const uint64_t width : {17u, 64u, 128u, 129u, 256u, 512u, 1024u}) {
      const uint64_t d = (width == 64u) ? 64u : (width % 256u == 0 ? 256u : 128u);
      shape(inputs[0], DATA_BF16, width, 8);
      shape(inputs[1], DATA_BF16, width, 8);
      shape(inputs[4], DATA_BF16, d, 32 * std::max<uint64_t>(1, width / d));
      shape(outputs[0], DATA_BF16, d, 32 * std::max<uint64_t>(1, width / d));
      TensorAccessPattern in_patterns[5]{}, out_patterns[1]{};
      HabanaKernelInstantiation instance{};
      instance.inputTensorAccessPattern = in_patterns;
      instance.outputTensorAccessPattern = out_patterns;
      const auto status = instantiate(&params, &instance);
      if (width % d) {
        if (status != GLUE_INCOMPATIBLE_INPUT_SIZE)
          throw std::runtime_error("KV store accepted a non-aligned width");
        continue;
      }
      if (status != GLUE_INSUFFICIENT_ELF_BUFFER || !instance.kernel.elfSize ||
          instance.indexSpaceRank != 4 || instance.indexSpaceGeometry[0] != width / d ||
          instance.indexSpaceGeometry[1] != 8)
        throw std::runtime_error("KV store rejected an aligned width or mapped it incorrectly");
      std::vector<uint8_t> elf(instance.kernel.elfSize);
      instance.kernel.kernelElf = elf.data();
      if (instantiate(&params, &instance) != GLUE_SUCCESS)
        throw std::runtime_error("KV store ELF instantiation failed");
    }
    {
      Tensor in[4]{}, out[3]{};
      shape(in[0], DATA_F32, 65, 48);
      shape(in[1], DATA_F32, 65, 0);
      shape(in[2], DATA_F32, 3, 0);
      shape(in[3], DATA_F32, 24, 0);
      shape(out[0], DATA_F32, 65, 4);
      shape(out[1], DATA_F32, 65, 4);
      shape(out[2], DATA_F32, 65, 16);
      HabanaKernelParams hc{};
      std::strcpy(hc.guid.name, "gk_hc_split_sinkhorn_f32_v1");
      hc.inputTensorNr = 4; hc.inputTensors = in;
      hc.outputTensorNr = 3; hc.outputTensors = out;
      TensorAccessPattern ip[4]{}, op[3]{};
      HabanaKernelInstantiation instance{};
      instance.inputTensorAccessPattern = ip; instance.outputTensorAccessPattern = op;
      if (instantiate(&hc, &instance) != GLUE_INSUFFICIENT_ELF_BUFFER ||
          instance.indexSpaceGeometry[0] != 2 || !instance.kernel.elfSize)
        throw std::runtime_error("HC split rejected valid contract");
      shape(in[0], DATA_F32, 65, 24);
      if (instantiate(&hc, &instance) != GLUE_INCOMPATIBLE_INPUT_SIZE)
        throw std::runtime_error("HC split accepted obsolete 24-channel input");
      shape(in[0], DATA_F32, 65, 48);
      shape(out[2], DATA_F32, 65, 15);
      if (instantiate(&hc, &instance) != GLUE_INCOMPATIBLE_INPUT_SIZE)
        throw std::runtime_error("HC split accepted invalid comb shape");
      shape(out[2], DATA_F32, 65, 16);
      in[0].geometry.dataType = DATA_BF16;
      if (instantiate(&hc, &instance) != GLUE_INCOMPATIBLE_INPUT_SIZE)
        throw std::runtime_error("HC split accepted invalid dtype");
    }
    {
      Tensor in[4]{}, out[3]{}; TensorAccessPattern ip[4]{}, op[3]{};
      HabanaKernelParams hc{}; hc.inputTensors = in; hc.outputTensors = out;
      HabanaKernelInstantiation instance{}; instance.inputTensorAccessPattern = ip; instance.outputTensorAccessPattern = op;
      std::strcpy(hc.guid.name, "gk_hc_pre_bf16_v1"); hc.inputTensorNr = 2; hc.outputTensorNr = 2;
      shape(in[0], DATA_BF16, 20480, 65); shape(in[1], DATA_F32, 65, 4);
      shape(out[0], DATA_BF16, 5120, 65); shape(out[1], DATA_F32, 65, 0);
      if (instantiate(&hc, &instance) != GLUE_INSUFFICIENT_ELF_BUFFER || instance.indexSpaceGeometry[0] != 2)
        throw std::runtime_error("HC pre rejected valid contract");
      shape(in[0], DATA_BF16, 1024, 65); shape(out[0], DATA_BF16, 256, 65);
      instance.kernel.elfSize = 0;
      if (instantiate(&hc, &instance) != GLUE_INSUFFICIENT_ELF_BUFFER || instance.indexSpaceGeometry[0] != 2)
        throw std::runtime_error("HC pre rejected parameterized width 256");
      shape(in[0], DATA_BF16, 768, 65); shape(out[0], DATA_BF16, 192, 65);
      if (instantiate(&hc, &instance) != GLUE_INCOMPATIBLE_INPUT_SIZE)
        throw std::runtime_error("HC pre accepted unaligned width 192");
      shape(in[0], DATA_BF16, 20479, 65); shape(out[0], DATA_BF16, 5120, 65);
      if (instantiate(&hc, &instance) != GLUE_INCOMPATIBLE_INPUT_SIZE)
        throw std::runtime_error("HC pre accepted invalid stream shape");
      std::strcpy(hc.guid.name, "gk_hc_post_bf16_v1"); hc.inputTensorNr = 4; hc.outputTensorNr = 1;
      shape(in[0], DATA_BF16, 5120, 65); shape(in[1], DATA_BF16, 20480, 65);
      shape(in[2], DATA_F32, 65, 4); shape(in[3], DATA_F32, 65, 16); shape(out[0], DATA_BF16, 20480, 65);
      instance.kernel.elfSize = 0;
      if (instantiate(&hc, &instance) != GLUE_INSUFFICIENT_ELF_BUFFER || instance.indexSpaceGeometry[0] != 65)
        throw std::runtime_error("HC post rejected valid contract");
      shape(in[3], DATA_F32, 65, 15);
      if (instantiate(&hc, &instance) != GLUE_INCOMPATIBLE_INPUT_SIZE)
        throw std::runtime_error("HC post accepted invalid comb shape");
    }
    {
      struct GateParams { float epsilon, clamp_value, inv_sqrt_dim; } params{1e-20f, 1e-6f, 0.014f};
      Tensor in[3]{}, out[2]{};
      TensorAccessPattern ip[3]{}, op[3]{};
      HabanaKernelParams p{};
      HabanaKernelInstantiation instance{};
      p.inputTensors = in; p.outputTensors = out;
      p.inputTensorNr = 3; p.outputTensorNr = 2;
      instance.inputTensorAccessPattern = ip; instance.outputTensorAccessPattern = op;
      std::strcpy(p.guid.name, "gk_engram_gate_bf16_v1");
      const auto d3 = [&](Tensor& x, TensorDataType type, uint64_t a, uint64_t b, uint64_t c) {
        shape(x, type, a, b); x.geometry.dims = 3;
        x.geometry.minSizes[2] = x.geometry.maxSizes[2] = c;
      };
      shape(in[0], DATA_BF16, 5120, 4); in[0].geometry.dims = 3;
      in[0].geometry.minSizes[2] = in[0].geometry.maxSizes[2] = 7;
      shape(in[1], DATA_BF16, 25600, 7);
      shape(in[2], DATA_F32, 5120, 4);
      d3(out[0], DATA_F32, 64, 4, 7);
      shape(out[1], DATA_BF16, 5120, 4); out[1].geometry.dims = 3;
      out[1].geometry.minSizes[2] = out[1].geometry.maxSizes[2] = 7;
      p.nodeParams.nodeParams = &params; p.nodeParams.nodeParamsSize = sizeof(params);
      if (instantiate(&p, &instance) != GLUE_INSUFFICIENT_ELF_BUFFER || instance.indexSpaceGeometry[0] != 7 ||
          instance.indexSpaceGeometry[1] != 4)
        throw std::runtime_error("engram gate rejected valid contract");
      p.nodeParams.nodeParamsSize = sizeof(float);
      if (instantiate(&p, &instance) != GLUE_UNSUPPORTED_LAYER_CONFIGURATION)
        throw std::runtime_error("engram gate accepted truncated params");
      p.nodeParams.nodeParamsSize = sizeof(params);
      in[1].geometry.maxSizes[0] = in[1].geometry.minSizes[0] = 20480;
      if (instantiate(&p, &instance) != GLUE_INCOMPATIBLE_INPUT_SIZE)
        throw std::runtime_error("engram gate accepted a short wkv row");
      in[1].geometry.maxSizes[0] = in[1].geometry.minSizes[0] = 25600;
      out[0].geometry.maxSizes[0] = out[0].geometry.minSizes[0] = 32;
      if (instantiate(&p, &instance) != GLUE_INCOMPATIBLE_INPUT_SIZE)
        throw std::runtime_error("engram gate accepted an unpadded gate row");
      out[0].geometry.maxSizes[0] = out[0].geometry.minSizes[0] = 64;
      d3(in[0], DATA_BF16, 256, 4, 7); shape(in[1], DATA_BF16, 1280, 7);
      shape(in[2], DATA_F32, 256, 4); d3(out[1], DATA_BF16, 256, 4, 7);
      instance.kernel.elfSize = 0;
      if (instantiate(&p, &instance) != GLUE_INSUFFICIENT_ELF_BUFFER)
        throw std::runtime_error("engram gate rejected parameterized width 256");
      d3(in[0], DATA_BF16, 192, 4, 7); shape(in[1], DATA_BF16, 960, 7);
      shape(in[2], DATA_F32, 192, 4); d3(out[1], DATA_BF16, 192, 4, 7);
      if (instantiate(&p, &instance) != GLUE_INCOMPATIBLE_INPUT_SIZE)
        throw std::runtime_error("engram gate accepted unaligned width 192");
    }
    {
    std::strcpy(params.guid.name, "gk_attn_sink_softmax_bf16_v1");
    params.inputTensorNr = 3;
    float scale = 0.0441941738f;
    params.nodeParams.nodeParams = &scale;
    params.nodeParams.nodeParamsSize = sizeof(scale);
    shape(inputs[0], DATA_F32, 640, 64);
    inputs[0].geometry.dims = 3;
    inputs[0].geometry.maxSizes[2] = inputs[0].geometry.minSizes[2] = 8;
    shape(inputs[1], DATA_I32, 640, 8);
    shape(inputs[2], DATA_F32, 64, 0);
    outputs[0] = inputs[0];
    outputs[0].geometry.dataType = DATA_BF16;
    TensorAccessPattern in_patterns[3]{}, out_patterns[1]{};
    HabanaKernelInstantiation instance{};
    instance.inputTensorAccessPattern = in_patterns;
    instance.outputTensorAccessPattern = out_patterns;
    if (instantiate(&params, &instance) != GLUE_INSUFFICIENT_ELF_BUFFER ||
        instance.indexSpaceGeometry[0] != 64 || instance.indexSpaceGeometry[1] != 8)
      throw std::runtime_error("sink softmax valid shape rejected");
    inputs[0].geometry.maxSizes[0] = inputs[0].geometry.minSizes[0] = 128;
    inputs[1].geometry.maxSizes[0] = inputs[1].geometry.minSizes[0] = 128;
    outputs[0].geometry.maxSizes[0] = outputs[0].geometry.minSizes[0] = 128;
    instance.kernel.elfSize = 0;
    if (instantiate(&params, &instance) != GLUE_INSUFFICIENT_ELF_BUFFER)
      throw std::runtime_error("sink softmax rejected 128 keys");
    // Parameterized keys and heads
    inputs[0].geometry.maxSizes[0] = inputs[0].geometry.minSizes[0] = 256;
    inputs[0].geometry.maxSizes[1] = inputs[0].geometry.minSizes[1] = 16;
    inputs[1].geometry.maxSizes[0] = inputs[1].geometry.minSizes[0] = 256;
    inputs[2].geometry.maxSizes[0] = inputs[2].geometry.minSizes[0] = 16;
    outputs[0] = inputs[0]; outputs[0].geometry.dataType = DATA_BF16;
    instance.kernel.elfSize = 0;
    if (instantiate(&params, &instance) != GLUE_INSUFFICIENT_ELF_BUFFER ||
        instance.indexSpaceGeometry[0] != 16 || instance.indexSpaceGeometry[1] != 8)
      throw std::runtime_error("sink softmax rejected parameterized (256, 16)");
    inputs[0].geometry.maxSizes[0] = inputs[0].geometry.minSizes[0] = 192;
    inputs[1].geometry.maxSizes[0] = inputs[1].geometry.minSizes[0] = 192;
    outputs[0].geometry.maxSizes[0] = outputs[0].geometry.minSizes[0] = 192;
    if (instantiate(&params, &instance) != GLUE_INCOMPATIBLE_INPUT_SIZE)
      throw std::runtime_error("sink softmax accepted unaligned 192 keys");
    inputs[0].geometry.maxSizes[0] = inputs[0].geometry.minSizes[0] = 640;
    inputs[0].geometry.maxSizes[1] = inputs[0].geometry.minSizes[1] = 64;
    inputs[1].geometry.maxSizes[0] = inputs[1].geometry.minSizes[0] = 640;
    inputs[2].geometry.maxSizes[0] = inputs[2].geometry.minSizes[0] = 64;
    outputs[0] = inputs[0]; outputs[0].geometry.dataType = DATA_BF16;
    inputs[1].geometry.maxSizes[0] = 639;
    if (instantiate(&params, &instance) != GLUE_INCOMPATIBLE_INPUT_SIZE)
      throw std::runtime_error("sink softmax accepted invalid index shape");
    inputs[1].geometry.maxSizes[0] = 640;
    inputs[0].geometry.dataType = DATA_BF16;
    if (instantiate(&params, &instance) != GLUE_INCOMPATIBLE_INPUT_SIZE)
      throw std::runtime_error("sink softmax accepted invalid score dtype");
    inputs[0].geometry.dataType = DATA_F32;
    scale = 0.f;
    if (instantiate(&params, &instance) != GLUE_UNSUPPORTED_LAYER_CONFIGURATION)
      throw std::runtime_error("sink softmax accepted invalid scale");
    }
    {
      Tensor in[5]{},out[3]{};TensorAccessPattern ia[5]{},oa[3]{};
      HabanaKernelParams p{};HabanaKernelInstantiation instance{};int32_t config[2]{17,401};
      std::strcpy(p.guid.name,"gk_window_keys_bf16_v1");p.inputTensorNr=5;p.outputTensorNr=3;
      p.inputTensors=in;p.outputTensors=out;p.nodeParams.nodeParams=config;p.nodeParams.nodeParamsSize=sizeof(config);
      shape(in[0],DATA_BF16,512,8);for(int i=1;i<=3;++i)shape(in[i],DATA_I32,8,0);shape(in[4],DATA_BF16,512,1024);
      shape(out[0],DATA_BF16,512,1024);shape(out[1],DATA_I32,128,8);shape(out[2],DATA_I32,128,8);
      instance.inputTensorAccessPattern=ia;instance.outputTensorAccessPattern=oa;
      if(instantiate(&p,&instance)!=GLUE_INSUFFICIENT_ELF_BUFFER || instance.indexSpaceGeometry[0]!=8 ||
         oa[0].inputsReusability!=(1u<<4) || !oa[0].inputReusabilityBinding || !oa[0].sparseAccess)
        throw std::runtime_error("window keys valid shape/reuse rejected");
      // Parameterized key_width and window
      shape(in[0],DATA_BF16,256,8);shape(in[4],DATA_BF16,256,1024);shape(out[0],DATA_BF16,256,1024);
      shape(out[1],DATA_I32,64,8);shape(out[2],DATA_I32,64,8);
      instance.kernel.elfSize=0;
      if(instantiate(&p,&instance)!=GLUE_INSUFFICIENT_ELF_BUFFER)
        throw std::runtime_error("window keys rejected parameterized (256, 64)");
      shape(out[1],DATA_I32,192,8);shape(out[2],DATA_I32,192,8);
      if(instantiate(&p,&instance)!=GLUE_INCOMPATIBLE_INPUT_SIZE)
        throw std::runtime_error("window keys accepted non-power-of-two window 192");
      shape(out[1],DATA_I32,128,8);shape(out[2],DATA_I32,128,8);
      shape(in[0],DATA_BF16,192,8);shape(in[4],DATA_BF16,192,1024);shape(out[0],DATA_BF16,192,1024);
      if(instantiate(&p,&instance)!=GLUE_INCOMPATIBLE_INPUT_SIZE)
        throw std::runtime_error("window keys accepted unaligned key_width 192");
      shape(in[0],DATA_BF16,512,8);shape(in[4],DATA_BF16,512,1024);shape(out[0],DATA_BF16,512,1024);
      out[1].geometry.maxSizes[0]=127;
      if(instantiate(&p,&instance)!=GLUE_INCOMPATIBLE_INPUT_SIZE)
        throw std::runtime_error("window keys accepted invalid index width");
    }
    {
      // Parameterized rope_tail_bf16 contract (legacy 8B and explicit 12B params)
      Tensor in[3]{}, out[1]{}; TensorAccessPattern ia[3]{}, oa[1]{};
      HabanaKernelParams p{}; HabanaKernelInstantiation instance{};
      std::strcpy(p.guid.name, "gk_rope_tail_bf16_v1");
      p.inputTensorNr = 3; p.outputTensorNr = 1; p.inputTensors = in; p.outputTensors = out;
      instance.inputTensorAccessPattern = ia; instance.outputTensorAccessPattern = oa;
      auto d4 = [](Tensor& t, uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
        t.geometry.dataType = DATA_BF16; t.geometry.dims = 4;
        t.geometry.minSizes[0] = t.geometry.maxSizes[0] = a;
        t.geometry.minSizes[1] = t.geometry.maxSizes[1] = b;
        t.geometry.minSizes[2] = t.geometry.maxSizes[2] = c;
        t.geometry.minSizes[3] = t.geometry.maxSizes[3] = d;
      };
      int32_t rp[3]{0, 0, 192};
      p.nodeParams.nodeParams = rp; p.nodeParams.nodeParamsSize = 8;
      d4(in[0], 256, 4, 2, 3); shape(in[1], DATA_I32, 3, 0); shape(in[2], DATA_F32, 128, 64); d4(out[0], 256, 4, 2, 3);
      if (instantiate(&p, &instance) != GLUE_INSUFFICIENT_ELF_BUFFER || instance.kernel.paramsNr != 3)
        throw std::runtime_error("rope_tail rejected parameterized 8B width=256");
      p.nodeParams.nodeParamsSize = 12;
      d4(in[0], 512, 4, 2, 3); shape(in[2], DATA_F32, 256, 64); d4(out[0], 512, 4, 2, 3);
      instance.kernel.elfSize = 0;
      if (instantiate(&p, &instance) != GLUE_INSUFFICIENT_ELF_BUFFER)
        throw std::runtime_error("rope_tail rejected 12B width=512 rope_dim=192");
      rp[2] = 63;
      if (instantiate(&p, &instance) != GLUE_UNSUPPORTED_LAYER_CONFIGURATION)
        throw std::runtime_error("rope_tail accepted odd rope_dim");
      rp[2] = 64; p.nodeParams.nodeParamsSize = 8;
      d4(in[0], 192, 4, 2, 3); shape(in[2], DATA_F32, 128, 64); d4(out[0], 192, 4, 2, 3);
      if (instantiate(&p, &instance) != GLUE_INCOMPATIBLE_INPUT_SIZE)
        throw std::runtime_error("rope_tail accepted unaligned width 192");
    }
    {
      // Parameterized indexer_score_bf16 contract
      Tensor in[3]{}, out[1]{}; TensorAccessPattern ia[3]{}, oa[1]{};
      HabanaKernelParams p{}; HabanaKernelInstantiation instance{};
      std::strcpy(p.guid.name, "gk_indexer_score_bf16_v1");
      p.inputTensorNr = 3; p.outputTensorNr = 1; p.inputTensors = in; p.outputTensors = out;
      instance.inputTensorAccessPattern = ia; instance.outputTensorAccessPattern = oa;
      auto d3 = [&](Tensor& x, TensorDataType type, uint64_t a, uint64_t b, uint64_t c) {
        shape(x, type, a, b); x.geometry.dims = 3;
        x.geometry.minSizes[2] = x.geometry.maxSizes[2] = c;
      };
      d3(in[0], DATA_BF16, 257, 16, 4); shape(in[1], DATA_BF16, 16, 4);
      shape(in[2], DATA_I32, 4, 0); shape(out[0], DATA_BF16, 384, 4);
      if (instantiate(&p, &instance) != GLUE_INSUFFICIENT_ELF_BUFFER ||
          instance.indexSpaceGeometry[0] != 3 || instance.indexSpaceGeometry[1] != 4)
        throw std::runtime_error("indexer_score rejected parameterized H=16");
      shape(in[1], DATA_BF16, 32, 4);
      if (instantiate(&p, &instance) != GLUE_INCOMPATIBLE_INPUT_SIZE)
        throw std::runtime_error("indexer_score accepted mismatched weight heads");
    }
    dlclose(library);
    std::cout << "generic provider GUIDs and KV store width contract passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
