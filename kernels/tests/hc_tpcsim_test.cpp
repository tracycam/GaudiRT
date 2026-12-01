// SPDX-License-Identifier: Apache-2.0
// Simulator smoke test for the production hyper-connection kernels.
#include <VPEStats.h>
#include <tpc_kernel_lib_interface.h>
#include <tpc_test_core_api.h>

#include <dlfcn.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tpc_lib_api;

namespace {

uint16_t bf16_rne(float v) {
  if (v == 0.0f) return 0x0000U;
  const uint32_t bits = std::bit_cast<uint32_t>(v);
  if ((bits & 0x7fffffffU) > 0x7f800000U) return 0x7fc0U;
  return static_cast<uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

Tensor make_tensor(TensorDataType dtype, std::initializer_list<uint64_t> sizes) {
  Tensor t{};
  t.geometry.dataType = dtype;
  t.geometry.dims = sizes.size();
  unsigned d = 0;
  for (uint64_t s : sizes) {
    t.geometry.minSizes[d] = t.geometry.maxSizes[d] = s;
    ++d;
  }
  for (unsigned i = d; i < MAX_TENSOR_DIM; ++i) {
    t.geometry.minSizes[i] = t.geometry.maxSizes[i] = 1;
  }
  return t;
}

tpc_tests::TensorDesc2 make_desc(void* data, TensorDataType dtype,
                                 std::initializer_list<uint64_t> sizes) {
  tpc_tests::TensorDesc2 desc{};
  desc.baseAddrUnion.baseAddr = reinterpret_cast<uint64_t>(data);
  desc.paddingValue = 0;
  desc.pref_stride = 0x00ba0000U;
  uint32_t elem_size_type =
      dtype == DATA_F8_143 ? 0 : ((dtype == DATA_BF16 || dtype == DATA_F16) ? 1 : 2);
  std::array<uint64_t, DEF_NUM_DIMS_IN_IRF> full_sizes{1, 1, 1, 1, 1};
  unsigned idx = 0;
  for (uint64_t s : sizes) full_sizes.at(idx++) = s;
  uint32_t last_dim = 0;
  for (unsigned d = 0; d < idx; ++d) {
    if (full_sizes[d] > 1) last_dim = d;
  }
  uint64_t stride = 1;
  for (unsigned d = 0; d < DEF_NUM_DIMS_IN_IRF; ++d) {
    desc.dimDescriptors[d].size = static_cast<uint32_t>(full_sizes[d]);
    desc.dimDescriptors[d].stride = static_cast<uint32_t>(stride);
    desc.size_stride_high[d] =
        static_cast<uint32_t>(((full_sizes[d] >> 32) & 0xfffULL) << 16) |
        static_cast<uint32_t>((stride >> 32) & 0xfffULL);
    stride *= full_sizes[d];
  }
  desc.configuration = (last_dim << 16) | 0x1f00U | elem_size_type;
  return desc;
}

struct Provider {
  void* handle = nullptr;
  pfnInstantiateTpcKernel instantiate = nullptr;
  explicit Provider(const char* path) {
    handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) throw std::runtime_error(dlerror());
    instantiate = reinterpret_cast<pfnInstantiateTpcKernel>(dlsym(handle, "InstantiateTpcKernel"));
    if (!instantiate) throw std::runtime_error("missing InstantiateTpcKernel");
  }
  ~Provider() {
    if (handle) dlclose(handle);
  }
  void run(const char* guid, std::vector<Tensor> inputs, std::vector<Tensor> outputs,
           std::vector<tpc_tests::TensorDesc2>& descs, const void* node_params = nullptr,
           uint32_t node_params_size = 0) const {
    HabanaKernelParams params{};
    params.deviceId = DEVICE_ID_GAUDI2;
    params.apiVersion = 1;
    std::strcpy(params.guid.name, guid);
    params.inputTensorNr = inputs.size();
    params.outputTensorNr = outputs.size();
    params.inputTensors = inputs.data();
    params.outputTensors = outputs.data();
    if (node_params && node_params_size) {
      params.nodeParams.nodeParams = const_cast<void*>(node_params);
      params.nodeParams.nodeParamsSize = node_params_size;
    }
    std::vector<TensorAccessPattern> in_ap(inputs.size()), out_ap(outputs.size());
    HabanaKernelInstantiation inst{};
    inst.inputTensorAccessPattern = in_ap.data();
    inst.outputTensorAccessPattern = out_ap.data();
    if (instantiate(&params, &inst) != GLUE_INSUFFICIENT_ELF_BUFFER || !inst.kernel.elfSize)
      throw std::runtime_error(std::string("ELF size query failed for ") + guid);
    std::vector<uint8_t> elf(inst.kernel.elfSize);
    inst.kernel.kernelElf = elf.data();
    if (instantiate(&params, &inst) != GLUE_SUCCESS)
      throw std::runtime_error(std::string("Instantiation failed for ") + guid);
    VPEStats stats{};
    const unsigned cycles = tpc_tests::RunSimulation(
        params, inst, descs, stats, tpc_tests::e_accessPatternDefaultMode);
    if (cycles == 0 || stats.instructionsExecuted == 0)
      throw std::runtime_error(std::string("RunSimulation failed for ") + guid);
  }
};


} // namespace
int main(int argc,char** argv) {
  try {
    if(argc!=2) throw std::runtime_error("expected bundle");
    Provider p(argv[1]);
    for(const uint64_t D : {256ULL, 5120ULL}) {
      constexpr uint64_t T=1;
      const uint64_t K=4*D;
      std::vector<uint16_t> x(K,bf16_rne(0.125f)),sub(D,bf16_rne(0.25f)),y(D,0x7fc0),o(K,0x7fc0);
      std::vector<float> incoming{1,0,0,0},ms(1,NAN),raw(48,0),scale(3,1),base(24,0),pre(4,NAN),post(4,NAN),comb(16,NAN);
      auto dp=std::vector<tpc_tests::TensorDesc2>{make_desc(x.data(),DATA_BF16,{K,T}),make_desc(incoming.data(),DATA_F32,{T,4}),make_desc(y.data(),DATA_BF16,{D,T}),make_desc(ms.data(),DATA_F32,{T})};
      p.run("gk_hc_pre_bf16_v1",{make_tensor(DATA_BF16,{K,T}),make_tensor(DATA_F32,{T,4})},{make_tensor(DATA_BF16,{D,T}),make_tensor(DATA_F32,{T})},dp);
      if(ms[0]!=0.015625f || std::any_of(y.begin(),y.end(),[](auto v){return v!=bf16_rne(0.125f);}))throw std::runtime_error("pre mismatch");
      auto ds=std::vector<tpc_tests::TensorDesc2>{make_desc(raw.data(),DATA_F32,{T,48}),make_desc(ms.data(),DATA_F32,{T}),make_desc(scale.data(),DATA_F32,{3}),make_desc(base.data(),DATA_F32,{24}),make_desc(pre.data(),DATA_F32,{T,4}),make_desc(post.data(),DATA_F32,{T,4}),make_desc(comb.data(),DATA_F32,{T,16})};
      p.run("gk_hc_split_sinkhorn_f32_v1",{make_tensor(DATA_F32,{T,48}),make_tensor(DATA_F32,{T}),make_tensor(DATA_F32,{3}),make_tensor(DATA_F32,{24})},{make_tensor(DATA_F32,{T,4}),make_tensor(DATA_F32,{T,4}),make_tensor(DATA_F32,{T,16})},ds);
      for(auto v:pre)if(std::abs(v-0.500001f)>1e-6f)throw std::runtime_error("split pre mismatch");
      for(auto v:post)if(std::abs(v-1.f)>1e-6f)throw std::runtime_error("split post mismatch");
      for(auto v:comb)if(std::abs(v-0.25f)>1e-6f)throw std::runtime_error("split comb mismatch");
      std::fill(post.begin(),post.end(),0.f);std::fill(comb.begin(),comb.end(),0.f);for(int i=0;i<4;++i)comb[i*4+i]=1;
      auto dq=std::vector<tpc_tests::TensorDesc2>{make_desc(sub.data(),DATA_BF16,{D,T}),make_desc(x.data(),DATA_BF16,{K,T}),make_desc(post.data(),DATA_F32,{T,4}),make_desc(comb.data(),DATA_F32,{T,16}),make_desc(o.data(),DATA_BF16,{K,T})};
      p.run("gk_hc_post_bf16_v1",{make_tensor(DATA_BF16,{D,T}),make_tensor(DATA_BF16,{K,T}),make_tensor(DATA_F32,{T,4}),make_tensor(DATA_F32,{T,16})},{make_tensor(DATA_BF16,{K,T})},dq);
      if(o!=x)throw std::runtime_error("post mismatch");
    }
    std::cout<<"hc simulator passed\n";return 0;
  } catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
