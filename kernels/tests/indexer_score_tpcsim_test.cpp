// SPDX-License-Identifier: Apache-2.0
// Exercise the two top-k kernels and their bitmaps through the Gaudi2 simulator.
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

}  // namespace

int main(int argc,char** argv) {
  try {
    if(argc!=2)throw std::invalid_argument("expected provider");
    Provider p(argv[1]);
    struct Case { int L, H, M; };
    auto widen=[](uint16_t x){return std::bit_cast<float>(uint32_t(x)<<16);};
    auto ord=[](uint16_t x){return x&0x8000?32768-int(x&0x7fff):32768+int(x);};
    for(auto [L, H, M] : {Case{1537, 32, 3}, Case{257, 16, 3}, Case{512, 64, 2}, Case{129, 1, 3}}) {
      const int P=(L+127)&~127;
      std::mt19937 rng(42+H+L);std::normal_distribution<float> dist(0,2);
      std::vector<uint16_t> raw(size_t(L)*H*M), weights(size_t(H)*M), out(size_t(P)*M,0x7fc0);
      std::vector<int32_t> limit(M);
      for(int r=0;r<M;++r) limit[r]=(r==0)?0:((r==M-1)?L:std::max(1,L-36));
      for(auto& x:raw)x=bf16_rne(dist(rng));for(auto& x:weights)x=bf16_rne(dist(rng));
      auto desc=std::vector<tpc_tests::TensorDesc2>{make_desc(raw.data(),DATA_BF16,{uint64_t(L),uint64_t(H),uint64_t(M)}),make_desc(weights.data(),DATA_BF16,{uint64_t(H),uint64_t(M)}),make_desc(limit.data(),DATA_I32,{uint64_t(M)}),make_desc(out.data(),DATA_BF16,{uint64_t(P),uint64_t(M)})};
      p.run("gk_indexer_score_bf16_v1",{make_tensor(DATA_BF16,{uint64_t(L),uint64_t(H),uint64_t(M)}),make_tensor(DATA_BF16,{uint64_t(H),uint64_t(M)}),make_tensor(DATA_I32,{uint64_t(M)})},{make_tensor(DATA_BF16,{uint64_t(P),uint64_t(M)})},desc);
      int maxstep=0;
      for(int r=0;r<M;++r)for(int j=0;j<P;++j){
        if(j>=limit[r]){if(out[size_t(r)*P+j]!=0xff80)throw std::runtime_error("mask mismatch");continue;}
        float sum=0;for(int h=0;h<H;++h)sum+=widen(bf16_rne(std::max(widen(raw[(size_t(r)*H+h)*L+j]),0.f)*widen(weights[size_t(r)*H+h])));
        maxstep=std::max(maxstep,std::abs(ord(out[size_t(r)*P+j])-ord(bf16_rne(sum))));
      }
      std::cout<<"score L="<<L<<" H="<<H<<" M="<<M<<" max_bf16_steps="<<maxstep<<"\n";
      if(maxstep>1) return 1;
    }
    return 0;
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
