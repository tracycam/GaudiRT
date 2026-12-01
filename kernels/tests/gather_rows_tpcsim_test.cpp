// SPDX-License-Identifier: Apache-2.0
// Verify byte and FP32 row gathers with the TPC simulator.
#include <VPEStats.h>
#include <tpc_kernel_lib_interface.h>
#include <tpc_test_core_api.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tpc_lib_api;

namespace {

Tensor make_tensor(TensorDataType dtype,
                   std::initializer_list<uint64_t> sizes) {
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

tpc_tests::TensorDesc2 make_desc(void *data, TensorDataType dtype,
                                 std::initializer_list<uint64_t> sizes) {
  tpc_tests::TensorDesc2 desc{};
  desc.baseAddrUnion.baseAddr = reinterpret_cast<uint64_t>(data);
  desc.paddingValue = 0;
  desc.pref_stride = 0x00ba0000U;
  uint32_t elem_size_type =
      (dtype == DATA_F8_143 || dtype == DATA_F8_152 || dtype == DATA_U8 || dtype == DATA_I8)
          ? 0
          : ((dtype == DATA_BF16 || dtype == DATA_F16) ? 1 : 2);
  std::array<uint64_t, DEF_NUM_DIMS_IN_IRF> full_sizes{1, 1, 1, 1, 1};
  unsigned idx = 0;
  for (uint64_t s : sizes)
    full_sizes.at(idx++) = s;
  uint32_t last_dim = 0;
  for (unsigned d = 0; d < idx; ++d) {
    if (full_sizes[d] > 1)
      last_dim = d;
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
  void *handle = nullptr;
  pfnInstantiateTpcKernel instantiate = nullptr;
  explicit Provider(const char *path) {
    handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!handle)
      throw std::runtime_error(dlerror());
    instantiate = reinterpret_cast<pfnInstantiateTpcKernel>(
        dlsym(handle, "InstantiateTpcKernel"));
    if (!instantiate)
      throw std::runtime_error("missing InstantiateTpcKernel");
  }
  ~Provider() {
    if (handle)
      dlclose(handle);
  }
  void run(const char *guid, std::vector<Tensor> inputs,
           std::vector<Tensor> outputs,
           std::vector<tpc_tests::TensorDesc2> &descs,
           const void *node_params = nullptr,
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
      params.nodeParams.nodeParams = const_cast<void *>(node_params);
      params.nodeParams.nodeParamsSize = node_params_size;
    }
    std::vector<TensorAccessPattern> in_ap(inputs.size()),
        out_ap(outputs.size());
    HabanaKernelInstantiation inst{};
    inst.inputTensorAccessPattern = in_ap.data();
    inst.outputTensorAccessPattern = out_ap.data();
    if (instantiate(&params, &inst) != GLUE_INSUFFICIENT_ELF_BUFFER ||
        !inst.kernel.elfSize)
      throw std::runtime_error(std::string("ELF size query failed for ") +
                               guid);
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

void run_case(const Provider& provider,size_t bytes,bool fp32,const std::vector<int32_t>& ids,
              TensorDataType input_byte=DATA_U8,TensorDataType output_byte=DATA_F8_143){
 constexpr size_t E=48;const size_t width=fp32?bytes/4:bytes;
 std::vector<uint8_t> table(E*bytes),out(ids.size()*bytes,0xa5);
 for(size_t i=0;i<table.size();++i){uint32_t x=uint32_t(i)*0x9e3779b1u;x^=x>>15;table[i]=uint8_t(x);}
 auto copy=ids; auto src=fp32?DATA_F32:input_byte;auto dst=fp32?DATA_F32:output_byte;
 std::vector<tpc_tests::TensorDesc2> d{make_desc(table.data(),src,{width,E}),make_desc(copy.data(),DATA_I32,{ids.size()}),make_desc(out.data(),dst,{width,ids.size()})};
 provider.run(fp32?"gk_gather_rows_f32_v1":"gk_gather_rows_u8_v1",{make_tensor(src,{width,E}),make_tensor(DATA_I32,{ids.size()})},{make_tensor(dst,{width,ids.size()})},d);
 for(size_t i=0;i<ids.size();++i)for(size_t j=0;j<bytes;++j){uint8_t want=ids[i]<0?0xa5:table[size_t(ids[i])*bytes+j];if(out[i*bytes+j]!=want)throw std::runtime_error("first mismatch at "+std::to_string(i*bytes+j)+" got="+std::to_string(out[i*bytes+j])+" expected="+std::to_string(want));}
 std::cout<<"PASS bytes="<<bytes<<" fp32="<<fp32<<" slots="<<ids.size()<<std::endl;
}
} // namespace
int main(int argc,char**argv){try{if(argc!=2)throw std::invalid_argument("bundle required");Provider p(argv[1]);for(auto b:{23592960UL,11796480UL,18432UL,20480UL}){bool f=b<65536;run_case(p,b,f,{47});run_case(p,b,f,{-1});run_case(p,b,f,{47,0});run_case(p,b,f,{47,-1});run_case(p,b,f,{47,-1,0,-1,47,2});run_case(p,b,f,{47,0,21,46,5,1});}run_case(p,65792,false,{47,-1,0,-1,47,2});run_case(p,256,false,{1,0},DATA_I8,DATA_U8);run_case(p,256,false,{1,0},DATA_F8_152,DATA_F8_152);return 0;}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
