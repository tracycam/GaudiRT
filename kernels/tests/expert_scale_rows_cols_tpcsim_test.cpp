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
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tpc_lib_api;

namespace {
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

uint16_t bf16(float x){auto b=std::bit_cast<uint32_t>(x);return uint16_t((b+0x7fff+((b>>16)&1))>>16);}
void run(const Provider&p,unsigned n,unsigned t,unsigned groups,bool row_grouped){
 std::mt19937 rng(n+t+groups+row_grouped);std::normal_distribution<float> dist;std::vector<float>x(size_t(n)*t*groups),rs(size_t(64)*t*(row_grouped?groups:1)),cs(size_t(n)*groups);std::vector<uint16_t> y(x.size(),0x7fc1);
 for(auto&v:x)v=dist(rng);for(auto&v:rs)v=std::ldexp(1.f,int(rng()%11)-5);for(size_t i=0;i<rs.size()/64;++i)std::fill_n(rs.data()+i*64,64,rs[i*64]);for(auto&v:cs)v=std::ldexp(1.f,int(rng()%11)-5);
 auto input=make_tensor(DATA_F32,{n,t,groups}),col=make_tensor(DATA_F32,{n,groups}),out=make_tensor(DATA_BF16,{n,t,groups});
 auto row=row_grouped?make_tensor(DATA_F32,{64,t,groups}):make_tensor(DATA_F32,{64,t});
 std::vector<tpc_tests::TensorDesc2>d{make_desc(x.data(),DATA_F32,{n,t,groups}),row_grouped?make_desc(rs.data(),DATA_F32,{64,t,groups}):make_desc(rs.data(),DATA_F32,{64,t}),make_desc(cs.data(),DATA_F32,{n,groups}),make_desc(y.data(),DATA_BF16,{n,t,groups})};
 p.run("gk_scale_rows_cols_bf16_v1",{input,row,col},{out},d);
 for(unsigned g=0;g<groups;++g)for(unsigned r=0;r<t;++r)for(unsigned c=0;c<n;++c){size_t i=(size_t(g)*t+r)*n+c;float v=(x[i]*rs[(size_t(row_grouped?g:0)*t+r)*64])*cs[size_t(g)*n+c];auto exp=bf16(v);if(y[i]!=exp)throw std::runtime_error("first mismatch="+std::to_string(i)+" actual="+std::to_string(y[i])+" expected="+std::to_string(exp));}
 std::cout<<"PASS n="<<n<<" t="<<t<<" groups="<<groups<<" row_grouped="<<row_grouped<<std::endl;
}
} // namespace
int main(int argc,char**argv){try{if(argc!=2)throw std::invalid_argument("bundle required");Provider p(argv[1]);for(bool rg:{false,true}){run(p,4608,1,6,rg);run(p,5120,3,4,rg);}return 0;}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
