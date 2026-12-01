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

float widen(uint16_t x) { return std::bit_cast<float>(uint32_t(x)<<16); }
uint16_t bf16(float x) { auto b=std::bit_cast<uint32_t>(x); return uint16_t((b+0x7fff+((b>>16)&1))>>16); }
void test(const Provider& provider,unsigned width,unsigned rope_dim,unsigned h,unsigned groups,unsigned rows,bool inverse,bool grouped,bool pass_rope_dim=false) {
  const unsigned table_width=(rope_dim+127u)&~127u;
  const unsigned skip_pairs=(table_width-rope_dim)/2u;
  const unsigned rope_start=width-rope_dim;
  const size_t count=size_t(width)*h*groups*rows;
  std::mt19937 rng(1921+width+rope_dim+h+rows);std::normal_distribution<float> dist;
  std::vector<uint16_t> x(count),y(count,0x7fc1),expected(count);
  for(auto& v:x)v=bf16(dist(rng));
  std::vector<int32_t> positions(rows);std::vector<float> table(size_t(table_width)*79,0.f);
  const unsigned rope_pairs=rope_dim/2u;
  for(unsigned p=0;p<79;++p) for(unsigned i=0;i<rope_pairs;++i) {
    float angle=float(p)*std::pow(10000.f,-float(i)/float(rope_pairs));
    const unsigned slot=skip_pairs+i;
    const unsigned chunk=slot/64u, lane=slot%64u;
    table[size_t(p)*table_width+chunk*128u+lane]=std::cos(angle);
    table[size_t(p)*table_width+chunk*128u+64u+lane]=std::sin(angle);
  }
  for(unsigned r=0;r<rows;++r)positions[r]=r?64+r:0;
  for(unsigned r=0;r<rows;++r)for(unsigned g=0;g<groups;++g)for(unsigned j=0;j<h;++j) {
    size_t a=((size_t(r)*groups+g)*h+j)*width;
    size_t b=(grouped?((size_t(g)*rows+r)*h+j):((size_t(r)*groups+g)*h+j))*width;
    std::copy_n(x.data()+a,width,expected.data()+b);
    for(unsigned i=0;i<rope_pairs;++i) {
      const unsigned slot=skip_pairs+i;
      const unsigned chunk=slot/64u, lane=slot%64u;
      float e=widen(x[a+rope_start+2*i]),o=widen(x[a+rope_start+2*i+1]);
      float c=table[size_t(positions[r])*table_width+chunk*128u+lane];
      float s=table[size_t(positions[r])*table_width+chunk*128u+64u+lane]*(inverse?-1.f:1.f);
      expected[b+rope_start+2*i]=bf16(e*c-o*s);
      expected[b+rope_start+2*i+1]=bf16(o*c+e*s);
    }
  }
  std::vector<tpc_tests::TensorDesc2> d{make_desc(x.data(),DATA_BF16,{width,h,groups,rows}),make_desc(positions.data(),DATA_I32,{rows}),make_desc(table.data(),DATA_F32,{table_width,79})};
  auto outputs=grouped?std::vector<Tensor>{make_tensor(DATA_BF16,{width,h,rows,groups})}:std::vector<Tensor>{make_tensor(DATA_BF16,{width,h,groups,rows})};
  d.push_back(grouped?make_desc(y.data(),DATA_BF16,{width,h,rows,groups}):make_desc(y.data(),DATA_BF16,{width,h,groups,rows}));
  int32_t p3[]{int32_t(inverse),int32_t(grouped),int32_t(rope_dim)};
  const uint32_t psz=pass_rope_dim?12u:8u;
  provider.run("gk_rope_tail_bf16_v1",{make_tensor(DATA_BF16,{width,h,groups,rows}),make_tensor(DATA_I32,{rows}),make_tensor(DATA_F32,{table_width,79})},outputs,d,p3,psz);
  size_t diff=0;for(size_t i=0;i<count;++i)if(y[i]!=expected[i]) {if(!diff)std::cerr<<"first index="<<i<<" expected=0x"<<std::hex<<expected[i]<<" actual=0x"<<y[i]<<std::dec<<'\n';++diff;}
  std::cout<<"W="<<width<<" rope="<<rope_dim<<" h="<<h<<" g="<<groups<<" t="<<rows<<" inverse="<<inverse<<" grouped="<<grouped<<" psz="<<psz<<" differing="<<diff<<'\n';if(diff)throw std::runtime_error("rope simulator mismatch");
}
} // namespace
int main(int argc,char**argv) {try {if(argc!=2)throw std::runtime_error("bundle path required");Provider p(argv[1]);
  for(unsigned t:{1u,3u})for(bool inverse:{false,true})for(bool grouped:{false,true}){
    test(p,512,64,8,8,t,inverse,grouped,false);
    test(p,512,64,1,1,t,inverse,grouped,false);
  }
  for(bool inverse:{false,true})for(bool grouped:{false,true}){
    test(p,256,64,4,2,3,inverse,grouped,false);
    test(p,128,64,2,2,3,inverse,grouped,false);
    test(p,128,128,4,2,3,inverse,grouped,true);
    test(p,256,96,2,2,3,inverse,grouped,true);
    test(p,256,256,2,2,3,inverse,grouped,true);
    test(p,512,192,2,2,3,inverse,grouped,true);
  }
  return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
