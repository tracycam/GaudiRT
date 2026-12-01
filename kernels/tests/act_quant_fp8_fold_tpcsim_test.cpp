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
float decode(unsigned c) { unsigned e=c>>3,m=c&7; return e?std::ldexp(1.f+m/8.f,int(e)-7):std::ldexp(float(m),-9); }
unsigned nearest(float v,unsigned top) {
  v=std::min(v,decode(top)); unsigned c=0; while(c<top && decode(c+1)<v) ++c;
  if(c<top) {float a=v-decode(c),b=decode(c+1)-v;if(b<a || (a==b && (c&1))) ++c;} return c;
}
struct Ref {std::vector<uint8_t> codes; std::vector<float> scales;};
Ref reference(const std::vector<uint16_t>& x,unsigned k) {
  size_t rows=x.size()/k; Ref out{{},std::vector<float>(rows)};out.codes.resize(x.size());
  for(size_t r=0;r<rows;++r) {
    std::vector<float> bscale(k/32); std::vector<uint8_t> remap(k/32); std::vector<uint8_t> q(k);
    float shared=0;
    for(unsigned g=0;g<k/32;++g) {
      float a=1e-4f; for(int j=0;j<32;++j)a=std::max(a,std::abs(widen(x[r*k+g*32+j])));
      float t=a*std::bit_cast<float>(0x3b124925u); float s=std::bit_cast<float>((std::bit_cast<uint32_t>(t)+0x7fffffu)&0x7f800000u);
      unsigned maxq=0; for(int j=0;j<32;++j) {float v=widen(x[r*k+g*32+j]);unsigned c=nearest(std::abs(v/s),126);q[g*32+j]=c|(std::signbit(v)?128:0);maxq=std::max(maxq,c);}
      remap[g]=decode(maxq)>240; bscale[g]=s*(remap[g]?2.f:1.f); shared=std::max(shared,bscale[g]);
    }
    out.scales[r]=shared;
    for(unsigned i=0;i<k;++i) {
      unsigned g=i/32, sign=q[i]&128; float value=decode(q[i]&127)*(remap[g]?0.5f:1.f);
      unsigned first=nearest(value,119); float shifted=decode(first)*(bscale[g]/shared);
      out.codes[r*k+i]=sign|nearest(shifted,119);
    }
  }
  return out;
}
void run_fold(const Provider& p,unsigned k,unsigned t,const std::vector<uint16_t>& x,const std::string& name,const std::string& dump) {
  Ref r=reference(x,k); std::vector<uint8_t> y(x.size(),0x7f); std::vector<float> scales(t*64,std::bit_cast<float>(0x7fc00000u));
  if(!dump.empty()) { auto wr=[&](const std::string& ext,const void* data,size_t bytes){std::ofstream f(dump+"/"+name+ext,std::ios::binary);f.write((const char*)data,bytes);}; wr("_input.bin",x.data(),x.size()*2);wr("_codes.bin",r.codes.data(),r.codes.size());wr("_scales.bin",r.scales.data(),r.scales.size()*4); }
  std::vector<tpc_tests::TensorDesc2> d{make_desc((void*)x.data(),DATA_BF16,{k,t}),make_desc(y.data(),DATA_F8_143,{k,t}),make_desc(scales.data(),DATA_F32,{64,t})};
  p.run("gk_act_quant_fp8_fold_v1",{make_tensor(DATA_BF16,{k,t})},{make_tensor(DATA_F8_143,{k,t}),make_tensor(DATA_F32,{64,t})},d);
  size_t dc=0,ds=0; for(size_t i=0;i<y.size();++i) if(y[i]!=r.codes[i]) {if(!dc) std::cerr<<name<<" first code index="<<i<<" input=0x"<<std::hex<<x[i]<<" expected=0x"<<unsigned(r.codes[i])<<" actual=0x"<<unsigned(y[i])<<std::dec<<'\n';++dc;}
  for(size_t i=0;i<t*64;++i) if(std::bit_cast<uint32_t>(scales[i])!=std::bit_cast<uint32_t>(r.scales[i/64])) {if(!ds)std::cerr<<name<<" first scale lane="<<i<<" expected="<<r.scales[i/64]<<" actual="<<scales[i]<<'\n';++ds;}
  std::cout<<name<<" K="<<k<<" T="<<t<<" codes_diff="<<dc<<" scales_diff="<<ds<<std::endl;
  if(dc||ds) throw std::runtime_error("fold simulator mismatch");
}
void run_epilogue(const Provider& p,unsigned n,unsigned t) {
  std::mt19937 rng(n+t);std::normal_distribution<float> norm;std::vector<float> x(n*t),rs(t*64),cs(n);std::vector<uint16_t> y(n*t,0x7fc1);
  for(float& v:x)v=norm(rng);for(unsigned r=0;r<t;++r)std::fill_n(rs.data()+r*64,64,std::ldexp(1.f,int(rng()%21)-10));for(float& v:cs)v=std::ldexp(1.f,int(rng()%21)-10);
  std::vector<tpc_tests::TensorDesc2> d{make_desc(x.data(),DATA_F32,{n,t}),make_desc(rs.data(),DATA_F32,{64,t}),make_desc(cs.data(),DATA_F32,{n}),make_desc(y.data(),DATA_BF16,{n,t})};
  p.run("gk_scale_rows_cols_bf16_v1",{make_tensor(DATA_F32,{n,t}),make_tensor(DATA_F32,{64,t}),make_tensor(DATA_F32,{n})},{make_tensor(DATA_BF16,{n,t})},d);
  size_t diff=0; for(size_t i=0;i<y.size();++i){uint16_t expected=bf16((x[i]*rs[(i/n)*64])*cs[i%n]);if(y[i]!=expected){if(!diff)std::cerr<<"epilogue first="<<i<<" expected=0x"<<std::hex<<expected<<" actual=0x"<<y[i]<<std::dec<<'\n';++diff;}}
  std::cout<<"epilogue N="<<n<<" T="<<t<<" differing="<<diff<<std::endl;if(diff)throw std::runtime_error("epilogue simulator mismatch");
}
void epilogue_subnormal(const Provider& p) {
  std::vector<float> x(128,std::ldexp(1.f,-126)),rs(64,.5f),cs(128,1.f); std::vector<uint16_t> y(128,0x7fc1);
  std::vector<tpc_tests::TensorDesc2> d{make_desc(x.data(),DATA_F32,{128,1}),make_desc(rs.data(),DATA_F32,{64,1}),make_desc(cs.data(),DATA_F32,{128}),make_desc(y.data(),DATA_BF16,{128,1})};
  p.run("gk_scale_rows_cols_bf16_v1",{make_tensor(DATA_F32,{128,1}),make_tensor(DATA_F32,{64,1}),make_tensor(DATA_F32,{128})},{make_tensor(DATA_BF16,{128,1})},d);
  std::cout<<"epilogue subnormal expected=0x40 simulator=0x"<<std::hex<<y[0]<<std::dec<<'\n';
}
} // namespace
int main(int argc,char** argv){try{
  if(argc<2||argc>3)throw std::runtime_error("usage: test bundle [dump_dir]");Provider p(argv[1]);std::string dump=argc==3?argv[2]:"";
  for(unsigned k:{256u,5120u,8192u})for(unsigned t:{1u,3u,64u}){std::mt19937 rng(k+t);std::normal_distribution<float> dist;std::vector<uint16_t>x(size_t(k)*t);for(auto&v:x)v=bf16(dist(rng));if(t>1)std::fill(x.begin(),x.begin()+k,0);run_fold(p,k,t,x,"random_"+std::to_string(k)+"_"+std::to_string(t),dump);}
  std::vector<uint16_t> special(256,0);special[0]=bf16(448);special[1]=bf16(5.f/512);special[32]=bf16(1792);special[64]=0x8000;run_fold(p,256,1,special,"double_round",dump);
  std::vector<uint16_t> extreme(5120*5,bf16(1e-8f));
  for(int row=0;row<5;++row) {
    extreme[row*5120]=bf16(row==0?240.f:row==1?248.f:row==2?250.f:row==3?1e8f:1e-4f);
    extreme[row*5120+1]=0x8000;
    for(int i=2;i<32;++i) extreme[row*5120+i]=bf16(std::ldexp(float(i),-9));
  }
  run_fold(p,5120,5,extreme,"extreme_5120_5",dump);
  std::vector<uint16_t> midpoints(5120,0);
  for(unsigned c=0;c<126;++c) {
    float mid=(decode(c)+decode(c+1))*.5f;auto bits=bf16(mid);
    if(widen(bits)!=mid || !bits) continue;
    size_t g=size_t(c)*32;midpoints[g]=bf16(448.f);midpoints[g+1]=bits-1;midpoints[g+2]=bits;midpoints[g+3]=bits+1;midpoints[g+4]=bits|0x8000;
  }
  run_fold(p,5120,1,midpoints,"midpoints_5120_1",dump);
  for(unsigned n:{4096u,5120u}) for(unsigned t:{1u,3u,64u})run_epilogue(p,n,t);epilogue_subnormal(p);
  return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
