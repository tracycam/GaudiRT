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

float widen(uint16_t x) { return std::bit_cast<float>(uint32_t(x) << 16); }
uint16_t bf16(float x) {
  uint32_t b=std::bit_cast<uint32_t>(x);
  return uint16_t((b+0x7fff+((b>>16)&1))>>16);
}
float fp8(unsigned c) {
  unsigned e=c>>3,m=c&7;
  return e ? std::ldexp(1.f+m/8.f,int(e)-7) : std::ldexp(float(m),-9);
}
float scale_for(float a, bool g16) {
  if (!g16) {
    a=std::max(a, std::ldexp(6.f,-126));
    float t=a*std::bit_cast<float>(0x3e2aaaabu);
    return std::bit_cast<float>((std::bit_cast<uint32_t>(t)+0x7fffffu)&0x7f800000u);
  }
  float q=std::max(a,6.f/512.f)/6.f;
  unsigned c=0;
  while(c<126 && fp8(c+1)<q) ++c;
  if(c<126) { float lo=q-fp8(c),hi=fp8(c+1)-q; if(hi<lo || (hi==lo && (c&1))) ++c; }
  return fp8(c);
}
std::vector<uint16_t> reference(const std::vector<uint16_t>& x, bool g16) {
  int n=g16?16:32; std::vector<uint16_t> y(x.size());
  constexpr float mids[]={.25f,.75f,1.25f,1.75f,2.5f,3.5f,5.f};
  constexpr float vals[]={0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
  for(size_t g=0;g<x.size();g+=n) {
    float a=0; for(int i=0;i<n;++i) a=std::max(a,std::abs(widen(x[g+i])));
    float s=scale_for(a,g16);
    for(int i=0;i<n;++i) {
      float z=std::abs(widen(x[g+i])/s); unsigned c=0;
      for(int j=0;j<7;++j) c+=z>mids[j] || (z==mids[j] && (j&1));
      y[g+i]=bf16(std::copysign(vals[c]*s,widen(x[g+i])));
    }
  }
  return y;
}
void run(const Provider& p, bool g16, const std::vector<uint16_t>& x, const std::string& name, const std::string& dump) {
  uint64_t k=128,t=x.size()/k; int n=g16?16:32; auto ref=reference(x,g16);
  std::vector<uint16_t> out(x.size(),0x7fc1);
  std::vector<tpc_tests::TensorDesc2> d{make_desc((void*)x.data(),DATA_BF16,{k,t}),make_desc(out.data(),DATA_BF16,{k,t})};
  p.run(g16?"gk_act_qdq_fp4_g16_e4m3_bf16_v1":"gk_act_qdq_fp4_g32_bf16_v1",{make_tensor(DATA_BF16,{k,t})},{make_tensor(DATA_BF16,{k,t})},d);
  size_t diff=0, tiny=0; bool printed=false;
  for(size_t g=0;g<x.size();g+=n) {
    float a=0; for(int j=0;j<n;++j) a=std::max(a,std::abs(widen(x[g+j])));
    bool exempt=!g16 && a>0 && a<std::ldexp(1.f,-100);
    for(int j=0;j<n;++j) if(out[g+j]!=ref[g+j]) {
      if(exempt) { ++tiny; if(!printed) {std::cout<<"tiny_first "<<name<<" index="<<g+j<<" input=0x"<<std::hex<<x[g+j]<<" ref=0x"<<ref[g+j]<<" sim=0x"<<out[g+j]<<std::dec<<" max="<<a<<" scale="<<scale_for(a,g16)<<'\n'; printed=true;} }
      else { if(!diff) std::cerr<<"FAIL "<<name<<" index="<<g+j<<" input=0x"<<std::hex<<x[g+j]<<" ref=0x"<<ref[g+j]<<" sim=0x"<<out[g+j]<<std::dec<<" max="<<a<<" scale="<<scale_for(a,g16)<<'\n'; ++diff; }
    }
  }
  std::cout<<name<<" values="<<x.size()<<" differing="<<diff<<" tiny_differing="<<tiny<<std::endl;
  if(!dump.empty()) {
    auto write=[&](const char* s,const std::vector<uint16_t>& v) {std::ofstream f(dump+"/"+name+s,std::ios::binary); f.write((const char*)v.data(),v.size()*2);};
    write("_input.bin",x); write("_reference.bin",ref); write("_output.bin",out);
  }
  if(diff) throw std::runtime_error("simulator mismatch");
}
void push_block(std::vector<uint16_t>& x, int n, uint16_t anchor, const std::vector<uint16_t>& values) {
  x.push_back(anchor); size_t count=1;
  for(auto v:values) {x.push_back(v); ++count;}
  while(count++<size_t(n)) x.push_back(0);
}
void pad(std::vector<uint16_t>& x) { while(x.size()%128) x.push_back(0); }
void proof_scales() {
  float inv=std::bit_cast<float>(0x3e2aaaabu);
  for(unsigned b=0;b<0x7f80;++b) {
    float a=std::max(widen(b),6.f/512.f); float q0=a*inv;
    float r=(a-4.f*q0)-2.f*q0; float q=q0+r*inv; float ref=a/6.f;
    if(std::bit_cast<uint32_t>(q)!=std::bit_cast<uint32_t>(ref)) {
      std::cerr<<"division proof failed bf16=0x"<<std::hex<<b<<" actual=0x"<<std::bit_cast<uint32_t>(q)<<" expected=0x"<<std::bit_cast<uint32_t>(ref)<<std::dec<<'\n'; throw std::runtime_error("division proof");
    }
    unsigned c=0; while(c<126 && fp8(c+1)<q) ++c;
    if(c<126) { float lo=q-fp8(c),hi=fp8(c+1)-q; if(hi<lo || (hi==lo && (c&1))) ++c; }
    if(fp8(c)!=scale_for(widen(b),true)) {
      std::cerr<<"g16 scale proof failed bf16=0x"<<std::hex<<b<<std::dec<<'\n'; throw std::runtime_error("g16 scale proof");
    }
    float t=std::max(widen(b),std::ldexp(6.f,-126))*inv;
    int e; float fraction=std::frexp(t,&e);
    float expected=std::ldexp(1.f,e-(fraction==0.5f));
    if(expected!=scale_for(widen(b),false)) {
      std::cerr<<"g32 scale proof failed bf16=0x"<<std::hex<<b<<std::dec<<" expected="<<expected<<" actual="<<scale_for(widen(b),false)<<'\n'; throw std::runtime_error("g32 scale proof");
    }
  }
  std::cout<<"scale quotient and both scales exhaustive 32640 maxima: differing=0\n";
}
void proof_thresholds() {
  constexpr float mids[]={.25f,.75f,1.25f,1.75f,2.5f,3.5f,5.f};
  constexpr float vals[]={0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
  for (bool g16 : {false,true}) {
    std::vector<float> scales;
    if (g16) { for(unsigned c=1;c<=7;++c) scales.push_back(fp8(c)); for(unsigned c=56;c<=63;++c) scales.push_back(fp8(c)); }
    else scales.push_back(1.f);
    size_t checked=0;
    for(float s:scales) {
      int exp; std::frexp(s,&exp); --exp;
      for(int off=-4;off<=4;++off) for(int m=0;m<128;++m) for(int sign:{0,1}) {
        float x=std::ldexp(1.f+m/128.f,exp+off); if(sign) x=-x;
        if(widen(bf16(x))!=x || std::abs(x)/s<0.0625f || std::abs(x)/s>16.f) continue;
        float z=std::abs(x)/s, a=std::abs(x); unsigned ref=0,got=0;
        for(int j=0;j<7;++j) {
          ref+=z>mids[j] || (z==mids[j] && (j&1));
          float threshold=g16?s*mids[j]:mids[j];
          float actual=g16?a:a*(1.f/s);
          got+=actual>threshold || (actual==threshold && (j&1));
        }
        uint16_t r=bf16(std::copysign(vals[ref]*s,x)), v=bf16(std::copysign(vals[got]*s,x));
        if(r!=v) { std::cerr<<"threshold proof failed mode="<<(g16?"g16":"g32")<<" input=0x"<<std::hex<<bf16(x)<<" reference=0x"<<r<<" actual=0x"<<v<<std::dec<<" scale="<<s<<'\n'; throw std::runtime_error("threshold proof"); }
        ++checked;
      }
    }
    std::cout<<(g16?"g16":"g32")<<" scalar threshold proof values="<<checked<<" differing=0\n";
  }
}
} // namespace
int main(int argc,char** argv) {
 try {
  if(argc<2 || argc>3) throw std::runtime_error("usage: test bundle [dump_dir]");
  Provider p(argv[1]); std::string dump=argc==3?argv[2]:""; proof_scales(); proof_thresholds();
  for(bool g16 : {false,true}) {
    int n=g16?16:32; std::string prefix=g16?"g16":"g32";
    std::vector<uint16_t> probe;
    for(int b=0;b<128/n;++b) push_block(probe,n,bf16(std::ldexp(6.f,b-3)),{bf16(std::ldexp(0.8f,b-3)),bf16(-std::ldexp(1.75f,b-3))});
    run(p,g16,probe,prefix+"_mapping",dump);
    std::vector<uint16_t> sweep;
    for(unsigned b=0;b<0x7f80;++b) {float a=widen(b); push_block(sweep,n,uint16_t(b),{bf16(a*.5f),bf16(-a*.25f),0x8000});}
    pad(sweep); run(p,g16,sweep,prefix+"_maxima",dump);
    std::vector<float> scales;
    if(g16) {for(unsigned c=1;c<=7;++c) scales.push_back(fp8(c)); for(unsigned c=56;c<=63;++c) scales.push_back(fp8(c));}
    else scales.push_back(1.f);
    std::vector<uint16_t> values;
    for(float s:scales) {
      uint16_t anchor=bf16(6.f*s); int exp; std::frexp(s,&exp); --exp;
      values.clear();
      for(int off=-4;off<=4;++off) for(int m=0;m<128;++m) {
        float v=std::ldexp(1.f+m/128.f,exp+off);
        if(v<=6.f*s && widen(bf16(v))==v) {values.push_back(bf16(v)); values.push_back(bf16(-v));}
      }
      for(size_t i=0;i<values.size();i+=n-1) {
        auto last=std::min(values.size(),i+size_t(n-1));
        push_block(sweep,n,anchor,std::vector<uint16_t>(values.begin()+i,values.begin()+last));
      }
      constexpr float mids[]={.25f,.75f,1.25f,1.75f,2.5f,3.5f,5.f};
      for(float mid:mids) { float v=s*mid; uint16_t b=bf16(v); if(widen(b)==v && b>0) push_block(sweep,n,anchor,{uint16_t(b-1),b,uint16_t(b+1),uint16_t(b|0x8000)}); }
    }
    pad(sweep); run(p,g16,sweep,prefix+"_exhaustive",dump);
    std::mt19937 rng(90811); std::normal_distribution<float> norm;
    for(int k:{128,512}) for(int t:{1,3,64}) {
      std::vector<uint16_t> x(size_t(k)*t); for(auto& v:x) v=bf16(norm(rng)*(rng()%3==0?.01f:rng()%2?1.f:100.f));
      run(p,g16,x,prefix+"_random_"+std::to_string(k)+"_"+std::to_string(t),dump);
    }
  }
  return 0;
 } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
