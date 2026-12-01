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
int ordered(uint16_t x){return x&0x8000?32768-int(x&0x7fff):32768+int(x);}
float fp8(unsigned c){unsigned e=c>>3,m=c&7;return e?std::ldexp(1.f+m/8.f,int(e)-7):std::ldexp(float(m),-9);}
std::vector<uint16_t> qdq(const std::vector<uint16_t>& x){std::vector<uint16_t> y(x.size());for(size_t g=0;g<x.size();g+=32){float a=1e-4f;for(int i=0;i<32;++i)a=std::max(a,std::abs(widen(x[g+i])));float t=a*std::bit_cast<float>(0x3b124925u),s=std::bit_cast<float>((std::bit_cast<uint32_t>(t)+0x7fffffu)&0x7f800000u);for(int i=0;i<32;++i){float z=std::min(std::abs(widen(x[g+i])/s),448.f);unsigned c=0;while(c<126&&fp8(c+1)<z)++c;if(c<126){float lo=z-fp8(c),hi=fp8(c+1)-z;if(hi<lo||(hi==lo&&(c&1)))++c;}y[g+i]=bf16(std::copysign(fp8(c)*s,widen(x[g+i])));}}return y;}
void test(const Provider& p,unsigned rows,bool weighted,const std::string& dump) {
  constexpr unsigned width=2304;std::mt19937 rng(9300+rows);std::normal_distribution<float> normal;
  std::vector<uint16_t> x(size_t(rows)*width*2),y(size_t(rows)*width,0x7fc1),ref(y.size());std::vector<float> weights(rows*64),rf(y.size());
  for(auto& v:x)v=bf16(normal(rng)*8);for(unsigned r=0;r<rows;++r)std::fill_n(weights.data()+r*64,64,float(r+1)/float(rows+1));
  x[0]=bf16(-100.f);x[1]=bf16(-10.f);x[2]=bf16(10.f);x[3]=bf16(12.f);
  x[4]=bf16(-88.f);x[width+4]=bf16(1.f);
  for(unsigned r=0;r<rows;++r)for(unsigned j=0;j<width;++j){float g=std::min(widen(x[size_t(r)*2*width+j]),10.f),u=std::clamp(widen(x[size_t(r)*2*width+width+j]),-10.f,10.f);float h=(g/(1.f+std::exp(-g)))*u;if(weighted)h=weights[r*64]*h;rf[size_t(r)*width+j]=h;ref[size_t(r)*width+j]=bf16(h);}
  std::vector<Tensor> ins{make_tensor(DATA_BF16,{2*width,rows})};std::vector<tpc_tests::TensorDesc2> desc{make_desc(x.data(),DATA_BF16,{2*width,rows})};
  if(weighted){ins.push_back(make_tensor(DATA_F32,{64,rows}));desc.push_back(make_desc(weights.data(),DATA_F32,{64,rows}));}
  desc.push_back(make_desc(y.data(),DATA_BF16,{width,rows}));float limit=10.f;
  p.run("gk_swiglu_clamp_bf16_v1",ins,{make_tensor(DATA_BF16,{width,rows})},desc,&limit,sizeof(limit));
  if(!dump.empty()) {auto base=dump+"/"+std::to_string(rows)+"_"+std::to_string(weighted);auto write=[&](const char* suffix,const auto& v){std::ofstream f(base+suffix,std::ios::binary);f.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(v[0]));if(!f)throw std::runtime_error("dump failed");};write("_input.bin",x);write("_weights.bin",weights);write("_sim.bin",y);write("_reference.bin",ref);}
  size_t diff=0,bad=0,significant=0,sigbad=0;double nearmax=0,maxrel=0;for(unsigned r=0;r<rows;++r){double rowmax=0,norm=0,err=0;for(unsigned j=0;j<width;++j)rowmax=std::max(rowmax,std::abs(double(widen(ref[size_t(r)*width+j]))));for(unsigned j=0;j<width;++j){size_t i=size_t(r)*width+j;float a=widen(y[i]),b=widen(ref[i]);if(y[i]!=ref[i])++diff;double delta=double(a)-b;norm+=double(b)*b;err+=delta*delta;int steps=std::abs(ordered(y[i])-ordered(ref[i]));if(std::abs(rf[i])>=std::ldexp(1.f,-60)?steps>1:std::abs(a)>=std::ldexp(1.f,-59))++bad;if(std::abs(b)>=rowmax*1e-3){++significant;if(steps>1)++sigbad;}else nearmax=std::max(nearmax,std::abs(delta));}maxrel=std::max(maxrel,norm?std::sqrt(err/norm):(err?INFINITY:0));}
  std::cout<<"weighted="<<weighted<<" rows="<<rows<<" differing_fraction="<<double(diff)/y.size()<<" significant_gt1="<<(significant?double(sigbad)/significant:0)<<" near_max="<<nearmax<<" row_l2="<<maxrel<<" contract_bad="<<bad<<'\n';if(bad)throw std::runtime_error("swiglu simulator accuracy failure");
}
void tail_test(const Provider& p,bool weighted,float weight) {
  constexpr unsigned width=2304,rows=2;const float gates[]={-80,-87,-88,-89,-90,-100,-104};const float ups[]={1,-1,10,0.001f};
  std::vector<uint16_t>x(rows*width*2),y(rows*width,0x7fc1),ref(rows*width);std::vector<float>w(rows*64,weight);
  for(unsigned r=0;r<rows;++r)for(unsigned j=0;j<width;++j){float g=(r==0&&j%4==0)?-50.f:gates[(j/4)%7],u=ups[j%4];if(r==0&&j%32==31){g=2;u=1;}if(r==0&&j==1){g=-50;u=10;}x[r*width*2+j]=bf16(g);x[r*width*2+width+j]=bf16(u);g=widen(x[r*width*2+j]);u=widen(x[r*width*2+width+j]);float h=(g/(1.f+std::exp(-g)))*u;if(weighted)h=weight==0.f?0.f:h*weight;ref[r*width+j]=bf16(h);}
  std::vector<Tensor> ins{make_tensor(DATA_BF16,{2*width,rows})};std::vector<tpc_tests::TensorDesc2> d{make_desc(x.data(),DATA_BF16,{2*width,rows})};if(weighted){ins.push_back(make_tensor(DATA_F32,{64,rows}));d.push_back(make_desc(w.data(),DATA_F32,{64,rows}));}d.push_back(make_desc(y.data(),DATA_BF16,{width,rows}));float limit=10.f;p.run("gk_swiglu_clamp_bf16_v1",ins,{make_tensor(DATA_BF16,{width,rows})},d,&limit,4);
  size_t tail=0;double largest=0;for(unsigned r=0;r<rows;++r)for(unsigned j=0;j<width;++j){size_t i=r*width+j;float g=widen(x[r*width*2+j]),u=widen(x[r*width*2+width+j]),v=(g/(1.f+std::exp(-g)))*u;if(weighted)v*=weight;float actual=std::abs(widen(y[i]));if(std::abs(v)>=std::ldexp(1.f,-60)?std::abs(ordered(y[i])-ordered(ref[i]))>1:actual>=std::ldexp(1.f,-59))throw std::runtime_error("absolute contract failure");if(g<=-80){++tail;float b=std::abs(widen(ref[i]));largest=std::max(largest,double(b));}}
  auto a=qdq(y),b=qdq(ref);size_t diff=0;for(size_t i=0;i<a.size();++i)if(a[i]!=b[i]){if(!diff)std::cerr<<"first qdq i="<<i<<" reference=0x"<<std::hex<<b[i]<<" actual=0x"<<a[i]<<std::dec<<'\n';++diff;}
  if(!weighted||weight==1.5f){for(unsigned k=0;k<7;++k){size_t i=width+4*k;std::cout<<"tail_gate="<<gates[k]<<" weight="<<(weighted?weight:1.f)<<" reference="<<widen(ref[i])<<" device="<<widen(y[i])<<'\n';}if(weighted)std::cout<<"ordinary_gate=-50 up=10 weight=1.5 reference="<<widen(ref[1])<<" device="<<widen(y[1])<<'\n';}
  std::cout<<"tail weighted="<<weighted<<" weight="<<weight<<" tail_values="<<tail<<" ref_max="<<largest<<" qdq_differing="<<diff<<'\n';if(diff)throw std::runtime_error("downstream qdq mismatch");
}
void subnormal_test(const Provider& p) {
  constexpr unsigned width=2304;size_t total=0;
  for(auto [gate,up]:{std::pair{1.f,uint16_t(0x0008)},std::pair{10.f,uint16_t(0x007f)}}){
    std::vector<uint16_t> x(width*2),y(width,0x7fc1);std::fill_n(x.data(),width,bf16(gate));std::fill_n(x.data()+width,width,up);float limit=10.f;
    std::vector<tpc_tests::TensorDesc2> d{make_desc(x.data(),DATA_BF16,{2*width,1}),make_desc(y.data(),DATA_BF16,{width,1})};
    p.run("gk_swiglu_clamp_bf16_v1",{make_tensor(DATA_BF16,{2*width,1})},{make_tensor(DATA_BF16,{width,1})},d,&limit,4);
    float ref=(gate/(1.f+std::exp(-gate)))*widen(up);const uint16_t expected=bf16(ref);size_t bad=0;
    for(auto actual:y)if(std::abs(ref)>=std::ldexp(1.f,-60)?std::abs(ordered(actual)-ordered(expected))>1:std::abs(widen(actual))>=std::ldexp(1.f,-59))++bad;
    auto actual_q=qdq(y),ref_q=qdq(std::vector<uint16_t>(width,expected));size_t qdiff=0;for(size_t i=0;i<width;++i)qdiff+=actual_q[i]!=ref_q[i];total+=bad+qdiff;
    std::cout<<"subnormal_gate="<<gate<<" up=0x"<<std::hex<<up<<" expected=0x"<<expected<<" actual=0x"<<y[0]<<std::dec<<" fp32_reference="<<ref<<" contract_bad="<<bad<<" qdq_differing="<<qdiff<<'\n';
  }
  if(total)throw std::runtime_error("subnormal contract failure");
}
} // namespace
int main(int argc,char**argv){try{if(argc!=2&&argc!=3)throw std::runtime_error("bundle path [dump directory]");Provider p(argv[1]);for(unsigned t:{1u,3u,64u})test(p,t,false,argc==3?argv[2]:"");tail_test(p,false,1.f);subnormal_test(p);return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
