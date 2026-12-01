// Bit-exact activation quantize/dequantize check and one-node latency comparison.
#include "gaudirt/runtime/device_runtime.hpp"
#include "part_harness.hpp"
#include "gaudirt/runtime/recipe_cache.hpp"

#include <perf_lib_layer_params.h>
#include <synapse_common_types.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace gaudirt::runtime;

namespace {
using part_test::Graph;
using part_test::widen;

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
} // namespace
int main(int argc,char**argv) {try {
  if(argc!=5 && argc!=8) throw std::runtime_error("usage: test cache fold|epilogue width rows [input codes scales]");
  std::string mode=argv[2];unsigned width=std::stoul(argv[3]),rows=std::stoul(argv[4]);
  bool subnormal=mode=="epilogue_ftz";
  if((mode!="fold"&&mode!="epilogue"&&!subnormal)||!width||(mode=="fold"?width%256:width%128)||!rows||(argc==8&&mode!="fold"))throw std::runtime_error("invalid parameters");
  DeviceRuntime runtime(DeviceRuntime::Config::from_environment());
  gaudirt::testing::TestDeviceSlab arena(runtime.device_id(),512ULL*1024*1024);RecipeCache cache(argv[1]);
  size_t count=size_t(width)*rows;std::vector<uint16_t> x(count),epout(count,0x7fc1);std::vector<uint8_t> codes(count,0x7f);std::vector<float> scales(rows*64,std::bit_cast<float>(0x7fc00000u));
  std::vector<float> partial(count),row_scales(rows*64),col_scales(width);Ref expected;
  std::mt19937 rng(width+rows);std::normal_distribution<float> normal;
  if(mode=="fold") {
    if(argc==8) {
      auto read=[](const char* path,void* ptr,size_t bytes){std::ifstream f(path,std::ios::binary);f.read((char*)ptr,bytes);if(!f||f.peek()!=EOF)throw std::runtime_error(std::string("invalid input ")+path);};
      read(argv[5],x.data(),count*2);expected.codes.resize(count);expected.scales.resize(rows);read(argv[6],expected.codes.data(),count);read(argv[7],expected.scales.data(),rows*4);
      Ref scalar=reference(x,width);
      for(size_t i=0;i<count;++i) if(scalar.codes[i]!=expected.codes[i]) throw std::runtime_error("scalar reference code mismatch at "+std::to_string(i));
      for(size_t i=0;i<rows;++i) if(std::bit_cast<uint32_t>(scalar.scales[i])!=std::bit_cast<uint32_t>(expected.scales[i])) throw std::runtime_error("scalar reference scale mismatch at "+std::to_string(i));
    } else {for(auto& v:x)v=bf16(normal(rng));expected=reference(x,width);}
  } else {for(auto& v:partial)v=subnormal?std::ldexp(1.f,-126):normal(rng);for(unsigned r=0;r<rows;++r)std::fill_n(row_scales.data()+r*64,64,subnormal?.5f:std::ldexp(1.f,int(rng()%21)-10));for(auto& v:col_scales)v=subnormal?1.f:std::ldexp(1.f,int(rng()%21)-10);}
  auto inaddr=arena.allocate(count*(mode=="fold"?2:4)),outaddr=arena.allocate(count*(mode=="fold"?1:2));
  auto ra=arena.allocate(rows*64*4),ca=arena.allocate(width*4);
  auto h2d=[&](const void* p,uint64_t a,size_t n){arena.copy_h2d_sync(runtime.h2d_stream(),p,a,n);};
  if(mode=="fold"){h2d(x.data(),inaddr,count*2);h2d(codes.data(),outaddr,count);h2d(scales.data(),ra,rows*64*4);}
  else{h2d(partial.data(),inaddr,count*4);h2d(epout.data(),outaddr,count*2);h2d(row_scales.data(),ra,rows*64*4);h2d(col_scales.data(),ca,width*4);}
  Graph graph("fp8_fold_"+mode+"_"+std::to_string(width)+"_"+std::to_string(rows));
  auto ti=graph.tensor({width,rows},mode=="fold"?syn_type_bf16:syn_type_float,inaddr);
  auto to=graph.tensor({width,rows},mode=="fold"?syn_type_fp8_143:syn_type_bf16,outaddr);
  auto tr=graph.tensor({64,rows},syn_type_float,ra);
  if(mode=="fold") graph.builder.node({"gk_act_quant_fp8_fold_v1",{graph.get(ti)},{graph.get(to),graph.get(tr)},{}});
  else {auto tc=graph.tensor({width},syn_type_float,ca);graph.builder.node({"gk_scale_rows_cols_bf16_v1",{graph.get(ti),graph.get(tr),graph.get(tc)},{graph.get(to)},{}});}
  graph.compile(cache);auto workspace=arena.ensure_workspace(graph.recipe.workspace);
  auto timing=part_test::measure([&]{graph.launch(runtime,workspace);},5,30);
  size_t dc=0,ds=0;
  if(mode=="fold") {
    arena.copy_d2h_sync(runtime.d2h_stream(),outaddr,codes.data(),count);arena.copy_d2h_sync(runtime.d2h_stream(),ra,scales.data(),rows*64*4);
    for(size_t i=0;i<count;++i)if(codes[i]!=expected.codes[i]){if(!dc)std::cerr<<"first code i="<<i<<" x=0x"<<std::hex<<x[i]<<" expected=0x"<<unsigned(expected.codes[i])<<" device=0x"<<unsigned(codes[i])<<std::dec<<'\n';++dc;}
    for(size_t i=0;i<rows*64;++i)if(std::bit_cast<uint32_t>(scales[i])!=std::bit_cast<uint32_t>(expected.scales[i/64])){if(!ds)std::cerr<<"first scale lane="<<i<<" expected="<<expected.scales[i/64]<<" device="<<scales[i]<<'\n';++ds;}
  } else {
    arena.copy_d2h_sync(runtime.d2h_stream(),outaddr,epout.data(),count*2);
    for(size_t i=0;i<count;++i){auto want=bf16((partial[i]*row_scales[(i/width)*64])*col_scales[i%width]);if(epout[i]!=want){if(!dc)std::cerr<<"first epilogue="<<i<<" expected=0x"<<std::hex<<want<<" device=0x"<<epout[i]<<std::dec<<'\n';++dc;}}
    if(subnormal) { std::cout<<"subnormal_reference_differences="<<dc<<'\n'; dc=0; }
  }
  std::cout<<mode<<" width="<<width<<" rows="<<rows<<" values_diff="<<dc<<" scales_diff="<<ds<<" median_us="<<timing.median_ms*1000<<'\n';if(dc||ds)return 1;
  auto ft=mode=="fold"?syn_type_bf16:syn_type_float;size_t bytes=count*(mode=="fold"?2:4);auto fa=arena.allocate(bytes);
  Graph floor("fp8_fold_floor_"+mode+"_"+std::to_string(width)+"_"+std::to_string(rows));auto fi=floor.tensor({width,rows},ft,inaddr),fo=floor.tensor({width,rows},ft,fa);
  floor.builder.node({mode=="fold"?"relu_fwd_bf16":"relu_fwd_f32",{floor.get(fi)},{floor.get(fo)},{}});floor.compile(cache);auto fw=arena.ensure_workspace(floor.recipe.workspace);
  auto floor_timing=part_test::measure([&]{floor.launch(runtime,fw);},5,30);
  std::cout<<"floor width="<<width<<" rows="<<rows<<" median_us="<<floor_timing.median_ms*1000<<'\n';return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
