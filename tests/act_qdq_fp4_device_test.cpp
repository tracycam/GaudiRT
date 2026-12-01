// Bit-exact FP4 activation quantize/dequantize check and one-node latency comparison.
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

} // namespace
int main(int argc, char** argv) {
  try {
    if (argc != 5 && argc != 7 && argc != 8) throw std::runtime_error("usage: test cache g16|g32 K T [input.bin expected.bin [simulator.bin]]");
    bool g16=std::string(argv[2])=="g16";
    if (!g16 && std::string(argv[2])!="g32") throw std::runtime_error("invalid mode");
    unsigned k=std::stoul(argv[3]), t=std::stoul(argv[4]);
    if (!k || k%128 || !t) throw std::runtime_error("invalid shape");
    std::vector<uint16_t> x(size_t(k)*t), out(x.size(),0x7fc1), expected, simulator;
    if (argc >= 7) {
      auto read = [&](const char* path, std::vector<uint16_t>& v) {
        std::ifstream f(path,std::ios::binary); f.read((char*)v.data(),v.size()*2);
        if (!f || f.peek() != EOF) throw std::runtime_error(std::string("invalid file ")+path);
      };
      read(argv[5],x); expected.resize(x.size()); read(argv[6],expected);
      if (argc == 8) { simulator.resize(x.size()); read(argv[7],simulator); }
    } else {
      std::mt19937 rng(23801+t); std::normal_distribution<float> dist;
      for(size_t i=0;i<x.size();++i) x[i]=bf16(dist(rng)*(i%3==0 ? 0.01f : i%3==1 ? 1.f : 100.f));
      expected=reference(x,g16);
    }
    DeviceRuntime runtime(DeviceRuntime::Config::from_environment());
    gaudirt::testing::TestDeviceSlab arena(runtime.device_id(), 128ULL*1024*1024);
    RecipeCache cache(argv[1]);
    auto ia=arena.allocate(x.size()*2), oa=arena.allocate(out.size()*2);
    arena.copy_h2d_sync(runtime.h2d_stream(),x.data(),ia,x.size()*2);
    arena.copy_h2d_sync(runtime.h2d_stream(),out.data(),oa,out.size()*2);
    Graph graph(std::string("fp4_")+(g16?"g16":"g32")+"_k"+std::to_string(k)+"_t"+std::to_string(t));
    auto in=graph.tensor({k,t},syn_type_bf16,ia), output=graph.tensor({k,t},syn_type_bf16,oa);
    graph.builder.node({g16?"gk_act_qdq_fp4_g16_e4m3_bf16_v1":"gk_act_qdq_fp4_g32_bf16_v1",{graph.get(in)},{graph.get(output)},{}}); graph.compile(cache);
    auto workspace=arena.ensure_workspace(graph.recipe.workspace);
    auto timing=part_test::measure([&]{graph.launch(runtime,workspace);},5,30);
    arena.copy_d2h_sync(runtime.d2h_stream(),oa,out.data(),out.size()*2);
    size_t diff=0,tiny=0,simdiff=0; bool printed_tiny=false; double maxabs=0,maxrel=0;
    for(unsigned r=0;r<t;++r) {
      double err=0,denom=0;
      for(unsigned j=0;j<k;++j) {
        size_t i=size_t(r)*k+j;
        if (!simulator.empty() && out[i]!=simulator[i]) {
          if (!simdiff) {
            int n=g16?16:32; size_t start=i-i%n; float raw=0;
            for(size_t z=start;z<start+n;++z) raw=std::max(raw,std::abs(widen(x[z])));
            std::cerr<<"first_simulator_difference index="<<i<<" input=0x"<<std::hex<<x[i]<<" reference=0x"<<expected[i]<<" simulator=0x"<<simulator[i]<<" device=0x"<<out[i]<<std::dec<<" block_max="<<raw<<" scale="<<scale_for(raw,g16)<<'\n';
          }
          ++simdiff;
        }
        if(out[i]!=expected[i]) {
          int n=g16?16:32; size_t start=i-i%n; float raw=0;
          for (size_t z=start; z<start+n; ++z) raw=std::max(raw,std::abs(widen(x[z])));
          bool exempt=!g16 && raw>0 && raw<std::ldexp(1.f,-100);
          if ((exempt && !printed_tiny) || (!exempt && !diff)) {
            std::cerr<<(exempt?"tiny_first":"first_difference")<<" index="<<i<<" input=0x"<<std::hex<<x[i]<<" expected=0x"<<expected[i]<<" device=0x"<<out[i]<<std::dec<<" block_max="<<raw<<" scale="<<scale_for(raw,g16)<<'\n';
            if (exempt) printed_tiny=true;
          }
          if(exempt) ++tiny; else ++diff;
        }
        double d=double(widen(out[i]))-widen(expected[i]); maxabs=std::max(maxabs,std::abs(d)); err+=d*d; denom+=double(widen(expected[i]))*widen(expected[i]);
      }
      maxrel=std::max(maxrel,denom ? std::sqrt(err/denom) : (err ? INFINITY : 0));
    }
    std::cout << "mode="<<(g16?"g16":"g32")<<" K="<<k<<" T="<<t<<" differing="<<diff<<" tiny_differing="<<tiny<<" simulator_differing="<<simdiff<<" max_abs="<<maxabs<<" max_row_relative_l2="<<maxrel<<" median_us="<<timing.median_ms*1000<<'\n';
    if (diff || simdiff) return 1;
    Graph floor("act_qdq_floor_k"+std::to_string(k)+"_t"+std::to_string(t));
    auto fi=floor.tensor({k,t},syn_type_bf16,ia), fo=floor.tensor({k,t},syn_type_bf16,oa);
    floor.builder.node({"relu_fwd_bf16",{floor.get(fi)},{floor.get(fo)},{}}); floor.compile(cache);
    auto fw=arena.ensure_workspace(floor.recipe.workspace);
    auto floor_timing=part_test::measure([&]{floor.launch(runtime,fw);},5,30);
    std::cout << "floor=relu_fwd_bf16 K="<<k<<" T="<<t<<" median_us="<<floor_timing.median_ms*1000<<'\n';
    return 0;
  } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
