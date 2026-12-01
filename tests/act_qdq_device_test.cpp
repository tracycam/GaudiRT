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

uint16_t bf16(float x) {
  uint32_t b = std::bit_cast<uint32_t>(x);
  return uint16_t((b + 0x7fffu + ((b >> 16) & 1)) >> 16);
}
float fp8(unsigned c) {
  unsigned e = c >> 3, m = c & 7;
  return e ? std::ldexp(1.0f + m / 8.0f, int(e) - 7) : std::ldexp(float(m), -9);
}
std::vector<uint16_t> reference(const std::vector<uint16_t>& x) {
  std::vector<uint16_t> y(x.size());
  for (size_t g = 0; g < x.size(); g += 32) {
    float a = 1e-4f;
    for (int i = 0; i < 32; ++i) a = std::max(a, std::abs(widen(x[g+i])));
    float t = a * std::bit_cast<float>(0x3b124925u);
    float s = std::bit_cast<float>((std::bit_cast<uint32_t>(t) + 0x7fffffu) & 0x7f800000u);
    for (int i = 0; i < 32; ++i) {
      float z = std::min(std::abs(widen(x[g+i]) / s), 448.0f);
      unsigned c = 0;
      while (c < 126 && fp8(c + 1) < z) ++c;
      if (c < 126) {
        float dl = z - fp8(c), dh = fp8(c+1) - z;
        if (dh < dl || (dh == dl && (c & 1))) ++c;
      }
      y[g+i] = bf16(std::copysign(fp8(c) * s, widen(x[g+i])));
    }
  }
  return y;
}

} // namespace
int main(int argc, char** argv) {
  try {
    if (argc != 4 && argc != 6) throw std::runtime_error("usage: test cache K T [input.bin expected.bin]");
    unsigned k=std::stoul(argv[2]), t=std::stoul(argv[3]);
    if (!k || k%128 || !t) throw std::runtime_error("invalid shape");
    std::vector<uint16_t> x(size_t(k)*t), out(x.size(),0x7fc1), expected;
    if (argc == 6) {
      auto read = [&](const char* path, std::vector<uint16_t>& v) {
        std::ifstream f(path,std::ios::binary); f.read((char*)v.data(),v.size()*2);
        if (!f || f.peek() != EOF) throw std::runtime_error(std::string("invalid file ")+path);
      };
      read(argv[4],x); expected.resize(x.size()); read(argv[5],expected);
    } else {
      std::mt19937 rng(23801+t); std::normal_distribution<float> dist;
      for(size_t i=0;i<x.size();++i) x[i]=bf16(dist(rng)*(i%3==0 ? 0.01f : i%3==1 ? 1.f : 100.f));
      expected=reference(x);
    }
    DeviceRuntime runtime(DeviceRuntime::Config::from_environment());
    gaudirt::testing::TestDeviceSlab arena(runtime.device_id(), 128ULL*1024*1024);
    RecipeCache cache(argv[1]);
    auto ia=arena.allocate(x.size()*2), oa=arena.allocate(out.size()*2);
    arena.copy_h2d_sync(runtime.h2d_stream(),x.data(),ia,x.size()*2);
    arena.copy_h2d_sync(runtime.h2d_stream(),out.data(),oa,out.size()*2);
    Graph graph("act_qdq_k"+std::to_string(k)+"_t"+std::to_string(t));
    auto in=graph.tensor({k,t},syn_type_bf16,ia), output=graph.tensor({k,t},syn_type_bf16,oa);
    graph.builder.node({"gk_act_qdq_fp8_g32_bf16_v1",{graph.get(in)},{graph.get(output)},{}}); graph.compile(cache);
    auto workspace=arena.ensure_workspace(graph.recipe.workspace);
    auto timing=part_test::measure([&]{graph.launch(runtime,workspace);},5,30);
    arena.copy_d2h_sync(runtime.d2h_stream(),oa,out.data(),out.size()*2);
    size_t diff=0; double maxabs=0,maxrel=0;
    for(unsigned r=0;r<t;++r) {
      double err=0,denom=0;
      for(unsigned j=0;j<k;++j) {
        size_t i=size_t(r)*k+j;
        if(out[i]!=expected[i]) {
          if (!diff) {
            size_t start=i-i%32; float a=1e-4f, raw=0;
            for (size_t z=start; z<start+32; ++z) raw=std::max(raw,std::abs(widen(x[z])));
            a=std::max(a,raw); float target=a*std::bit_cast<float>(0x3b124925u);
            float scale=std::bit_cast<float>((std::bit_cast<uint32_t>(target)+0x7fffffu)&0x7f800000u);
            std::cerr<<"first_difference index="<<i<<" input=0x"<<std::hex<<x[i]<<" expected=0x"<<expected[i]<<" device=0x"<<out[i]<<std::dec<<" block_max="<<raw<<" scale="<<scale<<'\n';
          }
          ++diff;
        }
        double d=double(widen(out[i]))-widen(expected[i]); maxabs=std::max(maxabs,std::abs(d)); err+=d*d; denom+=double(widen(expected[i]))*widen(expected[i]);
      }
      maxrel=std::max(maxrel,denom ? std::sqrt(err/denom) : (err ? INFINITY : 0));
    }
    std::cout << "K="<<k<<" T="<<t<<" differing="<<diff<<" max_abs="<<maxabs<<" max_row_relative_l2="<<maxrel<<" median_us="<<timing.median_ms*1000<<'\n';
    if (diff) return 1;
    Graph floor("act_qdq_floor_k"+std::to_string(k)+"_t"+std::to_string(t));
    auto fi=floor.tensor({k,t},syn_type_bf16,ia), fo=floor.tensor({k,t},syn_type_bf16,oa);
    floor.builder.node({"relu_fwd_bf16",{floor.get(fi)},{floor.get(fo)},{}}); floor.compile(cache);
    auto fw=arena.ensure_workspace(floor.recipe.workspace);
    auto floor_timing=part_test::measure([&]{floor.launch(runtime,fw);},5,30);
    std::cout << "floor=relu_fwd_bf16 K="<<k<<" T="<<t<<" median_us="<<floor_timing.median_ms*1000<<'\n';
    return 0;
  } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
