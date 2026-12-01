// Exact-operand dense linear on device: the activation the part produces, the
// BF16 weight product, both against the frozen reference, plus one-node latency
// of the two leaves (the activation producer and the product) and the floor.
#include "gaudirt/runtime/device_runtime.hpp"
#include "part_harness.hpp"
#include "gaudirt/runtime/recipe_cache.hpp"
#include "../src/bridge/parts/dense.hpp"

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
#include <filesystem>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace gaudirt::runtime;

namespace {
using part_test::Graph;
using part_test::check;
using part_test::widen;

template<class T> std::vector<T> read_file(const std::string& path) {
  auto size=std::filesystem::file_size(path);
  if(size%sizeof(T))throw std::runtime_error("invalid file size: "+path);
  std::vector<T> v(size/sizeof(T));std::ifstream f(path,std::ios::binary);
  f.read(reinterpret_cast<char*>(v.data()),size);if(!f)throw std::runtime_error("read: "+path);return v;
}
int ordered(uint16_t b) { return (b&0x8000)?32768-int(b&0x7fff):32768+int(b); }
struct Metric {double max_rel=0,near_max_abs=0;size_t diff=0,gt1=0,eligible=0,near=0,near_diff=0,near_gt1=0;};
Metric metric(const std::vector<uint16_t>& actual,const std::vector<uint16_t>& reference,unsigned n,unsigned rows) {
  Metric m;
  for(unsigned r=0;r<rows;++r) {
    double maxabs=0,err=0,norm=0;
    for(unsigned j=0;j<n;++j)maxabs=std::max(maxabs,std::abs(double(widen(reference[size_t(r)*n+j]))));
    for(unsigned j=0;j<n;++j) {
      auto i=size_t(r)*n+j;float a=widen(actual[i]),b=widen(reference[i]);
      if(!std::isfinite(a)||!std::isfinite(b))throw std::runtime_error("nonfinite result");
      double d=double(a)-b;err+=d*d;norm+=double(b)*b;bool diff=actual[i]!=reference[i];bool gt1=std::abs(ordered(actual[i])-ordered(reference[i]))>1;
      m.diff+=diff;
      if(std::abs(double(b))>=maxabs*1e-3){++m.eligible;m.gt1+=gt1;}
      else {++m.near;m.near_diff+=diff;m.near_gt1+=gt1;m.near_max_abs=std::max(m.near_max_abs,std::abs(d));}
    }
    if(norm==0 && err!=0) throw std::runtime_error("nonzero error for zero reference row");
    if(norm) m.max_rel=std::max(m.max_rel,std::sqrt(err/norm));
  }
  return m;
}
void print_metric(const char* name,const Metric& m,size_t total) {
  std::cout<<name<<" max_row_rel_l2="<<m.max_rel<<" differing_fraction="<<double(m.diff)/total
           <<" eligible="<<m.eligible<<" gt1_eligible_fraction="<<(m.eligible?double(m.gt1)/m.eligible:0)
           <<" near="<<m.near<<" near_diff_fraction="<<(m.near?double(m.near_diff)/m.near:0)
           <<" near_gt1_fraction="<<(m.near?double(m.near_gt1)/m.near:0)<<" near_max_abs="<<m.near_max_abs<<'\n';
}
// OCP e4m3 grid, the table gaudirt_prep.dense uses to read a checkpoint code.
std::array<double,256> ocp_grid() {
  std::array<double,256> values{};
  for(int code=0;code<256;++code) {
    const int magnitude=code&127,exponent=magnitude>>3,mantissa=magnitude&7;
    const double v=exponent==0?mantissa*std::ldexp(1.0,-9):(1.0+mantissa/8.0)*std::ldexp(1.0,exponent-7);
    values[code]=(code&128)?-v:v;
  }
  return values;
}
} // namespace
int main(int argc,char** argv) {try {
  if(argc!=8)throw std::runtime_error("usage: test cache prepared-dir K N T stage benchmark(0|1)");
  std::string dir=argv[2],stage=argv[6];unsigned k=std::stoul(argv[3]),n=std::stoul(argv[4]),t=std::stoul(argv[5]);bool bench=std::stoi(argv[7]);
  if(!k||k%256||!n||n%128||!t)throw std::runtime_error("invalid shape");
  auto wt=read_file<uint16_t>(dir+"/weight.bin");
  auto sx=read_file<uint16_t>(dir+"/"+stage+".input.bin");auto sc=read_file<uint8_t>(dir+"/"+stage+".activation.bin");auto ss=read_file<float>(dir+"/"+stage+".activation_scale.bin");
  auto sb=read_file<uint16_t>(dir+"/"+stage+".variant_c.bin");auto st=read_file<uint16_t>(dir+"/"+stage+".truth.bin");
  unsigned groups=k/128;size_t sr=sx.size()/k;if(!sr||wt.size()!=size_t(k)*n||sx.size()!=sr*k||sc.size()!=sr*k||ss.size()!=groups*sr||sb.size()!=sr*n||st.size()!=sr*n)throw std::runtime_error("prepared sizes mismatch");
  std::vector<uint16_t>x(size_t(k)*t),out(size_t(n)*t,0x7fc1),gold_b(out.size()),gold_t(out.size());
  // The activation the part must reproduce: the reference's codes times their
  // per-group power-of-two scales, as BF16 (exact by construction).
  const auto grid=ocp_grid();
  std::vector<uint16_t> expected_activation(size_t(k)*t),activation(size_t(k)*t,0x7fc1);
  for(unsigned r=0;r<t;++r){size_t j=r%sr;std::copy_n(sx.data()+j*k,k,x.data()+size_t(r)*k);std::copy_n(sb.data()+j*n,n,gold_b.data()+size_t(r)*n);std::copy_n(st.data()+j*n,n,gold_t.data()+size_t(r)*n);
    for(unsigned g=0;g<groups;++g)for(unsigned c=0;c<128;++c){const double v=grid[sc[(size_t(g)*sr+j)*128+c]]*double(ss[size_t(g)*sr+j]);expected_activation[c+128*g+size_t(r)*k]=part_test::narrow(float(v));}}
  DeviceRuntime runtime(DeviceRuntime::Config::from_environment());gaudirt::testing::TestDeviceSlab arena(runtime.device_id(),2ULL*1024*1024*1024);RecipeCache cache(argv[1]);
  auto xa=arena.allocate(x.size()*2),wa=arena.allocate(wt.size()*2),aa=arena.allocate(activation.size()*2),oa=arena.allocate(out.size()*2);
  auto h2d=[&](const void* ptr,uint64_t dst,size_t size){arena.copy_h2d_sync(runtime.h2d_stream(),ptr,dst,size);};
  h2d(x.data(),xa,x.size()*2);h2d(wt.data(),wa,wt.size()*2);h2d(activation.data(),aa,activation.size()*2);h2d(out.data(),oa,out.size()*2);
  Graph graph("dense_exact_"+std::to_string(k)+"_"+std::to_string(n)+"_"+std::to_string(t));
  auto tx=graph.tensor({k,t},syn_type_bf16,xa),tw=graph.tensor({k,n},syn_type_bf16,wa),y=graph.tensor({n,t},syn_type_bf16,oa);
  gaudirt::generic::DenseLinearShape shape{.tokens=t,.input_width=k,.output_width=n};
  gaudirt::generic::emit_dense_linear(graph.builder,shape,graph.get(tx),gaudirt::generic::PreparedDenseWeight{.weight=graph.get(tw)},graph.get(y));
  graph.compile(cache);
  auto run=[&](Graph& g,int measured){auto workspace=arena.ensure_workspace(g.recipe.workspace);return 1000.0*part_test::measure([&]{g.launch(runtime,workspace);},5,measured).median_ms;};
  double whole=run(graph,30);
  arena.copy_d2h_sync(runtime.d2h_stream(),oa,out.data(),out.size()*2);
  // A separate instrumented graph exposes the activation, so the product's own
  // contribution can be separated from the activation producer's.
  Graph debug_graph("dense_exact_debug_"+std::to_string(k)+"_"+std::to_string(n)+"_"+std::to_string(t));
  auto dx=debug_graph.tensor({k,t},syn_type_bf16,xa),dw=debug_graph.tensor({k,n},syn_type_bf16,wa),dy=debug_graph.tensor({n,t},syn_type_bf16,oa);
  const int activation_slot=int(debug_graph.addresses.size());
  debug_graph.addresses.push_back(aa);
  gaudirt::generic::DenseLinearShape debug_shape{.tokens=t,.input_width=k,.output_width=n};
  debug_shape.debug_activation_slot=activation_slot;
  gaudirt::generic::emit_dense_linear(debug_graph.builder,debug_shape,debug_graph.get(dx),gaudirt::generic::PreparedDenseWeight{.weight=debug_graph.get(dw)},debug_graph.get(dy));
  debug_graph.compile(cache);
  auto debug_workspace=arena.ensure_workspace(debug_graph.recipe.workspace);
  debug_graph.launch(runtime,debug_workspace);
  arena.copy_d2h_sync(runtime.d2h_stream(),aa,activation.data(),activation.size()*2);
  // The activation the part produces must be the reference's quantised
  // activation. Near-zero elements can differ by the last bit (the fixture's
  // own fold breaks rounding ties differently), so the criterion is the usual
  // one: no element above a row's 1e-3 threshold is more than one BF16 step
  // off, and the near-zero elements stay within 1e-4 absolute.
  const auto activation_diff=part_test::compare_bf16(activation,expected_activation,k);
  std::cout<<"activation differing_fraction="<<activation_diff.different_fraction
           <<" gt1_fraction="<<activation_diff.significant_gt1_fraction
           <<" near_zero_max_abs="<<activation_diff.near_zero_max_abs<<'\n';
  Metric mb=metric(out,gold_b,n,t),mt=metric(out,gold_t,n,t);
  std::cout<<"stage="<<stage<<" K="<<k<<" N="<<n<<" T="<<t<<" graph_us="<<whole<<'\n';print_metric("variant_c",mb,out.size());print_metric("truth",mt,out.size());
  if(activation_diff.significant_gt1_fraction!=0||activation_diff.near_zero_max_abs>1e-4||(mb.eligible&&double(mb.gt1)/mb.eligible>1e-3)||mt.max_rel>3e-3)return 1;
  if(bench) {
    auto act_out=arena.allocate(x.size()*2);
    Graph ag("dense_act_node_"+std::to_string(k)+"_"+std::to_string(t));auto ix=ag.tensor({k,t},syn_type_bf16,xa),oc=ag.tensor({k,t},syn_type_bf16,act_out);ag.builder.node({"gk_act_qdq_fp8_g32_bf16_v1",{ag.get(ix)},{ag.get(oc)},{}});ag.compile(cache);double at=run(ag,30);
    auto pa=arena.allocate(size_t(n)*t*4);
    Graph mg("dense_gemm_node_"+std::to_string(k)+"_"+std::to_string(n)+"_"+std::to_string(t));auto ma=mg.tensor({k,t},syn_type_bf16,aa),mw=mg.tensor({k,n},syn_type_bf16,wa),mp=mg.tensor({n,t},syn_type_float,pa);mg.builder.node({"gemm",{mg.get(ma),mg.get(mw)},{mg.get(mp)},synGEMMParams{false,true}});mg.compile(cache);double mm=run(mg,30);
    auto fa=arena.allocate(x.size()*2);Graph fg("dense_floor_"+std::to_string(k)+"_"+std::to_string(t));auto fi=fg.tensor({k,t},syn_type_bf16,xa),fo=fg.tensor({k,t},syn_type_bf16,fa);fg.builder.node({"relu_fwd_bf16",{fg.get(fi)},{fg.get(fo)},{}});fg.compile(cache);double floor=run(fg,30);
    std::cout<<"timing graph_us="<<whole<<" activation_us="<<at<<" gemm_us="<<mm<<" floor_us="<<floor<<" weight_Bps="<<(t==1&&whole>floor?double(wt.size()*2)/((whole-floor)*1e-6):0)<<'\n';
  }
  return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
