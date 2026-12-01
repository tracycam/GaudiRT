// SPDX-License-Identifier: Apache-2.0
#include "part_harness.hpp"
#include "../src/bridge/parts/experts.hpp"
#include <iostream>
#include <random>
using namespace gaudirt::generic;
using namespace gaudirt::runtime;
using part_test::Graph;

static void run(DeviceRuntime& rt,RecipeCache& cache,size_t n,size_t t,size_t e,bool grouped,bool pair_rows) {
  std::mt19937 rng(n+t+e+pair_rows);std::normal_distribution<float> dist;
  std::vector<float>x(n*t*e),rs(64*t*(pair_rows?e:1)),cs(n*e);
  std::vector<uint16_t> y(x.size(),0x7fc1);
  for(auto&v:x)v=dist(rng);
  for(size_t r=0;r<rs.size()/64;++r)std::fill_n(rs.data()+r*64,64,std::ldexp(1.f,int(rng()%11)-5));
  for(auto&v:cs)v=std::ldexp(1.f,int(rng()%11)-5);
  gaudirt::testing::TestDeviceSlab arena(rt.device_id(),256ULL<<20);
  auto xa=part_test::stage(arena,rt,x.data(),x.size()*4),ra=part_test::stage(arena,rt,rs.data(),rs.size()*4),ca=part_test::stage(arena,rt,cs.data(),cs.size()*4),ya=part_test::stage(arena,rt,y.data(),y.size()*2);
  Graph g("expert_scale_"+std::to_string(n)+"_"+std::to_string(t)+"_"+std::to_string(e)+"_"+std::to_string(pair_rows));
  auto tx=g.tensor(grouped?std::vector<uint64_t>{n,t,e}:std::vector<uint64_t>{n,t},syn_type_float,xa);
  auto tr=g.tensor(pair_rows?std::vector<uint64_t>{64,t,e}:std::vector<uint64_t>{64,t},syn_type_float,ra);
  auto tc=g.tensor(grouped?std::vector<uint64_t>{n,e}:std::vector<uint64_t>{n},syn_type_float,ca);
  auto ty=g.tensor(grouped?std::vector<uint64_t>{n,t,e}:std::vector<uint64_t>{n,t},syn_type_bf16,ya);
  emit_expert_scale(g.builder,{t,n,e,grouped,pair_rows},g.get(tx),g.get(tr),g.get(tc),g.get(ty));
  g.compile(cache);g.launch(rt,arena.ensure_workspace(g.recipe.workspace));part_test::retrieve(arena,rt,ya,y);
  for(size_t slot=0;slot<e;++slot)for(size_t row=0;row<t;++row)for(size_t col=0;col<n;++col){size_t i=(slot*t+row)*n+col;auto expected=part_test::narrow((x[i]*rs[((pair_rows?slot:0)*t+row)*64])*cs[slot*n+col]);if(y[i]!=expected)throw std::runtime_error("scale mismatch i="+std::to_string(i)+" got="+std::to_string(y[i])+" expected="+std::to_string(expected));}
  std::cout<<"SCALE PASS n="<<n<<" t="<<t<<" e="<<e<<" grouped="<<grouped<<" pair="<<pair_rows<<std::endl;
}
int main(){try{DeviceRuntime rt(DeviceRuntime::Config::from_environment());RecipeCache c;run(rt,c,4608,1,1,false,false);for(bool p:{false,true}){run(rt,c,4608,1,6,true,p);run(rt,c,5120,3,4,true,p);}return 0;}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
