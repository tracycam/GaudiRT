// SPDX-License-Identifier: Apache-2.0
#include "part_harness.hpp"
#include "gaudirt/runtime/recipe_cache.hpp"
#include <iostream>
using namespace gaudirt::runtime;
void test(DeviceRuntime& rt,RecipeCache& cache,bool weighted,float weight){
  constexpr size_t width=2304,rows=4;const float gates[]={-80,-87,-88,-89,-90,-100,-104},ups[]={1,-1,10,0.001f};
  std::vector<uint16_t>x(rows*width*2),actual(rows*width,0x7fc1),ref(rows*width),aq(rows*width,0x7fc1),rq(rows*width,0x7fc1);std::vector<float> weights(rows*64,weight);
  for(size_t r=0;r<rows;++r)for(size_t j=0;j<width;++j){float g=(r==0&&j%4==0)?-50.f:gates[(j/4)%7],u=ups[j%4];if(r==0&&j%32==31){g=2;u=1;}if(r==0&&j==1){g=-50;u=10;}if(r>=2)g=r==2?1.f:10.f;x[r*width*2+j]=part_test::narrow(g);x[r*width*2+width+j]=r>=2?(r==2?0x0008:0x007f):part_test::narrow(u);g=part_test::widen(x[r*width*2+j]);u=part_test::widen(x[r*width*2+width+j]);float v=(g/(1.f+std::exp(-g)))*u;if(weighted)v=weight==0.f?0.f:v*weight;ref[r*width+j]=part_test::narrow(v);}
  gaudirt::testing::TestDeviceSlab arena(rt.device_id(),32ULL*1024*1024);auto stage=[&](const auto& v){return part_test::stage(arena,rt,v.data(),v.size()*sizeof(v[0]));};
  auto xa=stage(x),wa=stage(weights),ya=stage(actual),ra=stage(ref),aa=stage(aq),ba=stage(rq);
  part_test::Graph graph(std::string("swiglu_tail_")+(weighted?std::to_string(weight):"plain"));auto in=graph.tensor({width*2,rows},syn_type_bf16,xa),out=graph.tensor({width,rows},syn_type_bf16,ya),refin=graph.tensor({width,rows},syn_type_bf16,ra),aqout=graph.tensor({width,rows},syn_type_bf16,aa),rqout=graph.tensor({width,rows},syn_type_bf16,ba);
  if(weighted){auto w=graph.tensor({64,rows},syn_type_float,wa);graph.builder.node({"gk_swiglu_clamp_bf16_v1",{graph.get(in),graph.get(w)},{graph.get(out)},10.0f});}
  else graph.builder.node({"gk_swiglu_clamp_bf16_v1",{graph.get(in)},{graph.get(out)},10.0f});
  graph.builder.node({"gk_act_qdq_fp8_g32_bf16_v1",{graph.get(out)},{graph.get(aqout)},{}});graph.builder.node({"gk_act_qdq_fp8_g32_bf16_v1",{graph.get(refin)},{graph.get(rqout)},{}});
  graph.compile(cache);auto ws=arena.ensure_workspace(graph.recipe.workspace);graph.launch(rt,ws);part_test::retrieve(arena,rt,ya,actual);part_test::retrieve(arena,rt,aa,aq);part_test::retrieve(arena,rt,ba,rq);
  size_t tails=0,qdq_diff=0;double refmax=0,devmax=0;for(size_t r=0;r<rows;++r)for(size_t j=0;j<width;++j){size_t i=r*width+j;float g=part_test::widen(x[r*width*2+j]),u=part_test::widen(x[r*width*2+width+j]),v=(g/(1.f+std::exp(-g)))*u;if(weighted)v*=weight;float a=std::abs(part_test::widen(actual[i])),b=std::abs(part_test::widen(ref[i]));if(std::abs(v)>=std::ldexp(1.f,-60)?std::abs(part_test::ordered(actual[i])-part_test::ordered(ref[i]))>1:a>=std::ldexp(1.f,-59))throw std::runtime_error("absolute contract");if(g<=-80){++tails;refmax=std::max(refmax,double(b));devmax=std::max(devmax,double(a));}if(aq[i]!=rq[i]){if(!qdq_diff)std::cerr<<"first qdq index="<<i<<" expected=0x"<<std::hex<<rq[i]<<" actual=0x"<<aq[i]<<std::dec<<'\n';++qdq_diff;}}
  if(!weighted||weight==1.5f){for(size_t k=0;k<7;++k){size_t i=width+4*k;std::cout<<"tail_gate="<<gates[k]<<" weight="<<(weighted?weight:1.f)<<" reference="<<part_test::widen(ref[i])<<" device="<<part_test::widen(actual[i])<<'\n';}if(weighted)std::cout<<"ordinary_gate=-50 up=10 weight=1.5 reference="<<part_test::widen(ref[1])<<" device="<<part_test::widen(actual[1])<<'\n';}
  if(!weighted)for(size_t r=2;r<4;++r)std::cout<<"subnormal_gate="<<(r==2?1:10)<<" up=0x"<<std::hex<<(r==2?8:127)<<" reference=0x"<<ref[r*width]<<" device=0x"<<actual[r*width]<<std::dec<<'\n';
  std::cout<<"weighted="<<weighted<<" weight="<<weight<<" tails="<<tails<<" reference_max="<<refmax<<" device_max="<<devmax<<" qdq_differing="<<qdq_diff<<'\n';if(qdq_diff)throw std::runtime_error("tail QDQ mismatch");
}
void unused_row_test(DeviceRuntime& rt,RecipeCache& cache){
  constexpr size_t width=2304,rows=3;const uint16_t gates[]={0x7fc1,0x3f80,0x7f80,0xff80,0x3f80,0xbf80},ups[]={0x3f80,0x7fc1,0x7f80,0xff80,0x3f80,0xbf80};
  std::vector<uint16_t>x(rows*width*2),y(rows*width,0x7fc1);std::vector<float>w(rows*64);
  for(size_t r=0;r<rows;++r)for(size_t j=0;j<width;++j){x[r*width*2+j]=gates[j%6];x[r*width*2+width+j]=ups[j%6];}
  std::fill_n(w.data(),64,0.f);std::fill_n(w.data()+64,64,1.5f);std::fill_n(w.data()+128,64,-0.f);
  gaudirt::testing::TestDeviceSlab arena(rt.device_id(),32ULL*1024*1024);auto stage=[&](const auto& v){return part_test::stage(arena,rt,v.data(),v.size()*sizeof(v[0]));};auto xa=stage(x),wa=stage(w),ya=stage(y);
  part_test::Graph graph("swiglu_unused_row_mask");auto a=graph.tensor({width*2,rows},syn_type_bf16,xa),weight=graph.tensor({64,rows},syn_type_float,wa),out=graph.tensor({width,rows},syn_type_bf16,ya);
  graph.builder.node({"gk_swiglu_clamp_bf16_v1",{graph.get(a),graph.get(weight)},{graph.get(out)},10.0f});graph.compile(cache);auto ws=arena.ensure_workspace(graph.recipe.workspace);graph.launch(rt,ws);part_test::retrieve(arena,rt,ya,y);
  size_t bad=0;for(size_t j=0;j<width;++j)bad+=(y[j]!=0)+(y[2*width+j]!=0);auto expected=part_test::narrow((1.f/(1.f+std::exp(-1.f)))*1.5f);int steps=std::abs(part_test::ordered(y[width+4])-part_test::ordered(expected));
  std::cout<<"unused_row nonzero="<<bad<<" active_finite_steps="<<steps<<" active_nan_gate=0x"<<std::hex<<y[width]<<" active_nan_up=0x"<<y[width+1]<<" active_inf_pair=0x"<<y[width+2]<<std::dec<<'\n';
  if(bad||steps>1||y[width+2]==0)throw std::runtime_error("unused-row mask failure");
}
int main(int argc,char**argv){try{if(argc!=2&&argc!=3)throw std::invalid_argument("cache path [mask]");DeviceRuntime rt(DeviceRuntime::Config::from_environment());RecipeCache cache(argv[1]);unused_row_test(rt,cache);if(argc==2){test(rt,cache,false,1);for(float w:{0.f,0.001f,1.5f})test(rt,cache,true,w);}else if(std::string(argv[2])!="mask")throw std::invalid_argument("invalid mode");return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
