// SPDX-License-Identifier: Apache-2.0
#include "part_harness.hpp"
#include "../src/bridge/parts/experts.hpp"
#include <array>
#include <iostream>

using namespace gaudirt::runtime;
using namespace gaudirt::generic;
using part_test::Graph;
using Arena = gaudirt::testing::TestDeviceSlab;

static part_test::Timing floor(DeviceRuntime& rt, RecipeCache& cache) {
  Arena arena(rt.device_id(), 64ULL << 20);
  std::vector<uint16_t> in(128, 0x3f80), out(128, 0x7fc0);
  auto a=part_test::stage(arena,rt,in.data(),in.size()*2);
  auto b=part_test::stage(arena,rt,out.data(),out.size()*2);
  Graph g("gather_floor");auto x=g.tensor({128,1},syn_type_bf16,a), y=g.tensor({128,1},syn_type_bf16,b);
  g.builder.node({"add_fwd_bf16",{g.get(x),g.get(x)},{g.get(y)},std::monostate{}});
  g.compile(cache);auto ws=arena.ensure_workspace(g.recipe.workspace);
  return part_test::measure([&]{g.launch(rt,ws);},10,100);
}

static void random_case(DeviceRuntime& rt, RecipeCache& cache, size_t bytes,
                        int slots, int valid, bool repeated) {
  constexpr size_t E=48;bool fp32=bytes<=20480;size_t width=fp32?bytes/4:bytes;
  std::vector<uint8_t> table(E*bytes), out(slots*bytes,0xa5);
  for(size_t i=0;i<table.size();++i){uint32_t x=uint32_t(i)*0x9e3779b1u;x^=x>>15;table[i]=uint8_t(x);}
  std::vector<int32_t> ids(slots,-1);const int positions[6]{0,2,4,1,3,5};const int values[6]{47,0,21,46,5,1};
  for(int i=0;i<valid;++i)ids[slots==6?positions[i]:i]=repeated&&i==2?47:values[i];
  Arena arena(rt.device_id(),4ULL<<30);
  auto ta=part_test::stage(arena,rt,table.data(),table.size());
  auto ia=part_test::stage(arena,rt,ids.data(),ids.size()*sizeof(int32_t));
  auto oa=part_test::stage(arena,rt,out.data(),out.size());
  Graph g("row_gather_"+std::to_string(bytes)+"_"+std::to_string(slots));
  auto t=g.tensor({width,E},fp32?syn_type_float:syn_type_uint8,ta);
  auto i=g.tensor({size_t(slots)},syn_type_int32,ia);
  auto o=g.tensor({width,size_t(slots)},fp32?syn_type_float:syn_type_fp8_143,oa);
  emit_gather_rows(g.builder,{E,bytes,size_t(slots),fp32},g.get(t),g.get(i),g.get(o));
  g.compile(cache);auto ws=arena.ensure_workspace(g.recipe.workspace);g.launch(rt,ws);
  arena.copy_d2h_sync(rt.d2h_stream(),oa,out.data(),out.size());
  auto verify=[&](uint8_t sentinel){for(int s=0;s<slots;++s)for(size_t j=0;j<bytes;++j){uint8_t want=ids[s]<0?sentinel:table[size_t(ids[s])*bytes+j];if(out[size_t(s)*bytes+j]!=want)throw std::runtime_error("first mismatch offset="+std::to_string(size_t(s)*bytes+j)+" got="+std::to_string(out[size_t(s)*bytes+j])+" expected="+std::to_string(want));}};
  verify(0xa5);std::fill(out.begin(),out.end(),0);arena.copy_h2d_sync(rt.h2d_stream(),out.data(),oa,out.size());
  auto base=floor(rt,cache);auto tm=part_test::measure([&]{g.launch(rt,ws);},10,100);
  arena.copy_d2h_sync(rt.d2h_stream(),oa,out.data(),out.size());verify(0);
  double delta=tm.median_ms-base.median_ms;
  std::cout<<"RESULT bytes="<<bytes<<" slots="<<slots<<" valid="<<valid<<" fp32="<<fp32<<" floor="<<base.median_ms<<" floor_p90="<<base.p90_ms<<" median="<<tm.median_ms<<" p90="<<tm.p90_ms<<" difference="<<delta<<" gbps="<<(delta>0?valid*bytes/delta/1e6:0)<<" mismatches=0"<<std::endl;
}

static void real_case(DeviceRuntime& rt, RecipeCache& cache, const std::filesystem::path& dir) {
  constexpr size_t E=4,N=5120,K=2304;std::array<int32_t,E> ids{3,0,2,1};
  Arena arena(rt.device_id(),1ULL<<30);
  for(auto [name,bytes]:{std::pair{"up",size_t(4608*5120)},std::pair{"down",size_t(N*K)}}) {
    auto input=part_test::read_raw<uint8_t>(dir/(std::string(name)+"_codes.bin"),E*bytes);
    std::vector<uint8_t> result(E*bytes,0xa5);
    auto ta=part_test::stage(arena,rt,input.data(),input.size());auto ia=part_test::stage(arena,rt,ids.data(),sizeof(ids));auto oa=part_test::stage(arena,rt,result.data(),result.size());
    Graph g(std::string("real_")+name);auto t=g.tensor({bytes,E},syn_type_uint8,ta), i=g.tensor({E},syn_type_int32,ia),o=g.tensor({bytes,E},syn_type_fp8_143,oa);
    emit_gather_rows(g.builder,{E,bytes,E,false},g.get(t),g.get(i),g.get(o));g.compile(cache);g.launch(rt,arena.ensure_workspace(g.recipe.workspace));
    arena.copy_d2h_sync(rt.d2h_stream(),oa,result.data(),result.size());
    for(size_t s=0;s<E;++s)for(size_t j=0;j<bytes;++j)if(result[s*bytes+j]!=input[size_t(ids[s])*bytes+j])throw std::runtime_error("real gather mismatch offset="+std::to_string(s*bytes+j));
    std::cout<<"REAL "<<name<<" four experts exact"<<std::endl;
    if(std::string(name)=="down") {
      auto expected=part_test::read_raw<float>(dir/"down_sum.bin",E*N);std::vector<uint8_t> act(E*K,0x38);std::vector<float> actual(E*N,-99);
      auto aa=part_test::stage(arena,rt,act.data(),act.size());auto ya=part_test::stage(arena,rt,actual.data(),actual.size()*4);
      Graph m("real_down_mme");auto q=m.tensor({K,N,E},syn_type_fp8_143,oa),x=m.tensor({K,1,E},syn_type_fp8_143,aa),y=m.tensor({N,1,E},syn_type_float,ya);
      synGEMMParams mm{false,true};m.builder.node({"batch_gemm",{m.get(x),m.get(q)},{m.get(y)},mm});m.compile(cache);m.launch(rt,arena.ensure_workspace(m.recipe.workspace));
      arena.copy_d2h_sync(rt.d2h_stream(),ya,actual.data(),actual.size()*4);
      for(size_t s=0;s<E;++s)for(size_t r=0;r<N;++r)if(actual[s*N+r]!=expected[size_t(ids[s])*N+r])throw std::runtime_error("real MME mismatch offset="+std::to_string(s*N+r)+" got="+std::to_string(actual[s*N+r])+" expected="+std::to_string(expected[size_t(ids[s])*N+r]));
      std::cout<<"REAL down ungrouped exact="<<E*N<<std::endl;
    }
  }
}

int main(int argc,char**argv){try{
  if(argc<3)throw std::invalid_argument("usage: random BYTES SLOTS VALID [repeated] | real DIR");
  DeviceRuntime rt(DeviceRuntime::Config::from_environment());RecipeCache cache;
  if(std::string(argv[1])=="real")real_case(rt,cache,argv[2]);
  else if(std::string(argv[1])=="random" && (argc==5||argc==6)){
    size_t bytes=std::stoull(argv[2]);int slots=std::stoi(argv[3]),valid=std::stoi(argv[4]);
    if((bytes!=23592960&&bytes!=11796480&&bytes!=18432&&bytes!=20480&&bytes!=65792)||(slots!=1&&slots!=2&&slots!=6)||valid<0||valid>slots)throw std::invalid_argument("invalid random case");
    random_case(rt,cache,bytes,slots,valid,argc==6);
  }else throw std::invalid_argument("invalid mode");return 0;
 }catch(const std::exception&e){std::cerr<<"ERROR "<<e.what()<<std::endl;return 1;}}
