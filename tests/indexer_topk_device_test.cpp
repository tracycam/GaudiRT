// Verify the indexer top-k bitmap and emitter graph.
#include "part_harness.hpp"
#include "gaudirt/runtime/device_runtime.hpp"
#include "test_device_slab.hpp"
#include "gaudirt/runtime/recipe_cache.hpp"
#include "../src/bridge/graph_builder.hpp"
#include "../src/bridge/parts/index_select.hpp"

#include <perf_lib_layer_params.h>
#include <synapse_common_types.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace gaudirt::runtime;

using part_test::Graph;
using part_test::check;

int main(int argc, char** argv) {
  try {
    if (argc != 9) throw std::invalid_argument("expected cache directory L k M offset input-dir-or-synthetic timing(0/1) seed");
    const size_t L=std::stoul(argv[2]), K=std::stoul(argv[3]), M=std::stoul(argv[4]);
    const int32_t offset=std::stoi(argv[5]);
    const std::string dir=argv[6]; const bool timing=std::stoi(argv[7]);
    const size_t W=((L+2047)/2048)*64, pitch=W;
    if (!L || !K || !M || L>1048576 || offset<0) throw std::invalid_argument("invalid geometry");
    std::vector<uint16_t> scores(L*M);
    std::vector<int32_t> limits(M), gt(pitch*M,0x55555555), eq(gt), result(K*M,0x55555555);
    if (dir == "synthetic") {
      std::mt19937 rng(std::stoul(argv[8])); std::normal_distribution<float> normal(0.f,3.f);
      for (size_t r=0; r<M; ++r) {
        limits[r]=r%6==3 ? std::min<size_t>(L,37) : r%6==4 ? 0 : r%6==5 ? L/2 : L;
        for (size_t j=0; j<L; ++j) {
          float x=r%6==1 ? float(int(j%5)-2) : r%6==2 ? 0.75f : normal(rng);
          uint32_t bits=std::bit_cast<uint32_t>(x); bits+=0x7fff+((bits>>16)&1);
          scores[r*L+j]=r%6==5 && j%9==0 ? 0xff80 : uint16_t(bits>>16);
        }
      }
    } else {
      auto load=[&](const char* n,void* p,size_t size) { std::ifstream f(dir+"/"+n+".bin",std::ios::binary); if(!f.read(static_cast<char*>(p),size)||f.peek()!=EOF)throw std::runtime_error(std::string("bad input ")+n); };
      load("scores",scores.data(),scores.size()*2); load("limit",limits.data(),limits.size()*4);
    }
    DeviceRuntime runtime(DeviceRuntime::Config::from_environment()); gaudirt::testing::TestDeviceSlab arena(runtime.device_id(), 512ULL*1024*1024); RecipeCache cache(argv[1]);
    auto sa=arena.allocate(scores.size()*2), la=arena.allocate(limits.size()*4), ga=arena.allocate(gt.size()*4), ea=arena.allocate(eq.size()*4), oa=arena.allocate(result.size()*4);
    arena.copy_h2d_sync(runtime.h2d_stream(),scores.data(),sa,scores.size()*2); arena.copy_h2d_sync(runtime.h2d_stream(),limits.data(),la,limits.size()*4);
    arena.copy_h2d_sync(runtime.h2d_stream(),gt.data(),ga,gt.size()*4); arena.copy_h2d_sync(runtime.h2d_stream(),eq.data(),ea,eq.size()*4); arena.copy_h2d_sync(runtime.h2d_stream(),result.data(),oa,result.size()*4);
    int32_t mark_k=K, emit_params[2]{int32_t(K),offset};
    auto make=[&](const std::string& mode) {
      auto g=std::make_unique<Graph>("indexer_harness_v1_"+mode+"_"+std::to_string(L)+"_"+std::to_string(K)+"_"+std::to_string(M)+"_"+std::to_string(offset));
      if (mode=="floor") {
        const auto a=g->tensor({128,1},syn_type_bf16,sa), o=g->tensor({128,1},syn_type_bf16,oa);
        g->builder.node({"gk_add_bf16_v1",{g->get(a),g->get(a)},{g->get(o)},{}});
      } else if (mode=="emit") {
        const auto a=g->tensor({W,M},syn_type_int32,ga), b=g->tensor({W,M},syn_type_int32,ea), o=g->tensor({K,M},syn_type_int32,oa);
        g->builder.node({"gk_topk_emit_i32_v1",{g->get(a),g->get(b)},{g->get(o)},gaudirt::generic::pack_node_params(emit_params)});
      } else {
        const auto s=g->tensor({L,M},syn_type_bf16,sa), l=g->tensor({M},syn_type_int32,la);
        if(mode=="mark") {
          const auto a=g->tensor({W,M},syn_type_int32,ga), b=g->tensor({W,M},syn_type_int32,ea);
          g->builder.node({"gk_topk_mark_bf16_v1",{g->get(s),g->get(l)},{g->get(a),g->get(b)},mark_k});
        } else {
          const auto o=g->tensor({K,M},syn_type_int32,oa);
          g->addresses.push_back(ga);g->addresses.push_back(ea);
          gaudirt::generic::IndexSelectShape sel{};sel.tokens=M;sel.positions=L;sel.k=int32_t(K);sel.offset=offset;sel.debug_gt_slot=3;sel.debug_eq_slot=4;
          gaudirt::generic::emit_topk_select(g->builder,sel,g->get(s),g->get(l),g->get(o));
        }
      }
      g->compile(cache); return g;
    };
    auto launch=[&](Graph& g) {g.launch(runtime,arena.ensure_workspace(g.recipe.workspace));};
    auto verify=make("capture"); launch(*verify);
    arena.copy_d2h_sync(runtime.d2h_stream(),ga,gt.data(),gt.size()*4); arena.copy_d2h_sync(runtime.d2h_stream(),ea,eq.data(),eq.size()*4); arena.copy_d2h_sync(runtime.d2h_stream(),oa,result.data(),result.size()*4);
    auto key=[](uint16_t v){return (v&0x8000)?unsigned(v^0xffff):unsigned(v^0x8000);};
    for (size_t r=0;r<M;++r) {
      if(limits[r]<0 || size_t(limits[r])>L) throw std::invalid_argument("limit outside range");
      std::vector<std::pair<unsigned,int>> eligible;
      for (int j=0;j<limits[r];++j) if(scores[r*L+j]!=0xff80) eligible.emplace_back(key(scores[r*L+j]),j);
      std::sort(eligible.begin(),eligible.end(),[](auto a,auto b){return a.first!=b.first?a.first>b.first:a.second<b.second;});
      unsigned threshold=eligible.empty()?0xffff:eligible[std::min(K,eligible.size())-1].first;
      std::vector<uint32_t> ag(W),ae(W); std::vector<int> expected;
      for(auto [v,j]:eligible){if(v>threshold)ag[j/32]|=1u<<(j%32);if(v==threshold)ae[j/32]|=1u<<(j%32);}
      for(size_t w=0;w<W;++w) if(uint32_t(gt[r*pitch+w])!=ag[w]||uint32_t(eq[r*pitch+w])!=ae[w]) throw std::runtime_error("bitmap mismatch row="+std::to_string(r)+" word="+std::to_string(w)+" actual="+std::to_string(uint32_t(eq[r*pitch+w]))+" expected="+std::to_string(ae[w]));
      for(size_t j=0;j<std::min(K,eligible.size());++j)expected.push_back(eligible[j].second+offset);
      std::sort(expected.begin(),expected.end()); expected.resize(K,-1);
      for(size_t j=0;j<K;++j)if(result[r*K+j]!=expected[j])throw std::runtime_error("index mismatch row="+std::to_string(r)+" slot="+std::to_string(j));
    }
    {
      using namespace gaudirt::generic;
      const auto name = "indexer_part_"+std::to_string(L)+"_"+std::to_string(K)+"_"+std::to_string(M)+"_"+std::to_string(offset);
      Graph part_graph(name);
      auto s=part_graph.tensor({L,M},syn_type_bf16,sa), l=part_graph.tensor({M},syn_type_int32,la), o=part_graph.tensor({K,M},syn_type_int32,oa);
      IndexSelectShape sel{};sel.tokens=M;sel.positions=L;sel.k=int32_t(K);sel.offset=offset;
      emit_topk_select(part_graph.builder,sel,part_graph.get(s),part_graph.get(l),part_graph.get(o));
      part_graph.compile(cache);
      const auto workspace=arena.ensure_workspace(part_graph.recipe.workspace);
      auto submit=[&] {part_graph.launch(runtime,workspace);};
      std::vector<int32_t> sentinel(result.size(),0x55555555);
      arena.copy_h2d_sync(runtime.h2d_stream(),sentinel.data(),oa,sentinel.size()*4);
      submit();
      std::vector<int32_t> part(result.size()); arena.copy_d2h_sync(runtime.d2h_stream(),oa,part.data(),part.size()*4);
      if(part!=result) throw std::runtime_error("emitted part differs from captured graph");
      if(timing) {std::vector<double> ms; for(int i=0;i<35;++i){auto start=std::chrono::steady_clock::now();submit();auto end=std::chrono::steady_clock::now();if(i>=5)ms.push_back(std::chrono::duration<double,std::milli>(end-start).count());}std::sort(ms.begin(),ms.end());std::cout<<"full L="<<L<<" k="<<K<<" M="<<M<<" median_ms="<<ms[ms.size()/2]<<std::endl;}
    }
    if(dir!="synthetic") {std::ofstream f(dir+"/device.bin",std::ios::binary);if(!f.write(reinterpret_cast<char*>(result.data()),result.size()*4))throw std::runtime_error("output write failed");}
    std::cout<<"L="<<L<<" k="<<K<<" M="<<M<<" exact=true"<<std::endl;
    if(timing) for(const std::string mode:{"mark","emit","floor"}) {
      auto g=make(mode); std::vector<double> ms;
      for(int i=0;i<35;++i){auto start=std::chrono::steady_clock::now();launch(*g);auto end=std::chrono::steady_clock::now();if(i>=5)ms.push_back(std::chrono::duration<double,std::milli>(end-start).count());}
      std::sort(ms.begin(),ms.end());std::cout<<mode<<" L="<<L<<" k="<<K<<" M="<<M<<" median_ms="<<ms[ms.size()/2]<<std::endl;
    }
    return 0;
  } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
