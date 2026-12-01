// Verify indexer score and selection as one graph.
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

int main(int argc,char** argv) {
  try {
    if(argc!=8)throw std::invalid_argument("expected cache directory L M k offset input-dir capture-or-bench");
    const size_t L=std::stoul(argv[2]), M=std::stoul(argv[3]), K=std::stoul(argv[4]);
    const int32_t offset=std::stoi(argv[5]); const std::string dir=argv[6], mode=argv[7];
    if(!L||L>1048576||!M||!K||offset<0||(mode!="capture"&&mode!="bench"))throw std::invalid_argument("invalid arguments");
    const size_t P=(L+127)&~size_t(127), W=((P+2047)/2048)*64;
    auto read=[&](const char* name,size_t size){std::vector<uint8_t> data(size);std::ifstream f(dir+"/"+name+".bin",std::ios::binary);if(!f.read(reinterpret_cast<char*>(data.data()),size)||f.peek()!=EOF)throw std::runtime_error(std::string("bad input ")+name);return data;};
    auto q=read("q",M*32*128*2), keys=read("index_k",L*128*2), weights=read("weights",M*32*2), limit=read("limit",M*4);
    std::vector<uint16_t> scores(M*P,0x7fc0);std::vector<int32_t> indices(M*K,0x55555555);
    DeviceRuntime runtime(DeviceRuntime::Config::from_environment()); gaudirt::testing::TestDeviceSlab arena(runtime.device_id(), 2ULL*1024*1024*1024);RecipeCache cache(argv[1]);
    auto qa=arena.allocate(q.size()),ka=arena.allocate(keys.size()),wa=arena.allocate(weights.size()),la=arena.allocate(limit.size()),sa=arena.allocate(scores.size()*2),oa=arena.allocate(indices.size()*4);
    arena.copy_h2d_sync(runtime.h2d_stream(),q.data(),qa,q.size());arena.copy_h2d_sync(runtime.h2d_stream(),keys.data(),ka,keys.size());arena.copy_h2d_sync(runtime.h2d_stream(),weights.data(),wa,weights.size());arena.copy_h2d_sync(runtime.h2d_stream(),limit.data(),la,limit.size());
    arena.copy_h2d_sync(runtime.h2d_stream(),scores.data(),sa,scores.size()*2);arena.copy_h2d_sync(runtime.h2d_stream(),indices.data(),oa,indices.size()*4);
    using namespace gaudirt::generic;
    const auto name="indexer_score_harness_v1_"+mode+"_"+std::to_string(L)+"_"+std::to_string(M)+"_"+std::to_string(K)+"_"+std::to_string(offset);
    Graph graph(name);
    auto tq=graph.tensor({128,32,M},syn_type_bf16,qa),tk=graph.tensor({128,L},syn_type_bf16,ka),tw=graph.tensor({32,M},syn_type_bf16,wa),tl=graph.tensor({M},syn_type_int32,la),to=graph.tensor({K,M},syn_type_int32,oa);
    if(mode=="capture")graph.addresses.push_back(sa);
    IndexSelectShape sel{};sel.tokens=M;sel.positions=L;sel.k=int32_t(K);sel.offset=offset;sel.index_heads=32;sel.index_dim=128;sel.debug_scores_slot=mode=="capture"?5:-1;
    emit_index_score_select(graph.builder,sel,graph.get(tq),graph.get(tk),graph.get(tw),graph.get(tl),graph.get(to));graph.compile(cache);
    auto ws=arena.ensure_workspace(graph.recipe.workspace);auto launch=[&]{graph.launch(runtime,ws);};launch();
    if(mode=="capture") {
      arena.copy_d2h_sync(runtime.d2h_stream(),sa,scores.data(),scores.size()*2);arena.copy_d2h_sync(runtime.d2h_stream(),oa,indices.data(),indices.size()*4);
      auto write=[&](const char* name,const void* data,size_t bytes){std::ofstream f(dir+"/"+name+".bin",std::ios::binary);if(!f.write(static_cast<const char*>(data),bytes))throw std::runtime_error("output write failed");};
      write("device_scores",scores.data(),scores.size()*2);write("device_indices",indices.data(),indices.size()*4);
    }
    else {
      std::vector<double> samples;for(int i=0;i<35;++i){auto a=std::chrono::steady_clock::now();launch();auto b=std::chrono::steady_clock::now();if(i>=5)samples.push_back(std::chrono::duration<double,std::milli>(b-a).count());}std::sort(samples.begin(),samples.end());std::cout<<"full M="<<M<<" L="<<L<<" median_ms="<<samples[samples.size()/2]<<std::endl;
      const auto ra=arena.allocate(L*32*M*2),ga=arena.allocate(W*M*4),ea=arena.allocate(W*M*4);
      for(const std::string node:{"product","score","mark","emit","floor"}) {
        Graph g("index_score_node_v1_"+node+"_"+std::to_string(L)+"_"+std::to_string(M)+"_"+std::to_string(K)+"_"+std::to_string(offset));
        if(node=="product") {
          auto qn=g.tensor({128,32,M},syn_type_bf16,qa),kn=g.tensor({128,L,1},syn_type_bf16,ka),rn=g.tensor({L,32,M},syn_type_bf16,ra);synGEMMParams p{false,true};g.builder.node({"batch_gemm",{g.get(qn),g.get(kn)},{g.get(rn)},p});
        }else if(node=="score") {
          auto r=g.tensor({L,32,M},syn_type_bf16,ra),w=g.tensor({32,M},syn_type_bf16,wa),l=g.tensor({M},syn_type_int32,la),s=g.tensor({P,M},syn_type_bf16,sa);g.builder.node({"gk_indexer_score_bf16_v1",{g.get(r),g.get(w),g.get(l)},{g.get(s)},{}});
        }else if(node=="mark") {
          auto s=g.tensor({P,M},syn_type_bf16,sa),l=g.tensor({M},syn_type_int32,la),a=g.tensor({W,M},syn_type_int32,ga),b=g.tensor({W,M},syn_type_int32,ea);int32_t k=K;g.builder.node({"gk_topk_mark_bf16_v1",{g.get(s),g.get(l)},{g.get(a),g.get(b)},k});
        }else if(node=="emit") {
          auto a=g.tensor({W,M},syn_type_int32,ga),b=g.tensor({W,M},syn_type_int32,ea),o=g.tensor({K,M},syn_type_int32,oa);int32_t p[2]{int32_t(K),offset};g.builder.node({"gk_topk_emit_i32_v1",{g.get(a),g.get(b)},{g.get(o)},pack_node_params(p)});
        }else {
          auto a=g.tensor({128,1},syn_type_bf16,qa),o=g.tensor({128,1},syn_type_bf16,oa);g.builder.node({"gk_add_bf16_v1",{g.get(a),g.get(a)},{g.get(o)},{}});
        }
        g.compile(cache);auto workspace=arena.ensure_workspace(g.recipe.workspace);std::vector<double> one;
        for(int i=0;i<35;++i){auto a=std::chrono::steady_clock::now();g.launch(runtime,workspace);auto b=std::chrono::steady_clock::now();if(i>=5)one.push_back(std::chrono::duration<double,std::milli>(b-a).count());}
        std::sort(one.begin(),one.end());std::cout<<node<<" M="<<M<<" L="<<L<<" median_ms="<<one[one.size()/2]<<std::endl;
      }
    }
    return 0;
  }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}
