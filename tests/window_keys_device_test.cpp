// SPDX-License-Identifier: Apache-2.0
#include "part_harness.hpp"
#include "../src/bridge/parts/window_keys.hpp"
#include "../src/bridge/parts/sparse_attention.hpp"
#include <iostream>
#include <random>
#include <set>

using namespace gaudirt::runtime;
using namespace gaudirt::generic;

int main(int argc,char** argv) {
  try {
    if(argc!=6)throw std::invalid_argument("expected cache P synthetic|synthetic2|latency|layer0|layer1 truth-root-or-- T");
    const size_t P=std::stoul(argv[2]), timing_tokens=std::stoul(argv[5]);
    const std::string mode=argv[3],truth=argv[4];
    const bool frozen=mode=="layer0"||mode=="layer1",timing=mode=="latency";
    if(!frozen&&!timing&&mode!="synthetic"&&mode!="synthetic2")throw std::invalid_argument("invalid mode");
    constexpr size_t D=512,H=64,W=128; const size_t S=frozen?1:(timing?timing_tokens:(mode=="synthetic2"?2:3));
    const size_t ring_base=17,step_base=ring_base+S*128+9;
    if(!S||P<step_base+std::max<size_t>(timing_tokens,134))throw std::invalid_argument("pool too small");
    DeviceRuntime runtime(DeviceRuntime::Config::from_environment());RecipeCache cache(argv[1]);
    gaudirt::testing::TestDeviceSlab arena(runtime.device_id(),P*D*2+512ULL*1024*1024);
    std::vector<uint16_t> pool(P*D,0x3f00);
    const auto pool_addr=part_test::stage(arena,runtime,pool.data(),pool.size()*2);
    std::mt19937 rng(42);std::uniform_real_distribution<float> dist(-1.f,1.f);
    const int steps=frozen||mode=="synthetic"||mode=="synthetic2"?5:1;
    for(int step=0;step<steps;++step) {
      std::vector<int32_t> seq,pos,first;
      if(frozen) {const int count=step?1:64;for(int i=0;i<count;++i){seq.push_back(0);pos.push_back(step?63+step:i);first.push_back(step?63+step:0);}}
      else if(timing) {for(size_t s=0;s<S;++s){seq.push_back(s);pos.push_back(200);first.push_back(200);}}
      else if(step==0) {for(size_t s=0;s<S;++s){const int n=s==0?130:(s==1?3:1);for(int p=0;p<n;++p){seq.push_back(s);pos.push_back(p);first.push_back(0);}}}
      else {for(size_t s=0;s<S;++s){seq.push_back(s);pos.push_back((s==0?129:s==1?2:0)+step);first.push_back(pos.back());}}
      const size_t T=seq.size(); if(step_base+T>P)throw std::invalid_argument("pool step region too small");
      std::vector<uint16_t> kv(T*D),q(T*H*D),out=part_test::bf16_sentinel(T*H*D),frozen_output;
      std::vector<float> sink(H);std::vector<int32_t> frozen_idx;
      if(frozen) {
        const auto layer=mode=="layer0"?0:1;
        const auto prefix=step?"decode_"+std::to_string(step):std::string("prefill");
        const auto dir=std::filesystem::path(truth)/(prefix+"_"+std::to_string(layer));
        kv=part_test::read_named<uint16_t>(dir,"window_kv",T*D);q=part_test::read_named<uint16_t>(dir,"q",T*H*D);
        sink=part_test::read_named<float>(dir,"sink",H);frozen_output=part_test::read_named<uint16_t>(dir,"output",T*H*D);
        frozen_idx=part_test::read_named<int32_t>(dir,"indices",T*(step?128:64));
      } else {for(auto&v:kv)v=part_test::narrow(dist(rng));for(auto&v:q)v=part_test::narrow(dist(rng));for(auto&v:sink)v=dist(rng);}
      auto expected=pool;std::vector<int32_t> mask(T*W,-1),gather(T*W),actual_m(T*W,0x55555555),actual_g(actual_m);
      for(size_t t=0;t<T;++t) {
        bool multi=(t>0&&seq[t-1]==seq[t])||(t+1<T&&seq[t+1]==seq[t]);
        bool prefill=pos[t]!=first[t]||multi;
        bool ring_write=t+128>=T||seq[t+128]!=seq[t];
        if(prefill)std::copy_n(kv.begin()+t*D,D,expected.begin()+(step_base+t)*D);
        if(ring_write)std::copy_n(kv.begin()+t*D,D,expected.begin()+(ring_base+seq[t]*128+(pos[t]&127))*D);
        for(size_t j=0;j<W;++j){int k=pos[t]-127+int(j);if(k>=0){int idx=prefill?int(step_base+t)-(pos[t]-k):int(ring_base+seq[t]*128+(k&127));mask[t*W+j]=idx;gather[t*W+j]=idx;}}
      }
      auto ka=part_test::stage(arena,runtime,kv.data(),kv.size()*2),seq_a=part_test::stage(arena,runtime,seq.data(),seq.size()*4),pos_a=part_test::stage(arena,runtime,pos.data(),pos.size()*4),first_a=part_test::stage(arena,runtime,first.data(),first.size()*4);
      auto qa=part_test::stage(arena,runtime,q.data(),q.size()*2),sa=part_test::stage(arena,runtime,sink.data(),sink.size()*4);
      auto ga=part_test::stage(arena,runtime,actual_g.data(),actual_g.size()*4),ma=part_test::stage(arena,runtime,actual_m.data(),actual_m.size()*4),oa=part_test::stage(arena,runtime,out.data(),out.size()*2);
      std::vector<float> scores=part_test::f32_sentinel(T*H*W);auto probs=part_test::bf16_sentinel(T*H*W),tile=part_test::bf16_sentinel(T*W*D);
      auto score_a=part_test::stage(arena,runtime,scores.data(),scores.size()*4),prob_a=part_test::stage(arena,runtime,probs.data(),probs.size()*2),tile_a=part_test::stage(arena,runtime,tile.data(),tile.size()*2);
      const auto name="window_chain_v1_"+std::to_string(P)+"_"+std::to_string(T)+"_"+std::to_string(S)+"_"+std::to_string(timing);
      part_test::Graph graph(name);
      auto tk=graph.tensor({D,T},syn_type_bf16,ka),tseq=graph.tensor({T},syn_type_int32,seq_a),tpos=graph.tensor({T},syn_type_int32,pos_a),tf=graph.tensor({T},syn_type_int32,first_a),tp=graph.tensor({D,P},syn_type_bf16,pool_addr);
      auto tq=graph.tensor({D,H,T},syn_type_bf16,qa),ts=graph.tensor({H},syn_type_float,sa),tg=graph.tensor({W,T},syn_type_int32,ga),tm=graph.tensor({W,T},syn_type_int32,ma),to=graph.tensor({D,H,T},syn_type_bf16,oa);
      graph.addresses.push_back(pool_addr);auto pool_out=graph.get(tp);
      emit_window_keys(graph.builder,WindowKeysShape{.tokens=T,.sequences=S,.pool_rows=P,.ring_base=ring_base,.step_base=step_base,.pool_input_slot=4,.pool_output_slot=10,.key_width=D,.window_size=W},graph.get(tk),graph.get(tseq),graph.get(tpos),graph.get(tf),pool_out,graph.get(tg),graph.get(tm));
      SparseAttentionShape shape{};shape.tokens=T;shape.pool_rows=P;shape.keys=W;shape.num_heads=H;shape.head_dim=D;shape.softmax_scale=0.04419417382415922f;
      if(!timing){graph.addresses.push_back(score_a);graph.addresses.push_back(prob_a);graph.addresses.push_back(tile_a);shape.debug_scores_slot=11;shape.debug_probabilities_slot=12;shape.debug_gathered_slot=13;}
      emit_sparse_attention(graph.builder,shape,graph.get(tq),pool_out,graph.get(tg),graph.get(tm),graph.get(ts),graph.get(to));
      graph.compile(cache);auto workspace=arena.ensure_workspace(graph.recipe.workspace);graph.launch(runtime,workspace);
      part_test::retrieve(arena,runtime,ga,actual_g);part_test::retrieve(arena,runtime,ma,actual_m);part_test::retrieve(arena,runtime,oa,out);part_test::require_written(out);
      part_test::require_exact(actual_g,gather);part_test::require_exact(actual_m,mask);
      part_test::retrieve(arena,runtime,pool_addr,pool);part_test::require_exact(pool,expected);
      if(frozen)for(size_t t=0;t<T;++t){std::set<int32_t> a,b;for(size_t j=0;j<W;++j)if(mask[t*W+j]>=0)a.insert(mask[t*W+j]);const size_t rw=step?128:64;for(size_t j=0;j<rw;++j){int x=frozen_idx[t*rw+j];if(x>=0)b.insert(step?int(ring_base)+x:int(step_base)+x);}if(a!=b)throw std::runtime_error("frozen attended-key set mismatch");}
      if(!timing){part_test::retrieve(arena,runtime,score_a,scores);part_test::retrieve(arena,runtime,prob_a,probs);part_test::retrieve(arena,runtime,tile_a,tile);part_test::require_written(scores);part_test::require_written(probs);part_test::require_written(tile);
        for(size_t t=0;t<T;++t)for(size_t j=0;j<W;++j)for(size_t d=0;d<D;++d)if(tile[(t*W+j)*D+d]!=pool[size_t(gather[t*W+j])*D+d])throw std::runtime_error("gather tile mismatch");
      }
      std::vector<double> exact(out.size());std::vector<uint16_t> p_ref(probs.size()),o_ref(out.size());double score_rel=0,score_abs=0,sum_error=0;int prob_steps=0;constexpr double scale=0.04419417382415922;
      for(size_t t=0;t<T;++t)for(size_t h=0;h<H;++h) {
        std::vector<double> logits(W);double maximum=sink[h],rowmax=0,rowerror=0;
        for(size_t j=0;j<W;++j){double dot=0;for(size_t d=0;d<D;++d)dot+=double(part_test::widen(q[(t*H+h)*D+d]))*part_test::widen(pool[size_t(gather[t*W+j])*D+d]);if(!timing){rowmax=std::max(rowmax,std::abs(dot));rowerror=std::max(rowerror,std::abs(dot-scores[(t*H+h)*W+j]));}if(mask[t*W+j]>=0){logits[j]=dot*scale;maximum=std::max(maximum,logits[j]);}}
        if(!timing){score_rel=std::max(score_rel,rowmax?rowerror/rowmax:0);score_abs=std::max(score_abs,rowerror);}
        double den=std::exp(sink[h]-maximum);for(size_t j=0;j<W;++j)if(mask[t*W+j]>=0){logits[j]=std::exp(logits[j]-maximum);den+=logits[j];}
        double actual_sum=std::exp(sink[h]-maximum)/den;
        for(size_t j=0;j<W;++j)if(!timing){const double ref=mask[t*W+j]>=0?logits[j]/den:0;auto bits=part_test::narrow_double(ref);p_ref[(t*H+h)*W+j]=bits;prob_steps=std::max(prob_steps,std::abs(part_test::ordered(bits)-part_test::ordered(probs[(t*H+h)*W+j])));if(mask[t*W+j]<0&&probs[(t*H+h)*W+j]!=0)throw std::runtime_error("masked probability nonzero");actual_sum+=part_test::widen(probs[(t*H+h)*W+j]);}
        if(!timing)sum_error=std::max(sum_error,std::abs(actual_sum-1));
        for(size_t d=0;d<D;++d){double sum=0;float stage_sum=0;for(size_t j=0;j<W;++j){if(mask[t*W+j]>=0)sum+=logits[j]*part_test::widen(pool[size_t(gather[t*W+j])*D+d]);if(!timing)stage_sum+=part_test::widen(probs[(t*H+h)*W+j])*part_test::widen(tile[(t*W+j)*D+d]);}exact[(t*H+h)*D+d]=sum/den;if(!timing)o_ref[(t*H+h)*D+d]=part_test::narrow(stage_sum);}
      }
      auto result=part_test::compare_bf16(out,exact,D);double max_abs=0;
      for(size_t i=0;i<out.size();++i)max_abs=std::max(max_abs,std::abs(double(part_test::widen(out[i]))-exact[i]));
      std::cout<<"mode="<<mode<<" step="<<step<<" T="<<T<<" P="<<P<<" pool_exact=1 index_exact=1 scores_max_abs="<<score_abs<<" scores_row_scaled="<<score_rel<<" prob_steps="<<prob_steps<<" max_sum_error="<<sum_error<<" max_abs="<<max_abs<<" different="<<result.different_fraction<<" gt1="<<result.significant_gt1_fraction<<" near="<<result.near_zero_max_abs<<" row_l2="<<result.max_row_relative_l2;
      if(!timing){auto pp=part_test::compare_bf16(probs,p_ref,W),oo=part_test::compare_bf16(out,o_ref,D);std::cout<<" prob_differ="<<pp.different_fraction<<" prob_gt1="<<pp.significant_gt1_fraction<<" prob_near="<<pp.near_zero_max_abs<<" prob_row_l2="<<pp.max_row_relative_l2<<" stage_out_differ="<<oo.different_fraction<<" stage_out_gt1="<<oo.significant_gt1_fraction<<" stage_out_near="<<oo.near_zero_max_abs<<" stage_out_row_l2="<<oo.max_row_relative_l2;if(oo.significant_gt1_fraction>0)throw std::runtime_error("output stage exceeds one BF16 step");}
      if(frozen){auto v=part_test::compare_bf16(out,frozen_output,D);double e=0;for(size_t i=0;i<out.size();++i)e=std::max(e,std::abs(double(part_test::widen(out[i]))-part_test::widen(frozen_output[i])));std::cout<<" frozen_max_abs="<<e<<" frozen_differ="<<v.different_fraction<<" frozen_gt1="<<v.significant_gt1_fraction<<" frozen_near="<<v.near_zero_max_abs<<" frozen_row_l2="<<v.max_row_relative_l2;}
      if(timing){auto v=part_test::measure([&]{graph.launch(runtime,workspace);});auto floor=part_test::floor(runtime,cache,T);std::cout<<" chain_ms="<<v.median_ms<<" floor_ms="<<floor.median_ms;}
      std::cout<<std::endl;
      if(result.max_row_relative_l2>1e-2||score_rel>1e-4||prob_steps>1||sum_error>0.004)throw std::runtime_error("window chain precision failure");
    }
    return 0;
  }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}
