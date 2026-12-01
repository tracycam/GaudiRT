// SPDX-License-Identifier: Apache-2.0
// End-to-end sparse-attention part against FP64 attention.
#include "part_harness.hpp"
#include "../src/bridge/parts/sparse_attention.hpp"
#include <iostream>
#include <random>

using namespace gaudirt::runtime;
using namespace gaudirt::generic;

int main(int argc, char** argv) {
  try {
    if (argc != 9)
      throw std::invalid_argument("expected cache T P W pattern truth-dir-or-- raw-index-width check-or-bench");
    const size_t T=std::stoul(argv[2]), P=std::stoul(argv[3]), W=std::stoul(argv[4]);
    const std::string pattern=argv[5], truth=argv[6], mode=argv[8];
    const size_t raw_width=std::stoul(argv[7]);
    if (!T || !P || (W!=128 && W!=640) || raw_width>W || (mode!="check" && mode!="bench"))
      throw std::invalid_argument("invalid sparse attention geometry");
    constexpr size_t H=64, D=512;
    std::vector<uint16_t> q(T*H*D), pool(P*D), out=part_test::bf16_sentinel(T*H*D);
    std::vector<int32_t> mask(T*W,-1), gather(T*W);
    std::vector<float> sink(H);
    if (truth!="-") {
      q=part_test::read_named<uint16_t>(truth,"q",q.size());
      pool=part_test::read_named<uint16_t>(truth,"kv",pool.size());
      sink=part_test::read_named<float>(truth,"sink",H);
      auto indices=part_test::read_named<int32_t>(truth,"indices",T*raw_width);
      for(size_t t=0;t<T;++t) std::copy_n(indices.begin()+t*raw_width,raw_width,mask.begin()+t*W);
    } else {
      std::mt19937 rng(100+T+W); std::normal_distribution<float> dist;
      for(auto& x:q)x=part_test::narrow(dist(rng));
      // Deterministic inexpensive pool generation allows the 1-GiB pool case.
      for(size_t i=0;i<pool.size();++i)pool[i]=part_test::narrow(float(int((i*17+i/512)%127)-63)/32.f);
      for(auto& x:sink)x=dist(rng);
      for(size_t t=0;t<T;++t) {
        for(size_t j=0;j<W;++j)mask[t*W+j]=int32_t((j*15485863ULL+t*7919ULL)%P);
        if(pattern=="holes") {std::vector<size_t> order(W);for(size_t j=0;j<W;++j)order[j]=j;std::shuffle(order.begin(),order.end(),rng);for(size_t j=0;j<std::min<size_t>(150,W);++j)mask[t*W+order[j]]=-1;}
        else if(pattern=="empty" && t==0)std::fill_n(mask.begin(),W,-1);
        else if(pattern=="five")std::fill(mask.begin()+t*W+5,mask.begin()+(t+1)*W,-1);
        else if(pattern!="valid" && pattern!="empty" && pattern!="stress")throw std::invalid_argument("invalid pattern");
      }
      if(pattern=="stress") {
        std::fill(q.begin(),q.end(),0);std::fill(pool.begin(),pool.end(),0);
        for(size_t t=0;t<T;++t){q[(t*H)*D]=part_test::narrow(1);q[(t*H+1)*D+1]=part_test::narrow(1);}
        for(size_t p=0;p<P;++p){pool[p*D]=part_test::narrow(-40.f/0.04419417382415922f);pool[p*D+1]=pool[p*D];}
        pool[size_t(mask[3])*D+1]=part_test::narrow(40.f/0.04419417382415922f);
        sink[0]=100.f;sink[1]=0.f;
      }
    }
    for(size_t i=0;i<mask.size();++i){if(mask[i]<-1 || mask[i]>=int64_t(P))throw std::invalid_argument("index out of range");gather[i]=std::max(mask[i],0);}
    DeviceRuntime runtime(DeviceRuntime::Config::from_environment()); RecipeCache cache(argv[1]);
    const uint64_t capacity=pool.size()*2+q.size()*2+out.size()*2+mask.size()*8+2*T*W*D*2+256ULL*1024*1024;
    gaudirt::testing::TestDeviceSlab arena(runtime.device_id(),capacity);
    auto qa=part_test::stage(arena,runtime,q.data(),q.size()*2),pa=part_test::stage(arena,runtime,pool.data(),pool.size()*2);
    auto ga=part_test::stage(arena,runtime,gather.data(),gather.size()*4),ma=part_test::stage(arena,runtime,mask.data(),mask.size()*4);
    auto sa=part_test::stage(arena,runtime,sink.data(),sink.size()*4),oa=part_test::stage(arena,runtime,out.data(),out.size()*2);
    part_test::Graph graph("sparse_part_v1_"+std::to_string(T)+"_"+std::to_string(P)+"_"+std::to_string(W));
    auto tq=graph.tensor({D,H,T},syn_type_bf16,qa),tp=graph.tensor({D,P},syn_type_bf16,pa);
    auto tg=graph.tensor({W,T},syn_type_int32,ga),tm=graph.tensor({W,T},syn_type_int32,ma);
    auto ts=graph.tensor({H},syn_type_float,sa),to=graph.tensor({D,H,T},syn_type_bf16,oa);
    emit_sparse_attention(graph.builder,SparseAttentionShape{.tokens=T,.pool_rows=P,.keys=W,.num_heads=H,.head_dim=D,.softmax_scale=0.04419417382415922f},graph.get(tq),graph.get(tp),graph.get(tg),graph.get(tm),graph.get(ts),graph.get(to));
    graph.compile(cache); const auto workspace=arena.ensure_workspace(graph.recipe.workspace);
    graph.launch(runtime,workspace);
    part_test::retrieve(arena,runtime,oa,out);part_test::require_written(out);
    if(mode=="bench") {
      auto full=part_test::measure([&]{graph.launch(runtime,workspace);});
      auto floor=part_test::floor(runtime,cache,T);
      std::cout<<"T="<<T<<" P="<<P<<" W="<<W<<" full_ms="<<full.median_ms<<" floor_ms="<<floor.median_ms<<'\n';
      return 0;
    }
    auto scores=part_test::f32_sentinel(T*H*W);
    auto probabilities=part_test::bf16_sentinel(T*H*W);
    auto tile=part_test::bf16_sentinel(T*W*D);
    auto score_addr=part_test::stage(arena,runtime,scores.data(),scores.size()*4);
    auto prob_addr=part_test::stage(arena,runtime,probabilities.data(),probabilities.size()*2);
    auto tile_addr=part_test::stage(arena,runtime,tile.data(),tile.size()*2);
    part_test::Graph debug("sparse_debug_v1_"+std::to_string(T)+"_"+std::to_string(P)+"_"+std::to_string(W));
    auto dq=debug.tensor({D,H,T},syn_type_bf16,qa),dp=debug.tensor({D,P},syn_type_bf16,pa);
    auto dg=debug.tensor({W,T},syn_type_int32,ga),dm=debug.tensor({W,T},syn_type_int32,ma);
    auto ds=debug.tensor({H},syn_type_float,sa),dest=debug.tensor({D,H,T},syn_type_bf16,oa);
    debug.addresses.push_back(score_addr);debug.addresses.push_back(prob_addr);debug.addresses.push_back(tile_addr);
    emit_sparse_attention(debug.builder,SparseAttentionShape{.tokens=T,.pool_rows=P,.keys=W,.num_heads=H,.head_dim=D,.softmax_scale=0.04419417382415922f,.debug_scores_slot=6,.debug_probabilities_slot=7,.debug_gathered_slot=8},debug.get(dq),debug.get(dp),debug.get(dg),debug.get(dm),debug.get(ds),debug.get(dest));
    debug.compile(cache);auto debug_ws=arena.ensure_workspace(debug.recipe.workspace);debug.launch(runtime,debug_ws);
    part_test::retrieve(arena,runtime,score_addr,scores);part_test::retrieve(arena,runtime,prob_addr,probabilities);part_test::retrieve(arena,runtime,tile_addr,tile);
    std::vector<uint16_t> debug_out(out.size());part_test::retrieve(arena,runtime,oa,debug_out);
    part_test::require_written(scores);part_test::require_written(probabilities);part_test::require_written(tile);part_test::require_written(debug_out);
    for(size_t t=0;t<T;++t)for(size_t j=0;j<W;++j)for(size_t d=0;d<D;++d)
      if(tile[(t*W+j)*D+d]!=pool[size_t(gather[t*W+j])*D+d])throw std::runtime_error("gather mismatch");
    double score_abs=0,score_rel=0,sum_error=0;std::vector<uint16_t> p_ref(probabilities.size()),o_ref(out.size());
    constexpr float fscale=0.04419417382415922f;
    for(size_t t=0;t<T;++t)for(size_t h=0;h<H;++h) {
      double row_max=0,row_error=0;const size_t ro=(t*H+h)*W;
      float maxlog=sink[h];
      for(size_t j=0;j<W;++j) {
        double dot=0;for(size_t d=0;d<D;++d)dot+=double(part_test::widen(q[(t*H+h)*D+d]))*part_test::widen(tile[(t*W+j)*D+d]);
        row_max=std::max(row_max,std::abs(dot));row_error=std::max(row_error,std::abs(dot-scores[ro+j]));
        if(mask[t*W+j]>=0)maxlog=std::max(maxlog,scores[ro+j]*fscale);
      }
      score_abs=std::max(score_abs,row_error);score_rel=std::max(score_rel,row_max?row_error/row_max:(row_error?INFINITY:0));
      float denominator=std::exp(sink[h]-maxlog);std::vector<float> exponent(W);
      for(size_t j=0;j<W;++j)if(mask[t*W+j]>=0){exponent[j]=std::exp(scores[ro+j]*fscale-maxlog);denominator+=exponent[j];}
      double actual_sum=std::exp(double(sink[h]-maxlog))/denominator;
      for(size_t j=0;j<W;++j){p_ref[ro+j]=part_test::narrow(exponent[j]/denominator);if(mask[t*W+j]<0 && probabilities[ro+j]!=0)throw std::runtime_error("masked probability nonzero");actual_sum+=part_test::widen(probabilities[ro+j]);}
      sum_error=std::max(sum_error,std::abs(actual_sum-1));
      if(pattern=="stress" && h==0)for(size_t j=0;j<W;++j)if(probabilities[ro+j]!=0)throw std::runtime_error("overflowing sink must round to zero");
      if(pattern=="stress" && h==1 && t==0 && part_test::widen(probabilities[ro+3])<0.99f)throw std::runtime_error("dominant key not selected");
      for(size_t d=0;d<D;++d){float value=0;for(size_t j=0;j<W;++j)value+=part_test::widen(probabilities[ro+j])*part_test::widen(tile[(t*W+j)*D+d]);o_ref[(t*H+h)*D+d]=part_test::narrow(value);}
    }
    auto p_diff=part_test::compare_bf16(probabilities,p_ref,W),o_diff=part_test::compare_bf16(debug_out,o_ref,D);
    int max_p_step=0;for(size_t i=0;i<p_ref.size();++i)max_p_step=std::max(max_p_step,std::abs(part_test::ordered(p_ref[i])-part_test::ordered(probabilities[i])));
    std::cout<<"scores max_abs="<<score_abs<<" max_row_scaled="<<score_rel
      <<" probability_differ="<<p_diff.different_fraction<<" probability_max_steps="<<max_p_step
      <<" probability_gt1_fraction="<<p_diff.significant_gt1_fraction<<" probability_near_zero_max_abs="<<p_diff.near_zero_max_abs
      <<" probability_row_rel="<<p_diff.max_row_relative_l2<<" max_sum_error="<<sum_error
      <<" output_differ="<<o_diff.different_fraction<<" output_gt1_fraction="<<o_diff.significant_gt1_fraction
      <<" output_near_zero_max_abs="<<o_diff.near_zero_max_abs<<" output_row_rel="<<o_diff.max_row_relative_l2<<'\n';
    if(score_rel>1e-4 || max_p_step>1 || sum_error>0.004 || o_diff.significant_gt1_fraction>0)throw std::runtime_error("stage acceptance failed");
    std::vector<double> exact(out.size());constexpr double scale=0.04419417382415922;
    for(size_t t=0;t<T;++t)for(size_t h=0;h<H;++h) {
      std::vector<double> logits(W);double maximum=sink[h];
      for(size_t j=0;j<W;++j)if(mask[t*W+j]>=0){double dot=0;const auto off=size_t(mask[t*W+j])*D;for(size_t d=0;d<D;++d)dot+=double(part_test::widen(q[(t*H+h)*D+d]))*part_test::widen(pool[off+d]);logits[j]=dot*scale;maximum=std::max(maximum,logits[j]);}
      double total=std::exp(double(sink[h])-maximum);
      for(size_t j=0;j<W;++j)if(mask[t*W+j]>=0){logits[j]=std::exp(logits[j]-maximum);total+=logits[j];}
      for(size_t d=0;d<D;++d){double sum=0;for(size_t j=0;j<W;++j)if(mask[t*W+j]>=0)sum+=logits[j]*part_test::widen(pool[size_t(mask[t*W+j])*D+d]);exact[(t*H+h)*D+d]=sum/total;}
    }
    auto diff=part_test::compare_bf16(out,exact,D);double maxabs=0;
    for(size_t i=0;i<out.size();++i)maxabs=std::max(maxabs,std::abs(double(part_test::widen(out[i]))-exact[i]));
    std::cout<<"T="<<T<<" P="<<P<<" W="<<W<<" pattern="<<pattern<<" max_abs="<<maxabs
      <<" different_fraction="<<diff.different_fraction<<" significant_gt1_fraction="<<diff.significant_gt1_fraction
      <<" near_zero_max_abs="<<diff.near_zero_max_abs<<" max_row_relative_l2="<<diff.max_row_relative_l2<<'\n';
    if(pattern!="stress" && diff.max_row_relative_l2>1e-2)throw std::runtime_error("exact FP64 acceptance failed");
    if(pattern=="stress") {
      double non_sink_rel=0;
      for(size_t t=0;t<T;++t) {
        for(size_t d=0;d<D;++d)if(std::abs(exact[(t*H)*D+d])>1e-35 || debug_out[(t*H)*D+d]!=0)throw std::runtime_error("overflowing sink output is not negligible zero");
        for(size_t h=1;h<H;++h){double norm=0,error=0;for(size_t d=0;d<D;++d){auto i=(t*H+h)*D+d;const double e=double(part_test::widen(out[i]))-exact[i];norm+=exact[i]*exact[i];error+=e*e;}non_sink_rel=std::max(non_sink_rel,norm?std::sqrt(error/norm):(error?INFINITY:0));}
      }
      std::cout<<"stress non_sink_max_row_relative_l2="<<non_sink_rel<<" sink_head_exact_below=1e-35\n";
      if(non_sink_rel>1e-2)throw std::runtime_error("stress FP64 acceptance failed");
    }
    if(pattern=="empty")for(size_t i=0;i<H*D;++i)if(out[i]!=0)throw std::runtime_error("empty row nonzero");
    if(truth!="-") {
      auto frozen=part_test::read_named<uint16_t>(truth,"output",out.size());auto d=part_test::compare_bf16(out,frozen,D);
      std::cout<<"frozen different_fraction="<<d.different_fraction<<" significant_gt1_fraction="<<d.significant_gt1_fraction<<" near_zero_max_abs="<<d.near_zero_max_abs<<" max_row_relative_l2="<<d.max_row_relative_l2<<'\n';
    }
    return 0;
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
