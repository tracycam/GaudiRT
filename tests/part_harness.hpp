// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../src/bridge/graph_builder.hpp"
#include "test_device_slab.hpp"
#include "gaudirt/runtime/device_runtime.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace part_test {
inline void check(synStatus status, const char* stage) {
  if (status != synSuccess) throw std::runtime_error(std::string(stage)+" status "+std::to_string(int(status)));
}
inline uint64_t stage(gaudirt::testing::TestDeviceSlab& slab,gaudirt::runtime::DeviceRuntime& runtime,const void* host,size_t bytes) {
  auto address=slab.allocate(bytes);slab.copy_h2d_sync(runtime.h2d_stream(),host,address,bytes);return address;
}
template<class T> void retrieve(gaudirt::testing::TestDeviceSlab& slab,gaudirt::runtime::DeviceRuntime& runtime,uint64_t address,std::vector<T>& host) {
  slab.copy_d2h_sync(runtime.d2h_stream(),address,host.data(),host.size()*sizeof(T));
}
struct Graph {
  // slot_count bounds the persistent boundary tensors of one graph; a chain of
  // two parts needs more than the default budget.
  explicit Graph(std::string name,size_t slot_count=64):prefix(std::move(name)),recipe(slot_count),builder(prefix,recipe) { handles.reserve(64); }
  size_t tensor(std::vector<uint64_t> dims,synDataType type,uint64_t address=0,int shared=-1,uint64_t offset=0) {
    const int slot=address ? static_cast<int>(addresses.size()) : -1;
    const int shared_slot=shared>=0?slots.at(shared):-1;
    if(shared>=0 && (slot<0 || shared_slot<0))throw std::invalid_argument("shared section requires persistent tensors");
    if(address) addresses.push_back(address);
    handles.push_back(builder.tensor(type,dims,slot,shared_slot,offset));slots.push_back(slot);return handles.size()-1;
  }
  synTensor get(size_t id) const {return handles.at(id);}
  // Keyed by the builder's content hash, not by the test's chosen name: two
  // graphs that differ in a dimension, a parameter, a slot alias, an arena
  // offset or the prefix get different recipes even if the test reuses a name.
  void compile(gaudirt::runtime::RecipeCache& cache) {
    recipe.names.resize(addresses.size());recipe.tensors.resize(addresses.size());
    builder.compile(cache);
    for(size_t i=0;i<addresses.size();++i)recipe.tensors[i].pTensorAddress=addresses[i];
  }
  void launch(gaudirt::runtime::DeviceRuntime& runtime,uint64_t workspace) {
    check(synLaunch(runtime.compute_stream(),recipe.tensors.data(),recipe.tensors.size(),workspace,recipe.recipe,0),"part launch");
    runtime.synchronize_compute();
  }
  std::string prefix;
  gaudirt::generic::ColdRecipe recipe;
  gaudirt::generic::SynapseGraphBuilder builder;
  std::vector<synTensor> handles;
  std::vector<int> slots;
  std::vector<uint64_t> addresses;
};
struct Timing { double median_ms; double p90_ms; };
template<class F> Timing measure(F&& launch,int warmups=5,int runs=40) {
  if(warmups<0 || runs<1)throw std::invalid_argument("invalid timing counts");
  for(int i=0;i<warmups;++i)launch();std::vector<double> samples;samples.reserve(runs);
  for(int i=0;i<runs;++i){auto start=std::chrono::steady_clock::now();launch();samples.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());}
  std::sort(samples.begin(),samples.end());return {(samples[(runs-1)/2]+samples[runs/2])/2,samples[(9*runs+9)/10-1]};
}
inline float widen(uint16_t value){return std::bit_cast<float>(uint32_t(value)<<16);}
inline uint16_t narrow(float value){const auto bits=std::bit_cast<uint32_t>(value);return uint16_t((bits+0x7fff+((bits>>16)&1))>>16);}
inline std::vector<uint16_t> bf16_sentinel(size_t count){return std::vector<uint16_t>(count,0x7fc0);}
inline std::vector<float> f32_sentinel(size_t count){return std::vector<float>(count,std::numeric_limits<float>::quiet_NaN());}
inline uint16_t narrow_double(double value) {
  if(value==0) return std::signbit(value)?0x8000:0;
  if(!std::isfinite(value)) throw std::invalid_argument("nonfinite BF64 reference");
  if(std::abs(value)<std::ldexp(1.0,-126)) {
    double scaled=std::ldexp(std::abs(value),133),whole=std::floor(scaled),fraction=scaled-whole;
    auto mantissa=static_cast<uint64_t>(whole);
    if(fraction>0.5 || (fraction==0.5 && (mantissa&1)))++mantissa;
    return uint16_t((std::signbit(value)?0x8000:0)|mantissa);
  }
  const auto bits=std::bit_cast<uint64_t>(value),lsb=(bits>>45)&1,guard=(bits>>44)&1;
  const auto sticky=bits&((uint64_t(1)<<44)-1);
  const auto rounded=(bits&~((uint64_t(1)<<45)-1))+((guard && (sticky || lsb))?(uint64_t(1)<<45):0);
  return narrow(static_cast<float>(std::bit_cast<double>(rounded)));
}
struct Difference { double different_fraction, significant_gt1_fraction, near_zero_max_abs, max_row_relative_l2; };
inline int ordered(uint16_t b){return (b&0x8000)?int(0x8000-(b&0x7fff)):int(0x8000+b);}
inline Difference compare_bf16(const std::vector<uint16_t>& actual,const std::vector<double>& reference,size_t width) {
  if(actual.empty() || actual.size()!=reference.size() || !width || actual.size()%width)throw std::invalid_argument("invalid comparison shape");
  size_t different=0,significant=0,bad=0;double near_max=0,max_rel=0;
  for(size_t row=0;row<actual.size();row+=width){double max_value=0,norm=0,error=0;
    for(size_t i=0;i<width;++i)max_value=std::max(max_value,std::abs(reference[row+i]));
    for(size_t i=0;i<width;++i){double a=widen(actual[row+i]),b=reference[row+i],delta=a-b;
      if(!std::isfinite(a) || !std::isfinite(b))throw std::runtime_error("nonfinite BF16 comparison");
      auto expected=narrow_double(b);different+=a!=b;
      if(std::abs(b)>=max_value*1e-3){++significant;bad+=std::abs(ordered(actual[row+i])-ordered(expected))>1;}
      else near_max=std::max(near_max,std::abs(delta));norm+=b*b;error+=delta*delta;
    }
    max_rel=std::max(max_rel,norm?std::sqrt(error/norm):(error?std::numeric_limits<double>::infinity():0));
  }
  return {double(different)/actual.size(),significant?double(bad)/significant:0,near_max,max_rel};
}
inline Difference compare_bf16(const std::vector<uint16_t>& actual,const std::vector<uint16_t>& reference,size_t width) {
  std::vector<double> expanded;expanded.reserve(reference.size());for(auto v:reference)expanded.push_back(widen(v));return compare_bf16(actual,expanded,width);
}
template<class T> void require_exact(const std::vector<T>& a,const std::vector<T>& b){if(a!=b)throw std::runtime_error("integer output differs");}
template<class T> std::vector<T> read_raw(const std::filesystem::path& path,size_t count) {
  std::ifstream in(path,std::ios::binary|std::ios::ate);if(!in || in.tellg()!=static_cast<std::streamoff>(count*sizeof(T)))throw std::runtime_error("missing or wrong-sized tensor: "+path.string());
  in.seekg(0);std::vector<T> result(count);if(!in.read(reinterpret_cast<char*>(result.data()),count*sizeof(T)))throw std::runtime_error("tensor read failed: "+path.string());return result;
}
template<class T> std::vector<T> read_named(const std::filesystem::path& directory,const std::string& name,size_t count) {
  std::ifstream manifest(directory/"manifest.tsv");if(!manifest)throw std::runtime_error("missing tensor manifest");
  std::string line;while(std::getline(manifest,line)) {
    std::istringstream fields(line);std::string key,dtype,shape,file;
    if(!std::getline(fields,key,'\t') || !std::getline(fields,dtype,'\t') || !std::getline(fields,shape,'\t') || !std::getline(fields,file))throw std::runtime_error("invalid tensor manifest");
    if(key==name)return read_raw<T>(directory/file,count);
  }
  throw std::runtime_error("missing named tensor: "+name);
}
inline Timing floor(gaudirt::runtime::DeviceRuntime& runtime,gaudirt::runtime::RecipeCache& cache,size_t tokens) {
  constexpr size_t width=5120;std::vector<uint16_t> input(tokens*width,0x3f80),output(tokens*width,0x7fc0);
  gaudirt::testing::TestDeviceSlab arena(runtime.device_id(),64ULL*1024*1024);
  auto ai=arena.allocate(input.size()*2),ao=arena.allocate(output.size()*2);
  arena.copy_h2d_sync(runtime.h2d_stream(),input.data(),ai,input.size()*2);arena.copy_h2d_sync(runtime.h2d_stream(),output.data(),ao,output.size()*2);
  Graph graph("part_floor_"+std::to_string(tokens));auto a=graph.tensor({width,tokens},syn_type_bf16,ai),b=graph.tensor({width,tokens},syn_type_bf16,ao);
  graph.builder.node({"add_fwd_bf16",{graph.get(a),graph.get(a)},{graph.get(b)},std::monostate{}});
  graph.compile(cache);auto workspace=arena.ensure_workspace(graph.recipe.workspace);auto timing=measure([&]{graph.launch(runtime,workspace);});
  arena.copy_d2h_sync(runtime.d2h_stream(),ao,output.data(),output.size()*2);
  for(auto v:output)if(!std::isfinite(widen(v)))throw std::runtime_error("unwritten floor output");return timing;
}
inline void require_written(const std::vector<float>& values){for(auto v:values)if(!std::isfinite(v))throw std::runtime_error("unwritten FP32 output");}
inline void require_written(const std::vector<uint16_t>& values){for(auto v:values)if(!std::isfinite(widen(v)))throw std::runtime_error("unwritten BF16 output");}
} // namespace part_test
