// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "generic_attention_glue.hpp"
extern "C" unsigned char _binary_window_keys_bf16_o_start, _binary_window_keys_bf16_o_end;
namespace generic_window_keys {
using namespace tpc_lib_api;
constexpr const char* kGuid="gk_window_keys_bf16_v1";
inline GlueCodeReturn instantiate(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
  if(in->inputTensorNr!=5)return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if(in->outputTensorNr!=3)return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  int32_t p[2];
  if(!in->nodeParams.nodeParams || in->nodeParams.nodeParamsSize!=sizeof(p))return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  std::memcpy(p,in->nodeParams.nodeParams,sizeof(p));
  const auto D=in->inputTensors[0].geometry.maxSizes[0], T=in->inputTensors[0].geometry.maxSizes[1];
  const auto P=in->inputTensors[4].geometry.maxSizes[1], W=in->outputTensors[1].geometry.maxSizes[0];
  using generic_attention::shape;
  if(!D || D%128 || D>INT_MAX-128 || W<64 || (W&(W-1))!=0 || W>(1UL<<30) ||
     !T || T>INT_MAX-W || !P || P>INT_MAX || p[0]<0 || p[1]<0 || uint64_t(p[0])>=P || uint64_t(p[1])+T>P ||
     !shape(in->inputTensors[0],DATA_BF16,{D,T}) ||
     !shape(in->inputTensors[1],DATA_I32,{T}) || !shape(in->inputTensors[2],DATA_I32,{T}) ||
     !shape(in->inputTensors[3],DATA_I32,{T}) || !shape(in->inputTensors[4],DATA_BF16,{D,P}) ||
     !shape(in->outputTensors[0],DATA_BF16,{D,P}) ||
     !shape(in->outputTensors[1],DATA_I32,{W,T}) || !shape(in->outputTensors[2],DATA_I32,{W,T}))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  out->indexSpaceRank=2;out->indexSpaceGeometry[0]=T;out->indexSpaceGeometry[1]=1;
  using generic_attention::mapped;
  mapped(out->inputTensorAccessPattern[0],0,1,static_cast<unsigned>(D-1),0);mapped(out->inputTensorAccessPattern[0],1,0,0,1);
  out->inputTensorAccessPattern[1].allRequired=1;
  mapped(out->inputTensorAccessPattern[2],0,0,0,1);mapped(out->inputTensorAccessPattern[3],0,0,0,1);
  for(auto* a:{&out->inputTensorAccessPattern[4],&out->outputTensorAccessPattern[0]}) {mapped(*a,0,1,static_cast<unsigned>(D-1),0);mapped(*a,1,1,static_cast<unsigned>(P-1),0);}
  auto& pool=out->outputTensorAccessPattern[0];pool.inputsReusability=1u<<4;pool.inputReusabilityBinding=1;pool.sparseAccess=1;
  for(unsigned i:{1u,2u}) {mapped(out->outputTensorAccessPattern[i],0,1,static_cast<unsigned>(W-1),0);mapped(out->outputTensorAccessPattern[i],1,0,0,1);}
  out->kernel.paramsNr=2;std::memcpy(out->kernel.scalarParams,p,sizeof(p));
  return generic_attention::binary(out,&_binary_window_keys_bf16_o_start,&_binary_window_keys_bf16_o_end);
}
}
