// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "generic_attention_glue.hpp"
extern "C" unsigned char _binary_rope_tail_bf16_o_start, _binary_rope_tail_bf16_o_end;
namespace generic_attention_proj {
using namespace tpc_lib_api;
constexpr const char* kRope="gk_rope_tail_bf16_v1";
inline GlueCodeReturn instantiate_rope(HabanaKernelParams* in,HabanaKernelInstantiation* out) {
  if(in->inputTensorNr!=3) return GLUE_INCOMPATIBLE_INPUT_COUNT;
  if(in->outputTensorNr!=1) return GLUE_INCOMPATIBLE_OUTPUT_COUNT;
  const unsigned psz=in->nodeParams.nodeParamsSize;
  if((psz!=8 && psz!=12) || !in->nodeParams.nodeParams) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  int32_t p[3]{0,0,64};
  std::memcpy(p,in->nodeParams.nodeParams,psz);
  if((p[0]!=0 && p[0]!=1)||(p[1]!=0 && p[1]!=1)||p[2]<=0||(p[2]&1)) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
  auto& x=in->inputTensors[0].geometry;
  const auto W=x.maxSizes[0],h=x.maxSizes[1],g=x.maxSizes[2],t=x.maxSizes[3];
  const auto maxpos=in->inputTensors[2].geometry.maxSizes[1];
  const uint64_t tw=(static_cast<uint64_t>(p[2])+127ULL)&~127ULL;
  if(!W||W%128||W>INT_MAX-128||static_cast<uint64_t>(p[2])>W||tw>W||
     !h||!g||!t||!maxpos||h>INT_MAX||g>INT_MAX||t>INT_MAX||maxpos>INT_MAX ||
     !generic_attention::shape(in->inputTensors[0],DATA_BF16,{W,h,g,t}) ||
     !generic_attention::shape(in->inputTensors[1],DATA_I32,{t}) ||
     !generic_attention::shape(in->inputTensors[2],DATA_F32,{tw,maxpos}) ||
     (p[1] ? !generic_attention::shape(in->outputTensors[0],DATA_BF16,{W,h,t,g})
           : !generic_attention::shape(in->outputTensors[0],DATA_BF16,{W,h,g,t})))
    return GLUE_INCOMPATIBLE_INPUT_SIZE;
  out->indexSpaceRank=3;out->indexSpaceGeometry[0]=h;out->indexSpaceGeometry[1]=t;out->indexSpaceGeometry[2]=g;
  generic_attention::mapped(out->inputTensorAccessPattern[0],0,0,static_cast<unsigned>(W-1),0);
  generic_attention::mapped(out->inputTensorAccessPattern[0],1,0,0,1);
  generic_attention::mapped(out->inputTensorAccessPattern[0],2,2,0,1);
  generic_attention::mapped(out->inputTensorAccessPattern[0],3,1,0,1);
  generic_attention::mapped(out->inputTensorAccessPattern[1],0,1,0,1);
  out->inputTensorAccessPattern[2].allRequired=1;
  generic_attention::mapped(out->outputTensorAccessPattern[0],0,0,static_cast<unsigned>(W-1),0);
  generic_attention::mapped(out->outputTensorAccessPattern[0],1,0,0,1);
  generic_attention::mapped(out->outputTensorAccessPattern[0],2,p[1]?1:2,0,1);
  generic_attention::mapped(out->outputTensorAccessPattern[0],3,p[1]?2:1,0,1);
  out->kernel.paramsNr=3;std::memcpy(out->kernel.scalarParams,p,sizeof(p));
  return generic_attention::binary(out,&_binary_rope_tail_bf16_o_start,&_binary_rope_tail_bf16_o_end);
}
}
