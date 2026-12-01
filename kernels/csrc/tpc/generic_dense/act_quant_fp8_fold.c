// SPDX-License-Identifier: Apache-2.0
// Input contract matches variant B: every block-to-token exponent shift is <127.
// Before the shared-scale shift, a remapped block is at most 448/2=224,
// and an unremapped block is at most 240. The shared scale is no smaller
// than its block scale, so the final rounded card value cannot exceed 240.
#include "../block_fp8_framework/activation_quant_common.h"

typedef struct { float64 scale; float64 value; } fold_half;
static inline float64 with_sign(float64 value,float64 source) {
  return (float64)(((uint64)value & 0x7fffffffu) | ((uint64)source & 0x80000000u));
}
static inline fold_half block_quant(float64 x, int64 lane) {
  float64 a=(float64)((uint64)x & 0x7fffffffu);
  float64 lo=v_f32_reduce_max(v_f32_sel_less_i32_b(lane,32,a,0.0f));
  float64 hi=v_f32_reduce_max(v_f32_sel_less_i32_b(lane,32,0.0f,a));
  float64 rawmax=v_f32_sel_less_i32_b(lane,32,lo,hi);
  float64 maximum=v_f32_max_b(rawmax,1e-4f);
  float64 target=maximum*0.0022321429569274187f;
  float64 s=(float64)(((uint64)target+0x007fffffu)&0x7f800000u);
  float64 inv=fp8_pow2_exact_rcp(s);
  float64 maxq=fp8_ocp_quant_val_vec(rawmax,s,inv);
  float64 factor=v_f32_sel_grt_f32_b(maxq,240.0f,0.5f,1.0f);
  float64 q=fp8_ocp_quant_val_vec(x,s,inv);
  float64 remapped=fp8_ocp_quant_val_vec(with_sign(q*factor,x),1.0f,1.0f);
  fold_half result={v_f32_sel_grt_f32_b(maxq,240.0f,s*2.0f,s),remapped};
  return result;
}
void main(tensor input, tensor output, tensor scales) {
  int5 begin=get_index_space_offset(),end=begin+get_index_space_size();
  int64 lane=(int64)read_lane_id_4b_b();
  int width=get_dim_size(input,0);
  for(int row=begin[0];row<end[0];++row) {
    float64 token_scale=0.0f;
    for(int col=0;col<width;col+=128) {
      int5 p={col,row,0,0,0};
      float128 x=convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(p,input),SW_LINEAR);
      fold_half a=block_quant(x.v1,lane),b=block_quant(x.v2,lane);
      token_scale=v_f32_max_b(token_scale,v_f32_reduce_max(v_f32_max_b(a.scale,b.scale)));
    }
    for(int col=0;col<width;col+=128) {
      int5 p={col,row,0,0,0};
      float128 x=convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(p,input),SW_LINEAR);
      fold_half a=block_quant(x.v1,lane),b=block_quant(x.v2,lane);
      float64 r0=(float64)((uint64)a.scale-(uint64)token_scale+0x3f800000u);
      float64 r1=(float64)((uint64)b.scale-(uint64)token_scale+0x3f800000u);
      float128 q={fp8_ocp_quant_val_vec(with_sign(a.value*r0,x.v1),1.0f,1.0f),
                  fp8_ocp_quant_val_vec(with_sign(b.value*r1,x.v2),1.0f,1.0f)};
      bfloat128 bf=convert_float128_to_bfloat128(q,SW_LINEAR|SW_RHNE);
      minifloat256 sparse=v_convert_bf16_to_f8_b(bf,0,SW_RHNE|SW_CLIP_FP,(minifloat256)0);
      minifloat256 packed=v_f8_pack_b(sparse,SW_GROUP_0|SW_STRIDE_2,(minifloat256)0);
      packed=v_f8_pack_b(sparse,SW_GROUP_1|SW_STRIDE_2,packed);
      packed=v_f8_mov_dual_group_pack_b(packed,SW_PACK21,(minifloat256)0);
      v_f8_st_tnsr_partial(p,output,packed,127,0);
    }
    int5 sp={0,row,0,0,0};
    v_f32_st_tnsr(sp,scales,token_scale);
  }
}
