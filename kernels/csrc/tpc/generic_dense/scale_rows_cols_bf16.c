// SPDX-License-Identifier: Apache-2.0
void main(tensor input, tensor row_scales, tensor col_scales, tensor output) {
  int5 begin=get_index_space_offset(),end=begin+get_index_space_size();
  int group_end=s_i32_max(begin[2]+1,end[2]);
  int scale_groups=get_dim_size(row_scales,2);
  for(int group=begin[2];group<group_end;++group) {
  for(int row=begin[1];row<end[1];++row) {
    int5 rp={0,row,scale_groups==1?0:group,0,0}; float64 rs=v_f32_ld_tnsr_b(rp,row_scales);
    for(int tile=begin[0];tile<end[0];++tile) {
      int col=tile*128;
      int5 p0={col,row,group,0,0},p1={col+64,row,group,0,0};
      int5 c0={col,group,0,0,0},c1={col+64,group,0,0,0};
      float64 w0=v_f32_ld_tnsr_b(c0,col_scales),w1=v_f32_ld_tnsr_b(c1,col_scales);
      float64 x0=v_f32_ld_tnsr_b(p0,input),x1=v_f32_ld_tnsr_b(p1,input);
      float128 y={(x0*rs)*w0,(x1*rs)*w1};
      v_bf16_st_tnsr(p0,output,convert_float128_to_bfloat128(y,SW_LINEAR|SW_RHNE));
    }
  }
  }
}
