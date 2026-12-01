// SPDX-License-Identifier: Apache-2.0
// One token per index-space unit. Pool input is the dependency/reuse source.
//
// The ring is per sequence slot: slot s lives at ring_base+s*window (where
// window is a power of two >= 64, derived from gather_idx dim0, and key_width
// is a multiple of 128 derived from kv dim0), so a decode of one sequence never
// disturbs another's window. A padding row (seq_slot < 0) writes nothing: no
// pool row, and a mask of -1 with a gather of 0 (never read).
void main(tensor kv, tensor seq_slot, tensor positions, tensor first_pos, tensor pool_in,
          tensor pool_out, tensor gather_idx, tensor mask_idx, int ring_base, int step_base) {
  const int key_width = get_dim_size(kv, 0);
  const int tokens = get_dim_size(kv, 1);
  const int window = get_dim_size(gather_idx, 0);
  const int mask = window - 1;
  const int64 lanes = (int64)read_lane_id_4b_b();
  int5 begin=get_index_space_offset(), end=begin+get_index_space_size();
  for (int t=begin[0]; t<end[0]; ++t) {
    int s=s_i32_ld_g(gen_addr((int5){t,0,0,0,0},seq_slot));
    if (s < 0) {
      for (int c=0;c<window;c+=64) {
        v_i32_st_tnsr((int5){c,t,0,0,0},gather_idx,(int64)0);
        v_i32_st_tnsr((int5){c,t,0,0,0},mask_idx,(int64)(-1));
      }
      continue;
    }
    int p=s_i32_ld_g(gen_addr((int5){t,0,0,0,0},positions));
    int first=s_i32_ld_g(gen_addr((int5){t,0,0,0,0},first_pos));
    int prev=t>0?s_i32_ld_g(gen_addr((int5){t-1,0,0,0,0},seq_slot)):-1;
    int next=t+1<tokens?s_i32_ld_g(gen_addr((int5){t+1,0,0,0,0},seq_slot)):-1;
    int is_prefill=(p!=first)||(prev==s)||(next==s);
    int later=t+window<tokens?s_i32_ld_g(gen_addr((int5){t+window,0,0,0,0},seq_slot)):-1;
    int write_ring=later!=s;
    int ring_slot_base=ring_base+s*window;
    int ring=ring_slot_base+(p&mask);
    for(int c=0;c<key_width;c+=128) {
      bfloat128 x=v_bf16_ld_tnsr_b((int5){c,t,0,0,0},kv);
      if(is_prefill)v_bf16_st_tnsr((int5){c,step_base+t,0,0,0},pool_out,x);
      if(write_ring)v_bf16_st_tnsr((int5){c,ring,0,0,0},pool_out,x);
    }
    for(int c=0;c<window;c+=64) {
      int64 q=lanes+(p-mask+c);
      int64 index=is_prefill ? (int64)(step_base+t-p)+q : (int64)ring_slot_base+v_i32_and_b(q,mask);
      int64 valid=v_i32_sel_geq_i32_b(q,0,index,-1);
      int64 g=v_i32_sel_geq_i32_b(q,0,index,0);
      v_i32_st_tnsr((int5){c,t,0,0,0},gather_idx,g);
      v_i32_st_tnsr((int5){c,t,0,0,0},mask_idx,valid);
    }
  }
}
