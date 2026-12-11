// SPDX-License-Identifier: Apache-2.0
// Pure-VPU 0-LUT 24-core multi-layer speculative state commit kernel.
// Copies accepted per-step intermediate states `src_inter [chunk_layers, inter_slots * K, state_u32]`
// into persistent pool `dst_pool [chunk_layers, dst_slots, state_u32]` in 256B cacheline chunks
// (bit-exact raw 32-bit vector transfers; supports both primary commit and optional radix track slot).
#include "tpc_math_safe.h"

static inline void copy_u32_chunk(tensor dst_pool, tensor src_inter,
                                  int layer, int dst_slot, int src_slot,
                                  int c_beg, int c_end) {
  int off = c_beg;
  #pragma clang loop unroll(disable)
  for (; off + 64 <= c_end; off += 64) {
    float64 v = v_f32_ld_tnsr_b((int5){off, src_slot, layer, 0, 0}, src_inter);
    v_f32_st_tnsr((int5){off, dst_slot, layer, 0, 0}, dst_pool, v);
  }
  const int rem = c_end - off;
  if (rem > 0) {
    float64 v = v_f32_ld_tnsr_partial_b((int5){off, src_slot, layer, 0, 0}, src_inter,
                                        (char)(rem - 1), 0);
    v_f32_st_tnsr_partial((int5){off, dst_slot, layer, 0, 0}, dst_pool, v,
                          (char)(rem - 1), 0);
  }
}

void main(tensor dst_pool, tensor src_inter,
          tensor dst_slots, tensor src_steps,
          tensor track_dst_slots, tensor track_src_steps,
          int batch_size, int draft_tokens, int pad_slot_id,
          int chunks_per_state, int chunk_u32, int has_track) {
  const int state_u32     = get_dim_size(dst_pool, 0);
  const int dst_num_slots = get_dim_size(dst_pool, 1);
  const int src_num_slots = get_dim_size(src_inter, 1);
  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();

  const int work_per_layer = batch_size * chunks_per_state;
  for (int wid = begin[0]; wid < end[0]; ++wid) {
    const int layer = wid / work_per_layer;
    const int rem_l = wid - layer * work_per_layer;
    const int b     = rem_l / chunks_per_state;
    const int ch    = rem_l - b * chunks_per_state;

    const int c_beg = ch * chunk_u32;
    const int c_end = s_i32_min(state_u32, c_beg + chunk_u32);
    if (c_beg >= c_end) continue;

    // 1. Primary persistent slot commit.
    const int dslot = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, dst_slots));
    const int step  = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, src_steps));
    if (dslot >= 0 && dslot != pad_slot_id && dslot < dst_num_slots &&
        step >= 0 && step < draft_tokens) {
      const int sslot = b * draft_tokens + step;
      if (sslot >= 0 && sslot < src_num_slots) {
        copy_u32_chunk(dst_pool, src_inter, layer, dslot, sslot, c_beg, c_end);
      }
    }

    // 2. Optional radix-cache interval-crossing track slot commit.
    if (has_track != 0) {
      const int tslot = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, track_dst_slots));
      const int tstep = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, track_src_steps));
      if (tslot >= 0 && tslot != pad_slot_id && tslot < dst_num_slots &&
          tstep >= 0 && tstep < draft_tokens) {
        const int tsslot = b * draft_tokens + tstep;
        if (tsslot >= 0 && tsslot < src_num_slots) {
          copy_u32_chunk(dst_pool, src_inter, layer, tslot, tsslot, c_beg, c_end);
        }
      }
    }
  }
}
