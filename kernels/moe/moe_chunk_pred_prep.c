// SPDX-License-Identifier: Apache-2.0
// 1-core 0-LUT Hardware Predicate Preparation for HybridMme Phase 2 & Phase 3:
//   src_meta   : is_vtile != 0 -> mme_tile_exp {V_max + 2} INT32
//                is_vtile == 0 -> mme_tok {tok_stride, E}  INT32 (cnt at [mme_cap, le])
//   pred_lines : {64, num_pred_lines} INT32 (256B SRAM ARC V2 predicate lines, 63 slots/line)
//
// Predicate slot layout (slots 1..63 per 256B line; slot 0 always 0):
//   Slot 0 (line 0, slot 1) : pred_always     (1)
//   Slot 1 (line 0, slot 2) : pred_any_active (any_active)
//   Slot 2 (line 0, slot 3) : pred_ovf        (any_ovf)
//   Slot 3+s (s=0..num_slots-1): pred_slot[s]
//     - is_vtile != 0: active iff v_used > s * pred_step
//     - is_vtile == 0: active iff any expert le in [s*pred_step, min(E, (s+1)*pred_step)) has cnt > 0

void main(tensor src_meta, tensor pred_lines,
          int is_vtile, int num_tiles, int mme_cap,
          int pred_step, int num_slots, int prune_phase3) {
  const int5 beg = get_index_space_offset();
  if (beg[0] != 0) return;

  int v_used = 0;
  int any_active = 0;
  int any_ovf = 0;

  if (is_vtile != 0) {
    v_used = s_i32_ld_g(gen_addr((int5){num_tiles + 1, 0, 0, 0, 0}, src_meta));
    any_active = (v_used > 0) ? 1 : 0;
    if (prune_phase3 == 0) {
      const int ovf = s_i32_ld_g(gen_addr((int5){num_tiles, 0, 0, 0, 0}, src_meta));
      any_ovf = (ovf != 0) ? 1 : 0;
    }
  } else {
    for (int le = 0; le < num_tiles; ++le) {
      const int c = s_i32_ld_g(gen_addr((int5){mme_cap, le, 0, 0, 0}, src_meta));
      if (c > 0) {
        any_active = 1;
        if (c > mme_cap) any_ovf = 1;
      }
    }
  }

  const int total_slots = 3 + num_slots;
  const int num_lines = (total_slots + 62) / 63;
  const uint64 lid = read_lane_id_4b_b();

  for (int li = 0; li < num_lines; ++li) {
    uint64 line_v = (uint64)0u;
    const int p_beg = li * 63;
    const int p_end = s_i32_min(total_slots, p_beg + 63);
    for (int p = p_beg; p < p_end; ++p) {
      int active = 0;
      if (p == 0) {
        active = 1;
      } else if (p == 1) {
        active = any_active;
      } else if (p == 2) {
        active = any_ovf;
      } else {
        const int s = p - 3;
        if (is_vtile != 0) {
          active = (v_used > s * pred_step) ? 1 : 0;
        } else if (any_active != 0) {
          const int e_beg = s * pred_step;
          const int e_end = s_i32_min(num_tiles, e_beg + pred_step);
          for (int le = e_beg; le < e_end; ++le) {
            if (s_i32_ld_g(gen_addr((int5){mme_cap, le, 0, 0, 0}, src_meta)) > 0) {
              active = 1;
              break;
            }
          }
        }
      }
      const unsigned slot = (unsigned)(1 + (p - p_beg));
      line_v = v_u32_sel_eq_u32_b(lid, slot, (unsigned)active, line_v);
    }
    v_u32_st_tnsr((int5){0, li, 0, 0, 0}, pred_lines, line_v);
  }
}
