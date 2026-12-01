// SPDX-License-Identifier: Apache-2.0
// Deterministic virtual-tile planner assigning ceil(count[le] / p_cap) contiguous MME tiles per active expert
// and marking unused tail virtual tiles with -1 so downstream gather+dequant skips empty HBM reads.
void main(tensor stripe_counts, tensor expert_tile_base, tensor tile_experts,
          int local_experts, int p_cap, int num_stripes, int n_tiles) {
  int5 begin = get_index_space_offset();
  if (begin[0] != 0) return;

  const int64 lane = (int64)read_lane_id_4b_b();
  int cur_vt = 0;

  // Flush 64-int vectors to tile_experts and expert_tile_base (zero scalar HBM stores).
  int64 te_vec = (int64)-1;
  int te_base = 0;

  for (int eb0 = 0; eb0 < local_experts; eb0 += 512) {
    const int eb_len = s_i32_min(512, local_experts - eb0);
    int tot[512];
    for (int e = 0; e < eb_len; ++e) {
      tot[e] = 0;
    }
    // Unit-stride inner loop over experts avoids strided D-cache thrashing across stripes.
    for (int s = 0; s < num_stripes; ++s) {
      for (int e = 0; e < eb_len; ++e) {
        tot[e] += s_i32_ld_g(gen_addr((int5){eb0 + e, s, 0, 0, 0}, stripe_counts));
      }
    }

    int64 etb_vec = (int64)0;
    for (int e = 0; e < eb_len; ++e) {
      const int le = eb0 + e;
      const int lane_e = e & 63;
      etb_vec = v_i32_sel_eq_i32_b(lane, lane_e, cur_vt, etb_vec);
      if (lane_e == 63) {
        v_i32_st_tnsr((int5){le - 63, 0, 0, 0, 0}, expert_tile_base, etb_vec);
        etb_vec = (int64)0;
      }

      const int cnt = tot[e];
      if (cnt > 0) {
        const int nt = (cnt + p_cap - 1) / p_cap;
        for (int t = 0; t < nt && (cur_vt + t) < n_tiles; ++t) {
          const int vt = cur_vt + t;
          const int pos = vt - te_base;
          te_vec = v_i32_sel_eq_i32_b(lane, pos, le, te_vec);
          if (pos == 63) {
            v_i32_st_tnsr((int5){te_base, 0, 0, 0, 0}, tile_experts, te_vec);
            te_base += 64;
            te_vec = (int64)-1;
          }
        }
        cur_vt += nt;
      }
    }
    // Flush trailing expert_tile_base partial chunk (plus sentinel at index local_experts).
    const int rem_e = eb_len & 63;
    if (eb0 + eb_len == local_experts) {
      if (rem_e == 0) {
        etb_vec = v_i32_sel_eq_i32_b(lane, 0, cur_vt, (int64)0);
        v_i32_st_tnsr((int5){local_experts, 0, 0, 0, 0}, expert_tile_base, etb_vec);
      } else {
        etb_vec = v_i32_sel_eq_i32_b(lane, rem_e, cur_vt, etb_vec);
        v_i32_st_tnsr((int5){local_experts - rem_e, 0, 0, 0, 0}, expert_tile_base, etb_vec);
      }
    }
  }

  // Flush final partial tile_experts vector and vector-fill remaining tail with -1.
  const int cap_pad = get_dim_size(tile_experts, 0);
  if (te_base < cap_pad) {
    v_i32_st_tnsr((int5){te_base, 0, 0, 0, 0}, tile_experts, te_vec);
    te_base += 64;
  }
  const int64 neg1 = (int64)-1;
  for (int vt = te_base; vt < cap_pad; vt += 64) {
    v_i32_st_tnsr((int5){vt, 0, 0, 0, 0}, tile_experts, neg1);
  }
}
