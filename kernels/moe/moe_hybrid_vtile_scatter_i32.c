// SPDX-License-Identifier: Apache-2.0
// Stage 1c (24-core O(P/24) parallel radix merge, 0-LUT):
// Each core owns disjoint experts [e_beg..e_end) (strictly disjoint virtual tiles `dv` -> zero
// L1D coherence hazards!) and gathers ONLY its own experts' pre-bucketed keys from
// `part_keys {k_stride, 24}` (total P/24 reads per core instead of 24x redundant full scans!).
// Packs keys in VRF `vec` and flushes 256B-aligned `v_i32_st_tnsr` into `mme_tok {tok_stride, V_max}`.
void main(tensor part_cnt, tensor part_loc, tensor part_keys,
          tensor mme_tile_exp, tensor exp_plan, tensor mme_tok,
          int local_experts, int mme_cap) {
  const int v_max = get_dim_size(mme_tile_exp, 0) - 2;
  const int wid = get_index_space_offset()[0];
  const int64 lane_ids = (int64)read_lane_id_4b_b();
  const int64 neg1 = (int64)(-1);

  // Cyclic 24-core initialization of unused virtual tiles [v_used .. v_max) to -1.
  const int v_used = s_i32_ld_g(gen_addr((int5){v_max + 1, 0, 0, 0, 0}, mme_tile_exp));
  for (int v = v_used + wid; v < v_max; v += 24) {
    for (int s0 = 0; s0 < mme_cap; s0 += 64) {
      v_i32_st_tnsr((int5){s0, v, 0, 0, 0}, mme_tok, neg1);
    }
  }

  const int e_per_core = (local_experts + 23) / 24;
  const int e_beg = wid * e_per_core;
  const int e_end = s_i32_min(local_experts, e_beg + e_per_core);
  if (e_beg >= e_end) return;

  for (int e = e_beg; e < e_end; ++e) {
    const int packed = s_i32_ld_g(gen_addr((int5){0, e, 0, 0, 0}, exp_plan));
    const int rv     = s_i32_ld_g(gen_addr((int5){1, e, 0, 0, 0}, exp_plan));
    const int fv0 = packed & 0xFFFF;
    const int fc  = (int)((unsigned)packed >> 16);
    const int mt  = fc + (rv >= 0 ? 1 : 0);
    if (mt == 0) continue;

    int ti = 0;
    int s = 0;
    int64 vec = neg1;

    for (int c = 0; c < 24 && ti < mt; ++c) {
      const int cnt = s_i32_ld_g(gen_addr((int5){e, c, 0, 0, 0}, part_cnt));
      if (cnt <= 0) continue;
      const int loc = s_i32_ld_g(gen_addr((int5){e, c, 0, 0, 0}, part_loc));

      int i = 0;
      #pragma clang loop unroll(disable)
      for (; i + 4 <= cnt && ti < mt; i += 4) {
        const int k0 = s_i32_ld_g(gen_addr((int5){loc + i + 0, c, 0, 0, 0}, part_keys));
        const int k1 = s_i32_ld_g(gen_addr((int5){loc + i + 1, c, 0, 0, 0}, part_keys));
        const int k2 = s_i32_ld_g(gen_addr((int5){loc + i + 2, c, 0, 0, 0}, part_keys));
        const int k3 = s_i32_ld_g(gen_addr((int5){loc + i + 3, c, 0, 0, 0}, part_keys));
        const int ks[4] = {k0, k1, k2, k3};
        for (int j = 0; j < 4 && ti < mt; ++j) {
          vec = v_i32_sel_eq_i32_b(lane_ids, (int64)(s & 63), (int64)ks[j], vec);
          const int sn = s + 1;
          if (((sn & 63) == 0) || (sn == mme_cap)) {
            const int dv = (ti < fc) ? (fv0 + ti) : rv;
            v_i32_st_tnsr((int5){s & ~63, dv, 0, 0, 0}, mme_tok, vec);
            vec = neg1;
            if (sn == mme_cap) { ti += 1; s = 0; } else { s = sn; }
          } else {
            s = sn;
          }
        }
      }
      for (; i < cnt && ti < mt; ++i) {
        const int key = s_i32_ld_g(gen_addr((int5){loc + i, c, 0, 0, 0}, part_keys));
        vec = v_i32_sel_eq_i32_b(lane_ids, (int64)(s & 63), (int64)key, vec);
        const int sn = s + 1;
        if (((sn & 63) == 0) || (sn == mme_cap)) {
          const int dv = (ti < fc) ? (fv0 + ti) : rv;
          v_i32_st_tnsr((int5){s & ~63, dv, 0, 0, 0}, mme_tok, vec);
          vec = neg1;
          if (sn == mme_cap) { ti += 1; s = 0; } else { s = sn; }
        } else {
          s = sn;
        }
      }
    }

    // Flush final partial 64-int vector and -1-pad remaining chunks of the partial remainder tile.
    if (ti < mt) {
      const int dv = (ti < fc) ? (fv0 + ti) : rv;
      int sp = s;
      if ((s & 63) != 0) {
        v_i32_st_tnsr((int5){s & ~63, dv, 0, 0, 0}, mme_tok, vec);
        sp = (s + 63) & ~63;
      }
      for (; sp < mme_cap; sp += 64) {
        v_i32_st_tnsr((int5){sp, dv, 0, 0, 0}, mme_tok, neg1);
      }
    }
  }
}
