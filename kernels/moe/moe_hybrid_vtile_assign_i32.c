// SPDX-License-Identifier: Apache-2.0
// Stage 1b (1-core, vectorized prefix sum + O(E) assignment — ~15 us independent of T!):
// 1. Vectorized exclusive prefix sum across 24 core buckets: `part_cnt` -> `part_off {e_stride, 24}`
//    (48 vector loads + 48 vector stores for E=128; ZERO same-kernel st_tnsr -> ld_g per Pitfall #23!).
// 2. Assigns up to `v_max = get_dim_size(mme_tile_exp, 0) - 2` virtual MME tiles of height
//    `mme_cap` across Tiers 1 (full chunks) -> 2 (medium remainders) -> 3 (small remainders):
//    - mme_tile_exp[0..v_max-1] : local expert id owning virtual tile v (or -1 if unused)
//    - mme_tile_exp[v_max]      : any_ovf (1 if any expert has spilled pairs > 0, else 0)
//    - mme_tile_exp[v_max + 1]  : v_used (number of active virtual tiles in [0..v_max])
//    - exp_plan {2, E}          : [0, le] = (full_cnt << 16) | (full_v0 & 0xFFFF), [1, le] = rem_v
void main(tensor part_cnt, tensor part_off, tensor mme_tile_exp, tensor exp_plan,
          int local_experts, int mme_cap) {
  const int v_max = get_dim_size(mme_tile_exp, 0) - 2;

  // Step 1: Pure-vectorized exclusive prefix sum across the 24 core rows -> `part_off`.
  for (int e0 = 0; e0 < local_experts; e0 += 64) {
    int64 acc = (int64)0;
    #pragma clang loop unroll(disable)
    for (int c = 0; c < 24; ++c) {
      const int64 v = v_i32_ld_tnsr_b((int5){e0, c, 0, 0, 0}, part_cnt);
      v_i32_st_tnsr((int5){e0, c, 0, 0, 0}, part_off, acc);
      acc = acc + v;
    }
  }

  // Step 2: Sum per-expert totals from cross-SOB `part_cnt` (read-only!) & assign virtual tiles.
  int cnt[512];
  int full_v0[512];
  int full_cnt[512];
  int rem_v[512];

  const int use_slm = (local_experts <= 512);
  int v_used = 0;
  int any_ovf = 0;

  if (use_slm) {
    for (int e = 0; e < local_experts; ++e) {
      int acc = 0;
      for (int c = 0; c < 24; c += 8) {
        const int v0 = s_i32_ld_g(gen_addr((int5){e, c + 0, 0, 0, 0}, part_cnt));
        const int v1 = s_i32_ld_g(gen_addr((int5){e, c + 1, 0, 0, 0}, part_cnt));
        const int v2 = s_i32_ld_g(gen_addr((int5){e, c + 2, 0, 0, 0}, part_cnt));
        const int v3 = s_i32_ld_g(gen_addr((int5){e, c + 3, 0, 0, 0}, part_cnt));
        const int v4 = s_i32_ld_g(gen_addr((int5){e, c + 4, 0, 0, 0}, part_cnt));
        const int v5 = s_i32_ld_g(gen_addr((int5){e, c + 5, 0, 0, 0}, part_cnt));
        const int v6 = s_i32_ld_g(gen_addr((int5){e, c + 6, 0, 0, 0}, part_cnt));
        const int v7 = s_i32_ld_g(gen_addr((int5){e, c + 7, 0, 0, 0}, part_cnt));
        acc += (v0 + v1) + (v2 + v3) + (v4 + v5) + (v6 + v7);
      }
      cnt[e] = acc;
      full_v0[e] = 0;
      full_cnt[e] = 0;
      rem_v[e] = -1;
    }

    // Tier 1: ALL full mme_cap chunks of hot experts get multi-tile MME execution FIRST!
    for (int e = 0; e < local_experts; ++e) {
      int r = cnt[e];
      if (r >= mme_cap && v_used < v_max) {
        full_v0[e] = v_used;
        int fc = 0;
        while (r >= mme_cap && v_used < v_max) {
          s_i32_st_g(gen_addr((int5){v_used, 0, 0, 0, 0}, mme_tile_exp), e);
          v_used += 1;
          fc += 1;
          r -= mme_cap;
        }
        full_cnt[e] = fc;
      }
    }
    // Tier 2: Medium remainders (>= max(4, mme_cap/4))
    const int med_thresh = s_i32_max(4, mme_cap >> 2);
    for (int e = 0; e < local_experts && v_used < v_max; ++e) {
      const int r = cnt[e] - full_cnt[e] * mme_cap;
      if (r >= med_thresh) {
        rem_v[e] = v_used;
        s_i32_st_g(gen_addr((int5){v_used, 0, 0, 0, 0}, mme_tile_exp), e);
        v_used += 1;
      }
    }
    // Tier 3: Small remainders (1 .. med_thresh - 1)
    for (int e = 0; e < local_experts && v_used < v_max; ++e) {
      const int r = cnt[e] - full_cnt[e] * mme_cap;
      if (r > 0 && rem_v[e] < 0) {
        rem_v[e] = v_used;
        s_i32_st_g(gen_addr((int5){v_used, 0, 0, 0, 0}, mme_tile_exp), e);
        v_used += 1;
      }
    }
    for (int e = 0; e < local_experts; ++e) {
      const int covered = (full_cnt[e] + (rem_v[e] >= 0 ? 1 : 0)) * mme_cap;
      if (cnt[e] > covered) any_ovf = 1;
      const int packed = (full_cnt[e] << 16) | (full_v0[e] & 0xFFFF);
      s_i32_st_g(gen_addr((int5){0, e, 0, 0, 0}, exp_plan), packed);
      s_i32_st_g(gen_addr((int5){1, e, 0, 0, 0}, exp_plan), rem_v[e]);
    }
  } else {
    // Fallback for E > 512: assign <= 1 tile per active expert.
    for (int e = 0; e < local_experts; ++e) {
      int acc = 0;
      for (int c = 0; c < 24; ++c) {
        acc += s_i32_ld_g(gen_addr((int5){e, c, 0, 0, 0}, part_cnt));
      }
      int rv = -1;
      if (acc > 0 && v_used < v_max) {
        rv = v_used;
        s_i32_st_g(gen_addr((int5){v_used, 0, 0, 0, 0}, mme_tile_exp), e);
        v_used += 1;
      }
      if (acc > (rv >= 0 ? mme_cap : 0)) any_ovf = 1;
      s_i32_st_g(gen_addr((int5){0, e, 0, 0, 0}, exp_plan), 0);
      s_i32_st_g(gen_addr((int5){1, e, 0, 0, 0}, exp_plan), rv);
    }
  }

  for (int v = v_used; v < v_max; ++v) {
    s_i32_st_g(gen_addr((int5){v, 0, 0, 0, 0}, mme_tile_exp), -1);
  }
  s_i32_st_g(gen_addr((int5){v_max,     0, 0, 0, 0}, mme_tile_exp), any_ovf);
  s_i32_st_g(gen_addr((int5){v_max + 1, 0, 0, 0, 0}, mme_tile_exp), v_used);
}
