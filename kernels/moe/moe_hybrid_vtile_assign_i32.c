// SPDX-License-Identifier: Apache-2.0
// Stage 1b (1-core, O(E) ONLY — ~15 us independent of T!):
// Reads per-expert counts `mme_tok[0, le]` (4x-unrolled), assigns virtual MME tiles across
// Tiers 1 (full mme_cap chunks) -> 2 (medium remainders) -> 3 (small remainders) up to V_max = E,
// and writes:
//   - mme_tile_exp[0..E-1] : local expert id owning virtual tile v (or -1 if unused)
//   - mme_tile_exp[E]      : any_ovf (1 if any expert has spilled pairs > 0, else 0)
//   - mme_tile_exp[E + 1]  : v_used (number of active virtual tiles in [0..E])
//   - exp_plan {2, E}      : [0, le] = (full_cnt << 16) | (full_v0 & 0xFFFF), [1, le] = rem_v
void main(tensor mme_tok, tensor mme_tile_exp, tensor exp_plan,
          int local_experts, int mme_cap, int single_tile_per_expert) {
  const int v_max = local_experts;
  int cnt[512];
  int full_v0[512];
  int full_cnt[512];
  int rem_v[512];

  const int use_slm = (local_experts <= 512);
  int v_used = 0;
  int any_ovf = 0;

  if (use_slm) {
    int le = 0;
    for (; le + 4 <= local_experts; le += 4) {
      const int c0 = s_i32_ld_g(gen_addr((int5){0, le + 0, 0, 0, 0}, mme_tok));
      const int c1 = s_i32_ld_g(gen_addr((int5){0, le + 1, 0, 0, 0}, mme_tok));
      const int c2 = s_i32_ld_g(gen_addr((int5){0, le + 2, 0, 0, 0}, mme_tok));
      const int c3 = s_i32_ld_g(gen_addr((int5){0, le + 3, 0, 0, 0}, mme_tok));
      cnt[le + 0] = c0; cnt[le + 1] = c1; cnt[le + 2] = c2; cnt[le + 3] = c3;
      full_v0[le + 0] = 0; full_v0[le + 1] = 0; full_v0[le + 2] = 0; full_v0[le + 3] = 0;
      full_cnt[le + 0] = 0; full_cnt[le + 1] = 0; full_cnt[le + 2] = 0; full_cnt[le + 3] = 0;
      rem_v[le + 0] = -1; rem_v[le + 1] = -1; rem_v[le + 2] = -1; rem_v[le + 3] = -1;
    }
    for (; le < local_experts; ++le) {
      cnt[le] = s_i32_ld_g(gen_addr((int5){0, le, 0, 0, 0}, mme_tok));
      full_v0[le] = 0;
      full_cnt[le] = 0;
      rem_v[le] = -1;
    }

    if (single_tile_per_expert != 0) {
      for (int e = 0; e < local_experts; ++e) {
        if (cnt[e] > 0 && v_used < v_max) {
          rem_v[e] = v_used;
          s_i32_st_g(gen_addr((int5){v_used, 0, 0, 0, 0}, mme_tile_exp), e);
          v_used += 1;
        }
        if (cnt[e] > mme_cap) any_ovf = 1;
      }
    } else {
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
      }
    }

    for (int e = 0; e < local_experts; ++e) {
      const int packed = (full_cnt[e] << 16) | (full_v0[e] & 0xFFFF);
      s_i32_st_g(gen_addr((int5){0, e, 0, 0, 0}, exp_plan), packed);
      s_i32_st_g(gen_addr((int5){1, e, 0, 0, 0}, exp_plan), rem_v[e]);
    }
  } else {
    // Fallback for E > 512: 1 tile per active expert.
    for (int e = 0; e < local_experts; ++e) {
      const int c = s_i32_ld_g(gen_addr((int5){0, e, 0, 0, 0}, mme_tok));
      int rv = -1;
      if (c > 0 && v_used < v_max) {
        rv = v_used;
        s_i32_st_g(gen_addr((int5){v_used, 0, 0, 0, 0}, mme_tile_exp), e);
        v_used += 1;
      }
      if (c > mme_cap) any_ovf = 1;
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
