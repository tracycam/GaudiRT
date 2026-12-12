// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT Exact Block-32 OCP UE8M0 FP8 -> BF16 Weight Tile Dequantizer.
// Feeds 2-slot 48 MiB SRAM Ping-Pong MME BF16 GEMM (overlapped TPC || 2xMME, 0 HBM scratch):
//   w_fp8   : {K, N} FP8_143 (HBM, IEEE-143)
//   w_scale : {K/32, ceil(N/block_n)} UINT8 (OCP UE8M0: 0->2^-127, 1..254->2^(u-127), 255->NaN)
//   out     : {K, cn} BF16 (48 MiB SRAM slot, sequential 256B stores along FCD K)
//
// Exploits:
//   1. Hardware `ld_tnsr UNPCK_8_TO_16` + `convert_minifloat256_to_bfloat256(w, SW_LINEAR)`
//      (2 instructions total -> linear BF16 [0..127] and [128..255], zero software deinterleave).
//   2. Exact pure-BF16 split power-of-2 scaling `(bf * 2^(a-63)) * 2^(b-64)`:
//      because IEEE-143 FP8 values are exact in BF16 and powers of 2 never round mantissas,
//      this is 100% bit-exact across all 256x256 (w, u) pairs (including u=0, 254, 255->NaN).
//   3. 4-row A/B software-pipelined HBM streaming sharing UE8M0 scales across each `block_n`
//      strip (zero VLM spills, 0 SFU LUTs, supports arbitrary block_n >= 1 and K % 32 == 0).

static inline bfloat256 expand_ue8m0_bf16_pair(
    uchar256 s_bcast, uchar256 shuf_a, uchar256 shuf_b) {
  const uint64 ua = ((uint64)v_u8_shuffle_b(s_bcast, shuf_a, 0, shuf_a)) & 0xFFu;
  const uint64 ub = ((uint64)v_u8_shuffle_b(s_bcast, shuf_b, 0, shuf_b)) & 0xFFu;
  const uint64 a0 = ua >> 1u, b0 = ua - a0;
  const uint64 a1 = ub >> 1u, b1 = ub - a1;
  const float64 p1_0 = (float64)v_u32_sel_eq_u32_b(ua, 255u, 0x7fc00000u, (a0 + 64u) << 23u);
  const float64 p1_1 = (float64)v_u32_sel_eq_u32_b(ub, 255u, 0x7fc00000u, (a1 + 64u) << 23u);
  const float64 p2_0 = (float64)((b0 + 63u) << 23u);
  const float64 p2_1 = (float64)((b1 + 63u) << 23u);
  bfloat256 r;
  r.v1 = convert_float128_to_bfloat128((float128){p1_0, p1_1}, SW_LINEAR | SW_RHNE);
  r.v2 = convert_float128_to_bfloat128((float128){p2_0, p2_1}, SW_LINEAR | SW_RHNE);
  return r;
}

#define DEQ_STORE_FULL_4(b0, b1, b2, b3, p1l, p2l, p1h, p2h, c, r0, out)        \
  do {                                                                          \
    const bfloat128 _l0 = ((b0).v1 * (p1l)) * (p2l);                            \
    const bfloat128 _h0 = ((b0).v2 * (p1h)) * (p2h);                            \
    const bfloat128 _l1 = ((b1).v1 * (p1l)) * (p2l);                            \
    const bfloat128 _h1 = ((b1).v2 * (p1h)) * (p2h);                            \
    const bfloat128 _l2 = ((b2).v1 * (p1l)) * (p2l);                            \
    const bfloat128 _h2 = ((b2).v2 * (p1h)) * (p2h);                            \
    const bfloat128 _l3 = ((b3).v1 * (p1l)) * (p2l);                            \
    const bfloat128 _h3 = ((b3).v2 * (p1h)) * (p2h);                            \
    v_bf16_st_tnsr((int5){(c),       (r0) + 0, 0, 0, 0}, (out), _l0);           \
    v_bf16_st_tnsr((int5){(c) + 128, (r0) + 0, 0, 0, 0}, (out), _h0);           \
    v_bf16_st_tnsr((int5){(c),       (r0) + 1, 0, 0, 0}, (out), _l1);           \
    v_bf16_st_tnsr((int5){(c) + 128, (r0) + 1, 0, 0, 0}, (out), _h1);           \
    v_bf16_st_tnsr((int5){(c),       (r0) + 2, 0, 0, 0}, (out), _l2);           \
    v_bf16_st_tnsr((int5){(c) + 128, (r0) + 2, 0, 0, 0}, (out), _h2);           \
    v_bf16_st_tnsr((int5){(c),       (r0) + 3, 0, 0, 0}, (out), _l3);           \
    v_bf16_st_tnsr((int5){(c) + 128, (r0) + 3, 0, 0, 0}, (out), _h3);           \
  } while (0)

void main(tensor w_fp8, tensor w_scale, tensor out,
          int n0, int cn, int block_n) {
  const int K = get_dim_size(out, 0);
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int r_end = s_i32_min(end[1], cn);
  const int cb_beg = beg[0];
  const int cb_end = end[0];

  const uint64 lid = read_lane_id_4b_b();
  const uint64 hi_half = lid >> 5u;  // 0 for FP32 lanes 0..31, 1 for 32..63
  const uchar256 shuf01 = (uchar256)((0x80u | hi_half) * 0x01010101u);
  const uchar256 shuf23 = (uchar256)((0x82u | hi_half) * 0x01010101u);
  const uchar256 shuf45 = (uchar256)((0x84u | hi_half) * 0x01010101u);
  const uchar256 shuf67 = (uchar256)((0x86u | hi_half) * 0x01010101u);

  if (block_n > 1) {
    // Process contiguous row strips sharing the same scale row `nb = (n0 + r) / block_n`.
    // Scale expansion is computed ONCE per (nb, cb) and amortized across up to `block_n` rows!
    int r_blk = beg[1];
    while (r_blk < r_end) {
      const int nr_blk = n0 + r_blk;
      const int nb = (block_n == 32) ? (nr_blk >> 5) : (nr_blk / block_n);
      const int nr_next = (nb + 1) * block_n;
      const int r_lim = s_i32_min(r_end, nr_next - n0);

      for (int cb = cb_beg; cb < cb_end; ++cb) {
        const int c = cb << 8;
        if (c >= K) break;
        const int rem = K - c;

        const uchar256 s_raw = v_u8_ld_tnsr_b((int5){c >> 5, nb, 0, 0, 0}, w_scale);
        const uchar256 s_bcast = (uchar256)v_f32_mov_dual_group_all_b(
            (float64)s_raw, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
        const bfloat256 plo = expand_ue8m0_bf16_pair(s_bcast, shuf01, shuf23);
        const bfloat256 phi = expand_ue8m0_bf16_pair(s_bcast, shuf45, shuf67);

        int r = r_blk;
        if (rem >= 256 && r + 8 <= r_lim) {
          // 2-phase 4-row A/B Ping-Pong (zero a=b phi copies -> zero %D register aliasing!).
          bfloat256 a0 = convert_minifloat256_to_bfloat256(
              v_f8_ld_tnsr_b((int5){c, n0 + r + 0, 0, 0, 0}, w_fp8), SW_LINEAR);
          bfloat256 a1 = convert_minifloat256_to_bfloat256(
              v_f8_ld_tnsr_b((int5){c, n0 + r + 1, 0, 0, 0}, w_fp8), SW_LINEAR);
          bfloat256 a2 = convert_minifloat256_to_bfloat256(
              v_f8_ld_tnsr_b((int5){c, n0 + r + 2, 0, 0, 0}, w_fp8), SW_LINEAR);
          bfloat256 a3 = convert_minifloat256_to_bfloat256(
              v_f8_ld_tnsr_b((int5){c, n0 + r + 3, 0, 0, 0}, w_fp8), SW_LINEAR);

          #pragma clang loop unroll(disable)
          for (; r + 12 <= r_lim; r += 8) {
            const bfloat256 b0 = convert_minifloat256_to_bfloat256(
                v_f8_ld_tnsr_b((int5){c, n0 + r + 4, 0, 0, 0}, w_fp8), SW_LINEAR);
            const bfloat256 b1 = convert_minifloat256_to_bfloat256(
                v_f8_ld_tnsr_b((int5){c, n0 + r + 5, 0, 0, 0}, w_fp8), SW_LINEAR);
            const bfloat256 b2 = convert_minifloat256_to_bfloat256(
                v_f8_ld_tnsr_b((int5){c, n0 + r + 6, 0, 0, 0}, w_fp8), SW_LINEAR);
            const bfloat256 b3 = convert_minifloat256_to_bfloat256(
                v_f8_ld_tnsr_b((int5){c, n0 + r + 7, 0, 0, 0}, w_fp8), SW_LINEAR);
            DEQ_STORE_FULL_4(a0, a1, a2, a3, plo.v1, plo.v2, phi.v1, phi.v2, c, r + 0, out);

            a0 = convert_minifloat256_to_bfloat256(
                v_f8_ld_tnsr_b((int5){c, n0 + r + 8, 0, 0, 0}, w_fp8), SW_LINEAR);
            a1 = convert_minifloat256_to_bfloat256(
                v_f8_ld_tnsr_b((int5){c, n0 + r + 9, 0, 0, 0}, w_fp8), SW_LINEAR);
            a2 = convert_minifloat256_to_bfloat256(
                v_f8_ld_tnsr_b((int5){c, n0 + r + 10, 0, 0, 0}, w_fp8), SW_LINEAR);
            a3 = convert_minifloat256_to_bfloat256(
                v_f8_ld_tnsr_b((int5){c, n0 + r + 11, 0, 0, 0}, w_fp8), SW_LINEAR);
            DEQ_STORE_FULL_4(b0, b1, b2, b3, plo.v1, plo.v2, phi.v1, phi.v2, c, r + 4, out);
          }
          if (r + 8 <= r_lim) {
            const bfloat256 b0 = convert_minifloat256_to_bfloat256(
                v_f8_ld_tnsr_b((int5){c, n0 + r + 4, 0, 0, 0}, w_fp8), SW_LINEAR);
            const bfloat256 b1 = convert_minifloat256_to_bfloat256(
                v_f8_ld_tnsr_b((int5){c, n0 + r + 5, 0, 0, 0}, w_fp8), SW_LINEAR);
            const bfloat256 b2 = convert_minifloat256_to_bfloat256(
                v_f8_ld_tnsr_b((int5){c, n0 + r + 6, 0, 0, 0}, w_fp8), SW_LINEAR);
            const bfloat256 b3 = convert_minifloat256_to_bfloat256(
                v_f8_ld_tnsr_b((int5){c, n0 + r + 7, 0, 0, 0}, w_fp8), SW_LINEAR);
            DEQ_STORE_FULL_4(a0, a1, a2, a3, plo.v1, plo.v2, phi.v1, phi.v2, c, r + 0, out);
            DEQ_STORE_FULL_4(b0, b1, b2, b3, plo.v1, plo.v2, phi.v1, phi.v2, c, r + 4, out);
            r += 8;
          } else {
            DEQ_STORE_FULL_4(a0, a1, a2, a3, plo.v1, plo.v2, phi.v1, phi.v2, c, r + 0, out);
            r += 4;
          }
        }
        for (; r < r_lim; ++r) {
          const bfloat256 bf = convert_minifloat256_to_bfloat256(
              v_f8_ld_tnsr_b((int5){c, n0 + r, 0, 0, 0}, w_fp8), SW_LINEAR);
          const bfloat128 out_lo = (bf.v1 * plo.v1) * plo.v2;
          const int rem_lo = s_i32_min(rem, 128);
          if (rem_lo >= 128) {
            v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, out, out_lo);
          } else {
            v_bf16_st_tnsr_partial((int5){c, r, 0, 0, 0}, out, out_lo, (char)(rem_lo - 1), 0);
          }
          if (rem > 128) {
            const bfloat128 out_hi = (bf.v2 * phi.v1) * phi.v2;
            const int rem_hi = rem - 128;
            if (rem_hi >= 128) {
              v_bf16_st_tnsr((int5){c + 128, r, 0, 0, 0}, out, out_hi);
            } else {
              v_bf16_st_tnsr_partial((int5){c + 128, r, 0, 0, 0}, out, out_hi, (char)(rem_hi - 1), 0);
            }
          }
        }
      }
      r_blk = r_lim;
    }
    return;
  }

  // block_n == 1 (OCP MXFP8 per-row block-32).
  for (int r = beg[1]; r < r_end; ++r) {
    const int nr = n0 + r;
    #pragma clang loop unroll(disable)
    for (int cb = cb_beg; cb < cb_end; ++cb) {
      const int c = cb << 8;
      if (c >= K) break;
      const int rem = K - c;

      const bfloat256 bf = convert_minifloat256_to_bfloat256(
          v_f8_ld_tnsr_b((int5){c, nr, 0, 0, 0}, w_fp8), SW_LINEAR);
      const uchar256 s_raw = v_u8_ld_tnsr_b((int5){c >> 5, nr, 0, 0, 0}, w_scale);
      const uchar256 s_bcast = (uchar256)v_f32_mov_dual_group_all_b(
          (float64)s_raw, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
      const bfloat256 plo = expand_ue8m0_bf16_pair(s_bcast, shuf01, shuf23);
      const bfloat256 phi = expand_ue8m0_bf16_pair(s_bcast, shuf45, shuf67);

      const bfloat128 out_lo = (bf.v1 * plo.v1) * plo.v2;
      const int rem_lo = s_i32_min(rem, 128);
      if (rem_lo >= 128) {
        v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, out, out_lo);
      } else {
        v_bf16_st_tnsr_partial((int5){c, r, 0, 0, 0}, out, out_lo, (char)(rem_lo - 1), 0);
      }
      if (rem > 128) {
        const bfloat128 out_hi = (bf.v2 * phi.v1) * phi.v2;
        const int rem_hi = rem - 128;
        if (rem_hi >= 128) {
          v_bf16_st_tnsr((int5){c + 128, r, 0, 0, 0}, out, out_hi);
        } else {
          v_bf16_st_tnsr_partial((int5){c + 128, r, 0, 0, 0}, out, out_hi, (char)(rem_hi - 1), 0);
        }
      }
    }
  }
}
