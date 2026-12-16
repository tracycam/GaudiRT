// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT 256B-SIMD exact full 64-bit signed integer kernels for Gaudi2 TPC.
//   I64_OP_MODE == 0 : common/i64_binary.o
//     a, b, out : 1D {2 * num_elems} INT32 (little-endian int64: even=lo, odd=hi)
//     op        : 0=Add, 1=Sub, 2=Mul, 3=BitwiseXor, 4=BitwiseAnd, 5=BitwiseOr,
//                 6=Remainder, 7=Min, 8=Max, 9=FloorDiv, 10=TruncDiv, 11=Fill,
//                 12=Abs, 13=Shl, 14=Ashr
//     Index space: {ceil(num_elems / 64), 1, 1, 1, 1} (64 int64 = 512B = 2 cachelines).
//   I64_OP_MODE == 1 : common/i64_cmp.o
//     a, b : 1D {2 * num_elems} INT32, out : 1D {num_elems} UINT8 (0/1 bool)
//     cmp_op : 0=Eq, 1=Ne, 2=Lt, 3=Le, 4=Gt, 5=Ge
//     Index space: {ceil(num_elems / 256), 1, 1, 1, 1} (256 u8 = 256B = 1 cacheline).
//   I64_OP_MODE == 2 : common/i64_to_f32.o
//     a : 1D {2 * num_elems} INT32 (little-endian signed int64), out : 1D {num_elems} FP32
//     Exact IEEE-754 round-to-nearest-even across full [-2^63, 2^63 - 1].
//     Index space: {ceil(num_elems / 64), 1, 1, 1, 1} (64 f32 = 256B = 1 cacheline).
// 100% 64-lane SIMD vector loads/stores, zero scalar HBM traffic, zero SFU LUTs.

#ifndef I64_OP_MODE
#define I64_OP_MODE 0
#endif

static inline float64 i64_swap_groups(float64 x) {
  return v_f32_mov_group_b(
      x, 0xffffffff,
      SW_GROUP0_EN | SW_GROUP1_EN |
      SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
      0);
}

static inline float64 i64_extract_half(float64 x, uchar256 mask, uint64 lanes) {
  const float64 lo = v_f32_shuffle_b(x, mask, 0, 0);
  const float64 hi = v_f32_shuffle_b(i64_swap_groups(x), mask, 0, 0);
  return v_f32_sel_eq_u32_b(lanes & 4u, 0u, lo, hi);
}

static inline uint64 i64_deinterleave_64(float64 raw0, float64 raw1,
                                         uchar256 mask, uint64 lanes) {
  const float64 a = i64_extract_half(raw0, mask, lanes);
  const float64 b = i64_extract_half(raw1, mask, lanes);
  float64 v = v_f32_mov_dual_group_all_b(a, 0xffffffff, 0, 2, 0, 0, MkWrA(1, 1, 0, 0), 0);
  v = v_f32_mov_dual_group_all_b(a, 0xffffffff, 1, 3, 0, 0, MkWrA(2, 2, 0, 0), v);
  v = v_f32_mov_dual_group_all_b(b, 0xffffffff, 0, 0, 0, 2, MkWrA(0, 0, 1, 1), v);
  v = v_f32_mov_dual_group_all_b(b, 0xffffffff, 0, 0, 1, 3, MkWrA(0, 0, 2, 2), v);
  return (uint64)v;
}

static inline uint64 i64_interleave_half(float64 lo_pairs, float64 hi_pairs,
                                         uchar256 dup, uint64 lanes) {
  const float64 src_lo = v_f32_sel_eq_u32_b(lanes & 16u, 0u, lo_pairs, i64_swap_groups(lo_pairs));
  const float64 src_hi = v_f32_sel_eq_u32_b(lanes & 16u, 0u, hi_pairs, i64_swap_groups(hi_pairs));
  const uint64 lv = (uint64)v_f32_shuffle_b(src_lo, dup, 0, 0);
  const uint64 hv = (uint64)v_f32_shuffle_b(src_hi, dup, 0, 0);
  return v_u32_sel_eq_u32_b(lanes & 1u, 0u, lv, hv);
}

static inline uint64 i64_vec_is_lt(uint64 alo, uint64 ahi, uint64 blo, uint64 bhi) {
  const int64 sa = (int64)ahi;
  const int64 sb = (int64)bhi;
  const uint64 hi_lt = v_u32_sel_less_i32_b(sa, sb, (uint64)1u, (uint64)0u);
  const uint64 hi_eq = v_u32_sel_eq_u32_b(ahi, bhi, (uint64)1u, (uint64)0u);
  const uint64 lo_lt = v_u32_sel_less_u32_b(alo, blo, (uint64)1u, (uint64)0u);
  return hi_lt | (hi_eq & lo_lt);
}

#if I64_OP_MODE == 0

static inline uint128 i64_vec_neg(uint64 xlo, uint64 xhi) {
  const uint64 nz = v_u32_sel_eq_u32_b(xlo, 0u, (uint64)0u, (uint64)1u);
  uint128 r = {(uint64)0u - xlo, ((uint64)0u - xhi) - nz};
  return r;
}

void main(tensor a, tensor b, tensor out,
          int op, int num_elems, int b_is_scalar, int b_lo_s, int b_hi_s, int scalar_on_lhs) {
  const int num_chunks = (num_elems + 63) >> 6;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int c_end = s_i32_min(end[0], num_chunks);

  const uint64 lanes = read_lane_id_4b_b();
  const uchar256 even_m = (uchar256)((128u + ((lanes & 3u) << 1u)) * 0x01010101u);
  const uchar256 odd_m  = (uchar256)((128u + (((lanes & 3u) << 1u) | 1u)) * 0x01010101u);
  const uchar256 dup_m  = (uchar256)((128u + ((lanes & 15u) >> 1u)) * 0x01010101u);

  const uint64 v_sblo = (uint64)(unsigned int)b_lo_s;
  const uint64 v_sbhi = (uint64)(unsigned int)b_hi_s;
  const uint64 fill_pair = v_u32_sel_eq_u32_b(lanes & 1u, 0u, v_sblo, v_sbhi);

  for (int ch = beg[0]; ch < c_end; ++ch) {
    const int w0 = ch << 7;
    const int5 p0 = {w0, 0, 0, 0, 0};
    const int5 p1 = {w0 + 64, 0, 0, 0, 0};

    if (op == 11) {
      v_u32_st_tnsr(p0, out, fill_pair);
      v_u32_st_tnsr(p1, out, fill_pair);
      continue;
    }

    const float64 ra0 = (float64)v_u32_ld_tnsr_b(p0, a);
    const float64 ra1 = (float64)v_u32_ld_tnsr_b(p1, a);

    // Direct 64-lane fast path for bitwise ops (zero deinterleave/interleave!).
    if (op == 3 || op == 4 || op == 5) {
      const uint64 u_a0 = (uint64)ra0;
      const uint64 u_a1 = (uint64)ra1;
      const uint64 u_b0 = (b_is_scalar != 0) ? fill_pair : v_u32_ld_tnsr_b(p0, b);
      const uint64 u_b1 = (b_is_scalar != 0) ? fill_pair : v_u32_ld_tnsr_b(p1, b);
      uint64 o0, o1;
      if (op == 3) {
        o0 = u_a0 ^ u_b0; o1 = u_a1 ^ u_b1;
      } else if (op == 4) {
        o0 = u_a0 & u_b0; o1 = u_a1 & u_b1;
      } else {
        o0 = u_a0 | u_b0; o1 = u_a1 | u_b1;
      }
      v_u32_st_tnsr(p0, out, o0);
      v_u32_st_tnsr(p1, out, o1);
      continue;
    }

    const uint64 r_alo = i64_deinterleave_64(ra0, ra1, even_m, lanes);
    const uint64 r_ahi = i64_deinterleave_64(ra0, ra1, odd_m, lanes);

    uint64 olo = (uint64)0u;
    uint64 ohi = (uint64)0u;

    if (op == 12) {
      // Exact 64-bit Abs
      const uint128 n = i64_vec_neg(r_alo, r_ahi);
      const uint64 is_neg = r_ahi >> 31u;
      olo = v_u32_sel_eq_u32_b(is_neg, 1u, n.v1, r_alo);
      ohi = v_u32_sel_eq_u32_b(is_neg, 1u, n.v2, r_ahi);
    } else {
      uint64 r_blo = v_sblo;
      uint64 r_bhi = v_sbhi;
      if (b_is_scalar == 0) {
        const float64 rb0 = (float64)v_u32_ld_tnsr_b(p0, b);
        const float64 rb1 = (float64)v_u32_ld_tnsr_b(p1, b);
        r_blo = i64_deinterleave_64(rb0, rb1, even_m, lanes);
        r_bhi = i64_deinterleave_64(rb0, rb1, odd_m, lanes);
      }
      const uint64 alo = (scalar_on_lhs != 0) ? r_blo : r_alo;
      const uint64 ahi = (scalar_on_lhs != 0) ? r_bhi : r_ahi;
      const uint64 blo = (scalar_on_lhs != 0) ? r_alo : r_blo;
      const uint64 bhi = (scalar_on_lhs != 0) ? r_ahi : r_bhi;

      if (op == 0) {
        // Exact 64-bit Add
        olo = alo + blo;
        const uint64 carry = v_u32_sel_less_u32_b(olo, alo, (uint64)1u, (uint64)0u);
        ohi = ahi + bhi + carry;
      } else if (op == 1) {
        // Exact 64-bit Sub
        const uint64 borrow = v_u32_sel_less_u32_b(alo, blo, (uint64)1u, (uint64)0u);
        olo = alo - blo;
        ohi = ahi - bhi - borrow;
      } else if (op == 2) {
        // Exact 64-bit Mul (low 64 bits via 16-bit limbs)
        const uint64 a0 = alo & 0xFFFFu;
        const uint64 a1 = alo >> 16u;
        const uint64 b0 = blo & 0xFFFFu;
        const uint64 b1 = blo >> 16u;
        const uint64 p00 = a0 * b0;
        const uint64 p01 = a0 * b1;
        const uint64 p10 = a1 * b0;
        const uint64 p11 = a1 * b1;
        const uint64 mid = (p00 >> 16u) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
        olo = (p00 & 0xFFFFu) | (mid << 16u);
        ohi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u) + (alo * bhi) + (ahi * blo);
      } else if (op == 7) {
        const uint64 lt = i64_vec_is_lt(alo, ahi, blo, bhi);
        olo = v_u32_sel_eq_u32_b(lt, 1u, alo, blo);
        ohi = v_u32_sel_eq_u32_b(lt, 1u, ahi, bhi);
      } else if (op == 8) {
        const uint64 lt = i64_vec_is_lt(alo, ahi, blo, bhi);
        olo = v_u32_sel_eq_u32_b(lt, 1u, blo, alo);
        ohi = v_u32_sel_eq_u32_b(lt, 1u, bhi, ahi);
      } else if (op == 15) {
        // Exact 64-bit WrapNeg: (a < 0) ? (a + b) : a
        const uint64 is_neg = ahi >> 31u;
        const uint64 sum_lo = alo + blo;
        const uint64 carry = v_u32_sel_less_u32_b(sum_lo, alo, (uint64)1u, (uint64)0u);
        const uint64 sum_hi = ahi + bhi + carry;
        olo = v_u32_sel_eq_u32_b(is_neg, 1u, sum_lo, alo);
        ohi = v_u32_sel_eq_u32_b(is_neg, 1u, sum_hi, ahi);
      } else if (op == 13) {
        // Exact 64-bit Shl
        const uint64 big = v_u32_sel_geq_u32_b(blo, 64u, (uint64)1u,
                               v_u32_sel_eq_u32_b(bhi, 0u, (uint64)0u, (uint64)1u));
        const uint64 ge32 = v_u32_sel_geq_u32_b(blo, 32u, (uint64)1u, (uint64)0u);
        const uint64 is0  = v_u32_sel_eq_u32_b(blo, 0u, (uint64)1u, (uint64)0u);
        const uint64 s31  = blo & 31u;
        const uint64 rs31 = (32u - s31) & 31u;
        const uint64 lo_sm = alo << s31;
        const uint64 hi_sm = (ahi << s31) | (alo >> rs31);
        const uint64 hi_ge32 = alo << s31;
        olo = v_u32_sel_eq_u32_b(is0, 1u, alo, lo_sm);
        ohi = v_u32_sel_eq_u32_b(is0, 1u, ahi, hi_sm);
        olo = v_u32_sel_eq_u32_b(ge32, 1u, (uint64)0u, olo);
        ohi = v_u32_sel_eq_u32_b(ge32, 1u, hi_ge32, ohi);
        olo = v_u32_sel_eq_u32_b(big, 1u, (uint64)0u, olo);
        ohi = v_u32_sel_eq_u32_b(big, 1u, (uint64)0u, ohi);
      } else if (op == 14) {
        // Exact 64-bit Ashr
        const uint64 sfill = (uint64)((int64)ahi >> 31);
        const uint64 big = v_u32_sel_geq_u32_b(blo, 64u, (uint64)1u,
                               v_u32_sel_eq_u32_b(bhi, 0u, (uint64)0u, (uint64)1u));
        const uint64 ge32 = v_u32_sel_geq_u32_b(blo, 32u, (uint64)1u, (uint64)0u);
        const uint64 is0  = v_u32_sel_eq_u32_b(blo, 0u, (uint64)1u, (uint64)0u);
        const uint64 s31  = blo & 31u;
        const uint64 ls31 = (32u - s31) & 31u;
        const uint64 lo_sm = (alo >> s31) | (ahi << ls31);
        const uint64 hi_sm = (uint64)((int64)ahi >> (int64)s31);
        const uint64 lo_ge32 = (uint64)((int64)ahi >> (int64)s31);
        olo = v_u32_sel_eq_u32_b(is0, 1u, alo, lo_sm);
        ohi = v_u32_sel_eq_u32_b(is0, 1u, ahi, hi_sm);
        olo = v_u32_sel_eq_u32_b(ge32, 1u, lo_ge32, olo);
        ohi = v_u32_sel_eq_u32_b(ge32, 1u, sfill, ohi);
        olo = v_u32_sel_eq_u32_b(big, 1u, sfill, olo);
        ohi = v_u32_sel_eq_u32_b(big, 1u, sfill, ohi);
      } else if (op == 6 || op == 9 || op == 10) {
        // Exact 64-lane SIMD signed 64-bit Remainder (6), FloorDiv (9), TruncDiv (10)
        const uint64 b_zero = v_u32_sel_eq_u32_b(blo | bhi, 0u, (uint64)1u, (uint64)0u);
        const uint64 a_neg = ahi >> 31u;
        const uint64 b_neg = bhi >> 31u;
        const uint128 na = i64_vec_neg(alo, ahi);
        const uint128 nb = i64_vec_neg(blo, bhi);
        const uint64 ua_lo = v_u32_sel_eq_u32_b(a_neg, 1u, na.v1, alo);
        const uint64 ua_hi = v_u32_sel_eq_u32_b(a_neg, 1u, na.v2, ahi);
        const uint64 ub_lo_raw = v_u32_sel_eq_u32_b(b_neg, 1u, nb.v1, blo);
        const uint64 ub_hi_raw = v_u32_sel_eq_u32_b(b_neg, 1u, nb.v2, bhi);
        const uint64 ub_lo = v_u32_sel_eq_u32_b(b_zero, 1u, (uint64)1u, ub_lo_raw);
        const uint64 ub_hi = v_u32_sel_eq_u32_b(b_zero, 1u, (uint64)0u, ub_hi_raw);

        uint64 qlo = (uint64)0u, qhi = (uint64)0u;
        uint64 rlo = (uint64)0u, rhi = (uint64)0u;
        #pragma clang loop unroll(disable)
        for (int bit = 63; bit >= 0; --bit) {
          const uint64 abit = (bit >= 32)
              ? ((ua_hi >> (unsigned int)(bit - 32)) & 1u)
              : ((ua_lo >> (unsigned int)bit) & 1u);
          rhi = (rhi << 1u) | (rlo >> 31u);
          rlo = (rlo << 1u) | abit;
          const uint64 hi_gt = v_u32_sel_grt_u32_b(rhi, ub_hi, (uint64)1u, (uint64)0u);
          const uint64 hi_eq = v_u32_sel_eq_u32_b(rhi, ub_hi, (uint64)1u, (uint64)0u);
          const uint64 lo_ge = v_u32_sel_geq_u32_b(rlo, ub_lo, (uint64)1u, (uint64)0u);
          const uint64 ge = hi_gt | (hi_eq & lo_ge);
          const uint64 brw = v_u32_sel_less_u32_b(rlo, ub_lo, (uint64)1u, (uint64)0u);
          rlo = v_u32_sel_eq_u32_b(ge, 1u, rlo - ub_lo, rlo);
          rhi = v_u32_sel_eq_u32_b(ge, 1u, rhi - ub_hi - brw, rhi);
          if (bit >= 32) {
            qhi |= (ge << (unsigned int)(bit - 32));
          } else {
            qlo |= (ge << (unsigned int)bit);
          }
        }

        const uint64 diff_sign = a_neg ^ b_neg;
        const uint64 r_nz = v_u32_sel_eq_u32_b(rlo | rhi, 0u, (uint64)0u, (uint64)1u);

        if (op == 6) {
          // Python/PyTorch Floor Remainder
          const uint64 brw = v_u32_sel_less_u32_b(ub_lo, rlo, (uint64)1u, (uint64)0u);
          const uint64 adj_lo = ub_lo - rlo;
          const uint64 adj_hi = ub_hi - rhi - brw;
          const uint64 mag_lo = v_u32_sel_eq_u32_b(diff_sign, 1u, adj_lo, rlo);
          const uint64 mag_hi = v_u32_sel_eq_u32_b(diff_sign, 1u, adj_hi, rhi);
          const uint128 nmag = i64_vec_neg(mag_lo, mag_hi);
          const uint64 srem_lo = v_u32_sel_eq_u32_b(b_neg, 1u, nmag.v1, mag_lo);
          const uint64 srem_hi = v_u32_sel_eq_u32_b(b_neg, 1u, nmag.v2, mag_hi);
          const uint64 z_mask = b_zero | (r_nz ^ 1u);
          olo = v_u32_sel_eq_u32_b(z_mask, 1u, (uint64)0u, srem_lo);
          ohi = v_u32_sel_eq_u32_b(z_mask, 1u, (uint64)0u, srem_hi);
        } else {
          // TruncDiv (10) or FloorDiv (9)
          uint64 add1_lo = qlo + 1u;
          uint64 add1_hi = qhi + v_u32_sel_eq_u32_b(add1_lo, 0u, (uint64)1u, (uint64)0u);
          const uint64 floor_inc = (op == 9) ? (diff_sign & r_nz) : (uint64)0u;
          const uint64 mq_lo = v_u32_sel_eq_u32_b(floor_inc, 1u, add1_lo, qlo);
          const uint64 mq_hi = v_u32_sel_eq_u32_b(floor_inc, 1u, add1_hi, qhi);
          const uint128 nmq = i64_vec_neg(mq_lo, mq_hi);
          const uint64 sq_lo = v_u32_sel_eq_u32_b(diff_sign, 1u, nmq.v1, mq_lo);
          const uint64 sq_hi = v_u32_sel_eq_u32_b(diff_sign, 1u, nmq.v2, mq_hi);
          olo = v_u32_sel_eq_u32_b(b_zero, 1u, (uint64)0u, sq_lo);
          ohi = v_u32_sel_eq_u32_b(b_zero, 1u, (uint64)0u, sq_hi);
        }
      }
    }

    const float64 la = v_f32_mov_dual_group_all_b((float64)olo, 0xffffffff, 0,0,1,1, MkWrA(3,3,3,3), 0);
    const float64 ha = v_f32_mov_dual_group_all_b((float64)ohi, 0xffffffff, 0,0,1,1, MkWrA(3,3,3,3), 0);
    const float64 lb = v_f32_mov_dual_group_all_b((float64)olo, 0xffffffff, 2,2,3,3, MkWrA(3,3,3,3), 0);
    const float64 hb = v_f32_mov_dual_group_all_b((float64)ohi, 0xffffffff, 2,2,3,3, MkWrA(3,3,3,3), 0);
    v_u32_st_tnsr(p0, out, i64_interleave_half(la, ha, dup_m, lanes));
    v_u32_st_tnsr(p1, out, i64_interleave_half(lb, hb, dup_m, lanes));
  }
}

#elif I64_OP_MODE == 1

static inline uint64 i64_cmp_block64(tensor a, tensor b, int e0,
                                     int cmp_op, int b_is_scalar,
                                     uint64 v_sblo, uint64 v_sbhi,
                                     uchar256 even_m, uchar256 odd_m, uint64 lanes) {
  const int w0 = e0 << 1;
  const float64 ra0 = (float64)v_u32_ld_tnsr_b((int5){w0, 0, 0, 0, 0}, a);
  const float64 ra1 = (float64)v_u32_ld_tnsr_b((int5){w0 + 64, 0, 0, 0, 0}, a);
  const uint64 alo = i64_deinterleave_64(ra0, ra1, even_m, lanes);
  const uint64 ahi = i64_deinterleave_64(ra0, ra1, odd_m, lanes);

  uint64 blo = v_sblo;
  uint64 bhi = v_sbhi;
  if (b_is_scalar == 0) {
    const float64 rb0 = (float64)v_u32_ld_tnsr_b((int5){w0, 0, 0, 0, 0}, b);
    const float64 rb1 = (float64)v_u32_ld_tnsr_b((int5){w0 + 64, 0, 0, 0, 0}, b);
    blo = i64_deinterleave_64(rb0, rb1, even_m, lanes);
    bhi = i64_deinterleave_64(rb0, rb1, odd_m, lanes);
  }

  if (cmp_op == 0) {
    const uint64 eq_lo = v_u32_sel_eq_u32_b(alo, blo, (uint64)1u, (uint64)0u);
    const uint64 eq_hi = v_u32_sel_eq_u32_b(ahi, bhi, (uint64)1u, (uint64)0u);
    return eq_lo & eq_hi;
  }
  if (cmp_op == 1) {
    const uint64 eq_lo = v_u32_sel_eq_u32_b(alo, blo, (uint64)1u, (uint64)0u);
    const uint64 eq_hi = v_u32_sel_eq_u32_b(ahi, bhi, (uint64)1u, (uint64)0u);
    return (eq_lo & eq_hi) ^ 1u;
  }
  if (cmp_op == 2) return i64_vec_is_lt(alo, ahi, blo, bhi);
  if (cmp_op == 3) return i64_vec_is_lt(blo, bhi, alo, ahi) ^ 1u;
  if (cmp_op == 4) return i64_vec_is_lt(blo, bhi, alo, ahi);
  return i64_vec_is_lt(alo, ahi, blo, bhi) ^ 1u;
}

void main(tensor a, tensor b, tensor out,
          int cmp_op, int num_elems, int b_is_scalar, int b_lo_s, int b_hi_s) {
  const int num_chunks = (num_elems + 255) >> 8;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int c_end = s_i32_min(end[0], num_chunks);

  const uint64 lanes = read_lane_id_4b_b();
  const uchar256 even_m = (uchar256)((128u + ((lanes & 3u) << 1u)) * 0x01010101u);
  const uchar256 odd_m  = (uchar256)((128u + (((lanes & 3u) << 1u) | 1u)) * 0x01010101u);
  const uint64 v_sblo = (uint64)(unsigned int)b_lo_s;
  const uint64 v_sbhi = (uint64)(unsigned int)b_hi_s;

  for (int ch = beg[0]; ch < c_end; ++ch) {
    const int e0 = ch << 8;
    const uint64 r0 = i64_cmp_block64(a, b, e0,       cmp_op, b_is_scalar, v_sblo, v_sbhi, even_m, odd_m, lanes);
    const uint64 r1 = i64_cmp_block64(a, b, e0 + 64,  cmp_op, b_is_scalar, v_sblo, v_sbhi, even_m, odd_m, lanes);
    const uint64 r2 = i64_cmp_block64(a, b, e0 + 128, cmp_op, b_is_scalar, v_sblo, v_sbhi, even_m, odd_m, lanes);
    const uint64 r3 = i64_cmp_block64(a, b, e0 + 192, cmp_op, b_is_scalar, v_sblo, v_sbhi, even_m, odd_m, lanes);

    uint128 p01 = {r0, r1};
    uint128 p23 = {r2, r3};
    const ushort128 s01 = convert_uint128_to_ushort128(p01, SW_LINEAR);
    const ushort128 s23 = convert_uint128_to_ushort128(p23, SW_LINEAR);
    ushort256 s0123 = {s01, s23};
    const uchar256 packed = convert_ushort256_to_uchar256(s0123, SW_LINEAR);
    v_u8_st_tnsr((int5){e0, 0, 0, 0, 0}, out, packed);
  }
}

#elif I64_OP_MODE == 2

void main(tensor a, tensor out, int num_elems) {
  const int num_chunks = (num_elems + 63) >> 6;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int c_end = s_i32_min(end[0], num_chunks);

  const uint64 lanes = read_lane_id_4b_b();
  const uchar256 even_m = (uchar256)((128u + ((lanes & 3u) << 1u)) * 0x01010101u);
  const uchar256 odd_m  = (uchar256)((128u + (((lanes & 3u) << 1u) | 1u)) * 0x01010101u);

  for (int ch = beg[0]; ch < c_end; ++ch) {
    const int e0 = ch << 6;
    const int w0 = e0 << 1;
    const float64 ra0 = (float64)v_u32_ld_tnsr_b((int5){w0, 0, 0, 0, 0}, a);
    const float64 ra1 = (float64)v_u32_ld_tnsr_b((int5){w0 + 64, 0, 0, 0, 0}, a);
    const uint64 lo = i64_deinterleave_64(ra0, ra1, even_m, lanes);
    const uint64 hi = i64_deinterleave_64(ra0, ra1, odd_m, lanes);

    // Unsigned 64-bit magnitude (alo, ahi) = |x| (exact for INT64_MIN = -2^63).
    const uint64 sign_bit = hi & 0x80000000u;
    const uint64 nz_lo = v_u32_sel_eq_u32_b(lo, 0u, (uint64)0u, (uint64)1u);
    const uint64 neg_lo = (uint64)0u - lo;
    const uint64 neg_hi = ((uint64)0u - hi) - nz_lo;
    const uint64 alo = v_u32_sel_eq_u32_b(sign_bit, 0u, lo, neg_lo);
    const uint64 ahi = v_u32_sel_eq_u32_b(sign_bit, 0u, hi, neg_hi);

    // Fast exact path when ahi == 0 (|x| < 2^32, including all uint32 values).
    const uint64 f_lo_bits = (uint64)v_convert_u32_to_f32_b(alo, SW_RHNE);

    // Exact IEEE-754 RNE for ahi != 0 (|x| in [2^32, 2^63]):
    // Find msb_pos = floor(log2(ahi)) in [0..31], normalize to uint32 top32 (bit 31 = 1)
    // with dropped bits collapsed into sticky bit 0 (strictly below round bit 7).
    uint64 x = ahi;
    uint64 pos = (uint64)0u;
    const uint64 g16 = v_u32_sel_geq_u32_b(x, 0x00010000u, (uint64)16u, (uint64)0u);
    pos += g16; x >>= g16;
    const uint64 g8  = v_u32_sel_geq_u32_b(x, 0x00000100u, (uint64)8u,  (uint64)0u);
    pos += g8;  x >>= g8;
    const uint64 g4  = v_u32_sel_geq_u32_b(x, 0x00000010u, (uint64)4u,  (uint64)0u);
    pos += g4;  x >>= g4;
    const uint64 g2  = v_u32_sel_geq_u32_b(x, 0x00000004u, (uint64)2u,  (uint64)0u);
    pos += g2;  x >>= g2;
    const uint64 g1  = v_u32_sel_geq_u32_b(x, 0x00000002u, (uint64)1u,  (uint64)0u);
    pos += g1;

    const uint64 lsh = (uint64)31u - pos;  // strictly in [0..31]
    const uint64 rsh_safe = v_u32_sel_eq_u32_b(pos, 31u, (uint64)0u, pos + (uint64)1u);
    const uint64 lo_hi_part = v_u32_sel_eq_u32_b(pos, 31u, (uint64)0u, alo >> rsh_safe);
    const uint64 top32 = (ahi << lsh) | lo_hi_part;
    const uint64 dropped = alo << lsh;
    const uint64 sticky = v_u32_sel_eq_u32_b(dropped, 0u, (uint64)0u, (uint64)1u);
    const uint64 m32 = top32 | sticky;
    const uint64 f_hi_bits =
        ((uint64)v_convert_u32_to_f32_b(m32, SW_RHNE)) + ((pos + (uint64)1u) << 23u);

    const uint64 mag_bits = v_u32_sel_eq_u32_b(ahi, 0u, f_lo_bits, f_hi_bits);
    const float64 res = (float64)(mag_bits | sign_bit);
    v_f32_st_tnsr((int5){e0, 0, 0, 0, 0}, out, res);
  }
}

#endif
