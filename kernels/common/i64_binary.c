// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT exact full 64-bit signed integer kernels for Gaudi2 TPC.
//   I64_OP_MODE == 0 : common/i64_binary.o
//     a, b, out : {2, num_elems} INT32 (little-endian int64: dim0=0 -> lo, dim0=1 -> hi)
//     op        : 0=Add, 1=Sub, 2=Mul, 3=BitwiseXor, 4=BitwiseAnd, 5=BitwiseOr,
//                 6=Remainder, 7=Min, 8=Max, 9=FloorDiv, 10=TruncDiv, 11=Fill, 12=Abs
//     b_is_scalar != 0: uses (b_lo_s, b_hi_s) SRFs instead of reading tensor `b`.
//     scalar_on_lhs != 0: swaps (a, b) after loading so `scalar op tensor` executes in 1 kernel.
//     Index space: {ceil(num_elems / 32), 1, 1, 1, 1} (32 int64 = 256B = 1 L1 cacheline).
//   I64_OP_MODE == 1 : common/i64_cmp.o
//     a, b : {2, num_elems} INT32 (little-endian int64), out : {num_elems} UINT8 (0/1 bool)
//     cmp_op : 0=Eq, 1=Ne, 2=Lt, 3=Le, 4=Gt, 5=Ge
//     Index space: {ceil(num_elems / 256), 1, 1, 1, 1} (256 u8 = 256B = 1 L1 cacheline).
// Uses ONLY 32-bit integer arithmetic & constant shifts (ver=20, specialFunctionUsed=0).

#ifndef I64_OP_MODE
#define I64_OP_MODE 0
#endif

static inline int i64_is_lt(unsigned int alo, unsigned int ahi,
                            unsigned int blo, unsigned int bhi) {
  const int sa = (int)ahi;
  const int sb = (int)bhi;
  return ((sa < sb) || ((sa == sb) && (alo < blo))) ? 1 : 0;
}

#if I64_OP_MODE == 0

void main(tensor a, tensor b, tensor out,
          int op, int num_elems, int b_is_scalar, int b_lo_s, int b_hi_s, int scalar_on_lhs) {
  const int num_chunks = (num_elems + 31) >> 5;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int c_end = s_i32_min(end[0], num_chunks);

  const unsigned int s_blo = (unsigned int)b_lo_s;
  const unsigned int s_bhi = (unsigned int)b_hi_s;

  for (int ch = beg[0]; ch < c_end; ++ch) {
    const int e0 = ch << 5;
    const int e1 = s_i32_min(num_elems, e0 + 32);

    #pragma clang loop unroll(disable)
    for (int e = e0; e < e1; ++e) {
      if (op == 11) {
        s_i32_st_g(gen_addr((int5){0, e, 0, 0, 0}, out), (int)s_blo);
        s_i32_st_g(gen_addr((int5){1, e, 0, 0, 0}, out), (int)s_bhi);
        continue;
      }

      const unsigned int r_alo = (unsigned int)s_i32_ld_g(gen_addr((int5){0, e, 0, 0, 0}, a));
      const unsigned int r_ahi = (unsigned int)s_i32_ld_g(gen_addr((int5){1, e, 0, 0, 0}, a));

      if (op == 12) {
        unsigned int olo = r_alo, ohi = r_ahi;
        if ((r_ahi & 0x80000000u) != 0u) {
          olo = 0u - r_alo;
          ohi = (0u - r_ahi) - ((r_alo != 0u) ? 1u : 0u);
        }
        s_i32_st_g(gen_addr((int5){0, e, 0, 0, 0}, out), (int)olo);
        s_i32_st_g(gen_addr((int5){1, e, 0, 0, 0}, out), (int)ohi);
        continue;
      }

      const unsigned int r_blo = (b_is_scalar != 0)
          ? s_blo
          : (unsigned int)s_i32_ld_g(gen_addr((int5){0, e, 0, 0, 0}, b));
      const unsigned int r_bhi = (b_is_scalar != 0)
          ? s_bhi
          : (unsigned int)s_i32_ld_g(gen_addr((int5){1, e, 0, 0, 0}, b));
      const unsigned int alo = (scalar_on_lhs != 0) ? r_blo : r_alo;
      const unsigned int ahi = (scalar_on_lhs != 0) ? r_bhi : r_ahi;
      const unsigned int blo = (scalar_on_lhs != 0) ? r_alo : r_blo;
      const unsigned int bhi = (scalar_on_lhs != 0) ? r_ahi : r_bhi;

      unsigned int olo = 0u, ohi = 0u;
      if (op == 0) {
        // Exact 64-bit Add
        olo = alo + blo;
        const unsigned int carry = (olo < alo) ? 1u : 0u;
        ohi = ahi + bhi + carry;
      } else if (op == 1) {
        // Exact 64-bit Sub
        const unsigned int borrow = (alo < blo) ? 1u : 0u;
        olo = alo - blo;
        ohi = ahi - bhi - borrow;
      } else if (op == 2) {
        // Exact 64-bit Mul (two's-complement low 64 bits via 16-bit limbs)
        const unsigned int a0 = alo & 0xFFFFu;
        const unsigned int a1 = alo >> 16;
        const unsigned int b0 = blo & 0xFFFFu;
        const unsigned int b1 = blo >> 16;
        const unsigned int p00 = a0 * b0;
        const unsigned int p01 = a0 * b1;
        const unsigned int p10 = a1 * b0;
        const unsigned int p11 = a1 * b1;
        const unsigned int mid = (p00 >> 16) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
        olo = (p00 & 0xFFFFu) | (mid << 16);
        ohi = p11 + (p01 >> 16) + (p10 >> 16) + (mid >> 16) + (alo * bhi) + (ahi * blo);
      } else if (op == 3) {
        olo = alo ^ blo;
        ohi = ahi ^ bhi;
      } else if (op == 4) {
        olo = alo & blo;
        ohi = ahi & bhi;
      } else if (op == 5) {
        olo = alo | blo;
        ohi = ahi | bhi;
      } else if (op == 7) {
        // Exact 64-bit signed Min
        const int a_lt = i64_is_lt(alo, ahi, blo, bhi);
        olo = (a_lt != 0) ? alo : blo;
        ohi = (a_lt != 0) ? ahi : bhi;
      } else if (op == 8) {
        // Exact 64-bit signed Max
        const int a_lt = i64_is_lt(alo, ahi, blo, bhi);
        olo = (a_lt != 0) ? blo : alo;
        ohi = (a_lt != 0) ? bhi : ahi;
      } else if (op == 13) {
        // Exact 64-bit left shift
        if (bhi != 0u || blo >= 64u) {
          olo = 0u;
          ohi = 0u;
        } else if (blo == 0u) {
          olo = alo;
          ohi = ahi;
        } else if (blo >= 32u) {
          olo = 0u;
          ohi = alo << (blo - 32u);
        } else {
          olo = alo << blo;
          ohi = (ahi << blo) | (alo >> (32u - blo));
        }
      } else if (op == 14) {
        // Exact 64-bit arithmetic right shift
        const unsigned int sfill = ((ahi & 0x80000000u) != 0u) ? 0xFFFFFFFFu : 0u;
        if (bhi != 0u || blo >= 64u) {
          olo = sfill;
          ohi = sfill;
        } else if (blo == 0u) {
          olo = alo;
          ohi = ahi;
        } else if (blo >= 32u) {
          const unsigned int s = blo - 32u;
          olo = (unsigned int)((int)ahi >> (int)s);
          ohi = sfill;
        } else {
          olo = (alo >> blo) | (ahi << (32u - blo));
          ohi = (unsigned int)((int)ahi >> (int)blo);
        }
      } else if (op == 6 || op == 9 || op == 10) {
        // Exact signed 64-bit Remainder (6), FloorDiv (9), TruncDiv (10)
        if ((bhi | blo) != 0u) {
          const int a_neg = ((ahi & 0x80000000u) != 0u) ? 1 : 0;
          const int b_neg = ((bhi & 0x80000000u) != 0u) ? 1 : 0;

          unsigned int ua_lo = alo, ua_hi = ahi;
          if (a_neg != 0) {
            ua_lo = 0u - alo;
            ua_hi = (0u - ahi) - ((alo != 0u) ? 1u : 0u);
          }
          unsigned int ub_lo = blo, ub_hi = bhi;
          if (b_neg != 0) {
            ub_lo = 0u - blo;
            ub_hi = (0u - bhi) - ((blo != 0u) ? 1u : 0u);
          }

          unsigned int rhi = 0u, rlo = 0u;
          unsigned int qhi = ua_hi, qlo = ua_lo;
          #pragma clang loop unroll(disable)
          for (int step = 0; step < 64; ++step) {
            const unsigned int top = qhi >> 31;
            qhi = (qhi << 1) | (qlo >> 31);
            qlo = qlo << 1;
            rhi = (rhi << 1) | (rlo >> 31);
            rlo = (rlo << 1) | top;
            const unsigned int ge_u =
                ((rhi > ub_hi) || ((rhi == ub_hi) && (rlo >= ub_lo))) ? 1u : 0u;
            const unsigned int mask = 0u - ge_u;
            const unsigned int borrow = (rlo < ub_lo) ? 1u : 0u;
            rlo = rlo - (ub_lo & mask);
            rhi = rhi - ((ub_hi + borrow) & mask);
            qlo |= ge_u;
          }

          if (op == 6) {
            if ((rhi | rlo) != 0u) {
              if (a_neg != b_neg) {
                const unsigned int borrow = (ub_lo < rlo) ? 1u : 0u;
                rlo = ub_lo - rlo;
                rhi = ub_hi - rhi - borrow;
              }
              if (b_neg != 0) {
                const unsigned int nz = (rlo != 0u) ? 1u : 0u;
                rlo = 0u - rlo;
                rhi = (0u - rhi) - nz;
              }
            }
            olo = rlo;
            ohi = rhi;
          } else {
            if (a_neg != b_neg) {
              if (op == 9 && (rhi | rlo) != 0u) {
                qlo = qlo + 1u;
                if (qlo == 0u) qhi = qhi + 1u;
              }
              const unsigned int nz = (qlo != 0u) ? 1u : 0u;
              olo = 0u - qlo;
              ohi = (0u - qhi) - nz;
            } else {
              olo = qlo;
              ohi = qhi;
            }
          }
        }
      }

      s_i32_st_g(gen_addr((int5){0, e, 0, 0, 0}, out), (int)olo);
      s_i32_st_g(gen_addr((int5){1, e, 0, 0, 0}, out), (int)ohi);
    }
  }
}

#elif I64_OP_MODE == 1

void main(tensor a, tensor b, tensor out,
          int cmp_op, int num_elems, int b_is_scalar, int b_lo_s, int b_hi_s) {
  const int num_chunks = (num_elems + 255) >> 8;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int c_end = s_i32_min(end[0], num_chunks);

  const unsigned int s_blo = (unsigned int)b_lo_s;
  const unsigned int s_bhi = (unsigned int)b_hi_s;

  for (int ch = beg[0]; ch < c_end; ++ch) {
    const int e0 = ch << 8;
    const int e1 = s_i32_min(num_elems, e0 + 256);

    #pragma clang loop unroll(disable)
    for (int e = e0; e < e1; ++e) {
      const unsigned int alo = (unsigned int)s_i32_ld_g(gen_addr((int5){0, e, 0, 0, 0}, a));
      const unsigned int ahi = (unsigned int)s_i32_ld_g(gen_addr((int5){1, e, 0, 0, 0}, a));
      const unsigned int blo = (b_is_scalar != 0)
          ? s_blo
          : (unsigned int)s_i32_ld_g(gen_addr((int5){0, e, 0, 0, 0}, b));
      const unsigned int bhi = (b_is_scalar != 0)
          ? s_bhi
          : (unsigned int)s_i32_ld_g(gen_addr((int5){1, e, 0, 0, 0}, b));

      int res = 0;
      if (cmp_op == 0) {
        res = (alo == blo && ahi == bhi) ? 1 : 0;
      } else if (cmp_op == 1) {
        res = (alo != blo || ahi != bhi) ? 1 : 0;
      } else if (cmp_op == 2) {
        res = i64_is_lt(alo, ahi, blo, bhi);
      } else if (cmp_op == 3) {
        res = (i64_is_lt(blo, bhi, alo, ahi) == 0) ? 1 : 0;
      } else if (cmp_op == 4) {
        res = i64_is_lt(blo, bhi, alo, ahi);
      } else {
        res = (i64_is_lt(alo, ahi, blo, bhi) == 0) ? 1 : 0;
      }
      s_u8_st_g(gen_addr((int5){e, 0, 0, 0, 0}, out), (unsigned char)res);
    }
  }
}

#endif
