// SPDX-License-Identifier: Apache-2.0
// General >4 GiB 64-bit Quantized / BF16 Row Gather to BF16 output (0 SFU LUT):
//   GATHER_QUANT_MODE == 0 : BF16           weight {dim,    slab_rows, num_slabs} BF16
//   GATHER_QUANT_MODE == 1 : FP8_E4M3_UE8M0   weight {dim,    slab_rows, num_slabs} FP8_143 (IEEE-143)
//                                             scale  {dim/32, slab_rows, num_slabs} UINT8 (OCP E8M0)
//   GATHER_QUANT_MODE == 2 : MXFP4_UE8M0      weight {dim/2,  slab_rows, num_slabs} UINT8 (lo=even, hi=odd)
//                                             scale  {dim/32, slab_rows, num_slabs} UINT8 (OCP E8M0)
//   GATHER_QUANT_MODE == 3 : FP8_E4M3FN_UE8M0 weight {dim,    slab_rows, num_slabs} UINT8 (OCP E4M3FN, e=15 finite!)
//                                             scale  {dim/32, slab_rows, num_slabs} UINT8 (OCP E8M0)
//   indices : {num_indices} INT32 (indices_are_i64 == 0) or
//             {2, num_indices} INT32 little-endian INT64 (indices_are_i64 != 0)
//   out     : {dim, num_indices} BF16
//
// Properties:
//   - Works identically across HBM, SRAM, and Host PMMU (direct PCIe reads).
//   - 64-bit sharded bounds check: local = idx - row_lo; out-of-range (< row_lo, >= row_lo + num_rows,
//     or negative) never touches weight/scale and writes 0 cleanly.
//   - 3D slabbed coordinates address arbitrary multi-gigabyte (>4 GiB) tables without 32-bit overflow.
//   - Zero SFU LUT instructions (specialFunctionUsed == 0); DAZ-immune & overflow-immune OCP UE8M0.
#ifndef GATHER_QUANT_MODE
#define GATHER_QUANT_MODE 1
#endif

#if GATHER_QUANT_MODE != 0
#define MOE_QUANT_MODE 1
#include "../moe/tpc_moe_n128_mac.h"
#if GATHER_QUANT_MODE == 2
#include "../moe/tpc_moe_mxfp4.h"
#endif
#endif

#if GATHER_QUANT_MODE == 0

void main(tensor weight, tensor indices, tensor out,
          int row_lo_lo, int row_lo_hi,
          int num_rows_lo, int num_rows_hi,
          int slab_shift, int indices_are_i64) {
  const int dim = get_dim_size(out, 0);
  const int num_indices = get_dim_size(out, 1);
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int t_end = s_i32_min(end[1], num_indices);
  const int cb_begin = begin[0];
  const int cb_end = end[0];
  const int full_cols = (dim & ~127);
  const bfloat128 z128 = (bfloat128)0;

  const unsigned int rlo_lo = (unsigned int)row_lo_lo;
  const unsigned int rlo_hi = (unsigned int)row_lo_hi;
  const unsigned int nr_lo = (unsigned int)num_rows_lo;
  const unsigned int nr_hi = (unsigned int)num_rows_hi;
  const unsigned int sshift = (unsigned int)slab_shift;
  const unsigned int smask = (sshift == 0u) ? 0u : ((1u << sshift) - 1u);

  for (int t = begin[1]; t < t_end; ++t) {
    unsigned int idx_lo = 0u;
    unsigned int idx_hi = 0u;
    int non_neg = 0;
    if (indices_are_i64 != 0) {
      idx_lo = (unsigned int)s_i32_ld_g(gen_addr((int5){0, t, 0, 0, 0}, indices));
      const int hi_s = s_i32_ld_g(gen_addr((int5){1, t, 0, 0, 0}, indices));
      non_neg = (hi_s >= 0);
      idx_hi = (unsigned int)hi_s;
    } else {
      const int id_s = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, indices));
      non_neg = (id_s >= 0);
      idx_lo = (unsigned int)id_s;
      idx_hi = 0u;
    }

    const int ge_lo = (idx_hi > rlo_hi) || ((idx_hi == rlo_hi) && (idx_lo >= rlo_lo));
    const unsigned int borrow = (idx_lo < rlo_lo) ? 1u : 0u;
    const unsigned int loc_lo = idx_lo - rlo_lo;
    const unsigned int loc_hi = idx_hi - rlo_hi - borrow;
    const int lt_nr = (loc_hi < nr_hi) || ((loc_hi == nr_hi) && (loc_lo < nr_lo));
    const int valid = non_neg && ge_lo && lt_nr;

    if (!valid) {
      for (int cb = cb_begin; cb < cb_end; ++cb) {
        const int c = cb * 128;
        if (c >= dim) break;
        const int rem = dim - c;
        if (rem >= 128) {
          v_bf16_st_tnsr((int5){c, t, 0, 0, 0}, out, z128);
        } else {
          v_bf16_st_tnsr_partial((int5){c, t, 0, 0, 0}, out, z128, (char)(rem - 1), 0);
        }
      }
      continue;
    }

    const int c1 = (sshift == 0u) ? 0 : (int)(loc_lo & smask);
    const int c2 = (sshift == 0u)
        ? (int)loc_lo
        : (int)((loc_lo >> sshift) | (loc_hi << (32u - sshift)));

    int cb = cb_begin;
    #pragma clang loop unroll(disable)
    for (; cb + 3 < cb_end; cb += 4) {
      const int c0 = cb * 128;
      if (c0 + 512 > full_cols) break;
      const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){c0,       c1, c2, 0, 0}, weight);
      const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){c0 + 128, c1, c2, 0, 0}, weight);
      const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){c0 + 256, c1, c2, 0, 0}, weight);
      const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){c0 + 384, c1, c2, 0, 0}, weight);
      v_bf16_st_tnsr((int5){c0,       t, 0, 0, 0}, out, v0);
      v_bf16_st_tnsr((int5){c0 + 128, t, 0, 0, 0}, out, v1);
      v_bf16_st_tnsr((int5){c0 + 256, t, 0, 0, 0}, out, v2);
      v_bf16_st_tnsr((int5){c0 + 384, t, 0, 0, 0}, out, v3);
    }
    for (; cb < cb_end; ++cb) {
      const int c = cb * 128;
      if (c >= dim) break;
      const int rem = dim - c;
      if (rem >= 128) {
        const bfloat128 v = v_bf16_ld_tnsr_b((int5){c, c1, c2, 0, 0}, weight);
        v_bf16_st_tnsr((int5){c, t, 0, 0, 0}, out, v);
      } else {
        const char cnt = (char)(rem - 1);
        const bfloat128 v = v_bf16_ld_tnsr_partial_b((int5){c, c1, c2, 0, 0}, weight, cnt, 0);
        v_bf16_st_tnsr_partial((int5){c, t, 0, 0, 0}, out, v, cnt, 0);
      }
    }
  }
}

#else  // GATHER_QUANT_MODE == 1 (FP8_E4M3_UE8M0) || GATHER_QUANT_MODE == 2 (MXFP4_UE8M0)

void main(tensor weight, tensor scale, tensor indices, tensor out,
          int row_lo_lo, int row_lo_hi,
          int num_rows_lo, int num_rows_hi,
          int slab_shift, int indices_are_i64) {
  const int dim = get_dim_size(out, 0);
  const int num_indices = get_dim_size(out, 1);
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int t_end = s_i32_min(end[1], num_indices);
  const int cb_begin = begin[0];
  const int cb_end = end[0];
  const bfloat128 z128 = (bfloat128)0;

  const unsigned int rlo_lo = (unsigned int)row_lo_lo;
  const unsigned int rlo_hi = (unsigned int)row_lo_hi;
  const unsigned int nr_lo = (unsigned int)num_rows_lo;
  const unsigned int nr_hi = (unsigned int)num_rows_hi;
  const unsigned int sshift = (unsigned int)slab_shift;
  const unsigned int smask = (sshift == 0u) ? 0u : ((1u << sshift) - 1u);

  // Shuffle index mapping each 8-lane FP32 block k (k = lid >> 3 in 0..7) to scale byte k
  // replicated in bytes 0..7 of every 64-byte Dual Group (0x80..0x87 avoids bits 5/6).
  const uint64 lid = read_lane_id_4b_b();
  const uchar256 scale_shuf_idx = (uchar256)((0x80u | (lid >> 3u)) * 0x01010101u);

#if GATHER_QUANT_MODE == 2
  const uchar256 mxfp4_lut = tpc_mxfp4_make_fp8_lut64();
#endif

  for (int t = begin[1]; t < t_end; ++t) {
    unsigned int idx_lo = 0u;
    unsigned int idx_hi = 0u;
    int non_neg = 0;
    if (indices_are_i64 != 0) {
      idx_lo = (unsigned int)s_i32_ld_g(gen_addr((int5){0, t, 0, 0, 0}, indices));
      const int hi_s = s_i32_ld_g(gen_addr((int5){1, t, 0, 0, 0}, indices));
      non_neg = (hi_s >= 0);
      idx_hi = (unsigned int)hi_s;
    } else {
      const int id_s = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, indices));
      non_neg = (id_s >= 0);
      idx_lo = (unsigned int)id_s;
      idx_hi = 0u;
    }

    const int ge_lo = (idx_hi > rlo_hi) || ((idx_hi == rlo_hi) && (idx_lo >= rlo_lo));
    const unsigned int borrow = (idx_lo < rlo_lo) ? 1u : 0u;
    const unsigned int loc_lo = idx_lo - rlo_lo;
    const unsigned int loc_hi = idx_hi - rlo_hi - borrow;
    const int lt_nr = (loc_hi < nr_hi) || ((loc_hi == nr_hi) && (loc_lo < nr_lo));
    const int valid = non_neg && ge_lo && lt_nr;

    if (!valid) {
      for (int cb = cb_begin; cb < cb_end; ++cb) {
        const int c = cb * 256;
        if (c >= dim) break;
        const int rem = dim - c;
        const int rem_lo = s_i32_min(rem, 128);
        if (rem_lo >= 128) {
          v_bf16_st_tnsr((int5){c, t, 0, 0, 0}, out, z128);
        } else {
          v_bf16_st_tnsr_partial((int5){c, t, 0, 0, 0}, out, z128, (char)(rem_lo - 1), 0);
        }
        if (rem > 128) {
          const int rem_hi = rem - 128;
          if (rem_hi >= 128) {
            v_bf16_st_tnsr((int5){c + 128, t, 0, 0, 0}, out, z128);
          } else {
            v_bf16_st_tnsr_partial((int5){c + 128, t, 0, 0, 0}, out, z128, (char)(rem_hi - 1), 0);
          }
        }
      }
      continue;
    }

    const int c1 = (sshift == 0u) ? 0 : (int)(loc_lo & smask);
    const int c2 = (sshift == 0u)
        ? (int)loc_lo
        : (int)((loc_lo >> sshift) | (loc_hi << (32u - sshift)));

    #pragma clang loop unroll(disable)
    for (int cb = cb_begin; cb < cb_end; ++cb) {
      const int c = cb * 256;
      if (c >= dim) break;
      const int rem = dim - c;

#if GATHER_QUANT_MODE == 1
      const minifloat256 w_f8 = v_f8_ld_tnsr_b((int5){c, c1, c2, 0, 0}, weight);
#elif GATHER_QUANT_MODE == 3
      // Bit-exact OCP E4M3FN -> Gaudi2 IEEE-143 + BF16 exponent fixup (0 SFU LUTs):
      //   e < 15 -> identical to IEEE-143; e == 15, m != 7 (0x78..0x7E / 0xF8..0xFE) ->
      //   shift e=15 -> e=14 (exact *0.5), convert via HW, then add 0x0080 to BF16 exp (exact *2.0);
      //   0x7F / 0xFF (NaN) -> unchanged (HW produces NaN).
      const uchar256 w_u8 = v_u8_ld_tnsr_b((int5){c, c1, c2, 0, 0}, weight);
      const uchar256 abs_u8 = w_u8 & (uchar256)0x7F;
      const uchar256 is_e15 = v_u8_sel_grt_u8_b(
          abs_u8, (uchar256)0x77,
          v_u8_sel_less_u8_b(abs_u8, (uchar256)0x7F, (uchar256)1, (uchar256)0),
          (uchar256)0);
      const minifloat256 w_f8 = (minifloat256)(w_u8 - (is_e15 << (uchar256)3));
      const ushort256 e15_u16 = convert_uchar256_to_ushort256(is_e15, 0);
#else
      const uchar256 raw4 = v_u8_ld_tnsr_b(
          (int5){c >> 1, c1, c2, 0, 0}, weight, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1);
      const uchar256 nib_idx = (raw4 & (uchar256)0x0F) | (uchar256)0x80;
      const minifloat256 w_f8 = (minifloat256)v_u8_shuffle_b(mxfp4_lut, nib_idx, 0, nib_idx);
#endif
      const uchar256 s_raw = v_u8_ld_tnsr_b((int5){c >> 5, c1, c2, 0, 0}, scale);

      // Replicate DG0 (scale bytes 0..7) to all 4 DGs and gather 8-lane OCP UE8M0 blocks.
      const uchar256 s_bcast = (uchar256)v_f32_mov_dual_group_all_b(
          (float64)s_raw, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
      const uint64 u_vec =
          ((uint64)v_u8_shuffle_b(s_bcast, scale_shuf_idx, 0, scale_shuf_idx)) & 0xFFu;

      // DAZ-immune & overflow-immune OCP UE8M0 split: 2^(u-127) = 2^(a-63) * 2^(b-64), u==255 -> qNaN.
      const uint64 a = u_vec >> 1u;
      const uint64 b = u_vec - a;
      const float64 p1 =
          (float64)v_u32_sel_eq_u32_b(u_vec, 255u, 0x7fc00000u, (a + 64u) << 23u);
      const float64 p2 = (float64)((b + 63u) << 23u);

      // All 4 FP32 interleaved vectors share identical 8-lane block ownership across DG0..3!
      const bfloat256 bf = v_convert_f8_to_bf16_all_b(w_f8);
#if GATHER_QUANT_MODE == 3
      const bfloat128 bf_v1 = (bfloat128)((ushort128)bf.v1 + (e15_u16.v1 << (ushort128)7));
      const bfloat128 bf_v2 = (bfloat128)((ushort128)bf.v2 + (e15_u16.v2 << (ushort128)7));
      const float128 f_even = v_convert_bf16_to_f32_all_b(bf_v1);
      const float128 f_odd  = v_convert_bf16_to_f32_all_b(bf_v2);
#else
      const float128 f_even = v_convert_bf16_to_f32_all_b(bf.v1);
      const float128 f_odd  = v_convert_bf16_to_f32_all_b(bf.v2);
#endif

      const float64 y0 = (f_even.v1 * p1) * p2;
      const float64 y1 = (f_even.v2 * p1) * p2;
      const float64 y2 = (f_odd.v1  * p1) * p2;
      const float64 y3 = (f_odd.v2  * p1) * p2;

      const tpc_moe_256_t lin =
          tpc_moe_deinterleave_f32_256((float128){y0, y1}, (float128){y2, y3});
      const bfloat128 out_lo = convert_float128_to_bfloat128(lin.v0, SW_LINEAR | SW_RHNE);

      const int rem_lo = s_i32_min(rem, 128);
      if (rem_lo >= 128) {
        v_bf16_st_tnsr((int5){c, t, 0, 0, 0}, out, out_lo);
      } else {
        v_bf16_st_tnsr_partial((int5){c, t, 0, 0, 0}, out, out_lo, (char)(rem_lo - 1), 0);
      }
      if (rem > 128) {
        const bfloat128 out_hi = convert_float128_to_bfloat128(lin.v1, SW_LINEAR | SW_RHNE);
        const int rem_hi = rem - 128;
        if (rem_hi >= 128) {
          v_bf16_st_tnsr((int5){c + 128, t, 0, 0, 0}, out, out_hi);
        } else {
          v_bf16_st_tnsr_partial((int5){c + 128, t, 0, 0, 0}, out, out_hi, (char)(rem_hi - 1), 0);
        }
      }
    }
  }
}

#endif
