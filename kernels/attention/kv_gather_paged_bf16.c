// SPDX-License-Identifier: Apache-2.0
// Storage/Compute-Orthogonal Device-Dynamic 3D Paged KV Gather into 48 MiB BF16 SRAM:
//   KV_FORMAT == 0 : pool {D, capacity} BF16
//   KV_FORMAT == 1 : pool {D, capacity} FP8_143 + scale {D/32, capacity} UINT8 OCP UE8M0
//   KV_FORMAT == 2 : pool {D/2, capacity} UINT8 E2M1 + scale {D/32, capacity} UINT8 OCP UE8M0
//   block_table : [max_blocks] INT32 (logical page -> physical page ID in [0, max_num_pages))
//   seq_len_t   : [1] INT32 (runtime effective KV length on device)
//   out         : [D, tile_k, cur_kv_heads] BF16 (48 MiB SRAM destination)
//
// Properties:
//   - Zero host index expansion and zero graph re-capture when seq_len or page IDs change.
//   - Zero HBM reads for empty padding tokens k >= seq_len (writes 0 directly into SRAM).
//   - Caches phys_page per logical page (1 block_table load per page_size tokens).
//   - Clamps phys_page to [0, max_num_pages - 1] so out-of-range page IDs can never fault.
// Index space: {tile_k / 64, cur_kv_heads}.

#include "tpc_kv_codec.h"

static inline int compute_pool_row(int phys_page, int p_off, int h,
                                   int page_size, int num_kv_heads, int is_hnd) {
  if (is_hnd != 0) {
    return (phys_page * num_kv_heads + h) * page_size + p_off;
  }
  return (phys_page * page_size + p_off) * num_kv_heads + h;
}

static inline int load_safe_phys_page(tensor block_table, int p_idx, int max_num_pages) {
  int pp = s_i32_ld_g(gen_addr((int5){p_idx, 0, 0, 0, 0}, block_table));
  if (pp < 0 || pp >= max_num_pages) pp = 0;
  return pp;
}

#if KV_FORMAT == 0
void main(tensor pool, tensor block_table, tensor seq_len_t, tensor out,
          int k_start, int page_size, int page_shift,
          int num_kv_heads, int hk_base, int is_hnd,
          int max_num_pages, int max_kv_len) {
#else
void main(tensor pool, tensor scale, tensor block_table, tensor seq_len_t, tensor out,
          int k_start, int page_size, int page_shift,
          int num_kv_heads, int hk_base, int is_hnd,
          int max_num_pages, int max_kv_len) {
#endif
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int d = get_dim_size(out, 0);

  const int raw_kv = s_i32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, seq_len_t));
  const int eff_kv = s_i32_min(s_i32_max(raw_kv, 0), max_kv_len);
  const int row_step = (is_hnd != 0) ? 1 : num_kv_heads;
  const int page_mask = page_size - 1;
  const bfloat128 z128 = (bfloat128)0;
#if KV_FORMAT != 0
  const uint64 dg_shift = tpc_kv_dg_shift();
#endif
#if KV_FORMAT == 2
  const uchar256 mxfp4_lut = tpc_kv_make_mxfp4_lut();
#endif

  for (int b = begin[1]; b < end[1]; ++b) {
    const int h = hk_base + b;
    for (int kb = begin[0]; kb < end[0]; ++kb) {
      const int k_base = kb * 64;
      const int k_abs0 = k_start + k_base;

      // Fast path 1: entire 64-token block is beyond runtime seq_len -> zero HBM reads!
      if (k_abs0 >= eff_kv) {
        if (d == 256) {
          #pragma clang loop unroll(disable)
          for (int j = 0; j < 64; ++j) {
            v_bf16_st_tnsr((int5){0, k_base + j, b, 0, 0}, out, z128);
            v_bf16_st_tnsr((int5){128, k_base + j, b, 0, 0}, out, z128);
          }
        } else if (d == 128) {
          #pragma clang loop unroll(disable)
          for (int j = 0; j < 64; ++j) {
            v_bf16_st_tnsr((int5){0, k_base + j, b, 0, 0}, out, z128);
          }
        } else {
          #pragma clang loop unroll(disable)
          for (int j = 0; j < 64; ++j) {
            v_bf16_st_tnsr_partial((int5){0, k_base + j, b, 0, 0}, out, z128, 63, 0);
          }
        }
        continue;
      }

      // Compute starting (p_idx, p_off) once per 64-token block (O(1) pow2, O(log N) non-pow2).
      int p_idx, p_off;
      if (page_shift >= 0) {
        p_idx = k_abs0 >> page_shift;
        p_off = k_abs0 & page_mask;
      } else {
        int rem = k_abs0;
        p_idx = 0;
        int d_shift = page_size;
        int q_bit = 1;
        while (d_shift <= (rem >> 1)) {
          d_shift <<= 1;
          q_bit <<= 1;
        }
        while (q_bit > 0) {
          if (rem >= d_shift) {
            rem -= d_shift;
            p_idx += q_bit;
          }
          d_shift >>= 1;
          q_bit >>= 1;
        }
        p_off = rem;
      }
      int cur_pp = load_safe_phys_page(block_table, p_idx, max_num_pages);
      int cur_row = compute_pool_row(cur_pp, p_off, h, page_size, num_kv_heads, is_hnd);

      // Fast path 2: all 64 tokens valid -> 4x unrolled outstanding HBM loads!
      if (k_abs0 + 64 <= eff_kv) {
#if KV_FORMAT == 0
        if (d == 256) {
          #pragma clang loop unroll(disable)
          for (int j = 0; j < 64; j += 4) {
            int s0 = cur_row;
            if (++p_off == page_size) { p_off = 0; ++p_idx; cur_pp = load_safe_phys_page(block_table, p_idx, max_num_pages); cur_row = compute_pool_row(cur_pp, 0, h, page_size, num_kv_heads, is_hnd); } else { cur_row += row_step; }
            int s1 = cur_row;
            if (++p_off == page_size) { p_off = 0; ++p_idx; cur_pp = load_safe_phys_page(block_table, p_idx, max_num_pages); cur_row = compute_pool_row(cur_pp, 0, h, page_size, num_kv_heads, is_hnd); } else { cur_row += row_step; }
            int s2 = cur_row;
            if (++p_off == page_size) { p_off = 0; ++p_idx; cur_pp = load_safe_phys_page(block_table, p_idx, max_num_pages); cur_row = compute_pool_row(cur_pp, 0, h, page_size, num_kv_heads, is_hnd); } else { cur_row += row_step; }
            int s3 = cur_row;
            if (j + 4 < 64) {
              if (++p_off == page_size) { p_off = 0; ++p_idx; cur_pp = load_safe_phys_page(block_table, p_idx, max_num_pages); cur_row = compute_pool_row(cur_pp, 0, h, page_size, num_kv_heads, is_hnd); } else { cur_row += row_step; }
            }

            int5 p0 = {0, s0, 0, 0, 0}, p1 = {128, s0, 0, 0, 0};
            bfloat128 a0 = v_bf16_ld_tnsr_b(p0, pool); bfloat128 a1 = v_bf16_ld_tnsr_b(p1, pool);
            p0[1] = s1; p1[1] = s1;
            bfloat128 b0 = v_bf16_ld_tnsr_b(p0, pool); bfloat128 b1 = v_bf16_ld_tnsr_b(p1, pool);
            p0[1] = s2; p1[1] = s2;
            bfloat128 c0 = v_bf16_ld_tnsr_b(p0, pool); bfloat128 c1 = v_bf16_ld_tnsr_b(p1, pool);
            p0[1] = s3; p1[1] = s3;
            bfloat128 d0 = v_bf16_ld_tnsr_b(p0, pool); bfloat128 d1 = v_bf16_ld_tnsr_b(p1, pool);

            int5 o0 = {0, k_base + j, b, 0, 0}, o1 = {128, k_base + j, b, 0, 0};
            v_bf16_st_tnsr(o0, out, a0); v_bf16_st_tnsr(o1, out, a1);
            o0[1] = k_base + j + 1; o1[1] = k_base + j + 1;
            v_bf16_st_tnsr(o0, out, b0); v_bf16_st_tnsr(o1, out, b1);
            o0[1] = k_base + j + 2; o1[1] = k_base + j + 2;
            v_bf16_st_tnsr(o0, out, c0); v_bf16_st_tnsr(o1, out, c1);
            o0[1] = k_base + j + 3; o1[1] = k_base + j + 3;
            v_bf16_st_tnsr(o0, out, d0); v_bf16_st_tnsr(o1, out, d1);
          }
        } else if (d == 128) {
          #pragma clang loop unroll(disable)
          for (int j = 0; j < 64; j += 4) {
            int s0 = cur_row;
            if (++p_off == page_size) { p_off = 0; ++p_idx; cur_pp = load_safe_phys_page(block_table, p_idx, max_num_pages); cur_row = compute_pool_row(cur_pp, 0, h, page_size, num_kv_heads, is_hnd); } else { cur_row += row_step; }
            int s1 = cur_row;
            if (++p_off == page_size) { p_off = 0; ++p_idx; cur_pp = load_safe_phys_page(block_table, p_idx, max_num_pages); cur_row = compute_pool_row(cur_pp, 0, h, page_size, num_kv_heads, is_hnd); } else { cur_row += row_step; }
            int s2 = cur_row;
            if (++p_off == page_size) { p_off = 0; ++p_idx; cur_pp = load_safe_phys_page(block_table, p_idx, max_num_pages); cur_row = compute_pool_row(cur_pp, 0, h, page_size, num_kv_heads, is_hnd); } else { cur_row += row_step; }
            int s3 = cur_row;
            if (j + 4 < 64) {
              if (++p_off == page_size) { p_off = 0; ++p_idx; cur_pp = load_safe_phys_page(block_table, p_idx, max_num_pages); cur_row = compute_pool_row(cur_pp, 0, h, page_size, num_kv_heads, is_hnd); } else { cur_row += row_step; }
            }

            int5 p = {0, s0, 0, 0, 0};
            bfloat128 a0 = v_bf16_ld_tnsr_b(p, pool); p[1] = s1;
            bfloat128 b0 = v_bf16_ld_tnsr_b(p, pool); p[1] = s2;
            bfloat128 c0 = v_bf16_ld_tnsr_b(p, pool); p[1] = s3;
            bfloat128 d0 = v_bf16_ld_tnsr_b(p, pool);

            int5 o = {0, k_base + j, b, 0, 0};
            v_bf16_st_tnsr(o, out, a0); o[1] = k_base + j + 1;
            v_bf16_st_tnsr(o, out, b0); o[1] = k_base + j + 2;
            v_bf16_st_tnsr(o, out, c0); o[1] = k_base + j + 3;
            v_bf16_st_tnsr(o, out, d0);
          }
        } else {
          #pragma clang loop unroll(disable)
          for (int j = 0; j < 64; j += 4) {
            int s0 = cur_row;
            if (++p_off == page_size) { p_off = 0; ++p_idx; cur_pp = load_safe_phys_page(block_table, p_idx, max_num_pages); cur_row = compute_pool_row(cur_pp, 0, h, page_size, num_kv_heads, is_hnd); } else { cur_row += row_step; }
            int s1 = cur_row;
            if (++p_off == page_size) { p_off = 0; ++p_idx; cur_pp = load_safe_phys_page(block_table, p_idx, max_num_pages); cur_row = compute_pool_row(cur_pp, 0, h, page_size, num_kv_heads, is_hnd); } else { cur_row += row_step; }
            int s2 = cur_row;
            if (++p_off == page_size) { p_off = 0; ++p_idx; cur_pp = load_safe_phys_page(block_table, p_idx, max_num_pages); cur_row = compute_pool_row(cur_pp, 0, h, page_size, num_kv_heads, is_hnd); } else { cur_row += row_step; }
            int s3 = cur_row;
            if (j + 4 < 64) {
              if (++p_off == page_size) { p_off = 0; ++p_idx; cur_pp = load_safe_phys_page(block_table, p_idx, max_num_pages); cur_row = compute_pool_row(cur_pp, 0, h, page_size, num_kv_heads, is_hnd); } else { cur_row += row_step; }
            }

            int5 p = {0, s0, 0, 0, 0};
            bfloat128 a0 = v_bf16_ld_tnsr_partial_b(p, pool, 63, 0); p[1] = s1;
            bfloat128 b0 = v_bf16_ld_tnsr_partial_b(p, pool, 63, 0); p[1] = s2;
            bfloat128 c0 = v_bf16_ld_tnsr_partial_b(p, pool, 63, 0); p[1] = s3;
            bfloat128 d0 = v_bf16_ld_tnsr_partial_b(p, pool, 63, 0);

            int5 o = {0, k_base + j, b, 0, 0};
            v_bf16_st_tnsr_partial(o, out, a0, 63, 0); o[1] = k_base + j + 1;
            v_bf16_st_tnsr_partial(o, out, b0, 63, 0); o[1] = k_base + j + 2;
            v_bf16_st_tnsr_partial(o, out, c0, 63, 0); o[1] = k_base + j + 3;
            v_bf16_st_tnsr_partial(o, out, d0, 63, 0);
          }
        }
#else  // KV_FORMAT == 1 || KV_FORMAT == 2
        if (d == 128) {
          const uchar256 sh0 = tpc_kv_make_scale_shuf16(0u);
          #pragma clang loop unroll(disable)
          for (int j = 0; j < 64; j += 4) {
            int s0 = cur_row;
            if (++p_off == page_size) { p_off = 0; ++p_idx; cur_pp = load_safe_phys_page(block_table, p_idx, max_num_pages); cur_row = compute_pool_row(cur_pp, 0, h, page_size, num_kv_heads, is_hnd); } else { cur_row += row_step; }
            int s1 = cur_row;
            if (++p_off == page_size) { p_off = 0; ++p_idx; cur_pp = load_safe_phys_page(block_table, p_idx, max_num_pages); cur_row = compute_pool_row(cur_pp, 0, h, page_size, num_kv_heads, is_hnd); } else { cur_row += row_step; }
            int s2 = cur_row;
            if (++p_off == page_size) { p_off = 0; ++p_idx; cur_pp = load_safe_phys_page(block_table, p_idx, max_num_pages); cur_row = compute_pool_row(cur_pp, 0, h, page_size, num_kv_heads, is_hnd); } else { cur_row += row_step; }
            int s3 = cur_row;
            if (j + 4 < 64) {
              if (++p_off == page_size) { p_off = 0; ++p_idx; cur_pp = load_safe_phys_page(block_table, p_idx, max_num_pages); cur_row = compute_pool_row(cur_pp, 0, h, page_size, num_kv_heads, is_hnd); } else { cur_row += row_step; }
            }
            const uchar256 sr0 = v_u8_ld_tnsr_b((int5){0, s0, 0, 0, 0}, scale);
            const uchar256 sr1 = v_u8_ld_tnsr_b((int5){0, s1, 0, 0, 0}, scale);
            const uchar256 sr2 = v_u8_ld_tnsr_b((int5){0, s2, 0, 0, 0}, scale);
            const uchar256 sr3 = v_u8_ld_tnsr_b((int5){0, s3, 0, 0, 0}, scale);
#if KV_FORMAT == 1
            const minifloat256 a0 = v_f8_ld_tnsr_b((int5){0, s0, 0, 0, 0}, pool, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
            const minifloat256 a1 = v_f8_ld_tnsr_b((int5){0, s1, 0, 0, 0}, pool, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
            const minifloat256 a2 = v_f8_ld_tnsr_b((int5){0, s2, 0, 0, 0}, pool, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
            const minifloat256 a3 = v_f8_ld_tnsr_b((int5){0, s3, 0, 0, 0}, pool, SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
            const bfloat128 b0 = v_convert_f8_to_bf16_b(a0);
            const bfloat128 b1 = v_convert_f8_to_bf16_b(a1);
            const bfloat128 b2 = v_convert_f8_to_bf16_b(a2);
            const bfloat128 b3 = v_convert_f8_to_bf16_b(a3);
#else
            const uchar256 r0 = v_u8_ld_tnsr_b((int5){0, s0, 0, 0, 0}, pool, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1);
            const uchar256 r1 = v_u8_ld_tnsr_b((int5){0, s1, 0, 0, 0}, pool, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1);
            const uchar256 r2 = v_u8_ld_tnsr_b((int5){0, s2, 0, 0, 0}, pool, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1);
            const uchar256 r3 = v_u8_ld_tnsr_b((int5){0, s3, 0, 0, 0}, pool, SW_UNPACK | SW_UNPCK_4_TO_8, 0, 1);
            const uchar256 i0 = (r0 & (uchar256)0x0F) | (uchar256)0x80;
            const uchar256 i1 = (r1 & (uchar256)0x0F) | (uchar256)0x80;
            const uchar256 i2 = (r2 & (uchar256)0x0F) | (uchar256)0x80;
            const uchar256 i3 = (r3 & (uchar256)0x0F) | (uchar256)0x80;
            const bfloat128 b0 = convert_minifloat256_to_bfloat256((minifloat256)v_u8_shuffle_b(mxfp4_lut, i0, 0, i0), SW_LINEAR).v1;
            const bfloat128 b1 = convert_minifloat256_to_bfloat256((minifloat256)v_u8_shuffle_b(mxfp4_lut, i1, 0, i1), SW_LINEAR).v1;
            const bfloat128 b2 = convert_minifloat256_to_bfloat256((minifloat256)v_u8_shuffle_b(mxfp4_lut, i2, 0, i2), SW_LINEAR).v1;
            const bfloat128 b3 = convert_minifloat256_to_bfloat256((minifloat256)v_u8_shuffle_b(mxfp4_lut, i3, 0, i3), SW_LINEAR).v1;
#endif
            bfloat128 o0, o1, o2, o3;
            TPC_KV_APPLY_UE8M0_QUAD_ROWS128(sr0, sr1, sr2, sr3, sh0, b0, b1, b2, b3, o0, o1, o2, o3);
            v_bf16_st_tnsr((int5){0, k_base + j + 0, b, 0, 0}, out, o0);
            v_bf16_st_tnsr((int5){0, k_base + j + 1, b, 0, 0}, out, o1);
            v_bf16_st_tnsr((int5){0, k_base + j + 2, b, 0, 0}, out, o2);
            v_bf16_st_tnsr((int5){0, k_base + j + 3, b, 0, 0}, out, o3);
          }
          continue;
        }
        #pragma clang loop unroll(disable)
        for (int j = 0; j < 64; ++j) {
          const int sr = cur_row;
          if (j + 1 < 64) {
            if (++p_off == page_size) { p_off = 0; ++p_idx; cur_pp = load_safe_phys_page(block_table, p_idx, max_num_pages); cur_row = compute_pool_row(cur_pp, 0, h, page_size, num_kv_heads, is_hnd); } else { cur_row += row_step; }
          }
#if KV_FORMAT == 1
          if (d == 256) {
            const bfloat128 v0 = tpc_kv_dequant_128_2d_fp8(pool, scale, 0,   sr, 256, 256, dg_shift);
            const bfloat128 v1 = tpc_kv_dequant_128_2d_fp8(pool, scale, 128, sr, 256, 128, dg_shift);
            v_bf16_st_tnsr((int5){0,   k_base + j, b, 0, 0}, out, v0);
            v_bf16_st_tnsr((int5){128, k_base + j, b, 0, 0}, out, v1);
          } else {
            const bfloat128 v0 = tpc_kv_dequant_128_2d_fp8(pool, scale, 0, sr, 64, 64, dg_shift);
            v_bf16_st_tnsr_partial((int5){0, k_base + j, b, 0, 0}, out, v0, 63, 0);
          }
#else
          if (d == 256) {
            const bfloat256 v = tpc_kv_dequant_256_2d_mxfp4(
                pool, scale, 0, sr, 256, 256, mxfp4_lut, dg_shift);
            v_bf16_st_tnsr((int5){0,   k_base + j, b, 0, 0}, out, v.v1);
            v_bf16_st_tnsr((int5){128, k_base + j, b, 0, 0}, out, v.v2);
          } else {
            const bfloat256 v = tpc_kv_dequant_256_2d_mxfp4(
                pool, scale, 0, sr, 64, 64, mxfp4_lut, dg_shift);
            v_bf16_st_tnsr_partial((int5){0, k_base + j, b, 0, 0}, out, v.v1, 63, 0);
          }
#endif
        }
#endif
        continue;
      }

      // Tail partial block: valid for [0 .. n_valid), zero-filled for [n_valid .. 64) with zero HBM reads!
      const int n_valid = eff_kv - k_abs0;
      if (d == 256) {
        #pragma clang loop unroll(disable)
        for (int j = 0; j < n_valid; ++j) {
#if KV_FORMAT == 0
          bfloat128 v0 = v_bf16_ld_tnsr_b((int5){0, cur_row, 0, 0, 0}, pool);
          bfloat128 v1 = v_bf16_ld_tnsr_b((int5){128, cur_row, 0, 0, 0}, pool);
#elif KV_FORMAT == 1
          bfloat128 v0 = tpc_kv_dequant_128_2d_fp8(pool, scale, 0,   cur_row, 256, 256, dg_shift);
          bfloat128 v1 = tpc_kv_dequant_128_2d_fp8(pool, scale, 128, cur_row, 256, 128, dg_shift);
#else
          bfloat256 vv = tpc_kv_dequant_256_2d_mxfp4(pool, scale, 0, cur_row, 256, 256, mxfp4_lut, dg_shift);
          bfloat128 v0 = vv.v1, v1 = vv.v2;
#endif
          v_bf16_st_tnsr((int5){0, k_base + j, b, 0, 0}, out, v0);
          v_bf16_st_tnsr((int5){128, k_base + j, b, 0, 0}, out, v1);
          if (j + 1 < n_valid) {
            if (++p_off == page_size) { p_off = 0; ++p_idx; cur_pp = load_safe_phys_page(block_table, p_idx, max_num_pages); cur_row = compute_pool_row(cur_pp, 0, h, page_size, num_kv_heads, is_hnd); } else { cur_row += row_step; }
          }
        }
        #pragma clang loop unroll(disable)
        for (int j = n_valid; j < 64; ++j) {
          v_bf16_st_tnsr((int5){0, k_base + j, b, 0, 0}, out, z128);
          v_bf16_st_tnsr((int5){128, k_base + j, b, 0, 0}, out, z128);
        }
      } else if (d == 128) {
        #pragma clang loop unroll(disable)
        for (int j = 0; j < n_valid; ++j) {
#if KV_FORMAT == 0
          bfloat128 v0 = v_bf16_ld_tnsr_b((int5){0, cur_row, 0, 0, 0}, pool);
#elif KV_FORMAT == 1
          bfloat128 v0 = tpc_kv_dequant_128_2d_fp8(pool, scale, 0, cur_row, 128, 128, dg_shift);
#else
          bfloat128 v0 = tpc_kv_dequant_256_2d_mxfp4(pool, scale, 0, cur_row, 128, 128, mxfp4_lut, dg_shift).v1;
#endif
          v_bf16_st_tnsr((int5){0, k_base + j, b, 0, 0}, out, v0);
          if (j + 1 < n_valid) {
            if (++p_off == page_size) { p_off = 0; ++p_idx; cur_pp = load_safe_phys_page(block_table, p_idx, max_num_pages); cur_row = compute_pool_row(cur_pp, 0, h, page_size, num_kv_heads, is_hnd); } else { cur_row += row_step; }
          }
        }
        #pragma clang loop unroll(disable)
        for (int j = n_valid; j < 64; ++j) {
          v_bf16_st_tnsr((int5){0, k_base + j, b, 0, 0}, out, z128);
        }
      } else {
        #pragma clang loop unroll(disable)
        for (int j = 0; j < n_valid; ++j) {
#if KV_FORMAT == 0
          bfloat128 v0 = v_bf16_ld_tnsr_partial_b((int5){0, cur_row, 0, 0, 0}, pool, 63, 0);
#elif KV_FORMAT == 1
          bfloat128 v0 = tpc_kv_dequant_128_2d_fp8(pool, scale, 0, cur_row, 64, 64, dg_shift);
#else
          bfloat128 v0 = tpc_kv_dequant_256_2d_mxfp4(pool, scale, 0, cur_row, 64, 64, mxfp4_lut, dg_shift).v1;
#endif
          v_bf16_st_tnsr_partial((int5){0, k_base + j, b, 0, 0}, out, v0, 63, 0);
          if (j + 1 < n_valid) {
            if (++p_off == page_size) { p_off = 0; ++p_idx; cur_pp = load_safe_phys_page(block_table, p_idx, max_num_pages); cur_row = compute_pool_row(cur_pp, 0, h, page_size, num_kv_heads, is_hnd); } else { cur_row += row_step; }
          }
        }
        #pragma clang loop unroll(disable)
        for (int j = n_valid; j < 64; ++j) {
          v_bf16_st_tnsr_partial((int5){0, k_base + j, b, 0, 0}, out, z128, 63, 0);
        }
      }
    }
  }
}
