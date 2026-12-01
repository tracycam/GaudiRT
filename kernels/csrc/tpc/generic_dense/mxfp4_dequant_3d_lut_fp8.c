// SPDX-License-Identifier: Apache-2.0
// Hardware LUT_256 fused virtual-tile expert gather + 3D MXFP4 -> FP8 (E4M3 bias 7)
// dequantizer for canonical {N, K/2, E_local} weights, {N, K/32, E_local} E8M0 scales,
// and per-column {N, E_local} E8M0 exponent offset col_exp.
// Skips HBM MXFP4 weight, scale, and col_exp reads completely when
// tile_experts[tile_offset + b] < 0 (or >= local_experts), writing zeros.
//
// Hot-path invariants:
// - Loop order is (b, nb, kg) with valid_n == 256, empty-tile dispatch, and col_exp
//   loads hoisted outside the K-group loop so full-tile active and empty paths emit
//   zero LD_PARTIAL_REG, zero ST_PARTIAL_REG, zero inner jmpr branches, and zero VRF
//   spills (st_l_v = 0, ld_l_v = 0, VLM = 0 / unsetSmallVLM = 0).
// - Full-tile active K-groups unroll j = 0..15 with persistent int5 coordinates so
//   tpc-clang fuses convert_bfloat256_to_minifloat256(..., SW_LINEAR | SW_RHNE | SW_CLIP_FP)
//   + v_f8_st_tnsr into 1-op convert.bf16 all_lanes + 1-op st_tnsr pack PCK_16_TO_8
//   (only 2 stores per kp, half the write traffic of BF16).
#include "tpc_mxfp4_lut.h"

void main(tensor packed_w, tensor scales, tensor lut, tensor tile_experts,
          tensor col_exp, tensor dst_fp8, int tile_offset, int tile_tag) {
  (void)tile_tag;
  set_lut_256(lut);
  const int N = get_dim_size(packed_w, 0);
  const int k_half = get_dim_size(packed_w, 1);
  const int local_experts = get_dim_size(packed_w, 2);
  const int eb = get_dim_size(dst_fp8, 2);
  const int k_groups = k_half >> 4;
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int b_end = s_i32_min(end[2], eb);
  const int kg_end = s_i32_min(end[1], k_groups);
  const int kg_cnt = kg_end - begin[1];
  if (kg_cnt <= 0) return;
  const int kp_start = begin[1] << 4;
  const int k_start = kp_start << 1;

  for (int b = begin[2]; b < b_end; ++b) {
    const int le = s_i32_ld_g(gen_addr((int5){tile_offset + b, 0, 0, 0, 0}, tile_experts));
    const int is_empty = (le < 0 || le >= local_experts);

    for (int nb = begin[0]; nb < end[0]; ++nb) {
      const int n0 = nb << 8;
      if (n0 >= N) continue;
      const int valid_n = s_i32_min(256, N - n0);
      int5 d0 = {n0, k_start, b, 0, 0};

      if (valid_n == 256) {
        if (is_empty) {
          minifloat256 z = 0;
          const int total_pairs = kg_cnt << 4;
          for (int p = 0; p < total_pairs; p += 8) {
            #pragma clang loop unroll(full)
            for (int u = 0; u < 8; ++u) {
              v_f8_st_tnsr(d0, dst_fp8, z);
              d0[1] += 1;
              v_f8_st_tnsr(d0, dst_fp8, z);
              d0[1] += 1;
            }
          }
        } else {
          uchar256 ceraw = v_u8_ld_tnsr_b((int5){n0, le, 0, 0, 0}, col_exp);
          ushort256 ce16 = convert_uchar256_to_ushort256(ceraw, SW_LINEAR);
          short128 bias_ce0 = (short128)127 - (short128)ce16.v1;
          short128 bias_ce1 = (short128)127 - (short128)ce16.v2;
          int5 sp = {n0, begin[1], le, 0, 0};
          int5 wp = {n0, kp_start, le, 0, 0};
          for (int kg = 0; kg < kg_cnt; ++kg) {
            uchar256 sraw = v_u8_ld_tnsr_b(sp, scales);
            sp[1] += 1;
            ushort256 s16 = convert_uchar256_to_ushort256(sraw, SW_LINEAR);
            short128 d0_e = v_i16_min_b(v_i16_max_b((short128)s16.v1 + bias_ce0, (short128)0), (short128)138);
            short128 d1_e = v_i16_min_b(v_i16_max_b((short128)s16.v2 + bias_ce1, (short128)0), (short128)138);
            bfloat128 sc0 = (bfloat128)((ushort128)d0_e << 7);
            bfloat128 sc1 = (bfloat128)((ushort128)d1_e << 7);
            // Unroll 8 kp steps per loop chunk (2 chunks per kg) so tpc-clang keeps
            // VRF live range <= 40 regs (st_l_v = 0, ld_l_v = 0) while saturating VPU
            // + hardware PCK_16_TO_8 stores.
            #define DQ_FP8_STEP()                                                             \
              do {                                                                            \
                uchar256 _w = v_u8_ld_tnsr_b(wp, packed_w);                                   \
                wp[1] += 1;                                                                   \
                ushort256 _idx = convert_uchar256_to_ushort256(_w, SW_LINEAR);                \
                bfloat256 _q0 = v_bf16_lookup_2c(_idx.v1, 0, SW_LUT_PTR, (bfloat256){0});     \
                bfloat256 _q1 = v_bf16_lookup_2c(_idx.v2, 0, SW_LUT_PTR, (bfloat256){0});     \
                bfloat256 _be = {v_bf16_mul_b(_q0.v1, sc0), v_bf16_mul_b(_q1.v1, sc1)};       \
                bfloat256 _bo = {v_bf16_mul_b(_q0.v2, sc0), v_bf16_mul_b(_q1.v2, sc1)};       \
                v_f8_st_tnsr(d0, dst_fp8,                                                     \
                             convert_bfloat256_to_minifloat256(_be, SW_LINEAR | SW_RHNE | SW_CLIP_FP)); \
                d0[1] += 1;                                                                   \
                v_f8_st_tnsr(d0, dst_fp8,                                                     \
                             convert_bfloat256_to_minifloat256(_bo, SW_LINEAR | SW_RHNE | SW_CLIP_FP)); \
                d0[1] += 1;                                                                   \
              } while (0)
            // Unroll 8 kp steps per loop chunk (2 chunks per kg) so tpc-clang keeps
            // VRF live range <= 40 regs (st_l_v = 0, ld_l_v = 0) while saturating VPU
            // + hardware PCK_16_TO_8 stores.
            #pragma clang loop unroll(disable)
            for (int h = 0; h < 2; ++h) {
              DQ_FP8_STEP(); DQ_FP8_STEP(); DQ_FP8_STEP(); DQ_FP8_STEP();
              DQ_FP8_STEP(); DQ_FP8_STEP(); DQ_FP8_STEP(); DQ_FP8_STEP();
            }
            #undef DQ_FP8_STEP
          }
        }
      } else if (valid_n <= 128) {
        const char cnt_n = (char)(valid_n - 1);
        if (is_empty) {
          minifloat256 z = 0;
          const int total_pairs = kg_cnt << 4;
          for (int p = 0; p < total_pairs; ++p) {
            v_f8_st_tnsr_partial(d0, dst_fp8, z, cnt_n, 0);
            d0[1] += 1;
            v_f8_st_tnsr_partial(d0, dst_fp8, z, cnt_n, 0);
            d0[1] += 1;
          }
        } else {
          uchar256 ceraw = v_u8_ld_tnsr_partial_b((int5){n0, le, 0, 0, 0}, col_exp, cnt_n, 0);
          ushort256 ce16 = convert_uchar256_to_ushort256(ceraw, SW_LINEAR);
          int5 sp = {n0, begin[1], le, 0, 0};
          int5 wp = {n0, kp_start, le, 0, 0};
          bfloat128 z128 = 0;
          for (int kg = 0; kg < kg_cnt; ++kg) {
            uchar256 sraw = v_u8_ld_tnsr_partial_b(sp, scales, cnt_n, 0);
            sp[1] += 1;
            ushort256 s16 = convert_uchar256_to_ushort256(sraw, SW_LINEAR);
            bfloat128 sc0 = tpc_mxfp4_rel_exp_bf16(s16.v1, ce16.v1);
            for (int j = 0; j < 16; ++j) {
              uchar256 wraw = v_u8_ld_tnsr_partial_b(wp, packed_w, cnt_n, 0);
              wp[1] += 1;
              ushort256 idx = convert_uchar256_to_ushort256(wraw, SW_LINEAR);
              bfloat256 q0 = v_bf16_lookup_2c(idx.v1, 0, SW_LUT_PTR, (bfloat256){0});
              bfloat256 be = {v_bf16_mul_b(q0.v1, sc0), z128};
              bfloat256 bo = {v_bf16_mul_b(q0.v2, sc0), z128};
              v_f8_st_tnsr_partial(
                  d0, dst_fp8,
                  convert_bfloat256_to_minifloat256(be, SW_LINEAR | SW_RHNE | SW_CLIP_FP),
                  cnt_n, 0);
              d0[1] += 1;
              v_f8_st_tnsr_partial(
                  d0, dst_fp8,
                  convert_bfloat256_to_minifloat256(bo, SW_LINEAR | SW_RHNE | SW_CLIP_FP),
                  cnt_n, 0);
              d0[1] += 1;
            }
          }
        }
      } else {
        // 128 < valid_n < 256
        const char cnt_n = (char)(valid_n - 1);
        if (is_empty) {
          minifloat256 z = 0;
          const int total_pairs = kg_cnt << 4;
          for (int p = 0; p < total_pairs; ++p) {
            v_f8_st_tnsr_partial(d0, dst_fp8, z, cnt_n, 0);
            d0[1] += 1;
            v_f8_st_tnsr_partial(d0, dst_fp8, z, cnt_n, 0);
            d0[1] += 1;
          }
        } else {
          uchar256 ceraw = v_u8_ld_tnsr_partial_b((int5){n0, le, 0, 0, 0}, col_exp, cnt_n, 0);
          ushort256 ce16 = convert_uchar256_to_ushort256(ceraw, SW_LINEAR);
          int5 sp = {n0, begin[1], le, 0, 0};
          int5 wp = {n0, kp_start, le, 0, 0};
          for (int kg = 0; kg < kg_cnt; ++kg) {
            uchar256 sraw = v_u8_ld_tnsr_partial_b(sp, scales, cnt_n, 0);
            sp[1] += 1;
            ushort256 s16 = convert_uchar256_to_ushort256(sraw, SW_LINEAR);
            bfloat128 sc0 = tpc_mxfp4_rel_exp_bf16(s16.v1, ce16.v1);
            bfloat128 sc1 = tpc_mxfp4_rel_exp_bf16(s16.v2, ce16.v2);
            for (int j = 0; j < 16; ++j) {
              uchar256 wraw = v_u8_ld_tnsr_partial_b(wp, packed_w, cnt_n, 0);
              wp[1] += 1;
              ushort256 idx = convert_uchar256_to_ushort256(wraw, SW_LINEAR);
              bfloat256 q0 = v_bf16_lookup_2c(idx.v1, 0, SW_LUT_PTR, (bfloat256){0});
              bfloat256 q1 = v_bf16_lookup_2c(idx.v2, 0, SW_LUT_PTR, (bfloat256){0});
              bfloat256 be = {v_bf16_mul_b(q0.v1, sc0), v_bf16_mul_b(q1.v1, sc1)};
              bfloat256 bo = {v_bf16_mul_b(q0.v2, sc0), v_bf16_mul_b(q1.v2, sc1)};
              v_f8_st_tnsr_partial(
                  d0, dst_fp8,
                  convert_bfloat256_to_minifloat256(be, SW_LINEAR | SW_RHNE | SW_CLIP_FP),
                  cnt_n, 0);
              d0[1] += 1;
              v_f8_st_tnsr_partial(
                  d0, dst_fp8,
                  convert_bfloat256_to_minifloat256(bo, SW_LINEAR | SW_RHNE | SW_CLIP_FP),
                  cnt_n, 0);
              d0[1] += 1;
            }
          }
        }
      }
    }
  }
}
