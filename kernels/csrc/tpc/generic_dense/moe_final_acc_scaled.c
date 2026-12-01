// SPDX-License-Identifier: Apache-2.0
// Fused token-parallel MoE final accumulator for FP8 3D SRAM-MME w2 outputs:
// y[h, tok] = sum_{k: src_rows[k,tok]>=0} mo_bf16[h, r] * act_row_scale[0, r]
//                                         * 2^(w2_col_exp[h, le] - 127) * topk_weights[k, tok]
// Compiled twice: FP32 output (-DMOE_ACC_F32) and BF16 output (default).
// Uses coarsened 256-col blocks, dynamic h_tiles, and shift-based tile = r >> p_shift (0 div).
#include "tpc_mxfp4_lut.h"

void main(tensor mo_bf16, tensor act_row_scale, tensor w2_col_exp,
          tensor tile_experts, tensor src_rows, tensor topk_weights,
          tensor out_buf, int total_mme, int p_shift, int h_blocks_per_tile) {
  const int hidden = get_dim_size(out_buf, 0);
  const int num_tokens = get_dim_size(out_buf, 1);
  const int top_k = get_dim_size(src_rows, 0);
  const int local_experts = get_dim_size(w2_col_exp, 1);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();

  for (int tok = begin[1]; tok < end[1]; ++tok) {
    if (tok >= num_tokens) continue;
    int hit_r[64];
    int hit_le[64];
    float hit_sw[64];
    int n_hit = 0;

    int5 kp = {0, tok, 0, 0, 0};
    for (int k = 0; k < top_k; ++k) {
      const int r = s_i32_ld_g(gen_addr(kp, src_rows));
      if (r >= 0 && r < total_mme) {
        const int tile = r >> p_shift;
        const int le = s_i32_ld_g(gen_addr((int5){tile, 0, 0, 0, 0}, tile_experts));
        if (le >= 0 && le < local_experts) {
          const float rw = s_f32_ld_g(gen_addr(kp, topk_weights));
          const float rs = s_f32_ld_g(gen_addr((int5){0, r, 0, 0, 0}, act_row_scale));
          hit_r[n_hit] = r;
          hit_le[n_hit] = le;
          hit_sw[n_hit] = rw * rs;
          n_hit += 1;
        }
      }
      kp[0] += 1;
    }

    for (int hb_tile = begin[0]; hb_tile < end[0]; ++hb_tile) {
      const int b_start = hb_tile * h_blocks_per_tile;
      const int b_end = b_start + h_blocks_per_tile;
      for (int b = b_start; b < b_end; ++b) {
        const int h0 = b << 8;
        if (h0 >= hidden) break;
        const int valid_h = s_i32_min(256, hidden - h0);

        if (valid_h == 256) {
          float64 a0 = 0.0f;
          float64 a1 = 0.0f;
          float64 a2 = 0.0f;
          float64 a3 = 0.0f;
          for (int i = 0; i < n_hit; ++i) {
            const int r = hit_r[i];
            const int le = hit_le[i];
            const float64 sw = hit_sw[i];
            uchar256 ce_raw = v_u8_ld_tnsr_b((int5){h0, le, 0, 0, 0}, w2_col_exp);
            bfloat128 m0 = v_bf16_ld_tnsr_b((int5){h0, r, 0, 0, 0}, mo_bf16);
            bfloat128 m1 = v_bf16_ld_tnsr_b((int5){h0 + 128, r, 0, 0, 0}, mo_bf16);
            ushort256 ce16 = convert_uchar256_to_ushort256(ce_raw, SW_LINEAR);
            uint128 u0 = convert_ushort128_to_uint128(ce16.v1, SW_LINEAR);
            uint128 u1 = convert_ushort128_to_uint128(ce16.v2, SW_LINEAR);
            float128 x0 = convert_bfloat128_to_float128(m0, SW_LINEAR);
            float128 x1 = convert_bfloat128_to_float128(m1, SW_LINEAR);
            a0 = v_f32_mac_b(x0.v1, tpc_mxfp4_e8m0_f32(u0.v1) * sw, a0, 0);
            a1 = v_f32_mac_b(x0.v2, tpc_mxfp4_e8m0_f32(u0.v2) * sw, a1, 0);
            a2 = v_f32_mac_b(x1.v1, tpc_mxfp4_e8m0_f32(u1.v1) * sw, a2, 0);
            a3 = v_f32_mac_b(x1.v2, tpc_mxfp4_e8m0_f32(u1.v2) * sw, a3, 0);
          }
#ifdef MOE_ACC_F32
          v_f32_st_tnsr((int5){h0, tok, 0, 0, 0}, out_buf, a0);
          v_f32_st_tnsr((int5){h0 + 64, tok, 0, 0, 0}, out_buf, a1);
          v_f32_st_tnsr((int5){h0 + 128, tok, 0, 0, 0}, out_buf, a2);
          v_f32_st_tnsr((int5){h0 + 192, tok, 0, 0, 0}, out_buf, a3);
#else
          v_bf16_st_tnsr((int5){h0, tok, 0, 0, 0}, out_buf,
                         convert_float128_to_bfloat128((float128){a0, a1}, SW_LINEAR | SW_RHNE));
          v_bf16_st_tnsr((int5){h0 + 128, tok, 0, 0, 0}, out_buf,
                         convert_float128_to_bfloat128((float128){a2, a3}, SW_LINEAR | SW_RHNE));
#endif
        } else {
          const char cnt_u8 = (char)(valid_h - 1);
          float64 a0 = 0.0f;
          float64 a1 = 0.0f;
          float64 a2 = 0.0f;
          float64 a3 = 0.0f;
          for (int i = 0; i < n_hit; ++i) {
            const int r = hit_r[i];
            const int le = hit_le[i];
            const float64 sw = hit_sw[i];
            uchar256 ce_raw = v_u8_ld_tnsr_partial_b((int5){h0, le, 0, 0, 0}, w2_col_exp, cnt_u8, 0);
            ushort256 ce16 = convert_uchar256_to_ushort256(ce_raw, SW_LINEAR);
            uint128 u0 = convert_ushort128_to_uint128(ce16.v1, SW_LINEAR);
            bfloat128 m0 = (valid_h >= 128)
                               ? v_bf16_ld_tnsr_b((int5){h0, r, 0, 0, 0}, mo_bf16)
                               : v_bf16_ld_tnsr_partial_b((int5){h0, r, 0, 0, 0}, mo_bf16, cnt_u8, 0);
            float128 x0 = convert_bfloat128_to_float128(m0, SW_LINEAR);
            a0 = v_f32_mac_b(x0.v1, tpc_mxfp4_e8m0_f32(u0.v1) * sw, a0, 0);
            if (valid_h > 64) {
              a1 = v_f32_mac_b(x0.v2, tpc_mxfp4_e8m0_f32(u0.v2) * sw, a1, 0);
            }
            if (valid_h > 128) {
              uint128 u1 = convert_ushort128_to_uint128(ce16.v2, SW_LINEAR);
              bfloat128 m1 = v_bf16_ld_tnsr_partial_b((int5){h0 + 128, r, 0, 0, 0}, mo_bf16,
                                                      (char)(valid_h - 129), 0);
              float128 x1 = convert_bfloat128_to_float128(m1, SW_LINEAR);
              a2 = v_f32_mac_b(x1.v1, tpc_mxfp4_e8m0_f32(u1.v1) * sw, a2, 0);
              if (valid_h > 192) {
                a3 = v_f32_mac_b(x1.v2, tpc_mxfp4_e8m0_f32(u1.v2) * sw, a3, 0);
              }
            }
          }
#ifdef MOE_ACC_F32
          if (valid_h >= 64) {
            v_f32_st_tnsr((int5){h0, tok, 0, 0, 0}, out_buf, a0);
          } else {
            v_f32_st_tnsr_partial((int5){h0, tok, 0, 0, 0}, out_buf, a0, (char)(valid_h - 1), 0);
          }
          if (valid_h > 64) {
            if (valid_h >= 128) {
              v_f32_st_tnsr((int5){h0 + 64, tok, 0, 0, 0}, out_buf, a1);
            } else {
              v_f32_st_tnsr_partial((int5){h0 + 64, tok, 0, 0, 0}, out_buf, a1,
                                    (char)(valid_h - 65), 0);
            }
          }
          if (valid_h > 128) {
            if (valid_h >= 192) {
              v_f32_st_tnsr((int5){h0 + 128, tok, 0, 0, 0}, out_buf, a2);
            } else {
              v_f32_st_tnsr_partial((int5){h0 + 128, tok, 0, 0, 0}, out_buf, a2,
                                    (char)(valid_h - 129), 0);
            }
          }
          if (valid_h > 192) {
            v_f32_st_tnsr_partial((int5){h0 + 192, tok, 0, 0, 0}, out_buf, a3,
                                  (char)(valid_h - 193), 0);
          }
#else
          bfloat128 b0 = convert_float128_to_bfloat128((float128){a0, a1}, SW_LINEAR | SW_RHNE);
          if (valid_h >= 128) {
            v_bf16_st_tnsr((int5){h0, tok, 0, 0, 0}, out_buf, b0);
          } else {
            v_bf16_st_tnsr_partial((int5){h0, tok, 0, 0, 0}, out_buf, b0, (char)(valid_h - 1), 0);
          }
          if (valid_h > 128) {
            bfloat128 b1 = convert_float128_to_bfloat128((float128){a2, a3}, SW_LINEAR | SW_RHNE);
            v_bf16_st_tnsr_partial((int5){h0 + 128, tok, 0, 0, 0}, out_buf, b1,
                                   (char)(valid_h - 129), 0);
          }
#endif
        }
      }
    }
  }
}
