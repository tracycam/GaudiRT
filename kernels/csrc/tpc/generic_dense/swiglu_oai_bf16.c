// SPDX-License-Identifier: Apache-2.0
// Pure-VPU BF16 parameterized clamped SwiGLU (act_mode=4):
//   gate = (limit > 0) ? min(gate, limit) : gate
//   up   = (limit > 0) ? clamp(up, -limit, limit) : up
//   out  = gate * sigmoid(alpha * gate) * (up + up_bias)
// Supports both 2D {width, rows} and 3D {width, rows, batch} tensors with arbitrary width
// (including non-128-multiple tails like 10920). Zero SFU lookups (specialFunctionUsed=0),
// zero VRF->VLM spills (alpha folded into scalar clamp/log2e constants outside the loop),
// 4-vector pipelining matching silu_and_mul_bf16.c.

#define OAI_NEG_CLAMP (-87.33654475f)
#define OAI_POS_CLAMP (16.0f)
#define OAI_LOG2E (1.4426950408889634f)
#define OAI_MAGIC_RND (12582912.0f)
#define OAI_C3 (0.0558382829f)
#define OAI_C2 (0.2426394785f)
#define OAI_C1 (0.6931367339f)
#define OAI_C0 (0.9999245570f)
#define OAI_RCP_MAGIC (0x7EF127EA)

static inline float64 swiglu_oai_half(float64 g, float64 u, float neg_g_clamp, float pos_g_clamp,
                                      float alpha_log2e, float neg_alpha_log2e,
                                      int do_clamp, float limit, float neg_limit, float up_bias) {
  if (do_clamp) {
    g = v_f32_min_b(g, limit);
    u = v_f32_min_b(v_f32_max_b(u, neg_limit), limit);
  }
  float64 xc = v_f32_min_b(v_f32_max_b(g, neg_g_clamp), pos_g_clamp);
  float64 t = v_f32_mac_b(xc, (float64)neg_alpha_log2e, (float64)OAI_MAGIC_RND);
  float64 nf_neg = v_f32_mac_b(xc, (float64)alpha_log2e, t - OAI_MAGIC_RND);
  float64 p = v_f32_mac_b((float64)(-OAI_C3), nf_neg, (float64)OAI_C2);
  p = v_f32_mac_b(p, nf_neg, (float64)(-OAI_C1));
  p = v_f32_mac_b(p, nf_neg, (float64)OAI_C0);
  float64 d = 1.0f + (float64)v_i32_add_b((int64)p, v_i32_shl_b((int64)t, 23));
  float64 inv = (float64)v_i32_sub_b((int64)OAI_RCP_MAGIC, (int64)d);
  inv = inv * v_f32_mac_b(d, inv, (float64)2.0f, SW_NEG);
  float64 q = v_f32_sel_leq_f32_b(g, neg_g_clamp, 0.0f, g * inv);
  return q * (u + up_bias);
}

#define SWIGLU_OAI_256(COL, ROW, B) do { \
  int5 _gp0 = {(COL), (ROW), (B), 0, 0}, _up0 = {(COL) + width, (ROW), (B), 0, 0}; \
  int5 _gp1 = {(COL) + 128, (ROW), (B), 0, 0}, _up1 = {(COL) + 128 + width, (ROW), (B), 0, 0}; \
  float128 _g0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(_gp0, gate_up)); \
  float128 _g1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(_gp1, gate_up)); \
  if (do_clamp) { \
    _g0.v1 = v_f32_min_b(_g0.v1, limit); \
    _g0.v2 = v_f32_min_b(_g0.v2, limit); \
    _g1.v1 = v_f32_min_b(_g1.v1, limit); \
    _g1.v2 = v_f32_min_b(_g1.v2, limit); \
  } \
  float64 _x0 = v_f32_min_b(v_f32_max_b(_g0.v1, neg_g_clamp), pos_g_clamp); \
  float64 _x1 = v_f32_min_b(v_f32_max_b(_g0.v2, neg_g_clamp), pos_g_clamp); \
  float64 _x2 = v_f32_min_b(v_f32_max_b(_g1.v1, neg_g_clamp), pos_g_clamp); \
  float64 _x3 = v_f32_min_b(v_f32_max_b(_g1.v2, neg_g_clamp), pos_g_clamp); \
  float64 _t0 = v_f32_mac_b(_x0, (float64)neg_alpha_log2e, (float64)OAI_MAGIC_RND); \
  float64 _t1 = v_f32_mac_b(_x1, (float64)neg_alpha_log2e, (float64)OAI_MAGIC_RND); \
  float64 _t2 = v_f32_mac_b(_x2, (float64)neg_alpha_log2e, (float64)OAI_MAGIC_RND); \
  float64 _t3 = v_f32_mac_b(_x3, (float64)neg_alpha_log2e, (float64)OAI_MAGIC_RND); \
  float64 _f0 = v_f32_mac_b(_x0, (float64)alpha_log2e, _t0 - OAI_MAGIC_RND); \
  float64 _f1 = v_f32_mac_b(_x1, (float64)alpha_log2e, _t1 - OAI_MAGIC_RND); \
  float64 _f2 = v_f32_mac_b(_x2, (float64)alpha_log2e, _t2 - OAI_MAGIC_RND); \
  float64 _f3 = v_f32_mac_b(_x3, (float64)alpha_log2e, _t3 - OAI_MAGIC_RND); \
  float64 _p0 = v_f32_mac_b((float64)(-OAI_C3), _f0, (float64)OAI_C2); \
  float64 _p1 = v_f32_mac_b((float64)(-OAI_C3), _f1, (float64)OAI_C2); \
  float64 _p2 = v_f32_mac_b((float64)(-OAI_C3), _f2, (float64)OAI_C2); \
  float64 _p3 = v_f32_mac_b((float64)(-OAI_C3), _f3, (float64)OAI_C2); \
  _p0 = v_f32_mac_b(_p0, _f0, (float64)(-OAI_C1)); \
  _p1 = v_f32_mac_b(_p1, _f1, (float64)(-OAI_C1)); \
  _p2 = v_f32_mac_b(_p2, _f2, (float64)(-OAI_C1)); \
  _p3 = v_f32_mac_b(_p3, _f3, (float64)(-OAI_C1)); \
  _p0 = v_f32_mac_b(_p0, _f0, (float64)OAI_C0); \
  _p1 = v_f32_mac_b(_p1, _f1, (float64)OAI_C0); \
  _p2 = v_f32_mac_b(_p2, _f2, (float64)OAI_C0); \
  _p3 = v_f32_mac_b(_p3, _f3, (float64)OAI_C0); \
  float64 _d0 = 1.0f + (float64)v_i32_add_b((int64)_p0, v_i32_shl_b((int64)_t0, 23)); \
  float64 _d1 = 1.0f + (float64)v_i32_add_b((int64)_p1, v_i32_shl_b((int64)_t1, 23)); \
  float64 _d2 = 1.0f + (float64)v_i32_add_b((int64)_p2, v_i32_shl_b((int64)_t2, 23)); \
  float64 _d3 = 1.0f + (float64)v_i32_add_b((int64)_p3, v_i32_shl_b((int64)_t3, 23)); \
  float64 _i0 = (float64)v_i32_sub_b((int64)OAI_RCP_MAGIC, (int64)_d0); \
  float64 _i1 = (float64)v_i32_sub_b((int64)OAI_RCP_MAGIC, (int64)_d1); \
  float64 _i2 = (float64)v_i32_sub_b((int64)OAI_RCP_MAGIC, (int64)_d2); \
  float64 _i3 = (float64)v_i32_sub_b((int64)OAI_RCP_MAGIC, (int64)_d3); \
  _i0 = _i0 * v_f32_mac_b(_d0, _i0, (float64)2.0f, SW_NEG); \
  _i1 = _i1 * v_f32_mac_b(_d1, _i1, (float64)2.0f, SW_NEG); \
  _i2 = _i2 * v_f32_mac_b(_d2, _i2, (float64)2.0f, SW_NEG); \
  _i3 = _i3 * v_f32_mac_b(_d3, _i3, (float64)2.0f, SW_NEG); \
  float128 _u0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(_up0, gate_up)); \
  float128 _u1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(_up1, gate_up)); \
  if (do_clamp) { \
    _u0.v1 = v_f32_min_b(v_f32_max_b(_u0.v1, neg_limit), limit); \
    _u0.v2 = v_f32_min_b(v_f32_max_b(_u0.v2, neg_limit), limit); \
    _u1.v1 = v_f32_min_b(v_f32_max_b(_u1.v1, neg_limit), limit); \
    _u1.v2 = v_f32_min_b(v_f32_max_b(_u1.v2, neg_limit), limit); \
  } \
  float64 _q0 = v_f32_sel_leq_f32_b(_g0.v1, neg_g_clamp, 0.0f, _g0.v1 * _i0); \
  float64 _q1 = v_f32_sel_leq_f32_b(_g0.v2, neg_g_clamp, 0.0f, _g0.v2 * _i1); \
  float64 _q2 = v_f32_sel_leq_f32_b(_g1.v1, neg_g_clamp, 0.0f, _g1.v1 * _i2); \
  float64 _q3 = v_f32_sel_leq_f32_b(_g1.v2, neg_g_clamp, 0.0f, _g1.v2 * _i3); \
  float128 _p_0 = {_q0 * (_u0.v1 + up_bias), _q1 * (_u0.v2 + up_bias)}; \
  float128 _p_1 = {_q2 * (_u1.v1 + up_bias), _q3 * (_u1.v2 + up_bias)}; \
  v_bf16_st_tnsr(_gp0, output, convert_float128_to_bfloat128(_p_0, SW_RHNE)); \
  v_bf16_st_tnsr(_gp1, output, convert_float128_to_bfloat128(_p_1, SW_RHNE)); \
} while (0)

void main(tensor gate_up, tensor output, float alpha, float limit, float up_bias) {
  const int width = get_dim_size(output, 0);
  const int rows = get_dim_size(output, 1);
  const int do_clamp = (limit > 0.0f) ? 1 : 0;
  const float neg_limit = -limit;
  const float safe_alpha = (alpha > 1e-6f) ? alpha : 1.0f;
  const float inv_alpha = 1.0f / safe_alpha;
  const float neg_g_clamp = OAI_NEG_CLAMP * inv_alpha;
  const float pos_g_clamp = OAI_POS_CLAMP * inv_alpha;
  const float alpha_log2e = safe_alpha * OAI_LOG2E;
  const float neg_alpha_log2e = -alpha_log2e;
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int b_end = s_i32_max(begin[2] + 1, end[2]);
  for (int b = begin[2]; b < b_end; ++b) {
    for (int rb = begin[1]; rb < end[1]; ++rb) {
      int r0 = rb * 8;
      int r_end = s_i32_min(r0 + 8, rows);
      for (int cb = begin[0]; cb < end[0]; ++cb) {
        int c0 = cb * 512;
        int c_end = s_i32_min(c0 + 512, width);
        if (c_end - c0 == 512) {
          for (int row = r0; row < r_end; ++row) {
            SWIGLU_OAI_256(c0, row, b);
            SWIGLU_OAI_256(c0 + 256, row, b);
          }
        } else {
          for (int row = r0; row < r_end; ++row) {
            int col = c0;
            for (; col + 256 <= c_end; col += 256) {
              SWIGLU_OAI_256(col, row, b);
            }
            for (; col < c_end; col += 128) {
              int5 gate_pos = {col, row, b, 0, 0};
              int5 up_pos = {col + width, row, b, 0, 0};
              if (c_end - col < 128) {
                int count = c_end - col - 1;
                float128 gate = v_convert_bf16_to_f32_all_b(
                    v_bf16_ld_tnsr_partial_b(gate_pos, gate_up, (char)count, 0));
                float128 up = v_convert_bf16_to_f32_all_b(
                    v_bf16_ld_tnsr_partial_b(up_pos, gate_up, (char)count, 0));
                float128 out = {
                    swiglu_oai_half(gate.v1, up.v1, neg_g_clamp, pos_g_clamp, alpha_log2e,
                                    neg_alpha_log2e, do_clamp, limit, neg_limit, up_bias),
                    swiglu_oai_half(gate.v2, up.v2, neg_g_clamp, pos_g_clamp, alpha_log2e,
                                    neg_alpha_log2e, do_clamp, limit, neg_limit, up_bias),
                };
                v_bf16_st_tnsr_partial(gate_pos, output,
                                       convert_float128_to_bfloat128(out, SW_RHNE),
                                       (char)count, 0);
              } else {
                float128 gate = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(gate_pos, gate_up));
                float128 up = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(up_pos, gate_up));
                float128 out = {
                    swiglu_oai_half(gate.v1, up.v1, neg_g_clamp, pos_g_clamp, alpha_log2e,
                                    neg_alpha_log2e, do_clamp, limit, neg_limit, up_bias),
                    swiglu_oai_half(gate.v2, up.v2, neg_g_clamp, pos_g_clamp, alpha_log2e,
                                    neg_alpha_log2e, do_clamp, limit, neg_limit, up_bias),
                };
                v_bf16_st_tnsr(gate_pos, output, convert_float128_to_bfloat128(out, SW_RHNE));
              }
            }
          }
        }
      }
    }
  }
}
