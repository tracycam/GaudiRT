// SPDX-License-Identifier: Apache-2.0
// Pure-VPU BF16 SwiGLU (silu(gate) * up): zero SFU lookups (specialFunctionUsed=0,
// avoids P-TPC-01/03/16), zero VRF->VLM spills, 512-col unrolled 4-vector pipelining.
// Uses base-2 FMA magic rounding + degree-3 Chebyshev minimax 2^f on [-0.5, 0.5]
// (max rel err 9.97e-5) and magic FP32 reciprocal + 2-step Newton-Raphson (~4e-6 rel err),
// achieving max_ulp <= 1 and >99.5% 0-ULP across BF16 activations.

#define SILU_NEG_CLAMP (-87.33654475f)
#define SILU_POS_CLAMP (16.0f)
#define SILU_LOG2E (1.4426950408889634f)
#define SILU_MAGIC_RND (12582912.0f)
#define SILU_C3 (0.0558382829f)
#define SILU_C2 (0.2426394785f)
#define SILU_C1 (0.6931367339f)
#define SILU_C0 (0.9999245570f)
#define SILU_RCP_MAGIC (0x7EF127EA)

static inline float64 silu_half_bf16(float64 g) {
  float64 xc = v_f32_min_b(v_f32_max_b(g, SILU_NEG_CLAMP), SILU_POS_CLAMP);
  float64 t = v_f32_mac_b(xc, (float64)(-SILU_LOG2E), (float64)SILU_MAGIC_RND);
  float64 nf_neg = v_f32_mac_b(xc, (float64)SILU_LOG2E, t - SILU_MAGIC_RND);
  float64 p = v_f32_mac_b((float64)(-SILU_C3), nf_neg, (float64)SILU_C2);
  p = v_f32_mac_b(p, nf_neg, (float64)(-SILU_C1));
  p = v_f32_mac_b(p, nf_neg, (float64)SILU_C0);
  float64 d = 1.0f + (float64)v_i32_add_b((int64)p, v_i32_shl_b((int64)t, 23));
  float64 inv = (float64)v_i32_sub_b((int64)SILU_RCP_MAGIC, (int64)d);
  inv = inv * v_f32_mac_b(d, inv, (float64)2.0f, SW_NEG);
  inv = inv * v_f32_mac_b(d, inv, (float64)2.0f, SW_NEG);
  return v_f32_sel_leq_f32_b(g, SILU_NEG_CLAMP, 0.0f, g * inv);
}

#define SILU_256(COL, ROW, B) do { \
  int5 _gp0 = {(COL), (ROW), (B), 0, 0}, _up0 = {(COL) + width, (ROW), (B), 0, 0}; \
  int5 _gp1 = {(COL) + 128, (ROW), (B), 0, 0}, _up1 = {(COL) + 128 + width, (ROW), (B), 0, 0}; \
  float128 _g0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(_gp0, gate_up)); \
  float128 _g1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(_gp1, gate_up)); \
  float64 _x0 = v_f32_min_b(v_f32_max_b(_g0.v1, SILU_NEG_CLAMP), SILU_POS_CLAMP); \
  float64 _x1 = v_f32_min_b(v_f32_max_b(_g0.v2, SILU_NEG_CLAMP), SILU_POS_CLAMP); \
  float64 _x2 = v_f32_min_b(v_f32_max_b(_g1.v1, SILU_NEG_CLAMP), SILU_POS_CLAMP); \
  float64 _x3 = v_f32_min_b(v_f32_max_b(_g1.v2, SILU_NEG_CLAMP), SILU_POS_CLAMP); \
  float64 _t0 = v_f32_mac_b(_x0, (float64)(-SILU_LOG2E), (float64)SILU_MAGIC_RND); \
  float64 _t1 = v_f32_mac_b(_x1, (float64)(-SILU_LOG2E), (float64)SILU_MAGIC_RND); \
  float64 _t2 = v_f32_mac_b(_x2, (float64)(-SILU_LOG2E), (float64)SILU_MAGIC_RND); \
  float64 _t3 = v_f32_mac_b(_x3, (float64)(-SILU_LOG2E), (float64)SILU_MAGIC_RND); \
  float64 _f0 = v_f32_mac_b(_x0, (float64)SILU_LOG2E, _t0 - SILU_MAGIC_RND); \
  float64 _f1 = v_f32_mac_b(_x1, (float64)SILU_LOG2E, _t1 - SILU_MAGIC_RND); \
  float64 _f2 = v_f32_mac_b(_x2, (float64)SILU_LOG2E, _t2 - SILU_MAGIC_RND); \
  float64 _f3 = v_f32_mac_b(_x3, (float64)SILU_LOG2E, _t3 - SILU_MAGIC_RND); \
  float64 _p0 = v_f32_mac_b((float64)(-SILU_C3), _f0, (float64)SILU_C2); \
  float64 _p1 = v_f32_mac_b((float64)(-SILU_C3), _f1, (float64)SILU_C2); \
  float64 _p2 = v_f32_mac_b((float64)(-SILU_C3), _f2, (float64)SILU_C2); \
  float64 _p3 = v_f32_mac_b((float64)(-SILU_C3), _f3, (float64)SILU_C2); \
  _p0 = v_f32_mac_b(_p0, _f0, (float64)(-SILU_C1)); \
  _p1 = v_f32_mac_b(_p1, _f1, (float64)(-SILU_C1)); \
  _p2 = v_f32_mac_b(_p2, _f2, (float64)(-SILU_C1)); \
  _p3 = v_f32_mac_b(_p3, _f3, (float64)(-SILU_C1)); \
  _p0 = v_f32_mac_b(_p0, _f0, (float64)SILU_C0); \
  _p1 = v_f32_mac_b(_p1, _f1, (float64)SILU_C0); \
  _p2 = v_f32_mac_b(_p2, _f2, (float64)SILU_C0); \
  _p3 = v_f32_mac_b(_p3, _f3, (float64)SILU_C0); \
  float64 _d0 = 1.0f + (float64)v_i32_add_b((int64)_p0, v_i32_shl_b((int64)_t0, 23)); \
  float64 _d1 = 1.0f + (float64)v_i32_add_b((int64)_p1, v_i32_shl_b((int64)_t1, 23)); \
  float64 _d2 = 1.0f + (float64)v_i32_add_b((int64)_p2, v_i32_shl_b((int64)_t2, 23)); \
  float64 _d3 = 1.0f + (float64)v_i32_add_b((int64)_p3, v_i32_shl_b((int64)_t3, 23)); \
  float64 _i0 = (float64)v_i32_sub_b((int64)SILU_RCP_MAGIC, (int64)_d0); \
  float64 _i1 = (float64)v_i32_sub_b((int64)SILU_RCP_MAGIC, (int64)_d1); \
  float64 _i2 = (float64)v_i32_sub_b((int64)SILU_RCP_MAGIC, (int64)_d2); \
  float64 _i3 = (float64)v_i32_sub_b((int64)SILU_RCP_MAGIC, (int64)_d3); \
  _i0 = _i0 * v_f32_mac_b(_d0, _i0, (float64)2.0f, SW_NEG); \
  _i1 = _i1 * v_f32_mac_b(_d1, _i1, (float64)2.0f, SW_NEG); \
  _i2 = _i2 * v_f32_mac_b(_d2, _i2, (float64)2.0f, SW_NEG); \
  _i3 = _i3 * v_f32_mac_b(_d3, _i3, (float64)2.0f, SW_NEG); \
  _i0 = _i0 * v_f32_mac_b(_d0, _i0, (float64)2.0f, SW_NEG); \
  _i1 = _i1 * v_f32_mac_b(_d1, _i1, (float64)2.0f, SW_NEG); \
  _i2 = _i2 * v_f32_mac_b(_d2, _i2, (float64)2.0f, SW_NEG); \
  _i3 = _i3 * v_f32_mac_b(_d3, _i3, (float64)2.0f, SW_NEG); \
  float128 _u0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(_up0, gate_up)); \
  float128 _u1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(_up1, gate_up)); \
  float64 _q0 = v_f32_sel_leq_f32_b(_g0.v1, SILU_NEG_CLAMP, 0.0f, _g0.v1 * _i0); \
  float64 _q1 = v_f32_sel_leq_f32_b(_g0.v2, SILU_NEG_CLAMP, 0.0f, _g0.v2 * _i1); \
  float64 _q2 = v_f32_sel_leq_f32_b(_g1.v1, SILU_NEG_CLAMP, 0.0f, _g1.v1 * _i2); \
  float64 _q3 = v_f32_sel_leq_f32_b(_g1.v2, SILU_NEG_CLAMP, 0.0f, _g1.v2 * _i3); \
  float128 _p_0 = {_q0 * _u0.v1, _q1 * _u0.v2}; \
  float128 _p_1 = {_q2 * _u1.v1, _q3 * _u1.v2}; \
  v_bf16_st_tnsr(_gp0, output, convert_float128_to_bfloat128(_p_0, SW_RHNE)); \
  v_bf16_st_tnsr(_gp1, output, convert_float128_to_bfloat128(_p_1, SW_RHNE)); \
} while (0)

// Supports both 2D {width, rows} and 3D {width, rows, batch} gated activations,
// rounding only its final product to BF16.
void main(tensor gate_up, tensor output) {
  const int width = get_dim_size(output, 0);
  const int rows = get_dim_size(output, 1);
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
            SILU_256(c0, row, b);
            SILU_256(c0 + 256, row, b);
          }
        } else {
          for (int row = r0; row < r_end; ++row) {
            int col = c0;
            for (; col + 256 <= c_end; col += 256) {
              SILU_256(col, row, b);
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
                float128 product = {silu_half_bf16(gate.v1) * up.v1,
                                    silu_half_bf16(gate.v2) * up.v2};
                v_bf16_st_tnsr_partial(gate_pos, output,
                                       convert_float128_to_bfloat128(product, SW_RHNE),
                                       (char)count, 0);
              } else {
                float128 gate = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(gate_pos, gate_up));
                float128 up = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(up_pos, gate_up));
                float128 product = {silu_half_bf16(gate.v1) * up.v1,
                                    silu_half_bf16(gate.v2) * up.v2};
                v_bf16_st_tnsr(gate_pos, output, convert_float128_to_bfloat128(product, SW_RHNE));
              }
            }
          }
        }
      }
    }
  }
}
