// SPDX-License-Identifier: Apache-2.0
// Division-free 2D mapped pure-VPU elementwise unary primitives.
#include "../common/tpc_math_safe.h"

static inline float64 ewise_exp_f32(float64 x) {
  float64 e = tpc_exp_f32_safe(x);
  uint64 xabs = (uint64)x & 0x7fffffffu;
  e = v_f32_sel_grt_f32_b(x, 88.722839f, (float64)(uint64)0x7f800000u, e);
  return v_f32_sel_grt_u32_b(xabs, 0x7f800000u, x, e);
}

static inline float64 ewise_silu_f32(float64 x) {
  uint64 xabs = (uint64)x & 0x7fffffffu;
  float64 s = x * tpc_sigmoid_f32_safe(x);
  s = v_f32_sel_leq_f32_b(x, -88.0f, 0.0f, s);
  return v_f32_sel_grt_u32_b(xabs, 0x7f800000u, x, s);
}

static inline float64 ewise_clamp_f32(float64 x, float alpha, float beta) {
  uint64 xabs = (uint64)x & 0x7fffffffu;
  float64 c = v_f32_min_b(v_f32_max_b(x, alpha), beta);
  return v_f32_sel_grt_u32_b(xabs, 0x7f800000u, x, c);
}

#ifdef EWISE_BF16
#define EWISE_LOOP(EXPR) \
  for (int _rb = begin[1]; _rb < end[1]; ++_rb) { \
    const int _r0 = _rb * 8; \
    const int _rend = s_i32_min(_r0 + 8, rows); \
    if (_r0 >= rows) continue; \
    for (int _cb = begin[0]; _cb < end[0]; ++_cb) { \
      const int _col = _cb * 128; \
      const int _valid = s_i32_min(128, width - _col); \
      if (_valid <= 0) continue; \
      const char _cnt = (char)(_valid - 1); \
      for (int _row = _r0; _row < _rend; ++_row) { \
        int5 _p = {_col, _row, 0, 0, 0}; \
        float128 _v = convert_bfloat128_to_float128(v_bf16_ld_tnsr_partial_b(_p, input, _cnt, 0), SW_LINEAR); \
        float64 x = _v.v1; \
        float64 _o0 = (EXPR); \
        x = _v.v2; \
        float64 _o1 = (EXPR); \
        float128 _out = {_o0, _o1}; \
        v_bf16_st_tnsr_partial(_p, output, convert_float128_to_bfloat128(_out, SW_LINEAR | SW_RHNE), _cnt, 0); \
      } \
    } \
  }
#else
#define EWISE_LOOP(EXPR) \
  for (int _rb = begin[1]; _rb < end[1]; ++_rb) { \
    const int _r0 = _rb * 8; \
    const int _rend = s_i32_min(_r0 + 8, rows); \
    if (_r0 >= rows) continue; \
    for (int _cb = begin[0]; _cb < end[0]; ++_cb) { \
      const int _col = _cb * 64; \
      const int _valid = s_i32_min(64, width - _col); \
      if (_valid <= 0) continue; \
      const char _cnt = (char)(_valid - 1); \
      for (int _row = _r0; _row < _rend; ++_row) { \
        int5 _p = {_col, _row, 0, 0, 0}; \
        float64 x = v_f32_ld_tnsr_partial_b(_p, input, _cnt, 0); \
        float64 _out = (EXPR); \
        v_f32_st_tnsr_partial(_p, output, _out, _cnt, 0); \
      } \
    } \
  }
#endif

void main(tensor input, tensor output, int op_code, float alpha, float beta) {
  const int width = get_dim_size(input, 0);
  const int rows = get_dim_size(input, 1);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const float inv_alpha = alpha != 0.0f ? (1.0f / alpha) : 0.0f;

  switch (op_code) {
    case 0: EWISE_LOOP(ewise_exp_f32(x)); break;
    case 1: EWISE_LOOP(tpc_tanh_f32_safe(x)); break;
    case 2: EWISE_LOOP(tpc_sigmoid_f32_safe(x)); break;
    case 3: EWISE_LOOP(ewise_silu_f32(x)); break;
    case 4: EWISE_LOOP(tpc_gelu_erf_f32_safe(x)); break;
    case 5: EWISE_LOOP(tpc_gelu_tanh_f32_safe(x)); break;
    case 6: EWISE_LOOP(alpha * tpc_tanh_f32_safe(x * inv_alpha)); break;
    case 7: EWISE_LOOP(ewise_clamp_f32(x, alpha, beta)); break;
    case 8: EWISE_LOOP(tpc_rsqrt_f32_safe(x)); break;
    case 9: EWISE_LOOP(tpc_sqrt_f32_safe(x)); break;
    case 10: EWISE_LOOP(-x); break;
    case 11: EWISE_LOOP((float64)((uint64)x & 0x7fffffffu)); break;
    default: break;
  }
}
