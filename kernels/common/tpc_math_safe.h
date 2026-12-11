// SPDX-License-Identifier: Apache-2.0
#ifndef GAUDIRT_TPC_MATH_SAFE_H
#define GAUDIRT_TPC_MATH_SAFE_H

#define TPC_LOG2E_F32  1.4426950408889634f
#define TPC_LN2_HI_F32 6.9314575195e-01f
#define TPC_LN2_LO_F32 1.4286067653e-06f

// Pure-VPU 2-FMA Cody-Waite + Estrin degree-6 minimax expf (<= 2 ULP across
// [-87, 88.3], exact P(0)=1.0f): avoids Gaudi2 SFU/LUT -k*ln(2) discontinuity
// (P-TPC-01), 16 KiB VLM cap (P-TPC-03), and single-constant x*log2(e) range
// reduction drift (P-NUM-43) in 14 VPU ops with low VRF pressure.
static inline float64 tpc_exp_f32_safe(float64 x) {
  float64 xc = v_f32_min_b(v_f32_max_b(x, -87.33654475f), 88.37626266f);
  int64 ni = v_convert_f32_to_i32_b(xc * TPC_LOG2E_F32, SW_RHNE);
  float64 nf = v_convert_i32_to_f32_b(ni, SW_RHNE);
  float64 r = v_f32_mac_b(nf, -TPC_LN2_HI_F32, xc, 0);
  r = v_f32_mac_b(nf, -TPC_LN2_LO_F32, r, 0);
  float64 r2 = r * r, r4 = r2 * r2;
  float64 q0 = v_f32_mac_b(r2, 1.3875052100e-03f, r * 8.3728292957e-03f + 4.1667692363e-02f, 0);
  float64 q1 = v_f32_mac_b(r2, r * 1.6666479409e-01f + 4.9999994040e-01f, r + 1.0f, 0);
  float64 mant = v_f32_mac_b(r4, q0, q1, 0);
  float64 res = (float64)v_i32_add_b((int64)mant, v_i32_shl_b(ni, 23));
  return v_f32_sel_less_f32_b(x, -87.33654475f, 0.0f, res);
}

// Non-positive argument fast path (x <= 0, e.g. shifted softmax scores):
// skips upper clamp and interleaves 2 or 4 vectors to hide VPU FMA latency.
#define TPC_EXP_NEG_F32_PAIR(x0, x1, out0, out1) do { \
  float64 _x0 = v_f32_max_b((x0), -87.33654475f), _x1 = v_f32_max_b((x1), -87.33654475f); \
  int64 _n0 = v_convert_f32_to_i32_b(_x0 * TPC_LOG2E_F32, SW_RHNE); \
  int64 _n1 = v_convert_f32_to_i32_b(_x1 * TPC_LOG2E_F32, SW_RHNE); \
  float64 _nf0 = v_convert_i32_to_f32_b(_n0, SW_RHNE), _nf1 = v_convert_i32_to_f32_b(_n1, SW_RHNE); \
  float64 _r0 = v_f32_mac_b(_nf0, -TPC_LN2_HI_F32, _x0, 0); \
  float64 _r1 = v_f32_mac_b(_nf1, -TPC_LN2_HI_F32, _x1, 0); \
  _r0 = v_f32_mac_b(_nf0, -TPC_LN2_LO_F32, _r0, 0); \
  _r1 = v_f32_mac_b(_nf1, -TPC_LN2_LO_F32, _r1, 0); \
  _n0 = v_i32_shl_b(_n0, 23); _n1 = v_i32_shl_b(_n1, 23); \
  float64 _s0 = _r0 * _r0, _s1 = _r1 * _r1; \
  float64 _f0 = _s0 * _s0, _f1 = _s1 * _s1; \
  float64 _a0 = v_f32_mac_b(_s0, 1.3875052100e-03f, _r0 * 8.3728292957e-03f + 4.1667692363e-02f, 0); \
  float64 _a1 = v_f32_mac_b(_s1, 1.3875052100e-03f, _r1 * 8.3728292957e-03f + 4.1667692363e-02f, 0); \
  float64 _b0 = v_f32_mac_b(_s0, _r0 * 1.6666479409e-01f + 4.9999994040e-01f, _r0 + 1.0f, 0); \
  float64 _b1 = v_f32_mac_b(_s1, _r1 * 1.6666479409e-01f + 4.9999994040e-01f, _r1 + 1.0f, 0); \
  _b0 = v_f32_mac_b(_f0, _a0, _b0, 0); \
  _b1 = v_f32_mac_b(_f1, _a1, _b1, 0); \
  (out0) = (float64)v_i32_add_b((int64)_b0, _n0); \
  (out1) = (float64)v_i32_add_b((int64)_b1, _n1); \
} while (0)

#define TPC_EXP_NEG_F32_QUAD(x0, x1, x2, x3, out0, out1, out2, out3) do { \
  float64 _x0 = v_f32_max_b((x0), -87.33654475f), _x1 = v_f32_max_b((x1), -87.33654475f); \
  float64 _x2 = v_f32_max_b((x2), -87.33654475f), _x3 = v_f32_max_b((x3), -87.33654475f); \
  int64 _n0 = v_convert_f32_to_i32_b(_x0 * TPC_LOG2E_F32, SW_RHNE); \
  int64 _n1 = v_convert_f32_to_i32_b(_x1 * TPC_LOG2E_F32, SW_RHNE); \
  int64 _n2 = v_convert_f32_to_i32_b(_x2 * TPC_LOG2E_F32, SW_RHNE); \
  int64 _n3 = v_convert_f32_to_i32_b(_x3 * TPC_LOG2E_F32, SW_RHNE); \
  float64 _nf0 = v_convert_i32_to_f32_b(_n0, SW_RHNE), _nf1 = v_convert_i32_to_f32_b(_n1, SW_RHNE); \
  float64 _nf2 = v_convert_i32_to_f32_b(_n2, SW_RHNE), _nf3 = v_convert_i32_to_f32_b(_n3, SW_RHNE); \
  float64 _r0 = v_f32_mac_b(_nf0, -TPC_LN2_HI_F32, _x0, 0); \
  float64 _r1 = v_f32_mac_b(_nf1, -TPC_LN2_HI_F32, _x1, 0); \
  float64 _r2 = v_f32_mac_b(_nf2, -TPC_LN2_HI_F32, _x2, 0); \
  float64 _r3 = v_f32_mac_b(_nf3, -TPC_LN2_HI_F32, _x3, 0); \
  _r0 = v_f32_mac_b(_nf0, -TPC_LN2_LO_F32, _r0, 0); \
  _r1 = v_f32_mac_b(_nf1, -TPC_LN2_LO_F32, _r1, 0); \
  _r2 = v_f32_mac_b(_nf2, -TPC_LN2_LO_F32, _r2, 0); \
  _r3 = v_f32_mac_b(_nf3, -TPC_LN2_LO_F32, _r3, 0); \
  _n0 = v_i32_shl_b(_n0, 23); _n1 = v_i32_shl_b(_n1, 23); \
  _n2 = v_i32_shl_b(_n2, 23); _n3 = v_i32_shl_b(_n3, 23); \
  float64 _s0 = _r0 * _r0, _s1 = _r1 * _r1, _s2 = _r2 * _r2, _s3 = _r3 * _r3; \
  float64 _f0 = _s0 * _s0, _f1 = _s1 * _s1, _f2 = _s2 * _s2, _f3 = _s3 * _s3; \
  float64 _a0 = v_f32_mac_b(_s0, 1.3875052100e-03f, _r0 * 8.3728292957e-03f + 4.1667692363e-02f, 0); \
  float64 _a1 = v_f32_mac_b(_s1, 1.3875052100e-03f, _r1 * 8.3728292957e-03f + 4.1667692363e-02f, 0); \
  float64 _a2 = v_f32_mac_b(_s2, 1.3875052100e-03f, _r2 * 8.3728292957e-03f + 4.1667692363e-02f, 0); \
  float64 _a3 = v_f32_mac_b(_s3, 1.3875052100e-03f, _r3 * 8.3728292957e-03f + 4.1667692363e-02f, 0); \
  float64 _b0 = v_f32_mac_b(_s0, _r0 * 1.6666479409e-01f + 4.9999994040e-01f, _r0 + 1.0f, 0); \
  float64 _b1 = v_f32_mac_b(_s1, _r1 * 1.6666479409e-01f + 4.9999994040e-01f, _r1 + 1.0f, 0); \
  float64 _b2 = v_f32_mac_b(_s2, _r2 * 1.6666479409e-01f + 4.9999994040e-01f, _r2 + 1.0f, 0); \
  float64 _b3 = v_f32_mac_b(_s3, _r3 * 1.6666479409e-01f + 4.9999994040e-01f, _r3 + 1.0f, 0); \
  _b0 = v_f32_mac_b(_f0, _a0, _b0, 0); _b1 = v_f32_mac_b(_f1, _a1, _b1, 0); \
  _b2 = v_f32_mac_b(_f2, _a2, _b2, 0); _b3 = v_f32_mac_b(_f3, _a3, _b3, 0); \
  (out0) = (float64)v_i32_add_b((int64)_b0, _n0); \
  (out1) = (float64)v_i32_add_b((int64)_b1, _n1); \
  (out2) = (float64)v_i32_add_b((int64)_b2, _n2); \
  (out3) = (float64)v_i32_add_b((int64)_b3, _n3); \
} while (0)

// Base-2 non-positive fast path (x <= 0, e.g. (score - row_max) * (scale * log2(e))):
// Degree-5 Estrin minimax for 2^f on [-0.5, 0.5] with exact P(0)=1.0f (max_rel=1.04e-7,
// <= 1.5 FP32 ULP, 0 ULP in BF16) eliminates Cody-Waite ln(2) reduction and interleaves
// 4 vectors to saturate Gaudi2's 4-cycle VPU pipeline with 0 SFU LUTs and 0 VLM spills.
#define TPC_EXP2_NEG_F32_QUAD(x0, x1, x2, x3, out0, out1, out2, out3) do { \
  float64 _t0 = v_f32_max_b((x0), -126.0f), _t1 = v_f32_max_b((x1), -126.0f); \
  float64 _t2 = v_f32_max_b((x2), -126.0f), _t3 = v_f32_max_b((x3), -126.0f); \
  int64 _n0 = v_convert_f32_to_i32_b(_t0, SW_RHNE), _n1 = v_convert_f32_to_i32_b(_t1, SW_RHNE); \
  int64 _n2 = v_convert_f32_to_i32_b(_t2, SW_RHNE), _n3 = v_convert_f32_to_i32_b(_t3, SW_RHNE); \
  float64 _f0 = _t0 - v_convert_i32_to_f32_b(_n0, SW_RHNE); \
  float64 _f1 = _t1 - v_convert_i32_to_f32_b(_n1, SW_RHNE); \
  float64 _f2 = _t2 - v_convert_i32_to_f32_b(_n2, SW_RHNE); \
  float64 _f3 = _t3 - v_convert_i32_to_f32_b(_n3, SW_RHNE); \
  _n0 = v_i32_shl_b(_n0, 23); _n1 = v_i32_shl_b(_n1, 23); \
  _n2 = v_i32_shl_b(_n2, 23); _n3 = v_i32_shl_b(_n3, 23); \
  float64 _s0 = _f0 * _f0, _s1 = _f1 * _f1, _s2 = _f2 * _f2, _s3 = _f3 * _f3; \
  float64 _a0 = v_f32_mac_b(_f0, 1.321867248e-03f, 9.671697938e-03f, 0); \
  float64 _a1 = v_f32_mac_b(_f1, 1.321867248e-03f, 9.671697938e-03f, 0); \
  float64 _a2 = v_f32_mac_b(_f2, 1.321867248e-03f, 9.671697938e-03f, 0); \
  float64 _a3 = v_f32_mac_b(_f3, 1.321867248e-03f, 9.671697938e-03f, 0); \
  float64 _b0 = v_f32_mac_b(_f0, 5.550892952e-02f, 2.402223800e-01f, 0); \
  float64 _b1 = v_f32_mac_b(_f1, 5.550892952e-02f, 2.402223800e-01f, 0); \
  float64 _b2 = v_f32_mac_b(_f2, 5.550892952e-02f, 2.402223800e-01f, 0); \
  float64 _b3 = v_f32_mac_b(_f3, 5.550892952e-02f, 2.402223800e-01f, 0); \
  float64 _p0 = v_f32_mac_b(_f0, 6.931468559e-01f, 1.0f, 0); \
  float64 _p1 = v_f32_mac_b(_f1, 6.931468559e-01f, 1.0f, 0); \
  float64 _p2 = v_f32_mac_b(_f2, 6.931468559e-01f, 1.0f, 0); \
  float64 _p3 = v_f32_mac_b(_f3, 6.931468559e-01f, 1.0f, 0); \
  _b0 = v_f32_mac_b(_s0, _a0, _b0, 0); _b1 = v_f32_mac_b(_s1, _a1, _b1, 0); \
  _b2 = v_f32_mac_b(_s2, _a2, _b2, 0); _b3 = v_f32_mac_b(_s3, _a3, _b3, 0); \
  _p0 = v_f32_mac_b(_s0, _b0, _p0, 0); _p1 = v_f32_mac_b(_s1, _b1, _p1, 0); \
  _p2 = v_f32_mac_b(_s2, _b2, _p2, 0); _p3 = v_f32_mac_b(_s3, _b3, _p3, 0); \
  (out0) = (float64)v_i32_add_b((int64)_p0, _n0); \
  (out1) = (float64)v_i32_add_b((int64)_p1, _n1); \
  (out2) = (float64)v_i32_add_b((int64)_p2, _n2); \
  (out3) = (float64)v_i32_add_b((int64)_p3, _n3); \
} while (0)

#define TPC_EXP2_NEG_F32_PAIR(x0, x1, out0, out1) do { \
  float64 _t0 = v_f32_max_b((x0), -126.0f), _t1 = v_f32_max_b((x1), -126.0f); \
  int64 _n0 = v_convert_f32_to_i32_b(_t0, SW_RHNE), _n1 = v_convert_f32_to_i32_b(_t1, SW_RHNE); \
  float64 _f0 = _t0 - v_convert_i32_to_f32_b(_n0, SW_RHNE); \
  float64 _f1 = _t1 - v_convert_i32_to_f32_b(_n1, SW_RHNE); \
  _n0 = v_i32_shl_b(_n0, 23); _n1 = v_i32_shl_b(_n1, 23); \
  float64 _s0 = _f0 * _f0, _s1 = _f1 * _f1; \
  float64 _a0 = v_f32_mac_b(_f0, 1.321867248e-03f, 9.671697938e-03f, 0); \
  float64 _a1 = v_f32_mac_b(_f1, 1.321867248e-03f, 9.671697938e-03f, 0); \
  float64 _b0 = v_f32_mac_b(_f0, 5.550892952e-02f, 2.402223800e-01f, 0); \
  float64 _b1 = v_f32_mac_b(_f1, 5.550892952e-02f, 2.402223800e-01f, 0); \
  float64 _p0 = v_f32_mac_b(_f0, 6.931468559e-01f, 1.0f, 0); \
  float64 _p1 = v_f32_mac_b(_f1, 6.931468559e-01f, 1.0f, 0); \
  _b0 = v_f32_mac_b(_s0, _a0, _b0, 0); _b1 = v_f32_mac_b(_s1, _a1, _b1, 0); \
  _p0 = v_f32_mac_b(_s0, _b0, _p0, 0); _p1 = v_f32_mac_b(_s1, _b1, _p1, 0); \
  (out0) = (float64)v_i32_add_b((int64)_p0, _n0); \
  (out1) = (float64)v_i32_add_b((int64)_p1, _n1); \
} while (0)

#define TPC_EXP_F32_SAFE_PAIR(x0, x1, out0, out1) do { \
  (out0) = tpc_exp_f32_safe(x0); \
  (out1) = tpc_exp_f32_safe(x1); \
} while (0)

// Pure-VPU IEEE-754 magic initial guess + 3-step Newton-Raphson reciprocal
// (<= 1 ULP across normal positive FP32, exact 1.0f at x=1.0f, 0 SFU LUTs so
// full 64 KiB VLM stays unlocked per P-TPC-03). Returns 0.0f when x <= 0.0f.
static inline float64 tpc_rcp_nonneg_f32(float64 x) {
  float64 safe = v_f32_sel_grt_f32_b(x, 0.0f, x, 1.0f);
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)safe);
  y = v_f32_mac_b(y, 1.0f - safe * y, y, 0);
  y = v_f32_mac_b(y, 1.0f - safe * y, y, 0);
  y = v_f32_mac_b(y, 1.0f - safe * y, y, 0);
  return v_f32_sel_grt_f32_b(x, 0.0f, y, 0.0f);
}

// Pure-VPU full-range 0-LUT IEEE-754 FP32 reciprocal (<= 1 ULP across all finite
// subnormals & normals, exact powers of 2, exact +/-0 -> +/-Inf, +/-Inf -> +/-0,
// NaN -> NaN, 2^-127 -> 2^127, 2^127 -> 2^-127 subnormal).
// Splits exponent/mantissa in integer registers so Gaudi2 VPU DAZ/FTZ never flushes
// subnormal inputs or outputs, and Newton-Raphson always runs on normalized [1.0, 2.0).
static inline float64 tpc_rcp_f32_safe(float64 x) {
  uint64 xbits = (uint64)x;
  uint64 sign = xbits & 0x80000000u;
  uint64 xabs = xbits & 0x7fffffffu;

  // Subnormals (0 < xabs < 0x00800000): convert raw 23-bit mantissa to exact
  // normal FP32 = |x| * 2^149 (biased exp sb in [127..149], true e = sb - 276).
  // Normals (xabs >= 0x00800000): eb = xabs >> 23, true e = eb - 127.
  int64 is_sub = (int64)v_u32_sel_less_u32_b(xabs, 0x00800000u, 1u, 0u);
  uint64 sub_safe = v_u32_sel_eq_u32_b(xabs, 0u, 1u, xabs);
  uint64 sub_f_bits = (uint64)v_convert_i32_to_f32_b((int64)sub_safe, SW_RHNE);

  uint64 norm_bits = v_u32_sel_less_u32_b(xabs, 0x00800000u, sub_f_bits, xabs);
  int64 norm_eb = (int64)(norm_bits >> 23);
  int64 true_e = v_i32_sel_eq_i32_b(is_sub, 1, norm_eb - 276, norm_eb - 127);

  // Normalized mantissa m in [1.0, 2.0) -> Newton-Raphson rcp(m) in (0.5, 1.0].
  float64 m = (float64)((norm_bits & 0x007fffffu) | 0x3f800000u);
  float64 rm = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)m);
  rm = v_f32_mac_b(rm, 1.0f - m * rm, rm, 0);
  rm = v_f32_mac_b(rm, 1.0f - m * rm, rm, 0);
  rm = v_f32_mac_b(rm, 1.0f - m * rm, rm, 0);

  uint64 rm_bits = (uint64)rm;
  int64 rm_eb = (int64)(rm_bits >> 23);   // 126 or 127
  uint64 rm_mant = rm_bits & 0x007fffffu;
  int64 out_eb = rm_eb - true_e;

  // Assemble normal (1..254), overflow (>=255 -> +Inf), or subnormal (0 -> >>1, -1 -> >>2).
  uint64 sig = rm_mant | 0x00800000u;
  int64 sub_sh1 = (int64)((sig + ((sig >> 1) & 1u)) >> 1);
  int64 sub_sh2 = (int64)((sig + 1u + ((sig >> 2) & 1u)) >> 2);
  int64 sub_out = v_i32_sel_eq_i32_b(out_eb, 0, sub_sh1, sub_sh2);
  sub_out = v_i32_sel_less_i32_b(out_eb, -1, 0, sub_out);

  int64 normal_out = (int64)(((uint64)out_eb << 23) | rm_mant);
  int64 mag_i = v_i32_sel_less_i32_b(out_eb, 1, sub_out, normal_out);
  mag_i = v_i32_sel_geq_i32_b(out_eb, 255, (int64)0x7f800000u, mag_i);
  uint64 mag_out = (uint64)mag_i;

  // Exact IEEE special cases by raw bit pattern: +/-0 -> +/-Inf, +/-Inf -> +/-0, NaN -> NaN.
  mag_out = v_u32_sel_eq_u32_b(xabs, 0u, 0x7f800000u, mag_out);
  mag_out = v_u32_sel_eq_u32_b(xabs, 0x7f800000u, 0u, mag_out);
  float64 res = (float64)(sign | mag_out);
  return v_f32_sel_grt_u32_b(xabs, 0x7f800000u, x, res);
}

// Pure-VPU single-rounding IEEE FP32 -> E4M3 (Gaudi2 IEEE-143 bias 7, max_val <= 240.0,
// subnormal step 2^-9, ties-to-even). Because every E4M3 value is an exact subset of BF16,
// downstream f32 -> bf16 -> fp8_143 has zero double-rounding error.
// Canonicalizes +/-0.0f (and underflow-to-zero) to +0.0f (0x00) and propagates NaN -> NaN (0x7F).
static inline float64 tpc_round_f32_to_e4m3(float64 z, float max_val) {
  uint64 zbits = (uint64)z;
  uint64 sign = zbits & 0x80000000u;
  uint64 xabs = zbits & 0x7fffffffu;
  float64 mag = v_f32_min_b((float64)xabs, max_val);
  uint64 bits = (uint64)mag;
  float64 normal = (float64)((bits + 0x7ffffu + ((bits >> 20) & 1u)) & 0xfff00000u);
  float64 sub = v_f32_sub_b(v_f32_add_b(mag, 16384.0f), 16384.0f);
  float64 val = v_f32_sel_less_f32_b(mag, 0.015625f, sub, normal);
  float64 signed_val = (float64)(sign | (uint64)val);
  float64 res = v_f32_sel_eq_f32_b(val, 0.0f, 0.0f, signed_val);
  return v_f32_sel_grt_u32_b(xabs, 0x7f800000u, z, res);
}

// Bit-exact IEEE FP32 division num / denom via FMA remainder correction (0 SFU LUTs).
static inline float64 tpc_exact_div_const_f32(float64 num, float denom, float inv_denom) {
  float64 q = num * inv_denom;
  float64 rem = v_f32_mac_b(-q, denom, num, 0);
  return v_f32_mac_b(rem, inv_denom, q, 0);
}

// Bit-exact IEEE FP32 x / scale followed by single-rounding IEEE-143 E4M3 (0 double-rounding).
static inline float64 tpc_exact_div_round_e4m3(float64 x, float64 scale, float64 inv_scale,
                                               float max_val) {
  float64 q = x * inv_scale;
  float64 rem = v_f32_mac_b(-q, scale, x, 0);
  float64 z = v_f32_mac_b(rem, inv_scale, q, 0);
  return tpc_round_f32_to_e4m3(z, max_val);
}

// Compute dynamic per-row IEEE-143 FP8 (max 240.0) {scale, inv_scale} in VRF (0 LUTs).
// scale is 0.0f or strictly normal FP32 in [1e-36f, FLT_MAX/240 = 1.42e36f], so 3-step NR
// tpc_rcp_nonneg_f32 + 1 FMA refinement gives <= 0.5 ULP across the full FP32 domain (0 -> 0).
static inline float128 tpc_fp8_row_scale_240(float64 row_max) {
  const float64 raw_sc = tpc_exact_div_const_f32(row_max, 240.0f, 1.0f / 240.0f);
  const float64 scale = v_f32_sel_grt_f32_b(
      row_max, 0.0f, v_f32_max_b(raw_sc, 1.0e-36f), 0.0f);
  float64 r = tpc_rcp_nonneg_f32(scale);
  const float64 inv_scale = v_f32_mac_b(v_f32_mac_b(-scale, r, 1.0f, 0), r, r, 0);
  return (float128){scale, inv_scale};
}

// 4-way VPU-interleaved bit-exact x / scale + single-rounding IEEE-143 E4M3 (hides 4-cycle VPU
// dependency latency across all 4 vectors while keeping 0 double-rounding and 0 LUTs).
#define TPC_EXACT_DIV_ROUND_E4M3_QUAD(x0, x1, x2, x3, sc, isc, max_v, o0, o1, o2, o3)           \
  do {                                                                                           \
    float64 _q0 = (x0) * (isc), _q1 = (x1) * (isc), _q2 = (x2) * (isc), _q3 = (x3) * (isc);      \
    float64 _r0 = v_f32_mac_b(-_q0, (sc), (x0), 0);                                              \
    float64 _r1 = v_f32_mac_b(-_q1, (sc), (x1), 0);                                              \
    float64 _r2 = v_f32_mac_b(-_q2, (sc), (x2), 0);                                              \
    float64 _r3 = v_f32_mac_b(-_q3, (sc), (x3), 0);                                              \
    float64 _z0 = v_f32_mac_b(_r0, (isc), _q0, 0);                                               \
    float64 _z1 = v_f32_mac_b(_r1, (isc), _q1, 0);                                               \
    float64 _z2 = v_f32_mac_b(_r2, (isc), _q2, 0);                                               \
    float64 _z3 = v_f32_mac_b(_r3, (isc), _q3, 0);                                               \
    uint64 _b0 = (uint64)_z0, _b1 = (uint64)_z1, _b2 = (uint64)_z2, _b3 = (uint64)_z3;           \
    uint64 _s0 = _b0 & 0x80000000u, _s1 = _b1 & 0x80000000u;                                     \
    uint64 _s2 = _b2 & 0x80000000u, _s3 = _b3 & 0x80000000u;                                     \
    uint64 _a0 = _b0 & 0x7fffffffu, _a1 = _b1 & 0x7fffffffu;                                     \
    uint64 _a2 = _b2 & 0x7fffffffu, _a3 = _b3 & 0x7fffffffu;                                     \
    float64 _m0 = v_f32_min_b((float64)_a0, (max_v));                                            \
    float64 _m1 = v_f32_min_b((float64)_a1, (max_v));                                            \
    float64 _m2 = v_f32_min_b((float64)_a2, (max_v));                                            \
    float64 _m3 = v_f32_min_b((float64)_a3, (max_v));                                            \
    uint64 _u0 = (uint64)_m0, _u1 = (uint64)_m1, _u2 = (uint64)_m2, _u3 = (uint64)_m3;           \
    float64 _n0 = (float64)((_u0 + 0x7ffffu + ((_u0 >> 20) & 1u)) & 0xfff00000u);                \
    float64 _n1 = (float64)((_u1 + 0x7ffffu + ((_u1 >> 20) & 1u)) & 0xfff00000u);                \
    float64 _n2 = (float64)((_u2 + 0x7ffffu + ((_u2 >> 20) & 1u)) & 0xfff00000u);                \
    float64 _n3 = (float64)((_u3 + 0x7ffffu + ((_u3 >> 20) & 1u)) & 0xfff00000u);                \
    float64 _d0 = v_f32_sub_b(v_f32_add_b(_m0, 16384.0f), 16384.0f);                             \
    float64 _d1 = v_f32_sub_b(v_f32_add_b(_m1, 16384.0f), 16384.0f);                             \
    float64 _d2 = v_f32_sub_b(v_f32_add_b(_m2, 16384.0f), 16384.0f);                             \
    float64 _d3 = v_f32_sub_b(v_f32_add_b(_m3, 16384.0f), 16384.0f);                             \
    float64 _v0 = v_f32_sel_less_f32_b(_m0, 0.015625f, _d0, _n0);                                \
    float64 _v1 = v_f32_sel_less_f32_b(_m1, 0.015625f, _d1, _n1);                                \
    float64 _v2 = v_f32_sel_less_f32_b(_m2, 0.015625f, _d2, _n2);                                \
    float64 _v3 = v_f32_sel_less_f32_b(_m3, 0.015625f, _d3, _n3);                                \
    float64 _e0 = v_f32_sel_eq_f32_b(_v0, 0.0f, 0.0f, (float64)(_s0 | (uint64)_v0));             \
    float64 _e1 = v_f32_sel_eq_f32_b(_v1, 0.0f, 0.0f, (float64)(_s1 | (uint64)_v1));             \
    float64 _e2 = v_f32_sel_eq_f32_b(_v2, 0.0f, 0.0f, (float64)(_s2 | (uint64)_v2));             \
    float64 _e3 = v_f32_sel_eq_f32_b(_v3, 0.0f, 0.0f, (float64)(_s3 | (uint64)_v3));             \
    (o0) = v_f32_sel_grt_u32_b(_a0, 0x7f800000u, _z0, _e0);                                      \
    (o1) = v_f32_sel_grt_u32_b(_a1, 0x7f800000u, _z1, _e1);                                      \
    (o2) = v_f32_sel_grt_u32_b(_a2, 0x7f800000u, _z2, _e2);                                      \
    (o3) = v_f32_sel_grt_u32_b(_a3, 0x7f800000u, _z3, _e3);                                      \
  } while (0)

// Single-source single-rounding pack: 4 linear float64 vectors (256 FP32) -> minifloat256 (FP8_143).
static inline minifloat256 tpc_pack_f32x4_to_f8_256(float64 y0, float64 y1,
                                                    float64 y2, float64 y3,
                                                    float64 scale, float64 inv_scale) {
  float64 e0, e1, e2, e3;
  TPC_EXACT_DIV_ROUND_E4M3_QUAD(y0, y1, y2, y3, scale, inv_scale, 240.0f, e0, e1, e2, e3);
  const bfloat128 q0 = convert_float128_to_bfloat128((float128){e0, e1}, SW_LINEAR | SW_RHNE);
  const bfloat128 q1 = convert_float128_to_bfloat128((float128){e2, e3}, SW_LINEAR | SW_RHNE);
  return convert_bfloat256_to_minifloat256(
      (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
}

// Single-source single-rounding pack: 2 linear bfloat128 vectors (256 BF16) -> minifloat256 (FP8_143).
// Uses v_convert_bf16_to_f32_all_b + convert_float128_to_bfloat128(..., SW_RHNE) (exact inverses).
static inline minifloat256 tpc_pack_bf16x2_to_f8_256(bfloat128 b0, bfloat128 b1,
                                                     float64 scale, float64 inv_scale) {
  const float128 f0 = v_convert_bf16_to_f32_all_b(b0);
  const float128 f1 = v_convert_bf16_to_f32_all_b(b1);
  float64 e0, e1, e2, e3;
  TPC_EXACT_DIV_ROUND_E4M3_QUAD(f0.v1, f0.v2, f1.v1, f1.v2, scale, inv_scale, 240.0f,
                                e0, e1, e2, e3);
  const bfloat128 q0 = convert_float128_to_bfloat128((float128){e0, e1}, SW_RHNE);
  const bfloat128 q1 = convert_float128_to_bfloat128((float128){e2, e3}, SW_RHNE);
  return convert_bfloat256_to_minifloat256(
      (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
}

// Split FP32 col_scale = +/-m * 2^e into two strictly-normal factors {p1, p2} in VRF such that
// p1 = 2^e1 (e1 in [-63..+63]) and p2 = +/-m * 2^(e - e1) (exact mantissa, biased exp in
// [64..191]). For eb == 0 (0/subnormal) or eb == 255 (Inf/NaN): p1 = 1.0f, p2 = col_scale.
static inline float128 tpc_split_col_scale_f32(float64 col_scale) {
  const uint64 bits = (uint64)col_scale;
  const uint64 eb = (bits >> 23) & 0xffu;
  const uint64 p1_raw = ((eb + 127u) >> 1) << 23;
  const uint64 p1_bits = v_u32_sel_geq_u32_b(eb - 1u, 254u, 0x3f800000u, p1_raw);
  return (float128){(float64)p1_bits, (float64)((bits - p1_bits) + 0x3f800000u)};
}

// Overflow-immune, DAZ-immune, & 0*Inf-immune 3-factor FP32 product: d * row_scale * col_scale.
static inline float64 tpc_split_scale_mul_f32(float64 d, float64 row_scale, float64 col_scale) {
  const float128 p = tpc_split_col_scale_f32(col_scale);
  return ((d * p.v2) * row_scale) * p.v1;
}

// Overflow-immune, DAZ-immune, & 0*Inf-immune 3-factor FP32 FMA: acc + d * row_scale * col_scale.
static inline float64 tpc_split_scale_mac_f32(float64 d, float64 row_scale,
                                              float64 col_scale, float64 acc) {
  const float128 p = tpc_split_col_scale_f32(col_scale);
  return v_f32_mac_b((d * p.v2) * row_scale, p.v1, acc, 0);
}

// Pure-VPU sigmoid(x) (0 LUTs, handles +/-Inf without overflow/cancellation,
// propagates NaN).
static inline float64 tpc_sigmoid_f32_safe(float64 x) {
  uint64 xabs = (uint64)x & 0x7fffffffu;
  float64 ax = (float64)xabs;
  float64 e = tpc_exp_f32_safe(-ax);
  float64 inv = tpc_rcp_nonneg_f32(1.0f + e);
  float64 res = v_f32_sel_geq_f32_b(x, 0.0f, inv, e * inv);
  return v_f32_sel_grt_u32_b(xabs, 0x7f800000u, x, res);
}

// Pure-VPU tanh(x) (0 LUTs): for |x| < 0.625f uses odd Remez minimax
// x + x * x^2 * P(x^2) (< 1 ULP, exact 0 -> 0, exact odd symmetry); for
// |x| >= 0.625f uses 1 - 2 * exp(-2|x|) / (1 + exp(-2|x|)), restoring sign
// and propagating NaN.
static inline float64 tpc_tanh_f32_safe(float64 x) {
  uint64 xbits = (uint64)x;
  uint64 sign = xbits & 0x80000000u;
  uint64 xabs = xbits & 0x7fffffffu;
  float64 ax = (float64)xabs;

  float64 u = ax * ax;
  float64 p = 2.298947191e-03f;
  p = v_f32_mac_b(p, u, -8.350013755e-03f, 0);
  p = v_f32_mac_b(p, u, 2.177099697e-02f, 0);
  p = v_f32_mac_b(p, u, -5.395955220e-02f, 0);
  p = v_f32_mac_b(p, u, 1.333330572e-01f, 0);
  p = v_f32_mac_b(p, u, -3.333333433e-01f, 0);
  float64 t_small = v_f32_mac_b(ax * u, p, ax, 0);

  float64 e = tpc_exp_f32_safe(-2.0f * ax);
  float64 t_large = 1.0f - 2.0f * e * tpc_rcp_nonneg_f32(1.0f + e);

  float64 mag = v_f32_sel_less_f32_b(ax, 0.625f, t_small, t_large);
  float64 res = (float64)(sign | (uint64)mag);
  return v_f32_sel_grt_u32_b(xabs, 0x7f800000u, x, res);
}

// Pure-VPU tanh-approximate GELU (0 LUTs): computes x * sigmoid(2 * inner)
// to avoid 1 + tanh(-|u|) catastrophic cancellation on negative inputs.
static inline float64 tpc_gelu_tanh_f32_safe(float64 x) {
  uint64 xabs = (uint64)x & 0x7fffffffu;
  float64 inner2 = v_f32_mac_b(0.044715f * x, x * x, x, 0) * 1.595769167f;
  float64 g = x * tpc_sigmoid_f32_safe(inner2);
  g = v_f32_sel_leq_f32_b(x, -15.0f, 0.0f, g);
  return v_f32_sel_grt_u32_b(xabs, 0x7f800000u, x, g);
}

// Pure-VPU degree-7 Cody-Waite exp(hi + lo) for hi + lo <= 0 (used by gelu_erf
// tail so Veltkamp-split -x^2/2 avoids mantissa cancellation).
static inline float64 tpc_exp7_neg_hi_lo_f32(float64 hi, float64 lo) {
  float64 x = hi + lo;
  float64 xc = v_f32_max_b(x, -87.33654475f);
  int64 ni = v_convert_f32_to_i32_b(xc * TPC_LOG2E_F32, SW_RHNE);
  float64 nf = v_convert_i32_to_f32_b(ni, SW_RHNE);
  float64 r = v_f32_mac_b(nf, -TPC_LN2_HI_F32, hi, 0) + lo;
  r = v_f32_mac_b(nf, -TPC_LN2_LO_F32, r, 0);
  float64 m = 1.992423640e-04f;
  m = v_f32_mac_b(m, r, 1.394858002e-03f, 0);
  m = v_f32_mac_b(m, r, 8.333248086e-03f, 0);
  m = v_f32_mac_b(m, r, 4.166621715e-02f, 0);
  m = v_f32_mac_b(m, r, 1.666666716e-01f, 0);
  m = v_f32_mac_b(m, r, 5.000000000e-01f, 0);
  m = v_f32_mac_b(m, r, 1.000000000e+00f, 0);
  m = v_f32_mac_b(m, r, 1.000000000e+00f, 0);
  float64 res = (float64)v_i32_add_b((int64)m, v_i32_shl_b(ni, 23));
  return v_f32_sel_less_f32_b(x, -87.33654475f, 0.0f, res);
}

// Pure-VPU exact GELU (0.5 * x * (1 + erf(x / sqrt(2))), 0 LUTs, <= ~2 ULP).
// Separates [0, 1.25), (-1.25, 0), and Veltkamp-split erfcx tail |x| >= 1.25
// to avoid catastrophic cancellation near -1.0 and preserve +/-Inf and NaN.
static inline float64 tpc_gelu_erf_f32_safe(float64 x) {
  uint64 xabs = (uint64)x & 0x7fffffffu;
  float64 ax = (float64)xabs;

  // [0, 1.25): x * (0.5 + 0.5 * z * P_erf(z^2)), z = x / sqrt(2)
  float64 z = x * 0.7071067811865475f;
  float64 z2 = z * z;
  float64 pe = 8.642171451e-05f;
  pe = v_f32_mac_b(pe, z2, -8.204489131e-04f, 0);
  pe = v_f32_mac_b(pe, z2, 5.206267349e-03f, 0);
  pe = v_f32_mac_b(pe, z2, -2.686143108e-02f, 0);
  pe = v_f32_mac_b(pe, z2, 1.128373072e-01f, 0);
  pe = v_f32_mac_b(pe, z2, -3.761263490e-01f, 0);
  pe = v_f32_mac_b(pe, z2, 1.128379226e+00f, 0);
  float64 g_pos_small = x * v_f32_mac_b(0.5f * z, pe, 0.5f, 0);

  // (-1.25, 0): x * 0.5 * erfc(|x| / sqrt(2)) evaluated directly around w = |x| - 0.625
  float64 w = ax - 0.625f;
  float64 pn = 2.182397475e-05f;
  pn = v_f32_mac_b(pn, w, -3.146455565e-04f, 0);
  pn = v_f32_mac_b(pn, w, -2.099265112e-05f, 0);
  pn = v_f32_mac_b(pn, w, 3.194629448e-03f, 0);
  pn = v_f32_mac_b(pn, w, -2.212235006e-03f, 0);
  pn = v_f32_mac_b(pn, w, -2.229810134e-02f, 0);
  pn = v_f32_mac_b(pn, w, 3.332887590e-02f, 0);
  pn = v_f32_mac_b(pn, w, 1.025502458e-01f, 0);
  pn = v_f32_mac_b(pn, w, -3.281609714e-01f, 0);
  pn = v_f32_mac_b(pn, w, 2.659855187e-01f, 0);
  float64 g_neg_small = x * pn;

  float64 g_small = v_f32_sel_geq_f32_b(x, 0.0f, g_pos_small, g_neg_small);

  // |x| >= 1.25: exp(-|x|^2/2) * (0.5 * |x| * erfcx(|x|/sqrt(2)))
  float64 ax_c = v_f32_min_b(ax, 13.5f);
  float64 t = tpc_rcp_nonneg_f32(ax_c + 2.0f);
  float64 q = 2.211819916e+02f;
  q = v_f32_mac_b(q, t, -2.786744385e+02f, 0);
  q = v_f32_mac_b(q, t, 9.837424469e+01f, 0);
  q = v_f32_mac_b(q, t, 9.145334244e+00f, 0);
  q = v_f32_mac_b(q, t, -4.267615795e+00f, 0);
  q = v_f32_mac_b(q, t, -3.426405668e+00f, 0);
  q = v_f32_mac_b(q, t, -1.606377959e+00f, 0);
  q = v_f32_mac_b(q, t, -3.986293077e-01f, 0);
  q = v_f32_mac_b(q, t, -3.422186410e-06f, 0);
  q = v_f32_mac_b(q, t, 3.989422917e-01f, 0);
  float64 xh = (float64)((uint64)ax_c & 0xfffff000u);
  float64 xl = ax_c - xh;
  float64 hi = -0.5f * (xh * xh);
  float64 lo = -0.5f * (xl * (ax_c + xh));
  float64 e = tpc_exp7_neg_hi_lo_f32(hi, lo);
  float64 corr = v_f32_sel_geq_f32_b(ax, 13.25f, 0.0f, e * q);
  float64 g_tail = v_f32_sel_geq_f32_b(x, 0.0f, x - corr, -corr);

  float64 res = v_f32_sel_less_f32_b(ax, 1.25f, g_small, g_tail);
  res = v_f32_sel_leq_f32_b(x, -13.25f, 0.0f, res);
  return v_f32_sel_grt_u32_b(xabs, 0x7f800000u, x, res);
}

// Pure-VPU rsqrt(x) (0 LUTs, avoids Gaudi2 SFU v_rsqrt_f32 16 KiB VLM cap).
static inline float64 tpc_rsqrt_f32_safe(float64 x) {
  uint64 xbits = (uint64)x;
  uint64 xabs = xbits & 0x7fffffffu;
  float64 safe = v_f32_sel_grt_f32_b(x, 0.0f, v_f32_sel_eq_u32_b(xbits, 0x7f800000u, 1.0f, x), 1.0f);
  float64 y = (float64)v_i32_sub_b((int64)0x5f3759df, v_i32_shr_b((int64)safe, 1));
  float64 hx = 0.5f * safe;
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  y = v_f32_sel_eq_f32_b(x, 0.0f, (float64)(uint64)0x7f800000u, y);
  y = v_f32_sel_eq_u32_b(xbits, 0x7f800000u, 0.0f, y);
  y = v_f32_sel_less_f32_b(x, 0.0f, (float64)(uint64)0x7fc00000u, y);
  return v_f32_sel_grt_u32_b(xabs, 0x7f800000u, x, y);
}

// Pure-VPU sqrt(x) (0 LUTs, avoids Gaudi2 SFU v_sqrt_f32 16 KiB VLM cap).
static inline float64 tpc_sqrt_f32_safe(float64 x) {
  uint64 xbits = (uint64)x;
  uint64 xabs = xbits & 0x7fffffffu;
  float64 s = x * tpc_rsqrt_f32_safe(x);
  s = v_f32_sel_eq_f32_b(x, 0.0f, x, s);
  s = v_f32_sel_eq_u32_b(xbits, 0x7f800000u, x, s);
  s = v_f32_sel_less_f32_b(x, 0.0f, (float64)(uint64)0x7fc00000u, s);
  return v_f32_sel_grt_u32_b(xabs, 0x7f800000u, x, s);
}

// Pure-VPU log(1 + u) for u in [0, 1] using 2*atanh(u / (2 + u)) odd series (0 LUTs).
static inline float64 tpc_log1p_unit_f32_safe(float64 u) {
  float64 s = u * tpc_rcp_nonneg_f32(2.0f + u);
  float64 s2 = s * s;
  float64 poly = (1.0f / 11.0f);
  poly = v_f32_mac_b(poly, s2, 1.0f / 9.0f, 0);
  poly = v_f32_mac_b(poly, s2, 1.0f / 7.0f, 0);
  poly = v_f32_mac_b(poly, s2, 1.0f / 5.0f, 0);
  poly = v_f32_mac_b(poly, s2, 1.0f / 3.0f, 0);
  poly = v_f32_mac_b(poly, s2, 1.0f, 0);
  return 2.0f * s * poly;
}

// Pure-VPU IEEE-754 natural logarithm (0 LUTs, DAZ-immune subnormal handling, +/-0/<0/+/-inf/NaN).
static inline float64 tpc_log_f32_safe(float64 x) {
  uint64 xbits = (uint64)x;
  uint64 xabs = xbits & 0x7fffffffu;
  int64 is_sub = v_i32_sel_less_u32_b(xabs, 0x00800000u, (int64)1, (int64)0);
  uint64 sub_safe = v_u32_sel_eq_u32_b(xabs, 0u, 1u, xabs);
  float64 sub_f = v_convert_i32_to_f32_b((int64)sub_safe, SW_RHNE);
  float64 safe = v_f32_sel_grt_f32_b(x, 0.0f, x, 1.0f);
  float64 safe_norm = v_f32_sel_eq_i32_b(is_sub, (int64)1, sub_f, safe);
  int64 adj = v_i32_add_b((int64)safe_norm, (int64)0x004afb0d);
  int64 e_i = v_i32_sub_b((int64)v_u32_shr_b((uint64)adj, 23), (int64)127);
  float64 m = (float64)v_i32_sub_b((int64)safe_norm, v_i32_shl_b(e_i, 23));
  int64 e_true = v_i32_sel_eq_i32_b(is_sub, (int64)1, v_i32_sub_b(e_i, (int64)149), e_i);
  float64 s = (m - 1.0f) * tpc_rcp_nonneg_f32(m + 1.0f);
  float64 s2 = s * s;
  float64 p = (1.0f / 9.0f);
  p = v_f32_mac_b(p, s2, 1.0f / 7.0f, 0);
  p = v_f32_mac_b(p, s2, 1.0f / 5.0f, 0);
  p = v_f32_mac_b(p, s2, 1.0f / 3.0f, 0);
  p = v_f32_mac_b(p, s2, 1.0f, 0);
  float64 ln_m = (2.0f * s) * p;
  float64 ef = v_convert_i32_to_f32_b(e_true, SW_RHNE);
  float64 res = v_f32_mac_b(ef, TPC_LN2_HI_F32, v_f32_mac_b(ef, TPC_LN2_LO_F32, ln_m, 0), 0);
  res = v_f32_sel_eq_u32_b(xabs, 0u, (float64)(uint64)0xff800000u, res);
  res = v_f32_sel_less_f32_b(x, 0.0f, (float64)(uint64)0x7fc00000u, res);
  res = v_f32_sel_eq_u32_b(xbits, 0x7f800000u, x, res);
  return v_f32_sel_grt_u32_b(xabs, 0x7f800000u, x, res);
}

// Pure-VPU numerically stable softplus(x, beta, threshold) (0 LUTs).
static inline float64 tpc_softplus_f32_safe(float64 x, float beta, float threshold) {
  float64 z = x * beta;
  float64 az = v_f32_abs_b(z);
  float64 e = tpc_exp_f32_safe(-az);
  float64 log1p_e = tpc_log1p_unit_f32_safe(e);
  float64 pos_z = v_f32_max_b(z, 0.0f);
  float64 sp_small = (pos_z + log1p_e) * (1.0f / beta);
  return v_f32_sel_grt_f32_b(z, threshold, x, sp_small);
}

// Pure-VPU 0-LUT sin/cos with exact 4-part Cody-Waite pi/2 reduction (matches gaudi2_vliw_math.cpp).
static inline float64 tpc_sincos_f32_safe(float64 x, int is_cos) {
  uint64 xbits = (uint64)x;
  uint64 xabs = xbits & 0x7fffffffu;
  float64 xc = v_f32_sel_less_u32_b(xabs, 0x7f800000u, x, 0.0f);
  int64 k = v_convert_f32_to_i32_b(xc * 0.63661977236758134308f, SW_RHNE);
  float64 kf = v_convert_i32_to_f32_b(k, SW_RHNE);
  float64 r = v_f32_mac_b(kf, -1.5625f, xc, 0);
  r = v_f32_mac_b(kf, -8.30078125e-03f, r, 0);
  r = v_f32_mac_b(kf, 4.41074371337890625e-06f, r, 0);
  r = v_f32_mac_b(kf, 4.3711388286737928865e-08f, r, 0);
  float64 r2 = r * r;
  float64 sp = v_f32_mac_b(r2, -1.9515295891e-4f, 8.3321608736e-3f, 0);
  sp = v_f32_mac_b(sp, r2, -1.6666654611e-1f, 0);
  float64 sin_r = v_f32_mac_b(r * r2, sp, r, 0);
  float64 cp = v_f32_mac_b(r2, 2.4433157118e-5f, -1.3887316255e-3f, 0);
  cp = v_f32_mac_b(cp, r2, 4.1666645683e-2f, 0);
  cp = v_f32_mac_b(cp, r2, -0.5f, 0);
  float64 cos_r = v_f32_mac_b(cp, r2, 1.0f, 0);
  int64 k_eff = is_cos ? v_i32_add_b(k, (int64)1) : k;
  int64 q0 = (int64)((uint64)k_eff & 1u);
  uint64 sign = v_u32_shl_b((uint64)k_eff & 2u, 30);
  float64 mag = v_f32_sel_eq_i32_b(q0, (int64)0, sin_r, cos_r);
  float64 out = (float64)((uint64)mag ^ sign);
  if (!is_cos) {
    out = v_f32_sel_eq_u32_b(xabs, 0u, x, out);
  }
  out = v_f32_sel_eq_u32_b(xabs, 0x7f800000u, (float64)(uint64)0x7fc00000u, out);
  return v_f32_sel_grt_u32_b(xabs, 0x7f800000u, x, out);
}

static inline float64 tpc_sin_f32_safe(float64 x) { return tpc_sincos_f32_safe(x, 0); }
static inline float64 tpc_cos_f32_safe(float64 x) { return tpc_sincos_f32_safe(x, 1); }

// Pure-SPU scalar Cody-Waite + 6-degree Estrin exp_f32 (0 LUTs, 0 VRF usage).
static inline float tpc_scalar_exp_f32_safe(float x) {
  if (x != x) return x;
  float xc = s_f32_max(s_f32_min(x, 88.37626266f), -103.97207708f);
  int ni = s_convert_f32_to_i32(xc * 1.4426950408889634f, SW_RHNE);
  float nf = s_convert_i32_to_f32(ni, SW_RHNE);
  float r = xc - nf * 0.693145751953125f - nf * 1.428606765330187e-6f;
  float r2 = r * r, r4 = r2 * r2;
  float p = (1.0f + r) + r2 * (0.5f + 0.1666666716337204f * r) +
            r4 * (0.0416666679084301f + (0.008333333767950535f + 0.0013888889225199819f * r) * r);
  union {
    float f;
    int i;
  } u;
  u.f = p;
  u.i += (ni << 23);
  return (x < -103.27893f) ? 0.0f : u.f;
}

#endif
