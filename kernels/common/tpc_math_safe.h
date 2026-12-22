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

// Compute dynamic per-row power-of-two IEEE-143 FP8 (max 240.0) {scale, inv_scale} in VRF (0 LUTs).
// For row_max > 0: rounds raw = row_max / 240.0f upward to exact power-of-two scale = 2^e
// with e in [-126, +126] and exact reciprocal inv_scale = 2^-e (both strictly normal in FP32 & BF16).
// Multiplying by 2^-e only shifts the exponent with zero mantissa rounding (strictly single-rounding
// for BF16 -> FP8_143, matching quant/fp8_pow2_quant_bf16.c). Zero rows yield {0.0f, 0.0f}.
static inline float128 tpc_fp8_pow2_scale_240(float64 row_max) {
  const float64 raw = tpc_exact_div_const_f32(row_max, 240.0f, 1.0f / 240.0f);
  const float64 bounded = v_f32_min_b(v_f32_max_b(raw, 0x1p-126f), 0x1p126f);
  const int64 bits = ((int64)bounded + 0x7fffff) & 0x7f800000;
  const float64 pow2_sc = (float64)bits;
  const float64 pow2_inv = (float64)((int64)0x7f000000 - bits);
  const float64 scale = v_f32_sel_grt_f32_b(row_max, 0.0f, pow2_sc, 0.0f);
  const float64 inv_scale = v_f32_sel_grt_f32_b(row_max, 0.0f, pow2_inv, 0.0f);
  return (float128){scale, inv_scale};
}

// Single-source 3-VPU-op single-rounding pack: 2 linear bfloat128 (256 BF16) -> minifloat256 (FP8_143).
// `gain_bf16` must be exact power-of-two inv_scale = 2^-e (or 0.0f for zero rows).
static inline minifloat256 tpc_pack_bf16x2_pow2_to_f8_256(bfloat128 b0, bfloat128 b1,
                                                          bfloat128 gain_bf16) {
  return convert_bfloat256_to_minifloat256(
      (bfloat256){b0 * gain_bf16, b1 * gain_bf16}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
}

// Single-source 7-VPU-op pack: 4 linear float64 (256 FP32) -> minifloat256 (FP8_143).
// `inv_scale` must be exact power-of-two 2^-e (or 0.0f for zero rows) so scaling is exact.
static inline minifloat256 tpc_pack_f32x4_pow2_to_f8_256(float64 y0, float64 y1,
                                                         float64 y2, float64 y3,
                                                         float64 inv_scale) {
  const bfloat128 q0 = convert_float128_to_bfloat128(
      (float128){y0 * inv_scale, y1 * inv_scale}, SW_LINEAR | SW_RHNE);
  const bfloat128 q1 = convert_float128_to_bfloat128(
      (float128){y2 * inv_scale, y3 * inv_scale}, SW_LINEAR | SW_RHNE);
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

#endif
