// SPDX-License-Identifier: Apache-2.0
// General 24-Core Packed Small-K Last-Dim Row Reduction (0 SFU LUTs, 256B coalesced):
//   Handles FP32 and BF16 reductions along small power-of-2 last dim K in {2, 4, 8, 16, 32}
//   by loading 64/K rows per 256B vector and writing full 64-FP32 / 128-BF16 output cache lines.
//   op codes: 0 = Max, 1 = Min, 2 = Sum
//   dtype   : 0 = FP32, 1 = BF16 (both input and output share dtype)
//   in  : {rows * K} (flat 1D contiguous)
//   out : {rows}     (flat 1D contiguous)

#define RSK_ALL_DG (SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static inline float64 rsk_swap_g01(float64 v) {
  return v_f32_mov_group_b(v, 0xffffffff, SW_GROUP0_EN | SW_GROUP1_EN | RSK_ALL_DG, 0);
}

static inline float64 rsk_shuf8_all(float64 v, uchar256 mask) {
  const float64 sw = rsk_swap_g01(v);
  const float64 g0 = v_f32_shuffle_b(v, mask, 0, 0);
  const float64 g1 = v_f32_shuffle_b(sw, mask, 0, 0);
  return v_f32_mov_group_b(g1, 0xffffffff, SW_GROUP1_EN | RSK_ALL_DG, g0);
}

static inline float64 rsk_combine(float64 a, float64 b, int op) {
  if (op == 0) return v_f32_max_b(a, b);
  if (op == 1) return v_f32_min_b(a, b);
  return a + b;
}

// Given `r` where every 8-lane group g (0..7) holds scalar s_g replicated across its 8 lanes,
// pack [s0..s7] into DG0.G0 (lanes 0..7) in 8 instructions.
static inline float64 rsk_pack8_to_g0(float64 r, uint64 l8) {
  const float64 d1 = v_f32_mov_dual_group_all_b(r, 0xffffffff, 1, 0, 0, 0, MkWrA(3, 0, 0, 0), 0);
  const float64 d2 = v_f32_mov_dual_group_all_b(r, 0xffffffff, 2, 0, 0, 0, MkWrA(3, 0, 0, 0), 0);
  const float64 d3 = v_f32_mov_dual_group_all_b(r, 0xffffffff, 3, 0, 0, 0, MkWrA(3, 0, 0, 0), 0);
  const float64 e02 = v_f32_sel_less_u32_b(l8, 2u, r, d1);
  const float64 e46 = v_f32_sel_less_u32_b(l8, 6u, d2, d3);
  const float64 ev  = v_f32_sel_less_u32_b(l8, 4u, e02, e46);
  const float64 od  = rsk_swap_g01(ev);
  return v_f32_sel_eq_u32_b(l8 & 1u, 0u, ev, od);
}

// Reduce 8 rows of K=8 from a single 64-float vector `v` into DG0.G0 (lanes 0..7).
static inline float64 rsk_reduce8_vec(float64 v, int op, uint64 l8,
                                      uchar256 mx1, uchar256 mx2, uchar256 mx4) {
  v = rsk_combine(v, rsk_shuf8_all(v, mx1), op);
  v = rsk_combine(v, rsk_shuf8_all(v, mx2), op);
  v = rsk_combine(v, rsk_shuf8_all(v, mx4), op);
  return rsk_pack8_to_g0(v, l8);
}

// Reduce 16 rows of K=4 from `v` into DG0 (lanes 0..15).
static inline float64 rsk_reduce4_vec(float64 v, int op, uint64 l8,
                                      uchar256 mx1, uchar256 mx2, uchar256 mx4) {
  v = rsk_combine(v, rsk_shuf8_all(v, mx1), op);
  v = rsk_combine(v, rsk_shuf8_all(v, mx2), op);
  // In each 8-lane group g: lanes 0..3 hold even row (2g), lanes 4..7 hold odd row (2g+1).
  // Extract even rows into `ve` (replicated across group g) and odd rows into `vo`.
  const float64 v_x4 = rsk_shuf8_all(v, mx4);
  const float64 ve = v_f32_sel_less_u32_b(l8, 4u, v, v_x4);
  const float64 vo = v_f32_sel_less_u32_b(l8, 4u, v_x4, v);
  const float64 pe = rsk_pack8_to_g0(ve, l8); // DG0.G0 = [r0, r2, r4, r6, r8, r10, r12, r14]
  const float64 po = rsk_pack8_to_g0(vo, l8); // DG0.G0 = [r1, r3, r5, r7, r9, r11, r13, r15]
  // Interleave pe & po into DG0 (lanes 0..15 = r0..r15):
  // G0 needs [pe0, po0, pe1, po1, pe2, po2, pe3, po3]; G1 needs [pe4, po4, pe5, po5, pe6, po6, pe7, po7].
  const uchar256 m_lo = (uchar256)((128u + (l8 >> 1u)) * 0x01010101u);
  const uchar256 m_hi = (uchar256)((128u + 4u + (l8 >> 1u)) * 0x01010101u);
  const float64 pe_lo = v_f32_shuffle_b(pe, m_lo, 0, 0);
  const float64 po_lo = v_f32_shuffle_b(po, m_lo, 0, 0);
  const float64 pe_hi = v_f32_shuffle_b(pe, m_hi, 0, 0);
  const float64 po_hi = v_f32_shuffle_b(po, m_hi, 0, 0);
  const float64 g0 = v_f32_sel_eq_u32_b(l8 & 1u, 0u, pe_lo, po_lo);
  const float64 g1 = v_f32_sel_eq_u32_b(l8 & 1u, 0u, pe_hi, po_hi);
  return v_f32_mov_group_b(g1, 0xffffffff, SW_GROUP1_EN | SW_DUAL_GROUP0_EN, g0);
}

static inline float64 rsk_load_f32(tensor in, int idx, int is_bf16) {
  if (is_bf16) {
    const bfloat128 b = v_bf16_ld_tnsr_partial_b((int5){idx, 0, 0, 0, 0}, in, 63, 0);
    return convert_bfloat128_to_float128(b, SW_LINEAR).v1;
  }
  return v_f32_ld_tnsr_b((int5){idx, 0, 0, 0, 0}, in);
}

// Compute 64 reduced FP32 outputs starting at row `r0` for K == 8.
static inline float64 rsk_block64_k8(tensor in, int r0, int op, int is_bf16, uint64 l8,
                                     uchar256 mx1, uchar256 mx2, uchar256 mx4) {
  float64 out64 = 0.0f;
  const int b0 = r0 * 8;
  float64 p0, p1;
  if (!is_bf16) {
    p0 = rsk_reduce8_vec(v_f32_ld_tnsr_b((int5){b0 +   0, 0, 0, 0, 0}, in), op, l8, mx1, mx2, mx4);
    p1 = rsk_reduce8_vec(v_f32_ld_tnsr_b((int5){b0 +  64, 0, 0, 0, 0}, in), op, l8, mx1, mx2, mx4);
    out64 = v_f32_mov_dual_group_all_b(p0, 0xffffffff, 0, 0, 0, 0, MkWrA(1, 0, 0, 0), out64);
    out64 = v_f32_mov_dual_group_all_b(rsk_swap_g01(p1), 0xffffffff, 0, 0, 0, 0, MkWrA(2, 0, 0, 0), out64);

    p0 = rsk_reduce8_vec(v_f32_ld_tnsr_b((int5){b0 + 128, 0, 0, 0, 0}, in), op, l8, mx1, mx2, mx4);
    p1 = rsk_reduce8_vec(v_f32_ld_tnsr_b((int5){b0 + 192, 0, 0, 0, 0}, in), op, l8, mx1, mx2, mx4);
    out64 = v_f32_mov_dual_group_all_b(p0, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 1, 0, 0), out64);
    out64 = v_f32_mov_dual_group_all_b(rsk_swap_g01(p1), 0xffffffff, 0, 0, 0, 0, MkWrA(0, 2, 0, 0), out64);

    p0 = rsk_reduce8_vec(v_f32_ld_tnsr_b((int5){b0 + 256, 0, 0, 0, 0}, in), op, l8, mx1, mx2, mx4);
    p1 = rsk_reduce8_vec(v_f32_ld_tnsr_b((int5){b0 + 320, 0, 0, 0, 0}, in), op, l8, mx1, mx2, mx4);
    out64 = v_f32_mov_dual_group_all_b(p0, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 1, 0), out64);
    out64 = v_f32_mov_dual_group_all_b(rsk_swap_g01(p1), 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 2, 0), out64);

    p0 = rsk_reduce8_vec(v_f32_ld_tnsr_b((int5){b0 + 384, 0, 0, 0, 0}, in), op, l8, mx1, mx2, mx4);
    p1 = rsk_reduce8_vec(v_f32_ld_tnsr_b((int5){b0 + 448, 0, 0, 0, 0}, in), op, l8, mx1, mx2, mx4);
    out64 = v_f32_mov_dual_group_all_b(p0, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 1), out64);
    out64 = v_f32_mov_dual_group_all_b(rsk_swap_g01(p1), 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 2), out64);
  } else {
    const float128 f01 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){b0 +   0, 0, 0, 0, 0}, in), SW_LINEAR);
    p0 = rsk_reduce8_vec(f01.v1, op, l8, mx1, mx2, mx4);
    p1 = rsk_reduce8_vec(f01.v2, op, l8, mx1, mx2, mx4);
    out64 = v_f32_mov_dual_group_all_b(p0, 0xffffffff, 0, 0, 0, 0, MkWrA(1, 0, 0, 0), out64);
    out64 = v_f32_mov_dual_group_all_b(rsk_swap_g01(p1), 0xffffffff, 0, 0, 0, 0, MkWrA(2, 0, 0, 0), out64);

    const float128 f23 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){b0 + 128, 0, 0, 0, 0}, in), SW_LINEAR);
    p0 = rsk_reduce8_vec(f23.v1, op, l8, mx1, mx2, mx4);
    p1 = rsk_reduce8_vec(f23.v2, op, l8, mx1, mx2, mx4);
    out64 = v_f32_mov_dual_group_all_b(p0, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 1, 0, 0), out64);
    out64 = v_f32_mov_dual_group_all_b(rsk_swap_g01(p1), 0xffffffff, 0, 0, 0, 0, MkWrA(0, 2, 0, 0), out64);

    const float128 f45 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){b0 + 256, 0, 0, 0, 0}, in), SW_LINEAR);
    p0 = rsk_reduce8_vec(f45.v1, op, l8, mx1, mx2, mx4);
    p1 = rsk_reduce8_vec(f45.v2, op, l8, mx1, mx2, mx4);
    out64 = v_f32_mov_dual_group_all_b(p0, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 1, 0), out64);
    out64 = v_f32_mov_dual_group_all_b(rsk_swap_g01(p1), 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 2, 0), out64);

    const float128 f67 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){b0 + 384, 0, 0, 0, 0}, in), SW_LINEAR);
    p0 = rsk_reduce8_vec(f67.v1, op, l8, mx1, mx2, mx4);
    p1 = rsk_reduce8_vec(f67.v2, op, l8, mx1, mx2, mx4);
    out64 = v_f32_mov_dual_group_all_b(p0, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 1), out64);
    out64 = v_f32_mov_dual_group_all_b(rsk_swap_g01(p1), 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 2), out64);
  }
  return out64;
}

static inline float64 rsk_block64_k4(tensor in, int r0, int op, int is_bf16, uint64 l8,
                                     uchar256 mx1, uchar256 mx2, uchar256 mx4) {
  float64 out64 = 0.0f;
  const int b0 = r0 * 4;
  if (!is_bf16) {
    const float64 d0 = rsk_reduce4_vec(v_f32_ld_tnsr_b((int5){b0 +   0, 0, 0, 0, 0}, in), op, l8, mx1, mx2, mx4);
    const float64 d1 = rsk_reduce4_vec(v_f32_ld_tnsr_b((int5){b0 +  64, 0, 0, 0, 0}, in), op, l8, mx1, mx2, mx4);
    const float64 d2 = rsk_reduce4_vec(v_f32_ld_tnsr_b((int5){b0 + 128, 0, 0, 0, 0}, in), op, l8, mx1, mx2, mx4);
    const float64 d3 = rsk_reduce4_vec(v_f32_ld_tnsr_b((int5){b0 + 192, 0, 0, 0, 0}, in), op, l8, mx1, mx2, mx4);
    out64 = v_f32_mov_dual_group_all_b(d0, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 0, 0, 0), out64);
    out64 = v_f32_mov_dual_group_all_b(d1, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), out64);
    out64 = v_f32_mov_dual_group_all_b(d2, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), out64);
    out64 = v_f32_mov_dual_group_all_b(d3, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), out64);
  } else {
    const float128 f01 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){b0 +   0, 0, 0, 0, 0}, in), SW_LINEAR);
    const float128 f23 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){b0 + 128, 0, 0, 0, 0}, in), SW_LINEAR);
    const float64 d0 = rsk_reduce4_vec(f01.v1, op, l8, mx1, mx2, mx4);
    const float64 d1 = rsk_reduce4_vec(f01.v2, op, l8, mx1, mx2, mx4);
    const float64 d2 = rsk_reduce4_vec(f23.v1, op, l8, mx1, mx2, mx4);
    const float64 d3 = rsk_reduce4_vec(f23.v2, op, l8, mx1, mx2, mx4);
    out64 = v_f32_mov_dual_group_all_b(d0, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 0, 0, 0), out64);
    out64 = v_f32_mov_dual_group_all_b(d1, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), out64);
    out64 = v_f32_mov_dual_group_all_b(d2, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), out64);
    out64 = v_f32_mov_dual_group_all_b(d3, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), out64);
  }
  return out64;
}

static inline float64 rsk_reduce16_block(tensor in, int r0, int op, int is_bf16, uint64 l8,
                                         uchar256 mx1, uchar256 mx2, uchar256 mx4) {
  // 4 rows per 64-float vector (1 row per Dual-Group) -> 16 vectors = 64 rows.
  float64 out64 = 0.0f;
  // Pack 4 DGs of `v` into lanes [0..3] of DG0.G0, then combine pairs into 8-lane groups.
  const int b0 = r0 * 16;
  for (int pair = 0; pair < 8; ++pair) {
    float64 va = rsk_load_f32(in, b0 + pair * 128 +  0, is_bf16);
    float64 vb = rsk_load_f32(in, b0 + pair * 128 + 64, is_bf16);
    va = rsk_combine(va, rsk_shuf8_all(va, mx1), op);
    va = rsk_combine(va, rsk_shuf8_all(va, mx2), op);
    va = rsk_combine(va, rsk_shuf8_all(va, mx4), op);
    va = rsk_combine(va, rsk_swap_g01(va), op); // Each DG d holds row d in all 16 lanes!
    vb = rsk_combine(vb, rsk_shuf8_all(vb, mx1), op);
    vb = rsk_combine(vb, rsk_shuf8_all(vb, mx2), op);
    vb = rsk_combine(vb, rsk_shuf8_all(vb, mx4), op);
    vb = rsk_combine(vb, rsk_swap_g01(vb), op);
    // Pack 4 values of va -> lanes 0..3 of DG0.G0, 4 values of vb -> lanes 4..7 of DG0.G0.
    const float64 a1 = v_f32_mov_dual_group_all_b(va, 0xffffffff, 1, 0, 0, 0, MkWrA(1, 0, 0, 0), 0);
    const float64 a2 = v_f32_mov_dual_group_all_b(va, 0xffffffff, 2, 0, 0, 0, MkWrA(1, 0, 0, 0), 0);
    const float64 a3 = v_f32_mov_dual_group_all_b(va, 0xffffffff, 3, 0, 0, 0, MkWrA(1, 0, 0, 0), 0);
    const float64 b1 = v_f32_mov_dual_group_all_b(vb, 0xffffffff, 1, 0, 0, 0, MkWrA(1, 0, 0, 0), 0);
    const float64 b2 = v_f32_mov_dual_group_all_b(vb, 0xffffffff, 2, 0, 0, 0, MkWrA(1, 0, 0, 0), 0);
    const float64 b3 = v_f32_mov_dual_group_all_b(vb, 0xffffffff, 3, 0, 0, 0, MkWrA(1, 0, 0, 0), 0);
    const float64 ga = v_f32_sel_less_u32_b(
        l8, 2u, v_f32_sel_eq_u32_b(l8, 0u, va, a1), v_f32_sel_eq_u32_b(l8, 2u, a2, a3));
    const float64 gb = v_f32_sel_less_u32_b(
        l8, 6u, v_f32_sel_eq_u32_b(l8, 4u, vb, b1), v_f32_sel_eq_u32_b(l8, 6u, b2, b3));
    const float64 grp = v_f32_sel_less_u32_b(l8, 4u, ga, gb);
    const float64 grp_sw = rsk_swap_g01(grp);
    if (pair == 0) out64 = v_f32_mov_dual_group_all_b(grp,    0xffffffff, 0, 0, 0, 0, MkWrA(1, 0, 0, 0), out64);
    if (pair == 1) out64 = v_f32_mov_dual_group_all_b(grp_sw, 0xffffffff, 0, 0, 0, 0, MkWrA(2, 0, 0, 0), out64);
    if (pair == 2) out64 = v_f32_mov_dual_group_all_b(grp,    0xffffffff, 0, 0, 0, 0, MkWrA(0, 1, 0, 0), out64);
    if (pair == 3) out64 = v_f32_mov_dual_group_all_b(grp_sw, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 2, 0, 0), out64);
    if (pair == 4) out64 = v_f32_mov_dual_group_all_b(grp,    0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 1, 0), out64);
    if (pair == 5) out64 = v_f32_mov_dual_group_all_b(grp_sw, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 2, 0), out64);
    if (pair == 6) out64 = v_f32_mov_dual_group_all_b(grp,    0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 1), out64);
    if (pair == 7) out64 = v_f32_mov_dual_group_all_b(grp_sw, 0xffffffff, 0, 0, 0, 0, MkWrA(0, 0, 0, 2), out64);
  }
  return out64;
}

static inline float64 rsk_tail_row(tensor in, int r, int K, int op, int is_bf16) {
  const float64 v = is_bf16
      ? convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_partial_b((int5){r * K, 0, 0, 0, 0}, in, (char)(K - 1), 0), SW_LINEAR).v1
      : v_f32_ld_tnsr_partial_b((int5){r * K, 0, 0, 0, 0}, in, (char)(K - 1), 0);
  const uint64 lid = read_lane_id_4b_b();
  const float id_val = (op == 0) ? (-1.0f / 0.0f) : ((op == 1) ? (1.0f / 0.0f) : 0.0f);
  const float64 m = v_f32_sel_less_u32_b(lid, (unsigned)K, v, id_val);
  // Reduce across lanes 0..K-1 (K <= 16) via 4 shuffles within DG0.
  const uint64 l8 = lid & 7u;
  const uchar256 mx1 = (uchar256)((128u + (l8 ^ 1u)) * 0x01010101u);
  const uchar256 mx2 = (uchar256)((128u + (l8 ^ 2u)) * 0x01010101u);
  const uchar256 mx4 = (uchar256)((128u + (l8 ^ 4u)) * 0x01010101u);
  float64 acc = rsk_combine(m, rsk_shuf8_all(m, mx1), op);
  acc = rsk_combine(acc, rsk_shuf8_all(acc, mx2), op);
  acc = rsk_combine(acc, rsk_shuf8_all(acc, mx4), op);
  if (K > 8) acc = rsk_combine(acc, rsk_swap_g01(acc), op);
  return acc;
}

void main(tensor in, tensor out, int rows, int K, int op, int is_bf16) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int r_end = s_i32_min(end[0], rows);
  const uint64 lid = read_lane_id_4b_b();
  const uint64 l8 = lid & 7u;
  const uchar256 mx1 = (uchar256)((128u + (l8 ^ 1u)) * 0x01010101u);
  const uchar256 mx2 = (uchar256)((128u + (l8 ^ 2u)) * 0x01010101u);
  const uchar256 mx4 = (uchar256)((128u + (l8 ^ 4u)) * 0x01010101u);

  int r = beg[0];
  if (!is_bf16) {
    if (K == 8) {
      #pragma clang loop unroll(disable)
      for (; r + 64 <= r_end; r += 64) {
        const float64 o = rsk_block64_k8(in, r, op, 0, l8, mx1, mx2, mx4);
        v_f32_st_tnsr((int5){r, 0, 0, 0, 0}, out, o);
      }
    } else if (K == 4) {
      #pragma clang loop unroll(disable)
      for (; r + 64 <= r_end; r += 64) {
        const float64 o = rsk_block64_k4(in, r, op, 0, l8, mx1, mx2, mx4);
        v_f32_st_tnsr((int5){r, 0, 0, 0, 0}, out, o);
      }
    } else if (K == 16) {
      #pragma clang loop unroll(disable)
      for (; r + 64 <= r_end; r += 64) {
        const float64 o = rsk_reduce16_block(in, r, op, 0, l8, mx1, mx2, mx4);
        v_f32_st_tnsr((int5){r, 0, 0, 0, 0}, out, o);
      }
    }
    for (; r < r_end; ++r) {
      const float64 val = rsk_tail_row(in, r, K, op, 0);
      v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out, val, 0, 0);
    }
  } else {
    if (K == 8) {
      #pragma clang loop unroll(disable)
      for (; r + 128 <= r_end; r += 128) {
        const float64 o0 = rsk_block64_k8(in, r,      op, 1, l8, mx1, mx2, mx4);
        const float64 o1 = rsk_block64_k8(in, r + 64, op, 1, l8, mx1, mx2, mx4);
        v_bf16_st_tnsr((int5){r, 0, 0, 0, 0}, out,
                       convert_float128_to_bfloat128((float128){o0, o1}, SW_LINEAR | SW_RHNE));
      }
    } else if (K == 4) {
      #pragma clang loop unroll(disable)
      for (; r + 128 <= r_end; r += 128) {
        const float64 o0 = rsk_block64_k4(in, r,      op, 1, l8, mx1, mx2, mx4);
        const float64 o1 = rsk_block64_k4(in, r + 64, op, 1, l8, mx1, mx2, mx4);
        v_bf16_st_tnsr((int5){r, 0, 0, 0, 0}, out,
                       convert_float128_to_bfloat128((float128){o0, o1}, SW_LINEAR | SW_RHNE));
      }
    } else if (K == 16) {
      #pragma clang loop unroll(disable)
      for (; r + 128 <= r_end; r += 128) {
        const float64 o0 = rsk_reduce16_block(in, r,      op, 1, l8, mx1, mx2, mx4);
        const float64 o1 = rsk_reduce16_block(in, r + 64, op, 1, l8, mx1, mx2, mx4);
        v_bf16_st_tnsr((int5){r, 0, 0, 0, 0}, out,
                       convert_float128_to_bfloat128((float128){o0, o1}, SW_LINEAR | SW_RHNE));
      }
    }
    for (; r < r_end; ++r) {
      const float64 val = rsk_tail_row(in, r, K, op, 1);
      const bfloat128 ob = convert_float128_to_bfloat128((float128){val, (float64)0.0f}, SW_LINEAR | SW_RHNE);
      v_bf16_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out, ob, 0, 0);
    }
  }
}

#undef RSK_ALL_DG
