// SPDX-License-Identifier: Apache-2.0
// Row-parallel rotary position embedding for Q and K tensors:
// - 2D index space {rows, 1} with mapped Q/K/positions/Q_out/K_out (24-core parallel).
// - Hoists position clamp and cos/sin cache loads ONCE per row across all Q+K heads.
// - Register-only 256B-aligned fast paths for head_dim == 128 with
//   rotary_dim in {128, 96, 64} (is_neox == 1) and {128, 64} (is_neox == 0),
//   and head_dim == 256 with rotary_dim in {64, 128} (is_neox == 1).

#define ROTARY_APPLY_PAIR_AND_STORE(IN_TNSR, OUT_TNSR, COL_BASE, ROW, POS, HEAD_DIM, ROTARY_DIM, IS_NEOX) \
  do { \
    const int _half = (ROTARY_DIM) >> 1; \
    if ((IS_NEOX) != 0) { \
      for (int _d = 0; _d < _half; _d += 64) { \
        const int _cnt = s_i32_min(64, _half - _d); \
        const char _ccnt = (char)(_cnt - 1); \
        int5 _p0 = {(COL_BASE) + _d, (ROW), 0, 0, 0}; \
        int5 _p1 = {(COL_BASE) + _half + _d, (ROW), 0, 0, 0}; \
        int5 _pc = {_d, (POS), 0, 0, 0}; \
        int5 _ps = {_half + _d, (POS), 0, 0, 0}; \
        float64 _x0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_partial_b(_p0, (IN_TNSR), _ccnt, 0), SW_LINEAR).v1; \
        float64 _x1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_partial_b(_p1, (IN_TNSR), _ccnt, 0), SW_LINEAR).v1; \
        float64 _c  = convert_bfloat128_to_float128(v_bf16_ld_tnsr_partial_b(_pc, cache, _ccnt, 0), SW_LINEAR).v1; \
        float64 _s  = convert_bfloat128_to_float128(v_bf16_ld_tnsr_partial_b(_ps, cache, _ccnt, 0), SW_LINEAR).v1; \
        float128 _y0 = {_x0 * _c - _x1 * _s, 0.0f}; \
        float128 _y1 = {_x1 * _c + _x0 * _s, 0.0f}; \
        v_bf16_st_tnsr_partial(_p0, (OUT_TNSR), convert_float128_to_bfloat128(_y0, SW_LINEAR | SW_RHNE), _ccnt, 0); \
        v_bf16_st_tnsr_partial(_p1, (OUT_TNSR), convert_float128_to_bfloat128(_y1, SW_LINEAR | SW_RHNE), _ccnt, 0); \
      } \
    } else { \
      for (int _d = 0; _d < _half; _d += 64) { \
        const int _cnt = s_i32_min(64, _half - _d); \
        const char _ccnt = (char)(_cnt - 1); \
        const char _ccnt2 = (char)((_cnt << 1) - 1); \
        int5 _px = {(COL_BASE) + (_d << 1), (ROW), 0, 0, 0}; \
        int5 _pc = {_d, (POS), 0, 0, 0}; \
        int5 _ps = {_half + _d, (POS), 0, 0, 0}; \
        float128 _x = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_partial_b(_px, (IN_TNSR), _ccnt2, 0)); \
        float64 _c = convert_bfloat128_to_float128(v_bf16_ld_tnsr_partial_b(_pc, cache, _ccnt, 0), SW_LINEAR).v1; \
        float64 _s = convert_bfloat128_to_float128(v_bf16_ld_tnsr_partial_b(_ps, cache, _ccnt, 0), SW_LINEAR).v1; \
        float128 _y = {_x.v1 * _c - _x.v2 * _s, _x.v2 * _c + _x.v1 * _s}; \
        v_bf16_st_tnsr_partial(_px, (OUT_TNSR), convert_float128_to_bfloat128(_y, SW_RHNE), _ccnt2, 0); \
      } \
    } \
    for (int _d = (ROTARY_DIM); _d < (HEAD_DIM); _d += 128) { \
      const char _ccnt = (char)(s_i32_min(128, (HEAD_DIM) - _d) - 1); \
      int5 _pt = {(COL_BASE) + _d, (ROW), 0, 0, 0}; \
      v_bf16_st_tnsr_partial(_pt, (OUT_TNSR), v_bf16_ld_tnsr_partial_b(_pt, (IN_TNSR), _ccnt, 0), _ccnt, 0); \
    } \
  } while (0)

static inline bfloat128 rot_neox_rd96(float128 f, float64 C0, float64 S0, float64 C1, float64 S1) {
  // Partner perm for half=48 (3 dual-groups): [0..47] <-> [48..95], [96..127] passthrough.
  float64 p1 = v_f32_mov_dual_group_all_b(f.v1, 0xffffffff, 3, 0, 0, 0, MkWrA(3, 0, 0, 3), f.v1);
  p1 = v_f32_mov_dual_group_all_b(f.v2, 0xffffffff, 0, 0, 1, 0, MkWrA(0, 3, 3, 0), p1);
  float64 p2 = v_f32_mov_dual_group_all_b(f.v1, 0xffffffff, 1, 2, 0, 0, MkWrA(3, 3, 0, 0), f.v1);
  float64 y0 = f.v1 * C0 + p1 * S0;
  float64 y1 = f.v2 * C1 + p2 * S1;
  // Preserve exact passthrough bits [96..127] in DG2, DG3.
  y1 = v_f32_mov_dual_group_all_b(f.v2, 0xffffffff, 0, 0, 2, 3, MkWrA(0, 0, 3, 3), y1);
  return convert_float128_to_bfloat128((float128){y0, y1}, SW_LINEAR | SW_RHNE);
}

static inline void apply_neox_hd128_rd96(tensor src, tensor dst, int width, int row,
                                         float64 C0, float64 S0, float64 C1, float64 S1) {
  int col = 0;
  for (; col + 512 <= width; col += 512) {
    int5 p0 = {col, row, 0, 0, 0};
    int5 p1 = {col + 128, row, 0, 0, 0};
    int5 p2 = {col + 256, row, 0, 0, 0};
    int5 p3 = {col + 384, row, 0, 0, 0};
    float128 f0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(p0, src), SW_LINEAR);
    float128 f1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(p1, src), SW_LINEAR);
    float128 f2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(p2, src), SW_LINEAR);
    float128 f3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(p3, src), SW_LINEAR);
    bfloat128 o0 = rot_neox_rd96(f0, C0, S0, C1, S1);
    bfloat128 o1 = rot_neox_rd96(f1, C0, S0, C1, S1);
    bfloat128 o2 = rot_neox_rd96(f2, C0, S0, C1, S1);
    bfloat128 o3 = rot_neox_rd96(f3, C0, S0, C1, S1);
    v_bf16_st_tnsr(p0, dst, o0);
    v_bf16_st_tnsr(p1, dst, o1);
    v_bf16_st_tnsr(p2, dst, o2);
    v_bf16_st_tnsr(p3, dst, o3);
  }
  for (; col < width; col += 128) {
    int5 p = {col, row, 0, 0, 0};
    float128 f = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(p, src), SW_LINEAR);
    v_bf16_st_tnsr(p, dst, rot_neox_rd96(f, C0, S0, C1, S1));
  }
}

static inline bfloat128 rot_neox_rd128(float128 f, float64 c, float64 s) {
  float64 y0 = f.v1 * c - f.v2 * s;
  float64 y1 = f.v2 * c + f.v1 * s;
  return convert_float128_to_bfloat128((float128){y0, y1}, SW_LINEAR | SW_RHNE);
}

static inline void apply_neox_hd128_rd128(tensor src, tensor dst, int width, int row,
                                          float64 c, float64 s) {
  int col = 0;
  for (; col + 512 <= width; col += 512) {
    int5 p0 = {col, row, 0, 0, 0};
    int5 p1 = {col + 128, row, 0, 0, 0};
    int5 p2 = {col + 256, row, 0, 0, 0};
    int5 p3 = {col + 384, row, 0, 0, 0};
    float128 f0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(p0, src), SW_LINEAR);
    float128 f1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(p1, src), SW_LINEAR);
    float128 f2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(p2, src), SW_LINEAR);
    float128 f3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(p3, src), SW_LINEAR);
    bfloat128 o0 = rot_neox_rd128(f0, c, s);
    bfloat128 o1 = rot_neox_rd128(f1, c, s);
    bfloat128 o2 = rot_neox_rd128(f2, c, s);
    bfloat128 o3 = rot_neox_rd128(f3, c, s);
    v_bf16_st_tnsr(p0, dst, o0);
    v_bf16_st_tnsr(p1, dst, o1);
    v_bf16_st_tnsr(p2, dst, o2);
    v_bf16_st_tnsr(p3, dst, o3);
  }
  for (; col < width; col += 128) {
    int5 p = {col, row, 0, 0, 0};
    float128 f = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(p, src), SW_LINEAR);
    v_bf16_st_tnsr(p, dst, rot_neox_rd128(f, c, s));
  }
}

static inline bfloat128 rot_neox_rd64(float128 f, float64 C0, float64 S0) {
  float64 p1 = v_f32_mov_dual_group_all_b(f.v1, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), f.v1);
  float64 y0 = f.v1 * C0 + p1 * S0;
  return convert_float128_to_bfloat128((float128){y0, f.v2}, SW_LINEAR | SW_RHNE);
}

static inline void apply_neox_hd256_rd64(tensor src, tensor dst, int width, int row,
                                         float64 C0, float64 S0) {
  for (int col = 0; col < width; col += 256) {
    int5 p0 = {col, row, 0, 0, 0};
    int5 p1 = {col + 128, row, 0, 0, 0};
    float128 f0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(p0, src), SW_LINEAR);
    bfloat128 passthru = v_bf16_ld_tnsr_b(p1, src);
    v_bf16_st_tnsr(p0, dst, rot_neox_rd64(f0, C0, S0));
    v_bf16_st_tnsr(p1, dst, passthru);
  }
}

static inline void apply_neox_hd256_rd128(tensor src, tensor dst, int width, int row,
                                          float64 c, float64 s) {
  for (int col = 0; col < width; col += 256) {
    int5 p0 = {col, row, 0, 0, 0};
    int5 p1 = {col + 128, row, 0, 0, 0};
    float128 f0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(p0, src), SW_LINEAR);
    bfloat128 passthru = v_bf16_ld_tnsr_b(p1, src);
    v_bf16_st_tnsr(p0, dst, rot_neox_rd128(f0, c, s));
    v_bf16_st_tnsr(p1, dst, passthru);
  }
}

static inline void apply_neox_hd128_rd64(tensor src, tensor dst, int width, int row,
                                         float64 C0, float64 S0) {
  int col = 0;
  for (; col + 512 <= width; col += 512) {
    int5 p0 = {col, row, 0, 0, 0};
    int5 p1 = {col + 128, row, 0, 0, 0};
    int5 p2 = {col + 256, row, 0, 0, 0};
    int5 p3 = {col + 384, row, 0, 0, 0};
    float128 f0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(p0, src), SW_LINEAR);
    float128 f1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(p1, src), SW_LINEAR);
    float128 f2 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(p2, src), SW_LINEAR);
    float128 f3 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(p3, src), SW_LINEAR);
    bfloat128 o0 = rot_neox_rd64(f0, C0, S0);
    bfloat128 o1 = rot_neox_rd64(f1, C0, S0);
    bfloat128 o2 = rot_neox_rd64(f2, C0, S0);
    bfloat128 o3 = rot_neox_rd64(f3, C0, S0);
    v_bf16_st_tnsr(p0, dst, o0);
    v_bf16_st_tnsr(p1, dst, o1);
    v_bf16_st_tnsr(p2, dst, o2);
    v_bf16_st_tnsr(p3, dst, o3);
  }
  for (; col < width; col += 128) {
    int5 p = {col, row, 0, 0, 0};
    float128 f = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(p, src), SW_LINEAR);
    v_bf16_st_tnsr(p, dst, rot_neox_rd64(f, C0, S0));
  }
}

static inline bfloat128 rot_inter_rd128(float128 f, float64 c, float64 s) {
  float128 y = {f.v1 * c - f.v2 * s, f.v2 * c + f.v1 * s};
  return convert_float128_to_bfloat128(y, SW_RHNE);
}

static inline void apply_inter_hd128_rd128(tensor src, tensor dst, int width, int row,
                                           float64 c, float64 s) {
  int col = 0;
  for (; col + 512 <= width; col += 512) {
    int5 p0 = {col, row, 0, 0, 0};
    int5 p1 = {col + 128, row, 0, 0, 0};
    int5 p2 = {col + 256, row, 0, 0, 0};
    int5 p3 = {col + 384, row, 0, 0, 0};
    float128 f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(p0, src));
    float128 f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(p1, src));
    float128 f2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(p2, src));
    float128 f3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(p3, src));
    bfloat128 o0 = rot_inter_rd128(f0, c, s);
    bfloat128 o1 = rot_inter_rd128(f1, c, s);
    bfloat128 o2 = rot_inter_rd128(f2, c, s);
    bfloat128 o3 = rot_inter_rd128(f3, c, s);
    v_bf16_st_tnsr(p0, dst, o0);
    v_bf16_st_tnsr(p1, dst, o1);
    v_bf16_st_tnsr(p2, dst, o2);
    v_bf16_st_tnsr(p3, dst, o3);
  }
  for (; col < width; col += 128) {
    int5 p = {col, row, 0, 0, 0};
    float128 f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(p, src));
    v_bf16_st_tnsr(p, dst, rot_inter_rd128(f, c, s));
  }
}

static inline bfloat128 rot_inter_rd64(float128 f, float64 c, float64 s) {
  float64 y0 = f.v1 * c - f.v2 * s;
  float64 y1 = f.v2 * c + f.v1 * s;
  // Preserve exact passthrough bits [64..127] (DG2, DG3 of even/odd vectors).
  y0 = v_f32_mov_dual_group_all_b(f.v1, 0xffffffff, 0, 0, 2, 3, MkWrA(0, 0, 3, 3), y0);
  y1 = v_f32_mov_dual_group_all_b(f.v2, 0xffffffff, 0, 0, 2, 3, MkWrA(0, 0, 3, 3), y1);
  return convert_float128_to_bfloat128((float128){y0, y1}, SW_RHNE);
}

static inline void apply_inter_hd128_rd64(tensor src, tensor dst, int width, int row,
                                          float64 c, float64 s) {
  int col = 0;
  for (; col + 512 <= width; col += 512) {
    int5 p0 = {col, row, 0, 0, 0};
    int5 p1 = {col + 128, row, 0, 0, 0};
    int5 p2 = {col + 256, row, 0, 0, 0};
    int5 p3 = {col + 384, row, 0, 0, 0};
    float128 f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(p0, src));
    float128 f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(p1, src));
    float128 f2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(p2, src));
    float128 f3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(p3, src));
    bfloat128 o0 = rot_inter_rd64(f0, c, s);
    bfloat128 o1 = rot_inter_rd64(f1, c, s);
    bfloat128 o2 = rot_inter_rd64(f2, c, s);
    bfloat128 o3 = rot_inter_rd64(f3, c, s);
    v_bf16_st_tnsr(p0, dst, o0);
    v_bf16_st_tnsr(p1, dst, o1);
    v_bf16_st_tnsr(p2, dst, o2);
    v_bf16_st_tnsr(p3, dst, o3);
  }
  for (; col < width; col += 128) {
    int5 p = {col, row, 0, 0, 0};
    float128 f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(p, src));
    v_bf16_st_tnsr(p, dst, rot_inter_rd64(f, c, s));
  }
}

void main(tensor query, tensor key, tensor positions, tensor cache,
          tensor query_out, tensor key_out,
          int head_dim, int rotary_dim, int is_neox) {
  const int q_width = get_dim_size(query, 0);
  const int rows = get_dim_size(query, 1);
  const int k_width = get_dim_size(key, 0);
  const int cache_rows = get_dim_size(cache, 1);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int r_begin = begin[0];
  const int r_end = s_i32_min(rows, end[0]);

  if (head_dim == 128 && is_neox == 1 && rotary_dim == 96) {
    for (int row = r_begin; row < r_end; ++row) {
      const int raw_pos = s_i32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, positions));
      const int pos = s_i32_max(0, s_i32_min(raw_pos, cache_rows - 1));
      // cache[0..95, pos] = [cos[0..47], sin[0..47]] -> cs.v1=[c0,c1,c2,s0], cs.v2=[s1,s2,0,0].
      float128 cs = convert_bfloat128_to_float128(
          v_bf16_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, cache, 95, 0), SW_LINEAR);
      float64 C0 = v_f32_mov_dual_group_all_b(cs.v1, 0xffffffff, 0, 1, 2, 0, MkWrA(3, 3, 3, 3), 0);
      float64 C1 = v_f32_mov_dual_group_all_b(cs.v1, 0xffffffff, 1, 2, 0, 0, MkWrA(3, 3, 0, 0), (float64)1.0f);
      float64 s_neg = v_f32_mov_dual_group_all_b(-cs.v1, 0xffffffff, 3, 0, 0, 0, MkWrA(3, 0, 0, 0), 0);
      s_neg = v_f32_mov_dual_group_all_b(-cs.v2, 0xffffffff, 0, 0, 1, 0, MkWrA(0, 3, 3, 0), s_neg);
      float64 S0 = v_f32_mov_dual_group_all_b(cs.v1, 0xffffffff, 0, 0, 0, 3, MkWrA(0, 0, 0, 3), s_neg);
      float64 S1 = v_f32_mov_dual_group_all_b(cs.v2, 0xffffffff, 0, 1, 0, 0, MkWrA(3, 3, 0, 0), (float64)0.0f);
      apply_neox_hd128_rd96(query, query_out, q_width, row, C0, S0, C1, S1);
      apply_neox_hd128_rd96(key, key_out, k_width, row, C0, S0, C1, S1);
    }
    return;
  }

  if (head_dim == 128 && is_neox == 1 && rotary_dim == 128) {
    for (int row = r_begin; row < r_end; ++row) {
      const int raw_pos = s_i32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, positions));
      const int pos = s_i32_max(0, s_i32_min(raw_pos, cache_rows - 1));
      float128 cs = convert_bfloat128_to_float128(
          v_bf16_ld_tnsr_b((int5){0, pos, 0, 0, 0}, cache), SW_LINEAR);
      apply_neox_hd128_rd128(query, query_out, q_width, row, cs.v1, cs.v2);
      apply_neox_hd128_rd128(key, key_out, k_width, row, cs.v1, cs.v2);
    }
    return;
  }

  if (head_dim == 128 && is_neox == 1 && rotary_dim == 64) {
    for (int row = r_begin; row < r_end; ++row) {
      const int raw_pos = s_i32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, positions));
      const int pos = s_i32_max(0, s_i32_min(raw_pos, cache_rows - 1));
      float64 cs = convert_bfloat128_to_float128(
          v_bf16_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, cache, 63, 0), SW_LINEAR).v1;
      float64 C0 = v_f32_mov_dual_group_all_b(cs, 0xffffffff, 0, 1, 0, 1, MkWrA(3, 3, 3, 3), 0);
      float64 S0 = v_f32_mov_dual_group_all_b(-cs, 0xffffffff, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), 0);
      S0 = v_f32_mov_dual_group_all_b(cs, 0xffffffff, 0, 0, 2, 3, MkWrA(0, 0, 3, 3), S0);
      apply_neox_hd128_rd64(query, query_out, q_width, row, C0, S0);
      apply_neox_hd128_rd64(key, key_out, k_width, row, C0, S0);
    }
    return;
  }

  if (head_dim == 128 && is_neox == 0 && rotary_dim == 128) {
    for (int row = r_begin; row < r_end; ++row) {
      const int raw_pos = s_i32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, positions));
      const int pos = s_i32_max(0, s_i32_min(raw_pos, cache_rows - 1));
      float128 cs = convert_bfloat128_to_float128(
          v_bf16_ld_tnsr_b((int5){0, pos, 0, 0, 0}, cache), SW_LINEAR);
      apply_inter_hd128_rd128(query, query_out, q_width, row, cs.v1, cs.v2);
      apply_inter_hd128_rd128(key, key_out, k_width, row, cs.v1, cs.v2);
    }
    return;
  }

  if (head_dim == 128 && is_neox == 0 && rotary_dim == 64) {
    for (int row = r_begin; row < r_end; ++row) {
      const int raw_pos = s_i32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, positions));
      const int pos = s_i32_max(0, s_i32_min(raw_pos, cache_rows - 1));
      float64 cs = convert_bfloat128_to_float128(
          v_bf16_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, cache, 63, 0), SW_LINEAR).v1;
      float64 c = v_f32_mov_dual_group_all_b(cs, 0xffffffff, 0, 1, 0, 0, MkWrA(3, 3, 0, 0), (float64)1.0f);
      float64 s = v_f32_mov_dual_group_all_b(cs, 0xffffffff, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), (float64)0.0f);
      apply_inter_hd128_rd64(query, query_out, q_width, row, c, s);
      apply_inter_hd128_rd64(key, key_out, k_width, row, c, s);
    }
    return;
  }

  if (head_dim == 256 && is_neox == 1 && rotary_dim == 64) {
    for (int row = r_begin; row < r_end; ++row) {
      const int raw_pos = s_i32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, positions));
      const int pos = s_i32_max(0, s_i32_min(raw_pos, cache_rows - 1));
      float64 cs = convert_bfloat128_to_float128(
          v_bf16_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, cache, 63, 0), SW_LINEAR).v1;
      float64 C0 = v_f32_mov_dual_group_all_b(cs, 0xffffffff, 0, 1, 0, 1, MkWrA(3, 3, 3, 3), 0);
      float64 S0 = v_f32_mov_dual_group_all_b(-cs, 0xffffffff, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), 0);
      S0 = v_f32_mov_dual_group_all_b(cs, 0xffffffff, 0, 0, 2, 3, MkWrA(0, 0, 3, 3), S0);
      apply_neox_hd256_rd64(query, query_out, q_width, row, C0, S0);
      apply_neox_hd256_rd64(key, key_out, k_width, row, C0, S0);
    }
    return;
  }

  if (head_dim == 256 && is_neox == 1 && rotary_dim == 128) {
    for (int row = r_begin; row < r_end; ++row) {
      const int raw_pos = s_i32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, positions));
      const int pos = s_i32_max(0, s_i32_min(raw_pos, cache_rows - 1));
      float128 cs = convert_bfloat128_to_float128(
          v_bf16_ld_tnsr_b((int5){0, pos, 0, 0, 0}, cache), SW_LINEAR);
      apply_neox_hd256_rd128(query, query_out, q_width, row, cs.v1, cs.v2);
      apply_neox_hd256_rd128(key, key_out, k_width, row, cs.v1, cs.v2);
    }
    return;
  }

  // Generic fallback for any other (head_dim, rotary_dim, is_neox).
  for (int row = r_begin; row < r_end; ++row) {
    const int raw_pos = s_i32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, positions));
    const int pos = s_i32_max(0, s_i32_min(raw_pos, cache_rows - 1));
    for (int col = 0; col < q_width; col += head_dim) {
      ROTARY_APPLY_PAIR_AND_STORE(query, query_out, col, row, pos, head_dim, rotary_dim, is_neox);
    }
    for (int col = 0; col < k_width; col += head_dim) {
      ROTARY_APPLY_PAIR_AND_STORE(key, key_out, col, row, pos, head_dim, rotary_dim, is_neox);
    }
  }
}
