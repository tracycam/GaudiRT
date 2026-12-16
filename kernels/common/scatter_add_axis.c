// SPDX-License-Identifier: Apache-2.0
// 256B-L1D-Coherent, Deterministic, Zero-Atomic ND Axis Scatter-Add for Gaudi2 TPC:
//   dst[o, indices[o, s, k], k] += src[o, s, k]
//   for o in [0, outer), s in [0, src_dim), k in [0, inner).
//
// Compile-time DATA_MODE:
//   0 : FP32  (elem_bytes=4, cl_shift=6)
//   1 : BF16  (elem_bytes=2, cl_shift=7)
//   2 : INT32 (elem_bytes=4, cl_shift=6)
//   3 : INT64 (elem_bytes=8, cl_shift=5, bound as {2, inner, dim, outer} INT32)
//
// Index space modes:
//   split_outer != 0 : {outer, 1, 1, 1, 1} partitioned in 256B-aligned outer slabs across 24 cores.
//   split_outer == 0 : {cl_cores, 1, 1, 1, 1} physical 256B cacheline-ownership partitioning across
//                      power-of-2 cores (cl_mask = cl_cores - 1), accounting for dst_cl_elem_off
//                      so even non-256B-aligned slices have zero cross-core cacheline sharing
//                      (Pitfall #9). Negative or >= dst_dim indices (including INT64 hi != 0) are
//                      skipped cleanly.

#ifndef DATA_MODE
#define DATA_MODE 0
#endif

static inline int sa_read_idx(tensor indices, int k, int s, int o,
                              int idx_is_i64, int dst_dim) {
  int d_idx = 0;
  if (idx_is_i64 != 0) {
    d_idx = s_i32_ld_g(gen_addr((int5){0, k, s, o, 0}, indices));
    const int hi = s_i32_ld_g(gen_addr((int5){1, k, s, o, 0}, indices));
    if (hi != 0) return -1;
  } else {
    d_idx = s_i32_ld_g(gen_addr((int5){k, s, o, 0, 0}, indices));
  }
  if (d_idx < 0 || d_idx >= dst_dim) return -1;
  return d_idx;
}

static inline void sa_accum_elem(tensor dst, tensor src,
                                 int k, int d_idx, int s, int o) {
#if DATA_MODE == 0
  float __global *pd = (float __global *)gen_addr((int5){k, d_idx, o, 0, 0}, dst);
  const float a = s_f32_ld_g(pd);
  const float b = s_f32_ld_g((float __global *)gen_addr((int5){k, s, o, 0, 0}, src));
  s_f32_st_g(pd, a + b);
#elif DATA_MODE == 1
  bf16 __global *pd = (bf16 __global *)gen_addr((int5){k, d_idx, o, 0, 0}, dst);
  const float a = (float)s_bf16_ld_g(pd);
  const float b = (float)s_bf16_ld_g((bf16 __global *)gen_addr((int5){k, s, o, 0, 0}, src));
  s_bf16_st_g(pd, (bf16)(a + b));
#elif DATA_MODE == 2
  int __global *pd = (int __global *)gen_addr((int5){k, d_idx, o, 0, 0}, dst);
  const int a = s_i32_ld_g(pd);
  const int b = s_i32_ld_g((int __global *)gen_addr((int5){k, s, o, 0, 0}, src));
  s_i32_st_g(pd, a + b);
#elif DATA_MODE == 3
  unsigned int __global *pd0 = (unsigned int __global *)gen_addr((int5){0, k, d_idx, o, 0}, dst);
  unsigned int __global *pd1 = (unsigned int __global *)gen_addr((int5){1, k, d_idx, o, 0}, dst);
  const unsigned int a0 = s_u32_ld_g(pd0);
  const unsigned int a1 = s_u32_ld_g(pd1);
  const unsigned int b0 = s_u32_ld_g((unsigned int __global *)gen_addr((int5){0, k, s, o, 0}, src));
  const unsigned int b1 = s_u32_ld_g((unsigned int __global *)gen_addr((int5){1, k, s, o, 0}, src));
  const unsigned int s0 = a0 + b0;
  const unsigned int carry = (s0 < a0) ? 1u : 0u;
  const unsigned int s1 = a1 + b1 + carry;
  s_u32_st_g(pd0, s0);
  s_u32_st_g(pd1, s1);
#else
#error "DATA_MODE must be 0 (f32), 1 (bf16), 2 (i32), or 3 (i64)"
#endif
}

static inline unsigned int sa_cl_shift(void) {
#if DATA_MODE == 0
  return 6u;
#elif DATA_MODE == 1
  return 7u;
#elif DATA_MODE == 2
  return 6u;
#else
  return 5u;
#endif
}

void main(tensor dst, tensor indices, tensor src, tensor oob_flag,
          int outer, int dst_dim, int src_dim, int inner,
          int idx_is_i64, int split_outer, int cl_mask, int dst_cl_elem_off,
          int check_oob) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  int any_oob = 0;

  if (split_outer != 0) {
    const int o_end = s_i32_min(end[0], outer);
    for (int o = beg[0]; o < o_end; ++o) {
      #pragma clang loop unroll(disable)
      for (int s = 0; s < src_dim; ++s) {
        #pragma clang loop unroll(disable)
        for (int k = 0; k < inner; ++k) {
          const int d_idx = sa_read_idx(indices, k, s, o, idx_is_i64, dst_dim);
          if (d_idx < 0) {
            any_oob = 1;
            continue;
          }
          sa_accum_elem(dst, src, k, d_idx, s, o);
        }
      }
    }
    if (check_oob != 0 && any_oob != 0) {
      const int slot = (int)((unsigned int)beg[0] & 31u);
      s_i32_st_g(gen_addr((int5){0, slot, 0, 0, 0}, oob_flag), 1);
    }
    return;
  }

  const unsigned int shift = sa_cl_shift();
  const unsigned int u_mask = (unsigned int)cl_mask;
  const unsigned int u_off = (unsigned int)dst_cl_elem_off;
  const unsigned int u_ddim = (unsigned int)dst_dim;
  const unsigned int u_inner = (unsigned int)inner;

  for (int wid = beg[0]; wid < end[0]; ++wid) {
    const unsigned int u_wid = (unsigned int)wid;
    if (outer == 1 && inner == 1) {
      #pragma clang loop unroll(disable)
      for (int s = 0; s < src_dim; ++s) {
        const int d_idx = sa_read_idx(indices, 0, s, 0, idx_is_i64, dst_dim);
        if (d_idx < 0) {
          any_oob = 1;
          continue;
        }
        const unsigned int cl = (u_off + (unsigned int)d_idx) >> shift;
        if (u_mask != 0u && ((cl & u_mask) != u_wid)) continue;
        sa_accum_elem(dst, src, 0, d_idx, s, 0);
      }
      continue;
    }
    for (int o = 0; o < outer; ++o) {
      const unsigned int o_base = (unsigned int)o * u_ddim;
      #pragma clang loop unroll(disable)
      for (int s = 0; s < src_dim; ++s) {
        #pragma clang loop unroll(disable)
        for (int k = 0; k < inner; ++k) {
          const int d_idx = sa_read_idx(indices, k, s, o, idx_is_i64, dst_dim);
          if (d_idx < 0) {
            any_oob = 1;
            continue;
          }
          const unsigned int flat_dst = (o_base + (unsigned int)d_idx) * u_inner + (unsigned int)k;
          const unsigned int cl = (u_off + flat_dst) >> shift;
          if (u_mask != 0u && ((cl & u_mask) != u_wid)) continue;
          sa_accum_elem(dst, src, k, d_idx, s, o);
        }
      }
    }
  }
  if (check_oob != 0 && any_oob != 0) {
    const int slot = (int)((unsigned int)beg[0] & 31u);
    s_i32_st_g(gen_addr((int5){0, slot, 0, 0, 0}, oob_flag), 1);
  }
}
