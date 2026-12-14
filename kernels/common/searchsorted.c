// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT single-launch binary search (torch.searchsorted) for Gaudi2 TPC.
//   DATA_MODE == 0 : common/searchsorted_f32.o   (FP32, IEEE NaN -> N)
//   DATA_MODE == 1 : common/searchsorted_bf16.o  (BF16, IEEE NaN -> N)
//   DATA_MODE == 2 : common/searchsorted_i32.o   (INT32, exact signed)
//   DATA_MODE == 3 : common/searchsorted_i64.o   (INT64, exact 64-bit signed)
// Tensors:
//   sorted_seq : 2D {N, B} (or {2, N, B} INT32 for DATA_MODE == 3)
//   queries    : 2D {K, B} (or {2, K, B} INT32 for DATA_MODE == 3)
//   out        : 2D {K, B} INT32 (out_i64 == 0) or 3D {2, K, B} INT32 (out_i64 == 1)
// Index space: {ceil(K / chunk_q), B, 1, 1, 1}, where chunk_q = out_i64 ? 32 : 64 (256B line).

#ifndef DATA_MODE
#define DATA_MODE 0
#endif

static inline int i64_go_right(unsigned int vlo, unsigned int vhi,
                               unsigned int qlo, unsigned int qhi,
                               int is_right) {
  const int vs = (int)vhi;
  const int qs = (int)qhi;
  if (vs < qs) return 1;
  if (vs > qs) return 0;
  return (is_right != 0) ? ((vlo <= qlo) ? 1 : 0) : ((vlo < qlo) ? 1 : 0);
}

void main(tensor sorted_seq, tensor queries, tensor out,
          int N, int K, int B, int seq_batched, int is_right, int out_i64) {
  const int chunk_shift = (out_i64 != 0) ? 5 : 6;
  const int chunk_q = 1 << chunk_shift;
  const int num_chunks = (K + chunk_q - 1) >> chunk_shift;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int c_end = s_i32_min(end[0], num_chunks);
  const int b_end = s_i32_min(end[1], B);

  for (int b = beg[1]; b < b_end; ++b) {
    const int sb = (seq_batched != 0) ? b : 0;
    for (int ch = beg[0]; ch < c_end; ++ch) {
      const int k0 = ch << chunk_shift;
      const int k1 = s_i32_min(K, k0 + chunk_q);

      #pragma clang loop unroll(disable)
      for (int k = k0; k < k1; ++k) {
        int lo = 0;
        int hi = N;

#if DATA_MODE == 0
        const float q = s_f32_ld_g(gen_addr((int5){k, b, 0, 0, 0}, queries));
        #pragma clang loop unroll(disable)
        while (lo < hi) {
          const int mid = lo + ((hi - lo) >> 1);
          const float v = s_f32_ld_g(gen_addr((int5){mid, sb, 0, 0, 0}, sorted_seq));
          // Exact IEEE NaN semantics matching PyTorch using explicit ordered intrinsics
          // (avoids tpc-clang lowering `!(v > q)` to ordered `cmp_leq.f32`):
          //   left  : stop (hi=mid) iff v >= q; otherwise (including any NaN) lo=mid+1.
          //   right : stop (hi=mid) iff v >  q; otherwise (including any NaN) lo=mid+1.
          const int stop = (is_right != 0) ? (s_f32_cmp_grt(v, q) ? 1 : 0)
                                           : (s_f32_cmp_geq(v, q) ? 1 : 0);
          if (stop != 0) {
            hi = mid;
          } else {
            lo = mid + 1;
          }
        }
#elif DATA_MODE == 1
        const float q = (float)s_bf16_ld_g(gen_addr((int5){k, b, 0, 0, 0}, queries));
        #pragma clang loop unroll(disable)
        while (lo < hi) {
          const int mid = lo + ((hi - lo) >> 1);
          const float v = (float)s_bf16_ld_g(gen_addr((int5){mid, sb, 0, 0, 0}, sorted_seq));
          const int stop = (is_right != 0) ? (s_f32_cmp_grt(v, q) ? 1 : 0)
                                           : (s_f32_cmp_geq(v, q) ? 1 : 0);
          if (stop != 0) {
            hi = mid;
          } else {
            lo = mid + 1;
          }
        }
#elif DATA_MODE == 2
        const int q = s_i32_ld_g(gen_addr((int5){k, b, 0, 0, 0}, queries));
        #pragma clang loop unroll(disable)
        while (lo < hi) {
          const int mid = lo + ((hi - lo) >> 1);
          const int v = s_i32_ld_g(gen_addr((int5){mid, sb, 0, 0, 0}, sorted_seq));
          const int go_r = (is_right != 0) ? ((v <= q) ? 1 : 0) : ((v < q) ? 1 : 0);
          if (go_r != 0) {
            lo = mid + 1;
          } else {
            hi = mid;
          }
        }
#elif DATA_MODE == 3
        const unsigned int qlo = (unsigned int)s_i32_ld_g(gen_addr((int5){0, k, b, 0, 0}, queries));
        const unsigned int qhi = (unsigned int)s_i32_ld_g(gen_addr((int5){1, k, b, 0, 0}, queries));
        #pragma clang loop unroll(disable)
        while (lo < hi) {
          const int mid = lo + ((hi - lo) >> 1);
          const unsigned int vlo = (unsigned int)s_i32_ld_g(gen_addr((int5){0, mid, sb, 0, 0}, sorted_seq));
          const unsigned int vhi = (unsigned int)s_i32_ld_g(gen_addr((int5){1, mid, sb, 0, 0}, sorted_seq));
          if (i64_go_right(vlo, vhi, qlo, qhi, is_right) != 0) {
            lo = mid + 1;
          } else {
            hi = mid;
          }
        }
#else
#error "DATA_MODE must be 0 (f32), 1 (bf16), 2 (i32), or 3 (i64)"
#endif

        if (out_i64 != 0) {
          s_i32_st_g(gen_addr((int5){0, k, b, 0, 0}, out), lo);
          s_i32_st_g(gen_addr((int5){1, k, b, 0, 0}, out), 0);
        } else {
          s_i32_st_g(gen_addr((int5){k, b, 0, 0, 0}, out), lo);
        }
      }
    }
  }
}
