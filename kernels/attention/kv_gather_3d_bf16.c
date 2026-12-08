// SPDX-License-Identifier: Apache-2.0
// Direct 3D head-major KV gather: pool[d, capacity] + indices[kv, batch] -> out[d, kv, batch].
// Eliminates the logical reshape node between 2D gather_fwd_bf16 and 3D batch_gemm so
// Synapse can SRAM-bundle gather -> batch_gemm directly along the batch/kv dimensions.
void main(tensor pool, tensor indices, tensor out) {
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int d = get_dim_size(out, 0);

  if (d == 256) {
    for (int b = begin[1]; b < end[1]; ++b) {
      for (int kb = begin[0]; kb < end[0]; ++kb) {
        const int k_base = kb * 64;
        #pragma clang loop unroll(disable)
        for (int j = 0; j < 64; j += 4) {
          int5 ic = {k_base + j, b, 0, 0, 0};
          int s0 = s_i32_ld_g(gen_addr(ic, indices)); ic[0] = k_base + j + 1;
          int s1 = s_i32_ld_g(gen_addr(ic, indices)); ic[0] = k_base + j + 2;
          int s2 = s_i32_ld_g(gen_addr(ic, indices)); ic[0] = k_base + j + 3;
          int s3 = s_i32_ld_g(gen_addr(ic, indices));

          int5 p0 = {0, s0, 0, 0, 0}, p1 = {128, s0, 0, 0, 0};
          bfloat128 a0 = v_bf16_ld_tnsr_b(p0, pool);
          bfloat128 a1 = v_bf16_ld_tnsr_b(p1, pool);
          p0[1] = s1; p1[1] = s1;
          bfloat128 b0 = v_bf16_ld_tnsr_b(p0, pool);
          bfloat128 b1 = v_bf16_ld_tnsr_b(p1, pool);
          p0[1] = s2; p1[1] = s2;
          bfloat128 c0 = v_bf16_ld_tnsr_b(p0, pool);
          bfloat128 c1 = v_bf16_ld_tnsr_b(p1, pool);
          p0[1] = s3; p1[1] = s3;
          bfloat128 d0 = v_bf16_ld_tnsr_b(p0, pool);
          bfloat128 d1 = v_bf16_ld_tnsr_b(p1, pool);

          int5 o0 = {0, k_base + j, b, 0, 0}, o1 = {128, k_base + j, b, 0, 0};
          v_bf16_st_tnsr(o0, out, a0); v_bf16_st_tnsr(o1, out, a1);
          o0[1] = k_base + j + 1; o1[1] = k_base + j + 1;
          v_bf16_st_tnsr(o0, out, b0); v_bf16_st_tnsr(o1, out, b1);
          o0[1] = k_base + j + 2; o1[1] = k_base + j + 2;
          v_bf16_st_tnsr(o0, out, c0); v_bf16_st_tnsr(o1, out, c1);
          o0[1] = k_base + j + 3; o1[1] = k_base + j + 3;
          v_bf16_st_tnsr(o0, out, d0); v_bf16_st_tnsr(o1, out, d1);
        }
      }
    }
  } else if (d == 128) {
    for (int b = begin[1]; b < end[1]; ++b) {
      for (int kb = begin[0]; kb < end[0]; ++kb) {
        const int k_base = kb * 64;
        #pragma clang loop unroll(disable)
        for (int j = 0; j < 64; j += 4) {
          int5 ic = {k_base + j, b, 0, 0, 0};
          int s0 = s_i32_ld_g(gen_addr(ic, indices)); ic[0] = k_base + j + 1;
          int s1 = s_i32_ld_g(gen_addr(ic, indices)); ic[0] = k_base + j + 2;
          int s2 = s_i32_ld_g(gen_addr(ic, indices)); ic[0] = k_base + j + 3;
          int s3 = s_i32_ld_g(gen_addr(ic, indices));

          int5 p = {0, s0, 0, 0, 0};
          bfloat128 a0 = v_bf16_ld_tnsr_b(p, pool); p[1] = s1;
          bfloat128 b0 = v_bf16_ld_tnsr_b(p, pool); p[1] = s2;
          bfloat128 c0 = v_bf16_ld_tnsr_b(p, pool); p[1] = s3;
          bfloat128 d0 = v_bf16_ld_tnsr_b(p, pool);

          int5 o = {0, k_base + j, b, 0, 0};
          v_bf16_st_tnsr(o, out, a0); o[1] = k_base + j + 1;
          v_bf16_st_tnsr(o, out, b0); o[1] = k_base + j + 2;
          v_bf16_st_tnsr(o, out, c0); o[1] = k_base + j + 3;
          v_bf16_st_tnsr(o, out, d0);
        }
      }
    }
  } else {
    for (int b = begin[1]; b < end[1]; ++b) {
      for (int kb = begin[0]; kb < end[0]; ++kb) {
        const int k_base = kb * 64;
        #pragma clang loop unroll(disable)
        for (int j = 0; j < 64; j += 4) {
          int5 ic = {k_base + j, b, 0, 0, 0};
          int s0 = s_i32_ld_g(gen_addr(ic, indices)); ic[0] = k_base + j + 1;
          int s1 = s_i32_ld_g(gen_addr(ic, indices)); ic[0] = k_base + j + 2;
          int s2 = s_i32_ld_g(gen_addr(ic, indices)); ic[0] = k_base + j + 3;
          int s3 = s_i32_ld_g(gen_addr(ic, indices));

          int5 p = {0, s0, 0, 0, 0};
          bfloat128 a0 = v_bf16_ld_tnsr_partial_b(p, pool, 63, 0); p[1] = s1;
          bfloat128 b0 = v_bf16_ld_tnsr_partial_b(p, pool, 63, 0); p[1] = s2;
          bfloat128 c0 = v_bf16_ld_tnsr_partial_b(p, pool, 63, 0); p[1] = s3;
          bfloat128 d0 = v_bf16_ld_tnsr_partial_b(p, pool, 63, 0);

          int5 o = {0, k_base + j, b, 0, 0};
          v_bf16_st_tnsr_partial(o, out, a0, 63, 0); o[1] = k_base + j + 1;
          v_bf16_st_tnsr_partial(o, out, b0, 63, 0); o[1] = k_base + j + 2;
          v_bf16_st_tnsr_partial(o, out, c0, 63, 0); o[1] = k_base + j + 3;
          v_bf16_st_tnsr_partial(o, out, d0, 63, 0);
        }
      }
    }
  }
}
