// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT 64-lane SIMD exact 32-bit signed integer kernels for Gaudi2 TPC.
//   I32_OP_MODE == 0 : common/i32_binary.o
//     a, b, out : {num_elems} INT32
//     op: 0=Add, 1=Sub, 2=Mul, 3=Min, 4=Max, 5=WrapNeg (a<0 ? a+b : a),
//         6=BitwiseAnd, 7=BitwiseOr, 8=BitwiseXor,
//         9=FloorDiv, 10=TruncDiv, 11=Remainder, 12=Fill (out = b_scalar), 13=Abs
//     Index space: {ceil(num_elems / 64), 1, 1, 1, 1} (64 i32 = 256B = 1 cacheline).
//   I32_OP_MODE == 1 : common/i32_where.o
//     cond: {num_elems} UINT8 (bool), a, b, out: {num_elems} INT32
//     out[i] = (cond[i] != 0) ? a[i] : b[i] (supports scalar a/b via SRFs).
//     Index space: {ceil(num_elems / 64), 1, 1, 1, 1} (64 i32 = 256B = 1 cacheline).
//   I32_OP_MODE == 2 : common/i32_cmp.o
//     a, b: {num_elems} INT32, out: {num_elems} UINT8 (0/1 bool)
//     cmp_op: 0=Eq, 1=Ne, 2=Lt, 3=Le, 4=Gt, 5=Ge
//     Index space: {ceil(num_elems / 256), 1, 1, 1, 1} (256 u8 = 256B = 1 cacheline).

#ifndef I32_OP_MODE
#define I32_OP_MODE 0
#endif

#if I32_OP_MODE == 0

void main(tensor a, tensor b, tensor out,
          int op, int num_elems, int b_is_scalar, int b_scalar, int scalar_on_lhs) {
  const int num_chunks = (num_elems + 63) >> 6;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int c_end = s_i32_min(end[0], num_chunks);
  const int64 vb_s = (int64)b_scalar;

  for (int ch = beg[0]; ch < c_end; ++ch) {
    const int e0 = ch << 6;
    if (op == 12) {
      v_i32_st_tnsr((int5){e0, 0, 0, 0, 0}, out, vb_s);
      continue;
    }

    const int64 raw_a = v_i32_ld_tnsr_b((int5){e0, 0, 0, 0, 0}, a);
    if (op == 13) {
      const int64 vo_abs = v_i32_sel_less_i32_b(
          raw_a, (int64)0, (int64)((uint64)0u - (uint64)raw_a), raw_a);
      v_i32_st_tnsr((int5){e0, 0, 0, 0, 0}, out, vo_abs);
      continue;
    }
    const int64 raw_b = (b_is_scalar != 0)
        ? vb_s
        : v_i32_ld_tnsr_b((int5){e0, 0, 0, 0, 0}, b);
    const int64 va = (scalar_on_lhs != 0) ? raw_b : raw_a;
    const int64 vb = (scalar_on_lhs != 0) ? raw_a : raw_b;

    int64 vo = (int64)0;
    if (op == 0) {
      vo = v_i32_add_b(va, vb);
    } else if (op == 1) {
      vo = v_i32_sub_b(va, vb);
    } else if (op == 2) {
      // Single native 64-lane Gaudi2 hardware mul.i32 (exact low 32 bits, 0 LUT).
      vo = (int64)((uint64)va * (uint64)vb);
    } else if (op == 3) {
      vo = v_i32_min_b(va, vb);
    } else if (op == 4) {
      vo = v_i32_max_b(va, vb);
    } else if (op == 5) {
      // Exact 32-bit negative index wrap: (a < 0) ? (a + b) : a
      vo = v_i32_sel_less_i32_b(va, (int64)0, v_i32_add_b(va, vb), va);
    } else if (op == 6) {
      vo = va & vb;
    } else if (op == 7) {
      vo = va | vb;
    } else if (op == 8) {
      vo = va ^ vb;
    } else if (op == 14) {
      const uint64 sh = (uint64)vb;
      const uint64 shifted = (uint64)va << (sh & 31u);
      vo = v_i32_sel_geq_u32_b(sh, 32u, (int64)0, (int64)shifted);
    } else if (op == 15) {
      const uint64 sh = (uint64)vb;
      const int64 shifted = va >> (int64)(sh & 31u);
      const int64 sign_fill = va >> 31;
      vo = v_i32_sel_geq_u32_b(sh, 32u, sign_fill, shifted);
    } else {
      // Exact 64-lane vectorized signed 32-bit division / floor division / remainder (0 LUT).
      const uint64 ua = v_u32_sel_less_i32_b(va, (int64)0, (uint64)0u - (uint64)va, (uint64)va);
      const uint64 ub = v_u32_sel_less_i32_b(vb, (int64)0, (uint64)0u - (uint64)vb, (uint64)vb);
      const uint64 ub_nz = v_u32_sel_eq_u32_b(ub, 0u, (uint64)1u, ub);
      uint64 q = (uint64)0u;
      uint64 r = (uint64)0u;
      #pragma clang loop unroll(disable)
      for (int bit = 31; bit >= 0; --bit) {
        r = (r << 1u) | ((ua >> (unsigned int)bit) & 1u);
        const uint64 ge = v_u32_sel_geq_u32_b(r, ub_nz, (uint64)1u, (uint64)0u);
        r = v_u32_sel_eq_u32_b(ge, 1u, r - ub_nz, r);
        q = (q << 1u) | ge;
      }
      const uint64 diff_sign = ((uint64)(va ^ vb)) >> 31u;
      const uint64 r_nz = v_u32_sel_eq_u32_b(r, 0u, (uint64)0u, (uint64)1u);
      if (op == 10) {
        // TruncDiv
        const int64 qt = v_i32_sel_eq_u32_b(diff_sign, 1u, (int64)((uint64)0u - q), (int64)q);
        vo = v_i32_sel_eq_u32_b(ub, 0u, (int64)0, qt);
      } else if (op == 9) {
        // FloorDiv: diff_sign && r != 0 ? -(q + 1) : (diff_sign ? -q : q)
        const int64 qt = v_i32_sel_eq_u32_b(diff_sign, 1u, (int64)((uint64)0u - q), (int64)q);
        const uint64 adj = diff_sign & r_nz;
        const int64 qf = v_i32_sel_eq_u32_b(adj, 1u, (int64)((uint64)0u - (q + 1u)), qt);
        vo = v_i32_sel_eq_u32_b(ub, 0u, (int64)0, qf);
      } else {
        // Python/PyTorch Floor Remainder: sign matches divisor b
        const uint64 rem_mag = v_u32_sel_eq_u32_b(diff_sign, 1u, ub_nz - r, r);
        const uint64 b_neg = ((uint64)vb) >> 31u;
        const int64 rem_s = v_i32_sel_eq_u32_b(b_neg, 1u, (int64)((uint64)0u - rem_mag), (int64)rem_mag);
        const int64 rem_z = v_i32_sel_eq_u32_b(r_nz, 0u, (int64)0, rem_s);
        vo = v_i32_sel_eq_u32_b(ub, 0u, (int64)0, rem_z);
      }
    }

    v_i32_st_tnsr((int5){e0, 0, 0, 0, 0}, out, vo);
  }
}

#elif I32_OP_MODE == 1

void main(tensor cond, tensor a, tensor b, tensor out,
          int num_elems, int a_is_scalar, int a_scalar, int b_is_scalar, int b_scalar) {
  const int num_chunks = (num_elems + 63) >> 6;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int c_end = s_i32_min(end[0], num_chunks);
  const int64 va_s = (int64)a_scalar;
  const int64 vb_s = (int64)b_scalar;

  for (int ch = beg[0]; ch < c_end; ++ch) {
    const int e0 = ch << 6;
    const uchar256 c_raw = v_u8_ld_tnsr_b((int5){e0, 0, 0, 0, 0}, cond);
    const ushort256 c16 = convert_uchar256_to_ushort256(c_raw, SW_LINEAR);
    const uint128 c32 = convert_ushort128_to_uint128(c16.v1, SW_LINEAR);

    const int64 va = (a_is_scalar != 0) ? va_s : v_i32_ld_tnsr_b((int5){e0, 0, 0, 0, 0}, a);
    const int64 vb = (b_is_scalar != 0) ? vb_s : v_i32_ld_tnsr_b((int5){e0, 0, 0, 0, 0}, b);
    const int64 vo = v_i32_sel_eq_u32_b(c32.v1, 0u, vb, va);
    v_i32_st_tnsr((int5){e0, 0, 0, 0, 0}, out, vo);
  }
}

#elif I32_OP_MODE == 2

static inline uint64 eval_i32_cmp64(int64 va, int64 vb, int cmp_op) {
  if (cmp_op == 0) {
    return v_u32_sel_eq_i32_b(va, vb, (uint64)1u, (uint64)0u);
  } else if (cmp_op == 1) {
    return v_u32_sel_eq_i32_b(va, vb, (uint64)0u, (uint64)1u);
  } else if (cmp_op == 2) {
    return v_u32_sel_less_i32_b(va, vb, (uint64)1u, (uint64)0u);
  } else if (cmp_op == 3) {
    return v_u32_sel_leq_i32_b(va, vb, (uint64)1u, (uint64)0u);
  } else if (cmp_op == 4) {
    return v_u32_sel_grt_i32_b(va, vb, (uint64)1u, (uint64)0u);
  } else {
    return v_u32_sel_geq_i32_b(va, vb, (uint64)1u, (uint64)0u);
  }
}

void main(tensor a, tensor b, tensor out,
          int cmp_op, int num_elems, int b_is_scalar, int b_scalar) {
  const int num_chunks = (num_elems + 255) >> 8;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int c_end = s_i32_min(end[0], num_chunks);
  const int64 vb_s = (int64)b_scalar;

  for (int ch = beg[0]; ch < c_end; ++ch) {
    const int e0 = ch << 8;

    const int64 a0 = v_i32_ld_tnsr_b((int5){e0,       0, 0, 0, 0}, a);
    const int64 b0 = (b_is_scalar != 0) ? vb_s : v_i32_ld_tnsr_b((int5){e0,       0, 0, 0, 0}, b);
    const uint64 m0 = eval_i32_cmp64(a0, b0, cmp_op);

    const int64 a1 = v_i32_ld_tnsr_b((int5){e0 + 64,  0, 0, 0, 0}, a);
    const int64 b1 = (b_is_scalar != 0) ? vb_s : v_i32_ld_tnsr_b((int5){e0 + 64,  0, 0, 0, 0}, b);
    const uint64 m1 = eval_i32_cmp64(a1, b1, cmp_op);

    const int64 a2 = v_i32_ld_tnsr_b((int5){e0 + 128, 0, 0, 0, 0}, a);
    const int64 b2 = (b_is_scalar != 0) ? vb_s : v_i32_ld_tnsr_b((int5){e0 + 128, 0, 0, 0, 0}, b);
    const uint64 m2 = eval_i32_cmp64(a2, b2, cmp_op);

    const int64 a3 = v_i32_ld_tnsr_b((int5){e0 + 192, 0, 0, 0, 0}, a);
    const int64 b3 = (b_is_scalar != 0) ? vb_s : v_i32_ld_tnsr_b((int5){e0 + 192, 0, 0, 0, 0}, b);
    const uint64 m3 = eval_i32_cmp64(a3, b3, cmp_op);

    const ushort128 p01 = convert_uint128_to_ushort128((uint128){m0, m1}, SW_LINEAR);
    const ushort128 p23 = convert_uint128_to_ushort128((uint128){m2, m3}, SW_LINEAR);
    const uchar256 pk = convert_ushort256_to_uchar256((ushort256){p01, p23}, SW_LINEAR);
    v_u8_st_tnsr((int5){e0, 0, 0, 0, 0}, out, pk);
  }
}

#endif
