// SPDX-License-Identifier: Apache-2.0
// 24-core 0-LUT general N-D strided-to-contiguous copy for Gaudi2 TPC.
//   ELEM_BYTES == 1 : common/strided_copy_u8.o   (256 elems/chunk = 256B cacheline)
//   ELEM_BYTES == 2 : common/strided_copy_u16.o  (128 elems/chunk = 256B cacheline)
//   ELEM_BYTES == 4 : common/strided_copy_u32.o  ( 64 elems/chunk = 256B cacheline)
// Supports up to 6 logical dimensions with arbitrary non-negative element strides.
// Unpacks N-D coordinates once per 256B chunk and advances incrementally with zero
// divisions in the inner loop.

#ifndef ELEM_BYTES
#define ELEM_BYTES 4
#endif

#if ELEM_BYTES == 1
#define CHUNK_SHIFT 8
#define CHUNK_ELEMS 256
#elif ELEM_BYTES == 2
#define CHUNK_SHIFT 7
#define CHUNK_ELEMS 128
#elif ELEM_BYTES == 4
#define CHUNK_SHIFT 6
#define CHUNK_ELEMS 64
#else
#error "ELEM_BYTES must be 1, 2, or 4"
#endif

static inline unsigned int div_u32(unsigned int n, unsigned int d) {
  unsigned int q = 0u;
  unsigned int r = 0u;
  #pragma clang loop unroll(disable)
  for (int bit = 31; bit >= 0; --bit) {
    r = (r << 1u) | ((n >> (unsigned int)bit) & 1u);
    if (r >= d) {
      r -= d;
      q |= (1u << (unsigned int)bit);
    }
  }
  return q;
}

void main(tensor src, tensor dst,
          int num_elems, int ndim,
          int d0, int d1, int d2, int d3, int d4, int d5,
          int s0, int s1, int s2, int s3, int s4, int s5) {
  const int num_chunks = (num_elems + (CHUNK_ELEMS - 1)) >> CHUNK_SHIFT;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int c_end = s_i32_min(end[0], num_chunks);

  int sz[6];
  int st[6];
  int wrap[6];
  sz[0] = d0; sz[1] = d1; sz[2] = d2; sz[3] = d3; sz[4] = d4; sz[5] = d5;
  st[0] = s0; st[1] = s1; st[2] = s2; st[3] = s3; st[4] = s4; st[5] = s5;
  for (int k = 0; k < 6; ++k) {
    wrap[k] = sz[k] * st[k];
  }

  for (int ch = beg[0]; ch < c_end; ++ch) {
    const int e0 = ch << CHUNK_SHIFT;
    const int e1 = s_i32_min(num_elems, e0 + CHUNK_ELEMS);

    int coord[6];
    for (int k = 0; k < 6; ++k) coord[k] = 0;
    unsigned int rem = (unsigned int)e0;
    int src_off = 0;
    #pragma clang loop unroll(disable)
    for (int k = ndim - 1; k >= 0; --k) {
      const unsigned int dk = (unsigned int)sz[k];
      const unsigned int q = div_u32(rem, dk);
      const unsigned int r = rem - q * dk;
      coord[k] = (int)r;
      src_off += coord[k] * st[k];
      rem = q;
    }

    #pragma clang loop unroll(disable)
    for (int e = e0; e < e1; ++e) {
#if ELEM_BYTES == 1
      const unsigned char v = s_u8_ld_g(gen_addr((int5){src_off, 0, 0, 0, 0}, src));
      s_u8_st_g(gen_addr((int5){e, 0, 0, 0, 0}, dst), v);
#elif ELEM_BYTES == 2
      const unsigned short v = s_u16_ld_g(gen_addr((int5){src_off, 0, 0, 0, 0}, src));
      s_u16_st_g(gen_addr((int5){e, 0, 0, 0, 0}, dst), v);
#else
      const int v = s_i32_ld_g(gen_addr((int5){src_off, 0, 0, 0, 0}, src));
      s_i32_st_g(gen_addr((int5){e, 0, 0, 0, 0}, dst), v);
#endif
      if (e + 1 < e1) {
        #pragma clang loop unroll(disable)
        for (int k = ndim - 1; k >= 0; --k) {
          coord[k] += 1;
          src_off += st[k];
          if (coord[k] < sz[k]) break;
          src_off -= wrap[k];
          coord[k] = 0;
        }
      }
    }
  }
}
