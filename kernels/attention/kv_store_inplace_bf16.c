// SPDX-License-Identifier: Apache-2.0
// True in-place KV-cache scatter store (zero Synapse old_pool dummy tensor, 0 SFU LUTs):
//   KV_FORMAT == 0 : BF16    — k_cache/v_cache BF16 (2 B/elem)
//   KV_FORMAT == 1 : FP8_143 — k_cache/v_cache FP8_143 (1 B/elem) + k_scale/v_scale UINT8 UE8M0
//   KV_FORMAT == 2 : MXFP4   — k_cache/v_cache UINT8 E2M1 (0.5 B/elem) + k_scale/v_scale UINT8 UE8M0
//   key   : [head_dim, num_kv_heads, num_tokens] (BF16)
//   value : [head_dim, num_kv_heads, num_tokens] (BF16)
//   slots : [num_tokens] (INT32; negative slots are skipped cleanly)
//   NHD mode (hnd_page_size == 0):
//     flat row = slot * num_kv_heads + h
//   HND mode (hnd_page_size > 0):
//     hnd_logical_slots == 0: base_row = slot
//     hnd_logical_slots != 0: base_row = (slot / page_size) * num_kv_heads * page_size + (slot % page_size)
//     flat row = base_row + h * hnd_page_size

#include "tpc_kv_codec.h"

static inline int kv_store_hnd_base_row(int raw_slot, int kv_heads, int hnd_page_size,
                                        int hnd_logical_slots, int hnd_page_shift) {
  if (hnd_logical_slots == 0) return raw_slot;
  if (hnd_page_shift >= 0) {
    const int page = raw_slot >> hnd_page_shift;
    const int off = raw_slot & (hnd_page_size - 1);
    return ((page * kv_heads) << hnd_page_shift) + off;
  }
  int rem = raw_slot;
  int page = 0;
  int d_shift = hnd_page_size;
  int q_bit = 1;
  while (d_shift <= (rem >> 1)) {
    d_shift <<= 1;
    q_bit <<= 1;
  }
  while (q_bit > 0) {
    if (rem >= d_shift) {
      rem -= d_shift;
      page += q_bit;
    }
    d_shift >>= 1;
    q_bit >>= 1;
  }
  return page * kv_heads * hnd_page_size + rem;
}

#if KV_FORMAT == 0

// Index space: {num_kv_heads, num_tokens}.
void main(tensor key, tensor value, tensor slots, tensor k_cache, tensor v_cache,
          int hnd_page_size, int hnd_logical_slots, int hnd_page_shift) {
  const int d = get_dim_size(key, 0);
  const int kv_heads = get_dim_size(key, 1);
  const int num_tokens = get_dim_size(key, 2);
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int t_end = s_i32_min(end[1], num_tokens);
  const int h_end = s_i32_min(end[0], kv_heads);

  if (hnd_page_size <= 0) {
    for (int t = begin[1]; t < t_end; ++t) {
      const int slot = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, slots));
      if (slot < 0) continue;

      if (d == 128) {
        for (int h = begin[0]; h < h_end; ++h) {
          int5 sp = {0, h, t, 0, 0};
          int5 dp = {0, h, slot, 0, 0};
          bfloat128 kv = v_bf16_ld_tnsr_b(sp, key);
          bfloat128 vv = v_bf16_ld_tnsr_b(sp, value);
          v_bf16_st_tnsr(dp, k_cache, kv);
          v_bf16_st_tnsr(dp, v_cache, vv);
        }
      } else if (d == 256) {
        for (int h = begin[0]; h < h_end; ++h) {
          int5 sp0 = {0, h, t, 0, 0}, sp1 = {128, h, t, 0, 0};
          int5 dp0 = {0, h, slot, 0, 0}, dp1 = {128, h, slot, 0, 0};
          bfloat128 k0 = v_bf16_ld_tnsr_b(sp0, key);
          bfloat128 k1 = v_bf16_ld_tnsr_b(sp1, key);
          bfloat128 v0 = v_bf16_ld_tnsr_b(sp0, value);
          bfloat128 v1 = v_bf16_ld_tnsr_b(sp1, value);
          v_bf16_st_tnsr(dp0, k_cache, k0);
          v_bf16_st_tnsr(dp1, k_cache, k1);
          v_bf16_st_tnsr(dp0, v_cache, v0);
          v_bf16_st_tnsr(dp1, v_cache, v1);
        }
      } else if (d == 64) {
        for (int h = begin[0]; h < h_end; ++h) {
          int5 sp = {0, h, t, 0, 0};
          int5 dp = {0, h, slot, 0, 0};
          bfloat128 kv = v_bf16_ld_tnsr_partial_b(sp, key, 63, 0);
          bfloat128 vv = v_bf16_ld_tnsr_partial_b(sp, value, 63, 0);
          v_bf16_st_tnsr_partial(dp, k_cache, kv, 63, 0);
          v_bf16_st_tnsr_partial(dp, v_cache, vv, 63, 0);
        }
      } else {
        for (int h = begin[0]; h < h_end; ++h) {
          for (int c = 0; c < d; c += 128) {
            const char cnt = (char)(s_i32_min(128, d - c) - 1);
            int5 sp = {c, h, t, 0, 0};
            int5 dp = {c, h, slot, 0, 0};
            bfloat128 kv = v_bf16_ld_tnsr_partial_b(sp, key, cnt, 0);
            bfloat128 vv = v_bf16_ld_tnsr_partial_b(sp, value, cnt, 0);
            v_bf16_st_tnsr_partial(dp, k_cache, kv, cnt, 0);
            v_bf16_st_tnsr_partial(dp, v_cache, vv, cnt, 0);
          }
        }
      }
    }
  } else {
    for (int t = begin[1]; t < t_end; ++t) {
      const int raw_slot = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, slots));
      if (raw_slot < 0) continue;
      const int base_row = kv_store_hnd_base_row(
          raw_slot, kv_heads, hnd_page_size, hnd_logical_slots, hnd_page_shift);

      if (d == 128) {
        for (int h = begin[0]; h < h_end; ++h) {
          const int row = base_row + h * hnd_page_size;
          int5 sp = {0, h, t, 0, 0};
          int5 dp = {0, row, 0, 0, 0};
          bfloat128 kv = v_bf16_ld_tnsr_b(sp, key);
          bfloat128 vv = v_bf16_ld_tnsr_b(sp, value);
          v_bf16_st_tnsr(dp, k_cache, kv);
          v_bf16_st_tnsr(dp, v_cache, vv);
        }
      } else if (d == 256) {
        for (int h = begin[0]; h < h_end; ++h) {
          const int row = base_row + h * hnd_page_size;
          int5 sp0 = {0, h, t, 0, 0}, sp1 = {128, h, t, 0, 0};
          int5 dp0 = {0, row, 0, 0, 0}, dp1 = {128, row, 0, 0, 0};
          bfloat128 k0 = v_bf16_ld_tnsr_b(sp0, key);
          bfloat128 k1 = v_bf16_ld_tnsr_b(sp1, key);
          bfloat128 v0 = v_bf16_ld_tnsr_b(sp0, value);
          bfloat128 v1 = v_bf16_ld_tnsr_b(sp1, value);
          v_bf16_st_tnsr(dp0, k_cache, k0);
          v_bf16_st_tnsr(dp1, k_cache, k1);
          v_bf16_st_tnsr(dp0, v_cache, v0);
          v_bf16_st_tnsr(dp1, v_cache, v1);
        }
      } else if (d == 64) {
        for (int h = begin[0]; h < h_end; ++h) {
          const int row = base_row + h * hnd_page_size;
          int5 sp = {0, h, t, 0, 0};
          int5 dp = {0, row, 0, 0, 0};
          bfloat128 kv = v_bf16_ld_tnsr_partial_b(sp, key, 63, 0);
          bfloat128 vv = v_bf16_ld_tnsr_partial_b(sp, value, 63, 0);
          v_bf16_st_tnsr_partial(dp, k_cache, kv, 63, 0);
          v_bf16_st_tnsr_partial(dp, v_cache, vv, 63, 0);
        }
      } else {
        for (int h = begin[0]; h < h_end; ++h) {
          const int row = base_row + h * hnd_page_size;
          for (int c = 0; c < d; c += 128) {
            const char cnt = (char)(s_i32_min(128, d - c) - 1);
            int5 sp = {c, h, t, 0, 0};
            int5 dp = {c, row, 0, 0, 0};
            bfloat128 kv = v_bf16_ld_tnsr_partial_b(sp, key, cnt, 0);
            bfloat128 vv = v_bf16_ld_tnsr_partial_b(sp, value, cnt, 0);
            v_bf16_st_tnsr_partial(dp, k_cache, kv, cnt, 0);
            v_bf16_st_tnsr_partial(dp, v_cache, vv, cnt, 0);
          }
        }
      }
    }
  }
}

#else  // KV_FORMAT == 1 (FP8_143) || KV_FORMAT == 2 (MXFP4)

// Index space: {num_cores} with L1D cacheline-ownership partitioning on flattened destination row.
// k_cache, v_cache : 2D {D_stored, total_rows} (both NHD and HND view flat rows)
// k_scale, v_scale : 2D {D / 32,   total_rows} UINT8 OCP UE8M0
void main(tensor key, tensor value, tensor slots,
          tensor k_cache, tensor v_cache,
          tensor k_scale, tensor v_scale,
          int hnd_page_size, int hnd_logical_slots, int hnd_page_shift,
          int cl_shift, int cl_mask) {
  const int d = get_dim_size(key, 0);
  const int kv_heads = get_dim_size(key, 1);
  const int num_tokens = get_dim_size(key, 2);
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const uint64 dg_shift = tpc_kv_dg_shift();

  for (int wid = beg[0]; wid < end[0]; ++wid) {
    if (hnd_page_size <= 0) {
      for (int t = 0; t < num_tokens; ++t) {
        const int slot = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, slots));
        if (slot < 0) continue;
        const int base_row = slot * kv_heads;
        for (int h = 0; h < kv_heads; ++h) {
          const int row = base_row + h;
          if (((row >> cl_shift) & cl_mask) != wid) continue;
          tpc_kv_quant_store_row_2d(key,   h, t, k_cache, k_scale, row, d, dg_shift);
          tpc_kv_quant_store_row_2d(value, h, t, v_cache, v_scale, row, d, dg_shift);
        }
      }
    } else {
      for (int t = 0; t < num_tokens; ++t) {
        const int raw_slot = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, slots));
        if (raw_slot < 0) continue;
        const int base_row = kv_store_hnd_base_row(
            raw_slot, kv_heads, hnd_page_size, hnd_logical_slots, hnd_page_shift);
        for (int h = 0; h < kv_heads; ++h) {
          const int row = base_row + h * hnd_page_size;
          if (((row >> cl_shift) & cl_mask) != wid) continue;
          tpc_kv_quant_store_row_2d(key,   h, t, k_cache, k_scale, row, d, dg_shift);
          tpc_kv_quant_store_row_2d(value, h, t, v_cache, v_scale, row, d, dg_shift);
        }
      }
    }
  }
}

#endif
