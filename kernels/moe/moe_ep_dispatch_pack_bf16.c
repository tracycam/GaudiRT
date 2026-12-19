// SPDX-License-Identifier: Apache-2.0
// 24-core vectorized EP token dispatch packer: gathers deduplicated BF16 token rows into
// destination-rank-contiguous buffers and remaps topk_ids to rank-local [0, local_experts)
// with -1 sentinels (and 0.0f weights) for experts belonging to other EP ranks.
// Uses pure vector tensor stores for packed_x, packed_ids, and packed_weights so all 24
// cores operate with zero scalar-cache false sharing on arbitrary K <= 64 and arbitrary H.
//
// Inputs:
//   x_bf16         : [hidden, num_tokens] BF16
//   topk_ids       : [top_k, num_tokens] INT32
//   topk_weights   : [top_k, num_tokens] FP32
//   send_meta      : [ep_size, 3] INT32 (row 2 = send_tok_offsets[0..ep_size-1])
//   tok_rank_slot  : [ep_size, num_tokens] INT32 (rank-local slot >= 0 or -1)
// Outputs:
//   packed_x       : [hidden, total_sent] BF16
//   packed_ids     : [top_k, total_sent] INT32
//   packed_weights : [top_k, total_sent] FP32
void main(tensor x_bf16, tensor topk_ids, tensor topk_weights,
          tensor send_meta, tensor tok_rank_slot,
          tensor packed_x, tensor packed_ids, tensor packed_weights,
          int ep_size, int local_experts) {
  const int hidden = get_dim_size(x_bf16, 0);
  const int num_tokens = get_dim_size(x_bf16, 1);
  const int top_k = get_dim_size(topk_ids, 0);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();

  int send_off[64];
  for (int r = 0; r < ep_size; ++r) {
    send_off[r] = s_i32_ld_g(gen_addr((int5){r, 2, 0, 0, 0}, send_meta));
  }

  const unsigned u_le = (unsigned)local_experts;
  const char k_last = (char)(top_k - 1);

  for (int tok = begin[0]; tok < end[0]; ++tok) {
    if (tok >= num_tokens) continue;

    int dst_rows[64];
    int dst_ranks[64];
    int n_dst = 0;
    int5 sl_c = {0, tok, 0, 0, 0};
    for (int r = 0; r < ep_size; ++r) {
      const int lslot = s_i32_ld_g(gen_addr(sl_c, tok_rank_slot));
      sl_c[0] += 1;
      if (lslot >= 0) {
        dst_rows[n_dst] = send_off[r] + lslot;
        dst_ranks[n_dst] = r;
        n_dst += 1;
      }
    }
    if (n_dst == 0) continue;

    // Pack remapped local topk_ids and masked topk_weights (1 vector op per destination rank).
    const int64 v_ids = v_i32_ld_tnsr_b((int5){0, tok, 0, 0, 0}, topk_ids);
    const int64 v_w_bits = (int64)v_f32_ld_tnsr_b((int5){0, tok, 0, 0, 0}, topk_weights);
    for (int d = 0; d < n_dst; ++d) {
      const int dst_row = dst_rows[d];
      const int r_base = dst_ranks[d] * local_experts;
      const int64 v_le = v_ids - r_base;
      const int64 out_id = v_i32_sel_less_u32_b((uint64)v_le, u_le, v_le, -1);
      const float64 out_w = (float64)v_i32_sel_less_u32_b((uint64)v_le, u_le, v_w_bits, 0);
      v_i32_st_tnsr_partial((int5){0, dst_row, 0, 0, 0}, packed_ids, out_id, k_last, 0);
      v_f32_st_tnsr_partial((int5){0, dst_row, 0, 0, 0}, packed_weights, out_w, k_last, 0);
    }

    // Stream BF16 row once from x_bf16 and fan out to all n_dst packed destinations (256 BF16 / iter).
    for (int h0 = 0; h0 < hidden; h0 += 256) {
      const int valid_h = s_i32_min(256, hidden - h0);
      if (valid_h == 256) {
        const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){h0, tok, 0, 0, 0}, x_bf16);
        const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){h0 + 128, tok, 0, 0, 0}, x_bf16);
        for (int d = 0; d < n_dst; ++d) {
          const int dst_row = dst_rows[d];
          v_bf16_st_tnsr((int5){h0, dst_row, 0, 0, 0}, packed_x, b0);
          v_bf16_st_tnsr((int5){h0 + 128, dst_row, 0, 0, 0}, packed_x, b1);
        }
      } else {
        for (int sub = 0; sub < valid_h; sub += 128) {
          const int col = h0 + sub;
          const int rem = s_i32_min(128, valid_h - sub);
          const bfloat128 bv = v_bf16_ld_tnsr_b((int5){col, tok, 0, 0, 0}, x_bf16);
          for (int d = 0; d < n_dst; ++d) {
            const int dst_row = dst_rows[d];
            if (rem == 128) {
              v_bf16_st_tnsr((int5){col, dst_row, 0, 0, 0}, packed_x, bv);
            } else {
              v_bf16_st_tnsr_partial((int5){col, dst_row, 0, 0, 0}, packed_x, bv,
                                     (char)(rem - 1), 0);
            }
          }
        }
      }
    }
  }
}
