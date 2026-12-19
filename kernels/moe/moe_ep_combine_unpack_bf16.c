// SPDX-License-Identifier: Apache-2.0
// 24-core deterministic token-parallel EP combine unpacker: accumulates BF16 expert outputs
// returned from up to ep_size destination ranks in FP32 and writes BF16 [hidden, num_tokens].
// Tokens with zero routed ranks (e.g., all -1 pad rows) cleanly write 0.0.
//
// Inputs:
//   sent_out      : [hidden, total_sent] BF16 (returned from AllToAllV combine)
//   send_meta     : [ep_size, 3] INT32 (row 2 = send_tok_offsets[0..ep_size-1])
//   tok_rank_slot : [ep_size, num_tokens] INT32 (rank-local slot >= 0 or -1)
// Outputs:
//   out_buf       : [hidden, num_tokens] BF16
void main(tensor sent_out, tensor send_meta, tensor tok_rank_slot, tensor out_buf,
          int h_blocks_per_tile, int ep_size) {
  const int hidden = get_dim_size(out_buf, 0);
  const int num_tokens = get_dim_size(out_buf, 1);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();

  int send_off[64];
  for (int r = 0; r < ep_size; ++r) {
    send_off[r] = s_i32_ld_g(gen_addr((int5){r, 2, 0, 0, 0}, send_meta));
  }

  for (int tok = begin[1]; tok < end[1]; ++tok) {
    if (tok >= num_tokens) continue;

    int rows[64];
    int n_hit = 0;
    int5 sl_c = {0, tok, 0, 0, 0};
    for (int r = 0; r < ep_size; ++r) {
      const int lslot = s_i32_ld_g(gen_addr(sl_c, tok_rank_slot));
      sl_c[0] += 1;
      if (lslot >= 0) {
        rows[n_hit++] = send_off[r] + lslot;
      }
    }

    for (int hb_tile = begin[0]; hb_tile < end[0]; ++hb_tile) {
      const int b_start = hb_tile * h_blocks_per_tile;
      const int b_end = b_start + h_blocks_per_tile;
      for (int b = b_start; b < b_end; ++b) {
        const int h0 = b << 8;
        if (h0 >= hidden) break;
        const int valid_h = s_i32_min(256, hidden - h0);

        if (valid_h == 256) {
          float64 a0 = 0.0f;
          float64 a1 = 0.0f;
          float64 a2 = 0.0f;
          float64 a3 = 0.0f;
          #pragma clang loop unroll_count(2)
          for (int i = 0; i < n_hit; ++i) {
            const int r = rows[i];
            const float128 e0 = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){h0, r, 0, 0, 0}, sent_out), SW_LINEAR);
            const float128 e1 = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){h0 + 128, r, 0, 0, 0}, sent_out), SW_LINEAR);
            a0 += e0.v1;
            a1 += e0.v2;
            a2 += e1.v1;
            a3 += e1.v2;
          }
          const float128 p0 = {a0, a1};
          const float128 p1 = {a2, a3};
          v_bf16_st_tnsr((int5){h0, tok, 0, 0, 0}, out_buf,
                         convert_float128_to_bfloat128(p0, SW_LINEAR | SW_RHNE));
          v_bf16_st_tnsr((int5){h0 + 128, tok, 0, 0, 0}, out_buf,
                         convert_float128_to_bfloat128(p1, SW_LINEAR | SW_RHNE));
        } else {
          for (int sub = 0; sub < valid_h; sub += 128) {
            const int col = h0 + sub;
            const int rem = s_i32_min(128, valid_h - sub);
            float64 a0 = 0.0f;
            float64 a1 = 0.0f;
            for (int i = 0; i < n_hit; ++i) {
              const int r = rows[i];
              const float128 e0 = convert_bfloat128_to_float128(
                  v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, sent_out), SW_LINEAR);
              a0 += e0.v1;
              a1 += e0.v2;
            }
            const float128 pair = {a0, a1};
            const bfloat128 bf = convert_float128_to_bfloat128(pair, SW_LINEAR | SW_RHNE);
            if (rem == 128) {
              v_bf16_st_tnsr((int5){col, tok, 0, 0, 0}, out_buf, bf);
            } else {
              v_bf16_st_tnsr_partial((int5){col, tok, 0, 0, 0}, out_buf, bf,
                                     (char)(rem - 1), 0);
            }
          }
        }
      }
    }
  }
}
