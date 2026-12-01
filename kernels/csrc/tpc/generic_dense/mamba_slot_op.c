// SPDX-License-Identifier: Apache-2.0
// Device-side MambaPool / hybrid state slot clear (mode=0), scatter (mode=1) & stage-gather (mode=2) across layers.
// State layout in Synapse: {inner, num_slots, num_layers} (PyTorch [num_layers, num_slots, inner]).
void main(tensor indices, tensor staged_src, tensor state_in, tensor state_out, int valid_count, int mode, int parallel_layers) {
  const int inner = get_dim_size(state_out, 0);
  const int in_slots = get_dim_size(state_in, 1);
  const int out_slots = get_dim_size(state_out, 1);
  const int num_layers = get_dim_size(state_out, 2);
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int l_begin = (parallel_layers != 0) ? begin[0] : 0;
  const int l_end = (parallel_layers != 0) ? s_i32_min(end[0], num_layers) : num_layers;

#ifdef SLOT_OP_BF16
  const int vec_aligned = ((inner & 127) == 0) ? 1 : 0;
#else
  const int vec_aligned = ((inner & 63) == 0) ? 1 : 0;
#endif

  for (int l = l_begin; l < l_end; ++l) {
    for (int i = 0; i < valid_count; ++i) {
      const int slot = s_i32_ld_g(gen_addr((int5){i, 0, 0, 0, 0}, indices));
      if (mode == 0 || mode == 1) {
        if (slot < 0 || slot >= out_slots) continue;
      } else {
        if (i >= out_slots) break;
        if (slot == -2) continue;
      }

      if (mode == 0 || (mode == 2 && (slot < 0 || slot >= in_slots))) {
        const int dst_slot = (mode == 0) ? slot : i;
#ifdef SLOT_OP_BF16
        if (vec_aligned != 0) {
          bfloat128 z_bf = convert_float128_to_bfloat128((float128){(float64)0.0f, (float64)0.0f},
                                                         SW_LINEAR | SW_RHNE);
          for (int e = 0; e < inner; e += 128) {
            v_bf16_st_tnsr((int5){e, dst_slot, l, 0, 0}, state_out, z_bf);
          }
        } else {
          for (int e = 0; e < inner; ++e) {
            s_bf16_st_g(gen_addr((int5){e, dst_slot, l, 0, 0}, state_out), (bf16)0.0f);
          }
        }
#else
        if (vec_aligned != 0) {
          float64 z_f = 0.0f;
          for (int e = 0; e < inner; e += 64) {
            v_f32_st_tnsr((int5){e, dst_slot, l, 0, 0}, state_out, z_f);
          }
        } else {
          for (int e = 0; e < inner; ++e) {
            s_f32_st_g(gen_addr((int5){e, dst_slot, l, 0, 0}, state_out), 0.0f);
          }
        }
#endif
      } else if (mode == 1) {
#ifdef SLOT_OP_BF16
        if (vec_aligned != 0) {
          for (int e = 0; e < inner; e += 128) {
            bfloat128 val = v_bf16_ld_tnsr_b((int5){e, i, l, 0, 0}, staged_src);
            v_bf16_st_tnsr((int5){e, slot, l, 0, 0}, state_out, val);
          }
        } else {
          for (int e = 0; e < inner; ++e) {
            bf16 val = (bf16)s_bf16_ld_g(gen_addr((int5){e, i, l, 0, 0}, staged_src));
            s_bf16_st_g(gen_addr((int5){e, slot, l, 0, 0}, state_out), val);
          }
        }
#else
        if (vec_aligned != 0) {
          for (int e = 0; e < inner; e += 64) {
            float64 val = v_f32_ld_tnsr_b((int5){e, i, l, 0, 0}, staged_src);
            v_f32_st_tnsr((int5){e, slot, l, 0, 0}, state_out, val);
          }
        } else {
          for (int e = 0; e < inner; ++e) {
            float val = s_f32_ld_g(gen_addr((int5){e, i, l, 0, 0}, staged_src));
            s_f32_st_g(gen_addr((int5){e, slot, l, 0, 0}, state_out), val);
          }
        }
#endif
      } else {
#ifdef SLOT_OP_BF16
        if (vec_aligned != 0) {
          for (int e = 0; e < inner; e += 128) {
            bfloat128 val = v_bf16_ld_tnsr_b((int5){e, slot, l, 0, 0}, state_in);
            v_bf16_st_tnsr((int5){e, i, l, 0, 0}, state_out, val);
          }
        } else {
          for (int e = 0; e < inner; ++e) {
            bf16 val = (bf16)s_bf16_ld_g(gen_addr((int5){e, slot, l, 0, 0}, state_in));
            s_bf16_st_g(gen_addr((int5){e, i, l, 0, 0}, state_out), val);
          }
        }
#else
        if (vec_aligned != 0) {
          for (int e = 0; e < inner; e += 64) {
            float64 val = v_f32_ld_tnsr_b((int5){e, slot, l, 0, 0}, state_in);
            v_f32_st_tnsr((int5){e, i, l, 0, 0}, state_out, val);
          }
        } else {
          for (int e = 0; e < inner; ++e) {
            float val = s_f32_ld_g(gen_addr((int5){e, slot, l, 0, 0}, state_in));
            s_f32_st_g(gen_addr((int5){e, i, l, 0, 0}, state_out), val);
          }
        }
#endif
      }
    }
  }
}
