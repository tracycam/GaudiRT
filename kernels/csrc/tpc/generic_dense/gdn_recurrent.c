// SPDX-License-Identifier: Apache-2.0
// Pure-VPU Gated Delta Net (GDN) recurrence entry point.
#include "gdn_recurrent_body.h"

void main(tensor q, tensor k, tensor v, tensor a_or_g, tensor b_or_beta,
          tensor A_log, tensor dt_bias, tensor query_start_loc, tensor cache_indices,
          tensor has_initial_state, tensor ssm_in, tensor ssm_out, tensor out,
          int batch_size, int fuse_gating, int pad_slot_id, float q_scale, int b_stride) {
  gdn_recurrent_kernel_body(
      q, k, v, a_or_g, b_or_beta, A_log, dt_bias, query_start_loc, cache_indices,
      has_initial_state, ssm_in, ssm_out, out, batch_size, fuse_gating, pad_slot_id,
      q_scale, b_stride, 0.0f);
}
