// SPDX-License-Identifier: Apache-2.0
// Single source of truth for wave-optimal MoE VPU Split-K selection across up, act_quant,
// down, and group_acc kernels (zero external header dependencies).
#ifndef GAUDI_KERNELS_TPC_MOE_SPLITK_H_
#define GAUDI_KERNELS_TPC_MOE_SPLITK_H_

// Exact integer wave-optimal Split-K selector: picks smallest s in [1..max_split_k]
// minimizing effective wave time ceil(base_tasks * s / num_workers) / s with >= 8 k_groups/slice.
static inline int tpc_moe_choose_split_k(int base_tasks, int k_groups,
                                         int max_split_k, int num_workers) {
  if (max_split_k <= 1 || base_tasks <= 0 || k_groups < 16) return 1;
  int best_s = 1;
  int best_w = (base_tasks + num_workers - 1) / num_workers;
  for (int s = 2; s <= max_split_k; ++s) {
    if (k_groups < (s << 3)) break;
    const int tot = base_tasks * s;
    const int w = (tot + num_workers - 1) / num_workers;
    if (w * best_s < best_w * s) {
      best_s = s;
      best_w = w;
    }
  }
  return best_s;
}

#endif  // GAUDI_KERNELS_TPC_MOE_SPLITK_H_
