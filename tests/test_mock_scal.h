// SPDX-License-Identifier: Apache-2.0
// Control block shared between the in-memory LD_PRELOAD mock (gaudirt_test_mock_scal)
// and test_00_l0_mock_fault. Used strictly by tests; zero production code includes it.
#ifndef GAUDIRT_TEST_MOCK_SCAL_H_
#define GAUDIRT_TEST_MOCK_SCAL_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct grt_mock_scal_ctrl_t {
  uint32_t active;
  uint32_t open_calls;
  uint32_t destroy_calls;
  uint32_t close_calls;
  uint32_t close_ok_calls;
  uint32_t alloc_buf_calls;
  uint32_t free_buf_calls;
  uint32_t map_calls;
  uint32_t unmap_calls;
  uint32_t set_ctr_calls;
  uint32_t submit_calls;
  uint32_t wait_calls;
  uint32_t wait_blocking_calls;
  uint32_t last_submit_pi;
  uint32_t submit_pi_rewound;

  // Counters by stream category (substring match).
  uint32_t pdma_tx_submit_calls;
  uint32_t pdma_rx_submit_calls;
  uint32_t compute_submit_calls;

  // One-shot / countdown fault injection (-1 = disabled, 0 = fail immediately on next match,
  // N > 0 = succeed N matching calls then fail).
  int32_t fail_set_ctr_after;
  int32_t fail_set_ctr_rc;
  int32_t fail_submit_after;
  int32_t fail_submit_rc;
  int32_t fail_wait_after;
  int32_t fail_wait_rc;
  int32_t fail_unmap_rc;   // 0 = ok, non-zero = fail next unmap (one-shot if fail_unmap_once)
  int32_t fail_unmap_once;
  int32_t fail_close_rc;   // 0 = ok, non-zero = fail hlthunk_close (sticky until cleared)
  int32_t fail_alloc_buf_after;

  // Optional substring filter on stream/CG name (empty string = match all streams).
  char submit_filter[32];
  char set_ctr_filter[32];
  char wait_filter[32];

  // When non-zero, non-blocking poll (timeout == 0) returns SCAL_TIMED_OUT unless target <= completed_override.
  int32_t hold_completions;
  uint64_t completed_override;

  // Ordered lifecycle event log (1=OPEN, 2=DESTROY, 3=CLOSE_OK, 4=CLOSE_FAIL, 5=FREE_BUF, 6=UNMAP).
  uint32_t event_log[64];
  uint32_t event_count;

  // Tracks the exact value of scal_destroy_calls observed when hlthunk_close ran.
  uint32_t destroy_calls_at_close;
  // Tracks if free_buf_calls changed while close was active or after a fault.
  uint32_t last_close_fd;
  int32_t double_close_detected;

  // Hardware timestamp pool mock (memfd_create-backed, supports fault & value injection).
  uint32_t ts_alloc_calls;
  uint32_t ts_reg_calls;
  int32_t fail_ts_alloc_after;  // -1 = disabled
  int32_t fail_ts_alloc_rc;
  int32_t fail_ts_mmap_once;    // if non-zero, next alloc returns unaligned non-zero handle (mmap EINVAL)
  int32_t fail_ts_reg_after;    // -1 = disabled
  uint32_t ts_override_count;   // if > 0, register_timestamp pops from ts_override_vals[]
  uint32_t ts_override_next;
  uint64_t ts_override_vals[64];

  // Optional blocking gate for scal_completion_group_wait matching wait_filter (timeout > 0).
  int32_t block_wait_gate;
  uint32_t block_wait_entered;
} grt_mock_scal_ctrl_t;

grt_mock_scal_ctrl_t* grt_mock_scal_control(void);
void grt_mock_scal_reset(void);

#ifdef __cplusplus
}
#endif

#endif  // GAUDIRT_TEST_MOCK_SCAL_H_
