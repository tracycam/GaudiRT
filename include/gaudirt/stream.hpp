// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "gaudirt/device.hpp"
#include "gaudirt/hw/gaudi2_arc_sched_packets.h"
#include "gaudirt/hw/scal.h"

namespace gaudirt {

// Low-level CCB stream backed directly by libscal.so (zero libSynapse.so).
// Each submit writes directly into the hardware CCB ring (~0.38 us).
class Stream {
 public:
  Stream(const Device& dev, const std::string& stream_name,
         const std::string& cg_name, size_t ccb_bytes = 128 * 1024);
  ~Stream() = default;

  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;

  // Append an arbitrary scheduler ARC command into the CCB ring,
  // automatically inserting NOP padding across 256B FW chunk boundaries.
  void push_cmd(const void* cmd, size_t bytes);

  // Submit all queued CCB commands via scal_stream_submit (~0.38 us).
  void submit();

  // Wait for completion group target (default: latest expected target).
  void sync(uint64_t timeout_us = 10'000'000ULL);
  void wait_target(uint64_t target, uint64_t timeout_us = 10'000'000ULL);

  // Advance completion group target counter and inform SCAL.
  uint64_t bump_target(uint64_t delta = 1);
  uint64_t expected_target() const { return expected_target_; }

  // Direct PDMA transfers (for pdma_tx* / pdma_rx* streams).
  // Automatically submits and returns the completion target.
  uint64_t pdma_copy(uint64_t src_addr, uint64_t dst_addr, uint32_t bytes,
                     sched_arc_pdma_dir_t dir, uint8_t engine_group);
  uint64_t pdma_memset(uint64_t dst_addr, uint32_t value32, uint32_t bytes,
                       uint8_t engine_group);

  // Stream / CompletionGroup metadata
  uint32_t cg_index_in_sched() const { return cg_info_.index_in_scheduler; }
  uint32_t cg_force_order_inc() const { return cg_info_.force_order_inc_value; }
  const scal_completion_group_infoV3_t& cg_info() const { return cg_info_; }
  const scal_stream_info_t& stream_info() const { return stream_info_; }

 private:
  void ensure_chunk_fit(size_t bytes);
  void write_nop_padding(size_t pad_bytes);

  const Device& dev_;
  scal_stream_handle_t stream_ = nullptr;
  scal_comp_group_handle_t cg_ = nullptr;
  scal_stream_info_t stream_info_{};
  scal_completion_group_infoV3_t cg_info_{};

  HbmBuffer ccb_buf_;
  uint8_t* ccb_host_ = nullptr;
  uint32_t ccb_size_ = 0;
  uint32_t pi_ = 0;
  uint32_t cmd_align_ = 256;
  uint32_t sub_align_ = 2;
  uint64_t expected_target_ = 0;
  uint64_t completed_target_ = 0;
};

}  // namespace gaudirt
