// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/stream.hpp"

#include <atomic>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace gaudirt {

namespace {

[[noreturn]] void throw_rc(const char* what, int rc) {
  throw std::runtime_error(std::string(what) + " failed (rc=" +
                           std::to_string(rc) + ")");
}

}  // namespace

Stream::Stream(const Device& dev, const std::string& stream_name,
               const std::string& cg_name, size_t ccb_bytes)
    : dev_(dev), ccb_size_(static_cast<uint32_t>(ccb_bytes)) {
  if (ccb_bytes == 0 || (ccb_bytes & (ccb_bytes - 1)) != 0) {
    throw std::invalid_argument("ccb_bytes must be a power of 2");
  }

  int rc = scal_get_stream_handle_by_name(dev.scal(), stream_name.c_str(),
                                          &stream_);
  if (rc != SCAL_SUCCESS || !stream_) {
    throw_rc(("scal_get_stream_handle_by_name(" + stream_name + ")").c_str(),
             rc);
  }

  rc = scal_get_completion_group_handle_by_name(dev.scal(), cg_name.c_str(),
                                                &cg_);
  if (rc != SCAL_SUCCESS || !cg_) {
    throw_rc(
        ("scal_get_completion_group_handle_by_name(" + cg_name + ")").c_str(),
        rc);
  }

  rc = scal_completion_group_get_infoV3(cg_, &cg_info_);
  if (rc != SCAL_SUCCESS) {
    throw_rc("scal_completion_group_get_infoV3", rc);
  }

  ccb_buf_ = dev.alloc_host_shared(ccb_bytes, 4096);
  ccb_host_ = static_cast<uint8_t*>(ccb_buf_.host_ptr);
  std::memset(ccb_host_, 0, ccb_bytes);

  rc = scal_stream_set_commands_buffer(stream_, ccb_buf_.handle);
  if (rc != SCAL_SUCCESS) {
    throw_rc("scal_stream_set_commands_buffer", rc);
  }

  rc = scal_stream_set_priority(stream_, SCAL_HIGH_PRIORITY_STREAM);
  if (rc != SCAL_SUCCESS) {
    throw_rc("scal_stream_set_priority", rc);
  }

  rc = scal_stream_get_info(stream_, &stream_info_);
  if (rc != SCAL_SUCCESS) {
    throw_rc("scal_stream_get_info", rc);
  }

  pi_ = stream_info_.current_pi;
  cmd_align_ = stream_info_.command_alignment ? stream_info_.command_alignment
                                              : 256u;
  sub_align_ = stream_info_.submission_alignment
                   ? stream_info_.submission_alignment
                   : 2u;

  uint64_t cur = 0;
  if (scal_completion_group_get_expected_ctr(cg_, &cur) == SCAL_SUCCESS) {
    expected_target_ = cur;
  } else {
    expected_target_ = cg_info_.current_value;
  }
  completed_target_ = cg_info_.current_value;

  // Prime compute streams with one empty barrier so B2B SO-set state is synchronized.
  if (stream_name.rfind("compute", 0) == 0 && expected_target_ == 0) {
    sched_arc_cmd_alloc_barrier_v2_t ab{};
    ab.opcode = SCHED_COMPUTE_ARC_CMD_ALLOC_BARRIER_V2;
    ab.comp_group_index = cg_info_.index_in_scheduler;
    ab.target_value = dev_.props().barrier_target_all + cg_info_.force_order_inc_value;
    ab.allocate_so_set = 0;
    ab.rel_so_set = 0;
    ab.b2b_exec_with_no_fence = 0;
    ab.num_engine_group_type = 4;
    ab.engine_group_type[0] = SCAL_MME_COMPUTE_GROUP;
    ab.engine_group_type[1] = SCAL_TPC_COMPUTE_GROUP;
    ab.engine_group_type[2] = SCAL_EDMA_COMPUTE_GROUP;
    ab.engine_group_type[3] = SCAL_RTR_COMPUTE_GROUP;
    push_cmd(&ab, sizeof(ab));

    sched_arc_cmd_dispatch_barrier_t db{};
    db.opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_BARRIER;
    db.num_engine_group_type = 4;
    db.engine_group_type[0] = SCAL_MME_COMPUTE_GROUP;
    db.engine_group_type[1] = SCAL_TPC_COMPUTE_GROUP;
    db.engine_group_type[2] = SCAL_EDMA_COMPUTE_GROUP;
    db.engine_group_type[3] = SCAL_RTR_COMPUTE_GROUP;
    push_cmd(&db, sizeof(db));

    bump_target(1);
    submit();
    sync();
  }
}

void Stream::write_nop_padding(size_t pad_bytes) {
  if (pad_bytes == 0) return;
  if (pad_bytes % 4 != 0) {
    throw std::runtime_error("CCB NOP padding must be 4-byte aligned");
  }
  const uint32_t off = pi_ & (ccb_size_ - 1);
  sched_arc_cmd_nop_t nop{};
  nop.opcode = SCHED_COMPUTE_ARC_CMD_NOP;
  nop.padding_count = static_cast<uint32_t>((pad_bytes / 4) - 1);
  std::memcpy(ccb_host_ + off, &nop, sizeof(nop));
  if (pad_bytes > sizeof(nop)) {
    std::memset(ccb_host_ + off + sizeof(nop), 0, pad_bytes - sizeof(nop));
  }
  pi_ += static_cast<uint32_t>(pad_bytes);
}

void Stream::ensure_chunk_fit(size_t bytes) {
  if (bytes > cmd_align_) {
    throw std::runtime_error("CCB command exceeds firmware chunk alignment");
  }
  const uint32_t in_chunk = pi_ & (cmd_align_ - 1);
  if (in_chunk != 0 && in_chunk + bytes > cmd_align_) {
    write_nop_padding(cmd_align_ - in_chunk);
  }
}

void Stream::push_cmd(const void* cmd, size_t bytes) {
  if (bytes == 0 || bytes % 4 != 0) {
    throw std::invalid_argument("CCB command size must be non-zero multiple of 4");
  }
  ensure_chunk_fit(bytes);
  const uint32_t off = pi_ & (ccb_size_ - 1);
  std::memcpy(ccb_host_ + off, cmd, bytes);
  pi_ += static_cast<uint32_t>(bytes);
}

void Stream::submit() {
  std::atomic_thread_fence(std::memory_order_release);
  const int rc = scal_stream_submit(stream_, pi_, sub_align_);
  if (rc != SCAL_SUCCESS) {
    throw_rc("scal_stream_submit", rc);
  }
}

uint64_t Stream::bump_target(uint64_t delta) {
  // Enforce hardware completion-group SOB ring & Engine ARC queue conservation.
  const uint64_t cg_cap =
      cg_info_.sos_num > 2 ? static_cast<uint64_t>(cg_info_.sos_num - 2) : 1ull;
  const uint64_t max_inflight = cg_cap > 32 ? 32ull : cg_cap;
  if (expected_target_ + delta - completed_target_ > max_inflight) {
    const uint64_t drain_to =
        expected_target_ + delta - (max_inflight / 2 ? max_inflight / 2 : 1);
    wait_target(drain_to);
  }
  expected_target_ += delta;
  const int rc = scal_completion_group_set_expected_ctr(cg_, expected_target_);
  if (rc != SCAL_SUCCESS) {
    throw_rc("scal_completion_group_set_expected_ctr", rc);
  }
  return expected_target_;
}

void Stream::wait_target(uint64_t target, uint64_t timeout_us) {
  if (target <= completed_target_) return;
  const int rc = scal_completion_group_wait(cg_, target, timeout_us);
  if (rc != SCAL_SUCCESS) {
    throw_rc("scal_completion_group_wait", rc);
  }
  completed_target_ = target;
}

void Stream::sync(uint64_t timeout_us) {
  if (expected_target_ > 0) {
    wait_target(expected_target_, timeout_us);
  }
}

uint64_t Stream::pdma_copy(uint64_t src_addr, uint64_t dst_addr, uint32_t bytes,
                           sched_arc_pdma_dir_t dir, uint8_t engine_group) {
  struct alignas(4) SinglePdmaCmd {
    sched_arc_cmd_pdma_batch_transfer_t hdr;
    sched_arc_pdma_commands_params_t param;
  } __attribute__((packed));

  static_assert(sizeof(SinglePdmaCmd) == 36, "Unexpected PDMA command size");

  SinglePdmaCmd cmd{};
  cmd.hdr.opcode = SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER;
  cmd.hdr.engine_group_type = engine_group;
  cmd.hdr.watch_dog_sig_value = 1;
  cmd.hdr.signal_to_cg = 1;
  cmd.hdr.workload_type = 0;
  cmd.hdr.stream_ctxt_id = static_cast<uint32_t>(dir) & 0x3u;
  cmd.hdr.api_id = 0;
  cmd.hdr.has_payload = 0;
  cmd.hdr.batch_count = 1;
  cmd.hdr.memset = 0;
  cmd.hdr.pay_data = 0;
  cmd.hdr.pay_addr = cg_info_.index_in_scheduler;

  cmd.param.transfer_size = bytes;
  cmd.param.src_addr = src_addr;
  cmd.param.dst_addr = dst_addr;

  push_cmd(&cmd, sizeof(cmd));
  const uint64_t target = bump_target(1);
  submit();
  return target;
}

uint64_t Stream::pdma_memset(uint64_t dst_addr, uint32_t value32,
                             uint32_t bytes, uint8_t engine_group) {
  struct alignas(4) SinglePdmaCmd {
    sched_arc_cmd_pdma_batch_transfer_t hdr;
    sched_arc_pdma_commands_params_t param;
  } __attribute__((packed));

  SinglePdmaCmd cmd{};
  cmd.hdr.opcode = SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER;
  cmd.hdr.engine_group_type = engine_group;
  cmd.hdr.watch_dog_sig_value = 1;
  cmd.hdr.signal_to_cg = 1;
  cmd.hdr.workload_type = 0;
  cmd.hdr.stream_ctxt_id = static_cast<uint32_t>(PDMA_DIR_DEV2DEV) & 0x3u;
  cmd.hdr.batch_count = 1;
  cmd.hdr.memset = 1;
  cmd.hdr.pay_addr = cg_info_.index_in_scheduler;

  cmd.param.transfer_size = bytes;
  cmd.param.src_addr = value32;
  cmd.param.dst_addr = dst_addr;

  push_cmd(&cmd, sizeof(cmd));
  const uint64_t target = bump_target(1);
  submit();
  return target;
}

}  // namespace gaudirt
