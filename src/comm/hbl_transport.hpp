// SPDX-License-Identifier: Apache-2.0
// Private bare-metal Gaudi2 RDMA transport using runtime dlopen of libibverbshl.so.1
// and libhbl.so.1 (ZERO DT_NEEDED, ZERO public header exposure).
#pragma once

#include <cstdint>
#include <mutex>
#include <string>

#include "comm/comm_protocol.hpp"

namespace gaudirt::detail {

struct QpLink {
  void* qp = nullptr;
  void* usr_fifo = nullptr;
  volatile Gaudi2SqWqe* swq = nullptr;
  volatile Gaudi2RqWqe* rwq = nullptr;
  uint32_t hw_port = 0;    // 0-based physical Gaudi2 NIC port [0..23]
  uint32_t ib_port = 0;    // 1-based dense IB port mapped from hw_port via hw_ports_mask
  uint32_t local_qpn = 0;
  uint32_t wq_size = 0;
  uint32_t wq_mask = 0;
  uint32_t sq_pi = 0;
  uint64_t db_lbu = 0;
};

// Device-shared thread-safe bare-metal Gaudi2 RDMA transport.
// Lazily owned by Device::Impl so arbitrary overlapping Comm instances on the
// same card share ONE ibv_context/ibv_pd/per-port CQ while each QP allocates
// its own dedicated hardware doorbell USR_FIFO (Gaudi2 provides 30 DB FIFOs per
// physical port for max_num_of_wqs=16), eliminating cross-stream FIRST32/SECOND32
// doorbell register clobbering across concurrent time-sliced Comm streams.
// Control-plane calls lock mu_; hot-path WQE/doorbell ops touch only QpLink (lock-free).
class HblTransport {
 public:
  HblTransport() = default;
  ~HblTransport() { (void)close(); }

  HblTransport(const HblTransport&) = delete;
  HblTransport& operator=(const HblTransport&) = delete;

  // Resolves the Gaudi2 InfiniBand device name (e.g. "hbl_0") from an open hlthunk fd.
  static std::string resolve_ib_dev_name(int hlthunk_fd);

  void open(const std::string& ib_dev_name, int core_fd);
  // Returns true iff every non-null CQ/PD/context destroy call returned 0 (or already closed).
  bool close() noexcept;

  uint32_t hw_to_ib_port(uint32_t hw_port) const;

  void create_init_qp(QpLink& out_qp, uint32_t hw_port, uint32_t wq_size = 512u);
  void connect_qp_scaleup(QpLink& ql, uint32_t remote_qpn);
  void destroy_qp(QpLink& ql) noexcept;

 private:
  // Caller must hold mu_.
  bool close_locked() noexcept;
  uint32_t hw_to_ib_port_locked(uint32_t hw_port) const;
  void ensure_port_ready_locked(uint32_t hw_port, uint32_t wq_size);

  mutable std::mutex mu_;
  std::string ib_dev_name_;
  void* ctx_ = nullptr;
  void* pd_ = nullptr;
  uint64_t hw_ports_mask_ = 0;
  uint32_t hw_to_ib_port_[24]{};
  void* port_cq_[24]{};
  uint32_t port_wq_size_[24]{};
  uint64_t configured_hw_ports_mask_ = 0;
};

}  // namespace gaudirt::detail
