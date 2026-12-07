// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "gaudirt/device.hpp"
#include "gaudirt/mme_desc.hpp"
#include "gaudirt/stream.hpp"
#include "gaudirt/tpc_elf.hpp"

namespace gaudirt {

// Hardware-level tensor descriptor for TPC (points to HBM OR 48 MiB SRAM!).
struct TensorDesc {
  uint64_t addr = 0;
  DType dtype = DType::FP32;
  uint32_t ndims = 1;
  std::array<uint32_t, 5> dims{1, 1, 1, 1, 1};
  std::array<uint32_t, 5> strides{1, 1, 1, 1, 1};  // in elements!
  uint32_t padding_value = 0;

  // Row-major helper: dims[0] is fastest-varying (contiguous) dimension.
  static TensorDesc contiguous(uint64_t dev_addr, DType dt,
                               std::initializer_list<uint32_t> shape);
};

// Hardware Virtual SOB dependency token returned by every op added to a Graph.
// Works symmetrically across TPC <-> MME <-> EDMA with zero host roundtrip.
struct SyncToken {
  uint16_t tpc_threshold = 0;   // multiples of 32 (1 per TPC op)
  uint16_t mme_threshold = 0;   // 1 per MME activation
  uint16_t edma_threshold = 0;  // 1 per EDMA op

  bool empty() const {
    return tpc_threshold == 0 && mme_threshold == 0 && edma_threshold == 0;
  }
  static SyncToken merge(SyncToken a, SyncToken b);
};

struct TpcLaunchParams {
  std::array<uint32_t, 5> grid{1, 1, 1, 1, 1};
  std::array<uint32_t, 5> box{1, 1, 1, 1, 1};
  std::array<uint32_t, 5> base{0, 0, 0, 0, 0};
  std::vector<uint32_t> srfs;  // up to 32 scalar registers
  bool small_vlm = false;
  bool invalidate_caches = true;
};

// Compiled bare-metal GraphExec (exact Gaudi2 analogue of cudaGraphExec_t).
// One single launch() submits the entire multi-engine (MME + 24xTPC), 48 MiB SRAM-resident
// Virtual SOB DAG onto the chip via CCB in <1 us.
class GraphExec {
 public:
  GraphExec() = default;
  GraphExec(GraphExec&&) noexcept = default;
  GraphExec& operator=(GraphExec&&) noexcept = default;

  // Submit entire compiled graph onto a compute stream (e.g. compute0).
  // Returns the completion target for wait_target() / sync().
  uint64_t launch(Stream& compute_stream) const;

  size_t num_tpc_ops() const { return num_tpc_ops_; }
  size_t num_mme_ops() const { return num_mme_ops_; }
  size_t static_ecb_bytes() const { return tpc_static_ecb_bytes_ + mme_static_ecb_bytes_; }
  size_t dynamic_ecb_bytes() const { return tpc_dynamic_ecb_bytes_ + mme_dynamic_ecb_bytes_; }

 private:
  friend class GraphBuilder;

  HbmBuffer static_blobs_buf_;   // HBM buffer for MME + TPC static QMAN blobs (base[0])
  HbmBuffer dynamic_wd_buf_;     // hbm_shared buffer for MME + TPC WD contexts (base[2])
  HbmBuffer ecb_buf_;            // hbm_shared buffer for all ECB lists

  // MME ECB dispatch metadata (when has_mme_ == true)
  bool has_mme_ = false;
  uint32_t mme_dyn_ecb_core_addr_256_ = 0;
  uint16_t mme_stat_ecb_offset_chunks_ = 0;
  uint16_t mme_stat_ecb_eng_offset_chunks_ = 0;
  bool mme_single_static_chunk_ = true;
  bool mme_single_dynamic_chunk_ = true;
  size_t num_mme_ops_ = 0;
  size_t mme_static_ecb_bytes_ = 0;
  size_t mme_dynamic_ecb_bytes_ = 0;

  // TPC ECB dispatch metadata (when has_tpc_ == true)
  bool has_tpc_ = false;
  uint32_t tpc_dyn_ecb_core_addr_256_ = 0;
  uint16_t tpc_stat_ecb_offset_chunks_ = 0;
  bool tpc_single_static_chunk_ = true;
  bool tpc_single_dynamic_chunk_ = true;
  size_t num_tpc_ops_ = 0;
  size_t tpc_static_ecb_bytes_ = 0;
  size_t tpc_dynamic_ecb_bytes_ = 0;

  uint32_t barrier_target_all_ = 0;
};

// Clean declarative DAG builder emitting native Gaudi2 MME + TPC ECB + Virtual SOB chains.
// ZERO libSynapse.so, ZERO libSynapseMme.so, ZERO black-box HBM spills.
class GraphBuilder {
 public:
  GraphBuilder() = default;

  // Add a 24xTPC kernel node. Tensors may reside in HBM or explicit 48 MiB SRAM.
  SyncToken add_tpc(const TpcKernel& kernel,
                    const std::vector<TensorDesc>& tensors,
                    const TpcLaunchParams& params,
                    SyncToken wait = {});

  // Add a bare-metal MME GEMM node (BF16 / FP8 / FP16 / FP32) across both MME units.
  // Operands and outputs may reside in HBM or explicit 48 MiB SRAM!
  SyncToken add_gemm(const GemmParams& params, SyncToken wait = {});

  // Compile into an immutable resident GraphExec (uploads descriptors once via PDMA).
  GraphExec compile(const Device& dev, Stream& pdma_tx) const;

 private:
  struct TpcOp {
    uint64_t kernel_addr = 0;
    std::vector<TensorDesc> tensors;
    TpcLaunchParams params;
    SyncToken wait;
  };

  struct MmeOp {
    MmeActivationPair pair;
    SyncToken wait;
  };

  std::vector<TpcOp> tpc_ops_;
  std::vector<MmeOp> mme_ops_;
};

}  // namespace gaudirt
