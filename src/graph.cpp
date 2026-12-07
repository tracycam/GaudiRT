// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/graph.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <stdexcept>

#include "gaudirt/hw/gaudi2_arc_eng_packets.h"
#include "gaudirt/hw/gaudi2_arc_sched_packets.h"
#include "gaudirt/hw/gaudi2_packets.h"
#include "gaudirt/hw/tpc_regs.h"

namespace gaudirt {

namespace {

// Gaudi2 DCORE0_TPC0 register offsets relative to DCORE0_TPC0_QM_DCCM_BASE (0x4000000).
constexpr uint16_t kTpcCfgBase = 0xB000u;
constexpr uint16_t kTpcQmTensor0Off =
    static_cast<uint16_t>(kTpcCfgBase + offsetof(gaudi2::block_tpc, qm_tensor_0));
constexpr uint16_t kTpcQmDescOff =
    static_cast<uint16_t>(kTpcCfgBase + offsetof(gaudi2::block_tpc, qm));
constexpr uint16_t kTpcCmdOff =
    static_cast<uint16_t>(kTpcCfgBase + offsetof(gaudi2::block_tpc, tpc_cmd));

// MME_CTRL_LO_CMD commit register: agu_in=0x1F | eu=1 | ap=1 | agu_cout=0x3 | copy_and_inc=1
constexpr uint32_t kMmeCommitRegNormal = 0x000003FFu;

static_assert(kTpcQmTensor0Off == 0xB5DCu, "TPC qm_tensor_0 offset mismatch");
static_assert(kTpcQmDescOff == 0xBAE4u, "TPC qm descriptor offset mismatch");
static_assert(sizeof(gaudi2::block_tpc_tensor) == 0x50u,
              "block_tpc_tensor size mismatch");
static_assert(sizeof(tpc_wd_ctxt_t) == 88u, "tpc_wd_ctxt_t size mismatch");
static_assert(sizeof(mme_wd_ctxt_t) == 36u, "mme_wd_ctxt_t size mismatch");

size_t align_up(size_t v, size_t align) {
  return (v + align - 1) & ~(align - 1);
}

// Emits 256B-chunked Engine Command Buffer (ECB) lists matching ARC FW rules.
class EcbWriter {
 public:
  explicit EcbWriter(bool topology_start = true) {
    eng_arc_cmd_list_size_t hdr{};
    hdr.cmd_type = ECB_CMD_LIST_SIZE;
    hdr.yield = 0;
    hdr.topology_start = topology_start ? 1u : 0u;
    hdr.list_size = 0;  // patched on finalize()
    append_raw(&hdr, sizeof(hdr));
  }

  void push(const void* cmd, size_t bytes) {
    if (bytes == 0 || bytes % 4 != 0 || bytes > STATIC_COMPUTE_ECB_LIST_BUFF_SIZE) {
      throw std::invalid_argument("Invalid ECB command size");
    }
    const size_t in_chunk = buf_.size() % STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;
    if (in_chunk != 0 && in_chunk + bytes > STATIC_COMPUTE_ECB_LIST_BUFF_SIZE) {
      pad_to_chunk();
    }
    append_raw(cmd, bytes);
  }

  void push_nop(bool switch_cq, bool yield = false, uint8_t dma_comp = 0,
                uint32_t pad_dwords = 0) {
    eng_arc_cmd_nop_t nop{};
    nop.cmd_type = ECB_CMD_NOP;
    nop.yield = yield ? 1u : 0u;
    nop.dma_completion = dma_comp;
    nop.switch_cq = switch_cq ? 1u : 0u;
    nop.padding = pad_dwords;
    push(&nop, sizeof(nop));
    if (pad_dwords > 0) {
      buf_.insert(buf_.end(), pad_dwords * 4u, 0);
    }
  }

  std::vector<uint8_t> finalize() {
    pad_to_chunk();
    eng_arc_cmd_list_size_t hdr{};
    std::memcpy(&hdr, buf_.data(), sizeof(hdr));
    hdr.list_size = static_cast<uint32_t>(buf_.size());
    std::memcpy(buf_.data(), &hdr, sizeof(hdr));
    return std::move(buf_);
  }

 private:
  void append_raw(const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    buf_.insert(buf_.end(), b, b + n);
  }

  void pad_to_chunk() {
    const size_t rem = buf_.size() % STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;
    if (rem == 0) return;
    const size_t pad_bytes = STATIC_COMPUTE_ECB_LIST_BUFF_SIZE - rem;
    eng_arc_cmd_nop_t nop{};
    nop.cmd_type = ECB_CMD_NOP;
    nop.yield = 0;
    nop.dma_completion = 0;
    nop.switch_cq = 0;
    nop.padding = static_cast<uint32_t>((pad_bytes / 4u) - 1u);
    append_raw(&nop, sizeof(nop));
    if (pad_bytes > sizeof(nop)) {
      buf_.insert(buf_.end(), pad_bytes - sizeof(nop), 0);
    }
  }

  std::vector<uint8_t> buf_;
};

void emit_wreg32(std::vector<uint8_t>& out, uint16_t reg_offset, uint32_t val,
                 bool swtc = false, bool mb = false, bool eb = false) {
  gaudi2::packet_wreg32 pkt{};
  pkt.value = val;
  pkt.reg_offset = reg_offset;
  pkt.opcode = gaudi2::PACKET_WREG_32;
  pkt.eng_barrier = eb ? 1u : 0u;
  pkt.swtc = swtc ? 1u : 0u;
  pkt.msg_barrier = mb ? 1u : 0u;
  const auto* p = reinterpret_cast<const uint8_t*>(&pkt);
  out.insert(out.end(), p, p + sizeof(pkt));
}

void emit_wreg_bulk(std::vector<uint8_t>& out, uint16_t reg_offset,
                    const uint32_t* words, size_t num_dwords,
                    bool swtc = false, bool mb = false, bool eb = false) {
  if (num_dwords == 0 || (num_dwords % 2u) != 0) {
    throw std::invalid_argument("WREG_BULK requires an even number of DWORDs");
  }
  gaudi2::packet_wreg_bulk hdr{};
  std::memset(&hdr, 0, sizeof(hdr));
  hdr.size64 = static_cast<uint32_t>(num_dwords / 2u);
  hdr.reg_offset = reg_offset;
  hdr.opcode = gaudi2::PACKET_WREG_BULK;
  hdr.eng_barrier = eb ? 1u : 0u;
  hdr.swtc = swtc ? 1u : 0u;
  hdr.msg_barrier = mb ? 1u : 0u;
  const auto* hp = reinterpret_cast<const uint8_t*>(&hdr);
  out.insert(out.end(), hp, hp + sizeof(hdr));
  const auto* wp = reinterpret_cast<const uint8_t*>(words);
  out.insert(out.end(), wp, wp + num_dwords * 4u);
}

void emit_nop(std::vector<uint8_t>& out, bool swtc = false, bool mb = false,
              bool eb = false) {
  gaudi2::packet_nop pkt{};
  pkt.reserved = 0;
  pkt.opcode = gaudi2::PACKET_NOP;
  pkt.eng_barrier = eb ? 1u : 0u;
  pkt.swtc = swtc ? 1u : 0u;
  pkt.msg_barrier = mb ? 1u : 0u;
  const auto* p = reinterpret_cast<const uint8_t*>(&pkt);
  out.insert(out.end(), p, p + sizeof(pkt));
}

void emit_tpc_tensor_wregs(std::vector<uint8_t>& out, uint32_t tensor_idx,
                           const TensorDesc& td) {
  gaudi2::block_tpc_tensor hw{};
  std::memset(&hw, 0, sizeof(hw));

  hw.base_addr_low.v = static_cast<uint32_t>(td.addr & 0xFFFFFFFFull);
  hw.base_addr_high.v = static_cast<uint32_t>(td.addr >> 32);
  hw.padding_value.v = td.padding_value;

  const uint32_t nd = std::clamp<uint32_t>(td.ndims, 1u, 5u);
  hw.tensor_config.data_type = static_cast<uint32_t>(td.dtype) & 0xFu;
  hw.tensor_config.valid_dim_mask = (1u << nd) - 1u;
  hw.tensor_config.last_dim = nd - 1u;

  hw.dim_0_size.v = td.dims[0];
  hw.dim_0_stride.v = td.strides[0];
  hw.dim_1_size.v = td.dims[1];
  hw.dim_1_stride.v = td.strides[1];
  hw.dim_2_size.v = td.dims[2];
  hw.dim_2_stride.v = td.strides[2];
  hw.dim_3_size.v = td.dims[3];
  hw.dim_3_stride.v = td.strides[3];
  hw.dim_4_size.v = td.dims[4];
  hw.dim_4_stride.v = td.strides[4];

  const uint16_t base_off = static_cast<uint16_t>(
      kTpcQmTensor0Off + tensor_idx * sizeof(gaudi2::block_tpc_tensor));
  const auto* words = reinterpret_cast<const uint32_t*>(&hw);
  constexpr size_t kNumWords = sizeof(gaudi2::block_tpc_tensor) / 4u;
  for (size_t i = 0; i < kNumWords; ++i) {
    emit_wreg32(out, static_cast<uint16_t>(base_off + i * 4u), words[i]);
  }
}

void encode_virtual_sobs_delta(const SyncToken& wait, SyncToken& prev_waited,
                               uint8_t& bitmap_out, virt_sob_ids_t& ids_out) {
  bitmap_out = 0;
  std::memset(&ids_out, 0, sizeof(ids_out));
  // Gaudi2 ARC firmware (*_arm_monitor) accumulates virt_sob_ids as per-engine
  // deltas from 0 at topology_start. Because each engine's ARC CQ executes in
  // FIFO order, an earlier wait >= target already satisfies any wait <= prev.
  if (wait.tpc_threshold > prev_waited.tpc_threshold) {
    const uint16_t delta =
        static_cast<uint16_t>(wait.tpc_threshold - prev_waited.tpc_threshold);
    bitmap_out |= static_cast<uint8_t>(1u << VIRTUAL_SOB_INDEX_TPC);
    ids_out.tpc.sob_offset = 0;
    ids_out.tpc.threshold = delta;
    prev_waited.tpc_threshold = wait.tpc_threshold;
  }
  if (wait.mme_threshold > prev_waited.mme_threshold) {
    const uint16_t delta =
        static_cast<uint16_t>(wait.mme_threshold - prev_waited.mme_threshold);
    bitmap_out |= static_cast<uint8_t>(1u << VIRTUAL_SOB_INDEX_MME);
    ids_out.mme.sob_pair_id = 0;
    ids_out.mme.threshold = delta;
    prev_waited.mme_threshold = wait.mme_threshold;
  }
  if (wait.edma_threshold > prev_waited.edma_threshold) {
    const uint16_t delta =
        static_cast<uint16_t>(wait.edma_threshold - prev_waited.edma_threshold);
    bitmap_out |= static_cast<uint8_t>(1u << VIRTUAL_SOB_INDEX_EDMA);
    ids_out.edma.sub_soset_id = 0;
    ids_out.edma.threshold = delta;
    prev_waited.edma_threshold = wait.edma_threshold;
  }
}

}  // namespace

TensorDesc TensorDesc::contiguous(uint64_t dev_addr, DType dt,
                                  std::initializer_list<uint32_t> shape) {
  if (shape.size() == 0 || shape.size() > 5) {
    throw std::invalid_argument("TensorDesc rank must be in [1, 5]");
  }
  TensorDesc td;
  td.addr = dev_addr;
  td.dtype = dt;
  td.ndims = static_cast<uint32_t>(shape.size());
  uint32_t stride = 1;
  size_t i = 0;
  for (uint32_t d : shape) {
    td.dims[i] = d;
    td.strides[i] = stride;
    stride *= d;
    ++i;
  }
  return td;
}

SyncToken SyncToken::merge(SyncToken a, SyncToken b) {
  return SyncToken{
      std::max(a.tpc_threshold, b.tpc_threshold),
      std::max(a.mme_threshold, b.mme_threshold),
      std::max(a.edma_threshold, b.edma_threshold),
  };
}

SyncToken GraphBuilder::add_tpc(const TpcKernel& kernel,
                                const std::vector<TensorDesc>& tensors,
                                const TpcLaunchParams& params,
                                SyncToken wait) {
  if (!kernel) {
    throw std::invalid_argument("Invalid TpcKernel");
  }
  if (tensors.size() > 16) {
    throw std::invalid_argument("Gaudi2 TPC supports at most 16 tensors");
  }
  if (params.srfs.size() > 32) {
    throw std::invalid_argument("Gaudi2 TPC supports at most 32 SRFs");
  }

  if (tpc_ops_.size() >= 1023u) {
    throw std::runtime_error("GraphBuilder exceeds 1023 TPC virtual SOB limit");
  }
  TpcOp op;
  op.kernel_addr = kernel.code_addr();
  op.tensors = tensors;
  op.params = params;
  op.params.small_vlm = params.small_vlm || kernel.small_vlm();
  op.wait = wait;
  tpc_ops_.push_back(std::move(op));

  SyncToken out;
  out.tpc_threshold = static_cast<uint16_t>(tpc_ops_.size());
  return out;
}

SyncToken GraphBuilder::add_gemm(const GemmParams& params, SyncToken wait) {
  auto acts = build_gemm_activations(params);
  if (mme_ops_.size() + acts.size() > 8191u) {
    throw std::runtime_error("GraphBuilder exceeds 8191 MME virtual SOB limit");
  }
  for (size_t i = 0; i < acts.size(); ++i) {
    MmeOp op;
    op.pair = acts[i];
    // ARC CQ executes in FIFO order, so waiting on the first activation serializes all
    // activations of this GEMM after `wait`.
    op.wait = (i == 0) ? wait : SyncToken{};
    mme_ops_.push_back(op);
  }
  SyncToken out;
  out.mme_threshold = static_cast<uint16_t>(mme_ops_.size());
  return out;
}

GraphExec GraphBuilder::compile(const Device& dev, Stream& pdma_tx) const {
  if (tpc_ops_.empty() && mme_ops_.empty()) {
    throw std::invalid_argument("Cannot compile an empty GraphBuilder");
  }

  // Shared static QMAN blobs (base[0]) and dynamic WD contexts (base[2]) across MME + TPC.
  std::vector<uint8_t> static_blobs;
  std::vector<uint8_t> dynamic_wds;
  std::vector<uint8_t> combined_ecb;

  GraphExec exec;

  // ---------------------------------------------------------------------------
  // 1. Emit MME ECB lists (Dynamic + Static[MME0] + Static[MME1])
  // ---------------------------------------------------------------------------
  if (!mme_ops_.empty()) {
    EcbWriter mme_dyn(/*topology_start=*/true);
    EcbWriter mme_stat0(/*topology_start=*/true);
    EcbWriter mme_stat1(/*topology_start=*/true);

    // Switch from ARC CQ -> Static CQ so op 0's WREG_BULK runs before commit.
    mme_dyn.push_nop(/*switch_cq=*/true, /*yield=*/false);

    SyncToken mme_prev_wait{};
    for (size_t idx = 0; idx < mme_ops_.size(); ++idx) {
      const MmeOp& op = mme_ops_[idx];
      const uint32_t wd_slot = static_cast<uint32_t>(idx % WD_CTXT_COUNT);

      // Build MME0 and MME1 static QMAN blobs (1 single WREG_BULK with swtc=1, mb=1 each)
      size_t blob_offs[2]{};
      size_t blob_sizes[2]{};
      for (int core = 0; core < 2; ++core) {
        const size_t off = align_up(static_blobs.size(), 8);
        static_blobs.resize(off, 0);
        std::vector<uint8_t> qman;
        qman.reserve(sizeof(gaudi2::packet_wreg_bulk) + sizeof(Gaudi2MmeDesc));
        emit_wreg_bulk(qman, Gaudi2MmeDesc::kBaseRegOffset,
                       op.pair.mme[core].words.data(),
                       Gaudi2MmeDesc::kNumDwords,
                       /*swtc=*/true, /*mb=*/true, /*eb=*/false);
        static_blobs.insert(static_blobs.end(), qman.begin(), qman.end());
        blob_offs[core] = off;
        blob_sizes[core] = qman.size();
      }

      auto push_mme_sdesc = [](EcbWriter& w, uint8_t cpu_idx, size_t sz, size_t off) {
        eng_arc_cmd_static_desc_v2_t sdesc{};
        sdesc.cmd_type = ECB_CMD_STATIC_DESC_V2;
        sdesc.yield = 1;
        sdesc.cpu_index = cpu_idx;
        sdesc.size = static_cast<uint32_t>(sz);
        sdesc.addr_index = 0;
        sdesc.addr_offset = static_cast<uint32_t>(off);
        w.push(&sdesc, sizeof(sdesc));
      };
      push_mme_sdesc(mme_stat0, /*cpu_idx=*/0, blob_sizes[0], blob_offs[0]);
      push_mme_sdesc(mme_stat1, /*cpu_idx=*/1, blob_sizes[1], blob_offs[1]);

      // Build Dynamic mme_wd_ctxt_t
      const size_t wd_off = align_up(dynamic_wds.size(), 4);
      dynamic_wds.resize(wd_off, 0);

      mme_wd_ctxt_t wd{};
      std::memset(&wd, 0, sizeof(wd));
      wd.mme_commit_reg = kMmeCommitRegNormal;
      wd.switch_bit = 1;
      wd.mme_operand = 0;
      wd.sig_inc_value = 1;
      uint8_t vbm = 0;
      encode_virtual_sobs_delta(op.wait, mme_prev_wait, vbm, wd.virt_sob_ids);
      wd.virtual_sob_bitmap = vbm;

      const auto* wdp = reinterpret_cast<const uint8_t*>(&wd);
      dynamic_wds.insert(dynamic_wds.end(), wdp, wdp + sizeof(wd));

      eng_arc_cmd_sched_dma_t sdma{};
      sdma.cmd_type = ECB_CMD_SCHED_DMA;
      sdma.yield = 1;
      sdma.addr_index = 2;
      sdma.size = sizeof(mme_wd_ctxt_t);
      sdma.gc_ctxt_offset = static_cast<uint32_t>(wd_slot * sizeof(mme_wd_ctxt_t));
      sdma.addr_offset = static_cast<uint32_t>(wd_off);
      mme_dyn.push(&sdma, sizeof(sdma));

      eng_arc_cmd_wd_fence_and_exec_t wfe{};
      wfe.cmd_type = ECB_CMD_WD_FENCE_AND_EXE;
      wfe.yield = (idx + 1 == mme_ops_.size()) ? 1u : 0u;
      wfe.dma_completion = 1;
      wfe.wd_ctxt_id = wd_slot;
      wfe.signal_arc = SIGNAL_TO_SYNC_SCHEME_SOB;
      mme_dyn.push(&wfe, sizeof(wfe));
    }

    mme_stat0.push_nop(/*switch_cq=*/true, /*yield=*/false);
    mme_stat1.push_nop(/*switch_cq=*/true, /*yield=*/false);

    auto dyn_bytes = mme_dyn.finalize();
    auto stat0_bytes = mme_stat0.finalize();
    auto stat1_bytes = mme_stat1.finalize();
    if (stat0_bytes.size() != stat1_bytes.size()) {
      throw std::runtime_error("MME0 and MME1 static ECB sizes diverged");
    }

    const size_t mme_ecb_base_off = combined_ecb.size();
    combined_ecb.insert(combined_ecb.end(), dyn_bytes.begin(), dyn_bytes.end());
    combined_ecb.insert(combined_ecb.end(), stat0_bytes.begin(), stat0_bytes.end());
    combined_ecb.insert(combined_ecb.end(), stat1_bytes.begin(), stat1_bytes.end());

    exec.has_mme_ = true;
    exec.num_mme_ops_ = mme_ops_.size();
    exec.mme_dyn_ecb_core_addr_256_ = static_cast<uint32_t>(mme_ecb_base_off >> 8);
    exec.mme_stat_ecb_offset_chunks_ =
        static_cast<uint16_t>(dyn_bytes.size() / STATIC_COMPUTE_ECB_LIST_BUFF_SIZE);
    exec.mme_stat_ecb_eng_offset_chunks_ =
        static_cast<uint16_t>(stat0_bytes.size() / STATIC_COMPUTE_ECB_LIST_BUFF_SIZE);
    exec.mme_single_dynamic_chunk_ =
        (dyn_bytes.size() == DYNAMIC_COMPUTE_ECB_LIST_BUFF_SIZE);
    exec.mme_single_static_chunk_ =
        (stat0_bytes.size() == STATIC_COMPUTE_ECB_LIST_BUFF_SIZE);
    exec.mme_static_ecb_bytes_ = stat0_bytes.size() + stat1_bytes.size();
    exec.mme_dynamic_ecb_bytes_ = dyn_bytes.size();
  }

  // ---------------------------------------------------------------------------
  // 2. Emit TPC ECB lists (Dynamic + Static broadcast to all 24 TPCs)
  // ---------------------------------------------------------------------------
  if (!tpc_ops_.empty()) {
    EcbWriter tpc_stat(/*topology_start=*/true);
    EcbWriter tpc_dyn(/*topology_start=*/true);

    tpc_dyn.push_nop(/*switch_cq=*/true, /*yield=*/false);

    SyncToken tpc_prev_wait{};
    for (size_t idx = 0; idx < tpc_ops_.size(); ++idx) {
      const TpcOp& op = tpc_ops_[idx];
      const uint32_t wd_slot = static_cast<uint32_t>(idx % WD_CTXT_COUNT);

      const size_t blob_off = align_up(static_blobs.size(), 8);
      static_blobs.resize(blob_off, 0);

      std::vector<uint8_t> op_qman;
      for (uint32_t t = 0; t < op.tensors.size(); ++t) {
        emit_tpc_tensor_wregs(op_qman, t, op.tensors[t]);
      }

      // Kernel base address
      // Note: Do NOT touch qm_sync_object.message (0xBADC) here! Under
      // ARC_FW_GAUDI2_SYNC_SCHEME, TPC ARC firmware relies on TPC 1..23 keeping
      // 0xBADC == 0x80000001 (ADD +1) while TPC 0 writes 0x80000009 (ADD +9),
      // summing to +32 on the Virtual SOB written to 0xBAE0 by WD_FENCE_AND_EXE.
      emit_wreg32(op_qman, kTpcQmDescOff + 0x00u,
                  static_cast<uint32_t>(op.kernel_addr & 0xFFFFFFFFull));
      emit_wreg32(op_qman, kTpcQmDescOff + 0x04u,
                  static_cast<uint32_t>(op.kernel_addr >> 32));

      // Kernel config
      gaudi2::tpc_non_tensor_descriptor::reg_kernel_config kcfg{};
      kcfg._raw = 0;
      kcfg.small_vlm = op.params.small_vlm ? 1u : 0u;
      kcfg.aso_evict_l0 = 1u;
      kcfg.num_valid_srfs = 32u;
      kcfg.rd_rate_limit_rst_token = 0x8u;
      kcfg.wr_rate_limit_rst_token = 0x6u;
      kcfg.irf_32bit_compatibility = 0x1u;
      emit_wreg32(op_qman,
                  static_cast<uint16_t>(
                      kTpcQmDescOff +
                      offsetof(gaudi2::block_tpc_non_tensor_descriptor,
                               kernel_config)),
                  kcfg._raw);

      // SRFs
      const uint16_t srf0_off = static_cast<uint16_t>(
          kTpcQmDescOff +
          offsetof(gaudi2::block_tpc_non_tensor_descriptor, srf[0]));
      for (uint32_t s = 0; s < op.params.srfs.size(); ++s) {
        emit_wreg32(op_qman, static_cast<uint16_t>(srf0_off + s * 4u),
                    op.params.srfs[s]);
      }

      // Only write non-shadowed live tpc_cmd on op 0 (when TPC cores are guaranteed idle).
      if (idx == 0 && op.params.invalidate_caches) {
        gaudi2::tpc::reg_tpc_cmd tcmd{};
        tcmd._raw = 0;
        tcmd.icache_invalidate = 1u;
        tcmd.lcache_invalidate = 1u;
        tcmd.tcache_invalidate = 1u;
        emit_wreg32(op_qman, kTpcCmdOff, tcmd._raw);
      }
      emit_nop(op_qman, /*swtc=*/true, /*mb=*/true);

      if (op_qman.size() > 8191) {
        throw std::runtime_error("Single TPC static descriptor exceeds 8191B limit");
      }
      static_blobs.insert(static_blobs.end(), op_qman.begin(), op_qman.end());

      eng_arc_cmd_static_desc_v2_t sdesc{};
      sdesc.cmd_type = ECB_CMD_STATIC_DESC_V2;
      sdesc.yield = 1;
      sdesc.cpu_index = CPU_INDEX_ALL;
      sdesc.size = static_cast<uint32_t>(op_qman.size());
      sdesc.addr_index = 0;
      sdesc.addr_offset = static_cast<uint32_t>(blob_off);
      tpc_stat.push(&sdesc, sizeof(sdesc));

      const size_t wd_off = align_up(dynamic_wds.size(), 4);
      dynamic_wds.resize(wd_off, 0);

      tpc_wd_ctxt_t wd{};
      std::memset(&wd, 0, sizeof(wd));
      for (int d = 0; d < MAX_DIMENSIONS; ++d) {
        wd.ist.base_cord[d] = op.params.base[d];
        wd.ist.grid_size[d] = op.params.grid[d];
        wd.ist.box_size[d] = op.params.box[d];
      }
      wd.shuffle_index = 0;
      wd.switch_bit = 1;
      wd.sig_inc_value = 32;
      uint8_t vbm = 0;
      encode_virtual_sobs_delta(op.wait, tpc_prev_wait, vbm, wd.virt_sob_ids);
      wd.virtual_sob_bitmap = vbm;

      const auto* wdp = reinterpret_cast<const uint8_t*>(&wd);
      dynamic_wds.insert(dynamic_wds.end(), wdp, wdp + sizeof(wd));

      eng_arc_cmd_sched_dma_t sdma{};
      sdma.cmd_type = ECB_CMD_SCHED_DMA;
      sdma.yield = 1;
      sdma.addr_index = 2;
      sdma.size = sizeof(tpc_wd_ctxt_t);
      sdma.gc_ctxt_offset = static_cast<uint32_t>(wd_slot * sizeof(tpc_wd_ctxt_t));
      sdma.addr_offset = static_cast<uint32_t>(wd_off);
      tpc_dyn.push(&sdma, sizeof(sdma));

      eng_arc_cmd_wd_fence_and_exec_t wfe{};
      wfe.cmd_type = ECB_CMD_WD_FENCE_AND_EXE;
      wfe.yield = (idx + 1 == tpc_ops_.size()) ? 1u : 0u;
      wfe.dma_completion = 1;
      wfe.wd_ctxt_id = wd_slot;
      wfe.signal_arc = SIGNAL_TO_SYNC_SCHEME_SOB;
      tpc_dyn.push(&wfe, sizeof(wfe));
    }

    tpc_stat.push_nop(/*switch_cq=*/true, /*yield=*/false);

    auto stat_bytes = tpc_stat.finalize();
    auto dyn_bytes = tpc_dyn.finalize();

    const size_t tpc_ecb_base_off = combined_ecb.size();
    combined_ecb.insert(combined_ecb.end(), dyn_bytes.begin(), dyn_bytes.end());
    combined_ecb.insert(combined_ecb.end(), stat_bytes.begin(), stat_bytes.end());

    exec.has_tpc_ = true;
    exec.num_tpc_ops_ = tpc_ops_.size();
    exec.tpc_dyn_ecb_core_addr_256_ = static_cast<uint32_t>(tpc_ecb_base_off >> 8);
    exec.tpc_stat_ecb_offset_chunks_ =
        static_cast<uint16_t>(dyn_bytes.size() / STATIC_COMPUTE_ECB_LIST_BUFF_SIZE);
    exec.tpc_single_dynamic_chunk_ =
        (dyn_bytes.size() == DYNAMIC_COMPUTE_ECB_LIST_BUFF_SIZE);
    exec.tpc_single_static_chunk_ =
        (stat_bytes.size() == STATIC_COMPUTE_ECB_LIST_BUFF_SIZE);
    exec.tpc_static_ecb_bytes_ = stat_bytes.size();
    exec.tpc_dynamic_ecb_bytes_ = dyn_bytes.size();
  }

  // ---------------------------------------------------------------------------
  // 3. Upload resident descriptors + ECBs once to device memory
  // ---------------------------------------------------------------------------
  const size_t static_blobs_sz = align_up(std::max<size_t>(static_blobs.size(), 256), 256);
  const size_t dynamic_wds_sz = align_up(std::max<size_t>(dynamic_wds.size(), 256), 256);
  const size_t ecb_total = combined_ecb.size();

  exec.static_blobs_buf_ = dev.alloc_hbm(static_blobs_sz, 256);
  exec.dynamic_wd_buf_ = dev.alloc_hbm_shared(dynamic_wds_sz, 256);
  exec.ecb_buf_ = dev.alloc_hbm_shared(ecb_total, 256);

  auto upload = [&](const void* src, size_t len, size_t alloc_sz, uint64_t dst) {
    auto stage = dev.alloc_host_pinned(alloc_sz);
    std::memset(stage.host_ptr, 0, alloc_sz);
    std::memcpy(stage.host_ptr, src, len);
    pdma_tx.pdma_copy(stage.dev_addr, dst, static_cast<uint32_t>(alloc_sz),
                      PDMA_DIR_HOST2DEV, SCAL_PDMA_TX_DATA_GROUP);
    pdma_tx.sync();
  };

  upload(static_blobs.data(), static_blobs.size(), static_blobs_sz,
         exec.static_blobs_buf_.dev_addr);
  upload(dynamic_wds.data(), dynamic_wds.size(), dynamic_wds_sz,
         exec.dynamic_wd_buf_.dev_addr);
  upload(combined_ecb.data(), combined_ecb.size(), ecb_total,
         exec.ecb_buf_.dev_addr);

  // Relocate relative ECB chunk offsets into hbm_shared ARC core_addr_256 space.
  const uint32_t ecb_base_256 = exec.ecb_buf_.core_addr >> 8;
  if (exec.has_mme_) exec.mme_dyn_ecb_core_addr_256_ += ecb_base_256;
  if (exec.has_tpc_) exec.tpc_dyn_ecb_core_addr_256_ += ecb_base_256;
  exec.barrier_target_all_ = dev.props().barrier_target_all;
  return exec;
}

uint64_t GraphExec::launch(Stream& compute_stream) const {
  // 1. UPDATE_RECIPE_BASE_V2 (base[0] = static_blobs, base[2] = dynamic_wds)
  struct alignas(4) UpdateBase2Cmd {
    sched_arc_cmd_update_recipe_base_v2_t hdr;
    uint64_t addrs[2];
  } __attribute__((packed));

  UpdateBase2Cmd upd{};
  upd.hdr.opcode = SCHED_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2;
  upd.hdr.num_recipe_addrs = 2;
  upd.hdr.recipe_base_index0 = 0;
  upd.hdr.recipe_base_index1 = 2;
  uint32_t ng = 0;
  if (has_mme_) upd.hdr.engine_group_type[ng++] = SCAL_MME_COMPUTE_GROUP;
  if (has_tpc_) upd.hdr.engine_group_type[ng++] = SCAL_TPC_COMPUTE_GROUP;
  upd.hdr.num_engine_group_type = ng;
  upd.addrs[0] = static_blobs_buf_.dev_addr;
  upd.addrs[1] = dynamic_wd_buf_.dev_addr;
  compute_stream.push_cmd(&upd, sizeof(upd));

  // 2. ALLOC_BARRIER_V2 (allocate + release SO set atomically for this graph step)
  sched_arc_cmd_alloc_barrier_v2_t ab{};
  ab.opcode = SCHED_COMPUTE_ARC_CMD_ALLOC_BARRIER_V2;
  ab.comp_group_index = compute_stream.cg_index_in_sched();
  ab.target_value =
      barrier_target_all_ + compute_stream.cg_force_order_inc();
  ab.allocate_so_set = 1;
  ab.rel_so_set = 1;
  ab.b2b_exec_with_no_fence = 0;
  ab.num_engine_group_type = 4;
  ab.engine_group_type[0] = SCAL_MME_COMPUTE_GROUP;
  ab.engine_group_type[1] = SCAL_TPC_COMPUTE_GROUP;
  ab.engine_group_type[2] = SCAL_EDMA_COMPUTE_GROUP;
  ab.engine_group_type[3] = SCAL_RTR_COMPUTE_GROUP;
  compute_stream.push_cmd(&ab, sizeof(ab));

  // 3. DISPATCH_COMPUTE_ECB_LIST_V3 (MME and/or TPC — synchronized on-chip via Virtual SOB)
  if (has_mme_) {
    sched_arc_cmd_dispatch_compute_ecb_list_t disp{};
    disp.opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_COMPUTE_ECB_LIST_V3;
    disp.cmpt_stream_index = 0;
    disp.use_gc_nop = 0;
    disp.engine_group_type = SCAL_MME_COMPUTE_GROUP;
    disp.single_static_chunk = mme_single_static_chunk_ ? 1u : 0u;
    disp.single_dynamic_chunk = mme_single_dynamic_chunk_ ? 1u : 0u;
    disp.static_ecb_list_offset = mme_stat_ecb_offset_chunks_;
    disp.static_ecb_list_eng_offset = mme_stat_ecb_eng_offset_chunks_;
    disp.dynamic_ecb_list_addr_256 = mme_dyn_ecb_core_addr_256_;
    compute_stream.push_cmd(&disp, sizeof(disp));
  }
  if (has_tpc_) {
    sched_arc_cmd_dispatch_compute_ecb_list_t disp{};
    disp.opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_COMPUTE_ECB_LIST_V3;
    disp.cmpt_stream_index = 0;
    disp.use_gc_nop = 0;
    disp.engine_group_type = SCAL_TPC_COMPUTE_GROUP;
    disp.single_static_chunk = tpc_single_static_chunk_ ? 1u : 0u;
    disp.single_dynamic_chunk = tpc_single_dynamic_chunk_ ? 1u : 0u;
    disp.static_ecb_list_offset = tpc_stat_ecb_offset_chunks_;
    disp.static_ecb_list_eng_offset = 0;
    disp.dynamic_ecb_list_addr_256 = tpc_dyn_ecb_core_addr_256_;
    compute_stream.push_cmd(&disp, sizeof(disp));
  }

  // 4. DISPATCH_BARRIER (signals completion group once all engines finish)
  sched_arc_cmd_dispatch_barrier_t db{};
  db.opcode = SCHED_COMPUTE_ARC_CMD_DISPATCH_BARRIER;
  db.watch_dog_sig_value = 0;
  db.num_engine_group_type = 4;
  db.engine_group_type[0] = SCAL_MME_COMPUTE_GROUP;
  db.engine_group_type[1] = SCAL_TPC_COMPUTE_GROUP;
  db.engine_group_type[2] = SCAL_EDMA_COMPUTE_GROUP;
  db.engine_group_type[3] = SCAL_RTR_COMPUTE_GROUP;
  compute_stream.push_cmd(&db, sizeof(db));

  const uint64_t target = compute_stream.bump_target(1);
  compute_stream.submit();
  return target;
}

}  // namespace gaudirt
