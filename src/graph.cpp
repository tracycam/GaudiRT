// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/graph.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "comm/comm_protocol.hpp"
#include "hw/dma_core_regs.h"
#include "hw/gaudi2_arc_eng_packets.h"
#include "hw/gaudi2_arc_sched_packets.h"
#include "hw/gaudi2_packets.h"
#include "hw/mme_regs.hpp"
#include "hw/tpc_regs.h"
#include "internal.hpp"
#include "sram_promote.hpp"
#include "static_pred_plan.hpp"
#include "tpc_launch_validate.hpp"
#include "tpc_tensor_validate.hpp"

namespace gaudirt {

namespace {

// Gaudi2 DCORE0_TPC0 register offsets relative to DCORE0_TPC0_QM_DCCM_BASE (0x4000000).
constexpr uint16_t kTpcCfgBase = 0xB000u;
constexpr uint16_t kTpcQmTensor0Off =
    static_cast<uint16_t>(kTpcCfgBase + offsetof(gaudi2::block_tpc, qm_tensor_0));
constexpr uint16_t kTpcQmSyncObjOff =
    static_cast<uint16_t>(kTpcCfgBase + offsetof(gaudi2::block_tpc, qm_sync_object));
constexpr uint16_t kTpcQmDescOff =
    static_cast<uint16_t>(kTpcCfgBase + offsetof(gaudi2::block_tpc, qm));
constexpr uint16_t kTpcCmdOff =
    static_cast<uint16_t>(kTpcCfgBase + offsetof(gaudi2::block_tpc, tpc_cmd));
constexpr uint16_t kTpcExecuteOff =
    static_cast<uint16_t>(kTpcCfgBase + offsetof(gaudi2::block_tpc, tpc_execute));

// MME Static-CQ commit register & sync_object descriptor word offset.
constexpr uint16_t kMmeCommitOff = 0xB004u;
constexpr size_t kMmeSyncObjWordIdx = offsetof(hw::MmeDescRegs, sync_object) / 4u;

// Gaudi2 EDMA DMA_CORE_CTX LBW register offsets (relative to apb_dma_lbw_base = 0xB000).
constexpr uint16_t kEdmaCfgBase = 0xB000u;
constexpr uint16_t kEdmaAxuserWrRedOff =
    static_cast<uint16_t>(kEdmaCfgBase +
                          offsetof(gaudi2::block_dma_core, ctx_axuser) +
                          offsetof(gaudi2::block_axuser, hb_wr_reduction));
constexpr uint16_t kEdmaCtxOff =
    static_cast<uint16_t>(kEdmaCfgBase + offsetof(gaudi2::block_dma_core, ctx));
constexpr uint16_t kEdmaTeNumrowsOff =
    static_cast<uint16_t>(kEdmaCtxOff + offsetof(gaudi2::block_dma_core_ctx, te_numrows));
constexpr uint16_t kEdmaSrcBaseLoOff =
    static_cast<uint16_t>(kEdmaCtxOff + offsetof(gaudi2::block_dma_core_ctx, src_base_lo));
constexpr uint16_t kEdmaDstTsize0Off =
    static_cast<uint16_t>(kEdmaCtxOff + offsetof(gaudi2::block_dma_core_ctx, dst_tsize_0));

// Gaudi2 Sync Manager SOB ADD +1 payload & CFG/LBW upper-32b address (0x1000007F_FCxxxxxx).
// EDMA ARC FW only patches wr_comp_addr_lo (0xB8C0); static blob must preserve wr_comp_addr_hi.
constexpr uint32_t kGaudi2CfgAddrHi = 0x1000007Fu;
constexpr uint32_t kGaudi2SobAdd1   = 0x80000001u;

// MME_CTRL_LO_CMD commit register: agu_in=0x1F | eu=1 | ap=1 | agu_cout=0x3 | copy_and_inc=1
constexpr uint32_t kMmeCommitRegNormal = 0x000003FFu;

static_assert(kTpcQmTensor0Off == 0xB5DCu, "TPC qm_tensor_0 offset mismatch");
static_assert(kTpcQmSyncObjOff == 0xBADCu, "TPC qm_sync_object offset mismatch");
static_assert(kTpcQmDescOff == 0xBAE4u, "TPC qm descriptor offset mismatch");
static_assert(kMmeSyncObjWordIdx == 80u, "MME sync_object word index mismatch");
static_assert(offsetof(gaudi2::packet_load_and_exe, src_addr) == 8u,
              "packet_load_and_exe src_addr offset mismatch");
static_assert(sizeof(gaudi2::packet_load_and_exe) == 16u, "packet_load_and_exe size mismatch");
static_assert(sizeof(gaudi2::packet_msg_long) == 16u, "packet_msg_long size mismatch");
static_assert(4u + detail::kStaticNumTpcCores * sizeof(eng_arc_cmd_static_desc_v2_t) +
                  sizeof(eng_arc_cmd_nop_t) <=
              STATIC_COMPUTE_ECB_LIST_BUFF_SIZE,
              "All 24 TPC Static-CQ ECB descriptors must fit in one 256B chunk");
static_assert(kEdmaAxuserWrRedOff == 0xB810u, "EDMA ctx_axuser.hb_wr_reduction offset mismatch");
static_assert(kEdmaCtxOff == 0xB860u, "EDMA dma_core_ctx offset mismatch");
static_assert(kEdmaTeNumrowsOff == 0xB868u, "EDMA te_numrows offset mismatch");
static_assert(kEdmaSrcBaseLoOff == 0xB8D8u, "EDMA src_base_lo offset mismatch");
static_assert(kEdmaDstTsize0Off == 0xB8E8u, "EDMA dst_tsize_0 offset mismatch");
static_assert((kEdmaSrcBaseLoOff - kEdmaTeNumrowsOff) == 28u * 4u,
              "EDMA static ctx window [0xB868..0xB8D8) must be 28 DWORDs (14 QWORDs)");
static_assert(offsetof(gaudi2::block_dma_core_ctx, dst_base_hi) -
                  offsetof(gaudi2::block_dma_core_ctx, src_base_lo) == 12u,
              "EDMA src/dst base registers must be 4 contiguous DWORDs");
static_assert(sizeof(gaudi2::block_tpc_tensor) == 0x50u,
              "block_tpc_tensor size mismatch");
static_assert(sizeof(tpc_wd_ctxt_t) == 88u, "tpc_wd_ctxt_t size mismatch");
static_assert(sizeof(mme_wd_ctxt_t) == 36u, "mme_wd_ctxt_t size mismatch");
static_assert(sizeof(edma_wd_ctxt_t) == 196u, "edma_wd_ctxt_t size mismatch");

size_t align_up(size_t v, size_t align) {
  return detail::checked_align_up_sz(v, align);
}

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------
std::atomic<uint64_t> g_next_graph_id{1};
std::atomic<graph_pass::GraphTpcFusionPassFn> g_tpc_fusion_pass{nullptr};

// -----------------------------------------------------------------------------
// ECB & QMAN Binary Emitters
// -----------------------------------------------------------------------------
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
    if (pad_dwords > 0x7FFFFFu) {
      throw std::overflow_error("EcbWriter::push_nop: padding exceeds 23-bit hardware bitfield");
    }
    nop.padding = pad_dwords;
    push(&nop, sizeof(nop));
    if (pad_dwords > 0) {
      buf_.insert(buf_.end(), pad_dwords * 4u, 0);
    }
  }

  std::vector<uint8_t> finalize() {
    pad_to_chunk();
    if (buf_.size() > 0xFFFFFFu) {
      throw std::overflow_error("EcbWriter::finalize: list_size exceeds 24-bit hardware bitfield");
    }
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
    nop.padding = static_cast<uint32_t>((pad_bytes / 4u) - 1u);
    append_raw(&nop, sizeof(nop));
    if (pad_bytes > sizeof(nop)) {
      buf_.insert(buf_.end(), pad_bytes - sizeof(nop), 0);
    }
  }

  std::vector<uint8_t> buf_;
};

// Returns byte offset of the 32-bit `value` field inside `out`.
size_t emit_wreg32(std::vector<uint8_t>& out, uint16_t reg_offset, uint32_t val,
                   bool swtc = false, bool mb = false, bool eb = false,
                   uint8_t pred = 0u) {
  const size_t val_off = out.size() + offsetof(gaudi2::packet_wreg32, value);
  gaudi2::packet_wreg32 pkt{};
  pkt.value = val;
  pkt.pred = pred & 0x1Fu;
  pkt.reg_offset = reg_offset;
  pkt.opcode = gaudi2::PACKET_WREG_32;
  pkt.eng_barrier = eb ? 1u : 0u;
  pkt.swtc = swtc ? 1u : 0u;
  pkt.msg_barrier = mb ? 1u : 0u;
  const auto* p = reinterpret_cast<const uint8_t*>(&pkt);
  out.insert(out.end(), p, p + sizeof(pkt));
  return val_off;
}

// Returns byte offset of `words[0]` inside `out`.
size_t emit_wreg_bulk(std::vector<uint8_t>& out, uint16_t reg_offset,
                      const uint32_t* words, size_t num_dwords,
                      bool swtc = false, bool mb = false, bool eb = false,
                      uint8_t pred = 0u) {
  if (num_dwords == 0 || (num_dwords % 2u) != 0) {
    throw std::invalid_argument("WREG_BULK requires an even number of DWORDs");
  }
  gaudi2::packet_wreg_bulk hdr{};
  std::memset(&hdr, 0, sizeof(hdr));
  hdr.size64 = static_cast<uint32_t>(num_dwords / 2u);
  hdr.pred = pred & 0x1Fu;
  hdr.reg_offset = reg_offset;
  hdr.opcode = gaudi2::PACKET_WREG_BULK;
  hdr.eng_barrier = eb ? 1u : 0u;
  hdr.swtc = swtc ? 1u : 0u;
  hdr.msg_barrier = mb ? 1u : 0u;
  const auto* hp = reinterpret_cast<const uint8_t*>(&hdr);
  out.insert(out.end(), hp, hp + sizeof(hdr));
  const size_t payload_off = out.size();
  const auto* wp = reinterpret_cast<const uint8_t*>(words);
  out.insert(out.end(), wp, wp + num_dwords * 4u);
  return payload_off;
}

void emit_wregs_pred(std::vector<uint8_t>& out, uint16_t reg_offset,
                     const uint32_t* words, size_t count,
                     uint8_t pred = 0u, bool first_eb = false) {
  size_t i = 0u;
  if ((reg_offset & 7u) == 4u && count >= 3u) {
    emit_wreg32(out, reg_offset, words[0], /*swtc=*/false, /*mb=*/true, first_eb, pred);
    i = 1u;
    first_eb = false;
  }
  if (((reg_offset + i * 4u) & 7u) == 0u && (count - i) >= 2u) {
    const size_t pairs = (count - i) / 2u;
    emit_wreg_bulk(out, static_cast<uint16_t>(reg_offset + i * 4u),
                   words + i, pairs * 2u, /*swtc=*/false, /*mb=*/true, first_eb, pred);
    i += pairs * 2u;
    first_eb = false;
  }
  for (; i < count; ++i) {
    emit_wreg32(out, static_cast<uint16_t>(reg_offset + i * 4u), words[i],
                /*swtc=*/false, /*mb=*/true, (i == 0u && first_eb), pred);
  }
}

// Returns byte offset of the 64-bit `src_addr` field inside `out` (lo = ret, hi = ret + 4).
size_t emit_load_pred(std::vector<uint8_t>& out, uint64_t pred_line_va) {
  const size_t addr_off = out.size() + offsetof(gaudi2::packet_load_and_exe, src_addr);
  gaudi2::packet_load_and_exe pkt{};
  std::memset(&pkt, 0, sizeof(pkt));
  pkt.dst = 0u;   // 0 = QMAN 32-bit predicate register file
  pkt.pmap = 0u;
  pkt.load = 1u;
  pkt.exe = 0u;   // load predicates only
  pkt.etype = 0u;
  pkt.pred = 0u;  // unconditional load
  pkt.opcode = gaudi2::PACKET_LOAD_AND_EXE;
  pkt.eng_barrier = 0u;
  pkt.swtc = 0u;
  pkt.msg_barrier = 1u;
  pkt.src_addr = pred_line_va;
  const auto* p = reinterpret_cast<const uint8_t*>(&pkt);
  out.insert(out.end(), p, p + sizeof(pkt));
  return addr_off;
}

void emit_msg_long(std::vector<uint8_t>& out, uint64_t addr64, uint32_t value,
                   uint8_t pred = 0u, bool eb = true, bool mb = true) {
  gaudi2::packet_msg_long pkt{};
  std::memset(&pkt, 0, sizeof(pkt));
  pkt.value = value;
  pkt.pred = pred & 0x1Fu;
  pkt.op = 0u;
  pkt.opcode = gaudi2::PACKET_MSG_LONG;
  pkt.eng_barrier = eb ? 1u : 0u;
  pkt.swtc = 0u;
  pkt.msg_barrier = mb ? 1u : 0u;
  pkt.addr = addr64;
  const auto* p = reinterpret_cast<const uint8_t*>(&pkt);
  out.insert(out.end(), p, p + sizeof(pkt));
}

void emit_fence3(std::vector<uint8_t>& out, uint8_t pred = 0u, bool eb = false, bool mb = true) {
  gaudi2::packet_fence pkt{};
  std::memset(&pkt, 0, sizeof(pkt));
  pkt.dec_val = 1u;
  pkt.target_val = 1u;
  pkt.id = Device::Impl::StaticCqResource::kQmanFenceId;
  pkt.pred = pred & 0x1Fu;
  pkt.opcode = gaudi2::PACKET_FENCE;
  pkt.eng_barrier = eb ? 1u : 0u;
  pkt.swtc = 0u;
  pkt.msg_barrier = mb ? 1u : 0u;
  const auto* p = reinterpret_cast<const uint8_t*>(&pkt);
  out.insert(out.end(), p, p + sizeof(pkt));
}

void emit_inline_mon_wait(std::vector<uint8_t>& out,
                          const detail::MonRef& engine_mon,
                          const detail::SobRef& pipe_sobs,
                          const detail::InlineSobWait& w,
                          uint8_t pred) {
  const uint32_t so_idx = pipe_sobs.so_idx + w.sob_slot;
  const uint64_t arm_addr = detail::sm_mon_arm(engine_mon.sm_base, engine_mon.mon_idx);
  const uint32_t arm_val = detail::encode_mon_arm_ge(so_idx, w.target);
  emit_msg_long(out, arm_addr, arm_val, pred, /*eb=*/false, /*mb=*/true);
  emit_fence3(out, pred, /*eb=*/false, /*mb=*/true);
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
                           const TensorDesc& td, size_t blob_base_off,
                           std::vector<AddrPatchTarget>& patches) {
  gaudi2::block_tpc_tensor hw{};
  std::memset(&hw, 0, sizeof(hw));

  hw.base_addr_low.v = static_cast<uint32_t>(td.addr.addr & 0xFFFFFFFFull);
  hw.base_addr_high.v = static_cast<uint32_t>(td.addr.addr >> 32);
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

  size_t lo_off = 0, hi_off = 0;
  for (size_t i = 0; i < kNumWords; ++i) {
    const size_t w_off =
        emit_wreg32(out, static_cast<uint16_t>(base_off + i * 4u), words[i]);
    if (i == 0) lo_off = blob_base_off + w_off;
    if (i == 1) hi_off = blob_base_off + w_off;
  }
  if (td.addr.is_patched()) {
    patches.push_back(AddrPatchTarget{
        td.addr.patch_id, td.addr.patch_offset, lo_off, hi_off,
        detail::PatchBlobKind::Tpc,
        detail::validate_tpc_tensor_desc(td)});
  }
}

size_t encode_virtual_sobs_delta(const detail::OpStamp& wait,
                                 detail::OpStamp& prev_waited,
                                 uint8_t& bitmap_out, virt_sob_ids_t& ids_out) {
  bitmap_out = 0;
  std::memset(&ids_out, 0, sizeof(ids_out));
  size_t waits = 0;
  // Gaudi2 ARC firmware (*_arm_monitor) accumulates virt_sob_ids as per-engine
  // deltas from 0 at topology_start. Because each engine's ARC CQ runs in FIFO
  // order, an earlier wait >= target already satisfies any wait <= prev.
  if (wait.tpc > prev_waited.tpc) {
    const uint16_t delta = static_cast<uint16_t>(wait.tpc - prev_waited.tpc);
    bitmap_out |= static_cast<uint8_t>(1u << VIRTUAL_SOB_INDEX_TPC);
    ids_out.tpc.sob_offset = 0;
    ids_out.tpc.threshold = delta;
    prev_waited.tpc = wait.tpc;
    ++waits;
  }
  if (wait.mme > prev_waited.mme) {
    const uint16_t delta = static_cast<uint16_t>(wait.mme - prev_waited.mme);
    bitmap_out |= static_cast<uint8_t>(1u << VIRTUAL_SOB_INDEX_MME);
    ids_out.mme.sob_pair_id = 0;
    ids_out.mme.threshold = delta;
    prev_waited.mme = wait.mme;
    ++waits;
  }
  if (wait.edma > prev_waited.edma) {
    const uint16_t delta = static_cast<uint16_t>(wait.edma - prev_waited.edma);
    bitmap_out |= static_cast<uint8_t>(1u << VIRTUAL_SOB_INDEX_EDMA);
    ids_out.edma.sub_soset_id = 0;
    ids_out.edma.threshold = delta;
    prev_waited.edma = wait.edma;
    ++waits;
  }
  return waits;
}

struct MmeOpRec {
  MmeActivationPair pair;
  detail::OpStamp wait;
  AddrRef addr_a;
  AddrRef addr_b;
  AddrRef addr_c;
  size_t a_span_bytes = 0;
  size_t b_span_bytes = 0;
  size_t c_span_bytes = 0;
  bool accumulate = false;
  bool is_gemm_head = false;
  uint64_t bf16_flops = 0;
  uint64_t fp16_flops = 0;
  uint64_t fp8_flops = 0;
  bool flops_valid = true;
  uint64_t a_bytes = 0;
  uint64_t b_bytes = 0;
  uint64_t c_bytes = 0;
  bool hbm_valid = true;
};

void populate_mme_work_fields(MmeOpRec& rec, const GemmParams& params) noexcept {
  rec.is_gemm_head = true;
  const detail::HwWorkMetrics w = detail::compute_gemm_work(params, 0ull, 0ull);
  rec.bf16_flops = w.bf16_flops;
  rec.fp16_flops = w.fp16_flops;
  rec.fp8_flops = w.fp8_flops;
  rec.flops_valid = (w.unknown_dtype_mme_ops == 0u);
  uint64_t a = 0ull, b = 0ull, c = 0ull;
  if (detail::compute_gemm_operand_bytes(params, a, b, c)) {
    rec.a_bytes = a;
    rec.b_bytes = b;
    rec.c_bytes = c;
    rec.hbm_valid = true;
  } else {
    rec.a_bytes = rec.b_bytes = rec.c_bytes = 0ull;
    rec.hbm_valid = false;
  }
}

struct TpcOpRec {
  uint64_t kernel_addr = 0;
  std::vector<TensorDesc> tensors;
  TpcLaunchParams params;
  detail::OpStamp wait;
};

struct EdmaOpRec {
  detail::EdmaOpPlan plan;
  detail::OpStamp wait;
  uint32_t edma_bytes_patch_id = 0;
  uint32_t edma_bytes_max = 0;
  size_t full_src_span = 0;
  size_t full_dst_span = 0;
};

uint64_t read_desc_u64(const Gaudi2MmeDesc& d, size_t word_idx) {
  return static_cast<uint64_t>(d.words[word_idx]) |
         (static_cast<uint64_t>(d.words[word_idx + 1]) << 32);
}

void add_desc_u64_inplace(Gaudi2MmeDesc& d, size_t word_idx, uint64_t delta) noexcept {
  const uint64_t v = read_desc_u64(d, word_idx) + delta;
  d.words[word_idx] = static_cast<uint32_t>(v & 0xFFFFFFFFull);
  d.words[word_idx + 1u] = static_cast<uint32_t>(v >> 32);
}

PackedGraph pack_ops(const std::vector<MmeOpRec>& mme_ops,
                     const std::vector<TpcOpRec>& tpc_ops,
                     const std::vector<EdmaOpRec>& edma_ops,
                     uint64_t sram_base = 0,
                     uint64_t sram_size = 0) {
  PackedGraph out{};
  auto add_hbm_operand_checked = [&](const AddrRef& ref, uint64_t nbytes,
                                     detail::HbmEngine eng,
                                     uint64_t& dst_bytes,
                                     uint64_t& unk_ops,
                                     detail::PatchedWorkPlan& plan) -> bool {
    if (ref.is_patched()) {
      uint64_t sum = 0ull;
      if (!detail::checked_add_u64_val(dst_bytes, nbytes, sum)) {
        unk_ops += 1u;
        return false;
      }
      dst_bytes = sum;
      plan.flat_terms.push_back(detail::PatchedHbmTerm{
          ref.patch_id, ref.patch_offset, nbytes, eng, false});
    } else if (!detail::is_sram_ref(ref, sram_base, sram_size)) {
      uint64_t sum = 0ull;
      if (!detail::checked_add_u64_val(dst_bytes, nbytes, sum)) {
        unk_ops += 1u;
        return false;
      }
      dst_bytes = sum;
    }
    return true;
  };
  for (const auto& op : mme_ops) {
    if (!op.is_gemm_head) continue;
    if (op.flops_valid) {
      out.work.known_mme_ops += 1u;
      out.work.bf16_flops += op.bf16_flops;
      out.work.fp16_flops += op.fp16_flops;
      out.work.fp8_flops += op.fp8_flops;
    } else {
      out.work.unknown_dtype_mme_ops += 1u;
    }
    if (op.hbm_valid) {
      const bool ok =
          add_hbm_operand_checked(op.addr_a, op.a_bytes, detail::HbmEngine::Mme,
                                  out.work.mme_hbm_bytes, out.work.unknown_hbm_ops, out.patched_work) &&
          add_hbm_operand_checked(op.addr_b, op.b_bytes, detail::HbmEngine::Mme,
                                  out.work.mme_hbm_bytes, out.work.unknown_hbm_ops, out.patched_work) &&
          add_hbm_operand_checked(op.addr_c, op.c_bytes, detail::HbmEngine::Mme,
                                  out.work.mme_hbm_bytes, out.work.unknown_hbm_ops, out.patched_work);
      if (ok) out.work.known_hbm_ops += 1u;
    } else {
      out.work.unknown_hbm_ops += 1u;
    }
  }
  for (const auto& op : tpc_ops) {
    detail::record_tpc_hbm_work(op.tensors, sram_base, sram_size, out.work, &out.patched_work);
  }
  for (const auto& op : edma_ops) {
    if (op.edma_bytes_patch_id != 0u) {
      out.work.unknown_hbm_ops += 1u;
    } else {
      const uint64_t xfer =
          static_cast<uint64_t>(op.plan.row_bytes) * static_cast<uint64_t>(op.plan.rows);
      const bool ok =
          add_hbm_operand_checked(op.plan.src, xfer, detail::HbmEngine::Edma,
                                  out.work.edma_hbm_bytes, out.work.unknown_hbm_ops, out.patched_work) &&
          add_hbm_operand_checked(op.plan.dst, xfer, detail::HbmEngine::Edma,
                                  out.work.edma_hbm_bytes, out.work.unknown_hbm_ops, out.patched_work);
      if (ok) out.work.known_hbm_ops += 1u;
    }
  }

  auto mme_is_patched = [](const MmeOpRec& op) {
    return op.addr_a.is_patched() || op.addr_b.is_patched() || op.addr_c.is_patched();
  };
  auto tpc_is_patched = [](const TpcOpRec& op) {
    for (const auto& t : op.tensors) {
      if (t.addr.is_patched()) return true;
    }
    for (const auto& s : op.params.srfs) {
      if (s.is_patched()) return true;
    }
    return false;
  };
  auto edma_is_patched = [](const EdmaOpRec& op) {
    return op.plan.dst.is_patched() || op.plan.src.is_patched();
  };

  // Gaudi2 Engine ARC static CQ shares upper 32 bits (CQ_PTR_HI) across base[0]
  // and base[1] WITHIN each Engine ARC group (MME, TPC, EDMA). Separating all 3
  // groups symmetrically ensures patching one engine never evicts another engine's
  // immutable descriptors out of HBM.
  constexpr size_t kMme = static_cast<size_t>(detail::PatchBlobKind::Mme);
  constexpr size_t kTpc = static_cast<size_t>(detail::PatchBlobKind::Tpc);
  constexpr size_t kEdma = static_cast<size_t>(detail::PatchBlobKind::Edma);

  bool mme_has_immutable = false;
  for (const auto& op : mme_ops) {
    if (!mme_is_patched(op)) { mme_has_immutable = true; break; }
  }
  bool tpc_has_immutable = false;
  for (const auto& op : tpc_ops) {
    if (!tpc_is_patched(op)) { tpc_has_immutable = true; break; }
  }
  bool edma_has_immutable = false;
  for (const auto& op : edma_ops) {
    if (!edma_is_patched(op)) { edma_has_immutable = true; break; }
  }
  const uint8_t mme_patched_addr_index = mme_has_immutable ? 1u : 0u;
  const uint8_t tpc_patched_addr_index = tpc_has_immutable ? 1u : 0u;
  const uint8_t edma_patched_addr_index = edma_has_immutable ? 1u : 0u;

  // 1. Emit MME ECB lists (Dynamic + Static[MME0] + Static[MME1])
  out.dynamic_wds.reserve(mme_ops.size() * sizeof(mme_wd_ctxt_t) +
                          tpc_ops.size() * sizeof(tpc_wd_ctxt_t) +
                          edma_ops.size() * sizeof(edma_wd_ctxt_t) + 64u);
  if (!mme_ops.empty()) {
    const size_t est_mme_bytes =
        mme_ops.size() * 2u * (sizeof(gaudi2::packet_wreg_bulk) + sizeof(Gaudi2MmeDesc) + 8u);
    if (mme_has_immutable) out.blobs[kMme].immutable.reserve(est_mme_bytes);
    EcbWriter mme_dyn(/*topology_start=*/true);
    EcbWriter mme_stat0(/*topology_start=*/true);
    EcbWriter mme_stat1(/*topology_start=*/true);

    mme_dyn.push_nop(/*switch_cq=*/true, /*yield=*/false);

    detail::OpStamp mme_prev_wait{};
    for (size_t idx = 0; idx < mme_ops.size(); ++idx) {
      const MmeOpRec& op = mme_ops[idx];
      const uint32_t wd_slot = static_cast<uint32_t>(idx % WD_CTXT_COUNT);
      const bool is_patched = mme_is_patched(op);
      std::vector<uint8_t>& blob_vec =
          is_patched ? out.blobs[kMme].patched : out.blobs[kMme].immutable;
      const uint8_t addr_index = is_patched ? mme_patched_addr_index : 0u;

      size_t blob_offs[2]{};
      size_t blob_sizes[2]{};
      for (int core = 0; core < 2; ++core) {
        const size_t off = align_up(blob_vec.size(), 8);
        blob_vec.resize(off, 0);
        const size_t base =
            emit_wreg_bulk(blob_vec, Gaudi2MmeDesc::kBaseRegOffset,
                           op.pair.mme[core].words.data(),
                           Gaudi2MmeDesc::kNumDwords,
                           /*swtc=*/true, /*mb=*/true, /*eb=*/false);
        blob_offs[core] = off;
        blob_sizes[core] = blob_vec.size() - off;

        // Record hot-patch targets inside MME patched blob for COUT0, A, B.
        // Graph::add_gemm builds activations with patched bases zeroed so descriptor
        // base words hold exact unsigned `strip_delta` with zero preview-field wrap.
        if (is_patched) {
          auto record_mme_patch = [&](const AddrRef& ref, size_t word_idx, size_t span_bytes) {
            if (!ref.is_patched()) return;
            const uint64_t strip_delta = read_desc_u64(op.pair.mme[core], word_idx);
            const uint64_t preview = ref.addr + strip_delta;
            const uint32_t lo = static_cast<uint32_t>(preview);
            const uint32_t hi = static_cast<uint32_t>(preview >> 32);
            std::memcpy(blob_vec.data() + base + word_idx * 4u, &lo, sizeof(lo));
            std::memcpy(blob_vec.data() + base + (word_idx + 1u) * 4u, &hi, sizeof(hi));
            const int64_t eff_off = detail::checked_add_u64_to_i64(
                ref.patch_offset, strip_delta, "pack_ops::record_mme_patch");
            const size_t eff_span = (strip_delta < static_cast<uint64_t>(span_bytes))
                                        ? (span_bytes - static_cast<size_t>(strip_delta))
                                        : 0u;
            out.addr_patches.push_back(AddrPatchTarget{
                ref.patch_id,
                eff_off,
                base + word_idx * 4u,
                base + (word_idx + 1u) * 4u,
                detail::PatchBlobKind::Mme,
                eff_span,
            });
          };
          record_mme_patch(op.addr_c, 2u, op.c_span_bytes);
          record_mme_patch(op.addr_a, 4u, op.a_span_bytes);
          record_mme_patch(op.addr_b, 6u, op.b_span_bytes);
        }
      }

      auto push_mme_sdesc = [addr_index](EcbWriter& w, uint8_t cpu_idx,
                                         size_t sz, size_t off) {
        eng_arc_cmd_static_desc_v2_t sdesc{};
        sdesc.cmd_type = ECB_CMD_STATIC_DESC_V2;
        sdesc.yield = 1;
        sdesc.cpu_index = cpu_idx;
        sdesc.size = static_cast<uint32_t>(sz);
        sdesc.addr_index = addr_index;
        sdesc.addr_offset = static_cast<uint32_t>(off);
        w.push(&sdesc, sizeof(sdesc));
      };
      push_mme_sdesc(mme_stat0, /*cpu_idx=*/0, blob_sizes[0], blob_offs[0]);
      push_mme_sdesc(mme_stat1, /*cpu_idx=*/1, blob_sizes[1], blob_offs[1]);

      const size_t wd_off = align_up(out.dynamic_wds.size(), 4);
      out.dynamic_wds.resize(wd_off, 0);

      mme_wd_ctxt_t wd{};
      std::memset(&wd, 0, sizeof(wd));
      wd.mme_commit_reg = kMmeCommitRegNormal;
      wd.switch_bit = 1;
      wd.mme_operand = 0;
      wd.sig_inc_value = 1;
      uint8_t vbm = 0;
      out.num_virtual_sob_waits +=
          encode_virtual_sobs_delta(op.wait, mme_prev_wait, vbm, wd.virt_sob_ids);
      wd.virtual_sob_bitmap = vbm;

      const auto* wdp = reinterpret_cast<const uint8_t*>(&wd);
      out.dynamic_wds.insert(out.dynamic_wds.end(), wdp, wdp + sizeof(wd));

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
      wfe.yield = (idx + 1 == mme_ops.size()) ? 1u : 0u;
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

    const size_t ecb_base = out.ecb.size();
    out.ecb.insert(out.ecb.end(), dyn_bytes.begin(), dyn_bytes.end());
    out.ecb.insert(out.ecb.end(), stat0_bytes.begin(), stat0_bytes.end());
    out.ecb.insert(out.ecb.end(), stat1_bytes.begin(), stat1_bytes.end());

    out.has_mme = true;
    out.num_mme_ops = mme_ops.size();
    out.mme_dyn_ecb_off_256 = static_cast<uint32_t>(ecb_base >> 8);
    out.mme_stat_ecb_offset_chunks =
        static_cast<uint16_t>(dyn_bytes.size() / STATIC_COMPUTE_ECB_LIST_BUFF_SIZE);
    out.mme_stat_ecb_eng_offset_chunks =
        static_cast<uint16_t>(stat0_bytes.size() / STATIC_COMPUTE_ECB_LIST_BUFF_SIZE);
    out.mme_single_dynamic_chunk =
        (dyn_bytes.size() == DYNAMIC_COMPUTE_ECB_LIST_BUFF_SIZE);
    out.mme_single_static_chunk =
        (stat0_bytes.size() == STATIC_COMPUTE_ECB_LIST_BUFF_SIZE);
  }

  // 2. Emit TPC ECB lists (Dynamic + Static broadcast to all 24 TPCs)
  if (!tpc_ops.empty()) {
    if (tpc_has_immutable) out.blobs[kTpc].immutable.reserve(tpc_ops.size() * 1024u);
    EcbWriter tpc_stat(/*topology_start=*/true);
    EcbWriter tpc_dyn(/*topology_start=*/true);

    tpc_dyn.push_nop(/*switch_cq=*/true, /*yield=*/false);

    detail::OpStamp tpc_prev_wait{};
    bool tpc_caches_invalidated = false;
    std::vector<uint8_t> op_qman;
    op_qman.reserve(2048u);
    for (size_t idx = 0; idx < tpc_ops.size(); ++idx) {
      const TpcOpRec& op = tpc_ops[idx];
      const uint32_t wd_slot = static_cast<uint32_t>(idx % WD_CTXT_COUNT);

      const bool is_patched = tpc_is_patched(op);
      std::vector<uint8_t>& blob_vec =
          is_patched ? out.blobs[kTpc].patched : out.blobs[kTpc].immutable;
      const uint8_t addr_index = is_patched ? tpc_patched_addr_index : 0u;

      const size_t blob_off = align_up(blob_vec.size(), 8);
      blob_vec.resize(blob_off, 0);

      op_qman.clear();
      for (uint32_t t = 0; t < op.tensors.size(); ++t) {
        emit_tpc_tensor_wregs(op_qman, t, op.tensors[t], blob_off, out.addr_patches);
      }

      // Kernel base address (Note: NEVER touch 0xBADC qm_sync_object.message;
      // TPC 1..23 keep 0x80000001 while TPC 0 writes 0x80000009 -> sum +32).
      emit_wreg32(op_qman, kTpcQmDescOff + 0x00u,
                  static_cast<uint32_t>(op.kernel_addr & 0xFFFFFFFFull));
      emit_wreg32(op_qman, kTpcQmDescOff + 0x04u,
                  static_cast<uint32_t>(op.kernel_addr >> 32));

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

      const uint16_t srf0_off = static_cast<uint16_t>(
          kTpcQmDescOff +
          offsetof(gaudi2::block_tpc_non_tensor_descriptor, srf[0]));
      for (uint32_t s = 0; s < op.params.srfs.size(); ++s) {
        const SrfArg& srf = op.params.srfs[s];
        const size_t val_off = emit_wreg32(
            op_qman, static_cast<uint16_t>(srf0_off + s * 4u), srf.value);
        if (srf.is_patched()) {
          out.srf_patches.push_back(SrfPatchTarget{srf.patch_id, blob_off + val_off});
        }
      }

      if (!tpc_caches_invalidated && op.params.invalidate_caches) {
        gaudi2::tpc::reg_tpc_cmd tcmd{};
        tcmd._raw = 0;
        tcmd.icache_invalidate = 1u;
        tcmd.dcache_invalidate = 1u;
        tcmd.lcache_invalidate = 1u;
        tcmd.tcache_invalidate = 1u;
        emit_wreg32(op_qman, kTpcCmdOff, tcmd._raw);
        tpc_caches_invalidated = true;
      }
      emit_nop(op_qman, /*swtc=*/true, /*mb=*/true);

      if (op_qman.size() > 8191) {
        throw std::runtime_error("Single TPC static descriptor exceeds 8191B limit");
      }
      blob_vec.insert(blob_vec.end(), op_qman.begin(), op_qman.end());

      eng_arc_cmd_static_desc_v2_t sdesc{};
      sdesc.cmd_type = ECB_CMD_STATIC_DESC_V2;
      sdesc.yield = 1;
      sdesc.cpu_index = CPU_INDEX_ALL;
      sdesc.size = static_cast<uint32_t>(op_qman.size());
      sdesc.addr_index = addr_index;
      sdesc.addr_offset = static_cast<uint32_t>(blob_off);
      tpc_stat.push(&sdesc, sizeof(sdesc));

      const size_t wd_off = align_up(out.dynamic_wds.size(), 4);
      out.dynamic_wds.resize(wd_off, 0);

      tpc_wd_ctxt_t wd{};
      std::memset(&wd, 0, sizeof(wd));
      for (int d = 0; d < MAX_DIMENSIONS; ++d) {
        wd.ist.base_cord[d] = op.params.base[d];
        wd.ist.grid_size[d] = op.params.grid[d];
        wd.ist.box_size[d] = op.params.box[d];
      }
      wd.shuffle_index = 0;
      wd.switch_bit = 1;
      if (op.params.enable_two_boxes) {
        wd.enable_two_boxes = 1;
        wd.two_box_dim_index = op.params.two_box_dim;
        wd.two_box_tpc_index = op.params.two_box_tpc_idx;
      }
      wd.sig_inc_value = 32;
      uint8_t vbm = 0;
      out.num_virtual_sob_waits +=
          encode_virtual_sobs_delta(op.wait, tpc_prev_wait, vbm, wd.virt_sob_ids);
      wd.virtual_sob_bitmap = vbm;

      const auto* wdp = reinterpret_cast<const uint8_t*>(&wd);
      out.dynamic_wds.insert(out.dynamic_wds.end(), wdp, wdp + sizeof(wd));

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
      wfe.yield = (idx + 1 == tpc_ops.size()) ? 1u : 0u;
      wfe.dma_completion = 1;
      wfe.wd_ctxt_id = wd_slot;
      wfe.signal_arc = SIGNAL_TO_SYNC_SCHEME_SOB;
      tpc_dyn.push(&wfe, sizeof(wfe));
    }

    tpc_stat.push_nop(/*switch_cq=*/true, /*yield=*/false);

    auto stat_bytes = tpc_stat.finalize();
    auto dyn_bytes = tpc_dyn.finalize();

    const size_t ecb_base = out.ecb.size();
    out.ecb.insert(out.ecb.end(), dyn_bytes.begin(), dyn_bytes.end());
    out.ecb.insert(out.ecb.end(), stat_bytes.begin(), stat_bytes.end());

    out.has_tpc = true;
    out.num_tpc_ops = tpc_ops.size();
    out.tpc_dyn_ecb_off_256 = static_cast<uint32_t>(ecb_base >> 8);
    out.tpc_stat_ecb_offset_chunks =
        static_cast<uint16_t>(dyn_bytes.size() / STATIC_COMPUTE_ECB_LIST_BUFF_SIZE);
    out.tpc_single_dynamic_chunk =
        (dyn_bytes.size() == DYNAMIC_COMPUTE_ECB_LIST_BUFF_SIZE);
    out.tpc_single_static_chunk =
        (stat_bytes.size() == STATIC_COMPUTE_ECB_LIST_BUFF_SIZE);
  }

  // 3. Emit 5xEDMA ECB lists (Dynamic + Static broadcast to all 5 compute EDMAs)
  if (!edma_ops.empty()) {
    EcbWriter edma_stat(/*topology_start=*/true);
    EcbWriter edma_dyn(/*topology_start=*/true);

    edma_dyn.push_nop(/*switch_cq=*/true, /*yield=*/false);

    detail::OpStamp edma_prev_wait{};
    for (size_t idx = 0; idx < edma_ops.size(); ++idx) {
      const EdmaOpRec& op = edma_ops[idx];
      const uint32_t wd_slot = static_cast<uint32_t>(idx % WD_CTXT_COUNT);

      const bool is_patched = edma_is_patched(op);
      std::vector<uint8_t>& blob_vec =
          is_patched ? out.blobs[kEdma].patched : out.blobs[kEdma].immutable;
      const uint8_t addr_index = is_patched ? edma_patched_addr_index : 0u;

      const size_t blob_off = align_up(blob_vec.size(), 8);
      blob_vec.resize(blob_off, 0);

      // Static QMAN descriptor cleanly initializes the entire dma_core_ctx window
      // [0xB868..0xB8E8] plus ctx_axuser.hb_asid (0xB810), leaving COMMIT (0xB8EC)
      // untouched for EDMA ARC firmware to program dynamically with per-engine offsets,
      // tsize, and wr_comp_addr.
      std::vector<uint8_t> op_qman;
      op_qman.reserve(160);
      emit_wreg32(op_qman, kEdmaAxuserWrRedOff, 0u, /*swtc=*/false, /*mb=*/true);
      emit_wreg32(op_qman, kEdmaDstTsize0Off, 0u, /*swtc=*/false, /*mb=*/true);

      gaudi2::block_dma_core_ctx ctx{};
      std::memset(&ctx, 0, sizeof(ctx));
      if (op.plan.is_2d) {
        ctx.src_stride_1.val = op.plan.src_stride;
        ctx.dst_stride_1.val = op.plan.dst_stride;
      }
      ctx.wr_comp_addr_hi.val = kGaudi2CfgAddrHi;
      ctx.wr_comp_wdata.val = kGaudi2SobAdd1;
      const auto* ctx_words = reinterpret_cast<const uint32_t*>(&ctx.te_numrows);
      emit_wreg_bulk(op_qman, kEdmaTeNumrowsOff, ctx_words, 28u,
                     /*swtc=*/false, /*mb=*/true, /*eb=*/false);

      // 4 contiguous DWORDs: src_base_lo, src_base_hi, dst_base_lo, dst_base_hi
      const uint32_t base_words[4] = {
          static_cast<uint32_t>(op.plan.src.addr & 0xFFFFFFFFull),
          static_cast<uint32_t>(op.plan.src.addr >> 32),
          static_cast<uint32_t>(op.plan.dst.addr & 0xFFFFFFFFull),
          static_cast<uint32_t>(op.plan.dst.addr >> 32),
      };
      const size_t base_payload_off = emit_wreg_bulk(
          op_qman, kEdmaSrcBaseLoOff, base_words, 4u,
          /*swtc=*/true, /*mb=*/true, /*eb=*/false);

      if (op.plan.src.is_patched()) {
        out.addr_patches.push_back(AddrPatchTarget{
            op.plan.src.patch_id,
            op.plan.src.patch_offset,
            blob_off + base_payload_off + 0u,
            blob_off + base_payload_off + 4u,
            detail::PatchBlobKind::Edma,
            detail::edma_op_src_span(op.plan),
        });
      }
      if (op.plan.dst.is_patched()) {
        out.addr_patches.push_back(AddrPatchTarget{
            op.plan.dst.patch_id,
            op.plan.dst.patch_offset,
            blob_off + base_payload_off + 8u,
            blob_off + base_payload_off + 12u,
            detail::PatchBlobKind::Edma,
            detail::edma_op_dst_span(op.plan),
        });
      }
      blob_vec.insert(blob_vec.end(), op_qman.begin(), op_qman.end());

      eng_arc_cmd_static_desc_v2_t sdesc{};
      sdesc.cmd_type = ECB_CMD_STATIC_DESC_V2;
      sdesc.yield = 1;
      sdesc.cpu_index = CPU_INDEX_ALL;
      sdesc.size = static_cast<uint32_t>(op_qman.size());
      sdesc.addr_index = addr_index;
      sdesc.addr_offset = static_cast<uint32_t>(blob_off);
      edma_stat.push(&sdesc, sizeof(sdesc));

      const size_t wd_off = align_up(out.dynamic_wds.size(), 4);
      out.dynamic_wds.resize(wd_off, 0);

      edma_wd_ctxt_t wd{};
      std::memset(&wd, 0, sizeof(wd));
      gaudi2::dma_core_ctx::reg_commit commit{};
      commit._raw = 0u;
      commit.wr_comp_en = 1u;
      commit.add_offset_0 = 1u;
      static_assert(ENG_EDMA_COMPUTE_COUNT == detail::kEdmaComputeEngines,
                    "EDMA compute engine count mismatch");
      uint32_t per_eng_span = 0;
      std::array<uint32_t, detail::kEdmaComputeEngines> src_box_off{};
      std::array<uint32_t, detail::kEdmaComputeEngines> dst_box_off{};
      detail::compute_edma_box_offsets(op.plan, per_eng_span, src_box_off, dst_box_off);

      if (!op.plan.is_2d) {
        commit.lin = 1u;
        wd.dma_op = EDMA_OP_MEMCPY_LINEAR;
        wd.src_tensor.grid_size[0] = op.plan.row_bytes;
        wd.src_tensor.grid_size[1] = 1u;
        wd.src_tensor.grid_size[2] = 1u;
        wd.src_tensor.grid_size[3] = 1u;
        wd.src_tensor.grid_size[4] = 1u;
        wd.src_tensor.box_size[0] = per_eng_span;
        wd.src_tensor.box_size[1] = 1u;
        wd.src_tensor.box_size[2] = 1u;
        wd.src_tensor.box_size[3] = 1u;
        wd.src_tensor.box_size[4] = 1u;
        wd.dst_tensor = wd.src_tensor;
        for (uint32_t e = 0; e < ENG_EDMA_COMPUTE_COUNT; ++e) {
          wd.src_tensor.box_offset[e] = src_box_off[e];
          wd.dst_tensor.box_offset[e] = dst_box_off[e];
        }
      } else {
        commit.lin = 0u;
        wd.dma_op = EDMA_OP_MEMCPY_TENSOR;
        wd.src_tensor.grid_size[0] = op.plan.row_bytes;
        wd.src_tensor.grid_size[1] = op.plan.rows;
        wd.src_tensor.grid_size[2] = 1u;
        wd.src_tensor.grid_size[3] = 1u;
        wd.src_tensor.grid_size[4] = 1u;
        wd.src_tensor.box_size[0] = op.plan.row_bytes;
        wd.src_tensor.box_size[1] = per_eng_span;
        wd.src_tensor.box_size[2] = 1u;
        wd.src_tensor.box_size[3] = 1u;
        wd.src_tensor.box_size[4] = 1u;
        wd.dst_tensor = wd.src_tensor;
        for (uint32_t e = 0; e < ENG_EDMA_COMPUTE_COUNT; ++e) {
          wd.src_tensor.box_offset[e] = src_box_off[e];
          wd.dst_tensor.box_offset[e] = dst_box_off[e];
        }
      }
      wd.dma_commit_reg = commit._raw;
      wd.switch_bit = 1u;
      wd.shuffle_index = 0u;
      wd.sig_inc_value = 1u;

      uint8_t vbm = 0;
      out.num_virtual_sob_waits +=
          encode_virtual_sobs_delta(op.wait, edma_prev_wait, vbm, wd.virt_sob_ids);
      wd.virtual_sob_bitmap = vbm;

      const auto* wdp = reinterpret_cast<const uint8_t*>(&wd);
      out.dynamic_wds.insert(out.dynamic_wds.end(), wdp, wdp + sizeof(wd));
      if (op.edma_bytes_patch_id != 0u) {
        out.edma_bytes_patches.push_back(EdmaBytesPatchTarget{
            op.edma_bytes_patch_id,
            op.edma_bytes_max,
            wd_off,
        });
      }

      eng_arc_cmd_sched_dma_t sdma{};
      sdma.cmd_type = ECB_CMD_SCHED_DMA;
      sdma.yield = 1;
      sdma.addr_index = 2;
      sdma.size = sizeof(edma_wd_ctxt_t);
      sdma.gc_ctxt_offset = static_cast<uint32_t>(wd_slot * sizeof(edma_wd_ctxt_t));
      sdma.addr_offset = static_cast<uint32_t>(wd_off);
      edma_dyn.push(&sdma, sizeof(sdma));

      eng_arc_cmd_wd_fence_and_exec_t wfe{};
      wfe.cmd_type = ECB_CMD_WD_FENCE_AND_EXE;
      wfe.yield = (idx + 1 == edma_ops.size()) ? 1u : 0u;
      wfe.dma_completion = 1;
      wfe.wd_ctxt_id = wd_slot;
      wfe.signal_arc = SIGNAL_TO_SYNC_SCHEME_SOB;
      edma_dyn.push(&wfe, sizeof(wfe));
    }

    edma_stat.push_nop(/*switch_cq=*/true, /*yield=*/false);

    auto stat_bytes = edma_stat.finalize();
    auto dyn_bytes = edma_dyn.finalize();

    const size_t ecb_base = out.ecb.size();
    out.ecb.insert(out.ecb.end(), dyn_bytes.begin(), dyn_bytes.end());
    out.ecb.insert(out.ecb.end(), stat_bytes.begin(), stat_bytes.end());

    out.has_edma = true;
    out.num_edma_ops = edma_ops.size();
    out.edma_dyn_ecb_off_256 = static_cast<uint32_t>(ecb_base >> 8);
    out.edma_stat_ecb_offset_chunks =
        static_cast<uint16_t>(dyn_bytes.size() / STATIC_COMPUTE_ECB_LIST_BUFF_SIZE);
    out.edma_single_dynamic_chunk =
        (dyn_bytes.size() == DYNAMIC_COMPUTE_ECB_LIST_BUFF_SIZE);
    out.edma_single_static_chunk =
        (stat_bytes.size() == STATIC_COMPUTE_ECB_LIST_BUFF_SIZE);
  }

  return out;
}

std::vector<EdmaOpRec> build_edma_linear_ops(AddrRef dst, AddrRef src, size_t bytes) {
  auto plans = detail::plan_edma_linear_ops(dst, src, bytes);
  std::vector<EdmaOpRec> ops;
  ops.reserve(plans.size());
  for (auto& pl : plans) ops.push_back(EdmaOpRec{pl, detail::OpStamp{}, 0u, 0u});
  return ops;
}

std::vector<EdmaOpRec> build_edma_2d_ops(const EdmaCopy2DParams& p,
                                         size_t& src_span_out,
                                         size_t& dst_span_out) {
  auto plans = detail::plan_edma_2d_ops(p.dst, p.src, p.row_bytes, p.rows,
                                        p.dst_stride, p.src_stride,
                                        src_span_out, dst_span_out);
  std::vector<EdmaOpRec> ops;
  ops.reserve(plans.size());
  for (auto& pl : plans) ops.push_back(EdmaOpRec{pl, detail::OpStamp{}, 0u, 0u});
  return ops;
}

// -----------------------------------------------------------------------------
// Static-CQ QMAN Hardware Predication & CoreRange Compiler (cmpt_stream_index=3)
// -----------------------------------------------------------------------------
struct StaticPredOpRec {
  bool is_mme = false;
  uint16_t start_seq = 0;  // 1-based start seq on own engine inside this segment
  uint64_t op_index = 0;   // global monotonic logical op index across Graph
  PredicateRef predicate{};
  std::vector<detail::Interval> reads;
  std::vector<detail::Interval> writes;
  // MME payload
  GemmParams gemm_params{};
  std::vector<MmeActivationPair> mme_acts;
  // TPC payload
  uint64_t tpc_kernel_addr = 0;
  std::vector<TensorDesc> tpc_tensors;
  TpcLaunchParams tpc_params{};
};

struct TpcRegShadow {
  // 16 tensors * 12 dwords = 192 dwords, sync_obj_addr = 1 dword, non-tensor desc = 46 + 32 = 78 dwords
  static constexpr size_t kTensorWords = sizeof(gaudi2::block_tpc_tensor) / 4u;
  static constexpr size_t kDescWords = sizeof(gaudi2::block_tpc_non_tensor_descriptor) / 4u;
  std::array<std::array<uint32_t, kTensorWords>, 16u> tensor_val{};
  std::array<std::array<bool, kTensorWords>, 16u> tensor_valid{};
  bool wa_sob_valid = false;
  uint32_t wa_sob_val = 0u;
  std::array<uint32_t, kDescWords> desc_val{};
  std::array<bool, kDescWords> desc_valid{};

  void reset() noexcept {
    for (auto& a : tensor_valid) a.fill(false);
    wa_sob_valid = false;
    desc_valid.fill(false);
  }
};

struct MmeRegShadow {
  std::array<uint32_t, Gaudi2MmeDesc::kNumDwords> val{};
  std::array<bool, Gaudi2MmeDesc::kNumDwords> valid{};
  bool hw_initialized = false;  // True once a complete 182-DWORD descriptor has been written unconditionally

  void reset() noexcept {
    valid.fill(false);
    hw_initialized = false;
  }
};

// Single source of truth for static-CQ MME sync_object wiring (Pitfall #2 & #36):
//   - Ungrouped signaled MME op: direct hardware so0 ADD +1 on master after master_wait_for_slv.
//   - Grouped / unsignaled MME op or epoch seed: redirect so0 to DCORE0 WA SOB 8184 (SET 0) so
//     master waits for slave COUT without touching SCAL Virtual SOBs.
Gaudi2MmeDesc prepare_static_mme_desc(const Gaudi2MmeDesc& raw_desc,
                                      uint64_t wa_sob_addr,
                                      const detail::SobRef* pipe_sobs,
                                      int16_t signal_sob_slot,
                                      bool is_grouped) noexcept {
  Gaudi2MmeDesc desc = raw_desc;
  if (pipe_sobs != nullptr && signal_sob_slot >= 0 && !is_grouped) {
    const uint64_t sob_mmio = pipe_sobs->mmio_addr(static_cast<uint32_t>(signal_sob_slot));
    desc.words[kMmeSyncObjWordIdx + 1u] = static_cast<uint32_t>(sob_mmio & 0xFFFFFFFFull);
    desc.words[kMmeSyncObjWordIdx + 2u] = kGaudi2SobAdd1;
  } else {
    desc.words[kMmeSyncObjWordIdx + 1u] = static_cast<uint32_t>(wa_sob_addr & 0xFFFFFFFFull);
    desc.words[kMmeSyncObjWordIdx + 2u] = 0u;
  }
  desc.words[kMmeSyncObjWordIdx + 3u] = 0u;
  desc.words[kMmeSyncObjWordIdx + 4u] = 0u;
  desc.words[kMmeSyncObjWordIdx] &= ~((1u << 14) | (1u << 17));
  return desc;
}

void emit_delta_wregs(std::vector<uint8_t>& prog,
                      uint16_t base_off,
                      const uint32_t* words,
                      size_t count,
                      uint32_t* shadow_val,
                      bool* shadow_valid,
                      uint8_t wreg_pred) {
  size_t i = 0u;
  while (i < count) {
    if (shadow_valid[i] && shadow_val[i] == words[i]) {
      ++i;
      continue;
    }
    const size_t run_beg = i;
    while (i < count) {
      if (shadow_valid[i] && shadow_val[i] == words[i]) break;
      ++i;
    }
    emit_wregs_pred(prog, static_cast<uint16_t>(base_off + run_beg * 4u),
                    words + run_beg, i - run_beg, wreg_pred, /*first_eb=*/false);
    for (size_t k = run_beg; k < i; ++k) {
      if (wreg_pred == 0u) {
        shadow_val[k] = words[k];
        shadow_valid[k] = true;
      } else {
        shadow_valid[k] = false;
      }
    }
  }
}

struct PrebuiltStaticTpcDescs {
  std::array<gaudi2::block_tpc_tensor, 16u> tensors{};
  gaudi2::block_tpc_non_tensor_descriptor desc{};
  bool any_srf_patched = false;
};

PrebuiltStaticTpcDescs prebuild_static_tpc_descs(const StaticPredOpRec& op) {
  PrebuiltStaticTpcDescs pre{};
  for (uint32_t t = 0u; t < op.tpc_tensors.size(); ++t) {
    const auto& td = op.tpc_tensors[t];
    auto& hw = pre.tensors[t];
    std::memset(&hw, 0, sizeof(hw));
    hw.base_addr_low.v = static_cast<uint32_t>(td.addr.addr & 0xFFFFFFFFull);
    hw.base_addr_high.v = static_cast<uint32_t>(td.addr.addr >> 32);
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
  }
  std::memset(&pre.desc, 0, sizeof(pre.desc));
  pre.desc.kernel_base_address_low.v = static_cast<uint32_t>(op.tpc_kernel_addr & 0xFFFFFFFFull);
  pre.desc.kernel_base_address_high.v = static_cast<uint32_t>(op.tpc_kernel_addr >> 32);
  pre.desc.kernel_config.small_vlm = op.tpc_params.small_vlm ? 1u : 0u;
  pre.desc.kernel_config.aso_evict_l0 = 1u;
  pre.desc.kernel_config.num_valid_srfs = 32u;
  pre.desc.kernel_config.rd_rate_limit_rst_token = 0x8u;
  pre.desc.kernel_config.wr_rate_limit_rst_token = 0x6u;
  pre.desc.kernel_config.irf_32bit_compatibility = 0x1u;
  for (size_t s = 0u; s < op.tpc_params.srfs.size(); ++s) {
    pre.desc.srf[s].v = op.tpc_params.srfs[s].value;
    if (op.tpc_params.srfs[s].is_patched()) pre.any_srf_patched = true;
  }
  return pre;
}

void build_static_tpc_qman(std::vector<uint8_t>& prog,
                           std::vector<AddrPatchTarget>& addr_patches,
                           std::vector<SrfPatchTarget>& srf_patches,
                           const StaticPredOpRec& op,
                           const PrebuiltStaticTpcDescs& pre,
                           const detail::TpcCoreBox& cb,
                           uint64_t wa_sob_addr,
                           bool need_pred_load,
                           bool has_prior_on_core,
                           bool need_invalidate_caches,
                           bool prev_drained_on_core,
                           const detail::MonRef* engine_mon,
                           const detail::SobRef* pipe_sobs,
                           const std::vector<detail::InlineSobWait>& inline_waits,
                           const std::array<uint16_t, detail::kStaticNumPipeSobs>& core_uncond_waited,
                           int16_t signal_sob_slot,
                           bool emit_comp_signal,
                           uint8_t comp_pred_id,
                           bool wreg_uncond,
                           TpcRegShadow* shadow,
                           bool force_qman_pred0 = false) {
  const uint8_t pred = force_qman_pred0 ? 0u : op.predicate.pred_id;
  const uint8_t wreg_pred = (wreg_uncond || force_qman_pred0) ? 0u : pred;

  // 0a. Unconditional inline waits on predicate-line producers MUST complete BEFORE LOAD_AND_EXE.
  for (const auto& w : inline_waits) {
    if (w.sob_slot >= detail::kStaticNumPipeSobs) {
      throw std::logic_error("build_static_tpc_qman: inline wait sob_slot out of bounds");
    }
    if (w.before_pred_load && core_uncond_waited[w.sob_slot] < w.target) {
      emit_inline_mon_wait(prog, *engine_mon, *pipe_sobs, w, /*pred=*/0u);
    }
  }

  if (need_pred_load && pred != 0u) {
    const size_t addr_off = emit_load_pred(prog, op.predicate.line.addr);
    if (op.predicate.line.is_patched()) {
      addr_patches.push_back(AddrPatchTarget{
          op.predicate.line.patch_id,
          op.predicate.line.patch_offset,
          addr_off,
          addr_off + 4u,
          detail::PatchBlobKind::Tpc,
          detail::kPredicateLineBytes,
      });
    }
  }

  // 0b. Data-dependency inline waits (unconditional on cross-predicate bridge ops so Hasse
  //     pruning upholds happens-before even when skipped; predicated on leaf ops).
  for (const auto& w : inline_waits) {
    if (!w.before_pred_load && core_uncond_waited[w.sob_slot] < w.target) {
      emit_inline_mon_wait(prog, *engine_mon, *pipe_sobs, w, w.unconditional ? 0u : pred);
    }
  }

  // 1. Write TPC tensor descriptors (qm_tensor_0 .. qm_tensor_{N-1}) using shadow-tracked
  //    delta-WREG: unconditional when the same kernel repeats on this core (amortizing full
  //    descriptors down to 8-16B), or predicated when alternating kernels (QMAN drops the
  //    entire WREG_BULK in 1-2 cycles on skipped ops while still omitting shadow matches).
  for (uint32_t t = 0u; t < op.tpc_tensors.size(); ++t) {
    const auto& td = op.tpc_tensors[t];
    const auto& hw = pre.tensors[t];

    const uint16_t base_off = static_cast<uint16_t>(
        kTpcQmTensor0Off + t * sizeof(gaudi2::block_tpc_tensor));
    const auto* words = reinterpret_cast<const uint32_t*>(&hw);
    constexpr size_t kNumWords = sizeof(gaudi2::block_tpc_tensor) / 4u;
    if (td.addr.is_patched()) {
      const size_t lo_off = emit_wreg32(prog, base_off, words[0], false, true, false, wreg_pred);
      const size_t hi_off = emit_wreg32(prog, static_cast<uint16_t>(base_off + 4u),
                                        words[1], false, true, false, wreg_pred);
      addr_patches.push_back(AddrPatchTarget{
          td.addr.patch_id, td.addr.patch_offset, lo_off, hi_off,
          detail::PatchBlobKind::Tpc,
          detail::validate_tpc_tensor_desc(td)});
      if (shadow != nullptr) {
        shadow->tensor_valid[t][0] = false;
        shadow->tensor_valid[t][1] = false;
        emit_delta_wregs(prog, static_cast<uint16_t>(base_off + 8u), words + 2u,
                         kNumWords - 2u, shadow->tensor_val[t].data() + 2u,
                         shadow->tensor_valid[t].data() + 2u, wreg_pred);
      } else {
        emit_wregs_pred(prog, static_cast<uint16_t>(base_off + 8u), words + 2u,
                        kNumWords - 2u, wreg_pred, /*first_eb=*/false);
      }
    } else if (shadow != nullptr) {
      emit_delta_wregs(prog, base_off, words, kNumWords,
                       shadow->tensor_val[t].data(), shadow->tensor_valid[t].data(), wreg_pred);
    } else {
      emit_wregs_pred(prog, base_off, words, kNumWords, wreg_pred, /*first_eb=*/false);
    }
  }

  // 2. Point qm_sync_object.addr (0xBAE0) at DCORE0 WA SOB 8184 without touching 0xBADC
  //    (Gaudi2 Pitfall #2: SCAL initializes 0xBADC once and Dynamic-WD relies on it).
  const uint32_t wa_addr_lo = static_cast<uint32_t>(wa_sob_addr & 0xFFFFFFFFull);
  if (shadow == nullptr || !shadow->wa_sob_valid || shadow->wa_sob_val != wa_addr_lo) {
    emit_wreg32(prog, static_cast<uint16_t>(kTpcQmSyncObjOff + 4u), wa_addr_lo,
                /*swtc=*/false, /*mb=*/true, /*eb=*/false, 0u);
    if (shadow != nullptr) {
      shadow->wa_sob_val = wa_addr_lo;
      shadow->wa_sob_valid = true;
    }
  }

  // 3. Write TPC non-tensor descriptor (ISA, 5D TID base/size, kernel_config, SRFs).
  gaudi2::block_tpc_non_tensor_descriptor desc = pre.desc;
  desc.tid_base_dim_0.v = cb.tid_base[0];
  desc.tid_size_dim_0.v = cb.tid_size[0];
  desc.tid_base_dim_1.v = cb.tid_base[1];
  desc.tid_size_dim_1.v = cb.tid_size[1];
  desc.tid_base_dim_2.v = cb.tid_base[2];
  desc.tid_size_dim_2.v = cb.tid_size[2];
  desc.tid_base_dim_3.v = cb.tid_base[3];
  desc.tid_size_dim_3.v = cb.tid_size[3];
  desc.tid_base_dim_4.v = cb.tid_base[4];
  desc.tid_size_dim_4.v = cb.tid_size[4];
  const bool any_srf_patched = pre.any_srf_patched;

  constexpr size_t kSrfWord0 =
      offsetof(gaudi2::block_tpc_non_tensor_descriptor, srf[0]) / 4u;
  const auto* desc_words = reinterpret_cast<const uint32_t*>(&desc);
  if (!any_srf_patched) {
    if (shadow != nullptr) {
      emit_delta_wregs(prog, kTpcQmDescOff, desc_words,
                       kSrfWord0 + op.tpc_params.srfs.size(),
                       shadow->desc_val.data(), shadow->desc_valid.data(), wreg_pred);
    } else {
      emit_wregs_pred(prog, kTpcQmDescOff, desc_words,
                      kSrfWord0 + op.tpc_params.srfs.size(), wreg_pred, /*first_eb=*/false);
    }
  } else {
    if (shadow != nullptr) {
      emit_delta_wregs(prog, kTpcQmDescOff, desc_words, kSrfWord0,
                       shadow->desc_val.data(), shadow->desc_valid.data(), wreg_pred);
    } else {
      emit_wregs_pred(prog, kTpcQmDescOff, desc_words, kSrfWord0, wreg_pred, /*first_eb=*/false);
    }
    for (size_t s = 0u; s < op.tpc_params.srfs.size(); ++s) {
      const uint16_t reg = static_cast<uint16_t>(kTpcQmDescOff + (kSrfWord0 + s) * 4u);
      const size_t widx = kSrfWord0 + s;
      if (op.tpc_params.srfs[s].is_patched()) {
        const size_t val_off = emit_wreg32(prog, reg, desc_words[widx], false, true, false, wreg_pred);
        srf_patches.push_back(SrfPatchTarget{op.tpc_params.srfs[s].patch_id, val_off});
        if (shadow != nullptr) shadow->desc_valid[widx] = false;
      } else if (shadow == nullptr || !shadow->desc_valid[widx] ||
                 shadow->desc_val[widx] != desc_words[widx]) {
        (void)emit_wreg32(prog, reg, desc_words[widx], false, true, false, wreg_pred);
        if (shadow != nullptr) {
          if (wreg_pred == 0u) {
            shadow->desc_val[widx] = desc_words[widx];
            shadow->desc_valid[widx] = true;
          } else {
            shadow->desc_valid[widx] = false;
          }
        }
      }
    }
  }

  // 4. Epoch-start cache invalidation (matches Dynamic-WD idx==0: never thrash ICACHE/L1D
  //    between back-to-back Static-CQ ops; aso_evict_l0=1 evicts L0 on every ASO completion)
  //    + predicated TPC execute.
  //    Wait on the engine barrier BEFORE invalidating caches if an un-drained prior op is
  //    still running on this core (P1-G9).
  const bool need_eb = has_prior_on_core && !prev_drained_on_core;
  if (need_invalidate_caches) {
    gaudi2::tpc::reg_tpc_cmd tcmd{};
    tcmd._raw = 0u;
    tcmd.icache_invalidate = 1u;
    tcmd.dcache_invalidate = 1u;
    tcmd.lcache_invalidate = 1u;
    tcmd.tcache_invalidate = 1u;
    emit_wreg32(prog, kTpcCmdOff, tcmd._raw, /*swtc=*/false, /*mb=*/true, /*eb=*/need_eb, 0u);
  }
  emit_wreg32(prog, kTpcExecuteOff, 1u, /*swtc=*/false, /*mb=*/true,
              /*eb=*/(need_eb && !need_invalidate_caches), pred);

  // 5. Optional inline SOB completion signal (Pitfall #2 safe: never touches 0xBADC).
  if (signal_sob_slot >= 0) {
    const uint64_t sob_mmio = pipe_sobs->mmio_addr(static_cast<uint32_t>(signal_sob_slot));
    emit_msg_long(prog, sob_mmio, kGaudi2SobAdd1, pred, /*eb=*/true, /*mb=*/true);
    if (emit_comp_signal && comp_pred_id != 0u) {
      emit_msg_long(prog, sob_mmio, kGaudi2SobAdd1, comp_pred_id,
                    /*eb=*/false, /*mb=*/true);
    }
  }
}

// Unified MME descriptor emitter used for BOTH epoch-start complete initialization and
// per-activation shadow-tracked delta emission (Pitfall #36 hardware consistency invariant).
void emit_static_mme_desc(std::vector<uint8_t>& prog,
                          std::vector<AddrPatchTarget>* addr_patches,
                          const StaticPredOpRec& op,
                          const Gaudi2MmeDesc& raw_desc,
                          const Gaudi2MmeDesc& prepared_desc,
                          uint8_t wreg_pred,
                          bool emit_patches,
                          MmeRegShadow* shadow) {
  if (!emit_patches) {
    // Pure unconditional complete-descriptor seed (pred = 0): writes all 182 DWORDs
    // (0xB008..0xB2DC) atomically so live MME hardware registers are 100% self-consistent
    // on a cold device regardless of which predicated activations execute or skip.
    emit_wreg_bulk(prog, Gaudi2MmeDesc::kBaseRegOffset, prepared_desc.words.data(),
                   Gaudi2MmeDesc::kNumDwords, /*swtc=*/false, /*mb=*/true,
                   /*eb=*/false, /*pred=*/0u);
    if (shadow != nullptr) {
      for (size_t w = 0u; w < Gaudi2MmeDesc::kNumDwords; ++w) {
        shadow->val[w] = prepared_desc.words[w];
        shadow->valid[w] = true;
      }
      // Patched base address pairs remain invalid in shadow so every activation
      // emits its live PatchSlot address words before MME_COMMIT.
      if (op.gemm_params.addr_c.is_patched()) { shadow->valid[2] = false; shadow->valid[3] = false; }
      if (op.gemm_params.addr_a.is_patched()) { shadow->valid[4] = false; shadow->valid[5] = false; }
      if (op.gemm_params.addr_b.is_patched()) { shadow->valid[6] = false; shadow->valid[7] = false; }
      shadow->hw_initialized = true;
    }
    return;
  }

  auto emit_mme_slice = [&](size_t w0, size_t count) {
    const uint16_t off = static_cast<uint16_t>(Gaudi2MmeDesc::kBaseRegOffset + w0 * 4u);
    if (shadow != nullptr) {
      emit_delta_wregs(prog, off, prepared_desc.words.data() + w0, count,
                       shadow->val.data() + w0, shadow->valid.data() + w0, wreg_pred);
    } else {
      emit_wregs_pred(prog, off, prepared_desc.words.data() + w0, count, wreg_pred, /*first_eb=*/false);
    }
  };
  auto emit_mme_addr_pair = [&](const AddrRef& ref, size_t w0) {
    if (!ref.is_patched()) {
      emit_mme_slice(w0, 2u);
      return;
    }
    const uint64_t strip_delta = read_desc_u64(raw_desc, w0);
    const uint64_t preview = ref.addr + strip_delta;
    const uint16_t off = static_cast<uint16_t>(Gaudi2MmeDesc::kBaseRegOffset + w0 * 4u);
    const size_t lo_off = emit_wreg32(
        prog, off, static_cast<uint32_t>(preview), false, true, false, wreg_pred);
    const size_t hi_off = emit_wreg32(
        prog, static_cast<uint16_t>(off + 4u),
        static_cast<uint32_t>(preview >> 32), false, true, false, wreg_pred);
    if (shadow != nullptr) {
      shadow->valid[w0] = false;
      shadow->valid[w0 + 1u] = false;
    }
    const int64_t eff_off = detail::checked_add_u64_to_i64(
        ref.patch_offset, strip_delta, "emit_static_mme_desc");
    const GemmResolvedLayout mlay = resolve_gemm_layout(op.gemm_params);
    const size_t raw_span =
        (w0 == 2u) ? mlay.c_span_bytes : ((w0 == 4u) ? mlay.a_span_bytes : mlay.b_span_bytes);
    const size_t eff_span = (strip_delta < static_cast<uint64_t>(raw_span))
                                ? (raw_span - static_cast<size_t>(strip_delta))
                                : 0u;
    addr_patches->push_back(AddrPatchTarget{
        ref.patch_id,
        eff_off,
        lo_off,
        hi_off,
        detail::PatchBlobKind::Mme,
        eff_span,
    });
  };

  // MME_COMMIT copy_and_inc latches 0xB008..0xB2DC atomically; repeated tile/expert GEMMs
  // shrink from 736 B down to 0-32 B even when A/B/C base addresses are patched!
  emit_mme_slice(0u, 2u);
  emit_mme_addr_pair(op.gemm_params.addr_c, 2u);
  emit_mme_addr_pair(op.gemm_params.addr_a, 4u);
  emit_mme_addr_pair(op.gemm_params.addr_b, 6u);
  emit_mme_slice(8u, Gaudi2MmeDesc::kNumDwords - 8u);
  if (shadow != nullptr && wreg_pred == 0u) {
    shadow->hw_initialized = true;
  }
}

void build_static_mme_act_qman(std::vector<uint8_t>& prog,
                               std::vector<AddrPatchTarget>& addr_patches,
                               const StaticPredOpRec& op,
                               const Gaudi2MmeDesc& raw_desc,
                               uint64_t wa_sob_addr,
                               bool need_pred_load,
                               const detail::MonRef* engine_mon,
                               const detail::SobRef* pipe_sobs,
                               const std::vector<detail::InlineSobWait>* inline_waits,
                               const std::array<uint16_t, detail::kStaticNumPipeSobs>& core_uncond_waited,
                               int16_t signal_sob_slot,
                               bool is_last_act,
                               bool emit_comp_signal,
                               uint8_t comp_pred_id,
                               bool wreg_uncond,
                               MmeRegShadow* shadow,
                               bool force_qman_pred0 = false) {
  const uint8_t pred = force_qman_pred0 ? 0u : op.predicate.pred_id;
  const uint8_t wreg_pred = (wreg_uncond || force_qman_pred0) ? 0u : pred;
  if (inline_waits != nullptr) {
    for (const auto& w : *inline_waits) {
      if (w.sob_slot >= detail::kStaticNumPipeSobs) {
        throw std::logic_error("build_static_mme_act_qman: inline wait sob_slot out of bounds");
      }
      if (w.before_pred_load && core_uncond_waited[w.sob_slot] < w.target) {
        emit_inline_mon_wait(prog, *engine_mon, *pipe_sobs, w, /*pred=*/0u);
      }
    }
  }
  if (need_pred_load && pred != 0u) {
    const size_t addr_off = emit_load_pred(prog, op.predicate.line.addr);
    if (op.predicate.line.is_patched()) {
      addr_patches.push_back(AddrPatchTarget{
          op.predicate.line.patch_id,
          op.predicate.line.patch_offset,
          addr_off,
          addr_off + 4u,
          detail::PatchBlobKind::Mme,
          detail::kPredicateLineBytes,
      });
    }
  }

  if (inline_waits != nullptr) {
    for (const auto& w : *inline_waits) {
      if (!w.before_pred_load && core_uncond_waited[w.sob_slot] < w.target) {
        emit_inline_mon_wait(prog, *engine_mon, *pipe_sobs, w, w.unconditional ? 0u : pred);
      }
    }
  }

  const Gaudi2MmeDesc desc = prepare_static_mme_desc(
      raw_desc, wa_sob_addr, pipe_sobs, signal_sob_slot, op.predicate.is_grouped());
  emit_static_mme_desc(prog, &addr_patches, op, raw_desc, desc, wreg_pred,
                       /*emit_patches=*/true, shadow);

  // MME_COMMIT copy_and_inc (0x3FF) atomically latches 0xB008..0xB2DC into MME's internal
  // activation FIFO so multi-activation batched GEMMs pipeline with eb=false (data hazards
  // are fenced via inline so0 -> FENCE3, and epoch end drains via done_sob eb=true).
  emit_wreg32(prog, kMmeCommitOff, kMmeCommitRegNormal,
              /*swtc=*/false, /*mb=*/true, /*eb=*/false, pred);

  if (is_last_act && signal_sob_slot >= 0) {
    const uint64_t sob_mmio = pipe_sobs->mmio_addr(static_cast<uint32_t>(signal_sob_slot));
    if (op.predicate.is_grouped()) {
      // Grouped mutually-exclusive MME op: eb=true drains all committed master+slave activations
      // of the ONE active member and increments the shared group SOB by +1/master (+2 total);
      // skipped members drop this predicated MSG_LONG in 1 QMAN cycle.
      emit_msg_long(prog, sob_mmio, kGaudi2SobAdd1, pred, /*eb=*/true, /*mb=*/true);
      if (emit_comp_signal && comp_pred_id != 0u) {
        emit_msg_long(prog, sob_mmio, kGaudi2SobAdd1, comp_pred_id,
                      /*eb=*/false, /*mb=*/true);
      }
    } else if (emit_comp_signal && comp_pred_id != 0u) {
      const uint32_t add_n =
          detail::encode_sob_add(static_cast<int16_t>(op.mme_acts.size()), /*is_long=*/false);
      emit_msg_long(prog, sob_mmio, add_n, comp_pred_id,
                    /*eb=*/false, /*mb=*/true);
    }
  }
}

void append_static_group_chunk_into_blob(
    std::vector<std::vector<uint8_t>>& progs,
    std::vector<std::vector<AddrPatchTarget>>& core_addr_patches,
    std::vector<std::vector<SrfPatchTarget>>& core_srf_patches,
    uint64_t seg_done_sob_mmio,
    uint64_t zero_pred_line_va,
    bool restore_predicates,
    bool emit_done_signal,
    std::vector<uint8_t>& out_code,
    std::vector<uint8_t>& out_meta,
    std::vector<AddrPatchTarget>& out_addr_patches,
    std::vector<SrfPatchTarget>& out_srf_patches) {
  const uint32_t num_engines = static_cast<uint32_t>(progs.size());
  std::vector<uint32_t> offsets(num_engines, 0u);
  std::vector<uint32_t> sizes(num_engines, 0u);

  for (uint32_t i = 0u; i < num_engines; ++i) {
    if (restore_predicates) {
      // Gaudi2 Pitfall #24: every engine that ran PACKET_LOAD_AND_EXE MUST restore
      // pred[0..31] = 0 before returning to ARC CQ so subsequent Dynamic-WD ops
      // never observe corrupted pred[1..2] == 1.
      emit_load_pred(progs[i], zero_pred_line_va);
    }
    if (emit_done_signal) {
      emit_msg_long(progs[i], seg_done_sob_mmio, kGaudi2SobAdd1,
                    /*pred=*/0u, /*eb=*/true, /*mb=*/true);
    }
    emit_nop(progs[i], /*swtc=*/true, /*mb=*/true, /*eb=*/true);

    if (progs[i].size() > detail::kStaticProgMaxBytes) {
      throw std::runtime_error(
          "Static-CQ QMAN program size (" + std::to_string(progs[i].size()) +
          " B) exceeds 8191B Gaudi2 hardware limit");
    }
    const size_t off = align_up(out_code.size(), 64u);
    out_code.resize(off, 0u);
    offsets[i] = detail::checked_narrow_u32(off, "append_static_group_chunk_into_blob");
    sizes[i] = static_cast<uint32_t>(progs[i].size());
    out_code.insert(out_code.end(), progs[i].begin(), progs[i].end());

    for (auto p : core_addr_patches[i]) {
      p.lo_word_off += off;
      p.hi_word_off += off;
      out_addr_patches.push_back(p);
    }
    for (auto s : core_srf_patches[i]) {
      s.val_word_off += off;
      out_srf_patches.push_back(s);
    }
  }

  out_meta.assign(512u, 0u);
  for (size_t part = 0u; part < 2u; ++part) {
    eng_arc_cmd_list_size_t hdr{};
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.cmd_type = ECB_CMD_LIST_SIZE;
    hdr.topology_start = 1u;
    hdr.list_size = STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;
    std::memcpy(out_meta.data() + part * 256u, &hdr, sizeof(hdr));
  }
  {
    eng_arc_cmd_nop_t dyn_nop{};
    std::memset(&dyn_nop, 0, sizeof(dyn_nop));
    dyn_nop.cmd_type = ECB_CMD_NOP;
    dyn_nop.switch_cq = 1u;
    dyn_nop.yield = 1u;
    dyn_nop.padding = (256u - 8u) / 4u;
    std::memcpy(out_meta.data() + 4u, &dyn_nop, sizeof(dyn_nop));
  }
  size_t stat_off = 256u + sizeof(eng_arc_cmd_list_size_t);
  for (uint32_t i = 0u; i < num_engines; ++i) {
    eng_arc_cmd_static_desc_v2_t sd{};
    std::memset(&sd, 0, sizeof(sd));
    sd.cmd_type = ECB_CMD_STATIC_DESC_V2;
    sd.yield = (i + 1u == num_engines) ? 1u : 0u;
    sd.cpu_index = i;
    sd.size = sizes[i];
    sd.addr_index = 0u;  // base[0]
    sd.addr_offset = offsets[i];
    std::memcpy(out_meta.data() + stat_off, &sd, sizeof(sd));
    stat_off += sizeof(sd);
  }
  const size_t rem = 512u - stat_off;
  if (rem > 0u) {
    eng_arc_cmd_nop_t pad{};
    std::memset(&pad, 0, sizeof(pad));
    pad.cmd_type = ECB_CMD_NOP;
    pad.switch_cq = 0u;
    pad.padding = static_cast<uint32_t>((rem / 4u) - 1u);
    std::memcpy(out_meta.data() + stat_off, &pad, sizeof(pad));
  }
}

// =============================================================================
// Custom Engine ARC Conditional Dispatch (GRT_ARC1 v2: opcodes 9, 10, 11)
//   - Opcode 11 (ECB_CMD_LOAD_PRED, 8 B): hardware DMA burst from 48 MiB SRAM
//     to local Engine ARC DCCM pred_cache (0x80003000..0x80006FFF, 64 lines),
//     optional reset of DCCM logical-clock sob_exp[0..127] (0x80007E00).
//   - Opcode  9 (ECB_CMD_COND_DESC, 12 B): 1-cycle DCCM predicate test; on RUN
//     pushes Static-CQ descriptor (if size>0) and optionally increments
//     sob_exp[sob_slot] += sob_inc. On SKIP: ~10 ns, zero AXI/LBU/QMAN traffic.
//   - Opcode 10 (ECB_CMD_WAIT_SOB, 8 B): static target wait (use_exp=0) or
//     predicate-gated dynamic sob_exp[sob_slot] wait (use_exp=1).
// =============================================================================
inline constexpr uint8_t kEcbCmdCondDesc = 9u;
inline constexpr uint8_t kEcbCmdWaitSob = 10u;
inline constexpr uint8_t kEcbCmdLoadPred = 11u;
inline constexpr uint16_t kArcPredAlways = 0xFFFu;
inline constexpr uint32_t kArcMaxPredLines = 64u;
inline constexpr uint64_t kGaudi2CfgBase = 0x1000007FF8000000ull;

struct alignas(4) EngArcCmdCondDesc {
  uint32_t cmd_type : 4;       // = 9
  uint32_t yield : 1;
  uint32_t invert : 1;         // 0 = run if (dccm_pred & 1) != 0; 1 = run if == 0
  uint32_t has_sob_inc : 1;    // 1 = on RUN, sob_exp[sob_slot] += sob_inc in DCCM
  uint32_t reserved : 1;
  uint32_t cpu_index : 8;      // 0..N-1 or 0xFE
  uint32_t size : 13;          // QMAN descriptor size in bytes (0 = sob_exp-only update)
  uint32_t addr_index : 3;     // recipe_base[addr_index]
  uint32_t addr_offset;        // QMAN descriptor byte offset from recipe_base[addr_index]
  uint32_t pred_and_sob;       // pred_word_idx:12 | (sob_slot:7 << 12) | (sob_inc:13 << 19)
} __attribute__((packed));
static_assert(sizeof(EngArcCmdCondDesc) == 12u, "Unexpected EngArcCmdCondDesc size");

struct alignas(4) EngArcCmdWaitSob {
  uint32_t word0;         // use_exp=0: static target; use_exp=1: dynamic sob_exp[sob_slot]
  uint32_t sob_lbu_addr;  // 0xF0000000u + (sob_mmio - kGaudi2CfgBase)
} __attribute__((packed));
static_assert(sizeof(EngArcCmdWaitSob) == 8u, "Unexpected EngArcCmdWaitSob size");

struct alignas(4) EngArcCmdLoadPred {
  uint32_t word0;          // cmd_type=11 | yield<<4 | reset_sobs<<5 | cpu_index<<8 | (n-1)<<16 | slot<<22
  uint32_t sram_byte_off;  // 256B-aligned offset into 48 MiB SRAM
} __attribute__((packed));
static_assert(sizeof(EngArcCmdLoadPred) == 8u, "Unexpected EngArcCmdLoadPred size");

inline uint32_t sob_mmio_to_arc_lbu(uint64_t sob_mmio) {
  if (sob_mmio < kGaudi2CfgBase || (sob_mmio - kGaudi2CfgBase) >= 0x10000000ull) {
    throw std::logic_error("ARC LBU SOB address out of Gaudi2 CFG range");
  }
  return 0xF0000000u + static_cast<uint32_t>(sob_mmio - kGaudi2CfgBase);
}

struct ArcEcbEntry {
  enum class Kind : uint8_t { StaticDesc, WaitSob, CondDesc, LoadPred };
  Kind kind = Kind::StaticDesc;
  uint32_t addr_offset = 0;      // StaticDesc/CondDesc addr_offset OR LoadPred sram_byte_off
  uint16_t size = 0;             // StaticDesc/CondDesc QMAN size
  uint16_t wait_target = 0;      // WaitSob static target (use_exp==0)
  uint16_t pred_word_idx = kArcPredAlways;  // DCCM pred_cache word index (0..4095)
  uint16_t sob_inc = 0;          // CondDesc sob_exp increment (0..8191)
  uint8_t sob_slot = 0;          // 0..127
  uint8_t num_lines = 0;         // LoadPred: 1..64
  uint8_t dst_line_slot = 0;     // LoadPred: 0..63
  bool use_exp = false;          // WaitSob: dynamic sob_exp mode
  bool cond_gate = false;        // WaitSob(use_exp=1): gate wait on pred_word_idx
  bool has_sob_inc = false;      // CondDesc: update sob_exp[sob_slot] += sob_inc on RUN
  bool reset_sobs = false;       // LoadPred: zero sob_exp[0..127]
  bool invert = false;
  uint32_t sob_lbu_addr = 0;
};

void pack_per_engine_static_ecb(
    const std::vector<std::vector<ArcEcbEntry>>& per_engine,
    std::vector<uint8_t>& out_meta,
    bool& out_single_static_chunk,
    uint16_t& out_stat_eng_offset_chunks) {
  const uint32_t num_engines = static_cast<uint32_t>(per_engine.size());
  std::vector<std::vector<uint8_t>> eng_bufs(num_engines);
  size_t max_chunks = 1u;

  auto emit_nop_pad = [](std::vector<uint8_t>& buf, size_t rem_bytes) {
    if (rem_bytes == 0u) return;
    if ((rem_bytes & 3u) != 0u || rem_bytes < sizeof(eng_arc_cmd_nop_t)) {
      throw std::logic_error("pack_per_engine_static_ecb: unaligned ECB remainder");
    }
    eng_arc_cmd_nop_t pad{};
    std::memset(&pad, 0, sizeof(pad));
    pad.cmd_type = ECB_CMD_NOP;
    pad.switch_cq = 0u;
    pad.padding = static_cast<uint32_t>((rem_bytes / 4u) - 1u);
    const auto* pad_bytes = reinterpret_cast<const uint8_t*>(&pad);
    buf.insert(buf.end(), pad_bytes, pad_bytes + sizeof(pad));
    if (rem_bytes > sizeof(pad)) {
      buf.insert(buf.end(), rem_bytes - sizeof(pad), 0u);
    }
  };

  auto append_pod = [](std::vector<uint8_t>& buf, const auto& obj) {
    const auto* p = reinterpret_cast<const uint8_t*>(&obj);
    buf.insert(buf.end(), p, p + sizeof(obj));
  };

  for (uint32_t e = 0u; e < num_engines; ++e) {
    auto& buf = eng_bufs[e];
    buf.reserve(512u);
    // Chunk 0 header: ECB_CMD_LIST_SIZE (patched once final size is known).
    eng_arc_cmd_list_size_t hdr{};
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.cmd_type = ECB_CMD_LIST_SIZE;
    hdr.topology_start = 1u;
    append_pod(buf, hdr);

    const auto& cmds = per_engine[e];
    for (size_t ci = 0u; ci < cmds.size(); ++ci) {
      const auto& cmd = cmds[ci];
      const bool is_last = (ci + 1u == cmds.size());
      const size_t cmd_sz = (cmd.kind == ArcEcbEntry::Kind::CondDesc) ? 12u : 8u;
      const size_t in_chunk = buf.size() & 255u;
      if (in_chunk + cmd_sz > 256u) {
        emit_nop_pad(buf, 256u - in_chunk);
      }
      if (cmd.kind == ArcEcbEntry::Kind::StaticDesc) {
        eng_arc_cmd_static_desc_v2_t sd{};
        std::memset(&sd, 0, sizeof(sd));
        sd.cmd_type = ECB_CMD_STATIC_DESC_V2;
        sd.yield = is_last ? 1u : 0u;
        sd.cpu_index = e;
        sd.size = cmd.size;
        sd.addr_index = 0u;
        sd.addr_offset = cmd.addr_offset;
        append_pod(buf, sd);
      } else if (cmd.kind == ArcEcbEntry::Kind::WaitSob) {
        EngArcCmdWaitSob ws{};
        if (!cmd.use_exp) {
          ws.word0 = static_cast<uint32_t>(kEcbCmdWaitSob) |
                     (is_last ? (1u << 4) : 0u) |
                     ((e & 0xFFu) << 8) |
                     ((static_cast<uint32_t>(cmd.wait_target) & 0x7FFFu) << 16);
        } else {
          ws.word0 = static_cast<uint32_t>(kEcbCmdWaitSob) |
                     (is_last ? (1u << 4) : 0u) |
                     (1u << 5) |
                     (cmd.cond_gate ? (1u << 6) : 0u) |
                     (cmd.invert ? (1u << 7) : 0u) |
                     ((static_cast<uint32_t>(cmd.sob_slot) & 0x7Fu) << 8) |
                     ((static_cast<uint32_t>(cmd.pred_word_idx) & 0xFFFu) << 16);
        }
        ws.sob_lbu_addr = cmd.sob_lbu_addr;
        append_pod(buf, ws);
      } else if (cmd.kind == ArcEcbEntry::Kind::LoadPred) {
        if (cmd.num_lines == 0u || cmd.num_lines > kArcMaxPredLines ||
            cmd.dst_line_slot + cmd.num_lines > kArcMaxPredLines ||
            (cmd.addr_offset & 255u) != 0u) {
          throw std::logic_error("pack_per_engine_static_ecb: invalid LoadPred parameters");
        }
        EngArcCmdLoadPred lp{};
        lp.word0 = static_cast<uint32_t>(kEcbCmdLoadPred) |
                   (is_last ? (1u << 4) : 0u) |
                   (cmd.reset_sobs ? (1u << 5) : 0u) |
                   ((e & 0xFFu) << 8) |
                   ((static_cast<uint32_t>(cmd.num_lines - 1u) & 0x3Fu) << 16) |
                   ((static_cast<uint32_t>(cmd.dst_line_slot) & 0x3Fu) << 22);
        lp.sram_byte_off = cmd.addr_offset;
        append_pod(buf, lp);
      } else {
        if (cmd.sob_inc > 8191u || cmd.sob_slot >= detail::kStaticNumPipeSobs) {
          throw std::logic_error("pack_per_engine_static_ecb: CondDesc sob field out of range");
        }
        EngArcCmdCondDesc cd{};
        std::memset(&cd, 0, sizeof(cd));
        cd.cmd_type = kEcbCmdCondDesc;
        cd.yield = is_last ? 1u : 0u;
        cd.invert = cmd.invert ? 1u : 0u;
        cd.has_sob_inc = cmd.has_sob_inc ? 1u : 0u;
        cd.cpu_index = e;
        cd.size = cmd.size;
        cd.addr_index = 0u;
        cd.addr_offset = cmd.addr_offset;
        cd.pred_and_sob =
            (static_cast<uint32_t>(cmd.pred_word_idx) & 0xFFFu) |
            ((static_cast<uint32_t>(cmd.sob_slot) & 0x7Fu) << 12) |
            ((static_cast<uint32_t>(cmd.sob_inc) & 0x1FFFu) << 19);
        append_pod(buf, cd);
      }
    }
    const size_t tail = buf.size() & 255u;
    if (tail != 0u) {
      emit_nop_pad(buf, 256u - tail);
    }
    if (buf.size() > 0x20000u) {
      throw std::runtime_error("pack_per_engine_static_ecb: per-engine Static ECB exceeds 128 KiB");
    }
    hdr.list_size = static_cast<uint32_t>(buf.size());
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    max_chunks = std::max(max_chunks, buf.size() / 256u);
  }

  if (max_chunks > 0xFFFFu) {
    throw std::runtime_error("pack_per_engine_static_ecb: chunk stride exceeds uint16");
  }
  // When single_static_chunk == 0 (max_chunks >= 2), Engine ARC speculatively prefetches
  // Chunk 1 before parsing Chunk 0's ECB_CMD_LIST_SIZE; ensure every engine has list_size
  // >= 512 so its DMA completion ring always drains the prefetched Chunk 1 handle cleanly.
  if (max_chunks >= 2u) {
    for (uint32_t e = 0u; e < num_engines; ++e) {
      if (eng_bufs[e].size() < 512u) {
        emit_nop_pad(eng_bufs[e], 256u);
        eng_arc_cmd_list_size_t hdr{};
        std::memcpy(&hdr, eng_bufs[e].data(), sizeof(hdr));
        hdr.list_size = static_cast<uint32_t>(eng_bufs[e].size());
        std::memcpy(eng_bufs[e].data(), &hdr, sizeof(hdr));
      }
    }
  }
  out_single_static_chunk = (max_chunks == 1u);
  out_stat_eng_offset_chunks = static_cast<uint16_t>(max_chunks);
  out_meta.assign((1u + static_cast<size_t>(num_engines) * max_chunks) * 256u, 0u);

  // Chunk 0: 256B Dynamic ECB (switch_cq=1, yield=1).
  {
    eng_arc_cmd_list_size_t dhdr{};
    std::memset(&dhdr, 0, sizeof(dhdr));
    dhdr.cmd_type = ECB_CMD_LIST_SIZE;
    dhdr.topology_start = 1u;
    dhdr.list_size = STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;
    std::memcpy(out_meta.data(), &dhdr, sizeof(dhdr));

    eng_arc_cmd_nop_t dyn_nop{};
    std::memset(&dyn_nop, 0, sizeof(dyn_nop));
    dyn_nop.cmd_type = ECB_CMD_NOP;
    dyn_nop.switch_cq = 1u;
    dyn_nop.yield = 1u;
    dyn_nop.padding = (256u - 8u) / 4u;
    std::memcpy(out_meta.data() + 4u, &dyn_nop, sizeof(dyn_nop));
  }

  for (uint32_t e = 0u; e < num_engines; ++e) {
    const size_t dst_off = (1u + static_cast<size_t>(e) * max_chunks) * 256u;
    std::memcpy(out_meta.data() + dst_off, eng_bufs[e].data(), eng_bufs[e].size());
  }
}

bool static_pred_ops_have_hazard(const StaticPredOpRec& a,
                                 const StaticPredOpRec& b) noexcept {
  auto list_overlaps = [](const std::vector<detail::Interval>& x,
                          const std::vector<detail::Interval>& y) -> bool {
    for (const auto& ix : x) {
      for (const auto& iy : y) {
        if (ix.overlaps_same_domain(iy)) return true;
      }
    }
    return false;
  };
  return list_overlaps(a.writes, b.reads) ||
         list_overlaps(a.reads, b.writes) ||
         list_overlaps(a.writes, b.writes);
}

struct StaticPredHostPlan {
  std::vector<std::vector<detail::TpcCoreBox>> op_boxes;
  std::vector<detail::StaticPredOpSummary> summaries;
  detail::StaticPredDagPlan dag;
};

StaticPredHostPlan build_static_pred_host_plan(const std::vector<StaticPredOpRec>& ops) {
  StaticPredHostPlan plan{};
  const size_t n_ops = ops.size();
  plan.op_boxes.resize(n_ops);
  plan.summaries.resize(n_ops);
  for (size_t i = 0u; i < n_ops; ++i) {
    auto& sum = plan.summaries[i];
    sum.is_tpc = !ops[i].is_mme;
    sum.predicate = ops[i].predicate;
    if (!ops[i].is_mme) {
      plan.op_boxes[i] =
          detail::compute_tpc_core_boxes(ops[i].tpc_params, ops[i].tpc_params.core_range);
      uint32_t mask = 0u;
      for (const auto& cb : plan.op_boxes[i]) {
        mask |= (1u << cb.core_id);
      }
      sum.core_mask = mask;
      sum.signal_delta = static_cast<uint16_t>(plan.op_boxes[i].size());
    } else {
      sum.core_mask = 0x3u;
      sum.signal_delta = ops[i].predicate.is_grouped()
          ? static_cast<uint16_t>(detail::kStaticNumMmeCores)
          : static_cast<uint16_t>(ops[i].mme_acts.size() * detail::kStaticNumMmeCores);
    }
    // Precompute the last op index <= i that writes ops[i].predicate.line so the pairwise
    // mutex-group check below runs in O(1) instead of an O(N^3) inner scan.
    size_t last_pred_line_writer = std::numeric_limits<size_t>::max();
    if (ops[i].predicate.active()) {
      const detail::Interval pl_iv = detail::Interval::make(
          ops[i].predicate.line, detail::kPredicateLineBytes);
      for (size_t k = i + 1u; k-- > 0u;) {
        bool hit = false;
        for (const auto& wiv : ops[k].writes) {
          if (wiv.overlaps_same_domain(pl_iv)) {
            hit = true;
            break;
          }
        }
        if (hit) {
          last_pred_line_writer = k;
          break;
        }
      }
    }
    for (size_t j = 0u; j < i; ++j) {
      if (detail::same_mutex_group_distinct(ops[j].predicate, ops[i].predicate)) {
        // Two members of the same runtime mutex group cannot both execute unless an op in
        // [j, i] rewrote their predicate line (including self-write by ops[j] or ops[i],
        // since PACKET_LOAD_AND_EXE runs unconditionally with pred=0).
        if (last_pred_line_writer == std::numeric_limits<size_t>::max() ||
            last_pred_line_writer < j) {
          continue;
        }
      }
      if (static_pred_ops_have_hazard(ops[j], ops[i])) {
        sum.hazard_preds.push_back(j);
        if (ops[i].predicate.active()) {
          const detail::Interval pl_iv = detail::Interval::make(
              ops[i].predicate.line, detail::kPredicateLineBytes);
          for (const auto& wiv : ops[j].writes) {
            if (wiv.overlaps_same_domain(pl_iv)) {
              sum.pred_line_preds.push_back(j);
              break;
            }
          }
        }
      }
    }
  }
  plan.dag = detail::plan_static_pred_inline_dag(plan.summaries);
  return plan;
}

StaticPredSegment pack_static_pred_ops(const Device& dev,
                                       const std::vector<StaticPredOpRec>& ops,
                                       size_t num_patch_slots,
                                       bool upload_to_device,
                                       size_t max_epochs = std::numeric_limits<size_t>::max(),
                                       const std::vector<uint8_t>* patch_bound = nullptr,
                                       const std::vector<uint64_t>* patch_bases = nullptr,
                                       const StaticPredHostPlan* preplanned = nullptr) {
  StaticPredSegment out{};
  if (ops.empty()) return out;

  const uint64_t sram_base = dev.props().sram_base;
  const uint64_t sram_size = dev.props().sram_size;

  bool any_pred_active = false;
  for (const auto& op : ops) {
    if (op.predicate.active()) {
      any_pred_active = true;
      break;
    }
  }

  // Pass 1: Pure-host TPC core boxes, exact pairwise hazard edges, and inline SOB/Fence DAG.
  StaticPredHostPlan owned_plan;
  const StaticPredHostPlan& plan =
      preplanned ? *preplanned : (owned_plan = build_static_pred_host_plan(ops));
  const auto& op_boxes = plan.op_boxes;
  const auto& summaries = plan.summaries;
  const auto& dag = plan.dag;

  struct ArcV2Unit {
    size_t op_begin = 0;  // relative to ep.op_begin
    size_t op_end = 0;    // exclusive (op_end - op_begin > 1 iff contiguous mutex group)
    bool is_cond = false;
    bool is_grouped = false;
    uint16_t eff_pred_word = kArcPredAlways;  // DCCM pred_cache word index (0..4095) or Always
    uint16_t delta = 0;
    int16_t chain = -1;
    uint32_t prod_idx = 0;  // index in chain_prods[chain]
    std::vector<size_t> preds;
  };
  struct ArcV2Plan {
    bool valid = false;
    std::vector<uint32_t> unique_lines;         // sorted 256B-aligned SRAM byte offsets
    std::vector<uint32_t> line_last_writer_u;   // unit index writing line, or UINT32_MAX
    std::vector<ArcV2Unit> units;
    std::vector<size_t> op_to_unit;             // indexed by rel = i - ep.op_begin
    std::vector<int16_t> op_sob_slot;           // indexed by rel
    std::vector<uint16_t> op_pred_word;         // indexed by rel (op's own pred_id word)
    size_t reach_words = 0;
    std::vector<uint64_t> unit_reach;           // flattened [U * reach_words]
    uint32_t num_chains = 0;
    std::vector<std::vector<std::pair<uint16_t, uint16_t>>> chain_prods;  // (pred_word, delta)
    std::vector<std::vector<uint32_t>> chain_prod_units;                  // unit index per prod
  };

  const bool hw_arc_cond_ok = dev.props().arc_cond_dispatch;
  auto try_build_arc_v2_plan = [&](size_t ep_begin, size_t ep_end) -> ArcV2Plan {
    ArcV2Plan arc_plan{};
    if (!hw_arc_cond_ok || ep_begin >= ep_end) return arc_plan;
    const size_t ep_len = ep_end - ep_begin;
    // Conservative bound so per-engine Static ECB stays well below 128 KiB.
    if (ep_len > 4096u) return arc_plan;
    bool ep_has_pred = false;
    bool ok = true;
    std::vector<uint32_t> line_offs;
    for (size_t i = ep_begin; i < ep_end; ++i) {
      if (!ops[i].predicate.active()) continue;
      ep_has_pred = true;
      const AddrRef& pl = ops[i].predicate.line;
      if (pl.is_patched() || !detail::is_sram_addr(pl.addr, sram_base, sram_size) ||
          ((pl.addr - sram_base) & 255ull) != 0ull ||
          (pl.addr - sram_base) + detail::kPredicateLineBytes > static_cast<uint64_t>(sram_size)) {
        ok = false;
        break;
      }
      line_offs.push_back(static_cast<uint32_t>(pl.addr - sram_base));
      const detail::Interval pl_iv = detail::Interval::make(pl, detail::kPredicateLineBytes);
      for (size_t j = ep_begin; j < ep_end; ++j) {
        bool writes_pl = false;
        for (const auto& wiv : ops[j].writes) {
          if (wiv.overlaps_same_domain(pl_iv)) {
            writes_pl = true;
            break;
          }
        }
        if (!writes_pl) continue;
        if (j >= i || ops[j].predicate.active()) {
          ok = false;
          break;
        }
      }
      if (!ok) break;
    }
    if (!ep_has_pred || !ok) return arc_plan;

    std::sort(line_offs.begin(), line_offs.end());
    line_offs.erase(std::unique(line_offs.begin(), line_offs.end()), line_offs.end());
    if (line_offs.size() > kArcMaxPredLines) return arc_plan;
    arc_plan.unique_lines = std::move(line_offs);
    auto find_line_slot = [&](uint64_t sram_addr) -> uint32_t {
      const uint32_t off = static_cast<uint32_t>(sram_addr - sram_base);
      auto it = std::lower_bound(arc_plan.unique_lines.begin(),
                                 arc_plan.unique_lines.end(), off);
      return static_cast<uint32_t>(it - arc_plan.unique_lines.begin());
    };

    arc_plan.op_to_unit.assign(ep_len, 0u);
    arc_plan.op_pred_word.assign(ep_len, kArcPredAlways);
    for (size_t rel = 0u; rel < ep_len; ) {
      const size_t gi = ep_begin + rel;
      const auto& op0 = ops[gi];
      size_t run_end = rel + 1u;
      bool grouped_run = false;
      if (op0.predicate.active() && op0.predicate.is_grouped()) {
        while (run_end < ep_len) {
          const size_t gj = ep_begin + run_end;
          const auto& opj = ops[gj];
          if (!opj.predicate.active() || !opj.predicate.is_grouped() ||
              opj.is_mme != op0.is_mme ||
              opj.predicate.line.addr != op0.predicate.line.addr ||
              opj.predicate.group_pred_id != op0.predicate.group_pred_id ||
              summaries[gj].signal_delta != summaries[gi].signal_delta) {
            break;
          }
          ++run_end;
        }
        grouped_run = (run_end > rel + 1u) || op0.predicate.is_grouped();
      }
      const size_t uid = arc_plan.units.size();
      ArcV2Unit u{};
      u.op_begin = rel;
      u.op_end = run_end;
      u.is_cond = op0.predicate.active();
      u.is_grouped = grouped_run;
      u.delta = summaries[gi].signal_delta;
      if (u.is_cond) {
        const uint32_t lslot = find_line_slot(op0.predicate.line.addr);
        const uint8_t eff_pid =
            grouped_run ? op0.predicate.group_pred_id : op0.predicate.pred_id;
        u.eff_pred_word = static_cast<uint16_t>(lslot * 64u + eff_pid);
        for (size_t k = rel; k < run_end; ++k) {
          arc_plan.op_pred_word[k] =
              static_cast<uint16_t>(lslot * 64u + ops[ep_begin + k].predicate.pred_id);
        }
      }
      for (size_t k = rel; k < run_end; ++k) {
        arc_plan.op_to_unit[k] = uid;
      }
      arc_plan.units.push_back(std::move(u));
      rel = run_end;
    }

    for (size_t u1 = 0u; u1 < arc_plan.units.size(); ++u1) {
      if (!arc_plan.units[u1].is_grouped) continue;
      const auto& op1 = ops[ep_begin + arc_plan.units[u1].op_begin];
      for (size_t u2 = u1 + 1u; u2 < arc_plan.units.size(); ++u2) {
        if (!arc_plan.units[u2].is_grouped) continue;
        const auto& op2 = ops[ep_begin + arc_plan.units[u2].op_begin];
        if (op1.predicate.line.addr == op2.predicate.line.addr &&
            op1.predicate.group_pred_id == op2.predicate.group_pred_id &&
            op1.is_mme == op2.is_mme) {
          return arc_plan;
        }
      }
    }

    const size_t U = arc_plan.units.size();
    arc_plan.line_last_writer_u.assign(arc_plan.unique_lines.size(), UINT32_MAX);
    for (size_t l = 0u; l < arc_plan.unique_lines.size(); ++l) {
      const detail::Interval pl_iv = detail::Interval::make(
          AddrRef(sram_base + arc_plan.unique_lines[l]), detail::kPredicateLineBytes);
      for (size_t rel = 0u; rel < ep_len; ++rel) {
        for (const auto& wiv : ops[ep_begin + rel].writes) {
          if (wiv.overlaps_same_domain(pl_iv)) {
            arc_plan.line_last_writer_u[l] = static_cast<uint32_t>(arc_plan.op_to_unit[rel]);
            break;
          }
        }
      }
    }

    std::vector<uint8_t> unit_needs_sig(U, 0u);
    for (size_t u_idx = 0u; u_idx < U; ++u_idx) {
      auto& u = arc_plan.units[u_idx];
      for (size_t rel = u.op_begin; rel < u.op_end; ++rel) {
        for (size_t hj : summaries[ep_begin + rel].hazard_preds) {
          if (hj < ep_begin || hj >= ep_end) continue;
          const size_t pu = arc_plan.op_to_unit[hj - ep_begin];
          if (pu == u_idx) continue;
          if (std::find(u.preds.begin(), u.preds.end(), pu) == u.preds.end()) {
            u.preds.push_back(pu);
            unit_needs_sig[pu] = 1u;
          }
        }
      }
    }
    for (uint32_t wu : arc_plan.line_last_writer_u) {
      if (wu != UINT32_MAX) unit_needs_sig[wu] = 1u;
    }

    const size_t rw = (U + 63u) / 64u;
    arc_plan.reach_words = rw;
    arc_plan.unit_reach.assign(U * rw, 0ull);
    auto test_reach = [&](size_t u_idx, size_t anc) -> bool {
      return ((arc_plan.unit_reach[u_idx * rw + (anc >> 6)] >> (anc & 63u)) & 1ull) != 0ull;
    };
    std::vector<size_t> chain_tail;
    std::vector<uint32_t> chain_sum;
    for (size_t u_idx = 0u; u_idx < U; ++u_idx) {
      auto& u = arc_plan.units[u_idx];
      uint64_t* dst_r = arc_plan.unit_reach.data() + u_idx * rw;
      for (size_t p : u.preds) {
        const uint64_t* src_r = arc_plan.unit_reach.data() + p * rw;
        for (size_t w = 0u; w < rw; ++w) dst_r[w] |= src_r[w];
        dst_r[p >> 6] |= (1ull << (p & 63u));
      }
      if (!unit_needs_sig[u_idx]) continue;
      if (u.delta == 0u || u.delta > 8191u) return arc_plan;
      int32_t best_c = -1;
      bool best_direct = false;
      for (size_t c = 0u; c < chain_tail.size(); ++c) {
        const size_t t = chain_tail[c];
        if (!test_reach(u_idx, t)) continue;
        if (chain_sum[c] + static_cast<uint32_t>(u.delta) > 32000u) continue;
        const bool is_direct =
            (std::find(u.preds.begin(), u.preds.end(), t) != u.preds.end());
        if (best_c < 0 || (is_direct && !best_direct)) {
          best_c = static_cast<int32_t>(c);
          best_direct = is_direct;
          if (best_direct) break;
        }
      }
      if (best_c < 0) {
        if (chain_tail.size() >= detail::kStaticNumPipeSobs) return arc_plan;
        best_c = static_cast<int32_t>(chain_tail.size());
        chain_tail.push_back(u_idx);
        chain_sum.push_back(u.delta);
        arc_plan.chain_prods.emplace_back();
        arc_plan.chain_prod_units.emplace_back();
      } else {
        chain_tail[static_cast<size_t>(best_c)] = u_idx;
        chain_sum[static_cast<size_t>(best_c)] += u.delta;
      }
      u.chain = static_cast<int16_t>(best_c);
      u.prod_idx = static_cast<uint32_t>(arc_plan.chain_prods[static_cast<size_t>(best_c)].size());
      arc_plan.chain_prods[static_cast<size_t>(best_c)].push_back({u.eff_pred_word, u.delta});
      arc_plan.chain_prod_units[static_cast<size_t>(best_c)].push_back(static_cast<uint32_t>(u_idx));
    }

    arc_plan.num_chains = static_cast<uint32_t>(chain_tail.size());
    arc_plan.op_sob_slot.assign(ep_len, -1);
    for (const auto& u : arc_plan.units) {
      for (size_t rel = u.op_begin; rel < u.op_end; ++rel) {
        arc_plan.op_sob_slot[rel] = u.chain;
      }
    }
    arc_plan.valid = true;
    return arc_plan;
  };

  // Try whole-segment ARC V2 epoch fusion when stock QMAN split into multiple epochs solely
  // due to its 128-SOB limit; chain-SOB coloring compresses 9+ epochs (e.g. Indexer/MoE) to 1!
  ArcV2Plan fused_arc_plan{};
  std::vector<detail::StaticPredEpochSummary> effective_epochs;
  if (hw_arc_cond_ok && dag.epochs.size() > 1u) {
    fused_arc_plan = try_build_arc_v2_plan(0u, ops.size());
  }
  const bool use_fused_single_epoch = fused_arc_plan.valid;
  if (use_fused_single_epoch) {
    effective_epochs.push_back(
        detail::StaticPredEpochSummary{0u, ops.size(), fused_arc_plan.num_chains});
  } else {
    effective_epochs = dag.epochs;
  }

  if (effective_epochs.size() > max_epochs) {
    throw std::invalid_argument(
        "Graph::compile(): Fork-Join window exceeds " +
        std::to_string(kMaxConcurrentForkComputeSegs) +
        " concurrent Compute epochs before joining Comm (StaticPredCompute split into " +
        std::to_string(effective_epochs.size()) + " epochs, remaining headroom " +
        std::to_string(max_epochs) + ")");
  }
  if (num_patch_slots > 0u) {
    if (use_fused_single_epoch) {
      // Exact cross-domain alias pairs for the single fused V2 epoch using unit_reach.
      auto push_pair = [&](const detail::Interval& a, const detail::Interval& b) {
        if (a.empty() || b.empty() || a.domain == b.domain) return;
        if (b.key() < a.key()) {
          out.alias_pairs.push_back(detail::UnorderedAliasPair{b, a});
        } else {
          out.alias_pairs.push_back(detail::UnorderedAliasPair{a, b});
        }
      };
      auto push_cross = [&](const std::vector<detail::Interval>& xs,
                            const std::vector<detail::Interval>& ys) {
        for (const auto& x : xs) {
          if (x.empty()) continue;
          for (const auto& y : ys) {
            if (y.empty() || x.domain == y.domain) continue;
            push_pair(x, y);
          }
        }
      };
      const size_t n = ops.size();
      const size_t rw = fused_arc_plan.reach_words;
      auto must_before_fused = [&](size_t j, size_t i) -> bool {
        const size_t uj = fused_arc_plan.op_to_unit[j];
        const size_t ui = fused_arc_plan.op_to_unit[i];
        if (uj == ui) return false;
        return ((fused_arc_plan.unit_reach[ui * rw + (uj >> 6)] >> (uj & 63u)) & 1ull) != 0ull;
      };
      std::vector<detail::Interval> unique_pred_lines;
      std::vector<detail::Interval> unique_writes;
      for (size_t i = 0u; i < n; ++i) {
        push_cross(ops[i].writes, ops[i].reads);
        for (size_t wi = 0u; wi < ops[i].writes.size(); ++wi) {
          if (!ops[i].writes[wi].empty()) unique_writes.push_back(ops[i].writes[wi]);
          for (size_t wj = wi + 1u; wj < ops[i].writes.size(); ++wj) {
            push_pair(ops[i].writes[wi], ops[i].writes[wj]);
          }
        }
        for (size_t j = 0u; j < i; ++j) {
          if (must_before_fused(j, i)) continue;
          push_cross(ops[j].writes, ops[i].reads);
          push_cross(ops[j].writes, ops[i].writes);
          push_cross(ops[j].reads, ops[i].writes);
        }
        if (ops[i].predicate.active()) {
          unique_pred_lines.push_back(
              detail::Interval::make(ops[i].predicate.line, detail::kPredicateLineBytes));
        }
      }
      if (!unique_pred_lines.empty() && !unique_writes.empty()) {
        auto dedup_ivs = [](std::vector<detail::Interval>& v) {
          std::sort(v.begin(), v.end(),
                    [](const detail::Interval& a, const detail::Interval& b) { return a.key() < b.key(); });
          v.erase(std::unique(v.begin(), v.end(),
                              [](const detail::Interval& a, const detail::Interval& b) { return a.key() == b.key(); }),
                  v.end());
        };
        dedup_ivs(unique_pred_lines);
        dedup_ivs(unique_writes);
        push_cross(unique_writes, unique_pred_lines);
      }
      detail::dedup_alias_pairs(out.alias_pairs);
    } else {
      out.alias_pairs = detail::compute_static_pred_alias_pairs(ops, summaries, dag);
    }
  }
  const uint64_t wa_sob_addr = dev.impl().sync_pool().wa_sob_addr();
  const uint64_t seg_done_sob_mmio = dev.impl().static_seg_done_sob().mmio_addr();
  const uint64_t zero_pred_va =
      any_pred_active ? dev.impl().zero_pred_line_addr(dev) : 0ull;
  bool any_pipe_sobs = false;
  for (const auto& ep : effective_epochs) {
    if (ep.num_pipe_sobs_used > 0u) {
      any_pipe_sobs = true;
      break;
    }
  }
  const Device::Impl::StaticPipeSync* pipe_sync =
      any_pipe_sobs ? &dev.impl().static_pipe_sync() : nullptr;

  struct TpcChunkDraft {
    bool has_ops = false;
    std::vector<std::vector<uint8_t>> progs{detail::kStaticNumTpcCores};
    std::vector<std::vector<AddrPatchTarget>> addr_patches{detail::kStaticNumTpcCores};
    std::vector<std::vector<SrfPatchTarget>> srf_patches{detail::kStaticNumTpcCores};
  };
  struct MmeChunkDraft {
    bool has_ops = false;
    std::vector<std::vector<uint8_t>> progs{detail::kStaticNumMmeCores};
    std::vector<std::vector<AddrPatchTarget>> addr_patches{detail::kStaticNumMmeCores};
    std::vector<std::vector<SrfPatchTarget>> srf_patches{detail::kStaticNumMmeCores};
  };

  // Pass 2: Emit each hard-barrier epoch as pipelined <=8191B chunks sharing ONE code blob per group.
  for (size_t ep_idx = 0u; ep_idx < effective_epochs.size(); ++ep_idx) {
    const auto& ep = effective_epochs[ep_idx];
    if (ep.op_begin >= ep.op_end) continue;

    ArcV2Plan arc_plan = use_fused_single_epoch
                             ? std::move(fused_arc_plan)
                             : try_build_arc_v2_plan(ep.op_begin, ep.op_end);
    const bool epoch_use_arc_cond = arc_plan.valid;

    StaticPredSubSeg sub{};
    sub.num_pipe_sobs_used = epoch_use_arc_cond ? arc_plan.num_chains : ep.num_pipe_sobs_used;
    const Device::Impl::StaticPipeSync* ep_pipe_sync =
        (sub.num_pipe_sobs_used > 0u)
            ? (pipe_sync ? pipe_sync : &dev.impl().static_pipe_sync())
            : nullptr;

    auto record_mme_work_for_op = [&](size_t i) {
      const auto& op = ops[i];
      MmeOpRec tmp_rec{};
      populate_mme_work_fields(tmp_rec, op.gemm_params);
      if (op.predicate.active()) {
        if (tmp_rec.flops_valid) {
          sub.work.predicated_unknown_mme_ops += 1u;
          sub.work.predicated_max_bf16_flops += tmp_rec.bf16_flops;
          sub.work.predicated_max_fp16_flops += tmp_rec.fp16_flops;
          sub.work.predicated_max_fp8_flops += tmp_rec.fp8_flops;
        } else {
          sub.work.unknown_dtype_mme_ops += 1u;
        }
        sub.work.unknown_hbm_ops += 1u;
        const detail::Interval pl_iv = detail::Interval::make(
            op.predicate.line, detail::kPredicateLineBytes);
        bool overwritten = false;
        for (size_t j = i; j < ep.op_end && !overwritten; ++j) {
          for (const auto& wiv : ops[j].writes) {
            if (wiv.overlaps_same_domain(pl_iv)) {
              overwritten = true;
              break;
            }
          }
        }
        if (!overwritten && tmp_rec.flops_valid) {
          sub.pred_mme_ops.push_back(PredMmeWorkRec{
              op.predicate.line,
              op.predicate.pred_id,
              UINT32_MAX,
              0u,
              tmp_rec.bf16_flops,
              tmp_rec.fp16_flops,
              tmp_rec.fp8_flops,
              op.gemm_params.addr_a,
              op.gemm_params.addr_b,
              op.gemm_params.addr_c,
              tmp_rec.a_bytes,
              tmp_rec.b_bytes,
              tmp_rec.c_bytes,
              tmp_rec.hbm_valid});
        }
      } else {
        if (tmp_rec.flops_valid) {
          sub.work.known_mme_ops += 1u;
          sub.work.bf16_flops += tmp_rec.bf16_flops;
          sub.work.fp16_flops += tmp_rec.fp16_flops;
          sub.work.fp8_flops += tmp_rec.fp8_flops;
        } else {
          sub.work.unknown_dtype_mme_ops += 1u;
        }
        if (tmp_rec.hbm_valid) {
          auto add_sp_mme = [&](const AddrRef& ref, uint64_t nbytes) -> bool {
            uint64_t sum = 0ull;
            if (ref.is_patched()) {
              if (!detail::checked_add_u64_val(sub.work.mme_hbm_bytes, nbytes, sum)) {
                sub.work.unknown_hbm_ops += 1u;
                return false;
              }
              sub.work.mme_hbm_bytes = sum;
              sub.patched_work.flat_terms.push_back(detail::PatchedHbmTerm{
                  ref.patch_id, ref.patch_offset, nbytes, detail::HbmEngine::Mme, false});
            } else if (!detail::is_sram_ref(ref, sram_base, sram_size)) {
              if (!detail::checked_add_u64_val(sub.work.mme_hbm_bytes, nbytes, sum)) {
                sub.work.unknown_hbm_ops += 1u;
                return false;
              }
              sub.work.mme_hbm_bytes = sum;
            }
            return true;
          };
          if (add_sp_mme(op.gemm_params.addr_a, tmp_rec.a_bytes) &&
              add_sp_mme(op.gemm_params.addr_b, tmp_rec.b_bytes) &&
              add_sp_mme(op.gemm_params.addr_c, tmp_rec.c_bytes)) {
            sub.work.known_hbm_ops += 1u;
          }
        } else {
          sub.work.unknown_hbm_ops += 1u;
        }
      }
    };

    std::vector<TpcChunkDraft> tpc_drafts;
    std::vector<MmeChunkDraft> mme_drafts;
    bool epoch_tpc_used_pred = false;
    bool epoch_mme_used_pred = false;

    if (epoch_use_arc_cond) {
      // =======================================================================
      // ARC-Native Conditional Static-CQ Path (GRT_ARC1 v2)
      //   - One burst ARC DMA (ECB_CMD_LOAD_PRED) loads contiguous SRAM predicate
      //     lines into local 1-cycle Engine ARC DCCM (0x80003000..0x80006FFF).
      //   - Zero comp_pred_id / zero credit_sob: skipped ops perform ZERO AXI,
      //     ZERO LBU, ZERO QMAN work (~10 ns/op even in 128-deep chains!).
      //   - Deterministic replicated logical clock sob_exp[0..127] in DCCM
      //     (0x80007E00) tracks active cumulative SOB counts per chain.
      // =======================================================================
      const size_t ep_len = ep.op_end - ep.op_begin;
      std::vector<PrebuiltStaticTpcDescs> ep_pre_tpc(ep_len);
      for (size_t idx = ep.op_begin; idx < ep.op_end; ++idx) {
        if (!ops[idx].is_mme) {
          ep_pre_tpc[idx - ep.op_begin] = prebuild_static_tpc_descs(ops[idx]);
        }
      }

      std::vector<std::vector<ArcEcbEntry>> tpc_ecb(detail::kStaticNumTpcCores);
      std::vector<std::vector<ArcEcbEntry>> mme_ecb(detail::kStaticNumMmeCores);
      std::vector<std::vector<uint8_t>> tpc_uncond_prog(detail::kStaticNumTpcCores);
      std::vector<std::vector<AddrPatchTarget>> tpc_uncond_ap(detail::kStaticNumTpcCores);
      std::vector<std::vector<SrfPatchTarget>> tpc_uncond_sp(detail::kStaticNumTpcCores);
      std::vector<std::vector<uint8_t>> mme_uncond_prog(detail::kStaticNumMmeCores);
      std::vector<std::vector<AddrPatchTarget>> mme_uncond_ap(detail::kStaticNumMmeCores);

      std::vector<TpcRegShadow> tpc_seed_shadow(detail::kStaticNumTpcCores);
      std::vector<MmeRegShadow> mme_seed_shadow(detail::kStaticNumMmeCores);
      std::array<bool, detail::kStaticNumTpcCores> tpc_has_op{};
      std::array<bool, detail::kStaticNumTpcCores> tpc_prev_drained{};

      struct ArcEngState {
        bool sobs_reset = false;
        std::array<bool, kArcMaxPredLines> line_loaded{};
        std::array<uint32_t, detail::kStaticNumPipeSobs> chain_synced{};
        std::array<uint32_t, detail::kStaticNumPipeSobs> chain_uncond_waited{};
      };
      std::vector<ArcEngState> tpc_st(detail::kStaticNumTpcCores);
      std::vector<ArcEngState> mme_st(detail::kStaticNumMmeCores);
      const std::vector<detail::InlineSobWait> kEmptyWaits;
      const std::array<uint16_t, detail::kStaticNumPipeSobs> kZeroWaited{};

      auto append_code_blob = [](std::vector<uint8_t>& blob,
                                 const std::vector<uint8_t>& prog,
                                 const std::vector<AddrPatchTarget>& ap,
                                 const std::vector<SrfPatchTarget>& sp,
                                 std::vector<AddrPatchTarget>& out_ap,
                                 std::vector<SrfPatchTarget>& out_sp) -> std::pair<uint32_t, uint16_t> {
        if (prog.size() > detail::kStaticProgMaxBytes) {
          throw std::runtime_error(
              "ARC-Cond Static-CQ descriptor (" + std::to_string(prog.size()) +
              " B) exceeds 8191B Gaudi2 hardware limit");
        }
        const size_t off = align_up(blob.size(), 64u);
        blob.resize(off, 0u);
        blob.insert(blob.end(), prog.begin(), prog.end());
        for (auto p : ap) {
          p.lo_word_off += off;
          p.hi_word_off += off;
          out_ap.push_back(p);
        }
        for (auto s : sp) {
          s.val_word_off += off;
          out_sp.push_back(s);
        }
        return {detail::checked_narrow_u32(off, "arc_cond_append_code_blob"),
                static_cast<uint16_t>(prog.size())};
      };

      auto flush_tpc_uncond = [&](uint32_t cid) {
        if (tpc_uncond_prog[cid].empty()) return;
        auto [off, sz] = append_code_blob(
            sub.tpc_code_cpu, tpc_uncond_prog[cid], tpc_uncond_ap[cid], tpc_uncond_sp[cid],
            sub.addr_patches, sub.srf_patches);
        ArcEcbEntry e{};
        e.kind = ArcEcbEntry::Kind::StaticDesc;
        e.addr_offset = off;
        e.size = sz;
        tpc_ecb[cid].push_back(e);
        tpc_uncond_prog[cid].clear();
        tpc_uncond_ap[cid].clear();
        tpc_uncond_sp[cid].clear();
      };

      auto flush_mme_uncond = [&](uint32_t core) {
        if (mme_uncond_prog[core].empty()) return;
        std::vector<SrfPatchTarget> empty_sp;
        auto [off, sz] = append_code_blob(
            sub.mme_code_cpu, mme_uncond_prog[core], mme_uncond_ap[core], empty_sp,
            sub.addr_patches, sub.srf_patches);
        ArcEcbEntry e{};
        e.kind = ArcEcbEntry::Kind::StaticDesc;
        e.addr_offset = off;
        e.size = sz;
        mme_ecb[core].push_back(e);
        mme_uncond_prog[core].clear();
        mme_uncond_ap[core].clear();
      };

      // Epoch-invariant register hoisting into immutable seed shadows (TPC + MME).
      // Only words identical across EVERY op on a core in this epoch are marked valid in
      // `*_seed_shadow`; every varying word is emitted explicitly by each op so conditional
      // skips can NEVER corrupt register state for any subsequent op!
      {
        constexpr size_t kTW = TpcRegShadow::kTensorWords;
        constexpr size_t kSrfWord0 =
            offsetof(gaudi2::block_tpc_non_tensor_descriptor, srf[0]) / 4u;
        std::array<uint32_t, detail::kStaticNumTpcCores> core_op_cnt{};
        std::array<std::array<std::array<uint8_t, kTW>, 16u>, detail::kStaticNumTpcCores> t_st{};
        std::array<std::array<std::array<uint32_t, kTW>, 16u>, detail::kStaticNumTpcCores> t_val{};
        std::array<std::array<uint8_t, kSrfWord0>, detail::kStaticNumTpcCores> d_st{};
        std::array<std::array<uint32_t, kSrfWord0>, detail::kStaticNumTpcCores> d_val{};
        auto merge_word = [](uint8_t& st, uint32_t& sv, uint32_t v) noexcept {
          if (st == 0u) {
            st = 1u;
            sv = v;
          } else if (st == 1u && sv != v) {
            st = 2u;
          }
        };
        for (size_t idx = ep.op_begin; idx < ep.op_end; ++idx) {
          if (ops[idx].is_mme) continue;
          const auto& pre = ep_pre_tpc[idx - ep.op_begin];
          for (const auto& cb : op_boxes[idx]) {
            const uint32_t cid = cb.core_id;
            core_op_cnt[cid] += 1u;
            for (uint32_t t = 0u; t < ops[idx].tpc_tensors.size(); ++t) {
              const auto* words = reinterpret_cast<const uint32_t*>(&pre.tensors[t]);
              const bool patched = ops[idx].tpc_tensors[t].addr.is_patched();
              for (size_t w = 0u; w < kTW; ++w) {
                if (patched && w < 2u) {
                  t_st[cid][t][w] = 2u;
                } else {
                  merge_word(t_st[cid][t][w], t_val[cid][t][w], words[w]);
                }
              }
            }
            gaudi2::block_tpc_non_tensor_descriptor desc = pre.desc;
            desc.tid_base_dim_0.v = cb.tid_base[0];
            desc.tid_size_dim_0.v = cb.tid_size[0];
            desc.tid_base_dim_1.v = cb.tid_base[1];
            desc.tid_size_dim_1.v = cb.tid_size[1];
            desc.tid_base_dim_2.v = cb.tid_base[2];
            desc.tid_size_dim_2.v = cb.tid_size[2];
            desc.tid_base_dim_3.v = cb.tid_base[3];
            desc.tid_size_dim_3.v = cb.tid_size[3];
            desc.tid_base_dim_4.v = cb.tid_base[4];
            desc.tid_size_dim_4.v = cb.tid_size[4];
            const auto* dwords = reinterpret_cast<const uint32_t*>(&desc);
            for (size_t w = 0u; w < kSrfWord0; ++w) {
              merge_word(d_st[cid][w], d_val[cid][w], dwords[w]);
            }
          }
        }
        auto hoist_runs = [](std::vector<uint8_t>& prog, uint16_t base_off,
                             const uint8_t* st, const uint32_t* val, size_t count,
                             uint32_t* sh_val, bool* sh_valid) {
          size_t i = 0u;
          while (i < count) {
            if (st[i] != 1u) {
              ++i;
              continue;
            }
            const size_t r0 = i;
            while (i < count && st[i] == 1u) ++i;
            const size_t rlen = i - r0;
            if (rlen >= 4u || ((r0 == 0u || i == count) && rlen >= 2u)) {
              emit_wregs_pred(prog, static_cast<uint16_t>(base_off + r0 * 4u),
                              val + r0, rlen, /*pred=*/0u, /*first_eb=*/false);
              for (size_t k = r0; k < i; ++k) {
                sh_val[k] = val[k];
                sh_valid[k] = true;
              }
            }
          }
        };
        for (uint32_t cid = 0u; cid < detail::kStaticNumTpcCores; ++cid) {
          if (core_op_cnt[cid] < 2u) continue;
          tpc_uncond_prog[cid].reserve(2048u);
          for (uint32_t t = 0u; t < 16u; ++t) {
            const uint16_t base_off = static_cast<uint16_t>(
                kTpcQmTensor0Off + t * sizeof(gaudi2::block_tpc_tensor));
            hoist_runs(tpc_uncond_prog[cid], base_off, t_st[cid][t].data(), t_val[cid][t].data(),
                       kTW, tpc_seed_shadow[cid].tensor_val[t].data(),
                       tpc_seed_shadow[cid].tensor_valid[t].data());
          }
          hoist_runs(tpc_uncond_prog[cid], kTpcQmDescOff, d_st[cid].data(), d_val[cid].data(),
                     kSrfWord0, tpc_seed_shadow[cid].desc_val.data(),
                     tpc_seed_shadow[cid].desc_valid.data());
        }

        // MME epoch-invariant seed: write complete 182-DWORD seed from first MME op
        // unconditionally (Pitfall #36), then keep ONLY words invariant across ALL MME
        // activations in this epoch marked valid in `mme_seed_shadow`.
        size_t first_mme_idx = ep.op_end;
        std::array<std::array<uint8_t, Gaudi2MmeDesc::kNumDwords>, detail::kStaticNumMmeCores> m_st{};
        std::array<std::array<uint32_t, Gaudi2MmeDesc::kNumDwords>, detail::kStaticNumMmeCores> m_val{};
        for (size_t idx = ep.op_begin; idx < ep.op_end; ++idx) {
          if (!ops[idx].is_mme || ops[idx].mme_acts.empty()) continue;
          if (first_mme_idx == ep.op_end) first_mme_idx = idx;
          const auto& mop = ops[idx];
          const int16_t sob_slot_i = arc_plan.op_sob_slot[idx - ep.op_begin];
          for (size_t a = 0u; a < mop.mme_acts.size(); ++a) {
            for (uint32_t core = 0u; core < detail::kStaticNumMmeCores; ++core) {
              const Gaudi2MmeDesc prep = prepare_static_mme_desc(
                  mop.mme_acts[a].mme[core], wa_sob_addr,
                  ep_pipe_sync ? &ep_pipe_sync->pipe_sobs : nullptr,
                  sob_slot_i, mop.predicate.is_grouped());
              for (size_t w = 0u; w < Gaudi2MmeDesc::kNumDwords; ++w) {
                const bool patched_w =
                    (w < 8u &&
                     ((w >= 2u && w < 4u && mop.gemm_params.addr_c.is_patched()) ||
                      (w >= 4u && w < 6u && mop.gemm_params.addr_a.is_patched()) ||
                      (w >= 6u && w < 8u && mop.gemm_params.addr_b.is_patched())));
                if (patched_w) {
                  m_st[core][w] = 2u;
                } else {
                  merge_word(m_st[core][w], m_val[core][w], prep.words[w]);
                }
              }
            }
          }
        }
        if (first_mme_idx < ep.op_end) {
          const auto& mop = ops[first_mme_idx];
          for (uint32_t core = 0u; core < detail::kStaticNumMmeCores; ++core) {
            const Gaudi2MmeDesc& raw = mop.mme_acts[0].mme[core];
            const Gaudi2MmeDesc seed = prepare_static_mme_desc(
                raw, wa_sob_addr, /*pipe_sobs=*/nullptr, /*signal_sob_slot=*/-1, /*is_grouped=*/true);
            mme_uncond_prog[core].reserve(1024u);
            emit_static_mme_desc(mme_uncond_prog[core], /*addr_patches=*/nullptr, mop, raw, seed,
                                 /*wreg_pred=*/0u, /*emit_patches=*/false, &mme_seed_shadow[core]);
            for (size_t w = 0u; w < Gaudi2MmeDesc::kNumDwords; ++w) {
              if (m_st[core][w] == 1u && m_val[core][w] == seed.words[w]) {
                mme_seed_shadow[core].val[w] = seed.words[w];
                mme_seed_shadow[core].valid[w] = true;
              } else {
                mme_seed_shadow[core].valid[w] = false;
              }
            }
          }
        }
      }

      // Per-engine lazy DCCM pred_cache burst loader + logical-clock sob_exp sync.
      auto sob_lbu_of = [&](uint32_t c) -> uint32_t {
        return sob_mmio_to_arc_lbu(ep_pipe_sync->pipe_sobs.mmio_addr(c));
      };

      auto sync_chain_exp = [&](std::vector<ArcEcbEntry>& ecb, ArcEngState& st,
                                uint32_t c, uint32_t upto_count) {
        if (st.chain_synced[c] >= upto_count) return;
        for (uint32_t idx = st.chain_synced[c]; idx < upto_count; ++idx) {
          const auto& [pword, delta] = arc_plan.chain_prods[c][idx];
          ArcEcbEntry cd{};
          cd.kind = ArcEcbEntry::Kind::CondDesc;
          cd.size = 0u;
          cd.pred_word_idx = pword;
          cd.has_sob_inc = true;
          cd.sob_slot = static_cast<uint8_t>(c);
          cd.sob_inc = delta;
          ecb.push_back(cd);
        }
        st.chain_synced[c] = upto_count;
      };

      auto ensure_lines_loaded = [&](std::vector<ArcEcbEntry>& ecb, ArcEngState& st,
                                     auto&& flush_fn, size_t cur_unit) {
        // Collect all unloaded predicate lines whose writer (if any) has already been emitted.
        std::vector<uint32_t> ready;
        std::vector<std::pair<uint32_t, uint32_t>> writer_waits;  // (chain, prod_count)
        for (size_t l = 0u; l < arc_plan.unique_lines.size(); ++l) {
          if (st.line_loaded[l]) continue;
          const uint32_t wu = arc_plan.line_last_writer_u[l];
          if (wu != UINT32_MAX && wu >= cur_unit) continue;
          ready.push_back(static_cast<uint32_t>(l));
          if (wu != UINT32_MAX) {
            const int16_t wc = arc_plan.units[wu].chain;
            if (wc >= 0) {
              const uint32_t cnt = arc_plan.units[wu].prod_idx + 1u;
              bool found = false;
              for (auto& [c, mcnt] : writer_waits) {
                if (c == static_cast<uint32_t>(wc)) {
                  mcnt = std::max(mcnt, cnt);
                  found = true;
                  break;
                }
              }
              if (!found) writer_waits.push_back({static_cast<uint32_t>(wc), cnt});
            }
          }
        }
        if (ready.empty()) return;

        flush_fn();
        // Wait for any in-epoch predicate-line writers before DMAing lines into DCCM.
        for (const auto& [c, cnt] : writer_waits) {
          if (st.chain_uncond_waited[c] >= cnt) continue;
          if (!st.sobs_reset) {
            // Pre-reset: all writers before first LOAD_PRED are guaranteed unconditional.
            uint32_t static_sum = 0u;
            for (uint32_t p = 0u; p < cnt; ++p) {
              static_sum += arc_plan.chain_prods[c][p].second;
            }
            ArcEcbEntry ws{};
            ws.kind = ArcEcbEntry::Kind::WaitSob;
            ws.use_exp = false;
            ws.wait_target = static_cast<uint16_t>(static_sum);
            ws.sob_lbu_addr = sob_lbu_of(c);
            ecb.push_back(ws);
          } else {
            sync_chain_exp(ecb, st, c, cnt);
            ArcEcbEntry ws{};
            ws.kind = ArcEcbEntry::Kind::WaitSob;
            ws.use_exp = true;
            ws.cond_gate = false;
            ws.sob_slot = static_cast<uint8_t>(c);
            ws.sob_lbu_addr = sob_lbu_of(c);
            ecb.push_back(ws);
          }
          st.chain_uncond_waited[c] = std::max(st.chain_uncond_waited[c], cnt);
        }

        // Coalesce ready lines into minimal contiguous 256B SRAM bursts (1 DMA per run).
        for (size_t ri = 0u; ri < ready.size(); ) {
          const uint32_t l0 = ready[ri];
          size_t rj = ri + 1u;
          while (rj < ready.size() &&
                 ready[rj] == ready[rj - 1u] + 1u &&
                 arc_plan.unique_lines[ready[rj]] ==
                     arc_plan.unique_lines[ready[rj - 1u]] + detail::kPredicateLineBytes) {
            ++rj;
          }
          const uint32_t n_lines = static_cast<uint32_t>(rj - ri);
          ArcEcbEntry lp{};
          lp.kind = ArcEcbEntry::Kind::LoadPred;
          lp.reset_sobs = !st.sobs_reset;
          lp.num_lines = static_cast<uint8_t>(n_lines);
          lp.dst_line_slot = static_cast<uint8_t>(l0);
          lp.addr_offset = arc_plan.unique_lines[l0];
          ecb.push_back(lp);
          if (!st.sobs_reset) {
            st.sobs_reset = true;
            st.chain_synced.fill(0u);
          }
          for (size_t k = ri; k < rj; ++k) st.line_loaded[ready[k]] = true;
          ri = rj;
        }
      };

      // Emit dynamic/static waits for all chains reachable by unit `u_idx` on one engine.
      auto emit_unit_waits = [&](std::vector<ArcEcbEntry>& ecb, ArcEngState& st,
                                 auto&& flush_fn, size_t u_idx) {
        const auto& u = arc_plan.units[u_idx];
        const uint64_t* rbits = arc_plan.unit_reach.data() + u_idx * arc_plan.reach_words;
        std::vector<std::pair<uint32_t, uint32_t>> need_waits;  // (chain, prod_count)
        for (uint32_t c = 0u; c < arc_plan.num_chains; ++c) {
          uint32_t max_cnt = 0u;
          const auto& punits = arc_plan.chain_prod_units[c];
          for (size_t pi = punits.size(); pi-- > 0u;) {
            const uint32_t pu = punits[pi];
            if (((rbits[pu >> 6] >> (pu & 63u)) & 1ull) != 0ull) {
              max_cnt = static_cast<uint32_t>(pi + 1u);
              break;
            }
          }
          if (max_cnt > 0u && max_cnt > st.chain_uncond_waited[c]) {
            need_waits.push_back({c, max_cnt});
          }
        }
        if (need_waits.empty()) return;

        flush_fn();
        ensure_lines_loaded(ecb, st, flush_fn, u_idx);
        for (const auto& [c, cnt] : need_waits) {
          if (st.chain_uncond_waited[c] >= cnt) continue;
          if (!st.sobs_reset) {
            // Only possible if no predicate lines are ready yet -> all producers up to cnt are uncond.
            uint32_t static_sum = 0u;
            for (uint32_t p = 0u; p < cnt; ++p) {
              static_sum += arc_plan.chain_prods[c][p].second;
            }
            ArcEcbEntry ws{};
            ws.kind = ArcEcbEntry::Kind::WaitSob;
            ws.use_exp = false;
            ws.wait_target = static_cast<uint16_t>(static_sum);
            ws.sob_lbu_addr = sob_lbu_of(c);
            ecb.push_back(ws);
          } else {
            sync_chain_exp(ecb, st, c, cnt);
            ArcEcbEntry ws{};
            ws.kind = ArcEcbEntry::Kind::WaitSob;
            ws.use_exp = true;
            ws.cond_gate = u.is_cond;
            ws.pred_word_idx = u.eff_pred_word;
            ws.sob_slot = static_cast<uint8_t>(c);
            ws.sob_lbu_addr = sob_lbu_of(c);
            ecb.push_back(ws);
          }
          if (!u.is_cond) {
            st.chain_uncond_waited[c] = std::max(st.chain_uncond_waited[c], cnt);
          }
        }
      };

      for (size_t u_idx = 0u; u_idx < arc_plan.units.size(); ++u_idx) {
        const auto& u = arc_plan.units[u_idx];
        const size_t first_gi = ep.op_begin + u.op_begin;
        const bool is_mme_unit = ops[first_gi].is_mme;

        if (!is_mme_unit) {
          if (!u.is_cond) {
            const auto& op = ops[first_gi];
            const auto& boxes = op_boxes[first_gi];
            const PrebuiltStaticTpcDescs& pre_tpc = ep_pre_tpc[u.op_begin];
            for (const auto& cb : boxes) {
              const uint32_t cid = cb.core_id;
              emit_unit_waits(tpc_ecb[cid], tpc_st[cid], [&]() { flush_tpc_uncond(cid); }, u_idx);
              std::vector<uint8_t> op_prog;
              std::vector<AddrPatchTarget> op_ap;
              std::vector<SrfPatchTarget> op_sp;
              TpcRegShadow local_sh = tpc_seed_shadow[cid];
              build_static_tpc_qman(
                  op_prog, op_ap, op_sp, op, pre_tpc, cb, wa_sob_addr,
                  /*need_pred_load=*/false, tpc_has_op[cid],
                  /*need_invalidate_caches=*/op.tpc_params.invalidate_caches,
                  tpc_prev_drained[cid],
                  ep_pipe_sync ? &ep_pipe_sync->tpc_mons[cid] : nullptr,
                  ep_pipe_sync ? &ep_pipe_sync->pipe_sobs : nullptr,
                  kEmptyWaits, kZeroWaited, u.chain,
                  /*emit_comp_signal=*/false, /*comp_pred_id=*/0u,
                  /*wreg_uncond=*/true, &local_sh, /*force_qman_pred0=*/true);
              if (!tpc_uncond_prog[cid].empty() &&
                  tpc_uncond_prog[cid].size() + op_prog.size() > detail::kStaticChunkFlushBytes) {
                flush_tpc_uncond(cid);
              }
              const size_t base_off = tpc_uncond_prog[cid].size();
              tpc_uncond_prog[cid].insert(tpc_uncond_prog[cid].end(), op_prog.begin(), op_prog.end());
              for (auto p : op_ap) {
                p.lo_word_off += base_off;
                p.hi_word_off += base_off;
                tpc_uncond_ap[cid].push_back(p);
              }
              for (auto s : op_sp) {
                s.val_word_off += base_off;
                tpc_uncond_sp[cid].push_back(s);
              }
              tpc_has_op[cid] = true;
              tpc_prev_drained[cid] = (u.chain >= 0);
            }
            sub.has_tpc = true;
            sub.num_tpc_ops += 1u;
            detail::record_tpc_hbm_work(
                op.tpc_tensors, sram_base, sram_size, sub.work, &sub.patched_work);
          } else {
            // Conditional TPC unit (singleton or contiguous mutex group).
            std::array<bool, detail::kStaticNumTpcCores> unit_core_waited{};
            for (size_t rel = u.op_begin; rel < u.op_end; ++rel) {
              const size_t gi = ep.op_begin + rel;
              const auto& op = ops[gi];
              const auto& boxes = op_boxes[gi];
              const PrebuiltStaticTpcDescs& pre_tpc = ep_pre_tpc[rel];
              const uint16_t pred_w = arc_plan.op_pred_word[rel];
              for (const auto& cb : boxes) {
                const uint32_t cid = cb.core_id;
                flush_tpc_uncond(cid);
                ensure_lines_loaded(tpc_ecb[cid], tpc_st[cid], [&]() { flush_tpc_uncond(cid); }, u_idx);
                if (!unit_core_waited[cid]) {
                  emit_unit_waits(tpc_ecb[cid], tpc_st[cid], [&]() { flush_tpc_uncond(cid); }, u_idx);
                  unit_core_waited[cid] = true;
                }
                std::vector<uint8_t> cond_prog;
                std::vector<AddrPatchTarget> cond_ap;
                std::vector<SrfPatchTarget> cond_sp;
                TpcRegShadow local_sh = tpc_seed_shadow[cid];
                build_static_tpc_qman(
                    cond_prog, cond_ap, cond_sp, op, pre_tpc, cb, wa_sob_addr,
                    /*need_pred_load=*/false, /*has_prior_on_core=*/true,
                    /*need_invalidate_caches=*/op.tpc_params.invalidate_caches,
                    /*prev_drained_on_core=*/false,
                    ep_pipe_sync ? &ep_pipe_sync->tpc_mons[cid] : nullptr,
                    ep_pipe_sync ? &ep_pipe_sync->pipe_sobs : nullptr,
                    kEmptyWaits, kZeroWaited, u.chain,
                    /*emit_comp_signal=*/false, /*comp_pred_id=*/0u,
                    /*wreg_uncond=*/true, &local_sh, /*force_qman_pred0=*/true);
                auto [off, sz] = append_code_blob(
                    sub.tpc_code_cpu, cond_prog, cond_ap, cond_sp,
                    sub.addr_patches, sub.srf_patches);
                ArcEcbEntry cd{};
                cd.kind = ArcEcbEntry::Kind::CondDesc;
                cd.addr_offset = off;
                cd.size = sz;
                cd.pred_word_idx = pred_w;
                if (!u.is_grouped && u.chain >= 0 && tpc_st[cid].sobs_reset &&
                    tpc_st[cid].chain_synced[static_cast<size_t>(u.chain)] == u.prod_idx) {
                  cd.has_sob_inc = true;
                  cd.sob_slot = static_cast<uint8_t>(u.chain);
                  cd.sob_inc = u.delta;
                  tpc_st[cid].chain_synced[static_cast<size_t>(u.chain)] = u.prod_idx + 1u;
                }
                tpc_ecb[cid].push_back(cd);
                tpc_has_op[cid] = true;
                tpc_prev_drained[cid] = false;
              }
              sub.has_tpc = true;
              sub.num_tpc_ops += 1u;
              sub.work.unknown_hbm_ops += 1u;
            }
          }
        } else {
          // MME unit in ARC-conditional V2 mode.
          if (!u.is_cond) {
            const auto& op = ops[first_gi];
            for (uint32_t core = 0u; core < detail::kStaticNumMmeCores; ++core) {
              emit_unit_waits(mme_ecb[core], mme_st[core], [&]() { flush_mme_uncond(core); }, u_idx);
            }
            for (size_t a = 0u; a < op.mme_acts.size(); ++a) {
              const bool is_first_act = (a == 0u);
              const bool is_last_act = (a + 1u == op.mme_acts.size());
              for (uint32_t core = 0u; core < detail::kStaticNumMmeCores; ++core) {
                std::vector<uint8_t> op_prog;
                std::vector<AddrPatchTarget> op_ap;
                MmeRegShadow local_sh = mme_seed_shadow[core];
                build_static_mme_act_qman(
                    op_prog, op_ap, op, op.mme_acts[a].mme[core], wa_sob_addr,
                    /*need_pred_load=*/false,
                    ep_pipe_sync ? &ep_pipe_sync->mme_mons[core] : nullptr,
                    ep_pipe_sync ? &ep_pipe_sync->pipe_sobs : nullptr,
                    nullptr, kZeroWaited,
                    u.chain, is_last_act,
                    /*emit_comp_signal=*/false, /*comp_pred_id=*/0u,
                    /*wreg_uncond=*/true, &local_sh, /*force_qman_pred0=*/true);
                if (!mme_uncond_prog[core].empty() &&
                    mme_uncond_prog[core].size() + op_prog.size() > detail::kStaticChunkFlushBytes) {
                  flush_mme_uncond(core);
                }
                const size_t base_off = mme_uncond_prog[core].size();
                mme_uncond_prog[core].insert(mme_uncond_prog[core].end(), op_prog.begin(), op_prog.end());
                for (auto p : op_ap) {
                  p.lo_word_off += base_off;
                  p.hi_word_off += base_off;
                  mme_uncond_ap[core].push_back(p);
                }
              }
              sub.has_mme = true;
              sub.num_mme_ops += 1u;
              if (is_first_act) record_mme_work_for_op(first_gi);
            }
          } else {
            // Conditional MME unit (singleton or contiguous mutex group).
            for (uint32_t core = 0u; core < detail::kStaticNumMmeCores; ++core) {
              flush_mme_uncond(core);
              ensure_lines_loaded(mme_ecb[core], mme_st[core], [&]() { flush_mme_uncond(core); }, u_idx);
              emit_unit_waits(mme_ecb[core], mme_st[core], [&]() { flush_mme_uncond(core); }, u_idx);
            }
            for (size_t rel = u.op_begin; rel < u.op_end; ++rel) {
              const size_t gi = ep.op_begin + rel;
              const auto& op = ops[gi];
              const uint16_t pred_w = arc_plan.op_pred_word[rel];
              for (uint32_t core = 0u; core < detail::kStaticNumMmeCores; ++core) {
                std::vector<uint8_t> cond_prog;
                std::vector<AddrPatchTarget> cond_ap;
                std::vector<SrfPatchTarget> empty_sp;
                MmeRegShadow local_sh = mme_seed_shadow[core];
                for (size_t a = 0u; a < op.mme_acts.size(); ++a) {
                  const bool is_last_act = (a + 1u == op.mme_acts.size());
                  std::vector<uint8_t> act_prog;
                  std::vector<AddrPatchTarget> act_ap;
                  MmeRegShadow try_sh = local_sh;
                  build_static_mme_act_qman(
                      act_prog, act_ap, op, op.mme_acts[a].mme[core], wa_sob_addr,
                      /*need_pred_load=*/false,
                      ep_pipe_sync ? &ep_pipe_sync->mme_mons[core] : nullptr,
                      ep_pipe_sync ? &ep_pipe_sync->pipe_sobs : nullptr,
                      nullptr, kZeroWaited,
                      u.chain, is_last_act,
                      /*emit_comp_signal=*/false, /*comp_pred_id=*/0u,
                      /*wreg_uncond=*/true, &try_sh, /*force_qman_pred0=*/true);
                  if (!cond_prog.empty() &&
                      cond_prog.size() + act_prog.size() > detail::kStaticProgMaxBytes) {
                    auto [off, sz] = append_code_blob(
                        sub.mme_code_cpu, cond_prog, cond_ap, empty_sp,
                        sub.addr_patches, sub.srf_patches);
                    ArcEcbEntry cd{};
                    cd.kind = ArcEcbEntry::Kind::CondDesc;
                    cd.addr_offset = off;
                    cd.size = sz;
                    cd.pred_word_idx = pred_w;
                    mme_ecb[core].push_back(cd);
                    cond_prog.clear();
                    cond_ap.clear();
                  }
                  const size_t base_off = cond_prog.size();
                  cond_prog.insert(cond_prog.end(), act_prog.begin(), act_prog.end());
                  for (auto p : act_ap) {
                    p.lo_word_off += base_off;
                    p.hi_word_off += base_off;
                    cond_ap.push_back(p);
                  }
                  local_sh = try_sh;
                }
                if (!cond_prog.empty()) {
                  auto [off, sz] = append_code_blob(
                      sub.mme_code_cpu, cond_prog, cond_ap, empty_sp,
                      sub.addr_patches, sub.srf_patches);
                  ArcEcbEntry cd{};
                  cd.kind = ArcEcbEntry::Kind::CondDesc;
                  cd.addr_offset = off;
                  cd.size = sz;
                  cd.pred_word_idx = pred_w;
                  if (!u.is_grouped && u.chain >= 0 && mme_st[core].sobs_reset &&
                      mme_st[core].chain_synced[static_cast<size_t>(u.chain)] == u.prod_idx) {
                    cd.has_sob_inc = true;
                    cd.sob_slot = static_cast<uint8_t>(u.chain);
                    cd.sob_inc = u.delta;
                    mme_st[core].chain_synced[static_cast<size_t>(u.chain)] = u.prod_idx + 1u;
                  }
                  mme_ecb[core].push_back(cd);
                }
              }
              sub.has_mme = true;
              sub.num_mme_ops += op.mme_acts.size();
              record_mme_work_for_op(gi);
            }
          }
        }
      }

      if (sub.has_tpc || sub.has_mme) {
        StaticPredChunk ch{};
        ch.has_tpc = sub.has_tpc;
        ch.has_mme = sub.has_mme;
        // Shared 24-byte unconditional epilogue (done_sob += 1 + NOP(swtc=1)): zero
        // LOAD_AND_EXE predicate restore needed because QMAN pred regs were never touched!
        auto build_epilogue = [&]() {
          std::vector<uint8_t> ep_prog;
          emit_msg_long(ep_prog, seg_done_sob_mmio, kGaudi2SobAdd1,
                        /*pred=*/0u, /*eb=*/true, /*mb=*/true);
          emit_nop(ep_prog, /*swtc=*/true, /*mb=*/true, /*eb=*/true);
          return ep_prog;
        };
        const std::vector<uint8_t> ep_prog = build_epilogue();
        const std::vector<AddrPatchTarget> empty_ap;
        const std::vector<SrfPatchTarget> empty_sp;

        if (sub.has_tpc) {
          for (uint32_t cid = 0u; cid < detail::kStaticNumTpcCores; ++cid) {
            flush_tpc_uncond(cid);
          }
          auto [ep_off, ep_sz] = append_code_blob(
              sub.tpc_code_cpu, ep_prog, empty_ap, empty_sp, sub.addr_patches, sub.srf_patches);
          for (uint32_t cid = 0u; cid < detail::kStaticNumTpcCores; ++cid) {
            ArcEcbEntry ep_e{};
            ep_e.kind = ArcEcbEntry::Kind::StaticDesc;
            ep_e.addr_offset = ep_off;
            ep_e.size = ep_sz;
            tpc_ecb[cid].push_back(ep_e);
          }
          pack_per_engine_static_ecb(
              tpc_ecb, ch.tpc_meta_cpu, ch.tpc_single_static_chunk, ch.tpc_stat_eng_offset_chunks);
        }
        if (sub.has_mme) {
          for (uint32_t core = 0u; core < detail::kStaticNumMmeCores; ++core) {
            flush_mme_uncond(core);
          }
          auto [ep_off, ep_sz] = append_code_blob(
              sub.mme_code_cpu, ep_prog, empty_ap, empty_sp, sub.addr_patches, sub.srf_patches);
          for (uint32_t core = 0u; core < detail::kStaticNumMmeCores; ++core) {
            ArcEcbEntry ep_e{};
            ep_e.kind = ArcEcbEntry::Kind::StaticDesc;
            ep_e.addr_offset = ep_off;
            ep_e.size = ep_sz;
            mme_ecb[core].push_back(ep_e);
          }
          pack_per_engine_static_ecb(
              mme_ecb, ch.mme_meta_cpu, ch.mme_single_static_chunk, ch.mme_stat_eng_offset_chunks);
        }
        sub.chunks.push_back(std::move(ch));
      }
    } else {
    tpc_drafts.emplace_back();
    mme_drafts.emplace_back();
    std::array<bool, detail::kStaticNumTpcCores> tpc_pred_loaded{};
    std::array<AddrRef, detail::kStaticNumTpcCores> tpc_loaded_pred{};
    std::array<bool, detail::kStaticNumTpcCores> tpc_has_op{};
    std::array<bool, detail::kStaticNumTpcCores> tpc_caches_invalidated{};
    std::array<bool, detail::kStaticNumTpcCores> tpc_prev_drained{};
    std::array<bool, detail::kStaticNumMmeCores> mme_pred_loaded{};
    std::array<AddrRef, detail::kStaticNumMmeCores> mme_loaded_pred{};
    std::array<std::array<uint16_t, detail::kStaticNumPipeSobs>, detail::kStaticNumTpcCores>
        tpc_uncond_waited{};
    std::array<std::array<uint16_t, detail::kStaticNumPipeSobs>, detail::kStaticNumMmeCores>
        mme_uncond_waited{};
    std::vector<TpcRegShadow> tpc_shadows(detail::kStaticNumTpcCores);
    std::vector<MmeRegShadow> mme_shadows(detail::kStaticNumMmeCores);
    // Reusable rollback scratch allocated ONCE per epoch (zero per-op zero-init / heap traffic).
    struct TpcCoreRollback {
      uint32_t core_id = 0;
      size_t prog_sz = 0;
      size_t ap_sz = 0;
      size_t sp_sz = 0;
      TpcRegShadow shadow{};
    };
    struct MmeCoreRollback {
      size_t prog_sz = 0;
      size_t ap_sz = 0;
      MmeRegShadow shadow{};
    };
    std::vector<TpcCoreRollback> tpc_rb(detail::kStaticNumTpcCores);
    std::array<MmeCoreRollback, detail::kStaticNumMmeCores> mme_rb{};

    // Hardware QMAN registers, predicates, and engine execution persist seamlessly across
    // back-to-back Static-CQ chunks of the SAME epoch (Pitfall #24 zero-pred restore runs
    // ONCE on the final chunk of each active group).
    auto start_next_tpc_chunk = [&]() {
      if (!tpc_drafts.back().has_ops) return;
      tpc_drafts.emplace_back();
    };
    auto start_next_mme_chunk = [&]() {
      if (!mme_drafts.back().has_ops) return;
      mme_drafts.emplace_back();
    };

    // Precompute TPC descriptors once per epoch and hoist epoch-invariant TPC register runs
    // (contiguous invariant boundary runs >= 2 dwords or interior runs >= 4 dwords) ONCE per core
    // with pred=0 so alternating predicated kernels omit all constant padding/unused dims/TIDs.
    const size_t ep_len = ep.op_end - ep.op_begin;
    std::vector<PrebuiltStaticTpcDescs> ep_pre_tpc(ep_len);
    std::vector<uint32_t> tpc_next_same_mask(ep_len, 0u);
    std::vector<bool> mme_has_next(ep_len, false);
    {
      std::array<uint64_t, detail::kStaticNumTpcCores> next_kaddr{};
      std::array<bool, detail::kStaticNumTpcCores> has_next_tpc{};
      bool seen_mme = false;
      for (size_t idx = ep.op_end; idx-- > ep.op_begin;) {
        const size_t rel = idx - ep.op_begin;
        if (!ops[idx].is_mme) {
          ep_pre_tpc[rel] = prebuild_static_tpc_descs(ops[idx]);
          uint32_t same_m = 0u;
          const uint32_t cm = summaries[idx].core_mask;
          for (uint32_t c = 0u; c < detail::kStaticNumTpcCores; ++c) {
            if (((cm >> c) & 1u) == 0u) continue;
            if (has_next_tpc[c] && next_kaddr[c] == ops[idx].tpc_kernel_addr) {
              same_m |= (1u << c);
            }
            next_kaddr[c] = ops[idx].tpc_kernel_addr;
            has_next_tpc[c] = true;
          }
          tpc_next_same_mask[rel] = same_m;
        } else {
          mme_has_next[rel] = seen_mme;
          seen_mme = true;
        }
      }

      constexpr size_t kTW = TpcRegShadow::kTensorWords;
      constexpr size_t kSrfWord0 =
          offsetof(gaudi2::block_tpc_non_tensor_descriptor, srf[0]) / 4u;
      std::array<uint32_t, detail::kStaticNumTpcCores> core_op_cnt{};
      std::array<std::array<std::array<uint8_t, kTW>, 16u>, detail::kStaticNumTpcCores> t_st{};
      std::array<std::array<std::array<uint32_t, kTW>, 16u>, detail::kStaticNumTpcCores> t_val{};
      std::array<std::array<uint8_t, kSrfWord0>, detail::kStaticNumTpcCores> d_st{};
      std::array<std::array<uint32_t, kSrfWord0>, detail::kStaticNumTpcCores> d_val{};
      auto merge_word = [](uint8_t& st, uint32_t& sv, uint32_t v) noexcept {
        if (st == 0u) {
          st = 1u;
          sv = v;
        } else if (st == 1u && sv != v) {
          st = 2u;
        }
      };
      for (size_t idx = ep.op_begin; idx < ep.op_end; ++idx) {
        if (ops[idx].is_mme) continue;
        const size_t rel = idx - ep.op_begin;
        const auto& pre = ep_pre_tpc[rel];
        for (const auto& cb : op_boxes[idx]) {
          const uint32_t cid = cb.core_id;
          core_op_cnt[cid] += 1u;
          for (uint32_t t = 0u; t < ops[idx].tpc_tensors.size(); ++t) {
            const auto* words = reinterpret_cast<const uint32_t*>(&pre.tensors[t]);
            const bool patched = ops[idx].tpc_tensors[t].addr.is_patched();
            for (size_t w = 0u; w < kTW; ++w) {
              if (patched && w < 2u) {
                t_st[cid][t][w] = 2u;
              } else {
                merge_word(t_st[cid][t][w], t_val[cid][t][w], words[w]);
              }
            }
          }
          gaudi2::block_tpc_non_tensor_descriptor desc = pre.desc;
          desc.tid_base_dim_0.v = cb.tid_base[0];
          desc.tid_size_dim_0.v = cb.tid_size[0];
          desc.tid_base_dim_1.v = cb.tid_base[1];
          desc.tid_size_dim_1.v = cb.tid_size[1];
          desc.tid_base_dim_2.v = cb.tid_base[2];
          desc.tid_size_dim_2.v = cb.tid_size[2];
          desc.tid_base_dim_3.v = cb.tid_base[3];
          desc.tid_size_dim_3.v = cb.tid_size[3];
          desc.tid_base_dim_4.v = cb.tid_base[4];
          desc.tid_size_dim_4.v = cb.tid_size[4];
          const auto* dwords = reinterpret_cast<const uint32_t*>(&desc);
          for (size_t w = 0u; w < kSrfWord0; ++w) {
            merge_word(d_st[cid][w], d_val[cid][w], dwords[w]);
          }
        }
      }
      auto hoist_runs = [](std::vector<uint8_t>& prog, uint16_t base_off,
                           const uint8_t* st, const uint32_t* val, size_t count,
                           uint32_t* sh_val, bool* sh_valid) {
        size_t i = 0u;
        while (i < count) {
          if (st[i] != 1u) {
            ++i;
            continue;
          }
          const size_t r0 = i;
          while (i < count && st[i] == 1u) ++i;
          const size_t rlen = i - r0;
          if (rlen >= 4u || ((r0 == 0u || i == count) && rlen >= 2u)) {
            emit_wregs_pred(prog, static_cast<uint16_t>(base_off + r0 * 4u),
                            val + r0, rlen, /*pred=*/0u, /*first_eb=*/false);
            for (size_t k = r0; k < i; ++k) {
              sh_val[k] = val[k];
              sh_valid[k] = true;
            }
          }
        }
      };
      auto& tpc_cur = tpc_drafts.back();
      for (uint32_t cid = 0u; cid < detail::kStaticNumTpcCores; ++cid) {
        if (core_op_cnt[cid] < 4u) continue;
        tpc_cur.progs[cid].reserve(4096u);
        for (uint32_t t = 0u; t < 16u; ++t) {
          const uint16_t base_off = static_cast<uint16_t>(
              kTpcQmTensor0Off + t * sizeof(gaudi2::block_tpc_tensor));
          hoist_runs(tpc_cur.progs[cid], base_off, t_st[cid][t].data(), t_val[cid][t].data(),
                     kTW, tpc_shadows[cid].tensor_val[t].data(),
                     tpc_shadows[cid].tensor_valid[t].data());
        }
        hoist_runs(tpc_cur.progs[cid], kTpcQmDescOff, d_st[cid].data(), d_val[cid].data(),
                   kSrfWord0, tpc_shadows[cid].desc_val.data(),
                   tpc_shadows[cid].desc_valid.data());
        if (!tpc_cur.progs[cid].empty()) {
          tpc_cur.has_ops = true;
        }
      }

      // State-machine MME descriptor initialization (Gaudi2 Pitfall #36):
      // Every MME core enters an epoch with hw_initialized == false.
      //   - If the first MME activation writes unconditionally (wreg_pred == 0), it writes all
      //     182 DWORDs directly into the unknown shadow, transitioning UNKNOWN -> INITIALIZED.
      //   - If only 1 predicated-WREG activation exists, it writes all 182 DWORDs under pred
      //     (0 writes when skipped, complete descriptor when taken; never partial registers).
      //   - If the first activation is predicated-WREG and >= 2 predicated-WREG activations
      //     exist in the epoch, seeding ONE complete 182-DWORD descriptor unconditionally via
      //     the unified emit_static_mme_desc() path both beats N full descriptors (1 + N*delta
      //     < N) and enforces Pitfall #36 hardware consistency for every predicate mask.
      uint32_t pred_wreg_mme_acts = 0u;
      size_t first_mme_op = ep.op_end;
      bool first_mme_is_pred_wreg = false;
      for (size_t idx = ep.op_begin; idx < ep.op_end; ++idx) {
        if (!ops[idx].is_mme || ops[idx].mme_acts.empty()) continue;
        const size_t rel_i = idx - ep.op_begin;
        const auto& mop_i = ops[idx];
        const size_t n_a = mop_i.mme_acts.size();
        for (size_t a = 0u; a < n_a; ++a) {
          const bool is_last = (a + 1u == n_a);
          const bool wreg_uncond =
              !mop_i.predicate.active() ||
              (!mop_i.predicate.is_grouped() && (!is_last || mme_has_next[rel_i]));
          if (first_mme_op == ep.op_end) {
            first_mme_op = idx;
            first_mme_is_pred_wreg = !wreg_uncond;
          }
          if (!wreg_uncond) ++pred_wreg_mme_acts;
        }
      }
      if (first_mme_op < ep.op_end && first_mme_is_pred_wreg && pred_wreg_mme_acts >= 2u) {
        const auto& mop = ops[first_mme_op];
        auto& mme_cur = mme_drafts.back();
        for (uint32_t core = 0u; core < detail::kStaticNumMmeCores; ++core) {
          if (mme_shadows[core].hw_initialized) continue;
          const Gaudi2MmeDesc& raw = mop.mme_acts[0].mme[core];
          const Gaudi2MmeDesc seed = prepare_static_mme_desc(
              raw, wa_sob_addr, /*pipe_sobs=*/nullptr, /*signal_sob_slot=*/-1, /*is_grouped=*/true);
          mme_cur.progs[core].reserve(4096u);
          emit_static_mme_desc(mme_cur.progs[core], /*addr_patches=*/nullptr, mop, raw, seed,
                               /*wreg_pred=*/0u, /*emit_patches=*/false, &mme_shadows[core]);
          if (!mme_cur.progs[core].empty()) {
            mme_cur.has_ops = true;
          }
        }
      }
    }

    // End of stock QMAN-predicated epoch path (opened in `else {` above).

    for (size_t i = ep.op_begin; i < ep.op_end; ++i) {
      const auto& op = ops[i];
      const auto& sp = dag.ops[i];
      const size_t rel = i - ep.op_begin;
      // Invalidate cached loaded predicate lines if this op has a before_pred_load wait
      // (meaning a producer may have overwritten the predicate line).
      bool has_before_pred_wait = false;
      for (const auto& w : sp.waits) {
        if (w.before_pred_load) {
          has_before_pred_wait = true;
          break;
        }
      }
      if (has_before_pred_wait && op.predicate.active()) {
        for (uint32_t c = 0u; c < detail::kStaticNumTpcCores; ++c) {
          if (tpc_pred_loaded[c] && detail::same_addr_ref(tpc_loaded_pred[c], op.predicate.line)) {
            tpc_pred_loaded[c] = false;
          }
        }
        for (uint32_t c = 0u; c < detail::kStaticNumMmeCores; ++c) {
          if (mme_pred_loaded[c] && detail::same_addr_ref(mme_loaded_pred[c], op.predicate.line)) {
            mme_pred_loaded[c] = false;
          }
        }
      }

      if (!op.is_mme) {
        const auto& boxes = op_boxes[i];
        const PrebuiltStaticTpcDescs& pre_tpc = ep_pre_tpc[rel];
        // Single-pass direct emit into drafts.back(); only snapshot TpcRegShadow when a core
        // is close enough to kStaticChunkFlushBytes that an overflow is actually possible.
        const size_t max_op_bytes_ub =
            384u + op.tpc_tensors.size() * 184u + op.tpc_params.srfs.size() * 12u +
            sp.waits.size() * 64u;
        bool may_overflow = false;
        {
          const auto& cur = tpc_drafts.back();
          for (const auto& cb : boxes) {
            if (cur.progs[cb.core_id].size() + max_op_bytes_ub +
                    detail::kStaticProgEpilogueReserve >
                detail::kStaticChunkFlushBytes) {
              may_overflow = true;
              break;
            }
          }
        }
        size_t n_emitted = 0u;
        bool overflows = false;
        {
          auto& cur = tpc_drafts.back();
          for (const auto& cb : boxes) {
            const uint32_t cid = cb.core_id;
            const size_t prev_sz = cur.progs[cid].size();
            if (may_overflow) {
              tpc_rb[n_emitted].core_id = cid;
              tpc_rb[n_emitted].prog_sz = prev_sz;
              tpc_rb[n_emitted].ap_sz = cur.addr_patches[cid].size();
              tpc_rb[n_emitted].sp_sz = cur.srf_patches[cid].size();
              tpc_rb[n_emitted].shadow = tpc_shadows[cid];
              ++n_emitted;
            }
            if (prev_sz == 0u) cur.progs[cid].reserve(4096u);
            const bool need_load =
                op.predicate.active() &&
                (!tpc_pred_loaded[cid] ||
                 !detail::same_addr_ref(tpc_loaded_pred[cid], op.predicate.line));
            const bool wreg_uncond =
                !op.predicate.active() || (((tpc_next_same_mask[rel] >> cid) & 1u) != 0u);
            const bool need_inv = !tpc_caches_invalidated[cid] && op.tpc_params.invalidate_caches;
            build_static_tpc_qman(
                cur.progs[cid], cur.addr_patches[cid], cur.srf_patches[cid],
                op, pre_tpc, cb, wa_sob_addr, need_load, tpc_has_op[cid], need_inv,
                tpc_prev_drained[cid],
                pipe_sync ? &pipe_sync->tpc_mons[cid] : nullptr,
                pipe_sync ? &pipe_sync->pipe_sobs : nullptr,
                sp.waits, tpc_uncond_waited[cid], sp.signal_sob_slot, sp.emit_comp_signal,
                sp.comp_pred_id, wreg_uncond, &tpc_shadows[cid]);
            const size_t after = cur.progs[cid].size();
            if (after + detail::kStaticProgEpilogueReserve > detail::kStaticProgMaxBytes ||
                (prev_sz > 0u && after > detail::kStaticChunkFlushBytes)) {
              if (!may_overflow) {
                throw std::logic_error("Static-CQ TPC op exceeded conservative size bound");
              }
              overflows = true;
              break;
            }
          }
          if (overflows) {
            for (size_t k = 0u; k < n_emitted; ++k) {
              const uint32_t cid = tpc_rb[k].core_id;
              cur.progs[cid].resize(tpc_rb[k].prog_sz);
              cur.addr_patches[cid].resize(tpc_rb[k].ap_sz);
              cur.srf_patches[cid].resize(tpc_rb[k].sp_sz);
              tpc_shadows[cid] = tpc_rb[k].shadow;
            }
            start_next_tpc_chunk();
          }
        }
        auto& cur = tpc_drafts.back();
        if (overflows) {
          for (const auto& cb : boxes) {
            const uint32_t cid = cb.core_id;
            if (cur.progs[cid].empty()) cur.progs[cid].reserve(4096u);
            const bool need_load =
                op.predicate.active() &&
                (!tpc_pred_loaded[cid] ||
                 !detail::same_addr_ref(tpc_loaded_pred[cid], op.predicate.line));
            const bool wreg_uncond =
                !op.predicate.active() || (((tpc_next_same_mask[rel] >> cid) & 1u) != 0u);
            const bool need_inv = !tpc_caches_invalidated[cid] && op.tpc_params.invalidate_caches;
            build_static_tpc_qman(
                cur.progs[cid], cur.addr_patches[cid], cur.srf_patches[cid],
                op, pre_tpc, cb, wa_sob_addr, need_load, tpc_has_op[cid], need_inv,
                tpc_prev_drained[cid],
                pipe_sync ? &pipe_sync->tpc_mons[cid] : nullptr,
                pipe_sync ? &pipe_sync->pipe_sobs : nullptr,
                sp.waits, tpc_uncond_waited[cid], sp.signal_sob_slot, sp.emit_comp_signal,
                sp.comp_pred_id, wreg_uncond, &tpc_shadows[cid]);
          }
        }
        for (const auto& cb : boxes) {
          const uint32_t cid = cb.core_id;
          const bool need_load =
              op.predicate.active() &&
              (!tpc_pred_loaded[cid] ||
               !detail::same_addr_ref(tpc_loaded_pred[cid], op.predicate.line));
          for (const auto& w : sp.waits) {
            if (w.sob_slot < detail::kStaticNumPipeSobs &&
                (w.before_pred_load || w.unconditional || !op.predicate.active())) {
              tpc_uncond_waited[cid][w.sob_slot] =
                  std::max(tpc_uncond_waited[cid][w.sob_slot], w.target);
            }
          }
          if (need_load) {
            tpc_pred_loaded[cid] = true;
            tpc_loaded_pred[cid] = op.predicate.line;
            epoch_tpc_used_pred = true;
          }
          if (op.tpc_params.invalidate_caches) {
            tpc_caches_invalidated[cid] = true;
          }
          tpc_has_op[cid] = true;
          tpc_prev_drained[cid] = (!op.predicate.active() && sp.signal_sob_slot >= 0);
        }
        cur.has_ops = true;
        sub.has_tpc = true;
        sub.num_tpc_ops += 1u;
        if (op.predicate.active()) {
          sub.work.unknown_hbm_ops += 1u;
        } else {
          detail::record_tpc_hbm_work(
              op.tpc_tensors, sram_base, sram_size, sub.work, &sub.patched_work);
        }
      } else {
        for (size_t a = 0u; a < op.mme_acts.size(); ++a) {
          const bool is_first_act = (a == 0u);
          const bool is_last_act = (a + 1u == op.mme_acts.size());
          const bool wreg_uncond =
              !op.predicate.active() ||
              (!op.predicate.is_grouped() && (!is_last_act || mme_has_next[rel]));
          uint32_t n_emitted = 0u;
          bool overflows = false;
          {
            auto& cur = mme_drafts.back();
            for (uint32_t core = 0u; core < detail::kStaticNumMmeCores; ++core) {
              const size_t prev_sz = cur.progs[core].size();
              mme_rb[core].prog_sz = prev_sz;
              mme_rb[core].ap_sz = cur.addr_patches[core].size();
              mme_rb[core].shadow = mme_shadows[core];
              ++n_emitted;
              if (prev_sz == 0u) cur.progs[core].reserve(4096u);
              const bool need_load =
                  op.predicate.active() &&
                  (!mme_pred_loaded[core] ||
                   !detail::same_addr_ref(mme_loaded_pred[core], op.predicate.line));
              build_static_mme_act_qman(
                  cur.progs[core], cur.addr_patches[core],
                  op, op.mme_acts[a].mme[core], wa_sob_addr, need_load,
                  pipe_sync ? &pipe_sync->mme_mons[core] : nullptr,
                  pipe_sync ? &pipe_sync->pipe_sobs : nullptr,
                  is_first_act ? &sp.waits : nullptr,
                  mme_uncond_waited[core],
                  sp.signal_sob_slot, is_last_act, sp.emit_comp_signal, sp.comp_pred_id,
                  wreg_uncond, &mme_shadows[core]);
              const size_t after = cur.progs[core].size();
              if (after + detail::kStaticProgEpilogueReserve > detail::kStaticProgMaxBytes ||
                  (prev_sz > 0u && after > detail::kStaticChunkFlushBytes)) {
                overflows = true;
                break;
              }
            }
            if (overflows) {
              for (uint32_t core = 0u; core < n_emitted; ++core) {
                cur.progs[core].resize(mme_rb[core].prog_sz);
                cur.addr_patches[core].resize(mme_rb[core].ap_sz);
                mme_shadows[core] = mme_rb[core].shadow;
              }
              start_next_mme_chunk();
            }
          }
          auto& cur = mme_drafts.back();
          if (overflows) {
            for (uint32_t core = 0u; core < detail::kStaticNumMmeCores; ++core) {
              if (cur.progs[core].empty()) cur.progs[core].reserve(4096u);
              const bool need_load =
                  op.predicate.active() &&
                  (!mme_pred_loaded[core] ||
                   !detail::same_addr_ref(mme_loaded_pred[core], op.predicate.line));
              build_static_mme_act_qman(
                  cur.progs[core], cur.addr_patches[core],
                  op, op.mme_acts[a].mme[core], wa_sob_addr, need_load,
                  pipe_sync ? &pipe_sync->mme_mons[core] : nullptr,
                  pipe_sync ? &pipe_sync->pipe_sobs : nullptr,
                  is_first_act ? &sp.waits : nullptr,
                  mme_uncond_waited[core],
                  sp.signal_sob_slot, is_last_act, sp.emit_comp_signal, sp.comp_pred_id,
                  wreg_uncond, &mme_shadows[core]);
            }
          }
          for (uint32_t core = 0u; core < detail::kStaticNumMmeCores; ++core) {
            const bool need_load =
                op.predicate.active() &&
                (!mme_pred_loaded[core] ||
                 !detail::same_addr_ref(mme_loaded_pred[core], op.predicate.line));
            if (is_first_act) {
              for (const auto& w : sp.waits) {
                if (w.sob_slot < detail::kStaticNumPipeSobs &&
                    (w.before_pred_load || w.unconditional || !op.predicate.active())) {
                  mme_uncond_waited[core][w.sob_slot] =
                      std::max(mme_uncond_waited[core][w.sob_slot], w.target);
                }
              }
            }
            if (need_load) {
              mme_pred_loaded[core] = true;
              mme_loaded_pred[core] = op.predicate.line;
              epoch_mme_used_pred = true;
            }
          }
          cur.has_ops = true;
          sub.has_mme = true;
          sub.num_mme_ops += 1u;
          if (is_first_act) {
            record_mme_work_for_op(i);
          }
        }
      }
      // Invalidate any cached loaded predicate line overlapped by this op's writes.
      if (!op.writes.empty()) {
        for (uint32_t c = 0u; c < detail::kStaticNumTpcCores; ++c) {
          if (!tpc_pred_loaded[c]) continue;
          const detail::Interval pl_iv =
              detail::Interval::make(tpc_loaded_pred[c], detail::kPredicateLineBytes);
          for (const auto& wiv : op.writes) {
            if (wiv.overlaps_same_domain(pl_iv)) {
              tpc_pred_loaded[c] = false;
              break;
            }
          }
        }
        for (uint32_t c = 0u; c < detail::kStaticNumMmeCores; ++c) {
          if (!mme_pred_loaded[c]) continue;
          const detail::Interval pl_iv =
              detail::Interval::make(mme_loaded_pred[c], detail::kPredicateLineBytes);
          for (const auto& wiv : op.writes) {
            if (wiv.overlaps_same_domain(pl_iv)) {
              mme_pred_loaded[c] = false;
              break;
            }
          }
        }
      }
    }
    }  // end if (epoch_use_arc_cond) else

    if (!sub.has_tpc && !sub.has_mme) continue;

    // Coalesce snapshotable predicate lines into minimal contiguous 256B EDMA ranges
    // (zero cost when profiler is disabled; enables 1-EDMA exact Pass-2 FLOPs resolution).
    if (!sub.pred_mme_ops.empty()) {
      std::vector<size_t> order(sub.pred_mme_ops.size());
      for (size_t k = 0u; k < order.size(); ++k) order[k] = k;
      auto key_of = [&](size_t idx) -> std::tuple<uint64_t, uint32_t, int64_t, uint64_t> {
        const AddrRef& r = sub.pred_mme_ops[idx].pred_line;
        if (r.is_patched()) {
          return {r.graph_id, r.patch_id, r.patch_offset, uint64_t(0)};
        }
        return {uint64_t(0), uint32_t(0), int64_t(0), r.addr};
      };
      std::sort(order.begin(), order.end(),
                [&](size_t a, size_t b) { return key_of(a) < key_of(b); });
      for (size_t k = 0u; k < order.size(); ++k) {
        auto& rec = sub.pred_mme_ops[order[k]];
        const AddrRef& cur_line = rec.pred_line;
        if (!sub.pred_snap_ranges.empty()) {
          auto& last = sub.pred_snap_ranges.back();
          const bool same_slot =
              (last.base_line.is_patched() == cur_line.is_patched()) &&
              (!cur_line.is_patched() ||
               (last.base_line.graph_id == cur_line.graph_id &&
                last.base_line.patch_id == cur_line.patch_id));
          if (same_slot) {
            uint64_t diff = 0ull;
            const bool non_neg = cur_line.is_patched()
                                     ? detail::checked_diff_i64_u64(
                                           cur_line.patch_offset, last.base_line.patch_offset, diff)
                                     : (cur_line.addr >= last.base_line.addr
                                            ? ((diff = cur_line.addr - last.base_line.addr), true)
                                            : false);
            const uint64_t span =
                static_cast<uint64_t>(last.num_lines) * detail::kPredicateLineBytes;
            if (non_neg && (diff % detail::kPredicateLineBytes) == 0ull) {
              if (diff < span) {
                rec.range_idx = static_cast<uint32_t>(sub.pred_snap_ranges.size() - 1u);
                rec.line_off = static_cast<uint32_t>(diff / detail::kPredicateLineBytes);
                continue;
              }
              if (diff == span) {
                rec.range_idx = static_cast<uint32_t>(sub.pred_snap_ranges.size() - 1u);
                rec.line_off = last.num_lines;
                last.num_lines += 1u;
                continue;
              }
            }
          }
        }
        rec.range_idx = static_cast<uint32_t>(sub.pred_snap_ranges.size());
        rec.line_off = 0u;
        sub.pred_snap_ranges.push_back(PredLineRange{cur_line, 1u});
      }
    }

    // Identify final active chunk for each group independently so done_sob is signaled ONCE
    // per epoch and TPC chunk boundaries never artificially fragment MME ECBs (or vice versa).
    if (sub.has_tpc) {
      sub.expected_signals =
          static_cast<uint16_t>(sub.expected_signals + detail::kStaticNumTpcCores);
    }
    if (sub.has_mme) {
      sub.expected_signals =
          static_cast<uint16_t>(sub.expected_signals + detail::kStaticNumMmeCores);
    }

    if (!epoch_use_arc_cond) {
      const size_t n_tpc_c = sub.has_tpc ? tpc_drafts.size() : 0u;
      const size_t n_mme_c = sub.has_mme ? mme_drafts.size() : 0u;
      const size_t n_zip = std::max(n_tpc_c, n_mme_c);
      sub.chunks.reserve(n_zip);
      for (size_t c = 0u; c < n_zip; ++c) {
        const bool ch_tpc = (c < n_tpc_c && tpc_drafts[c].has_ops);
        const bool ch_mme = (c < n_mme_c && mme_drafts[c].has_ops);
        if (!ch_tpc && !ch_mme) continue;
        StaticPredChunk ch{};
        ch.has_tpc = ch_tpc;
        ch.has_mme = ch_mme;
        if (ch_tpc) {
          const bool is_last_tpc = (c + 1u == n_tpc_c);
          append_static_group_chunk_into_blob(
              tpc_drafts[c].progs, tpc_drafts[c].addr_patches, tpc_drafts[c].srf_patches,
              seg_done_sob_mmio, zero_pred_va,
              /*restore_predicates=*/(is_last_tpc && epoch_tpc_used_pred),
              /*emit_done_signal=*/is_last_tpc,
              sub.tpc_code_cpu, ch.tpc_meta_cpu, sub.addr_patches, sub.srf_patches);
        }
        if (ch_mme) {
          const bool is_last_mme = (c + 1u == n_mme_c);
          append_static_group_chunk_into_blob(
              mme_drafts[c].progs, mme_drafts[c].addr_patches, mme_drafts[c].srf_patches,
              seg_done_sob_mmio, zero_pred_va,
              /*restore_predicates=*/(is_last_mme && epoch_mme_used_pred),
              /*emit_done_signal=*/is_last_mme,
              sub.mme_code_cpu, ch.mme_meta_cpu, sub.addr_patches, sub.srf_patches);
        }
        sub.chunks.push_back(std::move(ch));
      }
    }

    if (sub.has_tpc) {
      const size_t sz = align_up(std::max<size_t>(sub.tpc_code_cpu.size(), 256u), 256u);
      sub.tpc_code_cpu.resize(sz, 0u);
    }
    if (sub.has_mme) {
      const size_t sz = align_up(std::max<size_t>(sub.mme_code_cpu.size(), 256u), 256u);
      sub.mme_code_cpu.resize(sz, 0u);
    }

    if (num_patch_slots > 0u) {
      sub.addr_slot_bounds =
          detail::build_slot_offset_bounds(num_patch_slots, sub.addr_patches);
      if (patch_bound != nullptr && patch_bases != nullptr) {
        const size_t n_check = std::min({num_patch_slots, patch_bound->size(),
                                         patch_bases->size(), sub.addr_slot_bounds.size()});
        for (size_t pid = 1u; pid < n_check; ++pid) {
          if ((*patch_bound)[pid] && sub.addr_slot_bounds[pid].has_targets) {
            detail::validate_addr_slot_bounds((*patch_bases)[pid], sub.addr_slot_bounds[pid]);
          }
        }
      }
    }

    // Pure-host CCB & host_shared ring capacity checks BEFORE any HBM allocation or PDMA upload.
    detail::validate_ccb_request_size(compute_static_pred_subseg_ccb_need(sub),
                                      kComputeCcbBytes, "pack_static_pred_ops");
    bool tpc_patched = !sub.srf_patches.empty();
    bool mme_patched = false;
    for (const auto& p : sub.addr_patches) {
      if (p.target_blob == detail::PatchBlobKind::Tpc) tpc_patched = true;
      if (p.target_blob == detail::PatchBlobKind::Mme) mme_patched = true;
    }
    if (upload_to_device) {
      const size_t runtime_ring =
          (sub.has_tpc && tpc_patched ? aligned_ring_snap_bytes(sub.tpc_code_cpu.size()) : 0u) +
          (sub.has_mme && mme_patched ? aligned_ring_snap_bytes(sub.mme_code_cpu.size()) : 0u);
      if (runtime_ring > kStreamRingBytes) {
        throw std::runtime_error(
            "Static-CQ payload exceeds 16 MiB Stream host_shared ring buffer");
      }
    }

    out.num_mme_ops += sub.num_mme_ops;
    out.num_tpc_ops += sub.num_tpc_ops;
    out.work += sub.work;
    out.patched_work.append(sub.patched_work);
    out.sub_segs.push_back(std::move(sub));
  }

  // Pass 3: Allocate device HBM and upload only AFTER every sub-segment passed host validation.
  if (upload_to_device) {
    for (auto& sub : out.sub_segs) {
      bool tpc_patched = !sub.srf_patches.empty();
      bool mme_patched = false;
      for (const auto& p : sub.addr_patches) {
        if (p.target_blob == detail::PatchBlobKind::Tpc) tpc_patched = true;
        if (p.target_blob == detail::PatchBlobKind::Mme) mme_patched = true;
      }
      size_t stage_sz = 0u;
      std::vector<size_t> tpc_meta_offs(sub.chunks.size(), 0u);
      std::vector<size_t> mme_meta_offs(sub.chunks.size(), 0u);
      size_t tpc_code_off = 0u, mme_code_off = 0u;
      for (size_t c = 0u; c < sub.chunks.size(); ++c) {
        if (sub.chunks[c].has_tpc) {
          sub.chunks[c].tpc_meta_buf =
              dev.impl().alloc_hbm_shared(sub.chunks[c].tpc_meta_cpu.size(), 256u);
          tpc_meta_offs[c] = stage_sz;
          stage_sz += sub.chunks[c].tpc_meta_cpu.size();
        }
        if (sub.chunks[c].has_mme) {
          sub.chunks[c].mme_meta_buf =
              dev.impl().alloc_hbm_shared(sub.chunks[c].mme_meta_cpu.size(), 256u);
          mme_meta_offs[c] = stage_sz;
          stage_sz += sub.chunks[c].mme_meta_cpu.size();
        }
      }
      if (sub.has_tpc) {
        if (!tpc_patched) {
          sub.tpc_code_buf = dev.impl().alloc_hbm_within_4g(sub.tpc_code_cpu.size(), 256u);
          tpc_code_off = stage_sz;
          stage_sz += sub.tpc_code_cpu.size();
          out.immutable_blob_bytes += sub.tpc_code_cpu.size();
        } else {
          out.patched_blob_bytes += sub.tpc_code_cpu.size();
        }
      }
      if (sub.has_mme) {
        if (!mme_patched) {
          sub.mme_code_buf = dev.impl().alloc_hbm_within_4g(sub.mme_code_cpu.size(), 256u);
          mme_code_off = stage_sz;
          stage_sz += sub.mme_code_cpu.size();
          out.immutable_blob_bytes += sub.mme_code_cpu.size();
        } else {
          out.patched_blob_bytes += sub.mme_code_cpu.size();
        }
      }
      auto stage = dev.impl().alloc_host_pinned_internal(stage_sz, /*track_external=*/false);
      auto* sptr = static_cast<uint8_t*>(stage.host_ptr);
      for (size_t c = 0u; c < sub.chunks.size(); ++c) {
        if (sub.chunks[c].has_tpc) {
          std::memcpy(sptr + tpc_meta_offs[c], sub.chunks[c].tpc_meta_cpu.data(),
                      sub.chunks[c].tpc_meta_cpu.size());
        }
        if (sub.chunks[c].has_mme) {
          std::memcpy(sptr + mme_meta_offs[c], sub.chunks[c].mme_meta_cpu.data(),
                      sub.chunks[c].mme_meta_cpu.size());
        }
      }
      if (sub.has_tpc && !tpc_patched) {
        std::memcpy(sptr + tpc_code_off, sub.tpc_code_cpu.data(), sub.tpc_code_cpu.size());
      }
      if (sub.has_mme && !mme_patched) {
        std::memcpy(sptr + mme_code_off, sub.mme_code_cpu.data(), sub.mme_code_cpu.size());
      }
      {
        std::lock_guard<std::mutex> lk(dev.impl().dma_mu);
        dev.impl().run_sys_dma_staged_locked(
            dev, /*is_tx=*/true, stage,
            [&](Stream& tx) {
              for (size_t c = 0u; c < sub.chunks.size(); ++c) {
                if (sub.chunks[c].has_tpc) {
                  tx.copy_h2d(sub.chunks[c].tpc_meta_buf.dev_addr, stage.dev_addr + tpc_meta_offs[c],
                              sub.chunks[c].tpc_meta_cpu.size());
                }
                if (sub.chunks[c].has_mme) {
                  tx.copy_h2d(sub.chunks[c].mme_meta_buf.dev_addr, stage.dev_addr + mme_meta_offs[c],
                              sub.chunks[c].mme_meta_cpu.size());
                }
              }
              if (sub.has_tpc && !tpc_patched) {
                tx.copy_h2d(sub.tpc_code_buf.dev_addr, stage.dev_addr + tpc_code_off,
                            sub.tpc_code_cpu.size());
              }
              if (sub.has_mme && !mme_patched) {
                tx.copy_h2d(sub.mme_code_buf.dev_addr, stage.dev_addr + mme_code_off,
                            sub.mme_code_cpu.size());
              }
            },
            [&]() noexcept {
              auto& di = dev.impl();
              for (auto& ch : sub.chunks) {
                if (ch.tpc_meta_buf) di.retire_buffer_unchecked(ch.tpc_meta_buf);
                if (ch.mme_meta_buf) di.retire_buffer_unchecked(ch.mme_meta_buf);
              }
              if (sub.tpc_code_buf && !tpc_patched) di.retire_buffer_unchecked(sub.tpc_code_buf);
              if (sub.mme_code_buf && !mme_patched) di.retire_buffer_unchecked(sub.mme_code_buf);
            });
      }
      if (sub.has_tpc && !tpc_patched) sub.tpc_code_cpu.clear();
      if (sub.has_mme && !mme_patched) sub.mme_code_cpu.clear();
    }
  }

  return out;
}

}  // namespace

// -----------------------------------------------------------------------------
// TensorDesc (validated via pure-host tpc_tensor_validate.hpp)
// -----------------------------------------------------------------------------
TensorDesc TensorDesc::contiguous(AddrRef addr, DType dt, Access access,
                                  std::initializer_list<uint32_t> shape) {
  return detail::make_contiguous_tensor_desc(addr, dt, access, shape);
}

TensorDesc TensorDesc::strided(AddrRef addr, DType dt, Access access,
                               std::initializer_list<uint32_t> shape,
                               std::initializer_list<uint32_t> strides) {
  return detail::make_strided_tensor_desc(addr, dt, access, shape, strides);
}

size_t TensorDesc::byte_span() const {
  return detail::validate_tpc_tensor_desc(*this);
}

// -----------------------------------------------------------------------------
// Shared Single-Op Packers (used by Stream Eager mode)
// -----------------------------------------------------------------------------
PackedGraph pack_single_gemm(const GemmParams& params,
                             uint64_t sram_base, uint64_t sram_size) {
  if (params.addr_a.is_patched() || params.addr_b.is_patched() ||
      params.addr_c.is_patched()) {
    throw std::invalid_argument("Cannot use PatchSlot in Eager mode; use begin_capture()");
  }
  auto acts = build_gemm_activations(params);
  if (acts.size() > kMaxGraphMmeOps) {
    throw std::runtime_error("Single GEMM exceeds 8191 MME virtual SOB limit");
  }
  std::vector<MmeOpRec> mme_ops;
  mme_ops.reserve(acts.size());
  for (size_t i = 0; i < acts.size(); ++i) {
    MmeOpRec rec{};
    rec.pair = acts[i];
    rec.addr_a = params.addr_a;
    rec.addr_b = params.addr_b;
    rec.addr_c = params.addr_c;
    if (i == 0u) populate_mme_work_fields(rec, params);
    mme_ops.push_back(rec);
  }
  return pack_ops(mme_ops, {}, {}, sram_base, sram_size);
}

PackedGraph pack_single_tpc(const TpcKernel& kernel,
                            const std::vector<TensorDesc>& tensors,
                            const TpcLaunchParams& params,
                            uint64_t sram_base, uint64_t sram_size) {
  if (!kernel) throw std::invalid_argument("Invalid TpcKernel");
  if (tensors.size() > 16) throw std::invalid_argument("Gaudi2 TPC supports at most 16 tensors");
  if (params.srfs.size() > 32) throw std::invalid_argument("Gaudi2 TPC supports at most 32 SRFs");
  detail::validate_tpc_launch_grid(params);
  for (const auto& t : tensors) {
    if (t.addr.is_patched()) {
      throw std::invalid_argument("Cannot use PatchSlot in Eager mode; use begin_capture()");
    }
    (void)detail::validate_tpc_tensor_desc(t);
  }
  for (const auto& s : params.srfs) {
    if (s.is_patched()) {
      throw std::invalid_argument("Cannot use PatchSlot in Eager mode; use begin_capture()");
    }
  }
  TpcOpRec op{};
  op.kernel_addr = kernel.code_addr();
  op.tensors = tensors;
  op.params = params;
  op.params.small_vlm = params.small_vlm || kernel.small_vlm();
  return pack_ops({}, {std::move(op)}, {}, sram_base, sram_size);
}

StaticPredSegment pack_single_static_gemm(const Device& dev, const GemmParams& params) {
  detail::validate_predicate_ref(params.predicate, "Stream::gemm");
  if (params.addr_a.is_patched() || params.addr_b.is_patched() ||
      params.addr_c.is_patched() ||
      (params.predicate.active() && params.predicate.line.is_patched())) {
    throw std::invalid_argument("Cannot use PatchSlot in Eager mode; use begin_capture()");
  }
  StaticPredOpRec rec{};
  rec.is_mme = true;
  rec.start_seq = 1u;
  rec.predicate = params.predicate;
  rec.gemm_params = params;
  rec.mme_acts = build_gemm_activations(params);
  if (rec.mme_acts.size() > kMaxGraphMmeOps) {
    throw std::runtime_error("Single GEMM exceeds 8191 MME virtual SOB limit");
  }
  return pack_static_pred_ops(dev, {std::move(rec)}, /*num_patch_slots=*/0u,
                              /*upload_to_device=*/false);
}

StaticPredSegment pack_single_static_tpc(const Device& dev,
                                         const TpcKernel& kernel,
                                         const std::vector<TensorDesc>& tensors,
                                         const TpcLaunchParams& params) {
  if (!kernel) throw std::invalid_argument("Invalid TpcKernel");
  if (tensors.size() > 16) throw std::invalid_argument("Gaudi2 TPC supports at most 16 tensors");
  if (params.srfs.size() > 32) throw std::invalid_argument("Gaudi2 TPC supports at most 32 SRFs");
  detail::validate_predicate_ref(params.predicate, "Stream::tpc");
  if (!params.core_range.valid()) {
    throw std::invalid_argument("Stream::tpc: invalid TPC CoreRange");
  }
  detail::validate_tpc_launch_grid(params);
  if (params.predicate.active() && params.predicate.line.is_patched()) {
    throw std::invalid_argument("Cannot use PatchSlot in Eager mode; use begin_capture()");
  }
  for (const auto& t : tensors) {
    if (t.addr.is_patched()) {
      throw std::invalid_argument("Cannot use PatchSlot in Eager mode; use begin_capture()");
    }
    (void)detail::validate_tpc_tensor_desc(t);
  }
  for (const auto& s : params.srfs) {
    if (s.is_patched()) {
      throw std::invalid_argument("Cannot use PatchSlot in Eager mode; use begin_capture()");
    }
  }
  StaticPredOpRec rec{};
  rec.is_mme = false;
  rec.start_seq = 1u;
  rec.predicate = params.predicate;
  rec.tpc_kernel_addr = kernel.code_addr();
  rec.tpc_tensors = tensors;
  rec.tpc_params = params;
  rec.tpc_params.small_vlm = params.small_vlm || kernel.small_vlm();
  return pack_static_pred_ops(dev, {std::move(rec)}, /*num_patch_slots=*/0u,
                              /*upload_to_device=*/false);
}

PackedGraph pack_single_edma_copy(AddrRef dst, AddrRef src, size_t bytes,
                                  uint64_t sram_base, uint64_t sram_size) {
  if (dst.is_patched() || src.is_patched()) {
    throw std::invalid_argument("Cannot use PatchSlot in Eager mode; use begin_capture()");
  }
  auto ops = build_edma_linear_ops(dst, src, bytes);
  if (ops.size() > kMaxGraphEdmaOps) {
    throw std::runtime_error("Single edma_copy exceeds 1023 EDMA virtual SOB limit");
  }
  return pack_ops({}, {}, ops, sram_base, sram_size);
}

PackedGraph pack_single_edma_copy_2d(const EdmaCopy2DParams& params,
                                     uint64_t sram_base, uint64_t sram_size) {
  if (params.dst.is_patched() || params.src.is_patched()) {
    throw std::invalid_argument("Cannot use PatchSlot in Eager mode; use begin_capture()");
  }
  size_t s_span = 0, d_span = 0;
  auto ops = build_edma_2d_ops(params, s_span, d_span);
  if (ops.size() > kMaxGraphEdmaOps) {
    throw std::runtime_error("Single edma_copy_2d exceeds 1023 EDMA virtual SOB limit");
  }
  return pack_ops({}, {}, ops, sram_base, sram_size);
}

// -----------------------------------------------------------------------------
// Graph::Impl (Single-source-of-truth HazardEngine + Kernel & Slot Ownership)
// -----------------------------------------------------------------------------
namespace {

struct ProgOpRef {
  enum class Kind : uint8_t { Mme = 0, Tpc = 1, Edma = 2, Barrier = 3 };
  Kind kind = Kind::Mme;
  uint32_t start_idx = 0;
  uint16_t count = 0;
  uint64_t op_index = 0;
};

struct RecordedSegment {
  enum class Kind : uint8_t { Compute = 0, CommLaunch = 1, ComputeWaitComm = 2, StaticPredCompute = 3 };
  Kind kind = Kind::Compute;
  std::vector<MmeOpRec> mme_ops;
  std::vector<TpcOpRec> tpc_ops;
  std::vector<EdmaOpRec> edma_ops;
  std::vector<ProgOpRef> prog_ops;
  std::vector<StaticPredOpRec> static_pred_ops;
  detail::HazardEngine hazard;
  CommStep comm_step;
  uint64_t comm_op_index = 0;
  int32_t wait_comm_step = -1;
};

}  // namespace

struct Graph::Impl {

  uint64_t graph_id = g_next_graph_id.fetch_add(1, std::memory_order_relaxed);
  uint64_t bound_device_uid = 0;  // Bound on first TpcKernel or CommStep (0 = device-agnostic)
  std::vector<MmeOpRec> mme_ops;
  std::vector<TpcOpRec> tpc_ops;
  std::vector<EdmaOpRec> edma_ops;
  std::vector<ProgOpRef> prog_ops;
  std::vector<StaticPredOpRec> static_pred_ops;
  uint64_t next_op_index = 0;
  std::vector<detail::EphemeralCandidate> ephemeral_candidates;
  uint16_t static_mme_seq = 0;
  uint16_t static_tpc_seq = 0;
  size_t open_static_mme_ops = 0;
  size_t open_static_tpc_ops = 0;
  std::vector<MmeActivationPair> tmp_mme_acts;
  detail::HazardEngine hazard;
  std::vector<RecordedSegment> sealed_segments;
  int32_t last_compute_step = -1;
  std::vector<int32_t> pending_joined_comms;
  size_t sealed_mme_ops = 0;
  size_t sealed_tpc_ops = 0;
  size_t sealed_edma_ops = 0;
  std::vector<std::shared_ptr<TpcCodeAlloc>> kernel_refs;

  uint32_t next_patch_id = 1;
  std::vector<PatchSlotKind> slot_kinds{PatchSlotKind::None};
  std::vector<uint8_t> patch_required{0};
  std::vector<uint8_t> patch_initially_bound{1};
  std::vector<uint64_t> patch_initial_bases{0};
  std::vector<uint32_t> patch_initial_srf_vals{0u};
  std::vector<uint32_t> patch_srf_max_vals{0u};

  void record_srf_max_val(uint32_t pid, uint32_t max_val) {
    if (pid == 0u || max_val == 0u || pid >= patch_srf_max_vals.size()) return;
    if (patch_srf_max_vals[pid] == 0u || max_val < patch_srf_max_vals[pid]) {
      patch_srf_max_vals[pid] = max_val;
    }
  }
  // Offset bounds for non-Compute-op references (Comm steps & explicit require_disjoint()).
  std::vector<detail::SlotOffsetBounds> extra_addr_bounds{detail::SlotOffsetBounds{}};
  // Graph-wide per-PatchSlot congruence alignment constraints (require_aligned / try_require_aligned).
  std::vector<detail::SlotAlignmentConstraint> addr_slot_aligns{detail::SlotAlignmentConstraint{}};
  // Per-PatchSlot metadata for EdmaBytes and CommSlices slots (1-based).
  std::vector<uint32_t> edma_slot_max_bytes{0u};
  std::vector<CommSliceSlotData> comm_slice_slots{CommSliceSlotData{}};
  std::vector<LinkedCommSelfCopy> linked_comm_self_copies;
  // Graph-wide unconditional disjointness contracts declared via require_disjoint().
  // Owned by Graph::Impl (never tied to an ephemeral per-segment HazardEngine).
  std::vector<detail::UnorderedAliasPair> graph_disjoint_pairs;
  // Per-Comm capture-time small-inbox ring slot cursor (owned by Graph, not Comm).
  std::vector<std::pair<const void*, uint32_t>> comm_inbox_slot_cursors;

  uint32_t next_comm_inbox_slot(const void* comm_identity) {
    for (auto& kv : comm_inbox_slot_cursors) {
      if (kv.first == comm_identity) {
        return kv.second++;
      }
    }
    comm_inbox_slot_cursors.emplace_back(comm_identity, 1u);
    return 0u;
  }

  void validate_addr_ref(const AddrRef& ref) const {
    if (!ref.is_patched()) return;
    if (ref.graph_id != graph_id || ref.patch_id >= slot_kinds.size()) {
      throw std::invalid_argument(
          "AddrRef PatchSlot does not belong to this Graph");
    }
    if (slot_kinds[ref.patch_id] != PatchSlotKind::Addr) {
      throw std::invalid_argument(
          "PatchSlot used as AddrRef is not an address parameter");
    }
  }

  void validate_srf_arg(const SrfArg& srf) const {
    if (!srf.is_patched()) return;
    if (srf.graph_id != graph_id || srf.patch_id >= slot_kinds.size()) {
      throw std::invalid_argument(
          "SrfArg PatchSlot does not belong to this Graph");
    }
    if (slot_kinds[srf.patch_id] != PatchSlotKind::Srf) {
      throw std::invalid_argument(
          "PatchSlot used as SrfArg is not an SRF parameter");
    }
  }

  void validate_edma_bytes_arg(const EdmaBytesArg& arg) const {
    if (!arg.is_patched()) return;
    if (arg.graph_id != graph_id || arg.patch_id >= slot_kinds.size()) {
      throw std::invalid_argument(
          "EdmaBytesArg PatchSlot does not belong to this Graph");
    }
    if (slot_kinds[arg.patch_id] != PatchSlotKind::EdmaBytes) {
      throw std::invalid_argument(
          "PatchSlot used as EdmaBytesArg is not an EdmaBytes parameter");
    }
    if (arg.max_bytes != static_cast<size_t>(edma_slot_max_bytes[arg.patch_id])) {
      throw std::invalid_argument(
          "EdmaBytesArg max_bytes does not match captured EdmaBytes PatchSlot");
    }
  }

  void validate_comm_slice_arg(const CommSliceArg& arg,
                               uint32_t expected_world_size,
                               size_t required_unit_bytes = 1u,
                               bool commit = true) {
    if (!arg.is_patched()) return;
    if (arg.graph_id != graph_id || arg.patch_id >= slot_kinds.size()) {
      throw std::invalid_argument(
          "CommSliceArg PatchSlot does not belong to this Graph");
    }
    if (slot_kinds[arg.patch_id] != PatchSlotKind::CommSlices) {
      throw std::invalid_argument(
          "PatchSlot used as CommSliceArg is not a CommSlices parameter");
    }
    if (required_unit_bytes == 0u) {
      throw std::invalid_argument(
          "CommSliceArg required_unit_bytes must be non-zero");
    }
    auto& sd = comm_slice_slots[arg.patch_id];
    if (expected_world_size != 0u && sd.world_size != expected_world_size) {
      throw std::invalid_argument(
          "CommSliceArg world_size does not match Comm::world_size()");
    }
    if (arg.world_size != sd.world_size) {
      throw std::invalid_argument(
          "CommSliceArg world_size does not match captured CommSlices PatchSlot");
    }
    for (uint32_t r = 0u; r < sd.world_size; ++r) {
      if (arg.max_send_bytes[r] != sd.max_send_bytes[r] ||
          arg.max_recv_bytes[r] != sd.max_recv_bytes[r]) {
        throw std::invalid_argument(
            "CommSliceArg max bytes do not match captured CommSlices PatchSlot");
      }
      if ((sd.max_send_bytes[r] % required_unit_bytes) != 0u ||
          (sd.max_recv_bytes[r] % required_unit_bytes) != 0u) {
        throw std::invalid_argument(
            "CommSliceArg max bytes must be a multiple of required element byte width (" +
            std::to_string(required_unit_bytes) + ")");
      }
    }
    const size_t new_unit = checked_comm_slice_unit_lcm(arg.patch_id, required_unit_bytes);
    if (commit) {
      sd.unit_bytes = new_unit;
    }
  }

  size_t checked_comm_slice_unit_lcm(uint32_t patch_id, size_t required_unit_bytes) const {
    if (patch_id == 0u) return 1u;
    if (patch_id >= slot_kinds.size() || slot_kinds[patch_id] != PatchSlotKind::CommSlices) {
      throw std::invalid_argument("Graph: CommStep references invalid CommSlices PatchSlot");
    }
    if (required_unit_bytes == 0u) {
      throw std::invalid_argument("Graph: CommStep required_unit_bytes must be non-zero");
    }
    const auto& sd = comm_slice_slots[patch_id];
    if (required_unit_bytes <= 1u) return sd.unit_bytes;
    size_t a = sd.unit_bytes, b = required_unit_bytes;
    while (b != 0u) {
      const size_t t = a % b;
      a = b;
      b = t;
    }
    const size_t q = sd.unit_bytes / a;
    if (required_unit_bytes > std::numeric_limits<size_t>::max() / q) {
      throw std::overflow_error("CommSliceArg required_unit_bytes LCM overflow");
    }
    return q * required_unit_bytes;
  }

  void mark_addr_used(const AddrRef& ref) {
    if (ref.is_patched()) patch_required[ref.patch_id] = 1u;
  }

  void mark_extra_addr_bounds(const AddrRef& ref, size_t access_bytes = 0u) {
    if (!ref.is_patched()) return;
    detail::record_slot_target_bounds(
        extra_addr_bounds[ref.patch_id], ref.patch_offset, access_bytes);
  }

  void mark_srf_used(const SrfArg& srf) {
    if (srf.is_patched()) patch_required[srf.patch_id] = 1u;
  }

  void retain_kernel(const std::shared_ptr<TpcCodeAlloc>& code) {
    if (!code) return;
    for (const auto& existing : kernel_refs) {
      if (existing.get() == code.get()) return;
    }
    kernel_refs.push_back(code);
  }

  void bind_or_check_device(uint64_t uid, const char* err_msg) {
    if (uid == 0u) return;
    if (bound_device_uid == 0u) {
      bound_device_uid = uid;
    } else if (bound_device_uid != uid) {
      throw std::invalid_argument(err_msg);
    }
  }

  int32_t seal_compute_segment() {
    if (!mme_ops.empty() || !tpc_ops.empty() || !edma_ops.empty()) {
      RecordedSegment seg{};
      seg.kind = RecordedSegment::Kind::Compute;
      sealed_mme_ops += mme_ops.size();
      sealed_tpc_ops += tpc_ops.size();
      sealed_edma_ops += edma_ops.size();
      seg.mme_ops = std::move(mme_ops);
      seg.tpc_ops = std::move(tpc_ops);
      seg.edma_ops = std::move(edma_ops);
      seg.prog_ops = std::move(prog_ops);
      seg.hazard = std::move(hazard);
      sealed_segments.push_back(std::move(seg));
      mme_ops.clear();
      tpc_ops.clear();
      edma_ops.clear();
      prog_ops.clear();
      hazard = detail::HazardEngine{};
      last_compute_step = static_cast<int32_t>(sealed_segments.size() - 1u);
      // Any prior ComputeWaitComm runs before this newly sealed Compute segment on the
      // FIFO Compute stream, so waiting on last_compute_step transitively covers them.
      pending_joined_comms.clear();
    } else if (!static_pred_ops.empty()) {
      RecordedSegment seg{};
      seg.kind = RecordedSegment::Kind::StaticPredCompute;
      sealed_mme_ops += open_static_mme_ops;
      sealed_tpc_ops += open_static_tpc_ops;
      seg.static_pred_ops = std::move(static_pred_ops);
      sealed_segments.push_back(std::move(seg));
      static_pred_ops.clear();
      static_mme_seq = 0u;
      static_tpc_seq = 0u;
      open_static_mme_ops = 0u;
      open_static_tpc_ops = 0u;
      last_compute_step = static_cast<int32_t>(sealed_segments.size() - 1u);
      pending_joined_comms.clear();
    }
    return last_compute_step;
  }

  void ensure_segment_capacity(size_t need_mme, size_t need_tpc, size_t need_edma,
                               const char* where) {
    if (need_mme > kMaxGraphMmeOps || need_tpc > kMaxGraphTpcOps ||
        need_edma > kMaxGraphEdmaOps) {
      throw std::runtime_error(
          std::string(where) + ": single op exceeds per-segment Virtual SOB limit (need mme=" +
          std::to_string(need_mme) + "/" + std::to_string(kMaxGraphMmeOps) +
          ", tpc=" + std::to_string(need_tpc) + "/" + std::to_string(kMaxGraphTpcOps) +
          ", edma=" + std::to_string(need_edma) + "/" + std::to_string(kMaxGraphEdmaOps) + ")");
    }
    if (!static_pred_ops.empty()) {
      (void)seal_compute_segment();
    }
    if (mme_ops.size() + need_mme > kMaxGraphMmeOps ||
        tpc_ops.size() + need_tpc > kMaxGraphTpcOps ||
        edma_ops.size() + need_edma > kMaxGraphEdmaOps) {
      (void)seal_compute_segment();
    }
  }

  std::vector<int32_t> compute_frontier() const {
    std::vector<int32_t> frontier;
    if (last_compute_step >= 0) {
      frontier.push_back(last_compute_step);
    }
    for (int32_t c : pending_joined_comms) {
      if (std::find(frontier.begin(), frontier.end(), c) == frontier.end()) {
        frontier.push_back(c);
      }
    }
    return frontier;
  }

  bool is_comm_launch_step(int32_t step_idx) const {
    return step_idx >= 0 &&
           static_cast<size_t>(step_idx) < sealed_segments.size() &&
           sealed_segments[static_cast<size_t>(step_idx)].kind ==
               RecordedSegment::Kind::CommLaunch;
  }

  bool is_comm_step_already_joined(int32_t wait_comm_step) const {
    for (const auto& seg : sealed_segments) {
      if (seg.kind == RecordedSegment::Kind::ComputeWaitComm &&
          seg.wait_comm_step == wait_comm_step) {
        return true;
      }
    }
    return false;
  }

  int32_t add_comm_launch_step(CommStep step) {
    if (step.device_uid != 0u && bound_device_uid != 0u && bound_device_uid != step.device_uid) {
      throw std::invalid_argument(
          "Graph: Comm belongs to a different Device than previously recorded ops");
    }
    validate_addr_ref(step.send);
    validate_addr_ref(step.recv);
    size_t new_unit_bytes = 1u;
    if (step.comm_slice_patch_id != 0u) {
      new_unit_bytes = checked_comm_slice_unit_lcm(step.comm_slice_patch_id,
                                                   step.required_unit_bytes);
    }

    std::vector<int32_t> clean_waits;
    clean_waits.reserve(step.wait_steps.size());
    for (int32_t w : step.wait_steps) {
      if (w < 0 || static_cast<size_t>(w) >= sealed_segments.size()) {
        throw std::logic_error("Graph: invalid Fork predecessor step index on CommLaunch");
      }
      if (std::find(clean_waits.begin(), clean_waits.end(), w) == clean_waits.end()) {
        clean_waits.push_back(w);
      }
    }
    step.wait_steps = std::move(clean_waits);

    bind_or_check_device(step.device_uid,
                         "Graph: Comm belongs to a different Device than previously recorded ops");
    mark_addr_used(step.send);
    mark_addr_used(step.recv);
    mark_extra_addr_bounds(step.send, step.send_bytes);
    mark_extra_addr_bounds(step.recv, step.recv_bytes);
    if (step.comm_slice_patch_id != 0u) {
      comm_slice_slots[step.comm_slice_patch_id].unit_bytes = new_unit_bytes;
      patch_required[step.comm_slice_patch_id] = 1u;
    }

    RecordedSegment cseg{};
    cseg.kind = RecordedSegment::Kind::CommLaunch;
    cseg.comm_step = std::move(step);
    cseg.comm_op_index = next_op_index++;
    sealed_segments.push_back(std::move(cseg));
    return static_cast<int32_t>(sealed_segments.size() - 1u);
  }

  int32_t add_compute_wait_comm_step(int32_t wait_comm_step) {
    if (!is_comm_launch_step(wait_comm_step)) {
      throw std::logic_error("Graph: ComputeWaitComm target is not a valid CommLaunch step");
    }
    if (is_comm_step_already_joined(wait_comm_step)) {
      return -1;
    }
    (void)seal_compute_segment();
    RecordedSegment wseg{};
    wseg.kind = RecordedSegment::Kind::ComputeWaitComm;
    wseg.wait_comm_step = wait_comm_step;
    sealed_segments.push_back(std::move(wseg));
    if (std::find(pending_joined_comms.begin(), pending_joined_comms.end(), wait_comm_step) ==
        pending_joined_comms.end()) {
      pending_joined_comms.push_back(wait_comm_step);
    }
    return static_cast<int32_t>(sealed_segments.size() - 1u);
  }

  int32_t add_sequential_comm_step(CommStep step) {
    // Validate BEFORE mutating sealed_segments.
    if (step.device_uid != 0u && bound_device_uid != 0u &&
        bound_device_uid != step.device_uid) {
      throw std::invalid_argument(
          "Graph: Comm belongs to a different Device than previously recorded ops");
    }
    validate_addr_ref(step.send);
    validate_addr_ref(step.recv);
    if (step.comm_slice_patch_id != 0u) {
      (void)checked_comm_slice_unit_lcm(step.comm_slice_patch_id,
                                        step.required_unit_bytes);
    }
    for (int32_t w : step.wait_steps) {
      if (w < 0 || static_cast<size_t>(w) >= sealed_segments.size()) {
        throw std::logic_error("Graph: invalid Fork predecessor step index on CommLaunch");
      }
    }
    (void)seal_compute_segment();
    // Preserve any pre-populated wait_steps (e.g. same-graph mixed Fork/Sequential
    // pending Comm waits on comm.stream()) AND merge compute_frontier().
    for (int32_t w : compute_frontier()) {
      if (std::find(step.wait_steps.begin(), step.wait_steps.end(), w) ==
          step.wait_steps.end()) {
        step.wait_steps.push_back(w);
      }
    }
    const int32_t c_idx = add_comm_launch_step(std::move(step));
    (void)add_compute_wait_comm_step(c_idx);
    return c_idx;
  }

  void verify_fork_join_closed() const {
    const size_t n = sealed_segments.size();
    if (n == 0u) return;
    std::vector<uint8_t> joined(n, 0u);
    for (size_t i = 0u; i < n; ++i) {
      if (sealed_segments[i].kind == RecordedSegment::Kind::ComputeWaitComm) {
        const int32_t w = sealed_segments[i].wait_comm_step;
        if (w >= 0 && static_cast<size_t>(w) < n) {
          joined[static_cast<size_t>(w)] = 1u;
        }
      }
    }
    // Propagate Join backwards over per-Comm FIFO and explicit Comm -> Comm wait_steps.
    for (size_t i = n; i-- > 0;) {
      if (sealed_segments[i].kind != RecordedSegment::Kind::CommLaunch || !joined[i]) {
        continue;
      }
      const void* cid = sealed_segments[i].comm_step.comm_identity;
      if (cid != nullptr) {
        for (size_t prev = i; prev-- > 0;) {
          if (sealed_segments[prev].kind == RecordedSegment::Kind::CommLaunch &&
              sealed_segments[prev].comm_step.comm_identity == cid) {
            joined[prev] = 1u;
            break;
          }
        }
      }
      for (int32_t w : sealed_segments[i].comm_step.wait_steps) {
        if (w >= 0 && static_cast<size_t>(w) < n &&
            sealed_segments[static_cast<size_t>(w)].kind == RecordedSegment::Kind::CommLaunch) {
          joined[static_cast<size_t>(w)] = 1u;
        }
      }
    }
    for (size_t i = 0u; i < n; ++i) {
      if (sealed_segments[i].kind == RecordedSegment::Kind::CommLaunch && !joined[i]) {
        throw std::logic_error(
            "Stream::end_capture(): forked Comm collective was not joined back to the "
            "capturing Compute stream (call compute.wait(comm.stream().record()) before "
            "end_capture())");
      }
    }
  }
};

uint64_t GraphInternalAccess::graph_id(const Graph& g) {
  return g.impl_->graph_id;
}

void GraphInternalAccess::validate_addr_ref(const Graph& g, const AddrRef& ref) {
  g.impl_->validate_addr_ref(ref);
}

void GraphInternalAccess::validate_comm_slice_arg(Graph& g, const CommSliceArg& slices,
                                                  uint32_t expected_world_size,
                                                  size_t required_unit_bytes,
                                                  bool commit) {
  g.impl_->validate_comm_slice_arg(slices, expected_world_size, required_unit_bytes, commit);
}

void GraphInternalAccess::add_linked_comm_self_copy(Graph& g, LinkedCommSelfCopy link) {
  g.impl_->linked_comm_self_copies.push_back(std::move(link));
}

int32_t GraphInternalAccess::seal_compute_segment(Graph& g) {
  return g.impl_->seal_compute_segment();
}

std::vector<int32_t> GraphInternalAccess::compute_frontier(const Graph& g) {
  return g.impl_->compute_frontier();
}

bool GraphInternalAccess::is_comm_launch_step(const Graph& g, int32_t step_idx) {
  return g.impl_->is_comm_launch_step(step_idx);
}

uint32_t GraphInternalAccess::next_comm_inbox_slot(Graph& g, const void* comm_identity) {
  return g.impl_->next_comm_inbox_slot(comm_identity);
}

int32_t GraphInternalAccess::add_comm_launch_step(Graph& g, CommStep step) {
  return g.impl_->add_comm_launch_step(std::move(step));
}

int32_t GraphInternalAccess::add_compute_wait_comm_step(Graph& g, int32_t wait_comm_step) {
  return g.impl_->add_compute_wait_comm_step(wait_comm_step);
}

int32_t GraphInternalAccess::add_sequential_comm_step(Graph& g, CommStep step) {
  return g.impl_->add_sequential_comm_step(std::move(step));
}

bool GraphInternalAccess::has_ops(const Graph& g) {
  return !g.empty();
}

PackedEagerBatch GraphInternalAccess::pack_for_eager_dispatch(
    Graph& g, const Device& dev) {
  PackedEagerBatch out{};
  if (g.empty()) return out;

  const uint64_t sram_base = dev.props().sram_base;
  const uint64_t sram_size = dev.props().sram_size;
  (void)g.impl_->seal_compute_segment();
  out.segments.reserve(g.impl_->sealed_segments.size());
  for (auto& seg : g.impl_->sealed_segments) {
    if (seg.kind == RecordedSegment::Kind::Compute) {
      detail::FinalizedGraph finalized = seg.hazard.finalize_graph();
      for (size_t i = 0; i < seg.tpc_ops.size(); ++i) {
        seg.tpc_ops[i].wait = finalized.tpc_waits[i];
      }
      PackedEagerSeg es{};
      es.is_static_pred = false;
      es.compute = pack_ops(seg.mme_ops, seg.tpc_ops, seg.edma_ops,
                            sram_base, sram_size);
      out.segments.push_back(std::move(es));
    } else if (seg.kind == RecordedSegment::Kind::StaticPredCompute) {
      PackedEagerSeg es{};
      es.is_static_pred = true;
      es.static_pred = pack_static_pred_ops(dev, seg.static_pred_ops,
                                            /*num_patch_slots=*/0u,
                                            /*upload_to_device=*/false);
      out.segments.push_back(std::move(es));
    }
  }
  out.kernel_refs = std::move(g.impl_->kernel_refs);

  // Reset the batch Graph cleanly for reuse.
  g.impl_->sealed_segments.clear();
  g.impl_->mme_ops.clear();
  g.impl_->tpc_ops.clear();
  g.impl_->edma_ops.clear();
  g.impl_->prog_ops.clear();
  g.impl_->static_pred_ops.clear();
  g.impl_->next_op_index = 0u;
  g.impl_->ephemeral_candidates.clear();
  g.impl_->static_mme_seq = 0u;
  g.impl_->static_tpc_seq = 0u;
  g.impl_->open_static_mme_ops = 0u;
  g.impl_->open_static_tpc_ops = 0u;
  g.impl_->hazard = detail::HazardEngine{};
  g.impl_->kernel_refs.clear();
  g.impl_->sealed_mme_ops = 0u;
  g.impl_->sealed_tpc_ops = 0u;
  g.impl_->sealed_edma_ops = 0u;
  g.impl_->last_compute_step = -1;
  g.impl_->pending_joined_comms.clear();
  return out;
}

Graph::Graph() : impl_(std::make_unique<Impl>()) {}
Graph::~Graph() = default;
Graph::Graph(Graph&&) noexcept = default;
Graph& Graph::operator=(Graph&&) noexcept = default;

bool Graph::empty() const {
  return impl_->sealed_segments.empty() &&
         impl_->mme_ops.empty() && impl_->tpc_ops.empty() && impl_->edma_ops.empty() &&
         impl_->static_pred_ops.empty();
}

size_t Graph::num_mme_ops() const {
  return impl_->sealed_mme_ops + impl_->mme_ops.size() + impl_->open_static_mme_ops;
}
size_t Graph::num_tpc_ops() const {
  return impl_->sealed_tpc_ops + impl_->tpc_ops.size() + impl_->open_static_tpc_ops;
}
size_t Graph::num_edma_ops() const { return impl_->sealed_edma_ops + impl_->edma_ops.size(); }

size_t Graph::current_op_index() const noexcept {
  return static_cast<size_t>(impl_->next_op_index);
}

void Graph::mark_ephemeral(uint64_t hbm_addr, size_t bytes,
                           size_t op_begin, size_t op_end) {
  if (hbm_addr == 0ull || bytes == 0u || op_begin >= op_end) return;
  impl_->ephemeral_candidates.push_back(detail::EphemeralCandidate{
      hbm_addr, bytes, static_cast<uint64_t>(op_begin), static_cast<uint64_t>(op_end)});
}

AddrRef Graph::param_addr(uint64_t initial_addr) {
  const uint32_t pid = impl_->next_patch_id++;
  impl_->slot_kinds.push_back(PatchSlotKind::Addr);
  impl_->patch_required.push_back(0u);
  impl_->patch_initially_bound.push_back(initial_addr != 0 ? 1u : 0u);
  impl_->patch_initial_bases.push_back(initial_addr);
  impl_->patch_initial_srf_vals.push_back(0u);
  impl_->patch_srf_max_vals.push_back(0u);
  impl_->extra_addr_bounds.push_back(detail::SlotOffsetBounds{});
  impl_->addr_slot_aligns.push_back(detail::SlotAlignmentConstraint{});
  impl_->edma_slot_max_bytes.push_back(0u);
  impl_->comm_slice_slots.push_back(CommSliceSlotData{});
  return AddrRef(initial_addr, impl_->graph_id, pid, 0);
}

SrfArg Graph::param_srf(uint32_t initial_val) {
  const uint32_t pid = impl_->next_patch_id++;
  impl_->slot_kinds.push_back(PatchSlotKind::Srf);
  impl_->patch_required.push_back(0u);
  impl_->patch_initially_bound.push_back(1u);
  impl_->patch_initial_bases.push_back(0ull);
  impl_->patch_initial_srf_vals.push_back(initial_val);
  impl_->patch_srf_max_vals.push_back(0u);
  impl_->extra_addr_bounds.push_back(detail::SlotOffsetBounds{});
  impl_->addr_slot_aligns.push_back(detail::SlotAlignmentConstraint{});
  impl_->edma_slot_max_bytes.push_back(0u);
  impl_->comm_slice_slots.push_back(CommSliceSlotData{});
  return SrfArg(initial_val, impl_->graph_id, pid);
}

SrfArg Graph::param_srf_f32(float initial_val) {
  uint32_t bits = 0;
  std::memcpy(&bits, &initial_val, sizeof(bits));
  return param_srf(bits);
}

EdmaBytesArg Graph::param_edma_bytes(size_t max_bytes) {
  if (max_bytes == 0u || max_bytes > detail::kEdmaMaxLinearChunk) {
    throw std::invalid_argument(
        "Graph::param_edma_bytes: max_bytes must be in [1, 1 GiB] (got " +
        std::to_string(max_bytes) + ")");
  }
  const uint32_t pid = impl_->next_patch_id++;
  impl_->slot_kinds.push_back(PatchSlotKind::EdmaBytes);
  impl_->patch_required.push_back(0u);
  impl_->patch_initially_bound.push_back(1u);
  impl_->patch_initial_bases.push_back(0ull);
  impl_->patch_initial_srf_vals.push_back(0u);
  impl_->patch_srf_max_vals.push_back(0u);
  impl_->extra_addr_bounds.push_back(detail::SlotOffsetBounds{});
  impl_->addr_slot_aligns.push_back(detail::SlotAlignmentConstraint{});
  impl_->edma_slot_max_bytes.push_back(static_cast<uint32_t>(max_bytes));
  impl_->comm_slice_slots.push_back(CommSliceSlotData{});
  return EdmaBytesArg(max_bytes, impl_->graph_id, pid);
}

CommSliceArg Graph::param_comm_slices(uint32_t world_size,
                                      const size_t* max_send_bytes,
                                      const size_t* max_recv_bytes) {
  if (world_size < 2u || world_size > 8u) {
    throw std::invalid_argument(
        "Graph::param_comm_slices: world_size must be in [2, 8] (got " +
        std::to_string(world_size) + ")");
  }
  if (!max_send_bytes) {
    throw std::invalid_argument(
        "Graph::param_comm_slices: max_send_bytes must be non-null");
  }
  const size_t* eff_recv = max_recv_bytes ? max_recv_bytes : max_send_bytes;
  CommSliceSlotData sd{};
  sd.world_size = world_size;
  sd.unit_bytes = 1u;
  for (uint32_t r = 0u; r < world_size; ++r) {
    sd.max_send_bytes[r] = max_send_bytes[r];
    sd.max_recv_bytes[r] = eff_recv[r];
    sd.cur_send_bytes[r] = max_send_bytes[r];
    sd.cur_recv_bytes[r] = eff_recv[r];
  }
  const uint32_t pid = impl_->next_patch_id++;
  impl_->slot_kinds.push_back(PatchSlotKind::CommSlices);
  impl_->patch_required.push_back(0u);
  impl_->patch_initially_bound.push_back(1u);
  impl_->patch_initial_bases.push_back(0ull);
  impl_->patch_initial_srf_vals.push_back(0u);
  impl_->patch_srf_max_vals.push_back(0u);
  impl_->extra_addr_bounds.push_back(detail::SlotOffsetBounds{});
  impl_->addr_slot_aligns.push_back(detail::SlotAlignmentConstraint{});
  impl_->edma_slot_max_bytes.push_back(0u);
  impl_->comm_slice_slots.push_back(sd);

  CommSliceArg out{};
  out.world_size = world_size;
  out.max_send_bytes = sd.max_send_bytes;
  out.max_recv_bytes = sd.max_recv_bytes;
  out.graph_id = impl_->graph_id;
  out.patch_id = pid;
  return out;
}

void Graph::barrier() {
  if (!impl_->static_pred_ops.empty()) {
    (void)impl_->seal_compute_segment();
  }
  impl_->hazard.barrier();
  impl_->prog_ops.push_back(ProgOpRef{
      ProgOpRef::Kind::Barrier, 0u, 0u, impl_->next_op_index});
}

void Graph::reserve_segment(size_t need_mme, size_t need_tpc, size_t need_edma) {
  impl_->ensure_segment_capacity(need_mme, need_tpc, need_edma, "Graph::reserve_segment");
}

void Graph::require_disjoint(AddrRef a, size_t a_bytes, AddrRef b, size_t b_bytes) {
  if (a_bytes == 0u || b_bytes == 0u) return;
  impl_->validate_addr_ref(a);
  impl_->validate_addr_ref(b);
  const detail::Interval iv_a = detail::Interval::make(a, a_bytes);
  const detail::Interval iv_b = detail::Interval::make(b, b_bytes);
  if (detail::add_disjoint_pair(iv_a, iv_b, impl_->graph_disjoint_pairs)) {
    // Distinct-domain pair requires runtime address resolution at launch(); mark both
    // PatchSlots required and track their offset bounds atomically in set_addr().
    impl_->mark_addr_used(a);
    impl_->mark_addr_used(b);
    impl_->mark_extra_addr_bounds(a, a_bytes);
    impl_->mark_extra_addr_bounds(b, b_bytes);
  }
}

bool Graph::try_require_aligned(std::initializer_list<AddrRef> addrs, size_t align) {
  if (!detail::is_power_of_two_u64(align)) {
    throw std::invalid_argument("Graph::require_aligned: alignment must be a non-zero power of two");
  }
  for (const AddrRef& a : addrs) {
    impl_->validate_addr_ref(a);
    if (!a.is_patched() && a.addr == 0ull) {
      throw std::invalid_argument("Graph::require_aligned: null device address");
    }
  }
  if (align == 1u) return true;

  // Phase 1: atomic dry-run across all addresses (including duplicate PatchSlots).
  std::vector<std::pair<uint32_t, detail::SlotAlignmentConstraint>> staged;
  staged.reserve(addrs.size());
  for (const AddrRef& a : addrs) {
    if (!a.is_patched()) {
      if ((a.addr & (align - 1u)) != 0ull) return false;
      continue;
    }
    const auto req = detail::make_slot_alignment(a.patch_offset, align);
    detail::SlotAlignmentConstraint* cur = nullptr;
    for (auto& kv : staged) {
      if (kv.first == a.patch_id) {
        cur = &kv.second;
        break;
      }
    }
    if (!cur) {
      staged.emplace_back(a.patch_id, impl_->addr_slot_aligns[a.patch_id]);
      cur = &staged.back().second;
    }
    if (!detail::merge_slot_alignment(*cur, req)) {
      return false;
    }
    if (impl_->patch_initially_bound[a.patch_id] &&
        !detail::addr_satisfies_alignment(impl_->patch_initial_bases[a.patch_id], *cur)) {
      return false;
    }
  }

  // Phase 2: commit all merged constraints & mark slots required.
  for (const auto& kv : staged) {
    impl_->addr_slot_aligns[kv.first] = kv.second;
  }
  for (const AddrRef& a : addrs) {
    if (a.is_patched()) {
      impl_->mark_addr_used(a);
      impl_->mark_extra_addr_bounds(a);
    }
  }
  return true;
}

bool Graph::try_require_aligned(AddrRef addr, size_t align) {
  return try_require_aligned({addr}, align);
}

void Graph::require_aligned(AddrRef addr, size_t align) {
  if (!try_require_aligned({addr}, align)) {
    throw std::invalid_argument(
        "Graph::require_aligned: address or PatchSlot cannot satisfy " +
        std::to_string(align) + "-byte alignment contract");
  }
}

void Graph::add_gemm(const GemmParams& params) {
  detail::validate_predicate_ref(params.predicate, "Graph::add_gemm");
  impl_->validate_addr_ref(params.addr_a);
  impl_->validate_addr_ref(params.addr_b);
  impl_->validate_addr_ref(params.addr_c);
  if (params.predicate.active()) {
    impl_->validate_addr_ref(params.predicate.line);
  }

  auto is_ref_128b_aligned = [&](const AddrRef& ref) -> bool {
    if (!ref.is_patched()) return (ref.addr % 128u) == 0ull;
    const auto& c = impl_->addr_slot_aligns[ref.patch_id];
    if (c.align < 128u) return false;
    return detail::slot_alignment_compatible(c, detail::make_slot_alignment(ref.patch_offset, 128u));
  };

  const GemmResolvedLayout lay = resolve_gemm_layout(params);
  // Zero patched preview addresses when generating activations so descriptor base words
  // hold exact non-negative per-core `strip_delta` with zero unsigned wrap (P1-G1).
  GemmParams build_params = params;
  if (build_params.addr_a.is_patched()) build_params.addr_a.addr = 0ull;
  if (build_params.addr_b.is_patched()) build_params.addr_b.addr = 0ull;
  if (build_params.addr_c.is_patched()) build_params.addr_c.addr = 0ull;
  auto& acts = impl_->tmp_mme_acts;
  build_gemm_activations_into(build_params, lay, acts,
                              is_ref_128b_aligned(params.addr_a),
                              is_ref_128b_aligned(params.addr_b));
  if (acts.size() > kMaxGraphMmeOps) {
    throw std::runtime_error("Single GEMM exceeds 8191 MME virtual SOB limit");
  }

  const detail::Interval c_iv = detail::Interval::make(params.addr_c, lay.c_span_bytes);
  std::array<detail::Interval, 4> reads{};
  size_t n_reads = 0u;
  reads[n_reads++] = detail::Interval::make(params.addr_a, lay.a_span_bytes);
  reads[n_reads++] = detail::Interval::make(params.addr_b, lay.b_span_bytes);
  // Hardware AXI RMW (C += A @ B) reads existing C before writing it.
  if (params.accumulate) {
    reads[n_reads++] = c_iv;
  }
  if (params.predicate.active()) {
    reads[n_reads++] =
        detail::Interval::make(params.predicate.line, detail::kPredicateLineBytes);
  }

  if (params.predicate.active()) {
    // Commit alignment constraint only after layout, activation count, and Interval validation.
    require_aligned(params.predicate.line, detail::kPredicateLineMinAlign);
    if (!impl_->mme_ops.empty() || !impl_->tpc_ops.empty() || !impl_->edma_ops.empty() ||
        static_cast<size_t>(impl_->static_mme_seq) + acts.size() > 65535u) {
      (void)impl_->seal_compute_segment();
    }
    const uint16_t start_seq = static_cast<uint16_t>(impl_->static_mme_seq + 1u);
    impl_->static_mme_seq = static_cast<uint16_t>(impl_->static_mme_seq + acts.size());
    impl_->open_static_mme_ops += acts.size();

    impl_->mark_addr_used(params.addr_a);
    impl_->mark_addr_used(params.addr_b);
    impl_->mark_addr_used(params.addr_c);
    impl_->mark_addr_used(params.predicate.line);

    StaticPredOpRec rec{};
    rec.is_mme = true;
    rec.start_seq = start_seq;
    rec.op_index = impl_->next_op_index++;
    rec.predicate = params.predicate;
    rec.reads.assign(reads.data(), reads.data() + n_reads);
    rec.writes.push_back(c_iv);
    rec.gemm_params = params;
    rec.mme_acts = acts;
    impl_->static_pred_ops.push_back(std::move(rec));
    return;
  }

  impl_->ensure_segment_capacity(acts.size(), 0u, 0u, "Graph::add_gemm");

  const detail::OpStamp wait = impl_->hazard.add_op(
      detail::EngineKind::Mme, static_cast<uint16_t>(acts.size()),
      reads.data(), n_reads, &c_iv, 1u);

  impl_->mark_addr_used(params.addr_a);
  impl_->mark_addr_used(params.addr_b);
  impl_->mark_addr_used(params.addr_c);

  const uint32_t mme_start = static_cast<uint32_t>(impl_->mme_ops.size());
  for (size_t i = 0; i < acts.size(); ++i) {
    MmeOpRec rec{};
    rec.pair = acts[i];
    rec.wait = (i == 0) ? wait : detail::OpStamp{};
    rec.addr_a = params.addr_a;
    rec.addr_b = params.addr_b;
    rec.addr_c = params.addr_c;
    rec.a_span_bytes = lay.a_span_bytes;
    rec.b_span_bytes = lay.b_span_bytes;
    rec.c_span_bytes = lay.c_span_bytes;
    rec.accumulate = params.accumulate;
    if (i == 0u) populate_mme_work_fields(rec, params);
    impl_->mme_ops.push_back(rec);
  }
  impl_->prog_ops.push_back(ProgOpRef{
      ProgOpRef::Kind::Mme, mme_start,
      static_cast<uint16_t>(acts.size()), impl_->next_op_index++});
}

namespace {
detail::Interval make_tpc_tensor_interval(const TensorDesc& td, size_t span) {
  if (td.valid_outer_dim.is_patched()) {
    const uint32_t od = td.ndims - 1u;
    const uint64_t os =
        static_cast<uint64_t>(td.strides[od]) * static_cast<uint64_t>(dtype_size(td.dtype));
    return detail::Interval::make_srf_bounded(
        td.addr, span, td.valid_outer_dim.patch_id, td.dims[od], os);
  }
  if (td.valid_outer_dim.value != 0u) {
    const uint32_t od = td.ndims - 1u;
    const uint32_t max_d = td.dims[od];
    if (max_d == 0u || td.valid_outer_dim.value > max_d) {
      throw std::invalid_argument(
          "TensorDesc::valid_outer_dim (" + std::to_string(td.valid_outer_dim.value) +
          ") exceeds outer dimension (" + std::to_string(max_d) + ")");
    }
    const uint64_t os =
        static_cast<uint64_t>(td.strides[od]) * static_cast<uint64_t>(dtype_size(td.dtype));
    const uint64_t outer_ext = static_cast<uint64_t>(max_d - 1u) * os;
    if (outer_ext > static_cast<uint64_t>(span)) {
      throw std::invalid_argument(
          "TensorDesc::valid_outer_dim: outer extent exceeds descriptor byte span");
    }
    const uint64_t inner = static_cast<uint64_t>(span) - outer_ext;
    const uint64_t eff =
        static_cast<uint64_t>(td.valid_outer_dim.value - 1u) * os + inner;
    return detail::Interval::make(td.addr, static_cast<size_t>(eff));
  }
  return detail::Interval::make(td.addr, span);
}
}  // namespace

void Graph::add_tpc(const TpcKernel& kernel,
                    const std::vector<TensorDesc>& tensors,
                    const TpcLaunchParams& params) {
  if (!kernel) throw std::invalid_argument("Invalid TpcKernel");
  if (tensors.size() > 16) throw std::invalid_argument("Gaudi2 TPC supports at most 16 tensors");
  if (params.srfs.size() > 32) throw std::invalid_argument("Gaudi2 TPC supports at most 32 SRFs");
  detail::validate_predicate_ref(params.predicate, "Graph::add_tpc");
  if (!params.core_range.valid()) {
    throw std::invalid_argument("Graph::add_tpc: invalid TPC CoreRange");
  }
  detail::validate_tpc_launch_grid(params);
  const bool needs_static = params.predicate.active() || !params.core_range.is_full();
  if (needs_static) {
    // Validate box count against CoreRange capacity fail-fast before mutating Graph.
    (void)detail::compute_tpc_core_boxes(params, params.core_range);
  }
  const uint64_t k_uid = TpcKernelAccess::device_uid(kernel);
  if (impl_->bound_device_uid != 0u && k_uid != 0u && impl_->bound_device_uid != k_uid) {
    throw std::invalid_argument(
        "Graph::add_tpc(): TpcKernel belongs to a different Device than previously recorded ops");
  }

  for (const auto& t : tensors) {
    impl_->validate_addr_ref(t.addr);
    if (t.valid_outer_dim.is_patched()) {
      impl_->validate_srf_arg(t.valid_outer_dim);
    }
  }
  for (const auto& s : params.srfs) impl_->validate_srf_arg(s);
  if (params.predicate.active()) {
    impl_->validate_addr_ref(params.predicate.line);
  }

  std::array<detail::Interval, 17> reads{};
  std::array<detail::Interval, 16> writes{};
  size_t n_reads = 0u;
  size_t n_writes = 0u;
  for (const auto& t : tensors) {
    const size_t span = detail::validate_tpc_tensor_desc(t);
    const detail::Interval iv = make_tpc_tensor_interval(t, span);
    if (t.access == Access::Read || t.access == Access::ReadWrite) {
      reads[n_reads++] = iv;
    }
    if (t.access == Access::Write || t.access == Access::ReadWrite) {
      writes[n_writes++] = iv;
    }
  }
  if (params.predicate.active()) {
    reads[n_reads++] =
        detail::Interval::make(params.predicate.line, detail::kPredicateLineBytes);
    // Commit alignment constraint only after tensor descriptors and Intervals are validated.
    require_aligned(params.predicate.line, detail::kPredicateLineMinAlign);
  }

  if (needs_static) {
    if (!impl_->mme_ops.empty() || !impl_->tpc_ops.empty() || !impl_->edma_ops.empty() ||
        impl_->static_tpc_seq >= 65535u) {
      (void)impl_->seal_compute_segment();
    }
    const uint16_t start_seq = static_cast<uint16_t>(impl_->static_tpc_seq + 1u);
    impl_->static_tpc_seq = static_cast<uint16_t>(impl_->static_tpc_seq + 1u);
    impl_->open_static_tpc_ops += 1u;

    for (const auto& t : tensors) {
      impl_->mark_addr_used(t.addr);
      if (t.valid_outer_dim.is_patched()) {
        impl_->mark_srf_used(t.valid_outer_dim);
        impl_->record_srf_max_val(t.valid_outer_dim.patch_id, t.dims[t.ndims - 1u]);
      }
    }
    for (const auto& s : params.srfs) impl_->mark_srf_used(s);
    if (params.predicate.active()) impl_->mark_addr_used(params.predicate.line);
    impl_->bind_or_check_device(k_uid,
        "Graph::add_tpc(): TpcKernel belongs to a different Device than previously recorded ops");
    impl_->retain_kernel(TpcKernelAccess::code_alloc(kernel));

    StaticPredOpRec rec{};
    rec.is_mme = false;
    rec.start_seq = start_seq;
    rec.op_index = impl_->next_op_index++;
    rec.predicate = params.predicate;
    rec.reads.assign(reads.data(), reads.data() + n_reads);
    rec.writes.assign(writes.data(), writes.data() + n_writes);
    rec.tpc_kernel_addr = kernel.code_addr();
    rec.tpc_tensors = tensors;
    rec.tpc_params = params;
    rec.tpc_params.small_vlm = params.small_vlm || kernel.small_vlm();
    impl_->static_pred_ops.push_back(std::move(rec));
    return;
  }

  impl_->ensure_segment_capacity(0u, 1u, 0u, "Graph::add_tpc");

  const detail::OpStamp wait = impl_->hazard.add_op(
      detail::EngineKind::Tpc, 1u, reads.data(), n_reads, writes.data(), n_writes);

  for (const auto& t : tensors) {
    impl_->mark_addr_used(t.addr);
    if (t.valid_outer_dim.is_patched()) impl_->mark_srf_used(t.valid_outer_dim);
  }
  for (const auto& s : params.srfs) impl_->mark_srf_used(s);
  impl_->bind_or_check_device(k_uid,
      "Graph::add_tpc(): TpcKernel belongs to a different Device than previously recorded ops");
  impl_->retain_kernel(TpcKernelAccess::code_alloc(kernel));

  const uint32_t tpc_start = static_cast<uint32_t>(impl_->tpc_ops.size());
  TpcOpRec op{};
  op.kernel_addr = kernel.code_addr();
  op.tensors = tensors;
  op.params = params;
  op.params.small_vlm = params.small_vlm || kernel.small_vlm();
  op.wait = wait;
  impl_->tpc_ops.push_back(std::move(op));
  impl_->prog_ops.push_back(ProgOpRef{
      ProgOpRef::Kind::Tpc, tpc_start, 1u, impl_->next_op_index++});
}

void Graph::add_edma_copy(AddrRef dst, AddrRef src, size_t bytes) {
  impl_->validate_addr_ref(dst);
  impl_->validate_addr_ref(src);

  auto ops = build_edma_linear_ops(dst, src, bytes);
  if (ops.size() > kMaxGraphEdmaOps) {
    throw std::runtime_error("Single edma_copy exceeds 1023 EDMA virtual SOB limit");
  }

  const detail::Interval r_iv = detail::Interval::make(src, bytes);
  const detail::Interval w_iv = detail::Interval::make(dst, bytes);
  impl_->ensure_segment_capacity(0u, 0u, ops.size(), "Graph::add_edma_copy");
  const detail::OpStamp wait = impl_->hazard.add_op(
      detail::EngineKind::Edma, static_cast<uint16_t>(ops.size()), &r_iv, 1u, &w_iv, 1u);

  impl_->mark_addr_used(dst);
  impl_->mark_addr_used(src);

  const uint32_t edma_start = static_cast<uint32_t>(impl_->edma_ops.size());
  for (size_t i = 0; i < ops.size(); ++i) {
    ops[i].wait = (i == 0) ? wait : detail::OpStamp{};
    if (i == 0u) {
      ops[i].full_src_span = bytes;
      ops[i].full_dst_span = bytes;
    }
    impl_->edma_ops.push_back(ops[i]);
  }
  impl_->prog_ops.push_back(ProgOpRef{
      ProgOpRef::Kind::Edma, edma_start,
      static_cast<uint16_t>(ops.size()), impl_->next_op_index++});
}

void Graph::add_edma_copy(AddrRef dst, AddrRef src, EdmaBytesArg bytes) {
  if (!bytes.is_patched()) {
    add_edma_copy(dst, src, bytes.max_bytes);
    return;
  }
  impl_->validate_addr_ref(dst);
  impl_->validate_addr_ref(src);
  impl_->validate_edma_bytes_arg(bytes);

  // Validates fixed addresses, 64-bit overflow, and Pitfall #10 non-Host-PMMU for max_bytes.
  auto ops = build_edma_linear_ops(dst, src, bytes.max_bytes);
  if (ops.size() != 1u) {
    throw std::invalid_argument(
        "Graph::add_edma_copy(EdmaBytesArg): dynamic EDMA copy must fit in a single <= 1 GiB WD");
  }
  ops[0].edma_bytes_patch_id = bytes.patch_id;
  ops[0].edma_bytes_max = static_cast<uint32_t>(bytes.max_bytes);

  const detail::Interval r_iv = detail::Interval::make(src, bytes.max_bytes);
  const detail::Interval w_iv = detail::Interval::make(dst, bytes.max_bytes);
  impl_->ensure_segment_capacity(0u, 0u, 1u, "Graph::add_edma_copy");
  const detail::OpStamp wait = impl_->hazard.add_op(
      detail::EngineKind::Edma, 1u, &r_iv, 1u, &w_iv, 1u);

  impl_->mark_addr_used(dst);
  impl_->mark_addr_used(src);
  impl_->patch_required[bytes.patch_id] = 1u;

  const uint32_t edma_start = static_cast<uint32_t>(impl_->edma_ops.size());
  ops[0].wait = wait;
  ops[0].full_src_span = bytes.max_bytes;
  ops[0].full_dst_span = bytes.max_bytes;
  impl_->edma_ops.push_back(ops[0]);
  impl_->prog_ops.push_back(ProgOpRef{
      ProgOpRef::Kind::Edma, edma_start, 1u, impl_->next_op_index++});
}

void Graph::add_edma_copy_2d(const EdmaCopy2DParams& params) {
  impl_->validate_addr_ref(params.dst);
  impl_->validate_addr_ref(params.src);

  size_t src_span = 0, dst_span = 0;
  auto ops = build_edma_2d_ops(params, src_span, dst_span);
  if (ops.size() > kMaxGraphEdmaOps) {
    throw std::runtime_error("Single edma_copy_2d exceeds 1023 EDMA virtual SOB limit");
  }

  const detail::Interval r_iv = detail::Interval::make(params.src, src_span);
  const detail::Interval w_iv = detail::Interval::make(params.dst, dst_span);
  impl_->ensure_segment_capacity(0u, 0u, ops.size(), "Graph::add_edma_copy_2d");
  const detail::OpStamp wait = impl_->hazard.add_op(
      detail::EngineKind::Edma, static_cast<uint16_t>(ops.size()), &r_iv, 1u, &w_iv, 1u);

  impl_->mark_addr_used(params.dst);
  impl_->mark_addr_used(params.src);

  const uint32_t edma_start = static_cast<uint32_t>(impl_->edma_ops.size());
  for (size_t i = 0; i < ops.size(); ++i) {
    ops[i].wait = (i == 0) ? wait : detail::OpStamp{};
    if (i == 0u) {
      ops[i].full_src_span = src_span;
      ops[i].full_dst_span = dst_span;
    }
    impl_->edma_ops.push_back(ops[i]);
  }
  impl_->prog_ops.push_back(ProgOpRef{
      ProgOpRef::Kind::Edma, edma_start,
      static_cast<uint16_t>(ops.size()), impl_->next_op_index++});
}

namespace {

std::shared_ptr<GraphExec::Impl> compile_compute_segment(
    const Device& dev,
    uint64_t graph_id,
    const std::vector<MmeOpRec>& mme_ops,
    const std::vector<TpcOpRec>& tpc_ops,
    const std::vector<EdmaOpRec>& edma_ops,
    const detail::HazardEngine& hazard,
    const std::vector<std::shared_ptr<TpcCodeAlloc>>& kernel_refs,
    const std::vector<PatchSlotKind>& slot_kinds,
    const std::vector<uint8_t>& patch_required,
    const std::vector<uint8_t>& patch_initially_bound,
    const std::vector<uint64_t>& patch_initial_bases) {
  // Finalize the op DAG in HazardEngine (single source of truth for Pitfall #16
  // shared-TPC-SOB edges AND final completion-before-start alias pair filtering).
  detail::FinalizedGraph finalized = hazard.finalize_graph();
  std::vector<TpcOpRec> tpc_ops_final = tpc_ops;
  for (size_t i = 0; i < tpc_ops_final.size(); ++i) {
    tpc_ops_final[i].wait = finalized.tpc_waits[i];
  }
  PackedGraph packed = pack_ops(mme_ops, tpc_ops_final, edma_ops,
                                dev.props().sram_base, dev.props().sram_size);

  constexpr size_t kMme = static_cast<size_t>(detail::PatchBlobKind::Mme);
  constexpr size_t kTpc = static_cast<size_t>(detail::PatchBlobKind::Tpc);
  constexpr size_t kEdma = static_cast<size_t>(detail::PatchBlobKind::Edma);

  std::array<size_t, detail::kNumEngineBlobDomains> imm_raw{};
  std::array<size_t, detail::kNumEngineBlobDomains> imm_sz{};
  size_t total_imm_raw = 0u;
  for (size_t e = 0; e < detail::kNumEngineBlobDomains; ++e) {
    imm_raw[e] = packed.blobs[e].immutable.size();
    imm_sz[e] = imm_raw[e] > 0 ? align_up(std::max<size_t>(imm_raw[e], 256), 256) : 0u;
    total_imm_raw += imm_raw[e];
  }
  const size_t wd_sz = align_up(std::max<size_t>(packed.dynamic_wds.size(), 256), 256);
  const size_t ecb_sz = packed.ecb.size();

  auto ex = std::make_shared<GraphExec::Impl>();
  ex->graph_id = graph_id;
  ex->device_uid = dev.impl().device_uid;
  ex->num_mme_ops = packed.num_mme_ops;
  ex->num_tpc_ops = packed.num_tpc_ops;
  ex->num_edma_ops = packed.num_edma_ops;
  ex->num_virtual_sob_waits = packed.num_virtual_sob_waits;
  ex->immutable_blob_bytes = total_imm_raw;
  ex->work = packed.work;
  ex->patched_work = std::move(packed.patched_work);
  ex->kernel_refs = kernel_refs;
  for (size_t e = 0; e < detail::kNumEngineBlobDomains; ++e) {
    ex->patched_blobs_cpu[e] = std::move(packed.blobs[e].patched);
  }
  ex->addr_patches = std::move(packed.addr_patches);
  ex->srf_patches = std::move(packed.srf_patches);
  ex->edma_bytes_patches = std::move(packed.edma_bytes_patches);
  if (!ex->edma_bytes_patches.empty()) {
    ex->dynamic_wds_cpu = packed.dynamic_wds;
  }
  ex->slot_kinds = slot_kinds;
  ex->addr_slot_bounds = detail::build_slot_offset_bounds(
      ex->slot_kinds.size(), ex->addr_patches);
  ex->patch_required = patch_required;
  ex->patch_bound = patch_initially_bound;
  ex->patch_bases = patch_initial_bases;
  for (size_t pid = 1; pid < ex->addr_slot_bounds.size(); ++pid) {
    if (ex->patch_bound[pid] && ex->addr_slot_bounds[pid].has_targets) {
      detail::validate_addr_slot_bounds(ex->patch_bases[pid], ex->addr_slot_bounds[pid]);
    }
  }
  {
    const size_t host_snap =
        aligned_ring_snap_bytes(ex->patched_blobs_cpu[kMme].size()) +
        aligned_ring_snap_bytes(ex->patched_blobs_cpu[kTpc].size());
    if (host_snap > kStreamRingBytes) {
      throw std::runtime_error("Payload exceeds 16 MiB Stream host_shared ring buffer");
    }
    const size_t hbm_snap =
        aligned_ring_snap_bytes(ex->patched_blobs_cpu[kEdma].size()) +
        aligned_ring_snap_bytes(ex->dynamic_wds_cpu.size());
    if (hbm_snap > kStreamHbmRingBytes) {
      throw std::runtime_error("Payload exceeds 4 MiB Stream hbm_shared ring buffer");
    }
  }
  ex->alias_pairs = std::move(finalized.alias_pairs);
  ex->addr_dirty = !ex->alias_pairs.empty();

  ex->dynamic_wd_buf = dev.impl().alloc_hbm_shared(wd_sz, 256);
  ex->ecb_buf = dev.impl().alloc_hbm_shared(ecb_sz, 256);

  // Per-engine immutable placement:
  //   - Unpatched engine groups (any of MME/TPC/EDMA) -> consolidated HBM buffer
  //   - Patched MME or TPC group -> consolidated host_shared (shares upper 32b with host ring)
  //   - Patched EDMA group       -> hbm_shared (shares upper 32b with hbm ring)
  enum class ImmPlacement : uint8_t { None = 0, Hbm = 1, HostShared = 2, EdmaHbmShared = 3 };
  std::array<ImmPlacement, detail::kNumEngineBlobDomains> imm_place{};
  std::array<size_t, detail::kNumEngineBlobDomains> imm_off{};
  size_t hbm_imm_total = 0u;
  size_t host_imm_total = 0u;
  size_t edma_shared_sz = 0u;

  for (size_t e = 0; e < detail::kNumEngineBlobDomains; ++e) {
    if (imm_sz[e] == 0u) continue;
    const bool group_patched = !ex->patched_blobs_cpu[e].empty();
    if (e == kEdma && group_patched) {
      imm_place[e] = ImmPlacement::EdmaHbmShared;
      imm_off[e] = 0u;
      edma_shared_sz = imm_sz[e];
    } else if ((e == kMme || e == kTpc) && group_patched) {
      imm_place[e] = ImmPlacement::HostShared;
      imm_off[e] = host_imm_total;
      host_imm_total += imm_sz[e];
    } else {
      imm_place[e] = ImmPlacement::Hbm;
      imm_off[e] = hbm_imm_total;
      hbm_imm_total += imm_sz[e];
    }
  }

  if (host_imm_total > 0u) {
    ex->host_immutable_buf = dev.impl().alloc_host_shared(host_imm_total, 256);
    std::memset(ex->host_immutable_buf.host_ptr, 0, host_imm_total);
    auto* host_u8 = static_cast<uint8_t*>(ex->host_immutable_buf.host_ptr);
    for (size_t e = 0; e < detail::kNumEngineBlobDomains; ++e) {
      if (imm_place[e] == ImmPlacement::HostShared) {
        std::memcpy(host_u8 + imm_off[e], packed.blobs[e].immutable.data(), imm_raw[e]);
      }
    }
    detail::flush_host_dma_if_remote_numa(
        ex->host_immutable_buf.host_ptr, host_imm_total, dev.props().numa_node);
    std::atomic_thread_fence(std::memory_order_release);
  }
  if (hbm_imm_total > 0u) {
    ex->hbm_immutable_buf = dev.impl().alloc_hbm_within_4g(hbm_imm_total, 256u);
  }
  if (edma_shared_sz > 0u) {
    ex->edma_hbm_shared_imm_buf = dev.impl().alloc_hbm_shared(edma_shared_sz, 256);
  }

  const size_t stage_sz = hbm_imm_total + edma_shared_sz + wd_sz + ecb_sz;
  auto stage = dev.impl().alloc_host_pinned_internal(stage_sz, /*track_external=*/false);
  std::memset(stage.host_ptr, 0, stage_sz);
  auto* stage_u8 = static_cast<uint8_t*>(stage.host_ptr);
  for (size_t e = 0; e < detail::kNumEngineBlobDomains; ++e) {
    if (imm_place[e] == ImmPlacement::Hbm) {
      std::memcpy(stage_u8 + imm_off[e], packed.blobs[e].immutable.data(), imm_raw[e]);
    }
  }
  const size_t edma_shared_stage_off = hbm_imm_total;
  if (edma_shared_sz > 0u) {
    std::memcpy(stage_u8 + edma_shared_stage_off,
                packed.blobs[kEdma].immutable.data(), imm_raw[kEdma]);
  }
  const size_t wd_off = edma_shared_stage_off + edma_shared_sz;
  std::memcpy(stage_u8 + wd_off, packed.dynamic_wds.data(), packed.dynamic_wds.size());
  const size_t ecb_off = wd_off + wd_sz;
  std::memcpy(stage_u8 + ecb_off, packed.ecb.data(), packed.ecb.size());

  {
    std::lock_guard<std::mutex> lk(dev.impl().dma_mu);
    dev.impl().run_sys_dma_staged_locked(
        dev, /*is_tx=*/true, stage,
        [&](Stream& tx) {
          if (hbm_imm_total > 0u) {
            tx.copy_h2d(ex->hbm_immutable_buf.dev_addr, stage.dev_addr, hbm_imm_total);
          }
          if (edma_shared_sz > 0u) {
            tx.copy_h2d(ex->edma_hbm_shared_imm_buf.dev_addr,
                        stage.dev_addr + edma_shared_stage_off, edma_shared_sz);
          }
          tx.copy_h2d(ex->dynamic_wd_buf.dev_addr, stage.dev_addr + wd_off, wd_sz);
          tx.copy_h2d(ex->ecb_buf.dev_addr, stage.dev_addr + ecb_off, ecb_sz);
        },
        [&]() noexcept {
          auto& di = dev.impl();
          if (ex->hbm_immutable_buf) di.retire_buffer_unchecked(ex->hbm_immutable_buf);
          if (ex->edma_hbm_shared_imm_buf) di.retire_buffer_unchecked(ex->edma_hbm_shared_imm_buf);
          if (ex->dynamic_wd_buf) di.retire_buffer_unchecked(ex->dynamic_wd_buf);
          if (ex->ecb_buf) di.retire_buffer_unchecked(ex->ecb_buf);
        });
  }

  const uint32_t ecb_base_256 = ex->ecb_buf.core_addr >> 8;
  for (size_t e = 0; e < detail::kNumEngineBlobDomains; ++e) {
    if (imm_place[e] == ImmPlacement::Hbm) {
      ex->dispatch.imm_dev_addr[e] = ex->hbm_immutable_buf.dev_addr + imm_off[e];
      ex->dispatch.imm_bytes[e] = imm_sz[e];
    } else if (imm_place[e] == ImmPlacement::HostShared) {
      ex->dispatch.imm_dev_addr[e] = ex->host_immutable_buf.dev_addr + imm_off[e];
      ex->dispatch.imm_bytes[e] = imm_sz[e];
    } else if (imm_place[e] == ImmPlacement::EdmaHbmShared) {
      ex->dispatch.imm_dev_addr[e] = ex->edma_hbm_shared_imm_buf.dev_addr;
      ex->dispatch.imm_bytes[e] = imm_sz[e];
    } else {
      ex->dispatch.imm_dev_addr[e] = 0ull;
      ex->dispatch.imm_bytes[e] = 0u;
    }
    ex->dispatch.pat_dev_addr[e] = 0ull;
    ex->dispatch.pat_bytes[e] = 0u;
  }
  ex->dispatch.dynamic_wd_dev_addr = ex->dynamic_wd_buf.dev_addr;
  ex->dispatch.dynamic_wd_bytes = wd_sz;
  ex->dispatch.barrier_target_all = dev.props().barrier_target_all;

  ex->dispatch.has_mme = packed.has_mme;
  if (packed.has_mme) {
    ex->dispatch.mme_dyn_ecb_core_addr_256 = ecb_base_256 + packed.mme_dyn_ecb_off_256;
    ex->dispatch.mme_stat_ecb_offset_chunks = packed.mme_stat_ecb_offset_chunks;
    ex->dispatch.mme_stat_ecb_eng_offset_chunks = packed.mme_stat_ecb_eng_offset_chunks;
    ex->dispatch.mme_single_static_chunk = packed.mme_single_static_chunk;
    ex->dispatch.mme_single_dynamic_chunk = packed.mme_single_dynamic_chunk;
  }
  ex->dispatch.has_tpc = packed.has_tpc;
  if (packed.has_tpc) {
    ex->dispatch.tpc_dyn_ecb_core_addr_256 = ecb_base_256 + packed.tpc_dyn_ecb_off_256;
    ex->dispatch.tpc_stat_ecb_offset_chunks = packed.tpc_stat_ecb_offset_chunks;
    ex->dispatch.tpc_single_static_chunk = packed.tpc_single_static_chunk;
    ex->dispatch.tpc_single_dynamic_chunk = packed.tpc_single_dynamic_chunk;
  }
  ex->dispatch.has_edma = packed.has_edma;
  if (packed.has_edma) {
    ex->dispatch.edma_dyn_ecb_core_addr_256 = ecb_base_256 + packed.edma_dyn_ecb_off_256;
    ex->dispatch.edma_stat_ecb_offset_chunks = packed.edma_stat_ecb_offset_chunks;
    ex->dispatch.edma_single_static_chunk = packed.edma_single_static_chunk;
    ex->dispatch.edma_single_dynamic_chunk = packed.edma_single_dynamic_chunk;
  }
  return ex;
}

void merge_slot_bounds(std::vector<detail::SlotOffsetBounds>& dst,
                       const std::vector<detail::SlotOffsetBounds>& src) {
  detail::merge_slot_offset_bounds(dst, src);
}

uint64_t tpc_dense_logical_bytes(const TensorDesc& td) noexcept {
  const uint32_t nd = std::clamp<uint32_t>(td.ndims, 1u, 5u);
  uint64_t elems = 1ull;
  for (uint32_t d = 0u; d < nd; ++d) {
    const uint64_t dim = td.dims[d];
    if (dim == 0ull) return 0ull;
    if (elems > std::numeric_limits<uint64_t>::max() / dim) return 0ull;
    elems *= dim;
  }
  const uint64_t esz = dtype_size(td.dtype);
  if (esz == 0ull || elems > std::numeric_limits<uint64_t>::max() / esz) return 0ull;
  return elems * esz;
}

bool tpc_is_contiguous_dense(const TensorDesc& td) noexcept {
  if (td.valid_outer_dim.is_patched() || td.valid_outer_dim.value != 0u) return false;
  const uint32_t nd = std::clamp<uint32_t>(td.ndims, 1u, 5u);
  if (td.strides[0] != 1u) return false;
  uint64_t expected_stride = td.dims[0];
  for (uint32_t d = 1u; d < nd; ++d) {
    if (td.dims[d] == 0u) return false;
    if (td.dims[d] > 1u && static_cast<uint64_t>(td.strides[d]) != expected_stride) {
      return false;
    }
    if (expected_stride > std::numeric_limits<uint64_t>::max() / td.dims[d]) return false;
    expected_stride *= td.dims[d];
  }
  return true;
}

detail::SramPromoteOperand make_tpc_promote_operand(const TensorDesc& td,
                                                    bool is_predicated) {
  const size_t span = detail::validate_tpc_tensor_desc(td);
  const uint64_t logical = tpc_dense_logical_bytes(td);
  uint64_t traffic = 0ull;
  if (!is_predicated) {
    if (td.hbm_bytes_mode == HbmBytesMode::DenseDescriptor) {
      traffic = logical;
      if (td.access == Access::ReadWrite) {
        traffic = (traffic <= std::numeric_limits<uint64_t>::max() / 2ull)
                      ? (traffic * 2ull)
                      : std::numeric_limits<uint64_t>::max();
      }
    } else if (td.hbm_bytes_mode == HbmBytesMode::ExactHint) {
      traffic = td.accessed_bytes_hint;
    }
  }
  const bool is_read = (td.access == Access::Read || td.access == Access::ReadWrite);
  const bool is_write = (td.access == Access::Write || td.access == Access::ReadWrite);
  const bool is_dense_init =
      (!is_predicated) && (td.access == Access::Write) &&
      (td.hbm_bytes_mode == HbmBytesMode::DenseDescriptor) &&
      tpc_is_contiguous_dense(td) && (logical == span);
  return detail::SramPromoteOperand{
      td.addr.addr,
      static_cast<uint64_t>(span),
      traffic,
      is_read,
      is_write,
      is_dense_init,
      td.addr.is_patched(),
      /*is_predicate_line=*/false};
}

void add_patched_forbidden_range(const AddrRef& ref,
                                 size_t span_bytes,
                                 const std::vector<uint8_t>& patch_initially_bound,
                                 const std::vector<uint64_t>& patch_initial_bases,
                                 std::vector<detail::SramForbiddenRange>& forbidden) {
  if (!ref.is_patched() || span_bytes == 0u) return;
  if (ref.patch_id >= patch_initially_bound.size() || !patch_initially_bound[ref.patch_id]) return;
  try {
    const uint64_t lo = detail::apply_signed_offset(patch_initial_bases[ref.patch_id], ref.patch_offset);
    if (lo <= std::numeric_limits<uint64_t>::max() - static_cast<uint64_t>(span_bytes)) {
      forbidden.push_back(detail::SramForbiddenRange{lo, lo + static_cast<uint64_t>(span_bytes)});
    }
  } catch (...) {
  }
}

void replay_compute_segment_hazard(RecordedSegment& seg) {
  detail::HazardEngine hz;
  for (const auto& p : seg.prog_ops) {
    switch (p.kind) {
      case ProgOpRef::Kind::Barrier:
        hz.barrier();
        break;
      case ProgOpRef::Kind::Mme: {
        const auto& rec = seg.mme_ops[p.start_idx];
        const detail::Interval c_iv = detail::Interval::make(rec.addr_c, rec.c_span_bytes);
        std::array<detail::Interval, 3> reads{};
        size_t n_reads = 0u;
        reads[n_reads++] = detail::Interval::make(rec.addr_a, rec.a_span_bytes);
        reads[n_reads++] = detail::Interval::make(rec.addr_b, rec.b_span_bytes);
        if (rec.accumulate) {
          reads[n_reads++] = c_iv;
        }
        const detail::OpStamp w = hz.add_op(
            detail::EngineKind::Mme, p.count, reads.data(), n_reads, &c_iv, 1u);
        for (uint16_t k = 0u; k < p.count; ++k) {
          seg.mme_ops[p.start_idx + k].wait = (k == 0u) ? w : detail::OpStamp{};
        }
        break;
      }
      case ProgOpRef::Kind::Tpc: {
        auto& rec = seg.tpc_ops[p.start_idx];
        std::array<detail::Interval, 16> reads{};
        std::array<detail::Interval, 16> writes{};
        size_t n_reads = 0u, n_writes = 0u;
        for (const auto& td : rec.tensors) {
          const size_t span = detail::validate_tpc_tensor_desc(td);
          const detail::Interval iv = make_tpc_tensor_interval(td, span);
          if (td.access == Access::Read || td.access == Access::ReadWrite) {
            reads[n_reads++] = iv;
          }
          if (td.access == Access::Write || td.access == Access::ReadWrite) {
            writes[n_writes++] = iv;
          }
        }
        rec.wait = hz.add_op(
            detail::EngineKind::Tpc, 1u, reads.data(), n_reads, writes.data(), n_writes);
        break;
      }
      case ProgOpRef::Kind::Edma: {
        const auto& rec0 = seg.edma_ops[p.start_idx];
        const detail::Interval r_iv = detail::Interval::make(rec0.plan.src, rec0.full_src_span);
        const detail::Interval w_iv = detail::Interval::make(rec0.plan.dst, rec0.full_dst_span);
        const detail::OpStamp w = hz.add_op(
            detail::EngineKind::Edma, p.count, &r_iv, 1u, &w_iv, 1u);
        for (uint16_t k = 0u; k < p.count; ++k) {
          seg.edma_ops[p.start_idx + k].wait = (k == 0u) ? w : detail::OpStamp{};
        }
        break;
      }
    }
  }
  seg.hazard = std::move(hz);
}

detail::SramPromotionPlan apply_sram_promotion(
    std::vector<RecordedSegment>& segs,
    const std::vector<detail::EphemeralCandidate>& candidates,
    uint64_t sram_base,
    uint64_t sram_size,
    const std::vector<detail::UnorderedAliasPair>& graph_disjoint_pairs,
    const std::vector<uint8_t>& patch_initially_bound,
    const std::vector<uint64_t>& patch_initial_bases) {
  std::vector<detail::SramForbiddenRange> forbidden;
  for (const auto& pair : graph_disjoint_pairs) {
    if (pair.a.domain == 0u && !pair.a.empty()) {
      forbidden.push_back(detail::SramForbiddenRange{pair.a.u_lo, pair.a.u_lo + pair.a.len});
    }
    if (pair.b.domain == 0u && !pair.b.empty()) {
      forbidden.push_back(detail::SramForbiddenRange{pair.b.u_lo, pair.b.u_lo + pair.b.len});
    }
  }

  std::vector<detail::SramPromoteOp> promote_ops;
  for (const auto& seg : segs) {
    if (seg.kind == RecordedSegment::Kind::Compute) {
      for (const auto& p : seg.prog_ops) {
        if (p.kind == ProgOpRef::Kind::Barrier) continue;
        detail::SramPromoteOp sop{};
        sop.op_index = p.op_index;
        sop.is_comm = false;
        sop.is_predicated = false;
        if (p.kind == ProgOpRef::Kind::Mme) {
          const auto& rec = seg.mme_ops[p.start_idx];
          add_patched_forbidden_range(rec.addr_a, rec.a_span_bytes, patch_initially_bound,
                                      patch_initial_bases, forbidden);
          add_patched_forbidden_range(rec.addr_b, rec.b_span_bytes, patch_initially_bound,
                                      patch_initial_bases, forbidden);
          add_patched_forbidden_range(rec.addr_c, rec.c_span_bytes, patch_initially_bound,
                                      patch_initial_bases, forbidden);
          sop.operands.push_back(detail::SramPromoteOperand{
              rec.addr_a.addr, static_cast<uint64_t>(rec.a_span_bytes),
              rec.hbm_valid ? rec.a_bytes : 0ull,
              /*is_read=*/true, /*is_write=*/false, /*is_dense_init=*/false,
              rec.addr_a.is_patched(), /*is_predicate_line=*/false});
          sop.operands.push_back(detail::SramPromoteOperand{
              rec.addr_b.addr, static_cast<uint64_t>(rec.b_span_bytes),
              rec.hbm_valid ? rec.b_bytes : 0ull,
              /*is_read=*/true, /*is_write=*/false, /*is_dense_init=*/false,
              rec.addr_b.is_patched(), /*is_predicate_line=*/false});
          sop.operands.push_back(detail::SramPromoteOperand{
              rec.addr_c.addr, static_cast<uint64_t>(rec.c_span_bytes),
              rec.hbm_valid ? rec.c_bytes : 0ull,
              /*is_read=*/rec.accumulate, /*is_write=*/true,
              /*is_dense_init=*/(!rec.accumulate && rec.hbm_valid &&
                                 rec.c_bytes == static_cast<uint64_t>(rec.c_span_bytes)),
              rec.addr_c.is_patched(), /*is_predicate_line=*/false});
        } else if (p.kind == ProgOpRef::Kind::Tpc) {
          const auto& rec = seg.tpc_ops[p.start_idx];
          sop.operands.reserve(rec.tensors.size());
          for (const auto& td : rec.tensors) {
            auto opr = make_tpc_promote_operand(td, /*is_predicated=*/false);
            if (td.addr.is_patched()) {
              add_patched_forbidden_range(td.addr, static_cast<size_t>(opr.span_bytes),
                                          patch_initially_bound, patch_initial_bases, forbidden);
            }
            sop.operands.push_back(opr);
          }
        } else if (p.kind == ProgOpRef::Kind::Edma) {
          for (uint16_t k = 0u; k < p.count; ++k) {
            const auto& rk = seg.edma_ops[p.start_idx + k];
            const bool dyn_bytes = (rk.edma_bytes_patch_id != 0u);
            const size_t s_span = dyn_bytes ? static_cast<size_t>(rk.edma_bytes_max)
                                            : detail::edma_op_src_span(rk.plan);
            const size_t d_span = dyn_bytes ? static_cast<size_t>(rk.edma_bytes_max)
                                            : detail::edma_op_dst_span(rk.plan);
            const uint64_t xfer = dyn_bytes ? 0ull
                                            : (static_cast<uint64_t>(rk.plan.row_bytes) *
                                               static_cast<uint64_t>(rk.plan.rows));
            const bool dst_dense =
                !dyn_bytes && (!rk.plan.is_2d || rk.plan.rows <= 1u ||
                               rk.plan.dst_stride == rk.plan.row_bytes);
            add_patched_forbidden_range(rk.plan.src, s_span, patch_initially_bound,
                                        patch_initial_bases, forbidden);
            add_patched_forbidden_range(rk.plan.dst, d_span, patch_initially_bound,
                                        patch_initial_bases, forbidden);
            sop.operands.push_back(detail::SramPromoteOperand{
                rk.plan.src.addr, static_cast<uint64_t>(s_span), xfer,
                /*is_read=*/true, /*is_write=*/false, /*is_dense_init=*/false,
                rk.plan.src.is_patched(), /*is_predicate_line=*/false});
            sop.operands.push_back(detail::SramPromoteOperand{
                rk.plan.dst.addr, static_cast<uint64_t>(d_span), xfer,
                /*is_read=*/false, /*is_write=*/true, /*is_dense_init=*/dst_dense,
                rk.plan.dst.is_patched(), /*is_predicate_line=*/false});
          }
        }
        promote_ops.push_back(std::move(sop));
      }
    } else if (seg.kind == RecordedSegment::Kind::StaticPredCompute) {
      for (const auto& rec : seg.static_pred_ops) {
        detail::SramPromoteOp sop{};
        sop.op_index = rec.op_index;
        sop.is_comm = false;
        sop.is_predicated = rec.predicate.active();
        if (rec.predicate.active()) {
          add_patched_forbidden_range(rec.predicate.line, detail::kPredicateLineBytes,
                                      patch_initially_bound, patch_initial_bases, forbidden);
          sop.operands.push_back(detail::SramPromoteOperand{
              rec.predicate.line.addr, detail::kPredicateLineBytes, 0ull,
              /*is_read=*/true, /*is_write=*/false, /*is_dense_init=*/false,
              rec.predicate.line.is_patched(), /*is_predicate_line=*/true});
        }
        if (rec.is_mme) {
          const GemmResolvedLayout lay = resolve_gemm_layout(rec.gemm_params);
          uint64_t ab = 0ull, bb = 0ull, cb = 0ull;
          const bool hbm_ok = detail::compute_gemm_operand_bytes(rec.gemm_params, ab, bb, cb);
          add_patched_forbidden_range(rec.gemm_params.addr_a, lay.a_span_bytes,
                                      patch_initially_bound, patch_initial_bases, forbidden);
          add_patched_forbidden_range(rec.gemm_params.addr_b, lay.b_span_bytes,
                                      patch_initially_bound, patch_initial_bases, forbidden);
          add_patched_forbidden_range(rec.gemm_params.addr_c, lay.c_span_bytes,
                                      patch_initially_bound, patch_initial_bases, forbidden);
          sop.operands.push_back(detail::SramPromoteOperand{
              rec.gemm_params.addr_a.addr, static_cast<uint64_t>(lay.a_span_bytes),
              (!sop.is_predicated && hbm_ok) ? ab : 0ull,
              /*is_read=*/true, /*is_write=*/false, /*is_dense_init=*/false,
              rec.gemm_params.addr_a.is_patched(), /*is_predicate_line=*/false});
          sop.operands.push_back(detail::SramPromoteOperand{
              rec.gemm_params.addr_b.addr, static_cast<uint64_t>(lay.b_span_bytes),
              (!sop.is_predicated && hbm_ok) ? bb : 0ull,
              /*is_read=*/true, /*is_write=*/false, /*is_dense_init=*/false,
              rec.gemm_params.addr_b.is_patched(), /*is_predicate_line=*/false});
          sop.operands.push_back(detail::SramPromoteOperand{
              rec.gemm_params.addr_c.addr, static_cast<uint64_t>(lay.c_span_bytes),
              (!sop.is_predicated && hbm_ok) ? cb : 0ull,
              /*is_read=*/rec.gemm_params.accumulate, /*is_write=*/true,
              /*is_dense_init=*/(!sop.is_predicated && !rec.gemm_params.accumulate &&
                                 hbm_ok && cb == static_cast<uint64_t>(lay.c_span_bytes)),
              rec.gemm_params.addr_c.is_patched(), /*is_predicate_line=*/false});
        } else {
          for (const auto& td : rec.tpc_tensors) {
            auto opr = make_tpc_promote_operand(td, sop.is_predicated);
            if (td.addr.is_patched()) {
              add_patched_forbidden_range(td.addr, static_cast<size_t>(opr.span_bytes),
                                          patch_initially_bound, patch_initial_bases, forbidden);
            }
            sop.operands.push_back(opr);
          }
        }
        promote_ops.push_back(std::move(sop));
      }
    } else if (seg.kind == RecordedSegment::Kind::CommLaunch) {
      detail::SramPromoteOp sop{};
      sop.op_index = seg.comm_op_index;
      sop.is_comm = true;
      sop.is_predicated = false;
      if (seg.comm_step.send_bytes > 0u) {
        add_patched_forbidden_range(seg.comm_step.send, seg.comm_step.send_bytes,
                                    patch_initially_bound, patch_initial_bases, forbidden);
        sop.operands.push_back(detail::SramPromoteOperand{
            seg.comm_step.send.addr, static_cast<uint64_t>(seg.comm_step.send_bytes), 0ull,
            /*is_read=*/true, /*is_write=*/false, /*is_dense_init=*/false,
            seg.comm_step.send.is_patched(), /*is_predicate_line=*/false});
      }
      if (seg.comm_step.recv_bytes > 0u) {
        add_patched_forbidden_range(seg.comm_step.recv, seg.comm_step.recv_bytes,
                                    patch_initially_bound, patch_initial_bases, forbidden);
        const bool dense_recv =
            !is_variable_comm_op(seg.comm_step.kind) &&
            (seg.comm_step.comm_slice_patch_id == 0u);
        sop.operands.push_back(detail::SramPromoteOperand{
            seg.comm_step.recv.addr, static_cast<uint64_t>(seg.comm_step.recv_bytes), 0ull,
            /*is_read=*/false, /*is_write=*/true, /*is_dense_init=*/dense_recv,
            seg.comm_step.recv.is_patched(), /*is_predicate_line=*/false});
      }
      promote_ops.push_back(std::move(sop));
    }
  }

  detail::SramPromotionPlan plan = detail::plan_sram_promotions(
      promote_ops, candidates, sram_base, sram_size, forbidden);
  if (plan.promoted.empty()) {
    return plan;
  }

  auto find_decision = [&](uint64_t op_index, uint64_t addr) -> const detail::SramPromotionDecision* {
    for (const auto& d : plan.promoted) {
      if (op_index >= d.op_begin && op_index < d.op_end &&
          addr >= d.hbm_lo && addr < d.hbm_hi) {
        return &d;
      }
    }
    return nullptr;
  };

  auto rewrite_addr_ref = [&](uint64_t op_index, AddrRef& ref, uint64_t& delta_out) -> bool {
    if (ref.is_patched() || ref.addr == 0ull) return false;
    const auto* d = find_decision(op_index, ref.addr);
    if (!d) return false;
    delta_out = d->sram_addr - d->sub_base;  // exact modulo 2^64
    ref.addr = d->sram_addr + (ref.addr - d->sub_base);
    return true;
  };

  for (auto& seg : segs) {
    if (seg.kind == RecordedSegment::Kind::Compute) {
      bool seg_modified = false;
      for (const auto& p : seg.prog_ops) {
        if (p.kind == ProgOpRef::Kind::Mme) {
          uint64_t da = 0ull, db = 0ull, dc = 0ull;
          const auto& head = seg.mme_ops[p.start_idx];
          AddrRef ra = head.addr_a, rb = head.addr_b, rc = head.addr_c;
          const bool mod_a = rewrite_addr_ref(p.op_index, ra, da);
          const bool mod_b = rewrite_addr_ref(p.op_index, rb, db);
          const bool mod_c = rewrite_addr_ref(p.op_index, rc, dc);
          if (mod_a || mod_b || mod_c) {
            seg_modified = true;
            for (uint16_t k = 0u; k < p.count; ++k) {
              auto& rec = seg.mme_ops[p.start_idx + k];
              if (mod_a) {
                rec.addr_a = ra;
                add_desc_u64_inplace(rec.pair.mme[0], 4u, da);
                add_desc_u64_inplace(rec.pair.mme[1], 4u, da);
              }
              if (mod_b) {
                rec.addr_b = rb;
                add_desc_u64_inplace(rec.pair.mme[0], 6u, db);
                add_desc_u64_inplace(rec.pair.mme[1], 6u, db);
              }
              if (mod_c) {
                rec.addr_c = rc;
                add_desc_u64_inplace(rec.pair.mme[0], 2u, dc);
                add_desc_u64_inplace(rec.pair.mme[1], 2u, dc);
              }
            }
          }
        } else if (p.kind == ProgOpRef::Kind::Tpc) {
          auto& rec = seg.tpc_ops[p.start_idx];
          for (auto& td : rec.tensors) {
            uint64_t delta = 0ull;
            if (rewrite_addr_ref(p.op_index, td.addr, delta)) {
              seg_modified = true;
            }
          }
        } else if (p.kind == ProgOpRef::Kind::Edma) {
          for (uint16_t k = 0u; k < p.count; ++k) {
            auto& rk = seg.edma_ops[p.start_idx + k];
            uint64_t delta = 0ull;
            if (rewrite_addr_ref(p.op_index, rk.plan.src, delta)) seg_modified = true;
            if (rewrite_addr_ref(p.op_index, rk.plan.dst, delta)) seg_modified = true;
          }
        }
      }
      if (seg_modified) {
        replay_compute_segment_hazard(seg);
      }
    } else if (seg.kind == RecordedSegment::Kind::StaticPredCompute) {
      for (auto& rec : seg.static_pred_ops) {
        if (rec.is_mme) {
          uint64_t da = 0ull, db = 0ull, dc = 0ull;
          const bool mod_a = rewrite_addr_ref(rec.op_index, rec.gemm_params.addr_a, da);
          const bool mod_b = rewrite_addr_ref(rec.op_index, rec.gemm_params.addr_b, db);
          const bool mod_c = rewrite_addr_ref(rec.op_index, rec.gemm_params.addr_c, dc);
          if (mod_a || mod_b || mod_c) {
            for (auto& pair : rec.mme_acts) {
              if (mod_a) {
                add_desc_u64_inplace(pair.mme[0], 4u, da);
                add_desc_u64_inplace(pair.mme[1], 4u, da);
              }
              if (mod_b) {
                add_desc_u64_inplace(pair.mme[0], 6u, db);
                add_desc_u64_inplace(pair.mme[1], 6u, db);
              }
              if (mod_c) {
                add_desc_u64_inplace(pair.mme[0], 2u, dc);
                add_desc_u64_inplace(pair.mme[1], 2u, dc);
              }
            }
            const GemmResolvedLayout lay = resolve_gemm_layout(rec.gemm_params);
            const detail::Interval c_iv =
                detail::Interval::make(rec.gemm_params.addr_c, lay.c_span_bytes);
            rec.reads.clear();
            rec.reads.push_back(detail::Interval::make(rec.gemm_params.addr_a, lay.a_span_bytes));
            rec.reads.push_back(detail::Interval::make(rec.gemm_params.addr_b, lay.b_span_bytes));
            if (rec.gemm_params.accumulate) rec.reads.push_back(c_iv);
            if (rec.predicate.active()) {
              rec.reads.push_back(
                  detail::Interval::make(rec.predicate.line, detail::kPredicateLineBytes));
            }
            rec.writes.clear();
            rec.writes.push_back(c_iv);
          }
        } else {
          bool mod = false;
          for (auto& td : rec.tpc_tensors) {
            uint64_t delta = 0ull;
            if (rewrite_addr_ref(rec.op_index, td.addr, delta)) mod = true;
          }
          if (mod) {
            rec.reads.clear();
            rec.writes.clear();
            for (const auto& td : rec.tpc_tensors) {
              const size_t span = detail::validate_tpc_tensor_desc(td);
              const detail::Interval iv = make_tpc_tensor_interval(td, span);
              if (td.access == Access::Read || td.access == Access::ReadWrite) {
                rec.reads.push_back(iv);
              }
              if (td.access == Access::Write || td.access == Access::ReadWrite) {
                rec.writes.push_back(iv);
              }
            }
            if (rec.predicate.active()) {
              rec.reads.push_back(
                  detail::Interval::make(rec.predicate.line, detail::kPredicateLineBytes));
            }
          }
        }
      }
    }
  }

  return plan;
}

struct GraphFusionApplyResult {
  size_t fused_clusters = 0;
  size_t ops_eliminated = 0;
};

std::vector<graph_pass::GraphOpFootprint> build_graph_op_footprints(
    const std::vector<RecordedSegment>& segs) {
  std::vector<graph_pass::GraphOpFootprint> out;
  auto push_span = [](std::vector<graph_pass::GraphOpFootprint::Span>& dst,
                      const AddrRef& ref, size_t span_bytes, bool dense_write = false) {
    if (span_bytes == 0u) return;
    if (ref.is_patched()) {
      dst.push_back(graph_pass::GraphOpFootprint::Span{0ull, 0ull, true, false});
      return;
    }
    const uint64_t lo = ref.addr;
    const uint64_t hi = (lo <= std::numeric_limits<uint64_t>::max() - span_bytes)
                            ? (lo + span_bytes)
                            : std::numeric_limits<uint64_t>::max();
    dst.push_back(graph_pass::GraphOpFootprint::Span{lo, hi, false, dense_write});
  };

  for (const auto& seg : segs) {
    if (seg.kind == RecordedSegment::Kind::Compute) {
      for (const auto& p : seg.prog_ops) {
        graph_pass::GraphOpFootprint fp{};
        fp.op_index = p.op_index;
        if (p.kind == ProgOpRef::Kind::Barrier) {
          fp.is_barrier = true;
        } else if (p.kind == ProgOpRef::Kind::Mme) {
          const auto& rec = seg.mme_ops[p.start_idx];
          push_span(fp.reads, rec.addr_a, rec.a_span_bytes);
          push_span(fp.reads, rec.addr_b, rec.b_span_bytes);
          if (rec.accumulate) push_span(fp.reads, rec.addr_c, rec.c_span_bytes);
          const bool dense_c = !rec.accumulate && rec.hbm_valid &&
                               rec.c_bytes == static_cast<uint64_t>(rec.c_span_bytes);
          push_span(fp.writes, rec.addr_c, rec.c_span_bytes, dense_c);
        } else if (p.kind == ProgOpRef::Kind::Tpc) {
          const auto& rec = seg.tpc_ops[p.start_idx];
          for (const auto& td : rec.tensors) {
            const size_t sp = detail::validate_tpc_tensor_desc(td);
            if (td.access == Access::Read || td.access == Access::ReadWrite) {
              push_span(fp.reads, td.addr, sp);
            }
            if (td.access == Access::Write || td.access == Access::ReadWrite) {
              const auto opr = make_tpc_promote_operand(td, /*is_predicated=*/false);
              push_span(fp.writes, td.addr, sp, opr.is_dense_init);
            }
          }
        } else if (p.kind == ProgOpRef::Kind::Edma) {
          for (uint16_t k = 0u; k < p.count; ++k) {
            const auto& rk = seg.edma_ops[p.start_idx + k];
            const bool dyn = (rk.edma_bytes_patch_id != 0u);
            const size_t s_sp = dyn ? static_cast<size_t>(rk.edma_bytes_max)
                                    : detail::edma_op_src_span(rk.plan);
            const size_t d_sp = dyn ? static_cast<size_t>(rk.edma_bytes_max)
                                    : detail::edma_op_dst_span(rk.plan);
            const bool dense_dst =
                !dyn && (!rk.plan.is_2d || rk.plan.rows <= 1u ||
                         rk.plan.dst_stride == rk.plan.row_bytes);
            push_span(fp.reads, rk.plan.src, s_sp);
            push_span(fp.writes, rk.plan.dst, d_sp, dense_dst);
          }
        }
        out.push_back(std::move(fp));
      }
    } else if (seg.kind == RecordedSegment::Kind::StaticPredCompute) {
      for (const auto& rec : seg.static_pred_ops) {
        graph_pass::GraphOpFootprint fp{};
        fp.op_index = rec.op_index;
        fp.is_predicated = rec.predicate.active();
        if (rec.predicate.active()) {
          push_span(fp.reads, rec.predicate.line, detail::kPredicateLineBytes);
        }
        if (rec.is_mme) {
          const GemmResolvedLayout lay = resolve_gemm_layout(rec.gemm_params);
          push_span(fp.reads, rec.gemm_params.addr_a, lay.a_span_bytes);
          push_span(fp.reads, rec.gemm_params.addr_b, lay.b_span_bytes);
          if (rec.gemm_params.accumulate) {
            push_span(fp.reads, rec.gemm_params.addr_c, lay.c_span_bytes);
          }
          push_span(fp.writes, rec.gemm_params.addr_c, lay.c_span_bytes, /*dense_write=*/false);
        } else {
          for (const auto& td : rec.tpc_tensors) {
            const size_t sp = detail::validate_tpc_tensor_desc(td);
            if (td.access == Access::Read || td.access == Access::ReadWrite) {
              push_span(fp.reads, td.addr, sp);
            }
            if (td.access == Access::Write || td.access == Access::ReadWrite) {
              push_span(fp.writes, td.addr, sp, /*dense_write=*/false);
            }
          }
        }
        out.push_back(std::move(fp));
      }
    } else if (seg.kind == RecordedSegment::Kind::CommLaunch) {
      graph_pass::GraphOpFootprint fp{};
      fp.op_index = seg.comm_op_index;
      fp.is_comm = true;
      if (seg.comm_step.send_bytes > 0u) {
        push_span(fp.reads, seg.comm_step.send, seg.comm_step.send_bytes);
      }
      if (seg.comm_step.recv_bytes > 0u) {
        const bool dense_recv = !is_variable_comm_op(seg.comm_step.kind) &&
                                (seg.comm_step.comm_slice_patch_id == 0u);
        push_span(fp.writes, seg.comm_step.recv, seg.comm_step.recv_bytes, dense_recv);
      }
      out.push_back(std::move(fp));
    }
  }
  return out;
}

GraphFusionApplyResult apply_graph_tpc_fusion(
    const Device& dev,
    graph_pass::GraphTpcFusionPassFn pass_fn,
    std::vector<RecordedSegment>& segs,
    const std::vector<detail::EphemeralCandidate>& candidates,
    std::vector<std::shared_ptr<TpcCodeAlloc>>& extra_kernel_refs) {
  GraphFusionApplyResult total{};
  if (!pass_fn) return total;

  bool any_meta = false;
  for (const auto& seg : segs) {
    if (seg.kind != RecordedSegment::Kind::Compute) continue;
    size_t meta_cnt = 0u;
    for (const auto& rec : seg.tpc_ops) {
      if (rec.params.fusion_meta) {
        if (++meta_cnt >= 2u) {
          any_meta = true;
          break;
        }
      }
    }
    if (any_meta) break;
  }
  if (!any_meta) return total;

  std::vector<graph_pass::GraphEphemeralWindow> eph_wins;
  eph_wins.reserve(candidates.size());
  for (const auto& c : candidates) {
    eph_wins.push_back(graph_pass::GraphEphemeralWindow{c.hbm_addr, c.bytes, c.op_begin, c.op_end});
  }

  for (auto& seg : segs) {
    if (seg.kind != RecordedSegment::Kind::Compute || seg.tpc_ops.size() < 2u) continue;
    std::vector<graph_pass::GraphTpcFusionOp> seg_ops;
    seg_ops.reserve(seg.tpc_ops.size());
    size_t meta_cnt = 0u;
    for (const auto& p : seg.prog_ops) {
      if (p.kind != ProgOpRef::Kind::Tpc) continue;
      const auto& rec = seg.tpc_ops[p.start_idx];
      if (rec.params.fusion_meta) ++meta_cnt;
      graph_pass::GraphTpcFusionOp gop{};
      gop.tpc_index = p.start_idx;
      gop.op_index = p.op_index;
      gop.fusion_meta = rec.params.fusion_meta;
      gop.tensors = rec.tensors;
      gop.srfs = rec.params.srfs;
      gop.has_predicate = rec.params.predicate.active();
      gop.full_cores = (rec.params.core_range.lo == 0u &&
                        rec.params.core_range.hi == detail::kStaticNumTpcCores);
      gop.small_vlm = rec.params.small_vlm;
      gop.invalidate_caches = rec.params.invalidate_caches;
      seg_ops.push_back(std::move(gop));
    }
    if (meta_cnt < 2u) continue;

    // Build fresh whole-graph footprints reflecting any fusions applied in earlier segments.
    const auto all_ops = build_graph_op_footprints(segs);
    auto replacements = pass_fn(dev, seg_ops, all_ops, eph_wins);
    if (replacements.empty()) continue;

    // Validate replacement integrity fail-closed before mutating segment.
    std::vector<uint8_t> member_used(seg.tpc_ops.size(), 0u);
    std::unordered_map<uint64_t, size_t> anchor_to_rep;
    bool valid = true;
    for (size_t ri = 0u; ri < replacements.size() && valid; ++ri) {
      const auto& rep = replacements[ri];
      if (rep.member_tpc_indices.size() < 2u || !rep.kernel || !(*rep.kernel) ||
          rep.tensors.empty() || rep.tensors.size() > 16u ||
          rep.launch_params.srfs.size() > 32u ||
          rep.launch_params.predicate.active() ||
          !rep.launch_params.core_range.is_full() ||
          !TpcKernelAccess::code_alloc(*rep.kernel)) {
        valid = false;
        break;
      }
      if (TpcKernelAccess::device_uid(*rep.kernel) != dev.impl().device_uid) {
        valid = false;
        break;
      }
      bool anchor_in_members = false;
      for (size_t tidx : rep.member_tpc_indices) {
        if (tidx >= seg.tpc_ops.size() || member_used[tidx]) {
          valid = false;
          break;
        }
        member_used[tidx] = 1u;
      }
      for (const auto& p : seg.prog_ops) {
        if (p.kind == ProgOpRef::Kind::Tpc && p.op_index == rep.anchor_op_index) {
          for (size_t tidx : rep.member_tpc_indices) {
            if (tidx == p.start_idx) anchor_in_members = true;
          }
          break;
        }
      }
      if (!anchor_in_members || anchor_to_rep.count(rep.anchor_op_index)) {
        valid = false;
        break;
      }
      anchor_to_rep[rep.anchor_op_index] = ri;
    }
    if (!valid) continue;

    std::vector<TpcOpRec> new_tpc_ops;
    new_tpc_ops.reserve(seg.tpc_ops.size());
    std::vector<ProgOpRef> new_prog_ops;
    new_prog_ops.reserve(seg.prog_ops.size());

    for (const auto& p : seg.prog_ops) {
      if (p.kind != ProgOpRef::Kind::Tpc) {
        new_prog_ops.push_back(p);
        continue;
      }
      if (!member_used[p.start_idx]) {
        ProgOpRef np = p;
        np.start_idx = static_cast<uint32_t>(new_tpc_ops.size());
        new_tpc_ops.push_back(std::move(seg.tpc_ops[p.start_idx]));
        new_prog_ops.push_back(np);
        continue;
      }
      auto it = anchor_to_rep.find(p.op_index);
      if (it == anchor_to_rep.end()) {
        continue;  // Non-anchor fused member dropped.
      }
      auto& rep = replacements[it->second];
      auto code_alloc = TpcKernelAccess::code_alloc(*rep.kernel);
      if (!code_alloc) continue;
      bool already_retained = false;
      for (const auto& existing : extra_kernel_refs) {
        if (existing.get() == code_alloc.get()) {
          already_retained = true;
          break;
        }
      }
      if (!already_retained) {
        extra_kernel_refs.push_back(code_alloc);
      }

      TpcOpRec fused{};
      fused.kernel_addr = code_alloc->dev_addr;
      fused.tensors = std::move(rep.tensors);
      fused.params = std::move(rep.launch_params);
      fused.params.fusion_meta.reset();
      fused.params.small_vlm = rep.kernel->small_vlm();

      ProgOpRef np{};
      np.kind = ProgOpRef::Kind::Tpc;
      np.start_idx = static_cast<uint32_t>(new_tpc_ops.size());
      np.count = 1u;
      np.op_index = rep.anchor_op_index;
      new_tpc_ops.push_back(std::move(fused));
      new_prog_ops.push_back(np);

      total.fused_clusters += 1u;
      total.ops_eliminated += (rep.member_tpc_indices.size() - 1u);
    }

    seg.tpc_ops = std::move(new_tpc_ops);
    seg.prog_ops = std::move(new_prog_ops);
    replay_compute_segment_hazard(seg);
  }
  return total;
}

}  // namespace

namespace graph_pass {
void register_graph_tpc_fusion_pass(GraphTpcFusionPassFn fn) noexcept {
  g_tpc_fusion_pass.store(fn, std::memory_order_release);
}
}  // namespace graph_pass

GraphExec Graph::compile(const Device& dev) const {
  if (empty()) {
    throw std::invalid_argument("Cannot compile an empty Graph");
  }
  detail::DeviceLease graph_lease(
      dev.impl().lifetime, detail::DeviceResourceKind::GraphExec, "Graph::compile");
  if (impl_->bound_device_uid != 0u && impl_->bound_device_uid != dev.impl().device_uid) {
    throw std::invalid_argument(
        "Graph::compile(): Graph contains resources (TpcKernel/Comm) bound to a different Device");
  }

  impl_->verify_fork_join_closed();

  // Validate initially-bound extra_addr_bounds & addr_slot_aligns fail-fast BEFORE allocating
  // or uploading any segment HBM or initializing lazy SyncPool slots (S6).
  for (size_t pid = 1u; pid < impl_->slot_kinds.size(); ++pid) {
    if (!impl_->patch_initially_bound[pid]) continue;
    if (pid < impl_->extra_addr_bounds.size() && impl_->extra_addr_bounds[pid].has_targets) {
      detail::validate_addr_slot_bounds(impl_->patch_initial_bases[pid],
                                        impl_->extra_addr_bounds[pid]);
    }
    if (pid < impl_->addr_slot_aligns.size()) {
      detail::validate_addr_slot_alignment(impl_->patch_initial_bases[pid],
                                           impl_->addr_slot_aligns[pid]);
    }
  }

  const bool has_trailing_compute =
      !impl_->mme_ops.empty() || !impl_->tpc_ops.empty() || !impl_->edma_ops.empty();
  const bool has_trailing_static_pred = !impl_->static_pred_ops.empty();

  // Optional Pass 1 (VLIW TPC Fusion) + Pass 2 (Ephemeral HBM -> 48 MiB SRAM Promotion).
  // Strictly const-safe via local working segments; zero overhead when neither pass activates.
  const graph_pass::GraphTpcFusionPassFn fusion_fn =
      g_tpc_fusion_pass.load(std::memory_order_acquire);
  const char* disable_fusion_env = std::getenv("GAUDIRT_DISABLE_GRAPH_FUSION");
  const bool fusion_enabled =
      (fusion_fn != nullptr) && !(disable_fusion_env && disable_fusion_env[0] == '1');
  const bool may_fuse = fusion_enabled && [&]() {
    auto has_two = [](const std::vector<TpcOpRec>& ops) {
      size_t n = 0u;
      for (const auto& r : ops) {
        if (r.params.fusion_meta && ++n >= 2u) return true;
      }
      return false;
    };
    if (has_trailing_compute && has_two(impl_->tpc_ops)) return true;
    for (const auto& s : impl_->sealed_segments) {
      if (s.kind == RecordedSegment::Kind::Compute && has_two(s.tpc_ops)) return true;
    }
    return false;
  }();
  const bool may_promote = !impl_->ephemeral_candidates.empty() && dev.props().sram_size > 0u;

  std::vector<RecordedSegment> working_segs;
  std::vector<std::shared_ptr<TpcCodeAlloc>> extra_kernel_refs;
  GraphFusionApplyResult fusion_res{};
  detail::SramPromotionPlan promo_plan{};
  bool use_working_segs = false;
  if (may_fuse || may_promote) {
    working_segs = impl_->sealed_segments;
    if (has_trailing_compute) {
      RecordedSegment seg{};
      seg.kind = RecordedSegment::Kind::Compute;
      seg.mme_ops = impl_->mme_ops;
      seg.tpc_ops = impl_->tpc_ops;
      seg.edma_ops = impl_->edma_ops;
      seg.prog_ops = impl_->prog_ops;
      seg.hazard = impl_->hazard;
      working_segs.push_back(std::move(seg));
    } else if (has_trailing_static_pred) {
      RecordedSegment seg{};
      seg.kind = RecordedSegment::Kind::StaticPredCompute;
      seg.static_pred_ops = impl_->static_pred_ops;
      working_segs.push_back(std::move(seg));
    }
    if (may_fuse) {
      fusion_res = apply_graph_tpc_fusion(
          dev, fusion_fn, working_segs, impl_->ephemeral_candidates, extra_kernel_refs);
    }
    if (may_promote) {
      promo_plan = apply_sram_promotion(
          working_segs, impl_->ephemeral_candidates,
          dev.props().sram_base, dev.props().sram_size,
          impl_->graph_disjoint_pairs,
          impl_->patch_initially_bound, impl_->patch_initial_bases);
    }
    if (fusion_res.fused_clusters > 0u || !promo_plan.promoted.empty()) {
      use_working_segs = true;
    } else {
      working_segs.clear();
      extra_kernel_refs.clear();
    }
  }

  std::vector<std::shared_ptr<TpcCodeAlloc>> merged_kernel_refs;
  const std::vector<std::shared_ptr<TpcCodeAlloc>>& eff_kernel_refs = [&]()
      -> const std::vector<std::shared_ptr<TpcCodeAlloc>>& {
    if (extra_kernel_refs.empty()) return impl_->kernel_refs;
    merged_kernel_refs.reserve(impl_->kernel_refs.size() + extra_kernel_refs.size());
    merged_kernel_refs.insert(merged_kernel_refs.end(),
                              impl_->kernel_refs.begin(), impl_->kernel_refs.end());
    for (const auto& extra : extra_kernel_refs) {
      bool dup = false;
      for (const auto& existing : merged_kernel_refs) {
        if (existing.get() == extra.get()) {
          dup = true;
          break;
        }
      }
      if (!dup) merged_kernel_refs.push_back(extra);
    }
    return merged_kernel_refs;
  }();

  const std::vector<RecordedSegment>& segs_ref =
      use_working_segs ? working_segs : impl_->sealed_segments;
  const bool eff_trailing_compute = use_working_segs ? false : has_trailing_compute;
  const bool eff_trailing_static_pred = use_working_segs ? false : has_trailing_static_pred;

  auto finalize_single_compute = [&](const std::vector<MmeOpRec>& mme,
                                     const std::vector<TpcOpRec>& tpc,
                                     const std::vector<EdmaOpRec>& edma,
                                     const detail::HazardEngine& hz) -> GraphExec {
    auto ex = compile_compute_segment(
        dev, impl_->graph_id, mme, tpc, edma, hz, eff_kernel_refs,
        impl_->slot_kinds, impl_->patch_required, impl_->patch_initially_bound,
        impl_->patch_initial_bases);
    ex->promoted_ephemeral_count = promo_plan.promoted.size();
    ex->promoted_hbm_bytes_saved = static_cast<size_t>(promo_plan.total_hbm_bytes_saved);
    ex->promoted_peak_sram_bytes = static_cast<size_t>(promo_plan.peak_sram_bytes);
    if (!promo_plan.promoted.empty() && promo_plan.peak_sram_bytes > 0ull) {
      ex->promoted_sram_base = dev.props().sram_base;
      ex->promoted_sram_end = dev.props().sram_base + promo_plan.peak_sram_bytes;
    }
    ex->fused_tpc_clusters = fusion_res.fused_clusters;
    ex->fused_tpc_ops_eliminated = fusion_res.ops_eliminated;
    merge_slot_bounds(ex->addr_slot_bounds, impl_->extra_addr_bounds);
    ex->addr_slot_aligns = impl_->addr_slot_aligns;
    ex->edma_slot_max_bytes = impl_->edma_slot_max_bytes;
    ex->comm_slice_slots = impl_->comm_slice_slots;
    ex->linked_comm_self_copies = impl_->linked_comm_self_copies;
    ex->patch_srf_vals = impl_->patch_initial_srf_vals;
    ex->patch_srf_max_vals = impl_->patch_srf_max_vals;
    for (size_t pid = 1; pid < ex->patch_srf_max_vals.size(); ++pid) {
      if (ex->patch_srf_max_vals[pid] != 0u &&
          ex->patch_srf_vals[pid] > ex->patch_srf_max_vals[pid]) {
        throw std::invalid_argument(
            "Graph::compile: initial valid_outer_dim SRF (" +
            std::to_string(ex->patch_srf_vals[pid]) + ") exceeds outer dimension (" +
            std::to_string(ex->patch_srf_max_vals[pid]) + ")");
      }
    }
    for (size_t pid = 1; pid < ex->addr_slot_aligns.size(); ++pid) {
      if (ex->patch_bound[pid]) {
        if (ex->addr_slot_bounds[pid].has_targets) {
          detail::validate_addr_slot_bounds(ex->patch_bases[pid], ex->addr_slot_bounds[pid]);
        }
        detail::validate_addr_slot_alignment(ex->patch_bases[pid], ex->addr_slot_aligns[pid]);
      }
    }
    detail::merge_dedup_alias_pairs(ex->alias_pairs, impl_->graph_disjoint_pairs);
    ex->addr_dirty = !ex->alias_pairs.empty();
    return GraphExec(std::move(ex), graph_lease.release());
  };

  // Fast path: pure-compute single-segment GraphExec (zero extra indirection/overhead).
  if (!use_working_segs && impl_->sealed_segments.empty() && !has_trailing_static_pred) {
    return finalize_single_compute(impl_->mme_ops, impl_->tpc_ops, impl_->edma_ops, impl_->hazard);
  }
  if (use_working_segs && working_segs.size() == 1u &&
      working_segs[0].kind == RecordedSegment::Kind::Compute) {
    return finalize_single_compute(working_segs[0].mme_ops, working_segs[0].tpc_ops,
                                   working_segs[0].edma_ops, working_segs[0].hazard);
  }

  size_t num_compute_segs = 0u;
  size_t num_static_pred_segs = 0u;
  size_t num_comm_steps = 0u;
  size_t num_wait_steps = 0u;
  for (const auto& seg : segs_ref) {
    if (seg.kind == RecordedSegment::Kind::Compute) {
      ++num_compute_segs;
    } else if (seg.kind == RecordedSegment::Kind::StaticPredCompute) {
      ++num_static_pred_segs;
    } else if (seg.kind == RecordedSegment::Kind::CommLaunch) {
      ++num_comm_steps;
    } else {
      ++num_wait_steps;
    }
  }
  if (eff_trailing_compute) {
    ++num_compute_segs;
  }
  if (eff_trailing_static_pred) {
    ++num_static_pred_segs;
  }

  // Also preserve the single-segment pure-compute fast path if the caller recorded an
  // unused Event during capture without ever forking onto a Comm stream (or after promotion).
  if (num_comm_steps == 0u && num_wait_steps == 0u && num_static_pred_segs == 0u &&
      num_compute_segs == 1u && !eff_trailing_compute) {
    const auto& seg = segs_ref[0];
    return finalize_single_compute(seg.mme_ops, seg.tpc_ops, seg.edma_ops, seg.hazard);
  }

  // Composite Compute + StaticPredCompute + Comm GraphExec: validate exact deadlock-freedom
  // concurrency windows (unbounded total sequential multi-layer depth; only concurrent
  // unjoined Fork-Join windows are bounded by hardware sync-slot & CG capacity).
  const size_t total_steps = segs_ref.size() +
                             (eff_trailing_compute ? 1u : 0u) +
                             (eff_trailing_static_pred ? 1u : 0u);
  struct ForkJoinBudgetTracker {
    struct OpenComm {
      size_t step_idx = 0;
      const void* comm_id = nullptr;
      size_t fork_compute_segs = 0;
    };
    const std::vector<RecordedSegment>& segs;
    std::vector<OpenComm> open_comms;

    void on_comm_launch(size_t step_idx, const void* comm_id) {
      open_comms.push_back(OpenComm{step_idx, comm_id, 0u});
      size_t same_comm_open = 0u;
      for (const auto& oc : open_comms) {
        if (oc.comm_id == comm_id) ++same_comm_open;
      }
      if (same_comm_open > kMaxConcurrentUnjoinedComms) {
        throw std::invalid_argument(
            "Graph::compile(): composite graph has " + std::to_string(same_comm_open) +
            " concurrent unjoined collective steps on one Comm (max " +
            std::to_string(kMaxConcurrentUnjoinedComms) +
            "); join earlier forked collectives before forking more");
      }
    }

    size_t remaining_compute_headroom() const noexcept {
      if (open_comms.empty()) return std::numeric_limits<size_t>::max();
      size_t min_rem = kMaxConcurrentForkComputeSegs;
      for (const auto& oc : open_comms) {
        const size_t rem = (oc.fork_compute_segs < kMaxConcurrentForkComputeSegs)
                               ? (kMaxConcurrentForkComputeSegs - oc.fork_compute_segs)
                               : 0u;
        min_rem = std::min(min_rem, rem);
      }
      return min_rem;
    }

    void on_compute_epochs(size_t epochs) {
      for (auto& oc : open_comms) {
        if (epochs > kMaxConcurrentForkComputeSegs ||
            oc.fork_compute_segs > kMaxConcurrentForkComputeSegs - epochs) {
          throw std::invalid_argument(
              "Graph::compile(): Fork-Join window exceeds " +
              std::to_string(kMaxConcurrentForkComputeSegs) +
              " concurrent Compute epochs before joining Comm");
        }
        oc.fork_compute_segs += epochs;
      }
    }

    void close_reachable(size_t root_idx) {
      std::vector<size_t> stack{root_idx};
      while (!stack.empty()) {
        const size_t cur = stack.back();
        stack.pop_back();
        auto it = std::find_if(open_comms.begin(), open_comms.end(),
                               [&](const OpenComm& oc) { return oc.step_idx == cur; });
        if (it == open_comms.end()) continue;
        const void* cid = it->comm_id;
        open_comms.erase(it);
        // Joining a Comm step transitively joins all earlier open steps on the same Comm (FIFO)
        // and any explicit predecessor Comm steps in its wait_steps.
        if (cid != nullptr) {
          for (const auto& oc : open_comms) {
            if (oc.comm_id == cid && oc.step_idx < cur) {
              stack.push_back(oc.step_idx);
            }
          }
        }
        for (int32_t w : segs[cur].comm_step.wait_steps) {
          if (w >= 0 && static_cast<size_t>(w) < segs.size() &&
              segs[static_cast<size_t>(w)].kind == RecordedSegment::Kind::CommLaunch) {
            stack.push_back(static_cast<size_t>(w));
          }
        }
      }
    }
  };
  // Pre-plan all sealed StaticPredCompute segments on the host so the Fork-Join epoch budget
  // check uses EXACT epoch counts BEFORE allocating or uploading any earlier segment (P1-G6).
  std::vector<StaticPredHostPlan> sealed_sp_plans(segs_ref.size());
  {
    ForkJoinBudgetTracker pre_fj{segs_ref, {}};
    for (size_t i = 0u; i < segs_ref.size(); ++i) {
      const auto& seg = segs_ref[i];
      if (seg.kind == RecordedSegment::Kind::Compute) {
        pre_fj.on_compute_epochs(1u);
      } else if (seg.kind == RecordedSegment::Kind::StaticPredCompute) {
        sealed_sp_plans[i] = build_static_pred_host_plan(seg.static_pred_ops);
        pre_fj.on_compute_epochs(sealed_sp_plans[i].dag.epochs.size());
      } else if (seg.kind == RecordedSegment::Kind::CommLaunch) {
        pre_fj.on_comm_launch(i, seg.comm_step.comm_identity);
      } else if (seg.wait_comm_step >= 0 &&
                 static_cast<size_t>(seg.wait_comm_step) < segs_ref.size()) {
        pre_fj.close_reachable(static_cast<size_t>(seg.wait_comm_step));
      }
    }
  }

  // Run cross-stream Fork-Join concurrent interval data-race analysis BEFORE allocating
  // device buffers so compile-time fixed/same-slot races fail fast with zero device work.
  auto collect_sp_intervals = [](const std::vector<StaticPredOpRec>& ops,
                                 std::vector<detail::Interval>& reads,
                                 std::vector<detail::Interval>& writes) {
    for (const auto& op : ops) {
      reads.insert(reads.end(), op.reads.begin(), op.reads.end());
      writes.insert(writes.end(), op.writes.begin(), op.writes.end());
    }
  };
  std::vector<detail::ForkJoinStepDesc> fj_steps;
  fj_steps.reserve(total_steps);
  for (const auto& seg : segs_ref) {
    detail::ForkJoinStepDesc d{};
    if (seg.kind == RecordedSegment::Kind::Compute) {
      d.kind = detail::ForkJoinStepDesc::Kind::Compute;
      d.reads = seg.hazard.segment_reads();
      d.writes = seg.hazard.segment_writes();
    } else if (seg.kind == RecordedSegment::Kind::StaticPredCompute) {
      d.kind = detail::ForkJoinStepDesc::Kind::Compute;
      collect_sp_intervals(seg.static_pred_ops, d.reads, d.writes);
    } else if (seg.kind == RecordedSegment::Kind::CommLaunch) {
      d.kind = detail::ForkJoinStepDesc::Kind::CommLaunch;
      d.comm_identity = seg.comm_step.comm_identity;
      d.wait_steps = seg.comm_step.wait_steps;
      if (seg.comm_step.send_bytes > 0u) {
        d.reads.push_back(detail::Interval::make(seg.comm_step.send, seg.comm_step.send_bytes));
      }
      if (seg.comm_step.recv_bytes > 0u) {
        d.writes.push_back(detail::Interval::make(seg.comm_step.recv, seg.comm_step.recv_bytes));
      }
    } else {
      d.kind = detail::ForkJoinStepDesc::Kind::ComputeWaitComm;
      d.wait_comm_step = seg.wait_comm_step;
    }
    fj_steps.push_back(std::move(d));
  }
  if (eff_trailing_compute || eff_trailing_static_pred) {
    detail::ForkJoinStepDesc d{};
    d.kind = detail::ForkJoinStepDesc::Kind::Compute;
    if (eff_trailing_compute) {
      d.reads = impl_->hazard.segment_reads();
      d.writes = impl_->hazard.segment_writes();
    } else {
      collect_sp_intervals(impl_->static_pred_ops, d.reads, d.writes);
    }
    fj_steps.push_back(std::move(d));
  }
  auto concurrent_pairs = detail::analyze_fork_join_races(fj_steps);

  auto top = std::make_shared<GraphExec::Impl>();
  top->graph_id = impl_->graph_id;
  top->device_uid = dev.impl().device_uid;
  top->promoted_ephemeral_count = promo_plan.promoted.size();
  top->promoted_hbm_bytes_saved = static_cast<size_t>(promo_plan.total_hbm_bytes_saved);
  top->promoted_peak_sram_bytes = static_cast<size_t>(promo_plan.peak_sram_bytes);
  if (!promo_plan.promoted.empty() && promo_plan.peak_sram_bytes > 0ull) {
    top->promoted_sram_base = dev.props().sram_base;
    top->promoted_sram_end = dev.props().sram_base + promo_plan.peak_sram_bytes;
  }
  top->fused_tpc_clusters = fusion_res.fused_clusters;
  top->fused_tpc_ops_eliminated = fusion_res.ops_eliminated;
  top->kernel_refs = eff_kernel_refs;
  top->slot_kinds = impl_->slot_kinds;
  top->patch_required = impl_->patch_required;
  top->patch_bound = impl_->patch_initially_bound;
  top->patch_bases = impl_->patch_initial_bases;
  top->patch_srf_vals = impl_->patch_initial_srf_vals;
  top->patch_srf_max_vals = impl_->patch_srf_max_vals;
  for (size_t pid = 1; pid < top->patch_srf_max_vals.size(); ++pid) {
    if (top->patch_srf_max_vals[pid] != 0u &&
        top->patch_srf_vals[pid] > top->patch_srf_max_vals[pid]) {
      throw std::invalid_argument(
          "Graph::compile: initial valid_outer_dim SRF (" +
          std::to_string(top->patch_srf_vals[pid]) + ") exceeds outer dimension (" +
          std::to_string(top->patch_srf_max_vals[pid]) + ")");
    }
  }
  top->addr_slot_bounds = impl_->extra_addr_bounds;
  top->addr_slot_aligns = impl_->addr_slot_aligns;
  top->edma_slot_max_bytes = impl_->edma_slot_max_bytes;
  top->comm_slice_slots = impl_->comm_slice_slots;
  top->linked_comm_self_copies = impl_->linked_comm_self_copies;
  top->alias_pairs = std::move(concurrent_pairs);
  top->alias_pairs.insert(top->alias_pairs.end(),
                          impl_->graph_disjoint_pairs.begin(),
                          impl_->graph_disjoint_pairs.end());

  auto append_compute = [&](const std::vector<MmeOpRec>& mme,
                            const std::vector<TpcOpRec>& tpc,
                            const std::vector<EdmaOpRec>& edma,
                            const detail::HazardEngine& hz) {
    auto sub = compile_compute_segment(
        dev, impl_->graph_id, mme, tpc, edma, hz, eff_kernel_refs,
        impl_->slot_kinds, impl_->patch_required, impl_->patch_initially_bound,
        impl_->patch_initial_bases);
    top->num_mme_ops += sub->num_mme_ops;
    top->num_tpc_ops += sub->num_tpc_ops;
    top->num_edma_ops += sub->num_edma_ops;
    top->num_virtual_sob_waits += sub->num_virtual_sob_waits;
    top->immutable_blob_bytes += sub->immutable_blob_bytes;
    top->work += sub->work;
    size_t pb = sub->dynamic_wds_cpu.size();
    for (const auto& b : sub->patched_blobs_cpu) pb += b.size();
    top->total_patched_blob_bytes += pb;
    if (pb > 0u) top->composite_has_patches = true;
    merge_slot_bounds(top->addr_slot_bounds, sub->addr_slot_bounds);
    top->alias_pairs.insert(top->alias_pairs.end(),
                            sub->alias_pairs.begin(), sub->alias_pairs.end());
    sub->alias_pairs.clear();
    sub->addr_dirty = false;
    GraphStep st{};
    st.kind = GraphStep::Kind::Compute;
    st.label = "compute";
    st.compute_seg = std::move(sub);
    top->steps.push_back(std::move(st));
  };

  ForkJoinBudgetTracker exact_fj{segs_ref, {}};
  auto append_static_pred = [&](const std::vector<StaticPredOpRec>& ops, size_t max_epochs,
                                const StaticPredHostPlan* preplanned = nullptr) {
    auto sp = std::make_shared<StaticPredSegment>(
        pack_static_pred_ops(dev, ops, impl_->slot_kinds.size(), /*upload_to_device=*/true,
                             max_epochs, &impl_->patch_initially_bound,
                             &impl_->patch_initial_bases, preplanned));
    const size_t n_epochs = sp->sub_segs.size();
    top->num_mme_ops += sp->num_mme_ops;
    top->num_tpc_ops += sp->num_tpc_ops;
    top->immutable_blob_bytes += sp->immutable_blob_bytes;
    top->total_patched_blob_bytes += sp->patched_blob_bytes;
    if (sp->patched_blob_bytes > 0u) top->composite_has_patches = true;
    top->work += sp->work;
    for (const auto& sub : sp->sub_segs) {
      merge_slot_bounds(top->addr_slot_bounds, sub.addr_slot_bounds);
    }
    top->alias_pairs.insert(top->alias_pairs.end(),
                            sp->alias_pairs.begin(), sp->alias_pairs.end());
    sp->alias_pairs.clear();
    GraphStep st{};
    st.kind = GraphStep::Kind::StaticPredCompute;
    st.label = "static_pred";
    st.static_pred_seg = std::move(sp);
    top->steps.push_back(std::move(st));
    return n_epochs;
  };

  for (size_t i = 0u; i < segs_ref.size(); ++i) {
    const auto& seg = segs_ref[i];
    if (seg.kind == RecordedSegment::Kind::Compute) {
      exact_fj.on_compute_epochs(1u);
      append_compute(seg.mme_ops, seg.tpc_ops, seg.edma_ops, seg.hazard);
    } else if (seg.kind == RecordedSegment::Kind::StaticPredCompute) {
      const size_t n_epochs = append_static_pred(
          seg.static_pred_ops, exact_fj.remaining_compute_headroom(), &sealed_sp_plans[i]);
      exact_fj.on_compute_epochs(n_epochs);
    } else if (seg.kind == RecordedSegment::Kind::CommLaunch) {
      if (seg.comm_step.send.is_patched() || seg.comm_step.recv.is_patched() ||
          seg.comm_step.comm_slice_patch_id != 0u) {
        top->composite_has_patches = true;
      }
      GraphStep st{};
      st.kind = GraphStep::Kind::CommLaunch;
      st.label = comm_op_name(seg.comm_step.kind);
      st.comm_step = seg.comm_step;
      top->steps.push_back(std::move(st));
      exact_fj.on_comm_launch(i, seg.comm_step.comm_identity);
    } else {
      GraphStep st{};
      st.kind = GraphStep::Kind::ComputeWaitComm;
      st.wait_comm_step = seg.wait_comm_step;
      if (seg.wait_comm_step >= 0 &&
          static_cast<size_t>(seg.wait_comm_step) < segs_ref.size() &&
          segs_ref[static_cast<size_t>(seg.wait_comm_step)].kind ==
              RecordedSegment::Kind::CommLaunch) {
        st.label = std::string("wait_") +
                   comm_op_name(segs_ref[static_cast<size_t>(seg.wait_comm_step)]
                                    .comm_step.kind);
      } else {
        st.label = "wait_comm";
      }
      top->steps.push_back(std::move(st));
      if (seg.wait_comm_step >= 0 &&
          static_cast<size_t>(seg.wait_comm_step) < segs_ref.size()) {
        exact_fj.close_reachable(static_cast<size_t>(seg.wait_comm_step));
      }
    }
  }
  if (eff_trailing_compute) {
    append_compute(impl_->mme_ops, impl_->tpc_ops, impl_->edma_ops, impl_->hazard);
  }
  if (eff_trailing_static_pred) {
    (void)append_static_pred(impl_->static_pred_ops, exact_fj.remaining_compute_headroom());
  }
  for (size_t pid = 1; pid < top->addr_slot_aligns.size(); ++pid) {
    if (top->patch_bound[pid]) {
      if (top->addr_slot_bounds[pid].has_targets) {
        detail::validate_addr_slot_bounds(top->patch_bases[pid], top->addr_slot_bounds[pid]);
      }
      detail::validate_addr_slot_alignment(top->patch_bases[pid], top->addr_slot_aligns[pid]);
    }
  }
  detail::dedup_alias_pairs(top->alias_pairs);
  top->addr_dirty = !top->alias_pairs.empty();
  const size_t nsteps = top->steps.size();
  top->launch_scratch.resolved_comms.resize(nsteps);
  top->launch_scratch.step_long_so.resize(nsteps);
  top->launch_scratch.step_comm_ev.resize(nsteps);
  top->launch_scratch.inbox_consumer_head.resize(nsteps, -1);
  top->launch_scratch.inbox_consumer_next.resize(nsteps, -1);
  top->launch_scratch.step_submit_idx.resize(nsteps, -1);

  return GraphExec(std::move(top), graph_lease.release());
}

// -----------------------------------------------------------------------------
// GraphExec
// -----------------------------------------------------------------------------
struct GraphExecAccess {
  static void detach_external(GraphExec& exec) noexcept {
    if (exec.lifetime_) {
      exec.lifetime_->release_external(DeviceResourceKind::GraphExec);
      exec.lifetime_.reset();
    }
  }
};

namespace detail {
void device_detach_external_graph_exec(GraphExec& exec) noexcept {
  GraphExecAccess::detach_external(exec);
}
}  // namespace detail

GraphExec::GraphExec() = default;

GraphExec::~GraphExec() {
  impl_.reset();
  if (lifetime_) {
    lifetime_->release_external(DeviceResourceKind::GraphExec);
    lifetime_.reset();
  }
}

GraphExec::GraphExec(GraphExec&& other) noexcept
    : impl_(std::move(other.impl_)), lifetime_(std::move(other.lifetime_)) {}

GraphExec& GraphExec::operator=(GraphExec&& other) noexcept {
  if (this != &other) {
    impl_.reset();
    if (lifetime_) {
      lifetime_->release_external(DeviceResourceKind::GraphExec);
      lifetime_.reset();
    }
    impl_ = std::move(other.impl_);
    lifetime_ = std::move(other.lifetime_);
  }
  return *this;
}

GraphExec::GraphExec(std::shared_ptr<Impl> impl,
                     std::shared_ptr<DeviceLifetimeState> lifetime)
    : impl_(std::move(impl)), lifetime_(std::move(lifetime)) {}

namespace {

uint64_t resolve_addr_ref_current(const AddrRef& ref,
                                  const std::vector<uint64_t>& patch_bases) {
  if (!ref.is_patched()) return ref.addr;
  return detail::apply_signed_offset(patch_bases[ref.patch_id], ref.patch_offset);
}

bool addr_ref_is_bound(const AddrRef& ref, const std::vector<uint8_t>& patch_bound) {
  return !ref.is_patched() || (ref.patch_id < patch_bound.size() && patch_bound[ref.patch_id] != 0u);
}

void validate_addr_slot_update(const GraphExec::Impl& ex, uint32_t pid, uint64_t new_base_addr) {
  if (new_base_addr == 0ull) {
    throw std::invalid_argument("GraphExec::set_addr requires non-zero device address");
  }
  if (pid < ex.addr_slot_aligns.size()) {
    detail::validate_addr_slot_alignment(new_base_addr, ex.addr_slot_aligns[pid]);
  }
  if (ex.patch_required[pid] && ex.addr_slot_bounds[pid].has_targets) {
    detail::validate_addr_slot_bounds(new_base_addr, ex.addr_slot_bounds[pid]);
    if (ex.promoted_sram_end > ex.promoted_sram_base) {
      const uint64_t lo = detail::apply_signed_offset(new_base_addr, ex.addr_slot_bounds[pid].min_offset);
      const uint64_t hi_inc = detail::apply_signed_offset(new_base_addr, ex.addr_slot_bounds[pid].max_offset);
      if (lo < ex.promoted_sram_end && hi_inc >= ex.promoted_sram_base) {
        throw std::invalid_argument(
            "GraphExec::set_addr: patched address overlaps SRAM region reserved by graph SRAM promotion");
      }
    }
  }
}

void commit_addr_slot_update(GraphExec::Impl& ex, uint32_t pid, uint64_t new_base_addr) {
  auto blob_ptrs = [](GraphExec::Impl& target) {
    return std::array<std::vector<uint8_t>*, detail::kNumEngineBlobDomains>{
        &target.patched_blobs_cpu[0],
        &target.patched_blobs_cpu[1],
        &target.patched_blobs_cpu[2],
    };
  };
  if (ex.steps.empty()) {
    if (ex.patch_required[pid]) {
      detail::apply_addr_patches_atomic(
          blob_ptrs(ex), pid, new_base_addr,
          ex.addr_slot_bounds[pid], ex.addr_patches);
    }
    ex.patch_bases[pid] = new_base_addr;
    ex.patch_bound[pid] = 1u;
    if (!ex.alias_pairs.empty()) ex.addr_dirty = true;
    return;
  }
  for (auto& st : ex.steps) {
    if (st.kind == GraphStep::Kind::Compute) {
      auto& sub = *st.compute_seg;
      if (sub.addr_slot_bounds[pid].has_targets) {
        detail::apply_addr_patches_atomic(
            blob_ptrs(sub), pid, new_base_addr,
            sub.addr_slot_bounds[pid], sub.addr_patches);
      }
      sub.patch_bases[pid] = new_base_addr;
      sub.patch_bound[pid] = 1u;
    } else if (st.kind == GraphStep::Kind::StaticPredCompute) {
      for (auto& sub : st.static_pred_seg->sub_segs) {
        if (pid < sub.addr_slot_bounds.size() && sub.addr_slot_bounds[pid].has_targets) {
          std::array<std::vector<uint8_t>*, detail::kNumEngineBlobDomains> sptrs{
              &sub.mme_code_cpu, &sub.tpc_code_cpu, nullptr};
          detail::apply_addr_patches_atomic(
              sptrs, pid, new_base_addr,
              sub.addr_slot_bounds[pid], sub.addr_patches);
        }
      }
    }
  }
  ex.patch_bases[pid] = new_base_addr;
  ex.patch_bound[pid] = 1u;
  if (!ex.alias_pairs.empty()) ex.addr_dirty = true;
}

void patch_edma_bytes_in_seg(GraphExec::Impl& seg, uint32_t pid,
                             const detail::EdmaLinearWdDims& dims) {
  if (seg.dynamic_wds_cpu.empty()) return;
  uint8_t* base = seg.dynamic_wds_cpu.data();
  for (const auto& t : seg.edma_bytes_patches) {
    if (t.patch_id != pid) continue;
    edma_wd_ctxt_t wd{};
    std::memcpy(&wd, base + t.wd_byte_offset, sizeof(wd));
    wd.src_tensor.grid_size[0] = dims.grid_size0;
    wd.src_tensor.box_size[0] = dims.box_size0;
    wd.dst_tensor.grid_size[0] = dims.grid_size0;
    wd.dst_tensor.box_size[0] = dims.box_size0;
    for (uint32_t e = 0u; e < ENG_EDMA_COMPUTE_COUNT; ++e) {
      wd.src_tensor.box_offset[e] = dims.box_offset[e];
      wd.dst_tensor.box_offset[e] = dims.box_offset[e];
    }
    std::memcpy(base + t.wd_byte_offset, &wd, sizeof(wd));
  }
}

void commit_edma_bytes_slot_update(GraphExec::Impl& ex, uint32_t pid, size_t actual_bytes) {
  const auto dims = detail::compute_edma_linear_wd_dims(static_cast<uint32_t>(actual_bytes));
  if (ex.steps.empty()) {
    patch_edma_bytes_in_seg(ex, pid, dims);
    return;
  }
  for (auto& st : ex.steps) {
    if (st.kind != GraphStep::Kind::Compute) continue;
    patch_edma_bytes_in_seg(*st.compute_seg, pid, dims);
  }
}

void compute_linked_self_copy_geom(const LinkedCommSelfCopy& lc,
                                   uint32_t world_size,
                                   const size_t* send_bytes,
                                   const size_t* recv_bytes,
                                   size_t& self_bytes_out,
                                   size_t& self_src_off_out,
                                   size_t& self_dst_off_out) {
  size_t s_off[8]{}, s_len[8]{}, s_tot = 0u;
  size_t r_off[8]{}, r_len[8]{}, r_tot = 0u;
  detail::compute_var_byte_offsets(world_size, send_bytes, 1u,
                                   s_off, s_len, s_tot, "GraphExec::set_comm_slices");
  detail::compute_var_byte_offsets(world_size, recv_bytes, 1u,
                                   r_off, r_len, r_tot, "GraphExec::set_comm_slices");
  if (lc.kind == CommOpKind::AllGatherV) {
    self_bytes_out = s_len[lc.rank];
    self_src_off_out = 0u;
    self_dst_off_out = r_off[lc.rank];
  } else if (lc.kind == CommOpKind::ReduceScatterV) {
    self_bytes_out = r_len[lc.rank];
    self_src_off_out = s_off[lc.rank];
    self_dst_off_out = 0u;
  } else {
    if (send_bytes[lc.rank] != recv_bytes[lc.rank]) {
      throw std::invalid_argument(
          "GraphExec::set_comm_slices: AllToAllV requires send_bytes[rank] == recv_bytes[rank]");
    }
    self_bytes_out = s_len[lc.rank];
    self_src_off_out = s_off[lc.rank];
    self_dst_off_out = r_off[lc.rank];
  }
}

}  // namespace

void GraphExec::set_addr(PatchSlot slot, uint64_t new_base_addr) {
  if (!impl_ || !slot.valid()) {
    throw std::invalid_argument("Invalid PatchSlot in GraphExec::set_addr");
  }
  if (slot.graph_id != impl_->graph_id || slot.id >= impl_->slot_kinds.size()) {
    throw std::invalid_argument(
        "PatchSlot does not belong to this GraphExec in set_addr()");
  }
  if (impl_->slot_kinds[slot.id] != PatchSlotKind::Addr) {
    throw std::invalid_argument(
        "PatchSlot is not an address slot in set_addr()");
  }

  // Phase 1: Atomic validation of primary slot AND any linked Comm self-copy address slots.
  validate_addr_slot_update(*impl_, slot.id, new_base_addr);
  struct StagedLinkedAddr {
    uint32_t pid = 0;
    uint64_t addr = 0;
  };
  std::vector<StagedLinkedAddr> linked_updates;
  for (const auto& lc : impl_->linked_comm_self_copies) {
    const bool touches_send = (lc.src_addr_patch_id != 0u && lc.orig_send.is_patched() &&
                               lc.orig_send.patch_id == slot.id);
    const bool touches_recv = (lc.dst_addr_patch_id != 0u && lc.orig_recv.is_patched() &&
                               lc.orig_recv.patch_id == slot.id);
    if (!touches_send && !touches_recv) continue;
    const auto& sd = impl_->comm_slice_slots[lc.comm_slice_patch_id];
    size_t self_bytes = 0u, self_src_off = 0u, self_dst_off = 0u;
    compute_linked_self_copy_geom(lc, sd.world_size,
                                  sd.cur_send_bytes.data(), sd.cur_recv_bytes.data(),
                                  self_bytes, self_src_off, self_dst_off);
    if (touches_send) {
      const uint64_t base = detail::apply_signed_offset(new_base_addr, lc.orig_send.patch_offset);
      const uint64_t eff = detail::checked_add_u64_offset(
          base, static_cast<uint64_t>(self_src_off), "GraphExec::set_addr(linked_src)");
      validate_addr_slot_update(*impl_, lc.src_addr_patch_id, eff);
      linked_updates.push_back(StagedLinkedAddr{lc.src_addr_patch_id, eff});
    }
    if (touches_recv) {
      const uint64_t base = detail::apply_signed_offset(new_base_addr, lc.orig_recv.patch_offset);
      const uint64_t eff = detail::checked_add_u64_offset(
          base, static_cast<uint64_t>(self_dst_off), "GraphExec::set_addr(linked_dst)");
      validate_addr_slot_update(*impl_, lc.dst_addr_patch_id, eff);
      linked_updates.push_back(StagedLinkedAddr{lc.dst_addr_patch_id, eff});
    }
  }

  // Phase 2: Commit primary slot + linked self-copy slots.
  commit_addr_slot_update(*impl_, slot.id, new_base_addr);
  for (const auto& lu : linked_updates) {
    commit_addr_slot_update(*impl_, lu.pid, lu.addr);
  }
}

void GraphExec::set_srf(PatchSlot slot, uint32_t new_val) {
  if (!impl_ || !slot.valid()) {
    throw std::invalid_argument("Invalid PatchSlot in GraphExec::set_srf");
  }
  if (slot.graph_id != impl_->graph_id || slot.id >= impl_->slot_kinds.size()) {
    throw std::invalid_argument(
        "PatchSlot does not belong to this GraphExec in set_srf()");
  }
  if (impl_->slot_kinds[slot.id] != PatchSlotKind::Srf) {
    throw std::invalid_argument(
        "PatchSlot is not an SRF slot in set_srf()");
  }
  if (slot.id < impl_->patch_srf_max_vals.size() &&
      impl_->patch_srf_max_vals[slot.id] != 0u &&
      new_val > impl_->patch_srf_max_vals[slot.id]) {
    throw std::invalid_argument(
        "GraphExec::set_srf: valid_outer_dim SRF (" + std::to_string(new_val) +
        ") exceeds outer dimension (" + std::to_string(impl_->patch_srf_max_vals[slot.id]) + ")");
  }
  if (slot.id < impl_->patch_srf_vals.size()) {
    impl_->patch_srf_vals[slot.id] = new_val;
  }
  if (!impl_->alias_pairs.empty()) {
    impl_->addr_dirty = true;
  }

  constexpr size_t kTpc = static_cast<size_t>(detail::PatchBlobKind::Tpc);
  if (impl_->steps.empty()) {
    if (impl_->patch_required[slot.id]) {
      uint8_t* base = impl_->patched_blobs_cpu[kTpc].data();
      for (const auto& t : impl_->srf_patches) {
        if (t.patch_id != slot.id) continue;
        std::memcpy(base + t.val_word_off, &new_val, sizeof(new_val));
      }
    }
    return;
  }
  for (auto& st : impl_->steps) {
    if (st.kind == GraphStep::Kind::Compute) {
      auto& sub = *st.compute_seg;
      if (!sub.patched_blobs_cpu[kTpc].empty()) {
        uint8_t* base = sub.patched_blobs_cpu[kTpc].data();
        for (const auto& t : sub.srf_patches) {
          if (t.patch_id != slot.id) continue;
          std::memcpy(base + t.val_word_off, &new_val, sizeof(new_val));
        }
      }
    } else if (st.kind == GraphStep::Kind::StaticPredCompute) {
      for (auto& sub : st.static_pred_seg->sub_segs) {
        if (!sub.tpc_code_cpu.empty()) {
          uint8_t* base = sub.tpc_code_cpu.data();
          for (const auto& t : sub.srf_patches) {
            if (t.patch_id != slot.id) continue;
            std::memcpy(base + t.val_word_off, &new_val, sizeof(new_val));
          }
        }
      }
    }
  }
}

void GraphExec::set_srf_f32(PatchSlot slot, float new_val) {
  uint32_t bits = 0;
  std::memcpy(&bits, &new_val, sizeof(bits));
  set_srf(slot, bits);
}

void GraphExec::set_edma_bytes(PatchSlot slot, size_t actual_bytes) {
  if (!impl_ || !slot.valid()) {
    throw std::invalid_argument("Invalid PatchSlot in GraphExec::set_edma_bytes");
  }
  if (slot.graph_id != impl_->graph_id || slot.id >= impl_->slot_kinds.size()) {
    throw std::invalid_argument(
        "PatchSlot does not belong to this GraphExec in set_edma_bytes()");
  }
  if (impl_->slot_kinds[slot.id] != PatchSlotKind::EdmaBytes) {
    throw std::invalid_argument(
        "PatchSlot is not an EdmaBytes slot in set_edma_bytes()");
  }
  detail::validate_edma_bytes_update(
      actual_bytes, impl_->edma_slot_max_bytes[slot.id], slot.id);
  commit_edma_bytes_slot_update(*impl_, slot.id, actual_bytes);
}

void GraphExec::set_comm_slices(PatchSlot slot,
                                const size_t* send_bytes,
                                const size_t* recv_bytes) {
  if (!impl_ || !slot.valid()) {
    throw std::invalid_argument("Invalid PatchSlot in GraphExec::set_comm_slices");
  }
  if (slot.graph_id != impl_->graph_id || slot.id >= impl_->slot_kinds.size()) {
    throw std::invalid_argument(
        "PatchSlot does not belong to this GraphExec in set_comm_slices()");
  }
  if (impl_->slot_kinds[slot.id] != PatchSlotKind::CommSlices) {
    throw std::invalid_argument(
        "PatchSlot is not a CommSlices slot in set_comm_slices()");
  }
  auto& sd = impl_->comm_slice_slots[slot.id];
  detail::validate_comm_slice_update(
      sd.world_size, sd.max_send_bytes.data(), sd.max_recv_bytes.data(),
      send_bytes, recv_bytes, "GraphExec::set_comm_slices", sd.unit_bytes);
  const size_t* eff_recv = recv_bytes ? recv_bytes : send_bytes;

  // Phase 1: Atomically validate every capture-linked self-copy EDMA bytes + address update.
  struct StagedLinkedSelf {
    uint32_t edma_bytes_pid = 0;
    size_t self_bytes = 0;
    uint32_t src_addr_pid = 0;
    uint64_t src_addr = 0;
    uint32_t dst_addr_pid = 0;
    uint64_t dst_addr = 0;
  };
  std::vector<StagedLinkedSelf> staged;
  for (const auto& lc : impl_->linked_comm_self_copies) {
    if (lc.comm_slice_patch_id != slot.id) continue;
    size_t self_bytes = 0u, self_src_off = 0u, self_dst_off = 0u;
    compute_linked_self_copy_geom(lc, sd.world_size, send_bytes, eff_recv,
                                  self_bytes, self_src_off, self_dst_off);
    detail::validate_edma_bytes_update(
        self_bytes, impl_->edma_slot_max_bytes[lc.edma_bytes_patch_id], lc.edma_bytes_patch_id);
    StagedLinkedSelf st{};
    st.edma_bytes_pid = lc.edma_bytes_patch_id;
    st.self_bytes = self_bytes;
    if (lc.src_addr_patch_id != 0u && addr_ref_is_bound(lc.orig_send, impl_->patch_bound)) {
      const uint64_t base = resolve_addr_ref_current(lc.orig_send, impl_->patch_bases);
      st.src_addr = detail::checked_add_u64_offset(
          base, static_cast<uint64_t>(self_src_off), "GraphExec::set_comm_slices(linked_src)");
      validate_addr_slot_update(*impl_, lc.src_addr_patch_id, st.src_addr);
      st.src_addr_pid = lc.src_addr_patch_id;
    }
    if (lc.dst_addr_patch_id != 0u && addr_ref_is_bound(lc.orig_recv, impl_->patch_bound)) {
      const uint64_t base = resolve_addr_ref_current(lc.orig_recv, impl_->patch_bases);
      st.dst_addr = detail::checked_add_u64_offset(
          base, static_cast<uint64_t>(self_dst_off), "GraphExec::set_comm_slices(linked_dst)");
      validate_addr_slot_update(*impl_, lc.dst_addr_patch_id, st.dst_addr);
      st.dst_addr_pid = lc.dst_addr_patch_id;
    }
    staged.push_back(st);
  }

  // Phase 2: Commit slice bytes + linked self-copy updates.
  for (uint32_t r = 0u; r < sd.world_size; ++r) {
    sd.cur_send_bytes[r] = send_bytes[r];
    sd.cur_recv_bytes[r] = eff_recv[r];
  }
  for (const auto& st : staged) {
    commit_edma_bytes_slot_update(*impl_, st.edma_bytes_pid, st.self_bytes);
    if (st.src_addr_pid != 0u) commit_addr_slot_update(*impl_, st.src_addr_pid, st.src_addr);
    if (st.dst_addr_pid != 0u) commit_addr_slot_update(*impl_, st.dst_addr_pid, st.dst_addr);
  }
}

void GraphExec::launch(Stream& compute_stream) const {
  compute_stream.launch(*this);
}

size_t GraphExec::num_mme_ops() const { return impl_ ? impl_->num_mme_ops : 0; }
size_t GraphExec::num_tpc_ops() const { return impl_ ? impl_->num_tpc_ops : 0; }
size_t GraphExec::num_edma_ops() const { return impl_ ? impl_->num_edma_ops : 0; }
size_t GraphExec::num_virtual_sob_waits() const {
  return impl_ ? impl_->num_virtual_sob_waits : 0;
}
size_t GraphExec::immutable_blob_bytes() const {
  return impl_ ? impl_->immutable_blob_bytes : 0;
}
size_t GraphExec::patched_blob_bytes() const {
  if (!impl_) return 0;
  if (!impl_->steps.empty()) return impl_->total_patched_blob_bytes;
  size_t total = impl_->dynamic_wds_cpu.size();
  for (const auto& b : impl_->patched_blobs_cpu) total += b.size();
  return total;
}
size_t GraphExec::promoted_ephemeral_count() const {
  return impl_ ? impl_->promoted_ephemeral_count : 0;
}
size_t GraphExec::promoted_hbm_bytes_saved() const {
  return impl_ ? impl_->promoted_hbm_bytes_saved : 0;
}
size_t GraphExec::promoted_peak_sram_bytes() const {
  return impl_ ? impl_->promoted_peak_sram_bytes : 0;
}
size_t GraphExec::fused_tpc_clusters() const {
  return impl_ ? impl_->fused_tpc_clusters : 0;
}
size_t GraphExec::fused_tpc_ops_eliminated() const {
  return impl_ ? impl_->fused_tpc_ops_eliminated : 0;
}
bool GraphExec::has_patches() const {
  if (!impl_) return false;
  if (!impl_->steps.empty()) return impl_->composite_has_patches;
  if (!impl_->dynamic_wds_cpu.empty()) return true;
  for (const auto& b : impl_->patched_blobs_cpu) {
    if (!b.empty()) return true;
  }
  return false;
}
GraphExec::operator bool() const { return impl_ != nullptr; }

}  // namespace gaudirt
