// SPDX-License-Identifier: Apache-2.0
#include "gaudirt/graph.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "hw/gaudi2_arc_eng_packets.h"
#include "hw/gaudi2_arc_sched_packets.h"
#include "hw/gaudi2_packets.h"
#include "hw/tpc_regs.h"
#include "internal.hpp"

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

// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------
uint64_t apply_signed_offset(uint64_t base, int64_t offset) {
  if (offset < 0) {
    const uint64_t mag = static_cast<uint64_t>(-offset);
    if (mag > base) {
      throw std::invalid_argument("PatchSlot negative offset underflows base address");
    }
    return base - mag;
  }
  const uint64_t pos = static_cast<uint64_t>(offset);
  if (base > UINT64_MAX - pos) {
    throw std::invalid_argument("PatchSlot offset overflows 64-bit address space");
  }
  return base + pos;
}

std::atomic<uint64_t> g_next_graph_id{1};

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
                   bool swtc = false, bool mb = false, bool eb = false) {
  const size_t val_off = out.size() + offsetof(gaudi2::packet_wreg32, value);
  gaudi2::packet_wreg32 pkt{};
  pkt.value = val;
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
  const size_t payload_off = out.size();
  const auto* wp = reinterpret_cast<const uint8_t*>(words);
  out.insert(out.end(), wp, wp + num_dwords * 4u);
  return payload_off;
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
        td.addr.patch_id, td.addr.patch_offset, lo_off, hi_off});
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
};

struct TpcOpRec {
  uint64_t kernel_addr = 0;
  std::vector<TensorDesc> tensors;
  TpcLaunchParams params;
  detail::OpStamp wait;
};

uint64_t read_desc_u64(const Gaudi2MmeDesc& d, size_t word_idx) {
  return static_cast<uint64_t>(d.words[word_idx]) |
         (static_cast<uint64_t>(d.words[word_idx + 1]) << 32);
}

PackedGraph pack_ops(const std::vector<MmeOpRec>& mme_ops,
                     const std::vector<TpcOpRec>& tpc_ops) {
  PackedGraph out{};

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

  // Gaudi2 Engine ARC static CQ shares upper 32 bits (CQ_PTR_HI) across base[0]
  // and base[1]. When ALL ops are patched (no immutable ops), emit patched ops
  // directly on base[0] (addr_index=0) so base[0] always programs CQ_PTR_HI!
  // When both immutable and patched ops exist, Graph::compile() places base[0]
  // in host_shared alongside the Stream ring (base[1]) so both share 0xfff0f800.
  bool has_any_immutable = false;
  for (const auto& op : mme_ops) {
    if (!mme_is_patched(op)) { has_any_immutable = true; break; }
  }
  if (!has_any_immutable) {
    for (const auto& op : tpc_ops) {
      if (!tpc_is_patched(op)) { has_any_immutable = true; break; }
    }
  }
  const uint8_t patched_addr_index = has_any_immutable ? 1u : 0u;

  // 1. Emit MME ECB lists (Dynamic + Static[MME0] + Static[MME1])
  if (!mme_ops.empty()) {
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
          is_patched ? out.patched_blobs : out.immutable_blobs;
      const uint8_t addr_index = is_patched ? patched_addr_index : 0u;

      size_t blob_offs[2]{};
      size_t blob_sizes[2]{};
      for (int core = 0; core < 2; ++core) {
        const size_t off = align_up(blob_vec.size(), 8);
        blob_vec.resize(off, 0);
        std::vector<uint8_t> qman;
        qman.reserve(sizeof(gaudi2::packet_wreg_bulk) + sizeof(Gaudi2MmeDesc));
        const size_t desc_off =
            emit_wreg_bulk(qman, Gaudi2MmeDesc::kBaseRegOffset,
                           op.pair.mme[core].words.data(),
                           Gaudi2MmeDesc::kNumDwords,
                           /*swtc=*/true, /*mb=*/true, /*eb=*/false);
        blob_vec.insert(blob_vec.end(), qman.begin(), qman.end());
        blob_offs[core] = off;
        blob_sizes[core] = qman.size();

        // Record hot-patch targets inside patched_blobs (base[1]) for COUT0, A, B.
        const size_t base = off + desc_off;
        auto record_mme_patch = [&](const AddrRef& ref, size_t word_idx) {
          if (!ref.is_patched()) return;
          const uint64_t core_addr = read_desc_u64(op.pair.mme[core], word_idx);
          const int64_t strip_delta =
              static_cast<int64_t>(core_addr - ref.addr);
          out.addr_patches.push_back(AddrPatchTarget{
              ref.patch_id,
              ref.patch_offset + strip_delta,
              base + word_idx * 4u,
              base + (word_idx + 1u) * 4u,
          });
        };
        record_mme_patch(op.addr_c, 2u);
        record_mme_patch(op.addr_a, 4u);
        record_mme_patch(op.addr_b, 6u);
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
    EcbWriter tpc_stat(/*topology_start=*/true);
    EcbWriter tpc_dyn(/*topology_start=*/true);

    tpc_dyn.push_nop(/*switch_cq=*/true, /*yield=*/false);

    detail::OpStamp tpc_prev_wait{};
    for (size_t idx = 0; idx < tpc_ops.size(); ++idx) {
      const TpcOpRec& op = tpc_ops[idx];
      const uint32_t wd_slot = static_cast<uint32_t>(idx % WD_CTXT_COUNT);

      const bool is_patched = tpc_is_patched(op);
      std::vector<uint8_t>& blob_vec =
          is_patched ? out.patched_blobs : out.immutable_blobs;
      const uint8_t addr_index = is_patched ? patched_addr_index : 0u;

      const size_t blob_off = align_up(blob_vec.size(), 8);
      blob_vec.resize(blob_off, 0);

      std::vector<uint8_t> op_qman;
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

  return out;
}

}  // namespace

// -----------------------------------------------------------------------------
// TensorDesc
// -----------------------------------------------------------------------------
TensorDesc TensorDesc::contiguous(AddrRef addr, DType dt, Access access,
                                  std::initializer_list<uint32_t> shape) {
  if (shape.size() == 0 || shape.size() > 5) {
    throw std::invalid_argument("TensorDesc rank must be in [1, 5]");
  }
  TensorDesc td;
  td.addr = addr;
  td.dtype = dt;
  td.access = access;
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

size_t TensorDesc::byte_span() const {
  const uint32_t nd = std::clamp<uint32_t>(ndims, 1u, 5u);
  size_t max_elem = 0;
  for (uint32_t i = 0; i < nd; ++i) {
    if (dims[i] == 0) return 0;
    max_elem += static_cast<size_t>(dims[i] - 1u) * strides[i];
  }
  return (max_elem + 1u) * dtype_size(dtype);
}

// -----------------------------------------------------------------------------
// Shared Single-Op Packers (used by Stream Eager mode)
// -----------------------------------------------------------------------------
PackedGraph pack_single_gemm(const GemmParams& params) {
  if (params.addr_a.is_patched() || params.addr_b.is_patched() ||
      params.addr_c.is_patched()) {
    throw std::invalid_argument("Cannot use PatchSlot in Eager mode; use begin_capture()");
  }
  auto acts = build_gemm_activations(params);
  std::vector<MmeOpRec> mme_ops;
  mme_ops.reserve(acts.size());
  for (const auto& pair : acts) {
    mme_ops.push_back(MmeOpRec{pair, detail::OpStamp{}, params.addr_a, params.addr_b, params.addr_c});
  }
  return pack_ops(mme_ops, {});
}

PackedGraph pack_single_tpc(const TpcKernel& kernel,
                            const std::vector<TensorDesc>& tensors,
                            const TpcLaunchParams& params) {
  if (!kernel) throw std::invalid_argument("Invalid TpcKernel");
  if (tensors.size() > 16) throw std::invalid_argument("Gaudi2 TPC supports at most 16 tensors");
  if (params.srfs.size() > 32) throw std::invalid_argument("Gaudi2 TPC supports at most 32 SRFs");
  for (const auto& t : tensors) {
    if (t.addr.is_patched()) {
      throw std::invalid_argument("Cannot use PatchSlot in Eager mode; use begin_capture()");
    }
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
  return pack_ops({}, {std::move(op)});
}

// -----------------------------------------------------------------------------
// Graph::Impl (Single-source-of-truth HazardEngine + Kernel & Slot Ownership)
// -----------------------------------------------------------------------------
struct Graph::Impl {
  uint64_t graph_id = g_next_graph_id.fetch_add(1, std::memory_order_relaxed);
  std::vector<MmeOpRec> mme_ops;
  std::vector<TpcOpRec> tpc_ops;
  detail::HazardEngine hazard;
  std::vector<std::shared_ptr<Buffer>> kernel_refs;

  uint32_t next_patch_id = 1;
  std::vector<PatchSlotKind> slot_kinds{PatchSlotKind::None};
  std::vector<uint8_t> patch_required{0};
  std::vector<uint8_t> patch_initially_bound{1};
  std::vector<uint64_t> patch_initial_bases{0};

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

  void mark_addr_used(const AddrRef& ref) {
    if (ref.is_patched()) patch_required[ref.patch_id] = 1u;
  }

  void mark_srf_used(const SrfArg& srf) {
    if (srf.is_patched()) patch_required[srf.patch_id] = 1u;
  }

  void retain_kernel(const std::shared_ptr<Buffer>& buf) {
    if (!buf) return;
    for (const auto& existing : kernel_refs) {
      if (existing.get() == buf.get()) return;
    }
    kernel_refs.push_back(buf);
  }
};

Graph::Graph() : impl_(std::make_unique<Impl>()) {}
Graph::~Graph() = default;
Graph::Graph(Graph&&) noexcept = default;
Graph& Graph::operator=(Graph&&) noexcept = default;

bool Graph::empty() const {
  return impl_->mme_ops.empty() && impl_->tpc_ops.empty();
}

AddrRef Graph::param_addr(uint64_t initial_addr) {
  const uint32_t pid = impl_->next_patch_id++;
  impl_->slot_kinds.push_back(PatchSlotKind::Addr);
  impl_->patch_required.push_back(0u);
  impl_->patch_initially_bound.push_back(initial_addr != 0 ? 1u : 0u);
  impl_->patch_initial_bases.push_back(initial_addr);
  return AddrRef(initial_addr, impl_->graph_id, pid, 0);
}

SrfArg Graph::param_srf(uint32_t initial_val) {
  const uint32_t pid = impl_->next_patch_id++;
  impl_->slot_kinds.push_back(PatchSlotKind::Srf);
  impl_->patch_required.push_back(0u);
  impl_->patch_initially_bound.push_back(1u);
  impl_->patch_initial_bases.push_back(0ull);
  return SrfArg(initial_val, impl_->graph_id, pid);
}

SrfArg Graph::param_srf_f32(float initial_val) {
  uint32_t bits = 0;
  std::memcpy(&bits, &initial_val, sizeof(bits));
  return param_srf(bits);
}

void Graph::barrier() {
  impl_->hazard.barrier();
}

void Graph::add_gemm(const GemmParams& params) {
  impl_->validate_addr_ref(params.addr_a);
  impl_->validate_addr_ref(params.addr_b);
  impl_->validate_addr_ref(params.addr_c);

  auto acts = build_gemm_activations(params);
  if (impl_->mme_ops.size() + acts.size() > 8191u) {
    throw std::runtime_error("Graph exceeds 8191 MME virtual SOB limit");
  }

  const size_t in_b = dtype_size(params.dtype_in);
  const size_t out_b = dtype_size(params.dtype_out);
  std::vector<detail::Interval> reads = {
      detail::Interval::make(params.addr_a, static_cast<size_t>(params.M) * params.K * in_b),
      detail::Interval::make(params.addr_b, static_cast<size_t>(params.N) * params.K * in_b),
  };
  std::vector<detail::Interval> writes = {
      detail::Interval::make(params.addr_c, static_cast<size_t>(params.M) * params.N * out_b),
  };

  const detail::OpStamp wait = impl_->hazard.add_op(
      detail::EngineKind::Mme, static_cast<uint16_t>(acts.size()), reads, writes);

  impl_->mark_addr_used(params.addr_a);
  impl_->mark_addr_used(params.addr_b);
  impl_->mark_addr_used(params.addr_c);

  for (size_t i = 0; i < acts.size(); ++i) {
    MmeOpRec rec{};
    rec.pair = acts[i];
    rec.wait = (i == 0) ? wait : detail::OpStamp{};
    rec.addr_a = params.addr_a;
    rec.addr_b = params.addr_b;
    rec.addr_c = params.addr_c;
    impl_->mme_ops.push_back(rec);
  }
}

void Graph::add_tpc(const TpcKernel& kernel,
                    const std::vector<TensorDesc>& tensors,
                    const TpcLaunchParams& params) {
  if (!kernel) throw std::invalid_argument("Invalid TpcKernel");
  if (tensors.size() > 16) throw std::invalid_argument("Gaudi2 TPC supports at most 16 tensors");
  if (params.srfs.size() > 32) throw std::invalid_argument("Gaudi2 TPC supports at most 32 SRFs");
  if (impl_->tpc_ops.size() >= 1023u) {
    throw std::runtime_error("Graph exceeds 1023 TPC virtual SOB limit");
  }

  for (const auto& t : tensors) impl_->validate_addr_ref(t.addr);
  for (const auto& s : params.srfs) impl_->validate_srf_arg(s);

  std::vector<detail::Interval> reads;
  std::vector<detail::Interval> writes;
  for (const auto& t : tensors) {
    const detail::Interval iv = detail::Interval::make(t.addr, t.byte_span());
    if (t.access == Access::Read || t.access == Access::ReadWrite) {
      reads.push_back(iv);
    }
    if (t.access == Access::Write || t.access == Access::ReadWrite) {
      writes.push_back(iv);
    }
  }

  const detail::OpStamp wait =
      impl_->hazard.add_op(detail::EngineKind::Tpc, 1u, reads, writes);

  for (const auto& t : tensors) impl_->mark_addr_used(t.addr);
  for (const auto& s : params.srfs) impl_->mark_srf_used(s);
  impl_->retain_kernel(TpcKernelAccess::code_buf(kernel));

  TpcOpRec op{};
  op.kernel_addr = kernel.code_addr();
  op.tensors = tensors;
  op.params = params;
  op.params.small_vlm = params.small_vlm || kernel.small_vlm();
  op.wait = wait;
  impl_->tpc_ops.push_back(std::move(op));
}

GraphExec Graph::compile(const Device& dev) const {
  if (empty()) {
    throw std::invalid_argument("Cannot compile an empty Graph");
  }

  PackedGraph packed = pack_ops(impl_->mme_ops, impl_->tpc_ops);

  const size_t imm_raw_sz = packed.immutable_blobs.size();
  const size_t imm_sz = imm_raw_sz > 0 ? align_up(std::max<size_t>(imm_raw_sz, 256), 256) : 0u;
  const size_t wd_sz = align_up(std::max<size_t>(packed.dynamic_wds.size(), 256), 256);
  const size_t ecb_sz = packed.ecb.size();

  auto ex = std::make_shared<GraphExec::Impl>();
  ex->graph_id = impl_->graph_id;
  ex->num_mme_ops = packed.num_mme_ops;
  ex->num_tpc_ops = packed.num_tpc_ops;
  ex->num_virtual_sob_waits = packed.num_virtual_sob_waits;
  ex->immutable_blob_bytes = imm_raw_sz;
  ex->kernel_refs = impl_->kernel_refs;
  ex->patched_blobs_cpu = std::move(packed.patched_blobs);
  ex->addr_patches = std::move(packed.addr_patches);
  ex->srf_patches = std::move(packed.srf_patches);
  ex->slot_kinds = impl_->slot_kinds;
  ex->patch_required = impl_->patch_required;
  ex->patch_bound = impl_->patch_initially_bound;
  ex->patch_bases = impl_->patch_initial_bases;
  ex->alias_pairs = impl_->hazard.unique_alias_pairs();
  ex->addr_dirty = !ex->alias_pairs.empty();

  const bool has_patched = !ex->patched_blobs_cpu.empty();
  ex->dynamic_wd_buf = dev.impl().alloc_hbm_shared(wd_sz, 256);
  ex->ecb_buf = dev.impl().alloc_hbm_shared(ecb_sz, 256);

  if (imm_sz > 0 && has_patched) {
    // Mixed graph (both immutable and patched ops): place immutable descriptors
    // (base[0]) in host_shared so base[0] and Stream's per-launch snapshot ring
    // (base[1]) share the exact same upper 32-bit address required by Gaudi2's
    // Engine ARC static CQ. Written once here (zero PDMA, never copied on launch).
    ex->immutable_blobs_buf = dev.impl().alloc_host_shared(imm_sz, 256);
    std::memset(ex->immutable_blobs_buf.host_ptr, 0, imm_sz);
    std::memcpy(ex->immutable_blobs_buf.host_ptr, packed.immutable_blobs.data(),
                imm_raw_sz);
    std::atomic_thread_fence(std::memory_order_release);

    auto stage = dev.alloc_host_pinned(wd_sz + ecb_sz);
    std::memset(stage.host_ptr, 0, wd_sz + ecb_sz);
    auto* stage_u8 = static_cast<uint8_t*>(stage.host_ptr);
    std::memcpy(stage_u8, packed.dynamic_wds.data(), packed.dynamic_wds.size());
    std::memcpy(stage_u8 + wd_sz, packed.ecb.data(), packed.ecb.size());
    std::lock_guard<std::mutex> lk(dev.impl().dma_mu);
    Stream& tx = dev.impl().get_sys_tx(dev);
    tx.copy_h2d(ex->dynamic_wd_buf.dev_addr, stage.dev_addr, wd_sz);
    tx.copy_h2d(ex->ecb_buf.dev_addr, stage.dev_addr + wd_sz, ecb_sz);
    tx.sync();
  } else {
    // Pure static graph (base[0] in HBM) or all-patched graph (base[0] in ring).
    if (imm_sz > 0) {
      ex->immutable_blobs_buf = dev.alloc_hbm(imm_sz, 256);
    }
    auto stage = dev.alloc_host_pinned(imm_sz + wd_sz + ecb_sz);
    std::memset(stage.host_ptr, 0, imm_sz + wd_sz + ecb_sz);
    auto* stage_u8 = static_cast<uint8_t*>(stage.host_ptr);
    if (imm_raw_sz > 0) {
      std::memcpy(stage_u8, packed.immutable_blobs.data(), imm_raw_sz);
    }
    std::memcpy(stage_u8 + imm_sz, packed.dynamic_wds.data(), packed.dynamic_wds.size());
    std::memcpy(stage_u8 + imm_sz + wd_sz, packed.ecb.data(), packed.ecb.size());

    std::lock_guard<std::mutex> lk(dev.impl().dma_mu);
    Stream& tx = dev.impl().get_sys_tx(dev);
    if (imm_sz > 0) {
      tx.copy_h2d(ex->immutable_blobs_buf.dev_addr, stage.dev_addr, imm_sz);
    }
    tx.copy_h2d(ex->dynamic_wd_buf.dev_addr, stage.dev_addr + imm_sz, wd_sz);
    tx.copy_h2d(ex->ecb_buf.dev_addr, stage.dev_addr + imm_sz + wd_sz, ecb_sz);
    tx.sync();
  }

  const uint32_t ecb_base_256 = ex->ecb_buf.core_addr >> 8;
  ex->dispatch.immutable_blobs_dev_addr =
      ex->immutable_blobs_buf ? ex->immutable_blobs_buf.dev_addr : 0ull;
  ex->dispatch.patched_blobs_dev_addr = 0ull;
  ex->dispatch.dynamic_wd_dev_addr = ex->dynamic_wd_buf.dev_addr;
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

  return GraphExec(std::move(ex));
}

// -----------------------------------------------------------------------------
// GraphExec
// -----------------------------------------------------------------------------
GraphExec::GraphExec() = default;
GraphExec::~GraphExec() = default;
GraphExec::GraphExec(GraphExec&&) noexcept = default;
GraphExec& GraphExec::operator=(GraphExec&&) noexcept = default;
GraphExec::GraphExec(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}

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
        "PatchSlot is an SRF slot, not an address slot, in set_addr()");
  }
  if (new_base_addr == 0) {
    throw std::invalid_argument("GraphExec::set_addr requires non-zero device address");
  }

  if (impl_->patch_required[slot.id]) {
    uint8_t* base = impl_->patched_blobs_cpu.data();
    for (const auto& t : impl_->addr_patches) {
      if (t.patch_id != slot.id) continue;
      const uint64_t val = apply_signed_offset(new_base_addr, t.byte_offset);
      const uint32_t lo = static_cast<uint32_t>(val & 0xFFFFFFFFull);
      const uint32_t hi = static_cast<uint32_t>(val >> 32);
      std::memcpy(base + t.lo_word_off, &lo, sizeof(lo));
      std::memcpy(base + t.hi_word_off, &hi, sizeof(hi));
    }
    if (!impl_->alias_pairs.empty()) {
      impl_->addr_dirty = true;
    }
  }
  impl_->patch_bases[slot.id] = new_base_addr;
  impl_->patch_bound[slot.id] = 1u;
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
        "PatchSlot is an address slot, not an SRF slot, in set_srf()");
  }

  if (impl_->patch_required[slot.id]) {
    uint8_t* base = impl_->patched_blobs_cpu.data();
    for (const auto& t : impl_->srf_patches) {
      if (t.patch_id != slot.id) continue;
      std::memcpy(base + t.val_word_off, &new_val, sizeof(new_val));
    }
  }
}

void GraphExec::set_srf_f32(PatchSlot slot, float new_val) {
  uint32_t bits = 0;
  std::memcpy(&bits, &new_val, sizeof(bits));
  set_srf(slot, bits);
}

void GraphExec::launch(Stream& compute_stream) const {
  compute_stream.launch(*this);
}

size_t GraphExec::num_mme_ops() const { return impl_ ? impl_->num_mme_ops : 0; }
size_t GraphExec::num_tpc_ops() const { return impl_ ? impl_->num_tpc_ops : 0; }
size_t GraphExec::num_virtual_sob_waits() const {
  return impl_ ? impl_->num_virtual_sob_waits : 0;
}
size_t GraphExec::immutable_blob_bytes() const {
  return impl_ ? impl_->immutable_blob_bytes : 0;
}
size_t GraphExec::patched_blob_bytes() const {
  return impl_ ? impl_->patched_blobs_cpu.size() : 0;
}
bool GraphExec::has_patches() const {
  return impl_ && !impl_->patched_blobs_cpu.empty();
}
GraphExec::operator bool() const { return impl_ != nullptr; }

}  // namespace gaudirt
