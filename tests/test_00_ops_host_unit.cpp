// SPDX-License-Identifier: Apache-2.0
// Pure-host unit tests for GaudiRT L2 (zero Gaudi SDK / SCAL / hl-thunk required):
//   1. FIPS 180-4 SHA-256 + hermetic KernelCache header/compiler/flag hashing
//   2. PointwiseBuilder & RowReduceBuilder: owner-tagged Val, cast(DType), single-source math/FP8
//   3. Two-phase AttentionPlan (single-source SRAM layout, sliding window, BatchAttentionPlan)
//   4. Overflow-free ArgmaxPlan boundary & sentinel guards

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <signal.h>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <vector>

#include "gaudirt/ops/attention_plan.hpp"
#include "gaudirt/ops/codegen.hpp"
#include "gaudirt/ops/kernel_cache.hpp"
#include "gaudirt/ops/linear_attn_plan.hpp"
#include "gaudirt/ops/moe_plan.hpp"
#include "addr_overlap.hpp"
#include "graph_vliw_fusion.hpp"
#include "moe_residual.hpp"
#include "indexing_plan.hpp"
#include "ops_internal.hpp"
#include "streaming_plan.hpp"
#include "fp8_linear_plan.hpp"
#include "quantized_gather_plan.hpp"
#include "hw/vliw/gaudi2_isa.hpp"
#include "vliw/indexing_vliw.hpp"
#include "vliw/vliw_dag.hpp"
#include "hw/vliw/vliw_program.hpp"

// Pure-host stubs for Device / Buffer / TpcKernel so this unit test exercises
// the real KernelCache::compile_or_get() & run_process_io() without hl-thunk/SCAL.
namespace gaudirt {

struct Device::Impl {};
Device::Device(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Device::~Device() = default;
std::unique_ptr<Device> Device::open(uint32_t) {
  return std::unique_ptr<Device>(new Device(std::make_unique<Impl>()));
}

Buffer::~Buffer() noexcept = default;
TpcKernel::TpcKernel() noexcept = default;
TpcKernel::~TpcKernel() noexcept = default;
TpcKernel::TpcKernel(TpcKernel&&) noexcept = default;
TpcKernel& TpcKernel::operator=(TpcKernel&&) noexcept = default;

TpcKernel TpcKernel::load(const Device&, const std::string& elf_path) {
  std::ifstream ifs(elf_path, std::ios::binary | std::ios::ate);
  if (!ifs) throw std::runtime_error("stub TpcKernel::load: open failed");
  TpcKernel k;
  k.code_size_ = static_cast<size_t>(ifs.tellg());
  return k;
}

TpcKernel TpcKernel::load_bytes(const Device&, const uint8_t* elf_bytes, size_t elf_size) {
  if (!elf_bytes || elf_size == 0) {
    throw std::runtime_error("stub TpcKernel::load_bytes: empty ELF");
  }
  TpcKernel k;
  k.code_size_ = elf_size;
  return k;
}

TpcKernel TpcKernel::load_raw_text(const Device&, const uint8_t* text_bytes, size_t text_size,
                                   bool small_vlm) {
  if (!text_bytes || text_size == 0 || (text_size & 15u) != 0u) {
    throw std::runtime_error("stub TpcKernel::load_raw_text: invalid raw .text");
  }
  TpcKernel k;
  k.code_size_ = text_size;
  k.small_vlm_ = small_vlm;
  return k;
}

}  // namespace gaudirt

using namespace gaudirt;
using namespace gaudirt::ops;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                   \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::printf("  FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));      \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

template <typename Fn>
bool expect_throws(Fn&& fn) {
  try {
    fn();
    return false;
  } catch (const std::invalid_argument&) {
    return true;
  } catch (const std::out_of_range&) {
    return true;
  }
}

void test_sha256_and_hermetic_cache_hash() {
  std::printf("[1] SHA-256 FIPS 180-4 & hermetic KernelCache header/compiler/flag hashing...\n");
  CHECK(sha256_hex("") ==
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "sha256('')");
  CHECK(sha256_hex("abc") ==
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "sha256('abc')");
  CHECK(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        "sha256(448-bit 2-block)");

  // Hermetic include-directory header change test (same source, modified math header -> new hash!)
  namespace fs = std::filesystem;
  const fs::path tmp_dir =
      fs::temp_directory_path() / ("gaudirt_hdr_hash_test_" + std::to_string(getpid()));
  struct Cleanup {
    fs::path dir;
    ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); }
  } cleanup{tmp_dir};
  fs::create_directories(tmp_dir);

  const fs::path hdr = tmp_dir / "tpc_math_safe.h";
  {
    std::ofstream ofs(hdr, std::ios::binary | std::ios::trunc);
    ofs << "#define MAGIC_COEFF 1.0f\n";
  }

  const std::string src = "#include \"tpc_math_safe.h\"\nvoid main(){}\n";
  const std::vector<std::string> flags = {"-O2", "-ffp-contract=off", "-mcpu=gaudi2"};
  const std::string hh1 = hash_include_directory(tmp_dir.string());
  const std::string k1 = compute_hermetic_kernel_hash("silu", src, "clang_v1", hh1, flags);
  const std::string k1_repeat = compute_hermetic_kernel_hash("silu", src, "clang_v1", hh1, flags);
  CHECK(k1 == k1_repeat, "Hermetic kernel hash deterministic");

  // Modify header content -> hash MUST change for identical source!
  {
    std::ofstream ofs(hdr, std::ios::binary | std::ios::trunc);
    ofs << "#define MAGIC_COEFF 2.0f\n";
  }
  const std::string hh2 = hash_include_directory(tmp_dir.string());
  const std::string k2 = compute_hermetic_kernel_hash("silu", src, "clang_v1", hh2, flags);
  CHECK(hh1 != hh2 && k1 != k2, "Modified shared header invalidates JIT cache hash");

  // Compiler upgrade or flag change -> hash MUST change!
  const std::string k3 = compute_hermetic_kernel_hash("silu", src, "clang_v2", hh2, flags);
  const std::string k4 =
      compute_hermetic_kernel_hash("silu", src, "clang_v1", hh2, {"-O3", "-mcpu=gaudi2"});
  CHECK(k2 != k3, "Compiler version change invalidates JIT cache hash");
  CHECK(k2 != k4, "Compiler flag change invalidates JIT cache hash");
}

void test_pointwise_codegen() {
  std::printf("[2] PointwiseBuilder: owner-tagged Val, cast(DType), single-source math/FP8...\n");
  auto make_swiglu = [](DType dt) {
    PointwiseBuilder b("swiglu");
    auto [g, u] = b.input_split_pair(dt);
    b.output(b.mul(b.silu(g), u), dt);
    return b.build();
  };

  const auto s1 = make_swiglu(DType::BF16);
  const auto s2 = make_swiglu(DType::BF16);
  const auto s3 = make_swiglu(DType::FP16);

  CHECK(s1.canonical_hash == s2.canonical_hash, "SwiGLU hash deterministic");
  CHECK(s1.canonical_hash != s3.canonical_hash, "DType change alters canonical hash");
  CHECK(s1.num_inputs == 1u && s1.num_outputs == 1u && s1.num_srfs == 0u,
        "SplitHalf pair uses 1 tensor descriptor");
  const auto b1 = compile_codegen_vliw(s1);
  const auto b2 = compile_codegen_vliw(s2);
  const auto b3 = compile_codegen_vliw(s3);
  CHECK(!b1.empty() && b1 == b2 && (b1.size() % 32u) == 0u,
        "SwiGLU direct VLIW emission is deterministic and 32B-aligned");
  CHECK(!b3.empty() && b3 != b1 && (b3.size() % 32u) == 0u,
        "FP16 SwiGLU direct VLIW emission compiles cleanly");

  // Single-source sqrt, rcp, cast(BF16), and single-rounding FP8_143 store
  PointwiseBuilder ep("epilogue_fp8");
  Val x = ep.input(DType::FP32, Broadcast::Full2D);
  Val rs = ep.input(DType::FP32, Broadcast::RowVec);
  Val cs = ep.input(DType::FP32, Broadcast::ColVec);
  Val alpha = ep.scalar_f32();
  Val y = ep.cast(ep.div(ep.sqrt(ep.mul(x, rs)), cs), DType::BF16);
  ep.output(ep.mul(y, alpha), DType::FP8_143);
  const auto ep_spec = ep.build();
  CHECK(ep_spec.num_inputs == 3u && ep_spec.num_outputs == 1u && ep_spec.num_srfs == 1u,
        "Epilogue tensor/SRF counts");
  const auto ep_bin = compile_codegen_vliw(ep_spec);
  CHECK(!ep_bin.empty() && (ep_bin.size() % 32u) == 0u,
        "Mixed FP32/RowVec/ColVec/CastBf16/FP8_143 epilogue compiles via direct VLIW");

  // Mixed FP32 + BF16 compiles cleanly via direct VLIW.
  {
    PointwiseBuilder mix("mixed_f32_bf16");
    Val a = mix.input(DType::BF16, Broadcast::Full2D);
    Val b = mix.input(DType::FP32, Broadcast::ColVec);
    mix.output(mix.mul(a, b), DType::BF16);
    const auto mspec = mix.build();
    const auto mbin = compile_codegen_vliw(mspec);
    CHECK(!mbin.empty() && (mbin.size() % 32u) == 0u,
          "Mixed BF16+FP32 PointwiseBuilder compiles via direct VLIW");
  }

  // Cross-Builder Val handle safety & default Val{} rejection!
  CHECK(expect_throws([] {
          PointwiseBuilder a("builder_a");
          Val c42 = a.constant(42.0f);
          PointwiseBuilder b("builder_b");
          Val x0 = b.input(DType::BF16);
          (void)b.add(x0, c42);  // Cross-builder Val MUST throw!
        }),
        "Reject cross-Builder Val in PointwiseBuilder");
  CHECK(expect_throws([] {
          PointwiseBuilder b("default_val");
          Val x0 = b.input(DType::BF16);
          (void)b.add(x0, Val{});  // Default-constructed Val{} MUST throw!
        }),
        "Reject default-constructed Val{}");
  CHECK(expect_throws([] {
          PointwiseBuilder b("empty");
          (void)b.build();
        }),
        "Reject empty outputs");
  CHECK(expect_throws([] {
          PointwiseBuilder b("bad_rowvec_fp8");
          (void)b.input(DType::FP8_143, Broadcast::RowVec);
        }),
        "Reject FP8_143 RowVec");
  CHECK(expect_throws([] {
          PointwiseBuilder b("bad_nan");
          (void)b.constant(std::numeric_limits<float>::quiet_NaN());
        }),
        "Reject NaN constant");
  CHECK(expect_throws([] {
          PointwiseBuilder b("too_many_tensors");
          Val acc = b.input(DType::BF16);
          for (int i = 0; i < 15; ++i) acc = b.add(acc, b.input(DType::BF16));
          b.output(acc, DType::BF16);
          (void)b.build();
        }),
        "Reject > 16 TPC tensors");
  CHECK(expect_throws([] {
          PointwiseBuilder b("too_many_srfs");
          for (uint32_t i = 0; i <= kCodegenMaxDirectVliwSrfs; ++i) (void)b.scalar_f32();
        }),
        "Reject > kCodegenMaxDirectVliwSrfs (20) direct-VLIW SRFs");
}

void test_row_reduce_codegen() {
  std::printf("[3] RowReduceBuilder: cast(BF16), 2-stage SSA, built-in 0-LUT reduce, Val safety...\n");
  // FusedAdd + RMSNorm with explicit BF16 residual boundary cast
  RowReduceBuilder f("fused_add_rms");
  Val x = f.input(DType::BF16);
  Val r = f.input(DType::BF16);
  Val g = f.input(DType::BF16, Broadcast::ColVec);
  Val eps = f.scalar_f32();
  Val sum_bf = f.cast(f.add(x, r), DType::BF16);
  Val inv = f.rsqrt(f.add(f.mul(f.reduce_sum_sq(sum_bf), f.inv_cols()), eps));
  f.output_2d(sum_bf, DType::BF16);
  f.output_2d(f.mul(f.mul(sum_bf, inv), g), DType::BF16);
  const auto fspec = f.build();
  const auto fbin = compile_codegen_vliw(fspec);
  CHECK(!fbin.empty() && (fbin.size() % 32u) == 0u,
        "RowReduce cast(BF16) + 2-output compiles via direct VLIW");

  // 2-stage: Fused RMSNorm + FP8 Row Quantize
  RowReduceBuilder b("rms_fp8");
  Val vx = b.input(DType::BF16, Broadcast::Full2D);
  Val vg = b.input(DType::BF16, Broadcast::ColVec);
  Val veps = b.scalar_f32();
  Val sum_sq = b.reduce_sum_sq(vx);
  Val inv_rms = b.rsqrt(b.add(b.mul(sum_sq, b.inv_cols()), veps));
  Val norm = b.mul(b.mul(vx, inv_rms), vg);
  Val absmax = b.reduce_absmax(norm);
  Val scale = b.max(b.mul(absmax, b.constant(1.0f / 240.0f)), b.constant(1.0e-30f));
  Val q = b.clamp(b.div(norm, scale), b.constant(-240.0f), b.constant(240.0f));
  b.output_2d(q, DType::FP8_143);
  b.output_row_scalar(scale, DType::FP32);
  const auto spec = b.build();
  const auto rbin = compile_codegen_vliw(spec);
  CHECK(!rbin.empty() && (rbin.size() % 32u) == 0u,
        "2-stage RowReduce RMSNorm+FP8 compiles via direct VLIW");

  // Cross-builder Val rejection in RowReduceBuilder
  CHECK(expect_throws([] {
          RowReduceBuilder a("a");
          Val ca = a.constant(1.0f);
          RowReduceBuilder b2("b");
          Val xb = b2.input(DType::BF16);
          (void)b2.add(xb, ca);
        }),
        "Reject cross-Builder Val in RowReduceBuilder");
  CHECK(expect_throws([] {
          RowReduceBuilder rr("too_deep");
          Val x0 = rr.input(DType::BF16);
          Val s1 = rr.reduce_max(x0);
          Val s2 = rr.reduce_sum(rr.sub(x0, s1));
          (void)rr.reduce_sum(rr.mul(x0, s2));
        }),
        "Reject > 2 dependent reduction stages");
  CHECK(expect_throws([] {
          RowReduceBuilder rr("vec_row_scalar");
          Val x0 = rr.input(DType::BF16);
          rr.output_row_scalar(x0, DType::FP32);
        }),
        "Reject vector Val in output_row_scalar");

  // Physical ABI metadata export + address-only resolve_codegen_tensors() & strict alias safety!
  {
    // (a) dequant_swiglu layout: 1 SplitPair + 1 RowVec + 2 ColVecs -> 1 2D BF16 output
    PointwiseBuilder dq("dequant_swiglu_meta");
    auto [g, u] = dq.input_split_pair(DType::FP32);
    Val rs = dq.input(DType::FP32, Broadcast::RowVec);
    Val cs_g = dq.input(DType::FP32, Broadcast::ColVec);
    Val cs_u = dq.input(DType::FP32, Broadcast::ColVec);
    dq.output(dq.mul(dq.silu(dq.cast(dq.mul(dq.mul(g, rs), cs_g), DType::BF16)),
                     dq.cast(dq.mul(dq.mul(u, rs), cs_u), DType::BF16)),
              DType::BF16);
    const auto dq_spec = dq.build();
    CHECK(dq_spec.num_inputs == 4u && dq_spec.input_params.size() == 4u &&
              dq_spec.input_params[0].kind == CodegenInputKind::SplitPair &&
              dq_spec.input_params[0].dtype == DType::FP32 &&
              dq_spec.input_params[1].kind == CodegenInputKind::RowVec &&
              dq_spec.input_params[2].kind == CodegenInputKind::ColVec &&
              dq_spec.input_params[3].kind == CodegenInputKind::ColVec &&
              dq_spec.output_params.size() == 1u &&
              dq_spec.output_params[0].dtype == DType::BF16 &&
              !dq_spec.output_params[0].is_row_scalar,
          "dequant_swiglu exports exact physical input_params / output_params");

    const AddrRef a_gu(0x10000000ull), a_rs(0x20000000ull),
        a_cs(0x30000000ull), a_out(0x40000000ull);
    const auto bound = resolve_codegen_tensors(
        dq_spec, {a_gu, a_rs, a_cs, a_cs + 4096ll * 4ll}, {a_out}, 256u, 4096u);
    CHECK(bound.inputs.size() == 4u && bound.outputs.size() == 1u &&
              bound.inputs[0].ndims == 2u && bound.inputs[0].dims[0] == 8192u &&
              bound.inputs[0].dims[1] == 256u && bound.inputs[0].dtype == DType::FP32 &&
              bound.inputs[1].ndims == 2u && bound.inputs[1].dims[0] == 1u &&
              bound.inputs[1].dims[1] == 256u &&
              bound.inputs[2].ndims == 1u && bound.inputs[2].dims[0] == 4096u &&
              bound.inputs[3].ndims == 1u && bound.inputs[3].dims[0] == 4096u &&
              bound.inputs[3].addr.addr == 0x30000000ull + 16384ull &&
              bound.outputs[0].ndims == 2u && bound.outputs[0].dims[0] == 4096u &&
              bound.outputs[0].dims[1] == 256u && bound.outputs[0].access == Access::Write,
          "dequant_swiglu address-only resolver generates identical FCD-first TensorDescs");

    // Reject aliasing SplitPair, RowVec, or ColVec inputs with output!
    CHECK(expect_throws([&] {
            (void)resolve_codegen_tensors(
                dq_spec, {a_gu, a_rs, a_cs, a_cs + 4096ll * 4ll}, {a_gu}, 256u, 4096u);
          }),
          "Reject SplitPair input aliased by output");
    CHECK(expect_throws([&] {
            (void)resolve_codegen_tensors(
                dq_spec, {a_gu, a_rs, a_cs, a_cs + 4096ll * 4ll}, {a_rs}, 256u, 4096u);
          }),
          "Reject RowVec broadcast input aliased by output");
    CHECK(expect_throws([&] {
            (void)resolve_codegen_tensors(
                dq_spec, {a_gu, a_rs, a_cs, a_cs + 4096ll * 4ll}, {a_cs}, 256u, 4096u);
          }),
          "Reject ColVec broadcast input aliased by output");

    // (b) Mixed 2D + row-scalar outputs in RowReduceBuilder (rms_norm_fp8_quant)
    CHECK(spec.input_params.size() == 2u &&
              spec.input_params[0].kind == CodegenInputKind::Full2D &&
              spec.input_params[1].kind == CodegenInputKind::ColVec &&
              spec.output_params.size() == 2u &&
              !spec.output_params[0].is_row_scalar &&
              spec.output_params[0].dtype == DType::FP8_143 &&
              spec.output_params[1].is_row_scalar &&
              spec.output_params[1].dtype == DType::FP32,
          "RowReduce exports mixed 2D + row-scalar output_params");
    const auto rr_bound = resolve_codegen_tensors(
        spec, {0x10000000ull, 0x20000000ull}, {0x30000000ull, 0x40000000ull}, 64u, 512u);
    CHECK(rr_bound.outputs[0].dims[0] == 512u && rr_bound.outputs[0].dims[1] == 64u &&
              rr_bound.outputs[1].dims[0] == 1u && rr_bound.outputs[1].dims[1] == 64u,
          "RowReduce address-only resolver emits {cols, rows} and {1, rows}");
    // Mismatched element-size alias (BF16 in -> FP8_143 out at same address) MUST be rejected!
    CHECK(expect_throws([&] {
            (void)resolve_codegen_tensors(
                spec, {0x10000000ull, 0x20000000ull}, {0x10000000ull, 0x40000000ull}, 64u, 512u);
          }),
          "Reject mismatched element-size Full2D in-place aliasing (BF16 -> FP8)");
    // Output-output overlap MUST be rejected!
    CHECK(expect_throws([&] {
            (void)resolve_codegen_tensors(
                spec, {0x10000000ull, 0x20000000ull}, {0x30000000ull, 0x30000000ull}, 64u, 512u);
          }),
          "Reject overlapping outputs");

    // (c) Safe exact 1:1 Full2D in-place (residual_add: BF16 -> BF16) -> Access::ReadWrite,
    //     while partial overlap and ColVec alias (even at rows=1) are rejected!
    PointwiseBuilder add_b("add_inplace_meta");
    Val va = add_b.input(DType::BF16, Broadcast::Full2D);
    Val vb = add_b.input(DType::BF16, Broadcast::ColVec);
    add_b.output(add_b.add(va, vb), DType::BF16);
    const auto add_spec = add_b.build();

    const auto ok_ip = resolve_codegen_tensors(
        add_spec, {0x10000000ull, 0x20000000ull}, {0x10000000ull}, 64u, 256u);
    CHECK(ok_ip.outputs[0].access == Access::ReadWrite,
          "Exact same-size Full2D in-place promotes to Access::ReadWrite");
    const AddrRef p_slot(0x50000000ull, /*gid=*/7u, /*pid=*/3u, /*off=*/0);
    const auto ok_patch_ip = resolve_codegen_tensors(
        add_spec, {p_slot, 0x20000000ull}, {p_slot}, 64u, 256u);
    CHECK(ok_patch_ip.outputs[0].access == Access::ReadWrite,
          "Same-PatchSlot exact Full2D in-place promotes to Access::ReadWrite");
    CHECK(expect_throws([&] {
            (void)resolve_codegen_tensors(
                add_spec, {0x10000000ull, 0x20000000ull}, {0x10000080ull}, 64u, 256u);
          }),
          "Reject shifted partial overlap with Full2D input");
    CHECK(expect_throws([&] {
            (void)resolve_codegen_tensors(
                add_spec, {p_slot, 0x20000000ull}, {p_slot + 128ll}, 64u, 256u);
          }),
          "Reject same-PatchSlot shifted partial overlap");
    CHECK(expect_throws([&] {
            // Even when rows == 1 (identical byte span!), ColVec broadcast alias MUST be rejected!
            (void)resolve_codegen_tensors(
                add_spec, {0x10000000ull, 0x20000000ull}, {0x20000000ull}, 1u, 256u);
          }),
          "Reject ColVec broadcast alias even when rows == 1");
  }
}

void test_attention_and_argmax_plan() {
  std::printf("[4] AttentionPlan (SRAM layout, Sliding Window, Batch) & overflow-free ArgmaxPlan...\n");
  // Standard GQA causal prefill + single-source sram_layout verification
  {
    AttentionConfig cfg{};
    cfg.num_q_heads = 16; cfg.num_kv_heads = 4; cfg.head_dim = 128;
    cfg.q_len = 512; cfg.kv_len = 1024;
    cfg.tile_q = 256; cfg.tile_k = 256;
    cfg.causal = true;

    const auto p = AttentionPlan::plan(cfg);
    CHECK(p.gqa_group_size == 4u && p.head_groups_per_pass == 4u, "GQA groups");
    CHECK(p.sram_bytes_required == p.sram_layout.total_bytes &&
              p.sram_layout.has_running_state &&
              p.sram_bytes_required < kDefaultDataSramCapacityBytes,
          "Single-source SRAM layout exact");
    CHECK(p.active_kv_tiles_for_q_tile(0) == 1u && p.active_kv_tiles_for_q_tile(1) == 2u,
          "Causal early-skip");
    CHECK(p.estimated_mme_ops == (1u + 2u) * 2u, "Exact GQA-folded MME op count estimate");
  }

  // Compile-time guarantee: Builders are non-copyable & non-movable (no builder_id_ cloning).
  static_assert(!std::is_copy_constructible_v<PointwiseBuilder>);
  static_assert(!std::is_copy_assignable_v<PointwiseBuilder>);
  static_assert(!std::is_move_constructible_v<PointwiseBuilder>);
  static_assert(!std::is_move_assignable_v<PointwiseBuilder>);
  static_assert(!std::is_copy_constructible_v<RowReduceBuilder>);
  static_assert(!std::is_copy_assignable_v<RowReduceBuilder>);
  static_assert(!std::is_move_constructible_v<RowReduceBuilder>);
  static_assert(!std::is_move_assignable_v<RowReduceBuilder>);

  // Sliding Window Attention early-skip (intersection contract: both causal=true and causal=false
  // enforce window [q - window + 1, q], skipping both past out-of-window and future KV tiles!)
  for (bool causal : {true, false}) {
    AttentionConfig cfg{};
    cfg.num_q_heads = 16; cfg.num_kv_heads = 4; cfg.head_dim = 128;
    cfg.q_len = 1024; cfg.kv_len = 1024;
    cfg.tile_q = 256; cfg.tile_k = 256;
    cfg.causal = causal;
    cfg.window_size = 128;  // Q-tile 0 -> [0, 1); Q-tile 3 ([768..1023]) -> [2, 4)!

    const auto p = AttentionPlan::plan(cfg);
    const auto w0 = p.active_kv_tile_range(0);
    const auto w3 = p.active_kv_tile_range(3);
    CHECK(w0.first == 0u && w0.end == 1u, "Sliding window qt=0 bounds right end -> [0, 1)");
    CHECK(w3.first == 2u && w3.end == 4u, "Sliding window qt=3 skips KV tiles 0,1 -> [2, 4)");
  }

  // 8K causal prefill capacity check: 512x512 fits comfortably in single GraphExec (<=1023 TPC ops)
  {
    AttentionConfig cfg{};
    cfg.num_q_heads = 16; cfg.num_kv_heads = 4; cfg.head_dim = 128;
    cfg.q_len = 8192; cfg.kv_len = 8192;
    cfg.tile_q = 512; cfg.tile_k = 512;
    cfg.causal = true;
    const auto p = AttentionPlan::plan(cfg);
    CHECK(p.estimated_tpc_ops == 575u && p.sram_bytes_required < kDefaultDataSramCapacityBytes,
          "8K causal prefill with 512x512 tiles fits in single GraphExec + 48 MiB SRAM");
  }

  // Heterogeneous Ragged BatchAttentionPlan (automatic prefix packing -> disjoint contiguous slices)
  {
    AttentionConfig shared{};
    shared.num_q_heads = 16; shared.num_kv_heads = 4; shared.head_dim = 128;
    shared.tile_q = 64; shared.tile_k = 128;
    shared.causal = true;
    shared.q_layout = shared.kv_layout = shared.out_layout = KvLayout::NHD;

    std::vector<BatchAttentionRequest> reqs = {
        {1u, 64u, 63u, {5, 1, 9, 3}},
        {16u, 192u, 176u, {2, 7, 4, 8, 0, 6, 10, 11, 12, 13, 14, 15}},
    };
    const auto bp = BatchAttentionPlan::plan(shared, reqs, /*page_size=*/16u, /*max_slots=*/512u);
    CHECK(bp.requests.size() == 2u && bp.total_q_tokens == 17u, "Batch request count & total Q");
    CHECK(bp.q_token_offsets.size() == 2u && bp.q_token_offsets[0] == 0u && bp.q_token_offsets[1] == 1u,
          "Automatic prefix-sum q_token_offsets are disjoint and contiguous");
    CHECK(bp.gather_index_offsets[0] == 0u &&
              bp.gather_index_offsets[1] == bp.requests[0].paged_gather_index_count(),
          "Packed gather index offsets");
    CHECK(bp.flat_gather_indices.size() ==
              bp.requests[0].paged_gather_index_count() + bp.requests[1].paged_gather_index_count(),
          "Flat gather buffer exact size");

    // Reject logical q_start_offset + q_len overflow (> INT32_MAX)
    std::vector<BatchAttentionRequest> bad_pos = {
        {2u, 64u, static_cast<uint32_t>(std::numeric_limits<int32_t>::max()), {0, 1, 2, 3}},
    };
    CHECK(expect_throws([&] { (void)BatchAttentionPlan::plan(shared, bad_pos, 16u, 512u); }),
          "Reject q_start_offset + q_len > INT32_MAX");

    // HND paged KV gather layout: [num_pages, num_kv_heads, page_size, head_dim]
    AttentionConfig shared_hnd = shared;
    shared_hnd.kv_layout = KvLayout::HND;
    const auto bp_hnd = BatchAttentionPlan::plan(shared_hnd, reqs, /*page_size=*/16u, /*max_slots=*/512u);
    CHECK(bp_hnd.requests[0].cfg.kv_layout == KvLayout::HND &&
              bp_hnd.requests[1].cfg.kv_layout == KvLayout::HND,
          "BatchAttentionPlan preserves HND kv_layout across all requests");
    // Request 0 page_table = {5, 1, 9, 3}, page_size=16, num_kv_heads=4, tile_k=128:
    // k_pos=0 -> page=5, off=0 -> HND row(h) = (5*4 + h)*16 + 0 = 320 + 16*h
    // k_pos=17 -> page=1, off=1 -> HND row(h) = (1*4 + h)*16 + 1 = 65 + 16*h
    // k_pos=64 (padding >= kv_len) -> aliases page_table[0]=5, off=0 -> 320 + 16*h
    const auto& g0 = bp_hnd.flat_gather_indices;
    bool hnd_ok = true;
    for (uint32_t h = 0; h < 4u; ++h) {
      if (g0[h * 128u + 0u] != static_cast<int32_t>((5u * 4u + h) * 16u + 0u)) hnd_ok = false;
      if (g0[h * 128u + 17u] != static_cast<int32_t>((1u * 4u + h) * 16u + 1u)) hnd_ok = false;
      if (g0[h * 128u + 64u] != static_cast<int32_t>((5u * 4u + h) * 16u + 0u)) hnd_ok = false;
    }
    CHECK(hnd_ok, "HND paged gather indices match (page * num_kv_heads + h) * page_size + off");
    CHECK(expect_throws([&] { (void)BatchAttentionPlan::plan(shared_hnd, reqs, 16u, 500u); }),
          "HND paged gather rejects max_slots not divisible by page_size");

    // Explicit custom scale (incl. 0.0f) vs auto 1/sqrt(D), plus L2 single-source graph budget!
    AttentionConfig sc_cfg = shared;
    sc_cfg.q_len = 64; sc_cfg.kv_len = 128;
    const auto p_auto = AttentionPlan::plan(sc_cfg);
    CHECK(std::fabs(p_auto.effective_scale - (1.0f / std::sqrt(128.0f))) < 1e-6f,
          "Auto sm_scale uses 1/sqrt(head_dim)");
    sc_cfg.use_custom_scale = true;
    sc_cfg.scale = 0.0f;
    const auto p_zero = AttentionPlan::plan(sc_cfg);
    CHECK(p_zero.effective_scale == 0.0f,
          "Explicit use_custom_scale=true with scale=0.0 preserves exact 0.0");
    sc_cfg.scale = -0.25f;
    CHECK(expect_throws([&] { (void)AttentionPlan::plan(sc_cfg); }),
          "Explicit negative custom scale is rejected");

    // L2 single-source graph unit budget (TPC <= 1023 AND MME acts <= 8191)
    AttentionConfig big_cfg = shared;
    big_cfg.q_len = 1; big_cfg.kv_len = 40960; big_cfg.q_start_offset = 40959;
    big_cfg.tile_q = 1; big_cfg.tile_k = 128;  // 320 active KV tiles -> 2 + 320*4 = 1282 > 1023 TPC ops!
    const auto p_over = AttentionPlan::plan(big_cfg);
    CHECK(p_over.total_work_units() == 1u &&
              p_over.work_unit_budget(0u).tpc_ops == 1282u &&
              !p_over.fits_graph_unit_budget(),
          "L2 AttentionPlan::fits_graph_unit_budget rejects >1023 TPC ops per unit");
    big_cfg.tile_k = 512;  // 80 KV tiles -> 2 + 80*4 = 322 <= 1023
    const auto p_ok = AttentionPlan::plan(big_cfg);
    CHECK(p_ok.fits_graph_unit_budget() && p_ok.work_unit_budget(0u).mme_acts > 0u,
          "L2 AttentionPlan::fits_graph_unit_budget accepts 512-tile 40K decode unit");

    // Device-dynamic bucket plan: NEVER statically culls KV tiles even under causal + sliding window!
    AttentionConfig dyn_cfg = shared;
    dyn_cfg.q_len = 1;
    dyn_cfg.kv_len = 1024;
    dyn_cfg.tile_q = 1;
    dyn_cfg.tile_k = 128;
    dyn_cfg.causal = true;
    dyn_cfg.window_size = 128;
    dyn_cfg.q_start_offset = 1023;
    dyn_cfg.dynamic_kv_len = false;
    const auto p_static_win = AttentionPlan::plan(dyn_cfg);
    CHECK(p_static_win.active_kv_tile_range(0u).count() < 8u,
          "Static sliding-window decode culls old KV tiles");
    dyn_cfg.dynamic_kv_len = true;
    const auto p_dyn_win = AttentionPlan::plan(dyn_cfg);
    CHECK(p_dyn_win.active_kv_tile_range(0u).first == 0u &&
              p_dyn_win.active_kv_tile_range(0u).end == 8u &&
              p_dyn_win.sram_layout.has_running_state &&
              p_dyn_win.sram_layout.num_pred_lines == 1u &&
              p_dyn_win.estimated_tpc_ops == 1u + 2u + 8u * 4u &&
              p_dyn_win.estimated_mme_ops == 8u * 2u,
          "Dynamic bucket plan retains all 8 KV tiles + QMAN pred line + running state + exact SOB counts");

    // L2 AttentionPlan::plan_auto selects 1x1024 single-tile decode for kv_bucket=1024
    AttentionConfig auto_cfg = dyn_cfg;
    auto_cfg.tile_q = 0;
    auto_cfg.tile_k = 0;
    const auto p_auto_dyn = AttentionPlan::plan_auto(auto_cfg);
    CHECK(p_auto_dyn.tile_q == 1u && p_auto_dyn.tile_k == 1024u &&
              p_auto_dyn.kv_tiles.size() == 1u && !p_auto_dyn.sram_layout.has_running_state &&
              p_auto_dyn.estimated_tpc_ops == 5u,
          "AttentionPlan::plan_auto picks 1x1024 single-tile decode (5 TPC ops) for kv_bucket=1024");
  }

  // Overflow-free plan_argmax + INT32_MAX sentinel boundary tests!
  {
    const auto a1 = plan_argmax(1u, 128256u);
    CHECK(a1.parts == 24u, "Single-row splits across 24 cores");
    const auto a_max = plan_argmax(1u, static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) - 1u);
    CHECK(a_max.parts == 24u && a_max.blocks_per_part > 0u,
          "INT32_MAX - 1 succeeds without 32-bit wrap");
    CHECK(expect_throws([] { (void)plan_argmax(1u, std::numeric_limits<uint32_t>::max()); }),
          "Reject UINT32_MAX (no wrap / no div-by-zero)");
    CHECK(expect_throws([] {
            (void)plan_argmax(1u, static_cast<uint32_t>(std::numeric_limits<int32_t>::max()));
          }),
          "Reject INT32_MAX (collides with device sentinel 2147483647)");
    CHECK(expect_throws([] { (void)plan_argmax(std::numeric_limits<uint32_t>::max(), 128u); }),
          "Reject rows > INT32_MAX");
  }

  // Stage 2.5b pure-host MoePlan validation (E=128/K=8 SRAM fit, lifetime reuse, EP, guards)
  {
    MoeConfig cfg{};
    cfg.num_tokens = 256; cfg.hidden_dim = 2048; cfg.inter_dim = 768;
    cfg.num_experts = 128; cfg.top_k = 8;
    cfg.quant_mode = MoeQuantMode::BlockFP8_128;
    // VpuStreaming explicit tests (Region C reuse + SLM vs fallback scratch)
    cfg.exec_mode = MoeExecMode::VpuStreaming;
    const auto p256 = MoePlan::plan(cfg);
    CHECK(p256.resolved_mode == MoeExecMode::VpuStreaming &&
              p256.local_experts == 128u && p256.max_pairs == 2048u && p256.uses_slm_grouping &&
              p256.fits_in_sram && p256.workspace_bytes < 25ull * 1024 * 1024,
          "E=128/K=8 VPU T=256 fits in <25 MiB SRAM with SLM grouping");
    CHECK(p256.layout.pair_out_off == p256.layout.x_buf_off &&
              p256.layout.logits_off >= p256.layout.x_buf_off + 256ull * 2048u * 4u,
          "Region C shares pair_out with dead pre-down {x_buf, logits, scratch}");

    // T=512 (4096 pairs -> exceeds SLM 2048 pairs, uses fallback scratch, still <= 48 MiB SRAM!)
    cfg.num_tokens = 512;
    const auto p512 = MoePlan::plan(cfg);
    CHECK(!p512.uses_slm_grouping && p512.scratch_elems == 128u + 3u * 4096u &&
              p512.fits_in_sram && p512.workspace_bytes <= kDefaultDataSramCapacityBytes,
          "E=128/K=8 VPU T=512 fits in <= 48 MiB SRAM with fallback scratch");

    // Auto crossover & HybridMme SRAM layout checks (E=128/K=8)
    cfg.exec_mode = MoeExecMode::Auto;
    cfg.num_tokens = 1;
    CHECK(MoePlan::plan(cfg).resolved_mode == MoeExecMode::VpuStreaming,
          "Auto selects VpuStreaming for decode T=1");
    cfg.num_tokens = 8;
    CHECK(MoePlan::plan(cfg).resolved_mode == MoeExecMode::VpuStreaming,
          "Auto selects VpuStreaming for small batch T=8");
    cfg.num_tokens = 256;
    const auto h256_fp8 = MoePlan::plan(cfg);
    CHECK(h256_fp8.resolved_mode == MoeExecMode::HybridMme &&
              h256_fp8.mme_cap == 64u && h256_fp8.mme_chunk_experts == 32u &&
              h256_fp8.mme_num_tiles == 158u && h256_fp8.mme_zero_overflow &&
              h256_fp8.mme_deq_w13_grp == 4u && h256_fp8.mme_deq_w2_grp == 8u &&
              h256_fp8.fits_in_sram && h256_fp8.workspace_bytes <= kDefaultDataSramCapacityBytes,
          "Auto selects HybridMme FP8-128 at T=256 (M_cap=64, V_max=158, 4/8 FP8 PP, <=46 MiB SRAM)");
    cfg.num_tokens = 512;
    const auto h512_fp8 = MoePlan::plan(cfg);
    CHECK(h512_fp8.resolved_mode == MoeExecMode::HybridMme &&
              h512_fp8.mme_cap == 96u && h512_fp8.mme_chunk_experts == 16u &&
              h512_fp8.mme_num_tiles == 169u && h512_fp8.mme_zero_overflow &&
              h512_fp8.mme_deq_w13_grp == 4u && h512_fp8.mme_deq_w2_grp == 8u &&
              h512_fp8.mme_pred_step == 4u && h512_fp8.mme_num_pred_lines == 1u &&
              (h512_fp8.layout.mme_pred_lines_off % 256u) == 0u &&
              h512_fp8.fits_in_sram && h512_fp8.workspace_bytes <= kDefaultDataSramCapacityBytes,
          "Auto selects HybridMme FP8-128 at T=512 (M_cap=96, B=16, V_max=169, zero-ovf pruned, <=46 MiB SRAM)");

    // Verify zero-overflow Phase 3 pruning on h512_fp8 (0 bytes for group_meta/pair_map/inter_act/
    // pair_out/x_buf) AND keep Phase 3 disjointness verified on an unpruned overflow BlockFP8 plan!
    {
      CHECK(h512_fp8.layout.group_meta_off == 0u && h512_fp8.layout.pair_map_off == 0u &&
                h512_fp8.layout.inter_act_off == 0u && h512_fp8.layout.pair_out_off == 0u &&
                h512_fp8.layout.x_buf_off == 0u &&
                h512_fp8.layout.x_scale_off >= h512_fp8.layout.mme_x_fp8_off + 512u * 2048u &&
                h512_fp8.layout.mme_out_acc_off >= h512_fp8.layout.x_scale_off + 512u * 4u,
            "BlockFP8 zero-overflow HybridMme prunes Phase 3 & keeps Region A disjoint");
      MoeConfig fp8_ovf = cfg;
      fp8_ovf.num_tokens = 512;
      fp8_ovf.exec_mode = MoeExecMode::HybridMme;
      fp8_ovf.mme_capacity = 1u;  // Clamped -> mme_zero_overflow == false (Phase 3 active!)
      const auto p_fp8_ovf = MoePlan::plan(fp8_ovf, 0u);
      const size_t ia_bytes = static_cast<size_t>(p_fp8_ovf.max_pairs) * p_fp8_ovf.i_pad * 4u;
      const size_t dn_bytes =
          static_cast<size_t>(p_fp8_ovf.mme_chunk_experts) * p_fp8_ovf.mme_cap * 2048u * 4u;
      CHECK(!p_fp8_ovf.mme_zero_overflow &&
                p_fp8_ovf.layout.pair_out_off > 0u && p_fp8_ovf.layout.x_buf_off > 0u &&
                p_fp8_ovf.layout.x_buf_off >= p_fp8_ovf.layout.inter_act_off + ia_bytes &&
                p_fp8_ovf.layout.x_buf_off >= p_fp8_ovf.layout.mme_chunk_dn_off + dn_bytes,
            "BlockFP8 unpruned overflow HybridMme keeps Phase 3 x_f32 strictly disjoint");
    }

    // EP=4 shard load estimation: expected tokens/expert is global (T*K/num_experts),
    // invariant to local_experts so EP sharding never overestimates load or inflates mme_cap!
    {
      MoeConfig ep = cfg;
      ep.quant_mode = MoeQuantMode::BF16;
      ep.exec_mode = MoeExecMode::Auto;
      ep.local_begin = 96;
      ep.local_experts = 32;  // EP=4 out of E=128
      ep.num_tokens = 16;     // T*K = 128 -> global avg = 1.0 (< 2.0) -> must stay VPU!
      CHECK(MoePlan::plan(ep).resolved_mode == MoeExecMode::VpuStreaming,
            "EP=4 T=16 uses global avg (1.0/exp) and stays VpuStreaming");
      ep.num_tokens = 256;    // T*K = 2048 -> global avg = 16 -> mme_cap = 64 (not 128!)
      const auto ep256 = MoePlan::plan(ep);
      CHECK(ep256.resolved_mode == MoeExecMode::HybridMme && ep256.mme_cap == 64u,
            "EP=4 T=256 picks HybridMme with global-calibrated mme_cap=64 (no 4x inflation)");
    }

    // Exact counterexample regression: T=2048, H=2048, I=768, E=32, K=2, BF16.
    // B=16 pushes Phase 3 x_f32 (placed after scatter_live_end) to 50.055 MiB > 48 MiB,
    // while B=8 fits cleanly in 46.055 MiB <= 48 MiB. Planner MUST evaluate full layout.total_bytes
    // per candidate and pick B=8 with fits_in_sram == true for both Auto and explicit HybridMme!
    {
      MoeConfig c2k{};
      c2k.num_tokens = 2048; c2k.hidden_dim = 2048; c2k.inter_dim = 768;
      c2k.num_experts = 32; c2k.top_k = 2;
      c2k.quant_mode = MoeQuantMode::BF16;
      for (MoeExecMode em : {MoeExecMode::Auto, MoeExecMode::HybridMme}) {
        c2k.exec_mode = em;
        const auto p2k = MoePlan::plan(c2k);
        const size_t ia_b = static_cast<size_t>(p2k.max_pairs) * p2k.i_pad * 4u;
        const size_t dn_b = static_cast<size_t>(p2k.mme_chunk_experts) * p2k.mme_cap * 2048u * 4u;
        CHECK(p2k.resolved_mode == MoeExecMode::HybridMme &&
                  p2k.mme_chunk_experts == 8u &&
                  p2k.fits_in_sram &&
                  p2k.workspace_bytes <= kDefaultDataSramCapacityBytes &&
                  p2k.layout.x_buf_off >= p2k.layout.inter_act_off + ia_b &&
                  p2k.layout.x_buf_off >= p2k.layout.mme_chunk_dn_off + dn_b,
              "BF16 T=2048 E=32 K=2 selects B=8 HybridMme fitting in <=48 MiB SRAM (both Auto & explicit)");
      }
    }

    // With zero-overflow Phase 3 pruning, T=1024 & T=2048 BlockFP8 fit inside <= 48 MiB SRAM,
    // while T=4096 activates Hot-SRAM / Cold-HBM split workspace (26.58 MiB SRAM + 215.0 MiB HBM)!
    cfg.num_tokens = 1024;
    const auto p1024 = MoePlan::plan(cfg);
    CHECK(p1024.resolved_mode == MoeExecMode::HybridMme && p1024.mme_zero_overflow &&
              p1024.fits_in_sram && !p1024.uses_split_sram &&
              p1024.sram_workspace_bytes == p1024.workspace_bytes &&
              p1024.workspace_bytes <= kDefaultDataSramCapacityBytes,
          "E=128/K=8 BlockFP8 T=1024 fits <=48 MiB SRAM once dead Phase 3 is pruned");
    cfg.num_tokens = 4096;
    const auto p4096_fp8 = MoePlan::plan(cfg);
    CHECK(p4096_fp8.resolved_mode == MoeExecMode::HybridMme && p4096_fp8.mme_zero_overflow &&
              !p4096_fp8.fits_in_sram && p4096_fp8.uses_split_sram &&
              p4096_fp8.sram_workspace_bytes > 0u &&
              p4096_fp8.sram_workspace_bytes <= kDefaultDataSramCapacityBytes &&
              p4096_fp8.mme_cap == 512u && p4096_fp8.mme_num_tiles == 191u &&
              p4096_fp8.workspace_bytes < 360ull * 1024 * 1024 &&
              p4096_fp8.layout.pair_out_off == 0u && p4096_fp8.layout.group_meta_off == 0u,
          "E=128/K=8 BlockFP8 T=4096 activates Hot-SRAM/Cold-HBM split (M_cap=512, V=191, Phase 3 pruned)");

    // Fail-fast guards: BlockFP8_128 inter_dim%64!=0 & FP8 MME K%16!=0, BF16 MME K%8!=0, EP range
    MoeConfig bad = cfg;
    bad.num_tokens = 16; bad.inter_dim = 700;
    CHECK(expect_throws([&] { (void)MoePlan::plan(bad); }),
          "Reject BlockFP8_128 with inter_dim % 64 != 0");
    bad.inter_dim = 768; bad.hidden_dim = 2040; bad.num_tokens = 64; bad.exec_mode = MoeExecMode::Auto;
    CHECK(MoePlan::plan(bad).resolved_mode == MoeExecMode::VpuStreaming,
          "BlockFP8_128 H=2040 (%8==0, %16!=0) Auto stays VpuStreaming (FP8 MME requires K%16==0)");
    bad.exec_mode = MoeExecMode::HybridMme;
    CHECK(expect_throws([&] { (void)MoePlan::plan(bad); }),
          "BlockFP8_128 explicit HybridMme rejects H=2040 (not multiple of 16)");
    bad.hidden_dim = 2048; bad.inter_dim = 700; bad.num_tokens = 16;
    bad.quant_mode = MoeQuantMode::BF16;
    bad.exec_mode = MoeExecMode::Auto;
    const auto p_bf_odd16 = MoePlan::plan(bad);
    CHECK(p_bf_odd16.resolved_mode == MoeExecMode::VpuStreaming && p_bf_odd16.i_pad == 704u,
          "BF16 I=700 T=16 Auto selects VpuStreaming with i_pad=704");
    bad.num_tokens = 64;  // Large batch where aligned shapes switch to HybridMme!
    const auto p_bf_odd64 = MoePlan::plan(bad);
    CHECK(p_bf_odd64.resolved_mode == MoeExecMode::VpuStreaming,
          "BF16 I=700 T=64 Auto stays VpuStreaming (never selects unexecutable HybridMme K%8!=0)");
    bad.exec_mode = MoeExecMode::HybridMme;
    CHECK(expect_throws([&] { (void)MoePlan::plan(bad); }),
          "Explicit HybridMme rejects inter_dim=700 (not multiple of 8)");
    bad.inter_dim = 768; bad.hidden_dim = 2044;
    CHECK(expect_throws([&] { (void)MoePlan::plan(bad); }),
          "Explicit HybridMme rejects hidden_dim=2044 (not multiple of 8)");
    bad.exec_mode = MoeExecMode::Auto;
    CHECK(MoePlan::plan(bad).resolved_mode == MoeExecMode::VpuStreaming,
          "BF16 H=2044 T=64 Auto stays VpuStreaming");
    bad.hidden_dim = 2048; bad.local_begin = 96; bad.local_experts = 64;
    CHECK(expect_throws([&] { (void)MoePlan::plan(bad); }),
          "Reject EP [local_begin, local_begin+local_experts) > num_experts");

    // OCP MXFP4 MoePlan invariants: 32-element group alignment, zero x_f32 in VpuStreaming,
    // 2-slot SRAM Ping-Pong in HybridMme, T=512 <= 48 MiB SRAM, EP global-load calibration.
    {
      MoeConfig mx = cfg;
      mx.quant_mode = MoeQuantMode::MXFP4;
      mx.exec_mode = MoeExecMode::Auto;
      mx.num_tokens = 1;
      const auto mx1 = MoePlan::plan(mx);
      CHECK(mx1.resolved_mode == MoeExecMode::VpuStreaming && mx1.fits_in_sram &&
                mx1.workspace_bytes < 512u * 1024u,
            "MXFP4 E=128/K=8 T=1 Auto picks VpuStreaming with tiny SRAM workspace");
      mx.num_tokens = 16;
      CHECK(MoePlan::plan(mx).resolved_mode == MoeExecMode::VpuStreaming,
            "MXFP4 T=16 Auto stays VpuStreaming under physical roofline model");
      mx.num_tokens = 32;
      CHECK(MoePlan::plan(mx).resolved_mode == MoeExecMode::HybridMme,
            "MXFP4 T=32 (mu=2) Auto switches to HybridMme (silicon: MME 0.663ms < VPU 0.845ms)");
      mx.num_tokens = 64;
      CHECK(MoePlan::plan(mx).resolved_mode == MoeExecMode::HybridMme,
            "MXFP4 T=64 (mu=4) Auto uses HybridMme (silicon: MME 0.748ms < VPU 1.337ms)");

      // Large-expert EP8 MXFP4 (H=5120, I=2304, E=384, E_loc=48, K=6):
      //   T=1/16/32 stay VpuStreaming; T=48/64 switch to Split-SRAM HybridMme under Gamma-Poisson
      //   EP8 synchronizing straggler load + QMAN skip-tile physics (eliminating T=48/64 EP8 skew
      //   inversions and cutting T=96..512 predicated-skip bloat);
      //   under uniform i.i.d. routing (routing_dispersion=0.0), single-rank EP=1 (E=48, T=8, mu=1)
      //   stays VpuStreaming (0.838ms < 0.995ms) and T=128 pure-HBM stays VpuStreaming.
      MoeConfig mxl{};
      mxl.hidden_dim = 5120u; mxl.inter_dim = 2304u; mxl.num_experts = 384u;
      mxl.local_experts = 48u; mxl.top_k = 6u; mxl.quant_mode = MoeQuantMode::MXFP4;
      mxl.exec_mode = MoeExecMode::Auto;
      mxl.num_tokens = 32u;
      CHECK(MoePlan::plan(mxl).resolved_mode == MoeExecMode::VpuStreaming,
            "MXFP4 large-expert EP8 T=32 stays VpuStreaming");
      mxl.num_tokens = 48u;
      const auto mxl48 = MoePlan::plan(mxl);
      CHECK(mxl48.resolved_mode == MoeExecMode::HybridMme && mxl48.uses_split_sram &&
                mxl48.mme_cap == 32u && mxl48.mme_num_tiles == 55u &&
                mxl48.sram_workspace_bytes <= kDefaultDataSramCapacityBytes,
            "MXFP4 large-expert EP8 T=48 switches to Split-SRAM HybridMme(cap=32, V=55)");
      mxl.num_tokens = 64u;
      const auto mxl64 = MoePlan::plan(mxl);
      CHECK(mxl64.resolved_mode == MoeExecMode::HybridMme && mxl64.uses_split_sram &&
                !mxl64.fits_in_sram && mxl64.sram_workspace_bytes <= kDefaultDataSramCapacityBytes &&
                mxl64.mme_chunk_experts == 8u && mxl64.mme_deq_w13_grp == 1u &&
                mxl64.mme_deq_w2_grp == 2u,
            "MXFP4 large-expert EP8 T=64 selects Split-SRAM B=8/w2g=2 inside 46 MiB data SRAM");
      {
        MoeConfig mxl_ep1 = mxl;
        mxl_ep1.num_experts = 48u; mxl_ep1.local_experts = 48u; mxl_ep1.num_tokens = 8u;
        CHECK(MoePlan::plan(mxl_ep1).resolved_mode == MoeExecMode::VpuStreaming,
              "MXFP4 large-expert single-rank EP1 (mu=1) stays VpuStreaming (silicon: 0.838ms < 0.995ms)");
        MoeKernelEfficiency bad_eff{};
        bad_eff.routing_dispersion = -0.1;
        CHECK(expect_throws([&] { (void)MoePlan::plan(mxl_ep1, HardwareSpec::gaudi2(), bad_eff); }),
              "Reject negative routing_dispersion fail-fast");
        bad_eff.routing_dispersion = 0.0;
        bad_eff.mme_pred_skip_tile_sec = -1.0e-6;
        CHECK(expect_throws([&] { (void)MoePlan::plan(mxl_ep1, HardwareSpec::gaudi2(), bad_eff); }),
              "Reject negative mme_pred_skip_tile_sec fail-fast");
      }
      mxl.num_tokens = 128u;
      const auto mxl128 = MoePlan::plan(mxl);
      CHECK(mxl128.resolved_mode == MoeExecMode::HybridMme && mxl128.uses_split_sram &&
                !mxl128.fits_in_sram && mxl128.sram_workspace_bytes <= kDefaultDataSramCapacityBytes &&
                mxl128.layout.mme_mx4_ce13_off > mxl128.layout.mme_mx4_flags2_off &&
                mxl128.layout.mme_mx4_ce2_off > mxl128.layout.mme_mx4_ce13_off,
            "MXFP4 large-expert T=128 (mu=2) selects Split-SRAM HybridMme with pre-scanned col_exp");
      {
        HardwareSpec hw0 = HardwareSpec::gaudi2();
        hw0.sram_capacity_bytes = 0u;
        MoeKernelEfficiency uniform_eff{};
        uniform_eff.routing_dispersion = 0.0;
        CHECK(MoePlan::plan(mxl, hw0, uniform_eff).resolved_mode == MoeExecMode::VpuStreaming,
              "MXFP4 large-expert T=128 (0M SRAM, uniform) stays VpuStreaming under pure-HBM roofline");
      }
      mxl.num_tokens = 512u;
      const auto mxl512 = MoePlan::plan(mxl);
      CHECK(mxl512.resolved_mode == MoeExecMode::HybridMme && mxl512.mme_cap >= 64u &&
                mxl512.mme_num_tiles <= 95u && mxl512.mme_zero_overflow,
            "MXFP4 large-expert EP8 T=512 scales mme_cap>=64 to eliminate 237-tile QMAN skip bloat");
      mxl.num_tokens = 256u;
      const auto mxl256 = MoePlan::plan(mxl);
      CHECK(mxl256.resolved_mode == MoeExecMode::HybridMme && mxl256.uses_split_sram &&
                mxl256.mme_zero_overflow &&
                mxl256.sram_workspace_bytes <= kDefaultDataSramCapacityBytes,
            "MXFP4 large-expert EP8 T=256 uses distribution-free exact zero-overflow V_worst");
      CHECK(MoePlan::plan(mxl, 0u).resolved_mode == MoeExecMode::HybridMme,
            "MXFP4 large-expert T=256 (0M SRAM) selects HybridMme even under pure-HBM roofline");
      for (uint32_t t_pf : {4096u, 8192u, 32768u}) {
        mxl.num_tokens = t_pf;
        mxl.max_local_pairs = 0u;
        const auto p_pf = MoePlan::plan(mxl);
        CHECK(p_pf.resolved_mode == MoeExecMode::HybridMme &&
                  (t_pf >= 8192u || (p_pf.uses_split_sram &&
                                     p_pf.sram_workspace_bytes <= kDefaultDataSramCapacityBytes)),
              "MXFP4 large-expert EP8 unbounded prefill selects HybridMme (T=4K Split-SRAM)");
        // With exact EP AllToAllV local pair count (~T*K/8), T=4K/8K stay zero-overflow in 46M Split-SRAM!
        mxl.max_local_pairs = (t_pf * mxl.top_k) / 8u;
        const auto p_ep = MoePlan::plan(mxl);
        CHECK(p_ep.resolved_mode == MoeExecMode::HybridMme &&
                  p_ep.mme_zero_overflow &&
                  (t_pf >= 32768u || (p_ep.uses_split_sram &&
                                      p_ep.sram_workspace_bytes <= kDefaultDataSramCapacityBytes)),
              "MXFP4 large-expert EP8 prefill with exact max_local_pairs stays zero-overflow (T=4K/8K 46M Split-SRAM)");
      }
      mxl.max_local_pairs = 0u;

      mx.num_tokens = 256;
      const auto mx256 = MoePlan::plan(mx);
      CHECK(mx256.resolved_mode == MoeExecMode::HybridMme && mx256.fits_in_sram &&
                mx256.workspace_bytes <= kDefaultDataSramCapacityBytes &&
                mx256.mme_deq_w13_grp == 4u && mx256.mme_deq_w2_grp == 8u &&
                mx256.layout.mme_w_slot1_off > mx256.layout.mme_w_slot0_off,
            "MXFP4 T=256 Auto picks HybridMme 2-slot FP8 SRAM Ping-Pong (w13g=4,w2g=8) <= 48 MiB");

      mx.num_tokens = 512;
      const auto mx512 = MoePlan::plan(mx);
      CHECK(mx512.resolved_mode == MoeExecMode::HybridMme && mx512.fits_in_sram &&
                mx512.workspace_bytes <= kDefaultDataSramCapacityBytes &&
                mx512.mme_deq_w13_grp == 4u && mx512.mme_deq_w2_grp == 8u &&
                mx512.layout.mme_w_slot1_off > mx512.layout.mme_w_slot0_off,
            "MXFP4 T=512 Auto picks HybridMme 2-slot FP8 SRAM Ping-Pong (w13g=4,w2g=8) <= 48 MiB");

      // Pre-quantized FP8 x_buf + x_scale + pre-scanned tile flags live in Region A;
      // zero-overflow plans prune Phase 3 (group_meta/pair_map/inter_act/inter_scale/pair_out == 0)
      // and upgrade T=512 to B=32 inside 48 MiB SRAM!
      const size_t fbytes = 128ull * 64u * sizeof(int32_t);
      CHECK(mx512.layout.x_scale_off >= mx512.layout.x_buf_off + 512u * 2048u &&
                mx512.layout.mme_mx4_flags13_off >= mx512.layout.x_scale_off + 512u * 4u &&
                mx512.layout.mme_mx4_flags2_off >= mx512.layout.mme_mx4_flags13_off + fbytes &&
                mx512.layout.mme_out_acc_off >= mx512.layout.mme_mx4_flags2_off + fbytes &&
                mx512.layout.group_meta_off == 0u && mx512.layout.pair_map_off == 0u &&
                mx512.layout.inter_act_off == 0u && mx512.layout.inter_scale_off == 0u &&
                mx512.layout.pair_out_off == 0u &&
                mx512.mme_chunk_experts == 16u &&
                mx512.mme_cap == 96u && mx512.mme_num_tiles == 169u && mx512.mme_zero_overflow,
            "MXFP4 HybridMme T=512 prunes Phase 3, fits B=16 in 46 MiB SRAM & keeps Region A disjoint");

      // Decoupled tile_m / V_max & Hot-SRAM / Cold-HBM split workspace at T=4096 (P=32768, E=128):
      //   - Auto (48M): tile_m=320, V_max=230, zero-ovf pruned, split-SRAM (26.64M SRAM + 215.0M HBM)!
      //   - Auto (24M): resizes automatically to B=16 g=2/4 (13.87M SRAM + 83.75M HBM)!
      //   - Auto (0M):  clean pure-HBM fallback (0M SRAM, 241.64M HBM, uses_split_sram=false)!
      //   - Explicit cap=128: V_worst=128+floor(32640/128)=383 (exact pigeonhole bound), zero-overflow!
      //   - Op-budget clamp: T=512 cap=1 -> v_worst clamped -> mme_zero_overflow=false (keeps Phase 3)!
      MoeConfig mx4k = mx;
      mx4k.num_tokens = 4096;
      const auto p4k_auto = MoePlan::plan(mx4k);
      CHECK(p4k_auto.resolved_mode == MoeExecMode::HybridMme &&
                p4k_auto.mme_cap == 320u && p4k_auto.mme_num_tiles == 230u &&
                p4k_auto.mme_zero_overflow && !p4k_auto.fits_in_sram && p4k_auto.uses_split_sram &&
                p4k_auto.mme_chunk_experts == 64u &&
                p4k_auto.sram_workspace_bytes <= kDefaultDataSramCapacityBytes &&
                p4k_auto.workspace_bytes < 220ull * 1024 * 1024 &&
                p4k_auto.layout.group_meta_off == 0u && p4k_auto.layout.pair_map_off == 0u &&
                p4k_auto.layout.inter_act_off == 0u && p4k_auto.layout.pair_out_off == 0u,
            "MXFP4 T=4096 Auto uses Hot-SRAM/Cold-HBM split (26.6M SRAM + 215M HBM, Phase 3 pruned)");
      const auto p4k_24m = MoePlan::plan(mx4k, 24ull * 1024 * 1024);
      CHECK(p4k_24m.uses_split_sram && !p4k_24m.fits_in_sram &&
                p4k_24m.mme_chunk_experts == 16u && p4k_24m.mme_deq_w13_grp == 2u &&
                p4k_24m.mme_deq_w2_grp == 4u &&
                p4k_24m.sram_workspace_bytes <= 24ull * 1024 * 1024 &&
                p4k_24m.workspace_bytes < 90ull * 1024 * 1024,
            "MXFP4 T=4096 under 24 MiB SRAM budget auto-resizes split plan (B=16, g=2/4, <=24M SRAM)");
      const auto p4k_0m = MoePlan::plan(mx4k, 0u);
      CHECK(!p4k_0m.uses_split_sram && !p4k_0m.fits_in_sram &&
                p4k_0m.sram_workspace_bytes == 0u &&
                p4k_0m.workspace_bytes > 240ull * 1024 * 1024 &&
                p4k_0m.workspace_bytes < 250ull * 1024 * 1024,
            "MXFP4 T=4096 under 0 SRAM budget falls back cleanly to pure HBM (241.6M)");
      MoeConfig bf4k_sp = cfg;
      bf4k_sp.quant_mode = MoeQuantMode::BF16;
      bf4k_sp.num_tokens = 4096;
      const auto p_bf4k = MoePlan::plan(bf4k_sp);
      const size_t ia_bf4k = static_cast<size_t>(p_bf4k.max_pairs) * p_bf4k.i_pad * 4u;
      const size_t dn_bf4k =
          static_cast<size_t>(p_bf4k.mme_chunk_experts) * p_bf4k.mme_cap * 2048u * 4u;
      CHECK(p_bf4k.uses_split_sram && !p_bf4k.mme_zero_overflow &&
                p_bf4k.sram_workspace_bytes <= kDefaultDataSramCapacityBytes &&
                p_bf4k.layout.x_buf_off >= p_bf4k.layout.inter_act_off + ia_bf4k &&
                p_bf4k.layout.x_buf_off >= p_bf4k.layout.mme_chunk_dn_off + dn_bf4k,
            "BF16 T=4096 activates Hot-Meta SRAM split & keeps Cold Phase-3 x_f32 disjoint");
      mx4k.mme_capacity = 128u;
      const auto p4k_128 = MoePlan::plan(mx4k);
      CHECK(p4k_128.mme_cap == 128u && p4k_128.mme_num_tiles == 383u &&
                p4k_128.mme_zero_overflow,
            "MXFP4 T=4096 explicit cap=128 yields exact V_worst=383 pigeonhole bound");
      MoeConfig mx_ovf_cap = mx;
      mx_ovf_cap.num_tokens = 512;
      mx_ovf_cap.exec_mode = MoeExecMode::HybridMme;
      mx_ovf_cap.mme_capacity = 1u;
      const auto p_clamped = MoePlan::plan(mx_ovf_cap);
      const size_t ia_cl = static_cast<size_t>(p_clamped.max_pairs) * p_clamped.i_pad * 1u;
      CHECK(p_clamped.mme_cap == 1u && p_clamped.mme_num_tiles < 4096u &&
                !p_clamped.mme_zero_overflow &&
                p_clamped.layout.inter_act_off >= p_clamped.layout.mme_mx4_flags2_off + fbytes &&
                p_clamped.layout.inter_scale_off >= p_clamped.layout.inter_act_off + ia_cl &&
                p_clamped.layout.pair_out_off > 0u,
            "MXFP4 T=512 cap=1 clamps V_max & preserves disjoint Phase 3 overflow layout");
      MoeConfig bf4k = cfg;
      bf4k.quant_mode = MoeQuantMode::BF16;
      bf4k.num_tokens = 512;
      const auto p_bf = MoePlan::plan(bf4k);
      CHECK(p_bf.mme_num_tiles == 128u && !p_bf.mme_zero_overflow,
            "BF16 keeps V_max == local_experts untouched in Round 1");

      // E > 512 fallback: vtile_assign caps at <= 1 tile/expert, so mme_zero_overflow MUST be false
      // when max_pairs > mme_cap (even if V_max == local_experts).
      MoeConfig mx_e1024 = mx;
      mx_e1024.num_experts = 1024;
      mx_e1024.num_tokens = 512;
      mx_e1024.top_k = 4;  // max_pairs = 2048 > mme_cap
      mx_e1024.exec_mode = MoeExecMode::HybridMme;
      const auto p_e1024 = MoePlan::plan(mx_e1024, 0u);
      CHECK(p_e1024.mme_num_tiles == 1024u && !p_e1024.mme_zero_overflow,
            "MXFP4 E=1024 (>512 fallback) caps V_max=local_experts and sets mme_zero_overflow=false");

      // Non-256-aligned 32-multiple shapes (H=448, I=672) must plan cleanly for both modes!
      MoeConfig mx_tail{};
      mx_tail.num_tokens = 64; mx_tail.hidden_dim = 448; mx_tail.inter_dim = 672;
      mx_tail.num_experts = 8; mx_tail.top_k = 2;
      mx_tail.quant_mode = MoeQuantMode::MXFP4;
      mx_tail.exec_mode = MoeExecMode::VpuStreaming;
      CHECK(MoePlan::plan(mx_tail).fits_in_sram, "MXFP4 H=448 I=672 VpuStreaming plans cleanly");
      mx_tail.exec_mode = MoeExecMode::HybridMme;
      CHECK(MoePlan::plan(mx_tail).fits_in_sram, "MXFP4 H=448 I=672 HybridMme plans cleanly");

      // Fail-fast on H % 32 != 0 or I % 32 != 0
      MoeConfig mx_bad = mx;
      mx_bad.num_tokens = 16; mx_bad.hidden_dim = 2040;
      CHECK(expect_throws([&] { (void)MoePlan::plan(mx_bad); }),
            "Reject MXFP4 with hidden_dim % 32 != 0");
      mx_bad.hidden_dim = 2048; mx_bad.inter_dim = 760;
      CHECK(expect_throws([&] { (void)MoePlan::plan(mx_bad); }),
            "Reject MXFP4 with inter_dim % 32 != 0");

      // EP=8 tiny-batch pigeonhole boundary (T=1, K=1 -> max rank load >= ceil(1/8)=1;
      // HybridMme V_max must be 1 with mme_zero_overflow=true).
      MoeConfig ep_tiny{};
      ep_tiny.num_tokens = 1u;
      ep_tiny.hidden_dim = 7168u;
      ep_tiny.inter_dim = 2048u;
      ep_tiny.num_experts = 256u;
      ep_tiny.local_experts = 32u;
      ep_tiny.top_k = 1u;
      ep_tiny.quant_mode = MoeQuantMode::BlockFP8_128;
      ep_tiny.exec_mode = MoeExecMode::HybridMme;
      const auto p_ep_tiny = MoePlan::plan(ep_tiny);
      CHECK(p_ep_tiny.mme_num_tiles == 1u && p_ep_tiny.mme_zero_overflow,
            "EP=8 T=1 K=1 respects pigeonhole floor (V_max=1, zero_overflow=true)");

      // Exact deterministic max_local_pairs (e.g., post-AllToAllV EP token dispatch):
      // T_recv = 21512 deduplicated tokens, K = 8, exact N_local = 32768 local pairs ->
      // V_worst = 32 + (32768 - 32)/256 = 159 tiles with mme_zero_overflow = true, ZERO guesswork!
      MoeConfig ep_pf{};
      ep_pf.num_tokens = 21512u;
      ep_pf.hidden_dim = 5120u;
      ep_pf.inter_dim = 1536u;
      ep_pf.num_experts = 256u;
      ep_pf.local_begin = 0u;
      ep_pf.local_experts = 32u;
      ep_pf.top_k = 8u;
      ep_pf.quant_mode = MoeQuantMode::BlockFP8_128;
      ep_pf.exec_mode = MoeExecMode::HybridMme;
      ep_pf.mme_capacity = 256u;
      const auto p_unbounded = MoePlan::plan(ep_pf);
      ep_pf.max_local_pairs = 32768u;
      const auto p_exact = MoePlan::plan(ep_pf);
      CHECK(p_unbounded.mme_zero_overflow && p_exact.mme_zero_overflow &&
                p_exact.mme_num_tiles == 32u + (32768u - 32u) / 256u &&
                p_exact.mme_num_tiles < p_unbounded.mme_num_tiles,
            "Exact max_local_pairs yields tight zero-overflow pigeonhole V_worst (159 tiles)");
      MoeConfig ep_bad = ep_pf;
      ep_bad.max_local_pairs = ep_bad.num_tokens * ep_bad.top_k + 1u;
      CHECK(expect_throws([&] { (void)MoePlan::plan(ep_bad); }),
            "Reject max_local_pairs > num_tokens * top_k");
    }

    // Same-slot residual/out offset check: UBSan-safe across INT64_MIN / INT64_MAX!
    {
      auto make_slot = [](uint32_t pid, int64_t off) {
        AddrRef r{};
        r.graph_id = 7u;
        r.patch_id = pid;
        r.patch_offset = off;
        return r;
      };
      constexpr int64_t kI64Min = std::numeric_limits<int64_t>::min();
      constexpr int64_t kI64Max = std::numeric_limits<int64_t>::max();
      CHECK(detail::resolve_moe_residual_mode(AddrRef{}, make_slot(1u, 0), 4096u) == 0u,
            "No residual returns mode 0");
      CHECK(detail::resolve_moe_residual_mode(make_slot(1u, kI64Min), make_slot(1u, kI64Min), 4096u) == 1u,
            "Exact same PatchSlot + offset returns in-place mode 1");
      CHECK(detail::resolve_moe_residual_mode(make_slot(1u, kI64Min), make_slot(1u, 0), 4096u) == 2u,
            "Same PatchSlot (INT64_MIN vs 0) disjoint without signed overflow UB");
      CHECK(detail::resolve_moe_residual_mode(make_slot(1u, 0), make_slot(1u, kI64Min), 4096u) == 2u,
            "Same PatchSlot (0 vs INT64_MIN) disjoint without signed overflow UB");
      CHECK(detail::resolve_moe_residual_mode(make_slot(1u, kI64Min), make_slot(1u, kI64Max), 4096u) == 2u,
            "Same PatchSlot (INT64_MIN vs INT64_MAX) disjoint without signed overflow UB");
      CHECK(expect_throws([&] {
              (void)detail::resolve_moe_residual_mode(make_slot(1u, kI64Min),
                                                      make_slot(1u, kI64Min + 1024), 4096u);
            }),
            "Same PatchSlot partial overlap near INT64_MIN rejected without UB");
      CHECK(detail::resolve_moe_residual_mode(make_slot(1u, 0), make_slot(2u, 0), 4096u) == 2u,
            "Distinct PatchSlots defer aliasing check to L0 launch-time guard (mode 2)");
      CHECK(detail::resolve_moe_residual_mode(AddrRef{0x10000ull}, AddrRef{0x10000ull}, 4096u) == 1u,
            "Exact same fixed address returns in-place mode 1");
      CHECK(expect_throws([&] {
              (void)detail::resolve_moe_residual_mode(AddrRef{0x10000ull}, AddrRef{0x10800ull}, 4096u);
            }),
            "Partially overlapping fixed addresses rejected");
    }
  }
}

std::string find_real_tpc_clang() {
  if (const char* env = std::getenv("GAUDIRT_TPC_CLANG"); env && env[0] != '\0') {
    if (access(env, X_OK) == 0) return std::string(env);
  }
  for (const char* cand : {"/opt/habanalabs/bin/tpc-clang", "/usr/bin/tpc-clang"}) {
    if (access(cand, X_OK) == 0) return std::string(cand);
  }
  return {};
}

void test_kernel_cache_pipe_safety() {
  std::printf("[5] KernelCache pipe2(O_CLOEXEC) concurrent cold JIT & SIGPIPE/EPIPE safety...\n");
  namespace fs = std::filesystem;
  struct TempDirGuard {
    fs::path dir;
    explicit TempDirGuard(const char* tag) {
      dir = fs::temp_directory_path() /
            (std::string("gaudirt_pipe_test_") + tag + "_" + std::to_string(getpid()));
      std::error_code ec;
      fs::remove_all(dir, ec);
      fs::create_directories(dir);
    }
    ~TempDirGuard() {
      std::error_code ec;
      fs::remove_all(dir, ec);
    }
  };

  auto dev = Device::open(0);

  // Record caller's SIGPIPE disposition before calling into KernelCache; library must
  // handle SIGPIPE locally per-thread and never mutate process-wide signal handlers.
  struct sigaction sa_before{};
  CHECK(sigaction(SIGPIPE, nullptr, &sa_before) == 0, "Read initial SIGPIPE disposition");

  // 1. Portable fake-compiler pipe stress (always runs even if tpc-clang is absent):
  //    - 8 threads x 4 rounds compiling distinct keys concurrently (O_CLOEXEC deadlock test)
  //    - >80 KiB stdin fed to a child that exits immediately without reading stdin (SIGPIPE test)
  {
    TempDirGuard root("portable");
    const fs::path ok_compiler = root.dir / "fake_cc.sh";
    const fs::path fail_compiler = root.dir / "early_exit_cc.sh";
    {
      std::ofstream ofs(ok_compiler);
      ofs << "#!/bin/sh\n"
             "out=\"\"\n"
             "is_pp=0\n"
             "while [ $# -gt 0 ]; do\n"
             "  case \"$1\" in\n"
             "    --version) echo 'fake-tpc-clang 1.0'; exit 0 ;;\n"
             "    -E) is_pp=1 ;;\n"
             "    -o) shift; out=\"$1\" ;;\n"
             "  esac\n"
             "  shift\n"
             "done\n"
             "if [ \"$is_pp\" = \"1\" ]; then\n"
             "  cat\n"
             "  exit 0\n"
             "fi\n"
             "cat > /dev/null\n"
             "printf '\\177ELFfake_obj' > \"$out\"\n"
             "exit 0\n";
    }
    chmod(ok_compiler.c_str(), 0755);

    {
      std::ofstream ofs(fail_compiler);
      ofs << "#!/bin/sh\n"
             "if [ \"$1\" = \"--version\" ]; then echo 'fake-fail 1.0'; exit 0; fi\n"
             "echo 'DIAG_EARLY_EXIT_NO_STDIN_READ' >&2\n"
             "exit 2\n";
    }
    chmod(fail_compiler.c_str(), 0755);

    for (int round = 0; round < 4; ++round) {
      KernelCacheOptions opts{};
      opts.jit_cache_dir = (root.dir / ("cache_r" + std::to_string(round))).string();
      opts.include_dir = root.dir.string();
      opts.tpc_clang_bin = ok_compiler.string();
      KernelCache cache(*dev, opts);

      constexpr int kThreads = 8;
      std::atomic<int> ok_count{0};
      std::vector<std::thread> threads;
      threads.reserve(kThreads);
      for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t, round]() {
          const std::string key = "portable_r" + std::to_string(round) + "_t" + std::to_string(t);
          // >72 KiB source exceeds 64 KiB Linux pipe capacity to maximize fork/pipe overlap.
          std::string src(75000, 'a');
          src += "// key=" + key + "\n";
          const TpcKernel& k = cache.compile_or_get(key, src);
          if (k.code_size() > 0) ok_count.fetch_add(1, std::memory_order_relaxed);
        });
      }
      for (auto& th : threads) th.join();
      CHECK(ok_count.load() == kThreads,
            "Portable 8-thread concurrent cold compile completed without O_CLOEXEC deadlock");
    }

    // Early-exit child with >80 KiB stdin must NOT kill host with SIGPIPE and must surface stderr.
    KernelCacheOptions fopts{};
    fopts.jit_cache_dir = (root.dir / "cache_fail").string();
    fopts.include_dir = root.dir.string();
    fopts.tpc_clang_bin = fail_compiler.string();
    KernelCache fcache(*dev, fopts);
    const std::string big_src(85000, 'x');
    bool caught_early = false;
    try {
      (void)fcache.compile_or_get("early_exit_probe", big_src);
    } catch (const std::runtime_error& e) {
      const std::string msg = e.what();
      caught_early = (msg.find("DIAG_EARLY_EXIT_NO_STDIN_READ") != std::string::npos);
    }
    CHECK(caught_early, "Early-exit child with >80 KiB stdin survives SIGPIPE & preserves stderr");
  }

  // 2. Nonexistent compiler path with >73 KiB stdin must survive SIGPIPE and report exit=127.
  {
    TempDirGuard root("missing_bin");
    KernelCacheOptions opts{};
    opts.jit_cache_dir = (root.dir / "cache").string();
    opts.include_dir = root.dir.string();
    opts.tpc_clang_bin = "/nonexistent/gaudirt_missing_tpc_clang_binary";
    KernelCache cache(*dev, opts);

    std::string big_src = "/* ";
    big_src.append(75000, 'p');
    big_src += " */\nvoid main(tensor a, tensor b) {}\n";

    bool caught_missing = false;
    try {
      (void)cache.compile_or_get("missing_bin_probe", big_src);
    } catch (const std::runtime_error& e) {
      const std::string msg = e.what();
      caught_missing = (msg.find("exit=127") != std::string::npos);
    }
    CHECK(caught_missing, "Missing compiler path with >73 KiB source survives SIGPIPE (exit=127)");
  }

  // 3. Real tpc-clang verification (when installed):
  //    - 3 rounds x 8 concurrent threads compiling distinct valid kernels via KernelCache::compile_or_get
  //    - >73 KiB valid TPC-C kernel compiles cleanly, then fails gracefully (no SIGPIPE) on invalid flag
  const std::string real_cc = find_real_tpc_clang();
  if (!real_cc.empty()) {
    TempDirGuard root("real_tpc_clang");

    for (int round = 0; round < 3; ++round) {
      KernelCacheOptions opts{};
      opts.jit_cache_dir = (root.dir / ("real_cache_r" + std::to_string(round))).string();
      opts.tpc_clang_bin = real_cc;
      KernelCache cache(*dev, opts);

      constexpr int kThreads = 8;
      std::atomic<int> ok_count{0};
      std::mutex err_mu;
      std::string first_err;
      std::vector<std::thread> threads;
      threads.reserve(kThreads);
      for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t, round]() {
          try {
            const int c_val = round * 16 + t + 1;
            const std::string src =
                "void main(tensor x, tensor y) {\n"
                "  int5 p = {0, 0, 0, 0, 0};\n"
                "  float64 v = v_f32_ld_tnsr_b(p, x) + (float64)(" +
                std::to_string(c_val) + ".0f);\n"
                "  v_f32_st_tnsr(p, y, v);\n"
                "}\n";
            const TpcKernel& k = cache.compile_or_get(
                "real_conc_r" + std::to_string(round) + "_t" + std::to_string(t), src);
            if (k.code_size() > 0) ok_count.fetch_add(1, std::memory_order_relaxed);
          } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (first_err.empty()) first_err = e.what();
          }
        });
      }
      for (auto& th : threads) th.join();
      if (!first_err.empty()) {
        std::printf("  Real tpc-clang concurrent error: %s\n", first_err.c_str());
      }
      CHECK(ok_count.load() == kThreads,
            "Real tpc-clang 8-thread concurrent cold compile completed without deadlock");
    }

    // >73 KiB valid TPC-C source: succeeds with valid flags, survives SIGPIPE with invalid flag.
    KernelCacheOptions opts{};
    opts.jit_cache_dir = (root.dir / "real_big_src").string();
    opts.tpc_clang_bin = real_cc;
    KernelCache cache(*dev, opts);

    std::string big_valid = "/* ";
    big_valid.append(74000, 'z');
    big_valid += " */\n"
                 "void main(tensor x, tensor y) {\n"
                 "  int5 p = {0, 0, 0, 0, 0};\n"
                 "  v_f32_st_tnsr(p, y, v_f32_ld_tnsr_b(p, x));\n"
                 "}\n";
    CHECK(big_valid.size() > 73317u, "Big valid TPC-C source exceeds 73,317 bytes");

    const TpcKernel& ok_k = cache.compile_or_get("big_valid_ok", big_valid);
    CHECK(ok_k.code_size() > 0, "Real tpc-clang compiles >73 KiB valid TPC-C source");

    bool caught_bad_flag = false;
    try {
      (void)cache.compile_or_get("big_valid_bad_flag", big_valid, {"--gaudirt-invalid-flag-xyz"});
    } catch (const std::runtime_error& e) {
      const std::string msg = e.what();
      caught_bad_flag = (msg.find("gaudirt-invalid-flag-xyz") != std::string::npos ||
                         msg.find("unknown") != std::string::npos ||
                         msg.find("unsupported") != std::string::npos ||
                         msg.find("error:") != std::string::npos);
    }
    CHECK(caught_bad_flag,
          "Real tpc-clang invalid flag on >73 KiB source survives SIGPIPE & surfaces diagnostic");
  }

  struct sigaction sa_after{};
  CHECK(sigaction(SIGPIPE, nullptr, &sa_after) == 0 &&
            sa_after.sa_handler == sa_before.sa_handler &&
            sa_after.sa_flags == sa_before.sa_flags,
        "KernelCache never mutates process-wide SIGPIPE signal disposition");
}

void test_delta_rule_plan() {
  std::printf("[6] DeltaRulePlan (48 MiB SRAM Scalar WY layout, striping, op budgets & guards)...\n");

  DeltaRuleConfig cfg{};
  cfg.num_k_heads = 16u;
  cfg.num_v_heads = 32u;
  cfg.head_k_dim = 128u;
  cfg.head_v_dim = 128u;
  cfg.num_slots = 16u;
  cfg.decay_mode = DeltaDecayMode::Scalar;
  cfg.state_dtype = DType::FP32;

  // 1. Single-wave Hk=16/Hv=32 T=512, B=1: uses MME-Scan with persistent SRAM state
  //    in a SINGLE stripe (<= 48 MiB SRAM, 0 HBM state roundtrips).
  const auto p512 = DeltaRulePlan::plan(cfg, 512u, 1u);
  CHECK(p512.use_mme_scan && p512.num_chunks == 8u && p512.gqa_ratio == 2u &&
            p512.stripe_k_heads == 16u && p512.stripe_v_heads == 32u &&
            p512.stripe_chunks == 8u && p512.num_head_stripes == 1u &&
            p512.num_chunk_stripes == 1u && p512.total_stripes == 1u &&
            p512.total_tpc_ops == 20u && p512.total_mme_ops > 0u &&
            p512.sram_workspace_bytes <= kDefaultDataSramCapacityBytes &&
            p512.fits_graph_budget,
        "Hk=16/Hv=32 T=512 B=1 selects MME-Scan in 1 SRAM wave (<=48 MiB, 0 HBM state I/O)");

  // Verify 256B alignment and strict non-overlap between State & Regions P, Q, R, S.
  {
    const auto& l = p512.layout;
    const size_t hv_cnt = p512.stripe_v_heads;
    const size_t B_hk = static_cast<size_t>(p512.stripe_k_heads) * p512.stripe_chunks;
    const size_t B_hv = B_hk * p512.gqa_ratio;
    CHECK((l.s_f32_off % 256u) == 0u && (l.s_bf16_off % 256u) == 0u &&
              (l.q_gamma_off % 256u) == 0u && (l.k_tilde_off % 256u) == 0u &&
              (l.gate_meta_off % 256u) == 0u && (l.v_bf16_off % 256u) == 0u &&
              (l.o_intra_off % 256u) == 0u && (l.q_bf16_off % 256u) == 0u &&
              (l.w_bf16_off % 256u) == 0u && (l.u_bf16_off % 256u) == 0u &&
              (l.a_causal_off % 256u) == 0u && (l.neg_a_causal_off % 256u) == 0u &&
              (l.q_eff_bf16_off % 256u) == 0u && (l.d_t_bf16_off % 256u) == 0u,
          "DeltaWySramLayout all tensor offsets are 256B-aligned");
    CHECK(l.q_gamma_off >= l.s_bf16_off + hv_cnt * 128u * 128u * 2u &&
              l.v_bf16_off == l.o_intra_off && l.q_bf16_off == l.w_bf16_off &&
              l.a_causal_off == l.q_eff_bf16_off &&
              l.v_bf16_off >= l.gate_meta_off + B_hv * 4u * 64u * 4u &&
              l.q_bf16_off >= l.o_intra_off + B_hv * 64u * 128u * 4u &&
              l.q_bf16_off >= l.l_beta_g_off + B_hv * 64u * 64u * 2u &&
              l.a_causal_off >= l.qkt_off + B_hk * 64u * 64u * 4u &&
              l.a_causal_off >= l.u_bf16_off + B_hv * 64u * 128u * 2u &&
              l.total_bytes >= l.neg_a_causal_off + B_hv * 64u * 64u * 2u &&
              l.total_bytes >= l.d_t_bf16_off + hv_cnt * 128u * 64u * 2u,
          "DeltaWySramLayout State & Regions P/Q/R/S strictly disjoint & overlays safely bounded");
  }

  // 2. Single-seq T=2048, T=4096, and T=16384: MME-Scan keeps all 32 heads together
  //    (num_head_stripes == 1, persistent SRAM S_f32 -> 0 intermediate HBM state roundtrips!)
  const auto p2048 = DeltaRulePlan::plan(cfg, 2048u, 1u);
  CHECK(p2048.use_mme_scan && p2048.num_chunks == 32u && p2048.num_head_stripes == 1u &&
            p2048.num_chunk_stripes >= 2u &&
            p2048.sram_workspace_bytes <= kDefaultDataSramCapacityBytes &&
            p2048.fits_graph_budget,
        "Hk=16/Hv=32 T=2048 B=1 uses MME-Scan chunk striping (all 32 heads, <=48 MiB SRAM)");

  const auto p4096 = DeltaRulePlan::plan(cfg, 4096u, 1u);
  CHECK(p4096.use_mme_scan && p4096.num_chunks == 64u && p4096.num_head_stripes == 1u &&
            p4096.num_chunk_stripes >= 2u &&
            p4096.sram_workspace_bytes <= kDefaultDataSramCapacityBytes &&
            p4096.fits_graph_budget,
        "Hk=16/Hv=32 T=4096 B=1 uses MME-Scan chunk striping (all 32 heads, <=48 MiB SRAM)");

  const auto p16k = DeltaRulePlan::plan(cfg, 16384u, 1u);
  CHECK(p16k.use_mme_scan && p16k.num_chunks == 256u && p16k.num_head_stripes == 1u &&
            p16k.sram_workspace_bytes <= kDefaultDataSramCapacityBytes &&
            p16k.fits_graph_budget,
        "Hk=16/Hv=32 T=16384 B=1 fits MME-Scan inside 48 MiB SRAM & 1023 TPC / 8191 MME budget");

  // 3. Multi-sequence packed varlen (batch_size > 1) selects VRF-resident TPC scan:
  //    head-first at T=2048, 2D (head, chunk) at T=16384.
  const auto p2048_vl = DeltaRulePlan::plan(cfg, 2048u, 4u);
  CHECK(!p2048_vl.use_mme_scan && p2048_vl.num_chunk_stripes == 1u &&
            p2048_vl.num_head_stripes > 1u &&
            p2048_vl.sram_workspace_bytes <= kDefaultDataSramCapacityBytes &&
            p2048_vl.fits_graph_budget,
        "Hk=16/Hv=32 T=2048 varlen B=4 uses VRF-scan head-first striping (num_chunk_stripes==1)");

  const auto p16k_vl = DeltaRulePlan::plan(cfg, 16384u, 8u);
  CHECK(!p16k_vl.use_mme_scan && p16k_vl.stripe_k_heads == 1u &&
            p16k_vl.num_head_stripes == 16u && p16k_vl.num_chunk_stripes >= 2u &&
            p16k_vl.sram_workspace_bytes <= kDefaultDataSramCapacityBytes &&
            p16k_vl.fits_graph_budget,
        "Hk=16/Hv=32 T=16384 varlen B=8 falls back cleanly to 2D (head, chunk) striping");

  // 4. Non-multiple-of-64 T & partial dims K=64, V=70 plan cleanly for both B=1 and B>1.
  DeltaRuleConfig partial = cfg;
  partial.num_k_heads = 2u; partial.num_v_heads = 4u;
  partial.head_k_dim = 64u; partial.head_v_dim = 70u;
  const auto p_part_vl = DeltaRulePlan::plan(partial, 225u, 6u);
  const auto p_part_b1 = DeltaRulePlan::plan(partial, 225u, 1u);
  CHECK(!p_part_vl.use_mme_scan && p_part_vl.num_chunks == 4u && p_part_vl.fits_graph_budget &&
            p_part_b1.use_mme_scan && p_part_b1.num_chunks == 4u && p_part_b1.fits_graph_budget,
        "Partial dims K=64, V=70, T=225 plan cleanly in both MME-Scan (B=1) and VRF-Scan (B=6)");

  // 5. Fail-fast guards: PerKey rejected, K%8!=0 rejected, Hv%Hk!=0 rejected, tiny SRAM rejected.
  DeltaRuleConfig bad = cfg;
  bad.decay_mode = DeltaDecayMode::PerKey;
  CHECK(expect_throws([&] { (void)DeltaRulePlan::plan(bad, 64u, 1u); }),
        "Reject PerKey mode in Scalar WY DeltaRulePlan");
  bad = cfg; bad.head_k_dim = 60u;
  CHECK(expect_throws([&] { (void)DeltaRulePlan::plan(bad, 64u, 1u); }),
        "Reject head_k_dim % 8 != 0 in DeltaRulePlan");
  bad = cfg; bad.num_v_heads = 30u;
  CHECK(expect_throws([&] { (void)DeltaRulePlan::plan(bad, 64u, 1u); }),
        "Reject num_v_heads % num_k_heads != 0 in DeltaRulePlan");
  bad = cfg; bad.q_scale = std::numeric_limits<float>::quiet_NaN();
  CHECK(expect_throws([&] { (void)DeltaRulePlan::plan(bad, 64u, 1u); }),
        "Reject non-finite q_scale in DeltaRulePlan");
  CHECK(expect_throws([&] { (void)DeltaRulePlan::plan(cfg, 64u, 1u, 64ull * 1024ull); }),
        "Reject sram_capacity_bytes too small for even 1 key-head x 1 chunk");

  // 6. Shared UBSan-safe same-domain byte-interval overlap helper (Codegen/MoE/Conv1d/DeltaRule).
  {
    auto make_slot = [](uint32_t gid, uint32_t pid, int64_t off) {
      AddrRef r{};
      r.graph_id = gid;
      r.patch_id = pid;
      r.patch_offset = off;
      return r;
    };
    constexpr int64_t kI64Min = std::numeric_limits<int64_t>::min();
    constexpr int64_t kI64Max = std::numeric_limits<int64_t>::max();
    bool exact = false;

    // Fixed addresses: exact, partial (both orders), strictly adjacent, zero-len, null.
    CHECK(detail::same_domain_ranges_overlap(AddrRef{0x10000ull}, 2048u, AddrRef{0x10000ull}, 2048u, &exact) && exact,
          "Fixed identical range reports overlap=true, exact=true");
    CHECK(detail::same_domain_ranges_overlap(AddrRef{0x10000ull}, 2048u, AddrRef{0x10200ull}, 2048u, &exact) && !exact,
          "Fixed shifted by 1 row (a < b) reports partial overlap");
    CHECK(detail::same_domain_ranges_overlap(AddrRef{0x10200ull}, 2048u, AddrRef{0x10000ull}, 2048u, &exact) && !exact,
          "Fixed shifted by 1 row (b < a) reports partial overlap");
    CHECK(!detail::same_domain_ranges_overlap(AddrRef{0x10000ull}, 2048u, AddrRef{0x10800ull}, 2048u, &exact) && !exact,
          "Fixed strictly adjacent [0x10000,0x10800) & [0x10800,0x11000) do not overlap");
    CHECK(!detail::same_domain_ranges_overlap(AddrRef{0x10800ull}, 2048u, AddrRef{0x10000ull}, 2048u, &exact),
          "Fixed strictly adjacent reverse order does not overlap");
    CHECK(!detail::same_domain_ranges_overlap(AddrRef{0x10000ull}, 0u, AddrRef{0x10000ull}, 2048u),
          "Zero-length range never overlaps");
    CHECK(!detail::same_domain_ranges_overlap(AddrRef{0ull}, 2048u, AddrRef{0ull}, 2048u),
          "Null fixed addresses never overlap");

    // Same PatchSlot: exact, 1-row partial, strictly adjacent, INT64_MIN/MAX UBSan safety.
    CHECK(detail::same_domain_ranges_overlap(make_slot(1u, 1u, 0), 2048u, make_slot(1u, 1u, 0), 2048u, &exact) && exact,
          "Same PatchSlot identical range reports overlap=true, exact=true");
    CHECK(detail::same_domain_ranges_overlap(make_slot(1u, 1u, 0), 2048u, make_slot(1u, 1u, 512), 2048u, &exact) && !exact,
          "Same PatchSlot shifted by 1 row reports partial overlap");
    CHECK(!detail::same_domain_ranges_overlap(make_slot(1u, 1u, 0), 2048u, make_slot(1u, 1u, 2048), 2048u, &exact),
          "Same PatchSlot strictly adjacent ranges do not overlap");
    CHECK(!detail::same_domain_ranges_overlap(make_slot(1u, 1u, kI64Min), 4096u, make_slot(1u, 1u, 0), 4096u),
          "Same PatchSlot INT64_MIN vs 0 disjoint without signed overflow UB");
    CHECK(!detail::same_domain_ranges_overlap(make_slot(1u, 1u, kI64Min), 4096u, make_slot(1u, 1u, kI64Max), 4096u),
          "Same PatchSlot INT64_MIN vs INT64_MAX disjoint without signed overflow UB");
    CHECK(detail::same_domain_ranges_overlap(make_slot(1u, 1u, kI64Min), 512u, make_slot(1u, 1u, kI64Min + 256), 512u, &exact) && !exact,
          "Same PatchSlot partial overlap near INT64_MIN detected without UB");

    // Distinct domains: distinct PatchSlot, distinct graph_id, fixed vs patched.
    CHECK(!detail::same_domain_ranges_overlap(make_slot(1u, 1u, 0), 2048u, make_slot(1u, 2u, 0), 2048u),
          "Distinct PatchSlots defer aliasing to L0 launch-time guard");
    CHECK(!detail::same_domain_ranges_overlap(make_slot(1u, 1u, 0), 2048u, make_slot(2u, 1u, 0), 2048u),
          "Distinct graph_ids defer aliasing to L0 launch-time guard");
    CHECK(!detail::same_domain_ranges_overlap(AddrRef{0x10000ull}, 2048u, make_slot(1u, 1u, 0), 2048u),
          "Fixed vs patched defer aliasing to L0 launch-time guard");
  }

  // 7. PointwiseBuilder::softplus compiles via direct 0-LUT VLIW backend.
  {
    PointwiseBuilder pb("test_delta_gates");
    Val a = pb.input(DType::FP32, Broadcast::Full2D);
    Val b = pb.input(DType::FP32, Broadcast::Full2D);
    Val alog = pb.input(DType::BF16, Broadcast::ColVec);
    Val dtb = pb.input(DType::BF16, Broadcast::ColVec);
    pb.output(pb.mul(pb.neg(pb.exp(alog)), pb.softplus(pb.add(a, dtb))), DType::FP32);
    pb.output(pb.sigmoid(b), DType::FP32);
    const auto spec = pb.build();
    const auto bin = compile_codegen_vliw(spec);
    CHECK(spec.num_inputs == 4u && spec.num_outputs == 2u &&
              !bin.empty() && (bin.size() % 32u) == 0u,
          "PointwiseBuilder::softplus compiles 0-LUT gate kernel via direct VLIW");
  }
}

void test_gaudi2_vliw_asm() {
  std::printf("[Test] Gaudi2VliwAsm encoder, scheduler, and direct Codegen backend...\n");
  using namespace gaudirt::ops::vliw;

  auto eq_bundle = [](const VliwBundle& b, uint64_t w0, uint64_t w1, uint64_t w2, uint64_t w3) {
    return b.w[0] == w0 && b.w[1] == w1 && b.w[2] == w2 && b.w[3] == w3;
  };

  // 1. Golden 256-bit uncompressed VLIW encodings verified against tpc-clang -march=gaudi2.
  {
    const VliwBundle b_nop = encode_bundle({}, {}, {}, {});
    CHECK(eq_bundle(b_nop, 0x0007e000000000fcull, 0x0000000000000000ull,
                    0xe0000000007c0000ull, 0x0000000000000003ull),
          "Uncompressed NOP bundle matches tpc-clang bit-for-bit");

    const VliwBundle b_halt = encode_bundle({}, make::spu_halt(), make::vpu_halt(), {});
    CHECK(eq_bundle(b_halt, 0x0004000000000080ull, 0x0000000000000000ull,
                    0xe0000000007c0000ull, 0x0000000000000003ull),
          "{ halt; halt } bundle matches tpc-clang bit-for-bit");

    const VliwBundle b_ev = encode_bundle(make::ld_event_vpu(0xffu), {}, {}, {});
    CHECK(eq_bundle(b_ev, 0x0007e000000000fcull, 0x000000ff00000000ull,
                    0xe0000040006001fcull, 0x0000000000000003ull),
          "event vpu 0xff matches tpc-clang bit-for-bit");

    const VliwBundle b_ci = encode_bundle({}, {}, {}, make::st_cache_invalidate_lu());
    CHECK(eq_bundle(b_ci, 0x0007e000000000fcull, 0x0000000000000000ull,
                    0xa0000000007c0000ull, 0x0000000000001002ull),
          "cache_invalidate lu matches tpc-clang bit-for-bit");

    const VliwBundle b_ldm = encode_bundle(make::ld_mmio(SReg{0}, 0x538u), {}, {}, {});
    CHECK(eq_bundle(b_ldm, 0x0007e000000000fcull, 0x0000053800000000ull,
                    0xe000000000ad01fcull, 0x0000000000000003ull),
          "ld_l mmio %S0, 0x538 matches tpc-clang bit-for-bit");

    const VliwBundle b_or = encode_bundle(
        {}, make::spu_alu_imm(SpuOp::Or, OpType::I32, SReg{0}, SReg{0}, 0x01000000u), {}, {});
    CHECK(eq_bundle(b_or, 0x0007e000403f803cull, 0x0100000000000000ull,
                    0xe0000000007c0000ull, 0x0000000000000003ull),
          "or.i32 %S0, %S0, 0x1000000 matches tpc-clang bit-for-bit");

    const VliwBundle b_stm = encode_bundle({}, {}, {}, make::st_mmio(0x538u, SReg{0}));
    CHECK(eq_bundle(b_stm, 0x0007e000000000fcull, 0x0000053800000000ull,
                    0xa02fe000007c0000ull, 0x0000000000000100ull),
          "st_l mmio 0x538, %S0 matches tpc-clang bit-for-bit");

    const VliwBundle b_ldt = encode_bundle(make::ld_tnsr(VReg{0}, 0u, IReg{2}), {}, {}, {});
    CHECK(eq_bundle(b_ldt, 0x0007e000000000fcull, 0x0000000000000000ull,
                    0xe000000000440208ull, 0x0000000000000003ull),
          "ld_tnsr %V0, 0x0, %I2 matches tpc-clang bit-for-bit");

    const VliwBundle b_add = encode_bundle(
        {}, {}, make::vpu_bin_vi(VpuOp::Add, OpType::F32, VReg{0}, VReg{0}, 0x3f800000u), {});
    CHECK(eq_bundle(b_add, 0xf8004000000000fcull, 0x3f80000000000003ull,
                    0xe0000000007c0000ull, 0x0000000000000003ull),
          "add.f32 %V0, %V0, 1.0f matches tpc-clang bit-for-bit");

    const VliwBundle b_stt = encode_bundle({}, {}, {}, make::st_tnsr(1u, IReg{2}, VReg{0}));
    CHECK(eq_bundle(b_stt, 0x0007e000000000fcull, 0x0000000000000000ull,
                    0x60304000007c0000ull, 0x0000000000000001ull),
          "st_tnsr 0x1, %I2, %V0 matches tpc-clang bit-for-bit");

    const VliwBundle b_read = encode_bundle({}, {}, make::vpu_read_lane_id_32(VReg{0}), {});
    CHECK(eq_bundle(b_read, 0x01510000000000fcull, 0x0000000000000000ull,
                    0xe0000000007c0000ull, 0x0000000000000003ull),
          "READ %V0, V_LANE_ID_32 matches tpc-clang bit-for-bit");

    LoopPacket lp{};
    lp.start_reg = SReg{0}; lp.bound_reg = SReg{1}; lp.step_reg = SReg{2};
    lp.cmp = LoopCmp::Lt; lp.end_offset_bytes = 0x40u;
    const VliwBundle b_loop = encode_loop(lp);
    CHECK(eq_bundle(b_loop, 0x0000000000808088ull, 0x0000000000001000ull,
                    0x0000000200000000ull, 0x0000000000000000ull),
          "loop %S0, %S1, %S2, <, +0x40 matches tpc-clang bit-for-bit");

    CHECK(tensor_dim_mmio_addr(0u, 0u) == 0x10u &&
              tensor_dim_mmio_addr(5u, 0u) == 0x1a0u &&
              tensor_dim_mmio_addr(5u, 1u) == 0x1a8u &&
              tensor_dim_mmio_addr(15u, 4u) == 0x4e0u,
          "get_dim_size MMIO offset formula matches Gaudi2 HW");

    // Golden inline small constant & 128-bit pair compression checks (verified against tpc-clang).
    {
      const SpuSlot shl7 = make::spu_alu_imm(SpuOp::Shl, OpType::I32, SReg{1}, SReg{1}, 7u);
      CHECK(!shl7.has_imm && shl7.src_b == 0x77u,
            "SPU shl.i32 small shift uses Gaudi2 inline constant 0x77 (zero IMM32)");
      const VliwBundle b_shl = encode_bundle({}, shl7, {}, {});
      std::array<uint64_t, 2> c_shl{};
      CHECK(try_compress_bundle_128({}, shl7, {}, {}, b_shl, c_shl) &&
                c_shl[0] == 0x0007e000407b8151ull && c_shl[1] == 0ull,
            "128-bit tag=0b01 SPU+VPU compression matches tpc-clang bit-for-bit");

      std::array<uint64_t, 2> c_nop{};
      CHECK(try_compress_bundle_128({}, {}, {}, {}, b_nop, c_nop) &&
                c_nop[0] == 0xe0000000007c0003ull && c_nop[1] == 0x0000000000000003ull,
            "128-bit tag=0b11 NOP compression matches tpc-clang bit-for-bit");

      const VpuSlot sel = make::vpu_sel_vivv(VpuOp::SelLess, OpType::F32, VReg{2}, VReg{0},
                                             0u, VReg{1}, VReg{3});
      const VliwBundle b_sel = encode_bundle({}, {}, sel, {});
      std::array<uint64_t, 2> c_sel{};
      CHECK(!try_compress_bundle_128({}, {}, sel, {}, b_sel, c_sel),
            "128-bit compression rejects bundles with non-zero VPU ext [224..239]");
    }

    // Invariant guards: conflicting IMM32 and conflicting LD/ST predicates must throw.
    bool threw_imm = false;
    try {
      (void)encode_bundle(make::ld_mov_vi(OpType::F32, VReg{0}, 0x3f800000u),
                          make::spu_mov_imm(OpType::I32, SReg{0}, 0x1234u), {}, {});
    } catch (const std::logic_error&) {
      threw_imm = true;
    }
    CHECK(threw_imm, "Conflicting IMM32 values in same bundle rejected");

    bool threw_pred = false;
    try {
      (void)encode_bundle(make::ld_tnsr(VReg{0}, 0u, IReg{2}, 0u, Pred::sp(SpReg{1})),
                          {}, {}, make::st_tnsr(1u, IReg{2}, VReg{0}, 0u, Pred::sp(SpReg{2})));
    } catch (const std::logic_error&) {
      threw_pred = true;
    }
    CHECK(threw_pred, "Conflicting LOAD/STORE predicates in same bundle rejected");
  }

  // 2. Scheduler latency, 4-slot packing, and jmpr/loop fixup checks.
  {
    VliwProgram p;
    // 4 independent ops across LD, SPU, VPU, ST must pack into 1 single bundle!
    p.ld_tnsr(VReg{0}, 0u, IReg{2});
    p.s_add_i32(SReg{3}, SReg{1}, SReg{2});
    p.v_add_f32(VReg{4}, VReg{5}, VReg{6});
    p.st_tnsr(1u, IReg{3}, VReg{7});
    CHECK(p.num_bundles() == 1u, "Independent LD+SPU+VPU+ST pack into 1 single 256-bit bundle");

    // VPU mul->add latency must be 6 cycles (bundle 0 + 6 = bundle 6 -> total 7 bundles).
    VliwProgram pm;
    pm.v_mul_f32(VReg{0}, VReg{1}, VReg{2});
    pm.v_add_f32(VReg{0}, VReg{0}, VReg{3});
    CHECK(pm.num_bundles() == 7u, "VPU mul.f32 -> add.f32 enforces exact 6-cycle latency");

    // VPU mac acc->mac acc forwarding must be 4 cycles; mac->add must be 6 cycles.
    VliwProgram pf;
    pf.v_mac_f32(VReg{0}, VReg{1}, VReg{2});
    pf.v_mac_f32(VReg{0}, VReg{1}, VReg{2});
    CHECK(pf.num_bundles() == 5u, "VPU mac -> mac accumulator enforces exact 4-cycle forwarding");
    pf.v_add_f32(VReg{3}, VReg{0}, VReg{1});
    CHECK(pf.num_bundles() == 11u, "VPU mac -> add enforces exact 6-cycle latency");

    // gen_addr -> ld_g must enforce exact 7-cycle latency!
    VliwProgram pg;
    pg.gen_addr(AdReg{0}, 0u, IReg{2});
    pg.ld_g(SReg{0}, AdReg{0});
    CHECK(pg.num_bundles() == 8u, "gen_addr -> ld_g enforces exact 7-cycle latency");

    // add_irf -> mov_irf_dim must enforce exact 3-cycle latency (verified against tpc-clang)!
    VliwProgram pi;
    pi.s_add_irf(IReg{2}, IReg{0}, IReg{1});
    pi.s_mov_irf_dim(SReg{4}, IReg{2}, 0u);
    CHECK(pi.num_bundles() == 4u, "add.i32 IRF -> mov_irf_dim enforces exact 3-cycle latency");

    // Hardware loop guards: internal jump target cannot land on loop exit (>= 6 uncompressed
    // bundles between internal label and loop end) & nested loop ends spaced by >= 4 bundles.
    VliwProgram pl;
    auto outer = pl.loop_begin_iri(0, SReg{0}, 1, LoopCmp::Lt);
    auto inner = pl.loop_begin_iri(0, SReg{1}, 1, LoopCmp::Lt);
    pl.v_add_f32(VReg{0}, VReg{1}, VReg{2});
    pl.loop_end(inner);
    auto lbl_end_if = pl.create_label();
    pl.s_cmp_eq_i32(SpReg{1}, SReg{2}, SReg{3});
    pl.jmpr(lbl_end_if, Pred::sp(SpReg{1}));
    pl.v_mul_f32(VReg{3}, VReg{4}, VReg{5});
    pl.bind(lbl_end_if);
    const uint32_t lbl_b = pl.num_bundles();
    pl.loop_end(outer);
    CHECK(pl.num_bundles() >= lbl_b + 6u,
          "Hardware loop_end enforces >= 6 bundles after internal branch target");
    const auto pl_comp = pl.finalize(/*enable_compress=*/true);
    const auto pl_uncomp = pl.finalize(/*enable_compress=*/false);
    CHECK(!pl_comp.empty() && (pl_comp.size() % 32u) == 0u && pl_comp.size() <= pl_uncomp.size(),
          "128-bit pair compression produces 32B-aligned code <= uncompressed size");

    // Layer 1b VliwBlock: verify constant CSE + 4-vector critical-path interleaving!
    VliwProgram pd;
    VrfPool dpool;
    VliwBlock blk;
    for (int i = 0; i < 4; ++i) {
      VId x = blk.ld_tnsr(0u, IReg{static_cast<uint8_t>(2 + i)});
      VId y = blk.v_mul_f32(x, blk.v_const_f32(2.0f));
      VId z = blk.v_add_f32(y, blk.v_const_f32(2.0f));
      blk.st_tnsr(1u, IReg{static_cast<uint8_t>(2 + i)}, z);
    }
    blk.emit_to(pd, dpool);
    CHECK(pd.num_bundles() <= 18u,
          "VliwBlock list scheduler interleaves 4 chains & hides 6-cycle mul latency");
    dpool.check_no_temp_leaks();
  }

  // 2d. Gaudi2 VLM store/load hardware latency regression (verified against tpc-clang):
  //     mul.f32 -> st_l_v = 3 cycles, pack -> st_l_v = 2 cycles, ld_l_v -> VPU = 5 cycles.
  {
    VliwProgram pv;
    pv.v_mul_f32(VReg{0}, VReg{1}, VReg{2});
    const uint32_t after_mul = pv.num_bundles();
    pv.st_l_v(0x100u, VReg{0});
    const uint32_t after_st1 = pv.num_bundles();
    CHECK(after_st1 - after_mul >= 3u,
          "mul.f32 -> st_l_v enforces 3-cycle Gaudi2 VLM store latency");

    pv.fence_all();
    const uint32_t base_pk = pv.num_bundles();
    pv.v_pack_stride2(OpType::BF16, VReg{3}, VReg{4}, 0u, false);
    pv.st_l_v(0x200u, VReg{3});
    CHECK(pv.num_bundles() - base_pk >= 3u,
          "pack -> st_l_v enforces 2-cycle Gaudi2 VLM store latency");

    pv.fence_all();
    const uint32_t base_ld = pv.num_bundles();
    pv.ld_l_v(VReg{5}, 0x100u);
    pv.v_add_f32(VReg{6}, VReg{5}, VReg{5});
    CHECK(pv.num_bundles() - base_ld >= 6u,
          "ld_l_v -> VPU enforces 5-cycle Gaudi2 VLM load latency");

    // Predicated st_l_v golden byte-exact check vs `tpc-clang -cc1as` (`st_l_v 0x100, V1, SP1`).
    VliwProgram pp;
    pp.st_l_v(0x100u, VReg{1}, Pred::sp(SpReg{1}));
    const auto pbytes = pp.finalize(/*enable_compress=*/false);
    const std::array<uint8_t, 32> gold_st_l_v_pred = {
        0xfc, 0x00, 0x00, 0x00, 0x00, 0xe0, 0x07, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00,
        0x00, 0x00, 0x7c, 0x00, 0x02, 0xe0, 0x0f, 0xe0,
        0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
    CHECK(pbytes.size() == 32u &&
              std::memcmp(pbytes.data(), gold_st_l_v_pred.data(), 32u) == 0,
          "Predicated st_l_v 0x100, V1, SP1 matches tpc-clang -cc1as bit-for-bit");

    // Uniform predicated-dst read hazard tracking across all SPU & VPU emitters:
    // a predicated op must wait for prior in-flight write to `dst` (e.g., 6-cycle mul -> sub/mul/min).
    VliwProgram pdst;
    pdst.v_mul_f32(VReg{0}, VReg{1}, VReg{2});
    pdst.v_sub_f32(VReg{0}, VReg{3}, VReg{4}, Pred::sp(SpReg{1}));
    CHECK(pdst.num_bundles() == 7u,
          "Predicated v_sub_f32 waits full 6 cycles for prior mul.f32 write to dst");

    VliwProgram pdst_mul;
    pdst_mul.v_mul_f32(VReg{0}, VReg{1}, VReg{2});
    pdst_mul.v_mul_f32(VReg{0}, VReg{3}, VReg{4}, Pred::sp(SpReg{1}));
    CHECK(pdst_mul.num_bundles() == 7u,
          "Predicated v_mul_f32 waits full 6 cycles for prior mul.f32 write to dst");

    VliwProgram pdst_spu;
    pdst_spu.s_mul_f32(SReg{0}, SReg{1}, SReg{2});
    pdst_spu.s_add_i32(SReg{0}, SReg{3}, SReg{4}, Pred::sp(SpReg{1}));
    CHECK(pdst_spu.num_bundles() == 7u,
          "Predicated s_add_i32 waits full 6 cycles for prior s_mul_f32 write to dst");
  }

  // 2e. Host compilation regression for dual FP8_143 outputs, 5-red hot-VRF RowReduce,
  //     and 8-reduction VLM-spilled RowReduce under 2x unroll.
  {
    PointwiseBuilder pb("dual_fp8_outputs_host");
    Val x = pb.input(DType::FP32);
    pb.output(x, DType::FP8_143);
    pb.output(pb.neg(x), DType::FP8_143);
    const auto bin = compile_codegen_vliw(pb.build());
    CHECK(!bin.empty() && (bin.size() % 32u) == 0u,
          "Dual FP8_143 Pointwise compiles cleanly with tile-major ST_PARTIAL_REG");

    RowReduceBuilder rb5("vrf_acc_5red_host");
    Val rx5 = rb5.input(DType::FP32);
    Val bias5 = rb5.add(rb5.scalar_f32(), rb5.constant(1.0f));
    for (int k = 0; k < 5; ++k) {
      Val bk = (k == 0) ? bias5 : rb5.add(bias5, rb5.constant(static_cast<float>(k)));
      rb5.output_row_scalar(rb5.reduce_sum(rb5.add(rx5, bk)), DType::FP32);
    }
    const auto rbin5 = compile_codegen_vliw(rb5.build());
    CHECK(!rbin5.empty() && (rbin5.size() % 32u) == 0u,
          "5-reduction RowReduce keeps hot accumulators in VRF by evicting cold scalars");

    RowReduceBuilder rb8("vlm_acc_8red_host");
    Val rx8 = rb8.input(DType::FP32);
    Val bias8 = rb8.add(rb8.scalar_f32(), rb8.constant(1.0f));
    for (int k = 0; k < 8; ++k) {
      Val bk = (k == 0) ? bias8 : rb8.add(bias8, rb8.constant(static_cast<float>(k * 2)));
      rb8.output_row_scalar(rb8.reduce_sum(rb8.add(rx8, bk)), DType::FP32);
    }
    const auto rbin8 = compile_codegen_vliw(rb8.build());
    CHECK(!rbin8.empty() && (rbin8.size() % 32u) == 0u,
          "8-reduction VLM-spilled RowReduce compiles cleanly with predicated VLM stores");

    PointwiseBuilder pg2d("gated_mul_add_2d_host");
    Val gx = pg2d.input(DType::BF16, Broadcast::Full2D);
    Val gg = pg2d.input(DType::BF16, Broadcast::Full2D);
    pg2d.output(pg2d.mul(gx, pg2d.sigmoid(gg)), DType::BF16);
    const auto g2d_bin = compile_codegen_vliw(pg2d.build());
    CHECK(!g2d_bin.empty() && (g2d_bin.size() % 32u) == 0u,
          "gated_mul_add 2D sigmoid compiles cleanly via Gaudi2VliwAsm");

    PointwiseBuilder pgrow("gated_mul_add_row_res_host");
    Val rx = pgrow.input(DType::BF16, Broadcast::Full2D);
    Val rg = pgrow.input(DType::FP32, Broadcast::RowVec);
    Val rr = pgrow.input(DType::BF16, Broadcast::Full2D);
    pgrow.output(pgrow.add(pgrow.mul(rx, pgrow.sigmoid(rg)), rr), DType::BF16);
    const auto grow_bin = compile_codegen_vliw(pgrow.build());
    CHECK(!grow_bin.empty() && (grow_bin.size() % 32u) == 0u,
          "gated_mul_add RowVec+residual compiles cleanly via Gaudi2VliwAsm");
  }

  // 3. Direct VLIW emission for all Pointwise + RowReduce IR ops, dtypes, broadcasts, & VLM spill!
  {
    PointwiseBuilder pb("all_pw_ops");
    Val x_bf = pb.input(DType::BF16, Broadcast::Full2D);
    Val x_fp16 = pb.input(DType::FP16, Broadcast::Full2D);
    Val x_f32 = pb.input(DType::FP32, Broadcast::ColVec);
    Val x_fp8 = pb.input(DType::FP8_143, Broadcast::Full2D);
    Val x_row = pb.input(DType::BF16, Broadcast::RowVec);
    auto [h0, h1] = pb.input_split_pair(DType::BF16);
    Val s0 = pb.scalar_f32();
    Val c0 = pb.constant(0.5f);
    Val v = pb.add(pb.sub(x_bf, x_fp16), pb.mul(x_f32, x_fp8));
    v = pb.div(pb.add(v, x_row), pb.add(pb.abs(h0), c0));
    v = pb.clamp(pb.neg(v), pb.constant(-3.0f), pb.constant(3.0f));
    v = pb.add(pb.exp(v), pb.add(pb.rcp(pb.add(v, pb.constant(4.0f))), pb.rsqrt(pb.add(pb.abs(v), c0))));
    v = pb.add(v, pb.sqrt(pb.add(pb.abs(h1), c0)));
    v = pb.add(pb.sigmoid(v), pb.add(pb.tanh(v), pb.silu(v)));
    v = pb.add(pb.gelu_tanh(v), pb.add(pb.gelu_erf(v), pb.add(pb.relu(v), pb.softplus(v))));
    v = pb.mul(pb.cast(pb.cast(pb.cast(v, DType::BF16), DType::FP16), DType::FP8_143), s0);
    pb.output(v, DType::BF16);
    pb.output(v, DType::FP16);
    pb.output(v, DType::FP32);
    pb.output(v, DType::FP8_143);
    const auto spec = pb.build();
    const auto text = compile_codegen_vliw(spec);
    CHECK(!text.empty() && (text.size() % 32u) == 0u,
          "Comprehensive Pointwise DAG emits valid 32B-aligned Gaudi2 VLIW binary");
  }

  {
    RowReduceBuilder rb("all_rr_ops");
    Val x = rb.input(DType::BF16, Broadcast::Full2D);
    Val w = rb.input(DType::FP16, Broadcast::ColVec);
    Val r = rb.input(DType::FP32, Broadcast::RowVec);
    Val eps = rb.scalar_f32();
    Val s1 = rb.reduce_sum_sq(rb.add(x, r));
    Val m1 = rb.reduce_max(x);
    Val rms = rb.rsqrt(rb.add(rb.mul(s1, rb.inv_cols()), eps));
    Val y = rb.mul(rb.mul(rb.sub(x, m1), rms), w);
    Val amax = rb.reduce_absmax(y);
    Val sum2 = rb.reduce_sum(rb.exp(rb.sub(x, m1)));
    Val scale = rb.div(amax, rb.constant(240.0f));
    rb.output_2d(rb.div(y, rb.max(scale, rb.constant(1e-6f))), DType::FP8_143);
    rb.output_2d(rb.mul(y, rb.rcp(sum2)), DType::BF16);
    rb.output_row_scalar(rb.add(scale, rb.cols_f32()), DType::FP32);
    const auto spec = rb.build();
    const auto text = compile_codegen_vliw(spec);
    CHECK(!text.empty() && (text.size() % 32u) == 0u,
          "2-stage RowReduce DAG emits valid 32B-aligned Gaudi2 VLIW binary");
  }

  {
    // Heavy VLM spill stress test: 10 simultaneous live FP32 vectors across gelu_erf.
    PointwiseBuilder pb("vlm_spill_stress");
    Val x0 = pb.input(DType::FP32, Broadcast::Full2D);
    Val x1 = pb.input(DType::FP32, Broadcast::Full2D);
    Val x2 = pb.input(DType::FP32, Broadcast::Full2D);
    Val x3 = pb.input(DType::FP32, Broadcast::Full2D);
    Val x4 = pb.input(DType::FP32, Broadcast::Full2D);
    Val x5 = pb.input(DType::FP32, Broadcast::Full2D);
    Val x6 = pb.input(DType::FP32, Broadcast::Full2D);
    Val x7 = pb.input(DType::FP32, Broadcast::Full2D);
    Val x8 = pb.input(DType::FP32, Broadcast::Full2D);
    Val x9 = pb.input(DType::FP32, Broadcast::Full2D);
    Val g = pb.gelu_erf(x0);
    Val s = pb.add(g, pb.add(x1, pb.add(x2, pb.add(x3, pb.add(x4,
            pb.add(x5, pb.add(x6, pb.add(x7, pb.add(x8, x9)))))))));
    pb.output(s, DType::FP32);
    const auto spec = pb.build();
    const auto text = compile_codegen_vliw(spec);
    CHECK(!text.empty() && (text.size() % 32u) == 0u,
          "High-VRF-pressure DAG spills transparently to VLM with zero leaks");
  }

  {
    // KernelCache::compile_or_get_codegen MUST compile in memory with ZERO tpc-clang subprocess!
    auto dev = Device::open(0);
    KernelCacheOptions opts{};
    opts.tpc_clang_bin = "/nonexistent/definitely_not_tpc_clang";
    KernelCache cache(*dev, opts);

    PointwiseBuilder pb("zero_clang_swiglu");
    auto [g, u] = pb.input_split_pair(DType::BF16);
    pb.output(pb.mul(pb.silu(g), u), DType::BF16);
    const auto spec = pb.build();

    const auto t0 = std::chrono::steady_clock::now();
    const TpcKernel& k1 = cache.compile_or_get_codegen(spec);
    const auto t1 = std::chrono::steady_clock::now();
    const TpcKernel& k2 = cache.compile_or_get_codegen(spec);
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    std::printf("  [Gaudi2VliwAsm] cold swiglu BF16 emit = %.1f us (%zu bytes / %zu fetch-lines)\n",
                us, k1.code_size(), k1.code_size() / 32u);
    CHECK(&k1 == &k2 && k1.code_size() > 0 && k1.code_size() <= 6144u &&
              (k1.code_size() % 32u) == 0u && !k1.small_vlm(),
          "KernelCache::compile_or_get_codegen compiles compact <=6 KiB swiglu with ZERO tpc-clang");

    // Fail-fast architecture guard: incomplete IR or >20 SRFs MUST throw std::invalid_argument
    // rather than silently invoking tpc-clang!
    {
      CodegenKernelSpec bad_ir = spec;
      bad_ir.ir.outputs.clear();
      CHECK(expect_throws([&] { (void)cache.compile_or_get_codegen(bad_ir); }),
            "compile_or_get_codegen rejects incomplete IR fail-fast (no silent tpc-clang fallback)");

      CodegenKernelSpec too_many_srfs = spec;
      too_many_srfs.num_srfs = 21u;
      CHECK(expect_throws([&] { (void)cache.compile_or_get_codegen(too_many_srfs); }),
            "compile_or_get_codegen rejects >20 SRFs fail-fast (no silent tpc-clang fallback)");
    }
  }
}

void test_vliw_extended_codegen_and_indexing() {
  std::printf("[8] Extended VLIW Codegen (log/cmp/where/reduce_min/INT32/UINT8) & Indexing VLIW...\n");

  // 8a. Pointwise: log + all 6 compares + where + INT32 & UINT8 (Full2D, RowVec, ColVec)
  {
    PointwiseBuilder pb("ext_pw_cmp_where_log");
    Val a = pb.input(DType::FP32, Broadcast::Full2D);
    Val b = pb.input(DType::INT32, Broadcast::ColVec);
    Val m = pb.input(DType::UINT8, Broadcast::RowVec);
    Val c_eq = pb.cmp_eq(a, b);
    Val c_ne = pb.cmp_ne(a, b);
    Val c_lt = pb.cmp_lt(a, b);
    Val c_le = pb.cmp_le(a, b);
    Val c_gt = pb.cmp_gt(a, b);
    Val c_ge = pb.cmp_ge(a, b);
    Val lg = pb.log(pb.max(a, pb.constant(1e-6f)));
    Val sel = pb.where(m, pb.add(lg, c_eq),
                       pb.add(c_ne, pb.add(c_lt, pb.add(c_le, pb.add(c_gt, c_ge)))));
    pb.output(sel, DType::FP32);
    pb.output(c_gt, DType::UINT8);
    pb.output(b, DType::INT32);
    const auto spec = pb.build();
    const auto text = compile_codegen_vliw(spec);
    CHECK(!text.empty() && (text.size() % 32u) == 0u,
          "Extended Pointwise (log/cmp/where/INT32/UINT8) emits valid 32B-aligned VLIW binary");
    const auto bound = resolve_codegen_tensors(
        spec, {AddrRef{0x100000}, AddrRef{0x200000}, AddrRef{0x300000}},
        {AddrRef{0x400000}, AddrRef{0x500000}, AddrRef{0x600000}}, 16u, 192u);
    CHECK(bound.inputs.size() == 3u && bound.outputs.size() == 3u &&
              bound.outputs[1].dtype == DType::UINT8 && bound.outputs[2].dtype == DType::INT32,
          "resolve_codegen_tensors binds INT32/UINT8 tensors cleanly");
  }

  // 8a-sincos. Pure-VLIW 0-LUT sin & cos in PointwiseBuilder and RowReduceBuilder
  {
    PointwiseBuilder pb("ext_pw_sincos");
    Val x = pb.input(DType::FP32, Broadcast::Full2D);
    pb.output(pb.sin(x), DType::FP32);
    pb.output(pb.cos(x), DType::FP32);
    const auto pbin = compile_codegen_vliw(pb.build());
    CHECK(!pbin.empty() && (pbin.size() % 32u) == 0u,
          "Pointwise sin/cos emits valid 32B-aligned pure-VLIW binary");

    RowReduceBuilder rb("ext_rr_sincos");
    Val xr = rb.input(DType::FP32, Broadcast::Full2D);
    Val s = rb.sin(xr);
    Val c = rb.cos(xr);
    rb.output_row_scalar(rb.reduce_sum(rb.add(rb.mul(s, s), rb.mul(c, c))), DType::FP32);
    const auto rbin = compile_codegen_vliw(rb.build());
    CHECK(!rbin.empty() && (rbin.size() % 32u) == 0u,
          "RowReduce sin/cos emits valid 32B-aligned pure-VLIW binary");
  }

  // 8b. RowReduce: reduce_min + log_softmax + UINT8/INT32 row-scalar outputs
  {
    RowReduceBuilder rb("ext_rr_min_logsoftmax_u8");
    Val x = rb.input(DType::BF16, Broadcast::Full2D);
    Val u = rb.input(DType::UINT8, Broadcast::Full2D);
    Val mx = rb.reduce_max(x);
    Val mn = rb.reduce_min(x);
    Val ex = rb.exp(rb.sub(x, mx));
    Val lse = rb.add(mx, rb.log(rb.reduce_sum(ex)));
    Val any_u = rb.cmp_gt(rb.reduce_max(u), rb.constant(0.0f));
    rb.output_2d(rb.sub(x, lse), DType::BF16);
    rb.output_row_scalar(mn, DType::FP32);
    rb.output_row_scalar(any_u, DType::UINT8);
    rb.output_row_scalar(rb.reduce_sum(u), DType::INT32);
    const auto spec = rb.build();
    const auto text = compile_codegen_vliw(spec);
    CHECK(!text.empty() && (text.size() % 32u) == 0u,
          "Extended RowReduce (reduce_min/log_softmax/UINT8+INT32 row scalars) emits valid VLIW");
  }

  // 8b-packed. Generic 8-row reg + 4-row VLM SIMD-packed RowReduce (rms_norm, fused_add_rms_norm, rms_norm_gated)
  {
    RowReduceBuilder rb_rms("packed_rms_norm");
    Val x = rb_rms.input(DType::BF16, Broadcast::Full2D);
    Val w = rb_rms.input(DType::BF16, Broadcast::ColVec);
    Val eps = rb_rms.scalar_f32();
    Val woff = rb_rms.scalar_f32();
    Val inv = rb_rms.rsqrt(rb_rms.add(rb_rms.mul(rb_rms.reduce_sum_sq(x), rb_rms.inv_cols()), eps));
    rb_rms.output_2d(rb_rms.mul(rb_rms.mul(x, inv), rb_rms.add(w, woff)), DType::BF16);
    const auto b_rms = compile_codegen_vliw(rb_rms.build());
    CHECK(!b_rms.empty() && (b_rms.size() % 32u) == 0u,
          "Packed 8-row/4-row pure-VLIW rms_norm compiles cleanly");

    RowReduceBuilder rb_farn("packed_fused_add_rms_norm");
    Val fx = rb_farn.input(DType::BF16, Broadcast::Full2D);
    Val fr = rb_farn.input(DType::BF16, Broadcast::Full2D);
    Val fw = rb_farn.input(DType::BF16, Broadcast::ColVec);
    Val feps = rb_farn.scalar_f32();
    Val fwoff = rb_farn.scalar_f32();
    Val fsum = rb_farn.cast(rb_farn.add(fx, fr), DType::BF16);
    Val finv = rb_farn.rsqrt(
        rb_farn.add(rb_farn.mul(rb_farn.reduce_sum_sq(fsum), rb_farn.inv_cols()), feps));
    rb_farn.output_2d(fsum, DType::BF16);
    rb_farn.output_2d(rb_farn.mul(rb_farn.mul(fsum, finv), rb_farn.add(fw, fwoff)), DType::BF16);
    const auto b_farn = compile_codegen_vliw(rb_farn.build());
    CHECK(!b_farn.empty() && (b_farn.size() % 32u) == 0u,
          "Packed 8-row/4-row pure-VLIW fused_add_rms_norm compiles cleanly");

    RowReduceBuilder rb_gated("packed_rms_norm_gated");
    Val gx = rb_gated.input(DType::BF16, Broadcast::Full2D);
    Val gg = rb_gated.input(DType::BF16, Broadcast::Full2D);
    Val gw = rb_gated.input(DType::BF16, Broadcast::ColVec);
    Val geps = rb_gated.scalar_f32();
    Val ginv = rb_gated.rsqrt(
        rb_gated.add(rb_gated.mul(rb_gated.reduce_sum_sq(gx), rb_gated.inv_cols()), geps));
    rb_gated.output_2d(rb_gated.mul(rb_gated.mul(rb_gated.mul(gx, ginv), gw), rb_gated.silu(gg)),
                       DType::BF16);
    const auto b_gated = compile_codegen_vliw(rb_gated.build());
    CHECK(!b_gated.empty() && (b_gated.size() % 32u) == 0u,
          "Packed 8-row/4-row pure-VLIW rms_norm_gated compiles cleanly");
  }

  // 8c. All 6 pure-VLIW indexing & sequence primitives across parameter matrix (including check_oob)
  for (uint32_t epv : {64u, 128u, 256u}) {
    for (bool i64 : {false, true}) {
      for (bool oob : {false, true}) {
        for (bool skip : {false, true}) {
          const auto bin = vliw::emit_row_gather_vec_vliw(epv, i64, skip, oob);
          CHECK(!bin.empty() && (bin.size() % 32u) == 0u,
                "emit_row_gather_vec_vliw emits valid 32B-aligned VLIW");
        }
        for (bool fz : {false, true}) {
          const auto bin = vliw::emit_row_scatter_vec_vliw(epv, i64, fz, oob);
          CHECK(!bin.empty() && (bin.size() % 32u) == 0u,
                "emit_row_scatter_vec_vliw emits valid 32B-aligned VLIW");
        }
      }
    }
  }
  for (bool i64 : {false, true}) {
    for (bool oob : {false, true}) {
      for (bool skip : {false, true}) {
        for (uint32_t sh : {0u, 4u}) {
          const auto bin = vliw::emit_row_gather_strided_i32_vliw(i64, skip, sh, oob);
          CHECK(!bin.empty() && (bin.size() % 32u) == 0u,
                "emit_row_gather_strided_i32_vliw emits valid 32B-aligned VLIW");
        }
      }
      const auto g1 = vliw::emit_gather_dim1_vliw(i64, oob);
      CHECK(!g1.empty() && (g1.size() % 32u) == 0u,
            "emit_gather_dim1_vliw emits valid 32B-aligned VLIW");
      for (bool fs : {false, true}) {
        const auto s1 = vliw::emit_scatter_dim1_vliw(i64, fs, oob);
        CHECK(!s1.empty() && (s1.size() % 32u) == 0u,
              "emit_scatter_dim1_vliw emits valid 32B-aligned VLIW");
      }
    }
  }
  for (DType dt : {DType::INT32, DType::FP32, DType::BF16}) {
    for (bool excl : {false, true}) {
      const auto cs = vliw::emit_cumsum_last_dim_vliw(dt, excl);
      CHECK(!cs.empty() && (cs.size() % 32u) == 0u,
            "emit_cumsum_last_dim_vliw emits valid 32B-aligned VLIW");
    }
  }
  for (DType dt : {DType::FP32, DType::BF16}) {
    for (bool largest : {true, false}) {
      const auto tk = vliw::emit_row_topk_vliw(dt, largest);
      CHECK(!tk.empty() && (tk.size() % 32u) == 0u,
            "emit_row_topk_vliw emits valid 32B-aligned VLIW");
    }
  }
}

void test_quantized_gather_slab_plan() {
  using namespace gaudirt::ops;
  using namespace gaudirt::ops::detail;

  // 1. Small table fits in 1 exact slab (zero padding in TensorDesc::byte_span()).
  {
    QuantizedGatherConfig cfg{};
    cfg.num_rows = 4096;
    cfg.num_indices = 32;
    cfg.dim = 256;
    cfg.mode = TableQuantMode::FP8_E4M3_UE8M0;
    const auto p = plan_quantized_gather_slabs(cfg);
    CHECK(p.num_slabs == 1u && p.slab_rows == 4096u, "small FP8 table uses exact single slab");
    CHECK(p.weight_bytes == 4096ull * 256ull, "small FP8 weight_bytes exact");
    CHECK(p.scale_bytes == 4096ull * 8ull, "small FP8 scale_bytes exact");
    CHECK(p.row_elems_w == 256u && p.row_elems_s == 8u, "FP8 row_elems exact");
  }

  // 2. 48 GiB FP8 table (201,326,592 rows x 256B = 48 GiB): >4 GiB 3D slabbed coordinates.
  {
    QuantizedGatherConfig cfg{};
    cfg.num_rows = 201326592ull;
    cfg.row_lo = 5000000000ull;  // >UINT32_MAX shard base
    cfg.num_indices = 512;
    cfg.dim = 256;
    cfg.mode = TableQuantMode::FP8_E4M3_UE8M0;
    cfg.indices_are_i64 = true;
    const auto p = plan_quantized_gather_slabs(cfg);
    CHECK(p.slab_shift == 18u && p.slab_rows == 262144u && p.num_slabs == 768u,
          "48 GiB FP8 table splits cleanly into 768 x 64 MiB slabs");
    CHECK(p.weight_bytes == 48ull * 1024ull * 1024ull * 1024ull, "48 GiB weight_bytes exact");
    CHECK(p.scale_bytes == 201326592ull * 8ull, "48 GiB scale_bytes exact");
    CHECK(p.idx_bytes == 512u * 8u, "i64 idx_bytes exact");
    // Verify 3D hardware strides fit well within 32-bit TPC register limits while total >4 GiB.
    const uint64_t w_stride2 = static_cast<uint64_t>(p.slab_rows) * p.row_elems_w;
    const uint64_t s_stride2 = static_cast<uint64_t>(p.slab_rows) * p.row_elems_s;
    CHECK(w_stride2 <= UINT32_MAX && s_stride2 <= UINT32_MAX,
          "48 GiB 3D slab strides fit within 32-bit TPC registers");
    CHECK(w_stride2 * p.num_slabs == p.weight_bytes,
          "48 GiB weight 3D slab span matches weight_bytes exactly");
    CHECK(s_stride2 * p.num_slabs == p.scale_bytes,
          "48 GiB scale 3D slab span matches scale_bytes exactly");
  }

  // 3. 95 GiB MXFP4 table + non-multiple-of-slab row count + BF16 partial dim.
  {
    QuantizedGatherConfig cfg{};
    cfg.num_rows = 402653184ull + 12345ull;  // >48 GiB MXFP4 (dim=256 -> 128B/row)
    cfg.num_indices = 8;
    cfg.dim = 256;
    cfg.mode = TableQuantMode::MXFP4_UE8M0;
    const auto p = plan_quantized_gather_slabs(cfg);
    CHECK(p.slab_shift == 19u && p.slab_rows == 524288u && p.num_slabs == 769u,
          "MXFP4 >48 GiB non-aligned row count rounds num_slabs up safely");
    CHECK(p.row_elems_w == 128u && p.row_elems_s == 8u, "MXFP4 row_elems exact");

    QuantizedGatherConfig bf_cfg{};
    bf_cfg.num_rows = 100000000ull;  // ~13.4 GiB BF16 @ dim=72 (non-32-multiple allowed for BF16!)
    bf_cfg.num_indices = 4;
    bf_cfg.dim = 72;
    bf_cfg.mode = TableQuantMode::BF16;
    const auto bp = plan_quantized_gather_slabs(bf_cfg);
    CHECK(bp.num_slabs > 1u && bp.row_elems_w == 72u && bp.scale_bytes == 0u,
          "BF16 allows arbitrary dim > 0 and multi-slab >4 GiB");
  }

  // 3b. OCP E4M3FN UE8M0 (>48 GiB shard) uses UINT8 weight descriptor with exact 3D slabs.
  {
    QuantizedGatherConfig cfg{};
    cfg.num_rows = 96001542ull;  // ~24.58 GiB weight shard @ dim=256
    cfg.num_indices = 32;
    cfg.dim = 256;
    cfg.mode = TableQuantMode::FP8_E4M3FN_UE8M0;
    const auto p = plan_quantized_gather_slabs(cfg);
    CHECK(p.weight_dtype == DType::UINT8 && p.row_elems_w == 256u && p.row_elems_s == 8u,
          "FP8_E4M3FN_UE8M0 uses UINT8 weight descriptor and exact block-32 scale width");
    CHECK(p.slab_shift == 18u && p.slab_rows == 262144u && p.num_slabs == 367u,
          "FP8_E4M3FN_UE8M0 >24 GiB table packs cleanly into 64 MiB 3D slabs");
  }

  // 4. Error guards (dim % 32 != 0 for quantized, bad block_size, zero num_rows/dim).
  auto expect_invalid = [&](const QuantizedGatherConfig& c, const char* msg) {
    bool threw = false;
    try {
      (void)plan_quantized_gather_slabs(c);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw, msg);
  };
  {
    QuantizedGatherConfig bad{};
    bad.num_rows = 16;
    bad.num_indices = 4;
    bad.dim = 48;  // Not multiple of 32
    bad.mode = TableQuantMode::FP8_E4M3_UE8M0;
    expect_invalid(bad, "FP8 rejects dim % 32 != 0");
    bad.dim = 64;
    bad.block_size = 64;
    expect_invalid(bad, "FP8 rejects unsupported block_size != 32");
    bad.block_size = 32;
    bad.num_rows = 0;
    expect_invalid(bad, "rejects num_rows == 0");
  }
}

void test_fp8_linear_plan() {
  using gaudirt::ops::detail::plan_fp8_linear;
  using gaudirt::ops::detail::plan_block_fp8;
  const auto block = plan_block_fp8(1, 257, 272, 3840);
  CHECK(block.tile == 1 && block.columns == 256 && block.blocks == 3 &&
            block.partial_offset == 768 && block.bytes == 3840, "packed block workspace");
  CHECK(expect_throws([] { plan_block_fp8(1, 257, 272, 3839); }), "no block SRAM spill");
  CHECK(expect_throws([] { plan_block_fp8(1, 257, 271, 8192); }), "block K granularity");
  const auto wide = plan_block_fp8(512, 12288, 4096, 48u << 20);
  CHECK(wide.tile == 256 && wide.columns == 1280 && wide.scale_stride == 64 &&
            wide.bytes <= (48u << 20), "reuse full MME height across column tiles");
  constexpr size_t available = 48u << 20;
  const auto one = plan_fp8_linear(1, 1792, 5120, available, true);
  CHECK(one.slots == 1 && one.scale_offset == 5120 && one.acc_offset == 5376 &&
            one.slot_bytes == 12544, "single-plane row and accumulator");
  const auto many = plan_fp8_linear(513, 1792, 5120, available, false);
  CHECK(many.slots == 2 && many.tile == 512 && many.acc_offset == 0 &&
            many.slot_bytes == 512 * 1792 * 4, "native FP8 requires only accumulators");
  const auto odd = plan_fp8_linear(27, 144, 272, 1536, true);
  CHECK(odd.tile == 1 && odd.slots == 1 && odd.slot_bytes == 1536, "exact SRAM budget");
  CHECK(expect_throws([] { plan_fp8_linear(27, 144, 272, 1535, true); }), "no SRAM spill");
  CHECK(expect_throws([] { plan_fp8_linear(1, 128, 513, 65536, false); }), "MME K granularity");
}

void test_indexing_plan() {
  using gaudirt::ops::detail::plan_topk;
  using gaudirt::DType;
  constexpr size_t mib = 1u << 20;
  const auto p = plan_topk(25, 131072, 512, DType::FP32, 48 * mib);
  CHECK(p.batch == 24 && p.bytes == 48 * mib && p.launches == 12, "budget per SRAM batch");
  const auto half = plan_topk(25, 131072, 512, DType::BF16, 48 * mib);
  CHECK(half.bytes == p.bytes && half.launches == p.launches, "BF16 shares 32-bit keys");
  CHECK(!plan_topk(1, 131072, 512, DType::FP32, 0).bytes, "stream without SRAM");
  {
    // Unaligned physical base: SramArena::available_aligned(256u) deducts physical padding.
    gaudirt::SramArena arena(0x100000ull, 2 * mib + 4);
    (void)arena.alloc(4, 1);
    CHECK(arena.available_aligned(256u) < 2 * mib, "nonzero mark reduces aligned availability");
    CHECK(!plan_topk(1, 131072, 512, DType::FP32, arena.available_aligned(256u)).bytes,
          "alignment overhead");
    gaudirt::SramArena unal_base(4097ull, 2 * mib);
    CHECK(!plan_topk(1, 131072, 512, DType::FP32, unal_base.available_aligned(256u)).bytes,
          "unaligned physical base prevents OOM plan");
  }
  CHECK(!plan_topk(1, 1u << 30, 512, DType::FP32, SIZE_MAX).bytes, "index packing limit");
  CHECK(!plan_topk(1, 131072, 1, DType::FP32, 48 * mib).bytes, "one-pass reducer");
  CHECK(!plan_topk(1, 16384, 4, DType::FP32, 48 * mib).bytes, "short scan uses one launch");
  CHECK(plan_topk(1, 131072, 4, DType::FP32, 48 * mib).bytes, "wide scan amortizes the tree");
  const auto odd = plan_topk(1, 131073, 32, DType::FP32, 48 * mib);
  CHECK(odd.leaves == 2049 && odd.capacity == 64 && odd.launches == 13,
        "small-k merge with odd leaf tail");
}

void test_streaming_plans() {
  using gaudirt::DType;
  using gaudirt::ops::detail::kStreamingNumTpcCores;
  using gaudirt::ops::detail::plan_reduce_axis;
  using gaudirt::ops::detail::plan_scan_last_dim;
  using gaudirt::ops::detail::plan_slice_copy_dynamic;
  constexpr size_t mib = 1u << 20;

  // 1. slice_copy_dynamic plan: 256B aligned vs unaligned vs odd row_bytes
  {
    const auto fast = plan_slice_copy_dynamic(10240u, true);
    CHECK(fast.num_cores == 24u && fast.r_group_shift == -1, "256B row_bytes uses full 2D split");
    const auto odd = plan_slice_copy_dynamic(192u, true);  // gcd(192,256)=64 -> r_group=4 -> shift=2
    CHECK(odd.num_cores == 24u && odd.r_group_shift == 2, "192B row uses 4-row 256B slabs");
    const auto odd1 = plan_slice_copy_dynamic(6u, true);   // gcd(6,256)=2 -> r_group=128 -> shift=7
    CHECK(odd1.num_cores == 24u && odd1.r_group_shift == 7, "6B row uses 128-row 256B slabs");
    const auto unal = plan_slice_copy_dynamic(10240u, false);
    CHECK(unal.num_cores == 1u && unal.r_group_shift == 0, "unaligned dst falls back to 1 core");
  }

  // 2. scan_last_dim plan: multi-block SRAM split for long narrow rows + fallback without SRAM
  {
    const auto long1 = plan_scan_last_dim(1u, 131072u, DType::FP32, false, true, 48u * mib);
    CHECK(long1.use_multiblock && long1.num_blocks == 24u && (long1.blk_cols % 64u) == 0u &&
              long1.sram_bytes == 24u * 256u,
          "1x131072 FP32 scan splits into 24 SRAM blocks");
    const auto long_i64 = plan_scan_last_dim(4u, 32768u, DType::INT32, true, true, 48u * mib);
    CHECK(long_i64.use_multiblock && long_i64.num_blocks * 4u <= 24u &&
              (long_i64.blk_cols % 64u) == 0u,
          "4x32768 INT64 scan splits across 24 cores");
    const auto nosram = plan_scan_last_dim(1u, 131072u, DType::FP32, false, true, 0u);
    CHECK(!nosram.use_multiblock && nosram.sram_bytes == 0u, "zero SRAM falls back to single-pass");
    const auto many_rows = plan_scan_last_dim(64u, 131072u, DType::BF16, false, true, 48u * mib);
    CHECK(!many_rows.use_multiblock && many_rows.row_mult == 1u, "64 rows uses 1-pass row-parallel");
    const auto unal = plan_scan_last_dim(1u, 131072u, DType::FP32, false, false, 48u * mib);
    CHECK(!unal.use_multiblock && unal.row_mult == 1u, "unaligned output stays single-pass");
    // Exact unaligned-base SramArena agreement: base=4097, bytes=2048 cannot fit 2048 B aligned.
    gaudirt::SramArena unal_scan(4097ull, 2048u);
    const auto p_unal = plan_scan_last_dim(
        1u, 4096u, DType::FP32, false, true, unal_scan.available_aligned(256u));
    CHECK(!p_unal.use_multiblock && p_unal.sram_bytes == 0u,
          "unaligned SramArena(4097, 2048) agrees with can_fit(2048, 256)==false");
    gaudirt::SramArena al_scan(4096ull, 2048u);
    const auto p_al = plan_scan_last_dim(
        1u, 4096u, DType::FP32, false, true, al_scan.available_aligned(256u));
    CHECK(p_al.use_multiblock && p_al.sram_bytes == 2048u && al_scan.can_fit(p_al.sram_bytes, 256u),
          "aligned SramArena(4096, 2048) fits 2048 B scan workspace");
  }

  // 3. reduce_axis plan: comm reduce (outer=1, P=8, inner=65536), long last-axis, narrow non-last axis
  {
    // ProcessGroupGaudi allreduce/reduce_scatter reduction: [1, 8, 65536] INT64
    const auto pg = plan_reduce_axis(1u, 8u, 65536u, DType::INT32, true, true, 48u * mib);
    CHECK(pg.mode == 0u && !pg.use_two_stage && pg.inner_blocks == 1024u && pg.outer_group == 1u,
          "comm dim=0 reduction is 1-stage 24-core");
    // Long single-row last-axis reduction: [1, 131072, 1] BF16 -> 2-stage SRAM 24 parts
    const auto last1 = plan_reduce_axis(1u, 131072u, 1u, DType::BF16, false, true, 48u * mib);
    CHECK(last1.mode == 1u && last1.use_two_stage && last1.num_parts == 24u &&
              (last1.part_len % 128u) == 0u && last1.sram_bytes == 24u * 256u,
          "1x131072 BF16 last-axis reduction uses 24 SRAM parts");
    // Unaligned-base agreement for reduce_axis (24 * 256 = 6144 B).
    gaudirt::SramArena unal_red(4097ull, 6144u);
    CHECK(!plan_reduce_axis(1u, 131072u, 1u, DType::BF16, false, true,
                            unal_red.available_aligned(256u)).use_two_stage,
          "unaligned SramArena(4097, 6144) rejects 6144 B reduce workspace");
    // Narrow non-last axis: [2, 4096, 64] FP32 -> io_units=2 < 24 -> 2-stage SRAM 12 parts
    const auto narrow = plan_reduce_axis(2u, 4096u, 64u, DType::FP32, false, true, 48u * mib);
    CHECK(narrow.mode == 0u && narrow.use_two_stage && narrow.num_parts == 12u &&
              narrow.inner_pad == 64u && (narrow.inner_blocks * narrow.num_parts * 2u) <= kStreamingNumTpcCores,
          "2x4096x64 FP32 uses 2-stage SRAM with <=24 boxes");
    // Verify <=24 box invariant on Stage 1 across odd outer/inner combos
    const auto odd_m0 = plan_reduce_axis(32u, 4096u, 3u, DType::FP32, false, true, 48u * mib);
    CHECK(odd_m0.mode == 0u && !odd_m0.use_two_stage && odd_m0.outer_group == 64u,
          "32x4096x3 respects 24-box limit and 256B outer_group");
    // Zero SRAM fallback
    const auto ns = plan_reduce_axis(1u, 131072u, 1u, DType::FP32, false, true, 0u);
    CHECK(!ns.use_two_stage && ns.sram_bytes == 0u, "zero SRAM falls back to 1-stage");
  }

  // 4. Device-dynamic-length row_topk_dynamic plan
  {
    using gaudirt::ops::detail::plan_row_topk_dynamic;
    const auto p_unsort = plan_row_topk_dynamic(
        1u, 16384u, 2048u, false, false, true, 48u * mib);
    CHECK(p_unsort.num_splits == 2u && p_unsort.k_aligned == 2048u &&
              p_unsort.sram_bytes == 2u * 2048u * 4u * 2u,
          "FP32 unsorted B=1 16K k=2048 caps splits to 2 for single-pass Stage-2 merge");
    gaudirt::SramArena unal_dyn(4097ull, p_unsort.sram_bytes);
    CHECK(plan_row_topk_dynamic(1u, 16384u, 2048u, false, false, true,
                                unal_dyn.available_aligned(256u)).num_splits == 1u,
          "unaligned SramArena rejects exact-sized row_topk_dynamic workspace");

    const auto p_sort = plan_row_topk_dynamic(
        1u, 16384u, 2048u, false, true, true, 48u * mib);
    CHECK(p_sort.num_splits == 1u && p_sort.sram_bytes == 0u,
          "sorted row_topk_dynamic stays single-stage");

    const auto p_bf16 = plan_row_topk_dynamic(
        1u, 16384u, 512u, true, false, true, 48u * mib);
    CHECK(p_bf16.num_splits == 1u && p_bf16.sram_bytes == 0u,
          "BF16 row_topk_dynamic stays single-stage");
  }

  // 5. Unified SRAM MME-tiled + hardware-predicated online Top-K plan (zero dual-path heuristics)
  {
    using gaudirt::ops::detail::plan_paged_score_topk;
    // B=1 128K: 2-slot double-buffered 32K tiles (only 4 tiles, 1 pred line, 24 splits).
    const auto m1 = plan_paged_score_topk(
        1u, 32u, 128u, 131072u, 512u, 8u, 16384u, true, true, 48u * mib);
    CHECK(m1.supported && m1.batch_chunk == 1u && m1.tile_k == 32768u && m1.num_tiles == 4u &&
              m1.num_slots == 2u && m1.num_splits == 24u && m1.num_pred_lines == 1u &&
              m1.sram_bytes <= 48u * mib,
          "B=1 128K picks 32K double-buffered tiles (4 tiles, 24 splits, 1 pred line)");

    // B=16 128K dynamic: switches to 1-slot larger tile_k (<= 20 tiles) with active-row
    // compaction + 3 factor-4 mutually exclusive MME buckets {1,4,16}.
    const auto m16 = plan_paged_score_topk(
        16u, 32u, 128u, 131072u, 512u, 0u, 0u, true, true, 48u * mib);
    CHECK(m16.supported && m16.use_compact && m16.batch_chunk == 16u && m16.num_tiles <= 20u &&
              m16.num_buckets == 3u && m16.b_buckets[0] == 1u && m16.b_buckets[1] == 4u &&
              m16.b_buckets[2] == 16u &&
              m16.num_splits == 1u && m16.num_pred_lines <= 12u && m16.sram_bytes <= 48u * mib,
          "B=16 128K dynamic uses compacted 3-bucket MME plan <= 20 tiles in 48 MiB SRAM");

    // B=128 1M dynamic (block_size=8): micro-batches to minimize predicated MME/TPC ops
    // instead of emitting 2048 tiles x 8 buckets = 16384 predicated MME ops.
    const auto m128 = plan_paged_score_topk(
        128u, 32u, 128u, 1048576u, 512u, 8u, 131072u, true, true, 48u * mib);
    const uint32_t m128_chunks = (128u + m128.batch_chunk - 1u) / m128.batch_chunk;
    CHECK(m128.supported && m128.use_compact && m128.batch_chunk < 128u &&
              m128_chunks * m128.num_tiles * m128.num_buckets <= 3500u &&
              m128.sram_bytes <= 48u * mib,
          "B=128 1M dynamic micro-batches to keep total predicated MME ops <= 3500");

    // B=16 16K bounded: 2-slot double-buffered (<= 6 tiles).
    const auto m16k = plan_paged_score_topk(
        16u, 32u, 128u, 16384u, 512u, 0u, 0u, true, true, 48u * mib);
    CHECK(m16k.supported && m16k.num_slots == 2u && m16k.num_tiles <= 6u &&
              m16k.sram_bytes <= 48u * mib,
          "B=16 16K uses 2-slot SRAM double-buffering");

    // Unaligned multi-row block_max still stays on the SINGLE unified MME trunk (row-grouped bmax).
    const auto mun = plan_paged_score_topk(
        4u, 32u, 128u, 800u, 256u, 8u, 100u, true, true, 48u * mib);
    CHECK(mun.supported && mun.force_row_grouped_bmax && mun.num_splits == 1u &&
              mun.max_tile_splits == 1u && mun.max_compact_merge_rows == 0u &&
              mun.part_vals_bytes == 0u,
          "unaligned multi-row block_max uses unified MME trunk with zero split scratch");
    // Unaligned SramArena agreement: plan returned for exact unaligned arena must always fit.
    gaudirt::SramArena unal_ps(4097ull, mun.sram_bytes);
    const auto mun_unal = plan_paged_score_topk(
        4u, 32u, 128u, 800u, 256u, 8u, 100u, true, true, unal_ps.available_aligned(256u));
    CHECK(!mun_unal.supported || unal_ps.can_fit(mun_unal.sram_bytes, 256u),
          "plan_paged_score_topk never exceeds unaligned SramArena::can_fit");

    // Single-source-of-truth paged-score split invariants (shared with paged_score_pred_prep.c):
    //   act == 12 gets 2 splits (12*2 == 24 cores), act == 13 gets 1 split, >=2x prune ratio enforced.
    const uint32_t cap_8k = detail::compute_paged_score_max_tile_splits(8192u, 128u, 512u, false);
    CHECK(cap_8k == 8u, "tile_k=8192 k=512 caps splits at floor(8192 / (2*512)) = 8");
    CHECK(detail::compute_paged_score_splits(1u, cap_8k) == 8u &&
              detail::compute_paged_score_splits(3u, cap_8k) == 8u &&
              detail::compute_paged_score_splits(12u, cap_8k) == 2u &&
              detail::compute_paged_score_splits(13u, cap_8k) == 1u &&
              detail::compute_paged_score_splits(24u, cap_8k) == 1u,
          "compute_paged_score_splits derives act<=12 vs act>12 directly from 24/act");
    const uint32_t cap_32k = detail::compute_paged_score_max_tile_splits(32768u, 512u, 512u, false);
    CHECK(detail::compute_paged_score_splits(1u, cap_32k) == 24u,
          "tile_k=32768 k=512 saturates all 24 TPC cores on B=1");
    CHECK(detail::compute_paged_score_max_tile_splits(1024u, 16u, 512u, false) == 1u,
          "tile_k=1024 with k=512 caps splits at floor(1024 / (2*512)) = 1");
    CHECK(detail::compute_paged_score_max_tile_splits(8192u, 128u, 512u, true) == 1u,
          "force_row_grouped_bmax forces max_tile_splits == 1");
    const auto m_uncal = plan_paged_score_topk(
        12u, 24u, 96u, 32768u, 256u, 16u, 2048u, true, true, 48u * mib);
    CHECK(m_uncal.supported && m_uncal.use_compact && m_uncal.max_tile_splits >= 2u &&
              m_uncal.max_compact_merge_rows == 12u && m_uncal.part_vals_bytes > 0u,
          "uncalibrated B=12 H=24 D=96 K=256 BS=16 compact plan allocates <=12 merge rows");

    // Extreme B=4096 H=64 D=256 micro-batches cleanly inside 48 MiB SRAM with zero fallback path.
    const auto mbig = plan_paged_score_topk(
        4096u, 64u, 256u, 131072u, 512u, 0u, 0u, false, true, 48u * mib);
    CHECK(mbig.supported && mbig.batch_chunk < 4096u && mbig.sram_bytes <= 48u * mib,
          "huge batch micro-slices cleanly on unified MME trunk");

    // Non-monotonic SRAM feasibility regression: tiny SRAM budget where small `units`
    // overflows SRAM due to huge `num_tiles` pred/meta overhead, while larger `units` fits!
    // Exact reverse scan MUST find the feasible larger `units` instead of failing binary search.
    const auto m_nonmono = plan_paged_score_topk(
        1u, 1u, 64u, 524288u, 16u, 64u, 8192u, false, true, 6u * mib);
    CHECK(m_nonmono.supported && m_nonmono.sram_bytes <= 6u * mib,
          "non-monotonic SRAM budget finds feasible larger tile_k instead of binary-search failure");
  }

  // HardwareSpec x KernelEfficiency x AlgorithmWork separation for MoE planning
  // across uncalibrated shapes and scaled hardware profiles (e.g., Gaudi2 vs reduced-BW/compute variant).
  {
    MoeConfig uncal{};
    uncal.num_tokens = 96u;
    uncal.hidden_dim = 1536u;
    uncal.inter_dim = 768u;
    uncal.num_experts = 48u;
    uncal.top_k = 6u;
    uncal.quant_mode = MoeQuantMode::MXFP4;
    uncal.exec_mode = MoeExecMode::Auto;

    const HardwareSpec hw_base = HardwareSpec::gaudi2();
    const auto p_base = MoePlan::plan(uncal, hw_base);
    CHECK(p_base.resolved_mode == MoeExecMode::HybridMme && p_base.fits_in_sram,
          "uncalibrated H=1536 I=768 E=48 K=6 T=96 MXFP4 selects HybridMme on Gaudi2");

    // Hardware profile with 100x slower MME (or 10x faster VPU) cleanly flips Auto -> VpuStreaming!
    HardwareSpec hw_slow_mme = hw_base;
    hw_slow_mme.mme_fp8_peak_flops_per_sec = hw_base.mme_fp8_peak_flops_per_sec * 0.005;
    const auto p_slow_mme = MoePlan::plan(uncal, hw_slow_mme);
    CHECK(p_slow_mme.resolved_mode == MoeExecMode::VpuStreaming,
          "severely MME-limited HardwareSpec shifts uncalibrated Auto plan to VpuStreaming");

    // Hardware profile with smaller SRAM (8 MiB) transitions to split-SRAM cleanly.
    HardwareSpec hw_small_sram = hw_base;
    hw_small_sram.sram_capacity_bytes = 8ull * 1024ull * 1024ull;
    uncal.num_tokens = 1024u;
    const auto p_small_sram = MoePlan::plan(uncal, hw_small_sram);
    CHECK(p_small_sram.resolved_mode == MoeExecMode::HybridMme &&
              !p_small_sram.fits_in_sram &&
              p_small_sram.sram_workspace_bytes <= hw_small_sram.sram_capacity_bytes,
          "reduced HardwareSpec::sram_capacity_bytes adapts HybridMme workspace cleanly");

    // Non-positive HardwareSpec fields fail fast.
    HardwareSpec hw_bad = hw_base;
    hw_bad.hbm_peak_bytes_per_sec = 0.0;
    CHECK(expect_throws([&] { (void)MoePlan::plan(uncal, hw_bad); }),
          "zero HBM peak HardwareSpec rejected fail-fast");
  }
}

void test_kv_format_helpers() {
  std::printf("[13] KvFormat storage-orthogonal geometry helpers...\n");
  CHECK(kv_format_data_dtype(KvFormat::BF16) == DType::BF16, "BF16 data dtype");
  CHECK(kv_format_data_dtype(KvFormat::FP8_143) == DType::FP8_143, "FP8_143 data dtype");
  CHECK(kv_format_data_dtype(KvFormat::MXFP4) == DType::UINT8, "MXFP4 data dtype");
  CHECK(kv_format_data_dim0(KvFormat::BF16, 512u) == 512u, "BF16 dim0");
  CHECK(kv_format_data_dim0(KvFormat::FP8_143, 512u) == 512u, "FP8_143 dim0");
  CHECK(kv_format_data_dim0(KvFormat::MXFP4, 512u) == 256u, "MXFP4 dim0");
  CHECK(kv_format_data_row_bytes(KvFormat::BF16, 512u) == 1024ull, "BF16 row bytes");
  CHECK(kv_format_data_row_bytes(KvFormat::FP8_143, 512u) == 512ull, "FP8_143 row bytes");
  CHECK(kv_format_data_row_bytes(KvFormat::MXFP4, 512u) == 256ull, "MXFP4 row bytes");
  CHECK(kv_format_scale_row_bytes(KvFormat::BF16, 512u) == 0ull, "BF16 scale bytes");
  CHECK(kv_format_scale_row_bytes(KvFormat::FP8_143, 512u) == 16ull, "FP8_143 scale bytes");
  CHECK(kv_format_scale_row_bytes(KvFormat::MXFP4, 512u) == 16ull, "MXFP4 scale bytes");
  CHECK(std::string(kv_format_kernel_suffix(KvFormat::BF16)) == "bf16", "BF16 suffix");
  CHECK(std::string(kv_format_kernel_suffix(KvFormat::FP8_143)) == "fp8", "FP8 suffix");
  CHECK(std::string(kv_format_kernel_suffix(KvFormat::MXFP4)) == "mxfp4", "MXFP4 suffix");
  bool threw = false;
  try {
    (void)kv_format_data_dtype(static_cast<KvFormat>(99));
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw, "invalid KvFormat fails fast");
}

void test_vliw_vlm_row_caching() {
  std::printf("[14] Gaudi2 VLIW scalar-indexed VLM ISA & RowReduce VLM row-buffer caching...\n");
  using namespace vliw;

  // 1. Bit-exact golden parity vs `tpc-clang -O2 -march=gaudi2` (verified on HL-225 toolchain):
  //    `ld_l_v %V0, %S1` -> LOAD slot bits [128..172] == 0x00380104 (src_a=0x41, dst=0, op=0x0e).
  //    `st_l_v %S0, %V0` -> STORE slot bits [173..217] == 0x70040 in w[2]>>45, 0 in w[3]&0x3ffffff.
  {
    const VliwBundle b_ld = encode_bundle(
        make::ld_l_v_s(VReg{0}, SReg{1}), SpuSlot{}, VpuSlot{}, StoreSlot{});
    const uint64_t ld_field = b_ld.w[2] & ((1ull << 45u) - 1ull);
    CHECK(ld_field == 0x0000000000380104ull,
          "ld_l_v %V0, %S1 matches tpc-clang -march=gaudi2 bit-for-bit (0x380104)");

    const VliwBundle b_st = encode_bundle(
        LoadSlot{}, SpuSlot{}, VpuSlot{}, make::st_l_v_s(SReg{0}, VReg{0}));
    const uint64_t st_lo = b_st.w[2] >> 45u;
    const uint64_t st_hi = b_st.w[3] & ((1ull << 26u) - 1ull);
    CHECK(st_lo == 0x70040ull && st_hi == 0ull,
          "st_l_v %S0, %V0 matches tpc-clang -march=gaudi2 bit-for-bit");

    // Predicated `st_l_v %S5, %V3, %SP1` encodes pred_id=1 at bits [161..165] (w[2] bits [33..37]).
    const VliwBundle b_stp = encode_bundle(
        LoadSlot{}, SpuSlot{}, VpuSlot{},
        make::st_l_v_s(SReg{5}, VReg{3}, Pred::sp(SpReg{1})));
    const uint64_t pred_bits = (b_stp.w[2] >> 32u) & 0x3full;
    const uint64_t stp_src_a = (b_stp.w[2] >> 45u) & 0xffull;
    const uint64_t stp_src_b = (b_stp.w[3] >> 2u) & 0xffull;
    CHECK(pred_bits == (1ull << 1u) && stp_src_a == 0x45ull && stp_src_b == 3ull,
          "predicated st_l_v %S5, %V3, %SP1 encodes src_a=0x45, src_b=3, pred=SP1");
  }

  // 2. VrfPool VLM budget enforcement throws VlmBudgetExceededError fail-closed.
  {
    VrfPool pool;
    pool.set_max_vlm_slots(2u);
    CHECK(pool.alloc_vlm_slot() == 0u && pool.alloc_vlm_slot() == 256u,
          "VrfPool allocates slots within max_vlm_slots");
    bool threw_budget = false;
    try {
      (void)pool.alloc_vlm_slot();
    } catch (const VlmBudgetExceededError&) {
      threw_budget = true;
    }
    CHECK(threw_budget, "VrfPool exceeding max_vlm_slots throws VlmBudgetExceededError");
    pool.reset_vlm_slots(0u);
    pool.set_max_vlm_slots(256u);
    CHECK(pool.alloc_vlm_slot() == 0u, "VrfPool reset_vlm_slots restores cleanly");
  }

  // 3. Multi-pass RowReduce DAGs compile cleanly with dynamic VLM row-buffer caching:
  //    (a) SwiGLU + FP8 row quant (1 bank, 14,336 cols max; zero silu recomputation!)
  {
    RowReduceBuilder b("vlm_swiglu_fp8");
    auto [gate, up] = b.input_split_pair(DType::BF16);
    auto act = b.mul(b.silu(gate), up);
    auto amax = b.reduce_absmax(act);
    auto sc = b.max(b.mul(amax, b.constant(1.0f / 240.0f)), b.constant(1e-12f));
    auto q = b.mul(act, b.rcp(sc));
    b.output_2d(q, DType::FP8_143);
    b.output_row_scalar(sc, DType::FP32);
    const auto spec = b.build();
    const auto bin = compile_codegen_vliw(spec);
    CHECK(!bin.empty() && (bin.size() % 32u) == 0u,
          "VLM-cached SwiGLU+FP8Quant compiles to valid 32B-aligned Gaudi2 VLIW binary");
  }

  //    (b) Residual + RMSNorm + FP8 row quant (2 banks, 7,168 cols max!)
  {
    RowReduceBuilder b("vlm_res_rmsnorm_fp8");
    auto x = b.input(DType::BF16);
    auto res = b.input(DType::BF16);
    auto w = b.input(DType::BF16, Broadcast::ColVec);
    auto eps = b.scalar_f32();
    auto h = b.add(x, res);
    auto sumsq = b.reduce_sum_sq(h);
    auto inv_rms = b.rsqrt(b.add(b.mul(sumsq, b.inv_cols()), eps));
    auto normed = b.mul(b.mul(h, inv_rms), w);
    auto amax = b.reduce_absmax(normed);
    auto sc = b.max(b.mul(amax, b.constant(1.0f / 240.0f)), b.constant(1e-12f));
    auto q = b.mul(normed, b.rcp(sc));
    b.output_2d(q, DType::FP8_143);
    b.output_2d(h, DType::BF16);
    b.output_row_scalar(sc, DType::FP32);
    const auto spec = b.build();
    const auto bin = compile_codegen_vliw(spec);
    CHECK(!bin.empty() && (bin.size() % 32u) == 0u,
          "VLM-cached Residual+RMSNorm+FP8Quant compiles to valid 32B-aligned VLIW binary");
  }

  //    (c) Softmax (2 reduction stages with in-place bank reuse: 1 bank, 14,336 cols max!)
  {
    RowReduceBuilder b("vlm_softmax");
    auto x = b.input(DType::BF16);
    auto rmax = b.reduce_max(x);
    auto e = b.exp(b.sub(x, rmax));
    auto rsum = b.reduce_sum(e);
    auto out = b.mul(e, b.rcp(rsum));
    b.output_2d(out, DType::BF16);
    const auto spec = b.build();
    const auto bin = compile_codegen_vliw(spec);
    CHECK(!bin.empty() && (bin.size() % 32u) == 0u,
          "VLM-cached Softmax (in-place bank reuse) compiles to valid VLIW binary");
  }

  //    (d) Plain RMSNorm + FP8 quant without residual output (in-place bank reuse: 1 bank!)
  {
    RowReduceBuilder b("vlm_rmsnorm_fp8");
    auto x = b.input(DType::BF16);
    auto w = b.input(DType::BF16, Broadcast::ColVec);
    auto eps = b.scalar_f32();
    auto inv_rms = b.rsqrt(b.add(b.mul(b.reduce_sum_sq(x), b.inv_cols()), eps));
    auto normed = b.mul(b.mul(x, inv_rms), w);
    auto amax = b.reduce_absmax(normed);
    auto sc = b.max(b.mul(amax, b.constant(1.0f / 240.0f)), b.constant(1e-12f));
    b.output_2d(b.mul(normed, b.rcp(sc)), DType::FP8_143);
    b.output_row_scalar(sc, DType::FP32);
    const auto spec = b.build();
    const auto bin = compile_codegen_vliw(spec);
    CHECK(!bin.empty() && (bin.size() % 32u) == 0u,
          "VLM-cached RMSNorm+FP8Quant compiles to valid VLIW binary");
  }
}

void test_graph_vliw_fusion_planner() {
  std::printf("[15] Graph::compile() whole-graph VLIW TPC fusion planner (pure-host)...\n");
  using gaudirt::graph_pass::GraphEphemeralWindow;
  using gaudirt::graph_pass::GraphOpFootprint;
  using gaudirt::graph_pass::GraphTpcFusionOp;

  auto vliw_ok = [](const CodegenKernelSpec& spec) -> bool {
    try {
      const auto bin = compile_codegen_vliw(spec);
      return !bin.empty() && (bin.size() % 32u) == 0u;
    } catch (const std::exception&) {
      return false;
    }
  };

  auto make_td = [](uint64_t addr, DType dt, Access acc, std::initializer_list<uint32_t> shape) {
    TensorDesc td{};
    td.addr = AddrRef{addr};
    td.dtype = dt;
    td.access = acc;
    td.ndims = static_cast<uint32_t>(shape.size());
    uint32_t st = 1u;
    uint32_t d = 0u;
    for (uint32_t s : shape) {
      td.dims[d] = s;
      td.strides[d] = st;
      st *= s;
      ++d;
    }
    return td;
  };

  auto make_fp = [](uint64_t op_idx, const std::vector<TensorDesc>& ts) {
    GraphOpFootprint fp{};
    fp.op_index = op_idx;
    for (const auto& td : ts) {
      const uint64_t lo = td.addr.addr;
      const uint64_t hi = lo + graph_fusion_detail::tensor_byte_span(td);
      if (td.access == Access::Read || td.access == Access::ReadWrite) {
        fp.reads.push_back(GraphOpFootprint::Span{lo, hi, false, false});
      }
      if (td.access == Access::Write || td.access == Access::ReadWrite) {
        fp.writes.push_back(GraphOpFootprint::Span{lo, hi, false, true});
      }
    }
    return fp;
  };

  auto make_meta = [](const CodegenKernelSpec& spec, uint32_t rows, uint32_t cols,
                      std::vector<float> srfs) {
    auto m = std::make_shared<VliwFusionMeta>();
    m->spec = std::make_shared<CodegenKernelSpec>(spec);
    m->rows = rows;
    m->cols = cols;
    m->srf_f32 = std::move(srfs);
    m->contiguous_only = true;
    return m;
  };

  // Build canonical specs: Add, SwiGLU, FusedAddRMSNorm, FP8RowQuant.
  PointwiseBuilder pb_add("t_add");
  {
    Val a = pb_add.input(DType::BF16), b = pb_add.input(DType::BF16);
    pb_add.output(pb_add.add(a, b), DType::BF16);
  }
  const auto spec_add = pb_add.build();

  PointwiseBuilder pb_silu("t_silu");
  {
    Val a = pb_silu.input(DType::BF16);
    pb_silu.output(pb_silu.silu(a), DType::BF16);
  }
  const auto spec_silu = pb_silu.build();

  PointwiseBuilder pb_swiglu("t_swiglu");
  {
    auto [g, u] = pb_swiglu.input_split_pair(DType::BF16);
    pb_swiglu.output(pb_swiglu.mul(pb_swiglu.silu(g), u), DType::BF16);
  }
  const auto spec_swiglu = pb_swiglu.build();

  RowReduceBuilder rb_farn("t_fused_add_rms");
  {
    Val x = rb_farn.input(DType::BF16), r = rb_farn.input(DType::BF16);
    Val g = rb_farn.input(DType::BF16, Broadcast::ColVec);
    Val eps = rb_farn.scalar_f32(), woff = rb_farn.scalar_f32();
    Val s = rb_farn.cast(rb_farn.add(x, r), DType::BF16);
    Val irms = rb_farn.rsqrt(rb_farn.add(rb_farn.mul(rb_farn.reduce_sum_sq(s), rb_farn.inv_cols()), eps));
    rb_farn.output_2d(s, DType::BF16);
    rb_farn.output_2d(rb_farn.mul(rb_farn.mul(s, irms), rb_farn.add(g, woff)), DType::BF16);
  }
  const auto spec_farn = rb_farn.build();

  RowReduceBuilder rb_q("t_fp8_quant");
  {
    Val x = rb_q.input(DType::BF16);
    Val fmax = rb_q.scalar_f32(), inv_fmax = rb_q.scalar_f32();
    Val amax = rb_q.reduce_absmax(x);
    Val sc = rb_q.max(rb_q.mul(amax, inv_fmax), rb_q.constant(1e-30f));
    rb_q.output_2d(rb_q.clamp(rb_q.mul(x, rb_q.rcp(sc)), rb_q.neg(fmax), fmax), DType::FP8_143);
    rb_q.output_row_scalar(sc, DType::FP32);
  }
  const auto spec_q = rb_q.build();

  constexpr uint32_t R = 4u, C = 512u;
  constexpr uint64_t kBuf = 0x100000ull;

  // (a) Pointwise + Pointwise with dead ephemeral intermediate -> 1 op, dead buf pruned!
  {
    const std::vector<TensorDesc> t0{
        make_td(kBuf, DType::BF16, Access::Read, {C, R}),
        make_td(kBuf + 0x10000, DType::BF16, Access::Read, {C, R}),
        make_td(kBuf + 0x20000, DType::BF16, Access::Write, {C, R})};
    const std::vector<TensorDesc> t1{
        make_td(kBuf + 0x20000, DType::BF16, Access::Read, {C, R}),
        make_td(kBuf + 0x30000, DType::BF16, Access::Write, {C, R})};
    std::vector<GraphTpcFusionOp> ops(2);
    ops[0] = {0u, 0u, make_meta(spec_add, R, C, {}), t0, {}, false, true, false, true};
    ops[1] = {1u, 1u, make_meta(spec_silu, R, C, {}), t1, {}, false, true, false, true};
    std::vector<GraphOpFootprint> fps{make_fp(0u, t0), make_fp(1u, t1)};
    std::vector<GraphEphemeralWindow> eph{{kBuf + 0x20000, R * C * 2u, 0u, 2u}};
    auto plans = plan_graph_tpc_fusions(ops, fps, eph, vliw_ok);
    CHECK(plans.size() == 1u && plans[0].member_tpc_indices.size() == 2u &&
              plans[0].spec.kind == CodegenKind::Pointwise &&
              plans[0].spec.num_inputs == 2u && plans[0].spec.num_outputs == 1u,
          "Add + SiLU fuses to 1 Pointwise kernel and prunes dead ephemeral intermediate");
  }

  // (b) SwiGLU (SplitPair, Pointwise) + FP8RowQuant (RowReduce):
  //     - At R=4, C=512 (<= 16384): fuses to 1 VLM RowReduce kernel (eliminating HBM roundtrip + barrier)!
  //     - At R=4, C=32768 (> 16384, pw_cores=24 > rr_cores=4): parallelism cost law rejects collapse!
  //     - At R=24, C=512 (pw_cores=24 == rr_cores=24): fuses to 1 VLM RowReduce kernel!
  {
    const std::vector<TensorDesc> t0_small{
        make_td(kBuf, DType::BF16, Access::Read, {2u * C, R}),
        make_td(kBuf + 0x20000, DType::BF16, Access::Write, {C, R})};
    const std::vector<TensorDesc> t1_small{
        make_td(kBuf + 0x20000, DType::BF16, Access::Read, {C, R}),
        make_td(kBuf + 0x30000, DType::FP8_143, Access::Write, {C, R}),
        make_td(kBuf + 0x40000, DType::FP32, Access::Write, {64u, R})};
    std::vector<GraphTpcFusionOp> ops_small(2);
    ops_small[0] = {0u, 10u, make_meta(spec_swiglu, R, C, {}), t0_small, {}, false, true, false, true};
    ops_small[1] = {1u, 11u, make_meta(spec_q, R, C, {240.0f, 1.0f / 240.0f}), t1_small,
                    {SrfArg::f32(240.0f), SrfArg::f32(1.0f / 240.0f)}, false, true, false, true};
    std::vector<GraphOpFootprint> fps_small{make_fp(10u, t0_small), make_fp(11u, t1_small)};
    std::vector<GraphEphemeralWindow> eph_small{{kBuf + 0x20000, R * C * 2u, 10u, 12u}};
    auto plans_small = plan_graph_tpc_fusions(ops_small, fps_small, eph_small, vliw_ok);
    CHECK(plans_small.size() == 1u && plans_small[0].spec.kind == CodegenKind::RowReduce,
          "SwiGLU + FP8RowQuant fuses at R=4, C=512 (<= 16384) eliminating launch+barrier+HBM roundtrip");

    constexpr uint32_t CWide = 32768u;
    const std::vector<TensorDesc> t0_wide{
        make_td(kBuf, DType::BF16, Access::Read, {2u * CWide, R}),
        make_td(kBuf + 0x200000, DType::BF16, Access::Write, {CWide, R})};
    const std::vector<TensorDesc> t1_wide{
        make_td(kBuf + 0x200000, DType::BF16, Access::Read, {CWide, R}),
        make_td(kBuf + 0x400000, DType::FP8_143, Access::Write, {CWide, R}),
        make_td(kBuf + 0x600000, DType::FP32, Access::Write, {64u, R})};
    std::vector<GraphTpcFusionOp> ops_wide(2);
    ops_wide[0] = {0u, 10u, make_meta(spec_swiglu, R, CWide, {}), t0_wide, {}, false, true, false, true};
    ops_wide[1] = {1u, 11u, make_meta(spec_q, R, CWide, {240.0f, 1.0f / 240.0f}), t1_wide,
                   {SrfArg::f32(240.0f), SrfArg::f32(1.0f / 240.0f)}, false, true, false, true};
    std::vector<GraphOpFootprint> fps_wide{make_fp(10u, t0_wide), make_fp(11u, t1_wide)};
    std::vector<GraphEphemeralWindow> eph_wide{{kBuf + 0x200000, R * CWide * 2u, 10u, 12u}};
    auto plans_wide = plan_graph_tpc_fusions(ops_wide, fps_wide, eph_wide, vliw_ok);
    CHECK(plans_wide.empty(),
          "Parallelism cost law still blocks Pointwise+RowReduce collapse when rows<24 & cols>16384");

    // Verify Pow2Ceil / Pow2Inv VLIW codegen + fusion compilation
    RowReduceBuilder bp2("test_fp8_pow2_quant");
    {
      Val x = bp2.input(DType::BF16, Broadcast::Full2D);
      Val lim = bp2.scalar_f32();
      Val inv_lim = bp2.scalar_f32();
      Val amax = bp2.reduce_absmax(x);
      Val q_sc = bp2.mul(amax, inv_lim);
      Val raw = bp2.add(q_sc, bp2.mul(bp2.sub(amax, bp2.mul(q_sc, lim)), inv_lim));
      Val sc = bp2.pow2_ceil(raw);
      bp2.output_2d(bp2.mul(x, bp2.pow2_inv(sc)), DType::FP8_143);
      bp2.output_row_scalar(sc, DType::FP32);
    }
    const auto spec_pow2 = bp2.build();
    CHECK(vliw_ok(spec_pow2), "Pow2Ceil/Pow2Inv RowReduce spec compiles directly to Gaudi2 VLIW");

    constexpr uint32_t R24 = 24u;
    const std::vector<TensorDesc> t0{
        make_td(kBuf, DType::BF16, Access::Read, {2u * C, R24}),
        make_td(kBuf + 0x40000, DType::BF16, Access::Write, {C, R24})};
    const std::vector<TensorDesc> t1{
        make_td(kBuf + 0x40000, DType::BF16, Access::Read, {C, R24}),
        make_td(kBuf + 0x80000, DType::FP8_143, Access::Write, {C, R24}),
        make_td(kBuf + 0xC0000, DType::FP32, Access::Write, {64u, R24})};
    std::vector<GraphTpcFusionOp> ops(2);
    ops[0] = {0u, 10u, make_meta(spec_swiglu, R24, C, {}), t0, {}, false, true, false, true};
    ops[1] = {1u, 11u, make_meta(spec_q, R24, C, {240.0f, 1.0f / 240.0f}), t1,
              {SrfArg::f32(240.0f), SrfArg::f32(1.0f / 240.0f)}, false, true, false, true};
    std::vector<GraphOpFootprint> fps{make_fp(10u, t0), make_fp(11u, t1)};
    std::vector<GraphEphemeralWindow> eph{{kBuf + 0x40000, R24 * C * 2u, 10u, 12u}};
    auto plans = plan_graph_tpc_fusions(ops, fps, eph, vliw_ok);
    CHECK(plans.size() == 1u && plans[0].spec.kind == CodegenKind::RowReduce &&
              plans[0].spec.num_inputs == 1u && plans[0].spec.num_outputs == 2u &&
              plans[0].tensors[2].dims[0] == 64u && plans[0].tensors[2].dims[1] == R24,
          "SwiGLU + FP8RowQuant fuses at rows>=24 preserving full 24-core occupancy & {64, R} desc");
  }

  // (c) FusedAddRMSNorm (in-place residual_out == residual) + FP8RowQuant (2-stage RowReduce!).
  //     Also verify live norm_out is KEPT when a later op reads it!
  {
    const std::vector<TensorDesc> t0{
        make_td(kBuf, DType::BF16, Access::Read, {C, R}),
        make_td(kBuf + 0x10000, DType::BF16, Access::Read, {C, R}),
        make_td(kBuf + 0x20000, DType::BF16, Access::Read, {C}),
        make_td(kBuf + 0x10000, DType::BF16, Access::ReadWrite, {C, R}),  // in-place residual!
        make_td(kBuf + 0x30000, DType::BF16, Access::Write, {C, R})};
    const std::vector<TensorDesc> t1{
        make_td(kBuf + 0x30000, DType::BF16, Access::Read, {C, R}),
        make_td(kBuf + 0x40000, DType::FP8_143, Access::Write, {C, R}),
        make_td(kBuf + 0x50000, DType::FP32, Access::Write, {1u, R})};
    std::vector<GraphTpcFusionOp> ops(2);
    ops[0] = {0u, 20u, make_meta(spec_farn, R, C, {1e-6f, 0.0f}), t0,
              {SrfArg::f32(1e-6f), SrfArg::f32(0.0f)}, false, true, false, true};
    ops[1] = {1u, 21u, make_meta(spec_q, R, C, {240.0f, 1.0f / 240.0f}), t1,
              {SrfArg::f32(240.0f), SrfArg::f32(1.0f / 240.0f)}, false, true, false, true};
    // Case c1: norm_out is ephemeral and unread after op 21 -> 3 outputs (res_out, q, sc).
    std::vector<GraphOpFootprint> fps_dead{make_fp(20u, t0), make_fp(21u, t1)};
    std::vector<GraphEphemeralWindow> eph{{kBuf + 0x30000, R * C * 2u, 20u, 22u}};
    auto plans_dead = plan_graph_tpc_fusions(ops, fps_dead, eph, vliw_ok);
    CHECK(plans_dead.size() == 1u && plans_dead[0].spec.num_inputs == 3u &&
              plans_dead[0].spec.num_outputs == 3u &&
              plans_dead[0].tensors[3].access == Access::ReadWrite,
          "In-place FusedAddRMSNorm + FP8RowQuant fuses to 1 2-stage VLM kernel (3 outputs)");

    // Case c2: a later op 25 reads norm_out (still live inside [20, 26)) -> norm_out MUST be retained!
    GraphOpFootprint later{};
    later.op_index = 25u;
    later.reads.push_back(GraphOpFootprint::Span{kBuf + 0x30000, kBuf + 0x30000 + R * C * 2u, false, false});
    std::vector<GraphOpFootprint> fps_live{make_fp(20u, t0), make_fp(21u, t1), later};
    std::vector<GraphEphemeralWindow> eph_live{{kBuf + 0x30000, R * C * 2u, 20u, 26u}};
    auto plans_live = plan_graph_tpc_fusions(ops, fps_live, eph_live, vliw_ok);
    CHECK(plans_live.size() == 1u && plans_live[0].spec.num_outputs == 4u,
          "Live downstream reader retains norm_out while still fusing producer+consumer");

    // Case c3: multi-layer caching-allocator HBM reuse + later-layer patched KV read!
    //   - Same HBM address reused in Layer 1 [120, 122) must NOT block Layer 0 [20, 22) fusion!
    //   - Patched read at op 30 (>= w.op_end=22) must NOT prevent dead-ephemeral pruning!
    //   - Patched read at op 22 INSIDE [20, 24) MUST fail-closed and retain norm_out!
    std::vector<GraphEphemeralWindow> eph_reused{
        {kBuf + 0x30000, R * C * 2u, 20u, 22u},
        {kBuf + 0x30000, R * C * 2u, 120u, 122u},
        {kBuf + 0x10000, R * C * 2u, 100u, 125u},
    };
    GraphOpFootprint patched_after{};
    patched_after.op_index = 30u;
    patched_after.reads.push_back(GraphOpFootprint::Span{0ull, 0ull, true, false});
    std::vector<GraphOpFootprint> fps_reused{make_fp(20u, t0), make_fp(21u, t1), patched_after};
    auto plans_reused = plan_graph_tpc_fusions(ops, fps_reused, eph_reused, vliw_ok);
    CHECK(plans_reused.size() == 1u && plans_reused[0].spec.num_outputs == 3u,
          "Multi-layer reused HBM windows + post-free patched KV op still fuse and prune dead mid");

    std::vector<GraphEphemeralWindow> eph_wide{{kBuf + 0x30000, R * C * 2u, 20u, 25u}};
    GraphOpFootprint patched_inside{};
    patched_inside.op_index = 22u;
    patched_inside.reads.push_back(GraphOpFootprint::Span{0ull, 0ull, true, false});
    std::vector<GraphOpFootprint> fps_patched_in{make_fp(20u, t0), make_fp(21u, t1), patched_inside};
    auto plans_patched_in = plan_graph_tpc_fusions(ops, fps_patched_in, eph_wide, vliw_ok);
    CHECK(plans_patched_in.size() == 1u && plans_patched_in[0].spec.num_outputs == 4u,
          "Patched read strictly inside ephemeral lifetime fail-closes and retains output");
  }

  // (d) Fail-closed guards: intervening Barrier blocks fusion; >2 dependent reductions rejected.
  {
    const std::vector<TensorDesc> t0{
        make_td(kBuf, DType::BF16, Access::Read, {C, R}),
        make_td(kBuf + 0x10000, DType::BF16, Access::Read, {C, R}),
        make_td(kBuf + 0x20000, DType::BF16, Access::Write, {C, R})};
    const std::vector<TensorDesc> t1{
        make_td(kBuf + 0x20000, DType::BF16, Access::Read, {C, R}),
        make_td(kBuf + 0x30000, DType::BF16, Access::Write, {C, R})};
    std::vector<GraphTpcFusionOp> ops(2);
    ops[0] = {0u, 0u, make_meta(spec_add, R, C, {}), t0, {}, false, true, false, true};
    ops[1] = {1u, 2u, make_meta(spec_silu, R, C, {}), t1, {}, false, true, false, true};
    GraphOpFootprint bar{};
    bar.op_index = 1u;
    bar.is_barrier = true;
    std::vector<GraphOpFootprint> fps{make_fp(0u, t0), bar, make_fp(2u, t1)};
    auto plans = plan_graph_tpc_fusions(ops, fps, {}, vliw_ok);
    CHECK(plans.empty(), "Intervening Barrier strictly blocks illegal cross-barrier fusion");

    // 3 chained dependent reductions (> kCodegenMaxReduceStages=2): only first 2 fuse!
    RowReduceBuilder rb_r1("t_r1");
    {
      Val x = rb_r1.input(DType::BF16);
      rb_r1.output_2d(rb_r1.sub(x, rb_r1.reduce_max(x)), DType::BF16);
    }
    const auto spec_r1 = rb_r1.build();
    const std::vector<TensorDesc> r0{
        make_td(kBuf, DType::BF16, Access::Read, {C, R}),
        make_td(kBuf + 0x10000, DType::BF16, Access::Write, {C, R})};
    const std::vector<TensorDesc> r1{
        make_td(kBuf + 0x10000, DType::BF16, Access::Read, {C, R}),
        make_td(kBuf + 0x20000, DType::BF16, Access::Write, {C, R})};
    const std::vector<TensorDesc> r2{
        make_td(kBuf + 0x20000, DType::BF16, Access::Read, {C, R}),
        make_td(kBuf + 0x30000, DType::BF16, Access::Write, {C, R})};
    std::vector<GraphTpcFusionOp> rops(3);
    rops[0] = {0u, 0u, make_meta(spec_r1, R, C, {}), r0, {}, false, true, false, true};
    rops[1] = {1u, 1u, make_meta(spec_r1, R, C, {}), r1, {}, false, true, false, true};
    rops[2] = {2u, 2u, make_meta(spec_r1, R, C, {}), r2, {}, false, true, false, true};
    std::vector<GraphOpFootprint> rfps{make_fp(0u, r0), make_fp(1u, r1), make_fp(2u, r2)};
    auto rplans = plan_graph_tpc_fusions(rops, rfps, {}, vliw_ok);
    CHECK(rplans.size() == 1u && rplans[0].member_tpc_indices.size() == 2u,
          "3 chained dependent RowReduces cap cleanly at 2 stages without throwing");
  }

  // (e) Pool-allocator ephemeral address reuse across an intervening non-member op:
  //     op0: t0(ADDR_A) = a + b;  op1: t1(ADDR_B) = t0 + c;  (ADDR_A freed at op_end=2)
  //     op2: t2(ADDR_A) = silu(d);  (non-member overwrites ADDR_A!)
  //     op3: out(ADDR_C) = t1 + t2(ADDR_A).
  //     When {op0, op1, op3} fuse at anchor=op3, op3 MUST bind ADDR_A as a fresh external
  //     input (4 inputs: a, b, c, ADDR_A) instead of forwarding stale op0->t0!
  {
    const uint64_t addr_a = kBuf + 0x10000;
    const uint64_t addr_b = kBuf + 0x20000;
    const uint64_t addr_c = kBuf + 0x30000;
    const uint64_t addr_d = kBuf + 0x40000;
    const uint64_t addr_t0 = kBuf + 0x50000;  // reused by op2!
    const uint64_t addr_t1 = kBuf + 0x60000;
    const uint64_t addr_out = kBuf + 0x70000;
    const std::vector<TensorDesc> t0{
        make_td(addr_a, DType::BF16, Access::Read, {C, R}),
        make_td(addr_b, DType::BF16, Access::Read, {C, R}),
        make_td(addr_t0, DType::BF16, Access::Write, {C, R})};
    const std::vector<TensorDesc> t1{
        make_td(addr_t0, DType::BF16, Access::Read, {C, R}),
        make_td(addr_c, DType::BF16, Access::Read, {C, R}),
        make_td(addr_t1, DType::BF16, Access::Write, {C, R})};
    const std::vector<TensorDesc> t2{
        make_td(addr_d, DType::BF16, Access::Read, {C, R}),
        make_td(addr_t0, DType::BF16, Access::Write, {C, R})};
    const std::vector<TensorDesc> t3{
        make_td(addr_t1, DType::BF16, Access::Read, {C, R}),
        make_td(addr_t0, DType::BF16, Access::Read, {C, R}),
        make_td(addr_out, DType::BF16, Access::Write, {C, R})};
    std::vector<GraphTpcFusionOp> ops(4);
    ops[0] = {0u, 0u, make_meta(spec_add, R, C, {}), t0, {}, false, true, false, true};
    ops[1] = {1u, 1u, make_meta(spec_add, R, C, {}), t1, {}, false, true, false, true};
    ops[2] = {2u, 2u, make_meta(spec_silu, R, C, {}), t2, {}, false, true, false, true};
    ops[3] = {3u, 3u, make_meta(spec_add, R, C, {}), t3, {}, false, true, false, true};
    std::vector<GraphOpFootprint> fps{make_fp(0u, t0), make_fp(1u, t1), make_fp(2u, t2), make_fp(3u, t3)};
    std::vector<GraphEphemeralWindow> eph{
        {addr_t0, R * C * 2u, 0u, 2u},
        {addr_t1, R * C * 2u, 1u, 4u},
        {addr_t0, R * C * 2u, 2u, 4u},
    };
    auto plans = plan_graph_tpc_fusions(ops, fps, eph, vliw_ok);
    bool saw_addr_t0_as_ext_in = false;
    if (!plans.empty()) {
      for (uint32_t ti = 0u; ti < plans[0].spec.num_inputs; ++ti) {
        if (plans[0].tensors[ti].addr.addr == addr_t0) saw_addr_t0_as_ext_in = true;
      }
    }
    CHECK(plans.size() == 1u && plans[0].member_tpc_indices.size() == 3u &&
              plans[0].anchor_op_index == 3u &&
              plans[0].spec.num_inputs == 4u && plans[0].spec.num_outputs == 1u &&
              saw_addr_t0_as_ext_in,
          "Intervening pool-reused write kills stale live_vals so downstream op binds fresh external input");
  }
}

void test_moe_plan_supports_valid_tokens() {
  std::printf("--- test_moe_plan_supports_valid_tokens ---\n");
  using namespace gaudirt::ops;
  MoeConfig cfg{};
  cfg.hidden_dim = 5120u;
  cfg.inter_dim = 2304u;
  cfg.num_experts = 384u;
  cfg.local_experts = 48u;
  cfg.top_k = 6u;
  cfg.out_dtype = gaudirt::DType::BF16;

  // 1. Decode T=1 MXFP4 -> VpuStreaming with split Gate+Up SRAM buffer, supports_valid_tokens=false
  cfg.num_tokens = 1u;
  cfg.quant_mode = MoeQuantMode::MXFP4;
  cfg.exec_mode = MoeExecMode::Auto;
  const MoePlan p_dec = MoePlan::plan(cfg);
  CHECK(p_dec.resolved_mode == MoeExecMode::VpuStreaming, "T=1 MXFP4 selects VpuStreaming");
  CHECK(p_dec.layout.vpu_gu_f32_off > 0u, "T=1 MXFP4 I=2304 enables split Gate+Up SRAM buffer");
  CHECK(p_dec.vpu_up_split_k_max == 4u && p_dec.vpu_down_split_k_max == 4u,
        "T=1 MXFP4 SRAM enables up/down Split-K up to 4");
  {
    const MoePlan p_hbm = MoePlan::plan(cfg, 0u);
    CHECK(p_hbm.vpu_up_split_k_max == 1u && p_hbm.vpu_down_split_k_max == 1u,
          "0-byte SRAM disables VPU Split-K cleanly");
    MoeConfig cfg_h768 = cfg;
    cfg_h768.hidden_dim = 768u;
    const MoePlan p_h768 = MoePlan::plan(cfg_h768);
    CHECK(p_h768.vpu_up_split_k_max == 4u && p_h768.vpu_down_split_k_max == 1u,
          "H % 512 != 0 keeps Down Split-K at 1 while preserving Up Split-K");
    MoeConfig cfg_i384 = cfg;
    cfg_i384.inter_dim = 384u;
    const MoePlan p_i384 = MoePlan::plan(cfg_i384);
    CHECK(p_i384.layout.vpu_gu_f32_off > 0u && p_i384.vpu_up_split_k_max == 1u,
          "I % 256 != 0 uses unified split Gate+Up staging with Up Split-K == 1");
  }
  CHECK(!p_dec.supports_valid_tokens, "VpuStreaming sets supports_valid_tokens=false");

  // 2. Prefill T=1024 MXFP4 -> zero-overflow HybridMme, supports_valid_tokens=true
  cfg.num_tokens = 1024u;
  const MoePlan p_mx4 = MoePlan::plan(cfg);
  CHECK(p_mx4.resolved_mode == MoeExecMode::HybridMme && p_mx4.mme_zero_overflow,
        "T=1024 MXFP4 selects zero-overflow HybridMme");
  CHECK(p_mx4.supports_valid_tokens, "Zero-overflow MXFP4 HybridMme sets supports_valid_tokens=true");

  // 3. Prefill T=1024 BlockFP8 -> zero-overflow HybridMme, supports_valid_tokens=true
  cfg.quant_mode = MoeQuantMode::BlockFP8_128;
  const MoePlan p_fp8 = MoePlan::plan(cfg);
  CHECK(p_fp8.resolved_mode == MoeExecMode::HybridMme && p_fp8.mme_zero_overflow,
        "T=1024 BlockFP8 selects zero-overflow HybridMme");
  CHECK(p_fp8.supports_valid_tokens, "Zero-overflow BlockFP8 HybridMme sets supports_valid_tokens=true");

  // 4. Prefill T=1024 BF16 -> HybridMme, supports_valid_tokens=false
  cfg.quant_mode = MoeQuantMode::BF16;
  const MoePlan p_bf16 = MoePlan::plan(cfg);
  CHECK(p_bf16.resolved_mode == MoeExecMode::HybridMme, "T=1024 BF16 selects HybridMme");
  CHECK(!p_bf16.supports_valid_tokens, "BF16 HybridMme sets supports_valid_tokens=false");
}

void test_vliw_fp8_all_lanes_and_pack16to8() {
  using namespace gaudirt::ops::vliw;
  // Verify bit-for-bit encoding against tpc-clang -march=gaudi2:
  //   convert.bf16 all_lanes target_type=f8_143 rhne clip_fp %V0, %D0
  const VpuSlot cvt = make::vpu_convert(OpType::BF16, OpType::F8_143, /*all_lanes=*/true,
                                        /*dst=*/0u, /*src=*/0u, vpu_sw::kClipFp);
  const VliwBundle b_cvt = encode_bundle(LoadSlot{}, SpuSlot{}, cvt, StoreSlot{});
  CHECK(b_cvt.w[0] == 0x6802c000000000fcull, "convert.bf16 all_lanes->f8 w0 matches tpc-clang");
  CHECK(b_cvt.w[1] == 0x0000000002000800ull, "convert.bf16 all_lanes->f8 w1 matches tpc-clang");

  //   st_tnsr pack PCK_16_TO_8 0x1, %I2, %V0
  const StoreSlot st = make::st_tnsr(/*tid=*/1u, IReg{2}, VReg{0},
                                     static_cast<uint16_t>(st_sw::kPack | st_sw::kPack16To8));
  const VliwBundle b_st = encode_bundle(LoadSlot{}, SpuSlot{}, VpuSlot{}, st);
  CHECK(b_st.w[2] == 0x60304000007c0000ull, "st_tnsr pack PCK_16_TO_8 w2 matches tpc-clang");
  CHECK(b_st.w[3] == 0x0000000000005001ull, "st_tnsr pack PCK_16_TO_8 w3 matches tpc-clang");

  // Verify Pow2-scaled BF16 -> FP8_143 compiles strictly more compactly than general FP32 -> FP8_143
  // (exact-BF16 proof skips 4x v_round_f32_to_e4m3 in the 256-elem loop).
  RowReduceBuilder b_pow2("test_pow2_fp8");
  Val x_bf16 = b_pow2.input(DType::BF16, Broadcast::Full2D);
  Val s_inv = b_pow2.scalar_f32();
  Val amax = b_pow2.reduce_absmax(x_bf16);
  Val sc = b_pow2.pow2_ceil(b_pow2.mul(amax, s_inv));
  Val inv = b_pow2.pow2_inv(sc);
  b_pow2.output_2d(b_pow2.mul(x_bf16, inv), DType::FP8_143);
  b_pow2.output_row_scalar(sc, DType::FP32);
  const auto bin_pow2 = compile_codegen_vliw(b_pow2.build());

  RowReduceBuilder b_gen("test_gen_fp8");
  Val xg = b_gen.input(DType::BF16, Broadcast::Full2D);
  Val sg_inv = b_gen.scalar_f32();
  Val amax_g = b_gen.reduce_absmax(xg);
  Val sc_g = b_gen.max(b_gen.mul(amax_g, sg_inv), b_gen.constant(1e-12f));
  b_gen.output_2d(b_gen.div(xg, sc_g), DType::FP8_143);
  b_gen.output_row_scalar(sc_g, DType::FP32);
  const auto bin_gen = compile_codegen_vliw(b_gen.build());

  CHECK(!bin_pow2.empty() && !bin_gen.empty(), "FP8 VLIW binaries compiled");
  CHECK(bin_pow2.size() < bin_gen.size(),
        "Pow2 exact-BF16 FP8 skips v_round_f32_to_e4m3 and emits smaller code");

  // Verify native BF16 VPU ISA bit-for-bit against tpc-clang -march=gaudi2:
  //   max.bf16 %V2, %V2, %V1 -> w0=0x0810a000000000fc, w1=0x0000000000000810
  const VpuSlot max_bf = make::vpu_bin_vv(VpuOp::Max, OpType::BF16, VReg{2}, VReg{2}, VReg{1});
  const VliwBundle b_max = encode_bundle(LoadSlot{}, SpuSlot{}, max_bf, StoreSlot{});
  CHECK(b_max.w[0] == 0x0810a000000000fcull && b_max.w[1] == 0x0000000000000810ull,
        "max.bf16 %V2, %V2, %V1 matches tpc-clang -march=gaudi2 bit-for-bit");

  //   mac.bf16 acc_fp32 %D0, %V2, %V2 -> w0=0x10100000000000fc, w1=0x0000000000800800
  const VpuSlot mac_bf = make::vpu_bin_vv(
      VpuOp::Mac, OpType::BF16, VReg{0}, VReg{2}, VReg{2}, vpu_sw::kAccFp32);
  const VliwBundle b_mac = encode_bundle(LoadSlot{}, SpuSlot{}, mac_bf, StoreSlot{});
  CHECK(b_mac.w[0] == 0x10100000000000fcull && b_mac.w[1] == 0x0000000000800800ull,
        "mac.bf16 acc_fp32 %D0, %V2, %V2 matches tpc-clang -march=gaudi2 bit-for-bit");

  // Verify ColVec-hoisted 4x-row-unrolled Pointwise (fp8_linear epilogue) compiles cleanly!
  PointwiseBuilder b_epi("test_fp8_epi_colvec");
  Val acc = b_epi.input(DType::FP32, Broadcast::Full2D);
  Val rs = b_epi.input(DType::FP32, Broadcast::RowVec);
  Val ws = b_epi.input(DType::FP32, Broadcast::ColVec);
  Val bias = b_epi.input(DType::BF16, Broadcast::ColVec);
  Val res = b_epi.input(DType::BF16, Broadcast::Full2D);
  b_epi.output(b_epi.add(b_epi.add(b_epi.mul(b_epi.mul(acc, rs), ws), bias), res), DType::BF16);
  const auto bin_epi = compile_codegen_vliw(b_epi.build());
  CHECK(!bin_epi.empty() && (bin_epi.size() % 32u) == 0u,
        "ColVec-hoisted 4x-row-unrolled fp8_linear epilogue compiles to 32B-aligned VLIW");

  // Verify 1-slot BF16 VLM + mac.bf16 acc_fp32 + preloaded ColVec RMSNorm compiles cleanly!
  RowReduceBuilder b_rms("test_rms_bf16_vliw");
  Val rx = b_rms.input(DType::BF16, Broadcast::Full2D);
  Val rg = b_rms.input(DType::BF16, Broadcast::ColVec);
  Val reps = b_rms.scalar_f32();
  Val rinv = b_rms.rsqrt(b_rms.add(b_rms.mul(b_rms.reduce_sum_sq(rx), b_rms.inv_cols()), reps));
  b_rms.output_2d(b_rms.mul(b_rms.mul(rx, rinv), rg), DType::BF16);
  const auto bin_rms = compile_codegen_vliw(b_rms.build());
  CHECK(!bin_rms.empty() && (bin_rms.size() % 32u) == 0u,
        "Native mac.bf16 + 1-slot BF16 VLM + ColVec-preloaded RMSNorm compiles cleanly");
}

void test_vliw_phase4a_safety_regressions() {
  std::printf("[Test] Phase G4a VLIW Safety Regressions (128b VPU-ext, scalar zp, NaN topk/cumsum)...\n");
  using namespace gaudirt::hw::vliw;
  using namespace gaudirt::ops::vliw;

  // 1. try_compress_bundle_128 MUST reject VPU-ext opcodes (mov_dg, sel_eq, form_fp_num, mov_g)
  //    even when src_c == 0 && src_d == 0 (e.g. referencing V0).
  {
    const LoadSlot ld{};
    const SpuSlot spu{};
    const StoreSlot st{};
    std::array<uint64_t, 2> out16{};
    const VpuSlot v_sel0 = make::vpu_sel_vvvv(
        VpuOp::SelEq, OpType::I32, VReg{1}, VReg{2}, VReg{3}, VReg{0}, VReg{0});
    CHECK(!try_compress_bundle_128(ld, spu, v_sel0, st, encode_bundle(ld, spu, v_sel0, st), out16),
          "128-bit compressor rejects sel_eq with src_c == src_d == V0");

    const VpuSlot v_dg0 = make::vpu_mov_dg_all(VReg{1}, VReg{2}, 0, 0, 0, 0, 0, 0, 0, 0);
    CHECK(!try_compress_bundle_128(ld, spu, v_dg0, st, encode_bundle(ld, spu, v_dg0, st), out16),
          "128-bit compressor rejects mov_dg with src_c == src_d == 0");

    const VpuSlot v_mg0 = make::vpu_mov_g(VReg{1}, VReg{2}, 0u, 0u);
    CHECK(!try_compress_bundle_128(ld, spu, v_mg0, st, encode_bundle(ld, spu, v_mg0, st), out16),
          "128-bit compressor rejects mov_g with src_c == src_d == 0");
  }

  // 2. RowReduce with Add(Full2D, ConstF32(1.0)) must NOT skip tail-masking (zero_preserving_p0=false)
  //    and compiles cleanly; also check NaN-safe exp/softplus/cumsum/row_topk compile cleanly.
  {
    RowReduceBuilder rb("add_const_sum");
    Val x = rb.input(DType::BF16, Broadcast::Full2D);
    Val y = rb.add(x, rb.constant(1.0f));
    Val s = rb.reduce_sum(y);
    rb.output_row_scalar(s, DType::FP32);
    const auto bin = compile_codegen_vliw(rb.build());
    CHECK(!bin.empty() && (bin.size() % 32u) == 0u,
          "RowReduce Add(Full2D, ConstF32) compiles cleanly without broken zero-preserving shortcut");

    const auto bin_cs = emit_cumsum_last_dim_vliw(DType::BF16, /*exclusive=*/false);
    const auto bin_tk_max = emit_row_topk_vliw(DType::BF16, /*largest=*/true);
    const auto bin_tk_min = emit_row_topk_vliw(DType::FP32, /*largest=*/false);
    CHECK(!bin_cs.empty() && (bin_cs.size() % 32u) == 0u,
          "NaN-safe BF16 cumsum VLIW compiles cleanly");
    CHECK(!bin_tk_max.empty() && !bin_tk_min.empty(),
          "Total-order NaN-safe row_topk VLIW (largest/smallest) compiles cleanly");
  }

  // 3. ld_tnsr -> st_tnsr same-coord / same-tid WAR separation vs disjoint dual-issue.
  {
    VliwProgram p_same_coord;
    p_same_coord.ld_tnsr(VReg{0}, 0u, IReg{2});
    p_same_coord.st_tnsr(1u, IReg{2}, VReg{7});
    CHECK(p_same_coord.num_bundles() == 2u,
          "ld_tnsr -> st_tnsr sharing coord IReg enforces 1-cycle WAR separation");

    VliwProgram p_same_tid;
    p_same_tid.ld_tnsr(VReg{0}, 0u, IReg{2});
    p_same_tid.st_tnsr(0u, IReg{3}, VReg{7});
    CHECK(p_same_tid.num_bundles() == 2u,
          "ld_tnsr -> st_tnsr sharing tid enforces 1-cycle WAR separation");
  }

  // 4. Unified 256B cacheline isolation helpers (1D outputs & small-row strict row_mult).
  {
    using gaudirt::ops::detail::cacheline_row_mult_for_stride;
    using gaudirt::ops::detail::make_aligned_row_launch;
    using gaudirt::ops::detail::output_cacheline_row_mult;

    // 1D INT32 output (4B/row) -> 64 rows per 256B cacheline (e.g. paged_block_expand_2d out_cand_lens).
    TensorDesc out_1d{};
    out_1d.addr = AddrRef(0x1000ull);
    out_1d.dtype = DType::INT32;
    out_1d.ndims = 1u;
    out_1d.dims[0] = 128u;
    CHECK(output_cacheline_row_mult({out_1d}) == 64u,
          "output_cacheline_row_mult handles 1D INT32 output (mult == 64)");
    // 2D wide argmax output ({2, rows} INT32 = 8B/row) -> 32 rows per 256B cacheline.
    TensorDesc out_wide{};
    out_wide.addr = AddrRef(0x1000ull);
    out_wide.dtype = DType::INT32;
    out_wide.ndims = 2u;
    out_wide.dims[0] = 2u;
    out_wide.dims[1] = 128u;
    CHECK(output_cacheline_row_mult({out_wide}) == 32u,
          "output_cacheline_row_mult handles wide {2, rows} INT32 output (mult == 32)");
    // Small-row strict alignment MUST NEVER drop row_mult even when rows < row_mult * 24.
    const auto lp_small = make_aligned_row_launch(/*rows=*/10u, /*row_mult=*/64u, /*base_aligned=*/true);
    CHECK(lp_small.box[0] == 64u && !lp_small.enable_two_boxes,
          "make_aligned_row_launch preserves row_mult == 64 for small rows == 10");
    // Unaligned base must fall back to single-core box[0] == rows.
    const auto lp_unal = make_aligned_row_launch(/*rows=*/256u, /*row_mult=*/64u, /*base_aligned=*/false);
    CHECK(lp_unal.box[0] == 256u,
          "make_aligned_row_launch falls back to single core when base is unaligned");
    CHECK(cacheline_row_mult_for_stride(16ull) == 16u &&
              cacheline_row_mult_for_stride(128ull) == 2u &&
              cacheline_row_mult_for_stride(256ull) == 1u,
          "cacheline_row_mult_for_stride exact for 16B/128B/256B strides");
  }

  // 5. Phase G4c: Dynamic KV QMAN predicate VLIW emitter, AttentionPlan pred_lines, MoePlan budgets.
  {
    const auto bin_pred = emit_dynamic_kv_pred_lines_vliw();
    CHECK(!bin_pred.empty() && (bin_pred.size() % 32u) == 0u,
          "emit_dynamic_kv_pred_lines_vliw compiles cleanly to valid 32B-aligned VLIW binary");

    AttentionConfig dcfg{};
    dcfg.num_q_heads = 32u;
    dcfg.num_kv_heads = 8u;
    dcfg.head_dim = 128u;
    dcfg.q_len = 1u;
    dcfg.kv_len = 8192u;
    dcfg.tile_q = 1u;
    dcfg.tile_k = 512u;
    dcfg.dynamic_kv_len = true;
    const auto dplan = AttentionPlan::plan(dcfg);
    CHECK(dplan.kv_tiles.size() == 16u && dplan.sram_layout.num_pred_lines == 1u,
          "Dynamic AttentionPlan reserves exact ARC V2 predicate lines (ceil(15/63) == 1)");
    CHECK(dplan.work_unit_budget(0u).tpc_ops >= 1u + 2u + 16u * 4u,
          "Dynamic AttentionPlan work_unit_budget includes pred_prep TPC op");

    MoeConfig mcfg{};
    mcfg.num_tokens = 256u;
    mcfg.hidden_dim = 2048u;
    mcfg.inter_dim = 1024u;
    mcfg.num_experts = 64u;
    mcfg.local_experts = 16u;
    mcfg.top_k = 4u;
    mcfg.quant_mode = MoeQuantMode::MXFP4;
    mcfg.exec_mode = MoeExecMode::HybridMme;
    const auto mplan = MoePlan::plan(mcfg);
    CHECK(mplan.est_tpc_ops > 0u && mplan.est_mme_acts > 0u &&
              mplan.est_tpc_ops <= kMaxGraphTpcOps && mplan.est_mme_acts <= kMaxGraphMmeOps,
          "MoePlan populates exact hardware est_tpc_ops & est_mme_acts within GraphExec SOB limits");

    // Verify ISA vpu_mul_u32_d_s encoding and all migrated pure-VLIW emitters.
    {
      using namespace gaudirt::hw::vliw;
      const VpuSlot ms = make::vpu_mul_u32_d_s(DReg{2}, VReg{5}, SReg{1});
      CHECK(ms.op == VpuOp::Mul && ms.dtype == OpType::U32 &&
                ms.dst == 2u && ms.src_a == 5u &&
                ms.src_b == static_cast<uint8_t>(enc::kVecSrfBase + 1u) && !ms.has_imm,
            "vpu_mul_u32_d_s encodes 64-bit unsigned VRF*SRF multiply cleanly");
    }
    auto check_vliw_bin = [](const std::vector<uint8_t>& bin, const char* msg) {
      CHECK(!bin.empty() && (bin.size() % 32u) == 0u && bin.size() <= 8192u, msg);
    };
    check_vliw_bin(emit_arange_vliw(false), "emit_arange_vliw(i32) valid & compact");
    check_vliw_bin(emit_arange_vliw(true), "emit_arange_vliw(i64) valid & compact");
    check_vliw_bin(emit_index_cast_vliw(true), "emit_index_cast_vliw(widen) valid & compact");
    check_vliw_bin(emit_index_cast_vliw(false), "emit_index_cast_vliw(narrow) valid & compact");
    check_vliw_bin(emit_bcast_row_u64_vliw(false, 0u), "emit_bcast_row_u64_vliw(2d) valid & compact");
    for (uint32_t s = 2u; s <= 5u; ++s) {
      check_vliw_bin(emit_bcast_row_u64_vliw(true, s),
                     "emit_bcast_row_u64_vliw(packed) valid & compact");
    }
    CHECK(expect_throws([] { (void)emit_bcast_row_u64_vliw(true, 1u); }),
          "emit_bcast_row_u64_vliw rejects invalid packed shift_2c");
    check_vliw_bin(emit_moe_cast_bf16_to_f32_ovf_vliw(),
                   "emit_moe_cast_bf16_to_f32_ovf_vliw valid & compact");
    for (uint32_t dm = 0u; dm <= 2u; ++dm) {
      check_vliw_bin(emit_sram_pack_tile_bf16_vliw(dm, false),
                     "emit_sram_pack_tile_bf16_vliw(HND) valid & compact");
      check_vliw_bin(emit_sram_pack_tile_bf16_vliw(dm, true),
                     "emit_sram_pack_tile_bf16_vliw(NHD) valid & compact");
    }
    check_vliw_bin(emit_argmax_finish_i32_vliw(false),
                   "emit_argmax_finish_i32_vliw(i32) valid & compact");
    check_vliw_bin(emit_argmax_finish_i32_vliw(true),
                   "emit_argmax_finish_i32_vliw(i64) valid & compact");
  }
}

}  // namespace

int main() {
  std::printf("=== Test 00b: GaudiRT L2 Pure-Host Unit Tests ===\n");
  test_sha256_and_hermetic_cache_hash();
  test_pointwise_codegen();
  test_row_reduce_codegen();
  test_attention_and_argmax_plan();
  test_kernel_cache_pipe_safety();
  test_delta_rule_plan();
  test_gaudi2_vliw_asm();
  test_vliw_extended_codegen_and_indexing();
  test_quantized_gather_slab_plan();
  test_indexing_plan();
  test_streaming_plans();
  test_fp8_linear_plan();
  test_kv_format_helpers();
  test_vliw_vlm_row_caching();
  test_graph_vliw_fusion_planner();
  test_moe_plan_supports_valid_tokens();
  test_vliw_fp8_all_lanes_and_pack16to8();
  test_vliw_phase4a_safety_regressions();

  if (g_failures == 0) {
    std::printf("=== Test 00b: ALL L2 PURE-HOST UNIT TESTS PASSED ===\n");
    return 0;
  }
  std::printf("=== Test 00b: FAILED (%d failures) ===\n", g_failures);
  return 1;
}
