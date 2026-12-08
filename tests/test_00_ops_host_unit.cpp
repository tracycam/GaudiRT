// SPDX-License-Identifier: Apache-2.0
// Pure-host unit tests for GaudiRT L2 (zero Gaudi SDK / SCAL / hl-thunk required):
//   1. FIPS 180-4 SHA-256 + hermetic KernelCache header/compiler/flag hashing
//   2. PointwiseBuilder & RowReduceBuilder: owner-tagged Val, cast(DType), single-source math/FP8
//   3. FlashInfer-aligned AttentionPlan (single-source SRAM layout, sliding window, BatchAttentionPlan)
//   4. Overflow-free ArgmaxPlan boundary & sentinel guards

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unistd.h>
#include <vector>

#include "gaudirt/ops/attention_plan.hpp"
#include "gaudirt/ops/codegen.hpp"
#include "gaudirt/ops/kernel_cache.hpp"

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
  CHECK(s1.source == s2.source, "SwiGLU emitted TPC-C deterministic");
  CHECK(s1.num_inputs == 1u && s1.num_outputs == 1u && s1.num_srfs == 0u,
        "SplitHalf pair uses 1 tensor descriptor");
  CHECK(s1.source.find("#include \"tpc_math_safe.h\"") != std::string::npos,
        "Includes 0-LUT tpc_math_safe.h");
  CHECK(s1.source.find("_cg_sqrt_f32") == std::string::npos &&
            s1.source.find("_cg_rcp_f32") == std::string::npos,
        "No parallel private math helpers in preamble");
  CHECK(s1.source.find("v_f32_exp") == std::string::npos,
        "Must never emit SFU LUT exp");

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
  CHECK(ep_spec.source.find("tpc_sqrt_f32_safe") != std::string::npos,
        "Uses canonical IEEE tpc_sqrt_f32_safe");
  CHECK(ep_spec.source.find("tpc_rcp_f32_safe") != std::string::npos,
        "Uses canonical NaN-preserving tpc_rcp_f32_safe");
  CHECK(ep_spec.source.find("tpc_round_f32_to_e4m3") != std::string::npos,
        "Uses single-rounding E4M3 writeback (zero FP32->BF16->E4M3 double rounding)");
  CHECK(ep_spec.source.find("s_i32_min(128, cols - c) - 1") != std::string::npos,
        "FP8 store bounds-checks partial tail");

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
          for (int i = 0; i < 33; ++i) (void)b.scalar_f32();
        }),
        "Reject > 32 TPC SRFs");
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
  CHECK(fspec.source.find("convert_float128_to_bfloat128") != std::string::npos,
        "RowReduce cast(BF16) emits explicit BF16 rounding before reduction");
  CHECK(fspec.source.find("v_f32_reduce_nolut_add") != std::string::npos &&
            fspec.source.find("_cg_reduce_add") == std::string::npos,
        "RowReduce uses built-in 0-LUT v_f32_reduce_nolut_add");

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
  CHECK(spec.source.find("v_f32_reduce_nolut_max") != std::string::npos &&
            spec.source.find("tpc_round_f32_to_e4m3") != std::string::npos,
        "2-stage RowReduce emits built-in 0-LUT max + single-rounding E4M3");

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
              p.sram_bytes_required < 48ull * 1024 * 1024,
          "Single-source SRAM layout exact");
    CHECK(p.active_kv_tiles_for_q_tile(0) == 1u && p.active_kv_tiles_for_q_tile(1) == 2u,
          "Causal early-skip");
    CHECK(p.estimated_mme_ops == (1u + 2u) * 8u, "Exact MME op count estimate");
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
    CHECK(p.estimated_tpc_ops == 575u && p.sram_bytes_required < 48ull * 1024 * 1024,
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
}

}  // namespace

int main() {
  std::printf("=== Test 00b: GaudiRT L2 Pure-Host Unit Tests ===\n");
  test_sha256_and_hermetic_cache_hash();
  test_pointwise_codegen();
  test_row_reduce_codegen();
  test_attention_and_argmax_plan();

  if (g_failures == 0) {
    std::printf("=== Test 00b: ALL L2 PURE-HOST UNIT TESTS PASSED ===\n");
    return 0;
  }
  std::printf("=== Test 00b: FAILED (%d failures) ===\n", g_failures);
  return 1;
}
