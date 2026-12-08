// SPDX-License-Identifier: Apache-2.0
// Pure-host unit tests for GaudiRT L2 (zero Gaudi SDK / SCAL / hl-thunk required):
//   1. FIPS 180-4 SHA-256 verification
//   2. PointwiseBuilder & RowReduceBuilder IR validation, hash determinism, TPC-C emission
//   3. FlashInfer-aligned AttentionPlan::plan(), causal skip, SRAM budget, paged gather indices, ArgmaxPlan

#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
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

void test_sha256_fips() {
  std::printf("[1] SHA-256 FIPS 180-4 vectors...\n");
  CHECK(sha256_hex("") ==
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "sha256('')");
  CHECK(sha256_hex("abc") ==
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "sha256('abc')");
  CHECK(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        "sha256(448-bit 2-block)");
}

void test_pointwise_codegen() {
  std::printf("[2] PointwiseBuilder IR, hash determinism, and TPC-C emission...\n");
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
  CHECK(s1.source.find("c + cols") != std::string::npos,
        "SplitHalf1 offsets by cols");
  CHECK(s1.source.find("tpc_sigmoid_f32_safe") != std::string::npos,
        "Uses 0-LUT sigmoid for SiLU");
  CHECK(s1.source.find("v_f32_exp") == std::string::npos,
        "Must never emit SFU LUT exp");

  // Full epilogue with RowVec + ColVec + SRF + FP8 output
  PointwiseBuilder ep("epilogue");
  Val x = ep.input(DType::FP32, Broadcast::Full2D);
  Val rs = ep.input(DType::FP32, Broadcast::RowVec);
  Val cs = ep.input(DType::FP32, Broadcast::ColVec);
  Val alpha = ep.scalar_f32();
  ep.output(ep.mul(ep.mul(ep.mul(x, rs), cs), alpha), DType::FP8_143);
  const auto ep_spec = ep.build();
  CHECK(ep_spec.num_inputs == 3u && ep_spec.num_outputs == 1u && ep_spec.num_srfs == 1u,
        "Epilogue tensor/SRF counts");
  CHECK(ep_spec.source.find("s_f32_ld_g(gen_addr((int5){0, r, 0, 0, 0}, in1))") != std::string::npos,
        "RowVec loads {0, r}");
  CHECK(ep_spec.source.find("s_i32_min(128, cols - c) - 1") != std::string::npos,
        "FP8 store bounds-checks partial tail");

  // Validation guards
  CHECK(expect_throws([] {
          PointwiseBuilder b("empty");
          (void)b.build();
        }),
        "Reject empty outputs");
  CHECK(expect_throws([] {
          PointwiseBuilder b("bad_val");
          b.output(Val{99}, DType::BF16);
        }),
        "Reject out-of-range Val");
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
          b.output(acc, DType::BF16);  // 16 in + 1 out = 17 > 16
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
  std::printf("[3] RowReduceBuilder 1-stage & 2-stage SSA + emission...\n");
  // 2-stage: Fused RMSNorm + FP8 Row Quantize
  RowReduceBuilder b("rms_fp8");
  Val x = b.input(DType::BF16, Broadcast::Full2D);
  Val g = b.input(DType::BF16, Broadcast::ColVec);
  Val eps = b.scalar_f32();
  Val sum_sq = b.reduce_sum_sq(x);
  Val inv_rms = b.rsqrt(b.add(b.mul(sum_sq, b.inv_cols()), eps));
  Val norm = b.mul(b.mul(x, inv_rms), g);
  Val absmax = b.reduce_absmax(norm);
  Val scale = b.max(b.mul(absmax, b.constant(1.0f / 240.0f)), b.constant(1.0e-30f));
  Val q = b.clamp(b.div(norm, scale), b.constant(-240.0f), b.constant(240.0f));
  b.output_2d(q, DType::FP8_143);
  b.output_row_scalar(scale, DType::FP32);
  const auto spec = b.build();

  CHECK(spec.kind == CodegenKind::RowReduce, "Kind == RowReduce");
  CHECK(spec.num_inputs == 2u && spec.num_outputs == 2u && spec.num_srfs == 1u,
        "2-stage counts");
  CHECK(spec.source.find("_cg_reduce_add") != std::string::npos,
        "Emits 0-LUT reduce_add");
  CHECK(spec.source.find("_cg_reduce_max") != std::string::npos,
        "Emits 0-LUT reduce_max");
  CHECK(spec.source.find("v_f32_sel_less_i32_b(lanes + c, cols") != std::string::npos,
        "Tail-masks reduction lanes");
  CHECK(spec.source.find("v_f32_st_tnsr((int5){0, r, 0, 0, 0}, out1") != std::string::npos,
        "Emits {0, r} row scalar store");

  // Validation: 3rd dependent stage must throw
  CHECK(expect_throws([] {
          RowReduceBuilder r("too_deep");
          Val x0 = r.input(DType::BF16);
          Val s1 = r.reduce_max(x0);
          Val s2 = r.reduce_sum(r.sub(x0, s1));
          (void)r.reduce_sum(r.mul(x0, s2));  // stage 3!
        }),
        "Reject > 2 dependent reduction stages");

  // Validation: output_row_scalar on vector Val must throw
  CHECK(expect_throws([] {
          RowReduceBuilder r("vec_row_scalar");
          Val x0 = r.input(DType::BF16);
          r.output_row_scalar(x0, DType::FP32);
        }),
        "Reject vector Val in output_row_scalar");
}

void test_attention_and_argmax_plan() {
  std::printf("[4] AttentionPlan (FlashInfer-aligned) & ArgmaxPlan...\n");
  // Standard GQA causal prefill: H_q=16, H_kv=4, D=128, S_q=512, S_kv=1024
  {
    AttentionConfig cfg{};
    cfg.num_q_heads = 16;
    cfg.num_kv_heads = 4;
    cfg.head_dim = 128;
    cfg.q_len = 512;
    cfg.kv_len = 1024;
    cfg.tile_q = 256;
    cfg.tile_k = 256;
    cfg.causal = true;
    cfg.q_start_offset = 0;

    const auto p = AttentionPlan::plan(cfg);
    CHECK(p.gqa_group_size == 4u, "GQA group size == 4");
    CHECK(p.head_groups_per_pass == 4u, "All 4 KV groups fit in 48 MiB SRAM");
    CHECK(p.sram_bytes_required < 48ull * 1024 * 1024, "Fits in 48 MiB SRAM");
    CHECK(p.q_tiles.size() == 2u && p.kv_tiles.size() == 4u, "Tile counts");
    CHECK(p.active_kv_tiles_for_q_tile(0) == 1u, "Causal skip: qt=0 visits 1 KV tile");
    CHECK(p.active_kv_tiles_for_q_tile(1) == 2u, "Causal skip: qt=1 visits 2 KV tiles");
    CHECK(std::fabs(p.effective_scale - (1.0f / std::sqrt(128.0f))) < 1e-6f,
          "Auto 1/sqrt(D) scale");
  }

  // Decode with q_start_offset = kv_len - q_len
  {
    AttentionConfig cfg{};
    cfg.num_q_heads = 32;
    cfg.num_kv_heads = 8;
    cfg.head_dim = 128;
    cfg.q_len = 1;
    cfg.kv_len = 1000;
    cfg.tile_q = 256;
    cfg.tile_k = 256;
    cfg.causal = true;
    cfg.q_start_offset = 999;

    const auto p = AttentionPlan::plan(cfg);
    CHECK(p.tile_q == 1u, "Clamps tile_q to q_len");
    CHECK(p.kv_tiles.size() == 4u && p.kv_tiles[3].len == 232u, "Tail KV tile len");
    CHECK(p.active_kv_tiles_for_q_tile(0) == 4u, "Decode attends all 4 KV tiles");
  }

  // Huge head count auto-splits head_groups_per_pass to fit SRAM
  {
    AttentionConfig cfg{};
    cfg.num_q_heads = 128;
    cfg.num_kv_heads = 16;
    cfg.head_dim = 128;
    cfg.q_len = 512;
    cfg.kv_len = 1024;
    cfg.tile_q = 256;
    cfg.tile_k = 256;

    const auto p = AttentionPlan::plan(cfg, 48ull * 1024 * 1024);
    CHECK(p.head_groups_per_pass >= 1u && p.head_groups_per_pass < 16u,
          "Auto head-group split on 128-head model");
    CHECK(p.sram_bytes_required <= 48ull * 1024 * 1024, "Split fits 48 MiB SRAM");
  }

  // Impossible single-group SRAM budget throws
  CHECK(expect_throws([] {
          AttentionConfig cfg{};
          cfg.num_q_heads = 16;
          cfg.num_kv_heads = 4;
          cfg.head_dim = 128;
          cfg.q_len = 512;
          cfg.kv_len = 1024;
          cfg.tile_q = 256;
          cfg.tile_k = 256;
          (void)AttentionPlan::plan(cfg, 512ull * 1024);  // 512 KiB < 1 group
        }),
        "Fail fast when 1 KV group exceeds SRAM");

  // Paged gather indices across shuffled pages + padding tail
  {
    AttentionConfig cfg{};
    cfg.num_q_heads = 8;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 128;
    cfg.q_len = 4;
    cfg.kv_len = 30;  // 2 pages of size 16 (last page partial: 14 tokens)
    cfg.tile_q = 4;
    cfg.tile_k = 128;
    cfg.causal = true;
    cfg.q_start_offset = 26;

    const auto p = AttentionPlan::plan(cfg);
    const std::vector<int32_t> pages = {5, 2};  // shuffled physical pages
    const auto idx = p.build_paged_gather_indices(pages, /*page_size=*/16u, /*max_slots=*/256u);
    CHECK(idx.size() == 1u * 2u * 128u, "Gather index buffer count");
    // Logical k=0 -> page 5, off 0 -> slot 80 -> head 0: 160, head 1: 161
    CHECK(idx[0 * 128 + 0] == 160 && idx[1 * 128 + 0] == 161, "k=0 slot mapping");
    // Logical k=17 -> page 2, off 1 -> slot 33 -> head 0: 66, head 1: 67
    CHECK(idx[0 * 128 + 17] == 66 && idx[1 * 128 + 17] == 67, "k=17 shuffled page mapping");
    // Padding k=30 (>= kv_len) aliases safe slot 0 (slot 80)
    CHECK(idx[0 * 128 + 30] == 160 && idx[1 * 128 + 30] == 161, "Padding aliases safe slot 0");
  }

  // ArgmaxPlan
  {
    const auto a1 = plan_argmax(/*rows=*/1u, /*cols=*/128256u);
    CHECK(a1.parts == 24u, "Single-row decode splits argmax across 24 TPC cores");
    CHECK(a1.total_bytes == argmax_workspace_bytes(1u, 128256u) && a1.total_bytes >= 768u,
          "Argmax workspace bytes aligned");
    const auto a2 = plan_argmax(/*rows=*/64u, /*cols=*/128256u);
    CHECK(a2.parts == 1u, "Batched rows>=24 uses 1 part per row");
  }
}

}  // namespace

int main() {
  std::printf("=== Test 00b: GaudiRT L2 Pure-Host Unit Tests ===\n");
  test_sha256_fips();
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
