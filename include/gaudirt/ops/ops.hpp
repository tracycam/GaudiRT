// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "gaudirt/device.hpp"
#include "gaudirt/graph.hpp"
#include "gaudirt/stream.hpp"
#include "gaudirt/types.hpp"
#include "gaudirt/ops/attention_plan.hpp"
#include "gaudirt/ops/codegen.hpp"
#include "gaudirt/ops/kernel_cache.hpp"
#include "gaudirt/ops/linear_attn_plan.hpp"
#include "gaudirt/ops/moe_plan.hpp"

namespace gaudirt::ops {

// =============================================================================
// Generic Codegen Kernel Launchers (work identically in Eager & Stream Capture)
// =============================================================================
// Address-only overloads derive FCD-first TensorDescs and safe in-place Access
// flags directly from CodegenKernelSpec::input_params / output_params.
void launch_pointwise(
    Stream& stream,
    KernelCache& cache,
    const CodegenKernelSpec& spec,
    const std::vector<AddrRef>& inputs,
    const std::vector<AddrRef>& outputs,
    uint32_t rows,
    uint32_t cols,
    const std::vector<SrfArg>& srfs = {});

void launch_row_reduce(
    Stream& stream,
    KernelCache& cache,
    const CodegenKernelSpec& spec,
    const std::vector<AddrRef>& inputs,
    const std::vector<AddrRef>& outputs,
    uint32_t rows,
    uint32_t cols,
    const std::vector<SrfArg>& srfs = {});

// Explicit TensorDesc overloads (for custom strides / advanced callers).
void launch_pointwise(
    Stream& stream,
    KernelCache& cache,
    const CodegenKernelSpec& spec,
    const std::vector<TensorDesc>& inputs,
    const std::vector<TensorDesc>& outputs,
    uint32_t rows,
    uint32_t cols,
    const std::vector<SrfArg>& srfs = {});

void launch_row_reduce(
    Stream& stream,
    KernelCache& cache,
    const CodegenKernelSpec& spec,
    const std::vector<TensorDesc>& inputs,
    const std::vector<TensorDesc>& outputs,
    uint32_t rows,
    const std::vector<SrfArg>& srfs = {});

// =============================================================================
// Codegen-Powered Fused Operators (compiled & cached via KernelCache)
// =============================================================================
void swiglu(Stream& stream, KernelCache& cache,
            AddrRef gate_up, AddrRef out,
            uint32_t rows, uint32_t inter_dim,
            DType dtype = DType::BF16,
            float clamp_limit = 0.0f);

// Fused FP8 GateUp GEMM dequant + SwiGLU (eliminates [rows, 2*inter_dim] intermediate):
//   gate = cast(gate_raw * [row_scale] * [col_scale[0:inter_dim]], out_dtype)
//   up   = cast(up_raw   * [row_scale] * [col_scale[inter_dim:2*inter_dim]], out_dtype)
//   out  = silu(gate) * up
// Pass AddrRef{} for unused optional scales; bit-exact with epilogue + swiglu().
void dequant_swiglu(Stream& stream, KernelCache& cache,
                    AddrRef gate_up_raw,
                    AddrRef row_scale,
                    AddrRef col_scale,
                    AddrRef out,
                    uint32_t rows, uint32_t inter_dim,
                    DType in_dtype = DType::FP32,
                    DType out_dtype = DType::BF16);

void geglu(Stream& stream, KernelCache& cache,
           AddrRef gate_up, AddrRef out,
           uint32_t rows, uint32_t inter_dim,
           DType dtype = DType::BF16,
           bool approx_tanh = true);

void swiglu_oai(Stream& stream, KernelCache& cache,
                AddrRef gate_up, AddrRef out,
                uint32_t rows, uint32_t inter_dim,
                float alpha = 1.702f, float limit = 7.0f,
                DType dtype = DType::BF16);

void residual_add(Stream& stream, KernelCache& cache,
                  AddrRef a, AddrRef b, AddrRef out,
                  uint32_t rows, uint32_t cols,
                  DType dtype = DType::BF16);

// Fused gated-multiply + optional residual add (Codegen-powered -> Gaudi2VliwAsm):
//   g   = gate_is_row_scalar ? gate[row] : gate[row, col]
//   act = sigmoid_gate ? sigmoid(g) : silu(g)
//   out = x * act [+ residual]
// Pass AddrRef{} for unused `residual`. Supports exact in-place `out == x` or `out == residual`.
void gated_mul_add(Stream& stream, KernelCache& cache,
                   AddrRef x, AddrRef gate, AddrRef residual, AddrRef out,
                   uint32_t rows, uint32_t cols,
                   bool sigmoid_gate = true,
                   bool gate_is_row_scalar = false,
                   DType dtype = DType::BF16,
                   DType gate_dtype = DType::BF16,
                   uint32_t x_row_stride = 0u,
                   uint32_t gate_row_stride = 0u);

// Fused FP8 GEMM dequant / epilogue:
//   out = x * [row_scale] * [col_scale] + [bias] + [residual]
// Pass AddrRef{0} for any unused optional operand; Codegen specializes the DAG.
// `row_scale` is FP32 {1, rows}; `col_scale` is FP32 {cols}; `bias` is `bias_dtype` {cols};
// `residual` is `out_dtype` {cols, rows}.
void bias_scale_residual_epilogue(
    Stream& stream, KernelCache& cache,
    AddrRef x,
    AddrRef row_scale,
    AddrRef col_scale,
    AddrRef bias,
    AddrRef residual,
    AddrRef out,
    uint32_t rows, uint32_t cols,
    DType in_dtype = DType::FP32,
    DType out_dtype = DType::BF16,
    DType bias_dtype = DType::BF16);

void row_softmax(Stream& stream, KernelCache& cache,
                 AddrRef in, AddrRef out,
                 uint32_t rows, uint32_t cols,
                 DType in_dtype = DType::BF16,
                 DType out_dtype = DType::BF16);

// Single-kernel 2-stage fused RMSNorm + Dynamic Per-Row FP8_143 Quantize:
//   norm = (x / sqrt(mean(x^2) + eps)) * (gamma + weight_offset)
//   row_scale = max(max(|norm|) / fp8_max, 1e-30)
//   out_fp8 = fp8_143(clamp(norm / row_scale, -fp8_max, fp8_max))
// FP32 accumulation domain: per-row sum_i(x_i^2) must remain finite in FP32 (<= FLT_MAX;
// e.g. for cols=4096, |x| <= ~2.8e17; larger inputs overflow sum_sq -> inv_rms=0).
void rms_norm_fp8_quant(Stream& stream, KernelCache& cache,
                        AddrRef x, AddrRef gamma,
                        AddrRef out_fp8, AddrRef out_row_scale,
                        uint32_t rows, uint32_t cols,
                        float eps = 1e-6f,
                        float weight_offset = 0.0f,
                        float fp8_max = 240.0f);

// =============================================================================
// Curated Gaudi2 AOT Operators (zero Synapse; VLM / SIMD-handcrafted)
// =============================================================================

// BF16 Embedding table lookup supporting both INT32 (`indices_are_i64=false`) and
// little-endian INT64 (`indices_are_i64=true`) device token indices.
//   weight  : [vocab_size, hidden_dim] BF16
//   indices : [num_tokens] INT32 or INT64
//   out     : [num_tokens, hidden_dim] BF16 (must not alias weight or indices)
void embedding(Stream& stream, KernelCache& cache,
               AddrRef weight, AddrRef indices, AddrRef out,
               uint32_t num_tokens, uint32_t vocab_size, uint32_t hidden_dim,
               bool indices_are_i64 = false,
               AddrRef oob_flag = AddrRef{});

// Row quantization format for general >4 GiB 64-bit row gather tables.
enum class TableQuantMode : uint8_t {
  BF16             = 0,  // weight: [num_rows, dim] BF16; scale unused
  FP8_E4M3_UE8M0   = 1,  // weight: [num_rows, dim] FP8_143 (IEEE-143); scale: [num_rows, dim / block_size] UINT8 (OCP E8M0)
  MXFP4_UE8M0      = 2,  // weight: [num_rows, dim / 2] UINT8 (lo=even, hi=odd); scale: [num_rows, dim / block_size] UINT8 (OCP E8M0)
  FP8_E4M3FN_UE8M0 = 3,  // weight: [num_rows, dim] UINT8 (OCP E4M3FN, e=15 finite); scale: [num_rows, dim / block_size] UINT8 (OCP E8M0)
};

struct QuantizedGatherConfig {
  uint64_t num_rows = 0;         // Number of rows resident in this table/shard (may span >4 GiB)
  uint64_t row_lo = 0;           // First global row ID owned by this shard; idx outside [row_lo, row_lo+num_rows) -> 0
  uint32_t num_indices = 0;      // Number of rows to gather
  uint32_t dim = 0;              // Output columns per row (BF16); quantized modes require dim % block_size == 0
  uint32_t block_size = 32;      // Elements per OCP UE8M0 scale block (32 for FP8_E4M3_UE8M0 / MXFP4_UE8M0)
  TableQuantMode mode = TableQuantMode::FP8_E4M3_UE8M0;
  bool indices_are_i64 = false;  // false: INT32 [num_indices], true: little-endian INT64 [num_indices]
};

// General >4 GiB 64-bit quantized/BF16 row gather to BF16 output:
//   - Works identically across HBM, SRAM, and Host PMMU (Device::register_host_memory / alloc_host_pinned)
//     in both Eager mode and GraphExec single-graph capture.
//   - Addresses multi-gigabyte (>4 GiB) tables via hardware 3D slabbed TensorDesc coordinates.
//   - Global indices outside [row_lo, row_lo + num_rows) never touch `weight`/`scale` and output 0.
void quantized_embedding_gather(Stream& stream, KernelCache& cache,
                                AddrRef weight, AddrRef scale,
                                AddrRef indices, AddrRef out,
                                const QuantizedGatherConfig& cfg);

// =============================================================================
// General Indexing & Sequence Primitives (Pure Gaudi2VliwAsm, zero tpc-clang)
// =============================================================================

// General 2D row gather:
//   src     : [num_src_rows, src_row_stride] (default src_row_stride = row_elems * src_col_stride)
//   indices : [num_out_rows] INT32 (or little-endian INT64 when indices_are_i64=true)
//   out     : [num_out_rows, row_elems]
// Fast 256-byte vectorized copy when src_col_stride == 1 && rshift_i32 == 0 (all dtypes:
// BF16, FP16, FP32, INT32, FP8_143, UINT8); strided INT32 + optional right-shift path when
// src_col_stride > 1 || rshift_i32 > 0 (e.g. device-side req_to_token -> block_table extraction).
// Negative indices leave `out[r]` untouched when `skip_negative=true`; otherwise OOB writes 0.
void row_gather(Stream& stream, KernelCache& cache,
                AddrRef src, AddrRef indices, AddrRef out,
                uint32_t num_out_rows, uint32_t num_src_rows, uint32_t row_elems,
                DType dtype = DType::BF16,
                bool indices_are_i64 = false,
                bool skip_negative = false,
                uint32_t src_col_stride = 1u,
                uint32_t src_row_stride = 0u,
                uint32_t rshift_i32 = 0u,
                AddrRef oob_flag = AddrRef{});

// Scatter packed integers into distinct rows of an INT32 matrix.
// Caller supplies 0 <= starts[i] <= ends[i] <= width with sum(ends - starts) == count;
// out-of-range row ids (including INT64 rows with nonzero high word) are skipped.
// INT64 input values are narrowed to INT32 in registers with zero src SRAM scratch.
// Returns the transient SRAM reservation (only spans * 4B offsets + alignment).
size_t row_span_scatter_i32(Stream& stream, KernelCache& cache, SramArena& sram,
                            AddrRef src, AddrRef rows, AddrRef starts, AddrRef ends,
                            AddrRef dst, uint32_t count, uint32_t spans,
                            uint32_t height, uint32_t width, bool src_i64, bool rows_i64);

// General 2D row scatter (unifies index_put_(dim=0), state-pool copy, and state-pool zeroing):
//   src     : [num_in_rows, row_elems] (ignored / may be null when fill_zero=true)
//   indices : [num_in_rows] INT32 (or little-endian INT64 when indices_are_i64=true)
//   dst     : [num_dst_rows, row_elems] with row stride `dst_row_stride` (0 = contiguous `row_elems`)
// Out-of-range indices (< 0 or >= num_dst_rows) are skipped cleanly without modifying `dst`.
// When `dst_row_stride > row_elems`, columns `[row_elems, dst_row_stride)` remain untouched.
void row_scatter(Stream& stream, KernelCache& cache,
                 AddrRef src, AddrRef indices, AddrRef dst,
                 uint32_t num_in_rows, uint32_t num_dst_rows, uint32_t row_elems,
                 DType dtype = DType::BF16,
                 bool indices_are_i64 = false,
                 bool fill_zero = false,
                 uint32_t dst_row_stride = 0u,
                 AddrRef oob_flag = AddrRef{});

// 2D dim=1 gather: out[r, c] = (0 <= idx < src_cols) ? src[r, idx] : 0.
void gather_dim1(Stream& stream, KernelCache& cache,
                 AddrRef src, AddrRef indices, AddrRef out,
                 uint32_t rows, uint32_t src_cols, uint32_t out_cols,
                 DType dtype = DType::FP32,
                 bool indices_are_i64 = false,
                 AddrRef oob_flag = AddrRef{});

// 2D dim=1 scatter: dst[r, idx] = fill_scalar ? scalar_bits : src[r, c] (OOB skipped).
void scatter_dim1(Stream& stream, KernelCache& cache,
                  AddrRef src, AddrRef indices, AddrRef dst,
                  uint32_t rows, uint32_t src_cols, uint32_t dst_cols,
                  DType dtype = DType::FP32,
                  bool indices_are_i64 = false,
                  bool fill_scalar = false,
                  uint32_t scalar_bits = 0u,
                  AddrRef oob_flag = AddrRef{});

// 2D dim=1 scatter with explicit `idx_cols <= src_cols` row stride and native 64-bit int64 data.
void scatter_dim1_ex(Stream& stream, KernelCache& cache,
                     AddrRef src, AddrRef indices, AddrRef dst,
                     uint32_t rows, uint32_t idx_cols, uint32_t src_cols, uint32_t dst_cols,
                     DType dtype = DType::FP32,
                     bool data_is_i64 = false,
                     bool indices_are_i64 = false,
                     bool fill_scalar = false,
                     uint64_t scalar_bits64 = 0ull,
                     AddrRef oob_flag = AddrRef{});

// Prefix sum along the last dimension of [rows, cols] (INT32, FP32, BF16; supports out == in).
void cumsum_last_dim(Stream& stream, KernelCache& cache,
                     AddrRef in, AddrRef out,
                     uint32_t rows, uint32_t cols,
                     DType dtype = DType::INT32,
                     bool exclusive = false);

// Running maximum along the last dimension of [rows, cols] (INT32, FP32, BF16):
//   out_values  : [rows, cols] (same dtype as in; supports out_values == in)
//   out_indices : [rows, cols] INT32 (PyTorch semantics: ties keep the later index)
void cummax_last_dim(Stream& stream, KernelCache& cache,
                     AddrRef in, AddrRef out_values, AddrRef out_indices,
                     uint32_t rows, uint32_t cols,
                     DType dtype = DType::INT32);

// Exact full 32-bit signed integer binary / unary / fill ops (0-LUT, 64-lane SIMD, zero FP32 rounding):
enum class Int32BinaryOp : uint32_t {
  Add        = 0,   // (a + b) mod 2^32
  Sub        = 1,   // (a - b) mod 2^32
  Mul        = 2,   // (a * b) mod 2^32
  Min        = 3,   // min(a, b)
  Max        = 4,   // max(a, b)
  WrapNeg    = 5,   // (a < 0) ? (a + b) : a
  BitwiseAnd = 6,   // a & b
  BitwiseOr  = 7,   // a | b
  BitwiseXor = 8,   // a ^ b
  FloorDiv   = 9,   // exact Python/PyTorch floor(a / b)
  TruncDiv   = 10,  // exact trunc(a / b)
  Remainder  = 11,  // exact Python/PyTorch floor remainder
  Fill       = 12,  // out[i] = b_scalar (`a`, `b` may be AddrRef{})
  Abs        = 13,  // (a < 0) ? -a : a (`b` may be AddrRef{})
  Shl        = 14,  // a << b (shift >= 32 -> 0)
  Ashr       = 15,  // arithmetic a >> b (signed; shift >= 32 -> sign fill)
};

// Exact integer comparison ops producing UINT8 (0/1 bool):
enum class IntCmpOp : uint32_t {
  Eq = 0,
  Ne = 1,
  Lt = 2,
  Le = 3,
  Gt = 4,
  Ge = 5,
};

// Native 256B-SIMD byte / boolean logic ops (0-LUT, full 256B vector ALU):
enum class ByteLogicOp : uint32_t {
  BoolNot = 0,  // unary: out = (a == 0) ? 1 : 0
  BoolOr  = 1,  // out = ((a | b) != 0) ? 1 : 0
  BoolAnd = 2,  // out = ((a != 0) & (b != 0)) ? 1 : 0
  BoolXor = 3,  // out = ((a != 0) ^ (b != 0)) ? 1 : 0
  U8Or    = 4,  // out = a | b
  U8And   = 5,  // out = a & b
  U8Xor   = 6,  // out = a ^ b
};

// Contiguous 1D byte/bool unary or binary logic op (`b` unused for BoolNot). Supports in-place.
void byte_logic_1d(Stream& stream, KernelCache& cache,
                   AddrRef a, AddrRef b, AddrRef out,
                   uint32_t num_elems, ByteLogicOp op);

// Row-broadcast byte/bool binary op: `a` [rows, cols] op `b` [rows, 1] -> `out` [rows, cols].
// Fast 256B-coalesced packed paths for cols in {4, 8, 16}; general 256B vector path for any cols.
void byte_logic_row_bcast(Stream& stream, KernelCache& cache,
                          AddrRef a, AddrRef b, AddrRef out,
                          uint32_t rows, uint32_t cols, ByteLogicOp op);

// Packed 256B-SIMD last-dim row reduction for small power-of-2 cols in {4, 8, 16} (FP32 / BF16):
enum class ReduceSmallKOp : uint32_t {
  Max = 0,
  Min = 1,
  Sum = 2,
};

void row_reduce_small_k(Stream& stream, KernelCache& cache,
                        AddrRef in, AddrRef out,
                        uint32_t rows, uint32_t cols,
                        DType dtype, ReduceSmallKOp op);

// Associative prefix scan ops along the last dimension (`scan_last_dim`):
enum class ScanOp : uint32_t {
  Sum  = 0,  // identity 0
  Prod = 1,  // identity 1
  Max  = 2,  // identity -Inf / INT_MIN / 0(u8); IEEE NaN-propagating for float
};

// General axis reduction ops (`reduce_axis`):
enum class ReduceAxisOp : uint32_t {
  Sum  = 0,
  Min  = 1,  // IEEE NaN-propagating for float
  Max  = 2,  // IEEE NaN-propagating for float
  Prod = 3,
  Mean = 4,  // FP32 / BF16 only
};

// Device-driven 24-core 256B-SIMD dynamic slice copy along dim 0 (zero temp buffers, zero host sync):
// Reads signed 32- or 64-bit device scalars (offset_dev, size_dev) and copies only the valid
// clamped interval with full 64-bit OOB/zero safety:
//   offset_src == true  : src[offset + j, :] -> dst[j, :]
//   offset_src == false : src[j - offset, :] -> dst[j, :]
// `src`: [src_rows, row_bytes] raw bytes; `dst`: [dst_rows, row_bytes] raw bytes (disjoint from src).
void slice_copy_dynamic(Stream& stream, KernelCache& cache,
                        AddrRef src, AddrRef dst,
                        AddrRef offset_dev, AddrRef size_dev,
                        uint32_t src_rows, uint32_t dst_rows, uint32_t row_bytes,
                        bool offset_src,
                        bool offset_is_i64 = true,
                        bool size_is_i64 = true);

// 24-core 0-LUT 256B-SIMD associative prefix scan along last dim of [rows, cols]:
// Supports DType::FP32, DType::BF16, DType::INT32, DType::UINT8, plus INT64 via `is_i64=true`.
// Supports safe in-place `out == in`. Uses SRAM-resident 3-phase decoupled block scan when
// `sram != nullptr` and `rows < 24 && cols >= 4096` (zero host loops/sync; returns peak SRAM bytes).
size_t scan_last_dim(Stream& stream, KernelCache& cache, SramArena* sram,
                     AddrRef in, AddrRef out,
                     uint32_t rows, uint32_t cols,
                     DType dtype, bool is_i64,
                     ScanOp op, bool exclusive = false);

// 24-core 0-LUT 256B-SIMD general axis reduction: [outer, reduce_dim, inner] -> [outer, inner].
// Supports DType::FP32, DType::BF16, DType::INT32, plus INT64 via `is_i64=true`.
// Uses SRAM-resident 2-stage partial reduction when `sram != nullptr` and single-stage work
// underfills 24 cores (zero host loops/sync; returns peak SRAM bytes).
size_t reduce_axis(Stream& stream, KernelCache& cache, SramArena* sram,
                   AddrRef in, AddrRef out,
                   uint32_t outer, uint32_t reduce_dim, uint32_t inner,
                   DType dtype, bool is_i64,
                   ReduceAxisOp op);

// Contiguous 1D exact 32-bit signed integer binary / unary / fill op on `num_elems` INT32 elements.
// Supports in-place `out == a` or `out == b`. Pass `b_is_scalar=true` with `b_scalar` to broadcast
// any 32-bit scalar (`b` may be AddrRef{}); set `scalar_on_lhs=true` for `b_scalar op a`.
void i32_binary(Stream& stream, KernelCache& cache,
                AddrRef a, AddrRef b, AddrRef out,
                uint32_t num_elems, Int32BinaryOp op,
                bool b_is_scalar = false, int32_t b_scalar = 0,
                bool scalar_on_lhs = false);

// Contiguous 1D exact 32-bit integer ternary select: out[i] = (cond[i] != 0) ? a[i] : b[i].
// `cond` is UINT8 (bool), `a`/`b`/`out` are INT32. Supports in-place and scalar `a`/`b`.
void i32_where(Stream& stream, KernelCache& cache,
               AddrRef cond, AddrRef a, AddrRef b, AddrRef out,
               uint32_t num_elems,
               bool a_is_scalar = false, int32_t a_scalar = 0,
               bool b_is_scalar = false, int32_t b_scalar = 0);

// Contiguous 1D exact 32-bit signed integer comparison: `a`, `b` INT32 -> `out` UINT8 (0/1).
void i32_cmp(Stream& stream, KernelCache& cache,
             AddrRef a, AddrRef b, AddrRef out,
             uint32_t num_elems, IntCmpOp op,
             bool b_is_scalar = false, int32_t b_scalar = 0);

// Exact full 64-bit little-endian signed integer binary ops (zero 32-bit truncation, 0-LUT):
enum class Int64BinaryOp : uint32_t {
  Add        = 0,   // (a + b) mod 2^64
  Sub        = 1,   // (a - b) mod 2^64
  Mul        = 2,   // (a * b) mod 2^64
  BitwiseXor = 3,   // a ^ b
  BitwiseAnd = 4,   // a & b
  BitwiseOr  = 5,   // a | b
  Remainder  = 6,   // exact Python/PyTorch floor remainder: a - floor(a / b) * b
  Min        = 7,   // min(a, b)
  Max        = 8,   // max(a, b)
  FloorDiv   = 9,   // exact Python/PyTorch floor(a / b)
  TruncDiv   = 10,  // exact trunc(a / b)
  Fill       = 11,  // out[i] = b_scalar (`a`, `b` may be AddrRef{})
  Abs        = 12,  // (a < 0) ? -a : a (`b` may be AddrRef{})
  Shl        = 13,  // a << b (shift >= 64 -> 0)
  Ashr       = 14,  // arithmetic a >> b (signed; shift >= 64 -> sign fill)
  WrapNeg    = 15,  // exact 64-bit (a < 0) ? (a + b) : a
};

// Exact bit-level 256B-SIMD OCP E4M3FN (1-4-3, bias 7, max 448, RTNE, 0x7f/0xff NaN) <-> FP32 cast.
// `to_fp8 == true`:  src FP32 [num_elems] -> dst UINT8/FP8 [num_elems].
// `to_fp8 == false`: src UINT8/FP8 [num_elems] -> dst FP32 [num_elems].
void fp8_e4m3fn_cast(Stream& stream, KernelCache& cache,
                     AddrRef src, AddrRef dst,
                     uint32_t num_elems, bool to_fp8);

// Single-launch 24-core 0-LUT binary search (PyTorch searchsorted with exact IEEE NaN -> seq_len).
// `sorted_seq`: [seq_batched ? batch : 1, seq_len]; `queries`: [batch, num_queries];
// `out`: [batch, num_queries] INT32 (out_i64=false) or INT64 (out_i64=true).
// `data_dtype`: DType::FP32, DType::BF16, DType::INT32; set `data_is_i64=true` for 64-bit int64.
void searchsorted(Stream& stream, KernelCache& cache,
                  AddrRef sorted_seq, AddrRef queries, AddrRef out,
                  uint32_t batch, uint32_t seq_len, uint32_t num_queries,
                  bool seq_batched, DType data_dtype, bool data_is_i64,
                  bool right, bool out_i64);

// Single-launch 24-core 256B-SIMD axis scatter:
//   dst[o, indices[i], :] = src[o, i, :] for o in [0, outer), i in [0, idx_len).
// `src`: [outer, idx_len, inner_bytes] raw bytes; `dst`: [outer, dim_size, inner_bytes] raw bytes;
// `indices`: [idx_len] INT32 (idx_is_i64=false) or INT64 (idx_is_i64=true).
void scatter_axis(Stream& stream, KernelCache& cache,
                  AddrRef src, AddrRef indices, AddrRef dst,
                  uint32_t outer, uint32_t idx_len, uint32_t dim_size,
                  uint32_t inner_bytes, bool idx_is_i64,
                  AddrRef oob_flag = AddrRef{});

// Single-launch 256B-L1D-coherent deterministic ND axis scatter-add (zero atomics):
//   dst[o, indices[o, s, k], k] += src[o, s, k]
//   for o in [0, outer), s in [0, src_dim), k in [0, inner).
// Supports FP32 / BF16 / INT32 (`data_is_i64=false`) and INT64 (`data_dtype=INT32, data_is_i64=true`),
// with INT32 or INT64 `indices`. Negative or >= dst_dim indices are skipped cleanly.
void scatter_add_axis(Stream& stream, KernelCache& cache,
                      AddrRef dst, AddrRef indices, AddrRef src,
                      uint32_t outer, uint32_t dst_dim, uint32_t src_dim, uint32_t inner,
                      DType data_dtype, bool data_is_i64, bool idx_is_i64,
                      AddrRef oob_flag = AddrRef{});

// Single-launch 24-core 256B-SIMD axis block gather:
//   dst[o, k, :] = src[o, indices[o, k], :] for o in [0, outer), k in [0, out_dim).
// `src`: [outer, src_dim, inner_bytes] raw bytes; `dst`: [outer, out_dim, inner_bytes] raw bytes;
// `indices`: [outer, out_dim] INT32 (idx_is_i64=false) or INT64 (idx_is_i64=true).
void gather_axis_block(Stream& stream, KernelCache& cache,
                       AddrRef src, AddrRef indices, AddrRef dst,
                       uint32_t outer, uint32_t src_dim, uint32_t out_dim,
                       uint32_t inner_bytes, bool idx_is_i64,
                       AddrRef oob_flag = AddrRef{});

// Single-launch 24-core 256B-SIMD 64-bit row broadcast:
//   dst[r, c] = src[r] for r in [0, rows), c in [0, cols) (64-bit elements, zero temp buffers).
void bcast_row_u64(Stream& stream, KernelCache& cache,
                   AddrRef src, AddrRef dst,
                   uint32_t rows, uint32_t cols);

// Contiguous 1D exact 64-bit binary / unary / fill op on `num_elems` little-endian int64 elements.
// Supports in-place `out == a` or `out == b`. Pass `b_is_scalar=true` with `b_scalar`
// to broadcast an arbitrary 64-bit scalar constant (`b` may be AddrRef{}).
void i64_binary(Stream& stream, KernelCache& cache,
                AddrRef a, AddrRef b, AddrRef out,
                uint32_t num_elems, Int64BinaryOp op,
                bool b_is_scalar = false, int64_t b_scalar = 0,
                bool scalar_on_lhs = false);

// Contiguous 1D exact 64-bit signed integer comparison: `a`, `b` INT64 -> `out` UINT8 (0/1).
void i64_cmp(Stream& stream, KernelCache& cache,
             AddrRef a, AddrRef b, AddrRef out,
             uint32_t num_elems, IntCmpOp op,
             bool b_is_scalar = false, int64_t b_scalar = 0);

// Contiguous 1D exact IEEE-754 RNE signed int64 -> float32 conversion.
void i64_to_f32(Stream& stream, KernelCache& cache,
                AddrRef src, AddrRef dst, uint32_t num_elems);

// Contiguous signed int32 <-> int64, sign extension or low-word truncation.
void index_cast(Stream& stream, KernelCache& cache, AddrRef src, AddrRef dst,
                uint32_t count, bool widen);

// Integer progression, with the result stored as signed 32- or 64-bit words.
void integer_arange(Stream& stream, KernelCache& cache, AddrRef out,
                    uint32_t count, int64_t start, int64_t step, bool wide);

// Per-row exact Top-K along the last dimension of [rows, cols] (BF16 or FP32):
//   out_values  : [rows, k] (same dtype as in)
//   out_indices : [rows, k] INT32 (deterministic smallest-index tie-breaking)
// Returns peak temporary SRAM bytes for graph resource tracking.
size_t row_topk(Stream& stream, KernelCache& cache, SramArena& sram,
              AddrRef in, AddrRef out_values, AddrRef out_indices,
              uint32_t rows, uint32_t cols, uint32_t k,
              DType dtype = DType::FP32,
              bool largest = true,
              bool sorted = true);

// Per-row device-dynamic-length exact largest Top-K along the last dim of [rows, max_cols]:
//   in          : [rows, max_cols] FP32 or BF16
//   row_lens    : [rows] INT32 (clamped to [0, max_cols]; strictly O(row_lens[r]) inspected)
//   out_values  : [rows, k] same dtype as `in` (-inf past min(row_lens[r], k))
//   out_indices : [rows, k] INT32 (in [0, row_lens[r]), -1 past min(row_lens[r], k))
//   k           : in [1, 2048]
//   sorted      : false => ascending column order (short-circuits row_len <= k without radix-select);
//                 true  => descending value order with smallest-index tie-breaking (invalid last).
// Returns peak temporary SRAM bytes used (0 when single-stage or `sram == nullptr`).
size_t row_topk_dynamic(Stream& stream, KernelCache& cache, SramArena* sram,
                        AddrRef in, AddrRef row_lens,
                        AddrRef out_values, AddrRef out_indices,
                        uint32_t rows, uint32_t max_cols, uint32_t k,
                        DType dtype = DType::FP32,
                        bool sorted = false);

// BF16 RMSNorm: AOT register-batched kernel for cols <= 8192; Codegen fallback for > 8192.
// FP32 accumulation domain: per-row sum_i(x_i^2) <= FLT_MAX (same across all rms_norm* ops).
void rms_norm(Stream& stream, KernelCache& cache,
              AddrRef x, AddrRef gamma, AddrRef out,
              uint32_t rows, uint32_t cols,
              float eps = 1e-6f, float weight_offset = 0.0f,
              uint32_t x_row_stride = 0u);

// BF16 Fused Residual-Add + RMSNorm:
//   residual_out = bf16(x + residual), norm_out = rms_norm(residual_out, gamma)
// Supports in-place when residual_out == residual. AOT for cols <= 8192; Codegen fallback for > 8192.
void fused_add_rms_norm(Stream& stream, KernelCache& cache,
                        AddrRef x, AddrRef residual, AddrRef gamma,
                        AddrRef residual_out, AddrRef norm_out,
                        uint32_t rows, uint32_t cols,
                        float eps = 1e-6f, float weight_offset = 0.0f);

// BF16 Gated RMSNorm (SiLU or Sigmoid gate, norm_before_gate true/false, BF16 or FP32 gamma).
void rms_norm_gated(Stream& stream, KernelCache& cache,
                    AddrRef x, AddrRef gate, AddrRef gamma, AddrRef out,
                    uint32_t rows, uint32_t cols,
                    float eps = 1e-6f,
                    bool sigmoid_gate = false,
                    bool norm_before_gate = true,
                    bool gamma_f32 = false,
                    uint32_t x_row_stride = 0u,
                    uint32_t gate_row_stride = 0u);

// Fast per-row dynamic FP8_143 quantization (32 KiB VLM 1-pass for cols <= 16384).
void fp8_row_quant(Stream& stream, KernelCache& cache,
                   AddrRef x_bf16, AddrRef out_fp8, AddrRef out_row_scale,
                   uint32_t rows, uint32_t cols,
                   float fp8_max = 240.0f);

// General 3D batched last-2-dim 256B-SIMD transpose (`elem_bytes` in {1, 2, 4, 8, 16}):
//   src : [batch, rows, cols] -> dst : [batch, cols, rows] (must not alias src).
// Uses VLM 64x64 u32 / 32x32 u64 / 16x16 u128 radix-2 butterfly transpose with 256B
// cacheline-disjoint 24-core partitioning (`gcd`-aligned slabs when rows*elem_bytes % 256 != 0).
void transpose_batched(Stream& stream, KernelCache& cache,
                       AddrRef src, AddrRef dst,
                       uint32_t batch, uint32_t rows, uint32_t cols,
                       uint32_t elem_bytes);

// General 3D batched 1-byte last-2-dim transpose (convenience wrapper over `transpose_batched(..., 1)`):
//   src : [batch, rows, cols] UINT8  (FCD-first {cols, rows, batch})
//   dst : [batch, cols, rows] UINT8  (FCD-first {rows, cols, batch}; must not alias src)
void transpose_u8_batched(Stream& stream, KernelCache& cache,
                          AddrRef src, AddrRef dst,
                          uint32_t batch, uint32_t rows, uint32_t cols);

// Pure on-device OCP MXFP4 weight + UE8M0 scale repacking (NK -> canonical KN, zero D2H/H2D):
//   w_nk : [batch, N, K/2] UINT8 (lo=even k, hi=odd k; N and K must be even >= 2)
//   w_kn : [batch, K, N/2] UINT8 (lo=even n, hi=odd n; must not alias w_nk)
//   s_nk : optional [batch, N, K/block_k] UINT8 (pass AddrRef{} to repack weights only)
//   s_kn : optional [batch, K/block_k, N] UINT8 (must not alias s_nk, w_nk, or w_kn)
void repack_mxfp4_nk_to_kn(Stream& stream, KernelCache& cache,
                           AddrRef w_nk, AddrRef w_kn,
                           uint32_t batch, uint32_t N, uint32_t K,
                           AddrRef s_nk = AddrRef{}, AddrRef s_kn = AddrRef{},
                           uint32_t block_k = 32u);

// Pure on-device OCP UE8M0 block-FP8 -> channel-scaled Gaudi2 IEEE-143 FP8 weight packer
// (zero D2H, zero CPU loop, zero H2D; exact power-of-2 channel scale <= 240.0):
//   src_fp8   : [N, K] UINT8 (OCP float8_e4m3fn raw bits, including finite e=15)
//   scale_u8  : [ceil(N/block_n), ceil(K/block_k)] UINT8 (UE8M0 raw exponent bytes)
//   dst_fp8   : [N, K] UINT8 (Gaudi2 IEEE-143 FP8; must not alias src_fp8)
//   channel   : [N] FP32 (output power-of-2 channel scales; 1.0f for all-zero rows)
// Supported block_k: 16, 32, 64, or any positive multiple of 128; block_n >= 1.
void pack_ue8m0_linear_fp8(Stream& stream, KernelCache& cache,
                           AddrRef src_fp8, AddrRef scale_u8,
                           AddrRef dst_fp8, AddrRef channel_f32,
                           uint32_t N, uint32_t K,
                           uint32_t block_n, uint32_t block_k);

// Exact Block-FP8 W8A8 Linear GEMM (block_k == 128, arbitrary block_n >= 1):
//   out = X @ (W_fp8 * W_scale)^T + [bias] + [residual]
// Canonical row-major PyTorch <-> FCD-first GaudiRT layouts:
//   x_bf16   : [M, K] BF16
//   w_fp8    : [N, K] FP8_143 (Gaudi2 IEEE-143 bias 7, max 240.0)
//   w_scale  : [ceil(N/block_n), ceil(K/128)] FP32
//   bias     : [N] bias_dtype (AddrRef{} if unused)
//   residual : [M, N] BF16 (AddrRef{} if unused)
//   out_bf16 : [M, N] BF16
// K must be divisible by 16. Batch 128-wide K slices on the MME and
// reduce their scaled products on the TPC, keeping intermediates in SRAM.
// Returns the peak SRAM reservation in bytes.
size_t block_fp8_linear(Stream& stream, KernelCache& cache, SramArena& sram,
                      AddrRef x_bf16, AddrRef w_fp8, AddrRef w_scale,
                      AddrRef bias, AddrRef residual, AddrRef out_bf16,
                      uint32_t M, uint32_t N, uint32_t K,
                      uint32_t block_n = 128u, uint32_t block_k = 128u,
                      DType bias_dtype = DType::BF16,
                      float fp8_max = 240.0f);

// Channel-scaled FP8_143 [N,K] weights. For native FP8_143 [M,K] X,
// x_scales contains one or M contiguous FP32 values. With no scales,
// quantize BF16 X in SRAM by a power of two per row. Returns SRAM bytes.
size_t fp8_linear(Stream& stream, KernelCache& cache, SramArena& sram,
                  AddrRef x, AddrRef x_scales, uint32_t scale_count,
                  AddrRef w, AddrRef scales, AddrRef bias, AddrRef residual,
                  AddrRef out, uint32_t m, uint32_t n, uint32_t k,
                  DType bias_dtype, float fp8_max);

// General Multi-Stream Residual Mixing Primitives (Hyper-Connections, 1 <= num_streams <= 10):
//   stream_mix_combine : out[t, h] = bf16(sum_m weights[t, m] * x[t, m, h])
//   stream_mix_post    : out[t, i, h] = bf16(post[t, i] * y[t, h] + sum_j comb[t, j, i] * residual[t, j, h])
//                        (supports safe in-place out == residual)
//   stream_mix_sinkhorn: pre/post sigmoid + doubly-stochastic Sinkhorn projection on [T, (2+M)*M] FP32
//   stream_mix_stats   : fused RMS-normalized BF16->FP32 projection + Sinkhorn in 48 MiB SRAM (0 HBM scratch)
void stream_mix_combine(Stream& stream, KernelCache& cache,
                        AddrRef x, AddrRef weights, AddrRef out,
                        uint32_t num_tokens, uint32_t num_streams, uint32_t hidden_dim);

void stream_mix_post(Stream& stream, KernelCache& cache,
                     AddrRef y, AddrRef residual,
                     AddrRef post_weights, AddrRef comb_matrix,
                     AddrRef out,
                     uint32_t num_tokens, uint32_t num_streams, uint32_t hidden_dim);

void stream_mix_sinkhorn(Stream& stream, KernelCache& cache,
                         AddrRef mixes, AddrRef scale, AddrRef base,
                         AddrRef out_pre, AddrRef out_post, AddrRef out_comb,
                         uint32_t num_tokens, uint32_t num_streams,
                         uint32_t sinkhorn_iters = 20u,
                         float eps = 1e-6f);

// Returns the peak SRAM reservation in bytes.
size_t stream_mix_stats(Stream& stream, KernelCache& cache, SramArena& sram,
                      AddrRef x_bf16, AddrRef proj_weight_f32,
                      AddrRef scale_f32, AddrRef base_f32,
                      AddrRef out_pre, AddrRef out_post, AddrRef out_comb,
                      uint32_t num_tokens, uint32_t num_streams, uint32_t hidden_dim,
                      uint32_t sinkhorn_iters = 20u,
                      float rms_eps = 1e-20f, float eps = 1e-6f);

// General Normalized-Dot Gated Multi-Stream Residual Update (0 SFU LUTs):
//   x        : [T, M, D] BF16
//   kv       : [T, M + 1, D] BF16  (kv[:, 0..M-1, :] = keys, kv[:, M, :] = shared value)
//   q_weight : [M, D] BF16
//   k_weight : [M, D] BF16
//   mask_ids : optional [T] INT32/INT64 (AddrRef{} if unused); tokens with id == skip_id keep x unchanged
//   out      : [T, M, D] BF16 (safe for in-place out == x)
void gated_norm_residual(Stream& stream, KernelCache& cache,
                         AddrRef x, AddrRef kv,
                         AddrRef q_weight, AddrRef k_weight,
                         AddrRef mask_ids, AddrRef out,
                         uint32_t num_tokens, uint32_t num_streams, uint32_t dim,
                         float eps = 1e-20f, float clamp_value = 1e-6f,
                         int64_t skip_id = -1, bool mask_ids_are_i64 = false);

// Fused Q+K Rotary Position Embedding (supports true in-place when q_out == q / k_out == k).
//   query/query_out : [num_tokens, num_q_heads * head_dim] BF16
//   key/key_out     : [num_tokens, num_kv_heads * head_dim] BF16
//   positions       : [num_tokens] INT32
//   cos_sin_cache   : [max_pos, rotary_dim] BF16 ([cos[0..half-1], sin[0..half-1]])
void rotary_pos(Stream& stream, KernelCache& cache,
                AddrRef query, AddrRef key,
                AddrRef positions, AddrRef cos_sin_cache,
                AddrRef query_out, AddrRef key_out,
                uint32_t num_tokens,
                uint32_t num_q_heads, uint32_t num_kv_heads,
                uint32_t head_dim, uint32_t rotary_dim,
                uint32_t max_pos,
                bool is_neox = true,
                uint32_t q_tok_stride = 0u,
                uint32_t k_tok_stride = 0u);

// Complex tail-slice RoPE (forward + inverse) on the last `rope_dim` elements of BF16 [T, H, D]:
//   x             : [T, H, D] BF16
//   freqs_cos_sin : [max_pos, rope_dim] FP32 (interleaved [cos_0, sin_0, cos_1, sin_1, ...])
//   positions     : [T] INT32 or INT64
//   out           : [T, H, D] BF16 (true in-place when out == x only touches the tail slice!)
void rotary_pos_tail(Stream& stream, KernelCache& cache,
                     AddrRef x, AddrRef freqs_cos_sin, AddrRef positions, AddrRef out,
                     uint32_t num_tokens, uint32_t num_heads, uint32_t head_dim,
                     uint32_t rope_dim, uint32_t max_pos,
                     bool inverse = false, bool positions_are_i64 = false);

// Storage-orthogonal KV cache format (compute inside 48 MiB SRAM always executes in BF16):
//   BF16    : [..., D]   BF16 (2 B/elem; scale AddrRef unused)
//   FP8_143 : [..., D]   FP8_143 (1 B/elem) + [..., D/32] UINT8 OCP UE8M0 scale
//   MXFP4   : [..., D/2] UINT8 packed E2M1 (lo=even, hi=odd) + [..., D/32] UINT8 OCP UE8M0 scale
// Quantized formats require head_dim % 32 == 0 and non-null scale buffers.
enum class KvFormat : uint8_t {
  BF16 = 0,
  FP8_143 = 1,
  MXFP4 = 2,
};

inline DType kv_format_data_dtype(KvFormat fmt) {
  switch (fmt) {
    case KvFormat::BF16:    return DType::BF16;
    case KvFormat::FP8_143: return DType::FP8_143;
    case KvFormat::MXFP4:   return DType::UINT8;
  }
  throw std::invalid_argument("Unknown KvFormat");
}

inline uint32_t kv_format_data_dim0(KvFormat fmt, uint32_t head_dim) {
  switch (fmt) {
    case KvFormat::BF16:    return head_dim;
    case KvFormat::FP8_143: return head_dim;
    case KvFormat::MXFP4:   return head_dim / 2u;
  }
  throw std::invalid_argument("Unknown KvFormat");
}

inline uint64_t kv_format_data_row_bytes(KvFormat fmt, uint32_t head_dim) {
  switch (fmt) {
    case KvFormat::BF16:    return static_cast<uint64_t>(head_dim) * 2ull;
    case KvFormat::FP8_143: return static_cast<uint64_t>(head_dim);
    case KvFormat::MXFP4:   return static_cast<uint64_t>(head_dim) / 2ull;
  }
  throw std::invalid_argument("Unknown KvFormat");
}

inline uint64_t kv_format_scale_row_bytes(KvFormat fmt, uint32_t head_dim) {
  return (fmt == KvFormat::BF16) ? 0ull : static_cast<uint64_t>(head_dim) / 32ull;
}

inline const char* kv_format_kernel_suffix(KvFormat fmt) {
  switch (fmt) {
    case KvFormat::BF16:    return "bf16";
    case KvFormat::FP8_143: return "fp8";
    case KvFormat::MXFP4:   return "mxfp4";
  }
  throw std::invalid_argument("Unknown KvFormat");
}

// General Single/Dual-Source Sparse Indexed KV MQA Attention in 48 MiB SRAM (0 HBM scratch, 0 LUTs):
//   q         : [T, H_q, D] BF16 (D % 32 == 0)
//   k_cache_a : [num_slots_a, D_stored] (`kv_format`; shared K=V pool A; may be empty when k_a == 0)
//   indices_a : [T, k_a] INT32 (slot indices into k_cache_a; <0 or >=num_slots_a masked)
//   lengths_a : optional [T] INT32 (AddrRef{} disables; positions >= lengths_a[t] masked)
//   k_cache_b : optional [num_slots_b, D_stored] (AddrRef{} when k_b == 0)
//   indices_b : optional [T, k_b] INT32 (AddrRef{} when k_b == 0)
//   lengths_b : optional [T] INT32 (AddrRef{} disables)
//   attn_sink : optional [H_q] FP32 (AddrRef{} disables; adds exp(attn_sink[h] - m) to denominator)
//   out       : [T, H_q, D] BF16
//   out_lse   : optional [T, H_q] FP32 (AddrRef{} disables; log-sum-exp for online softmax merge)
//   kv_format : storage format of k_cache_a / k_cache_b (default BF16; compute runs in BF16 SRAM)
//   k_scale_a : required [num_slots_a, D/32] UINT8 OCP UE8M0 when kv_format != BF16 && k_a > 0
//   k_scale_b : required [num_slots_b, D/32] UINT8 OCP UE8M0 when kv_format != BF16 && k_b > 0
// Returns the peak SRAM reservation in bytes.
size_t sparse_kv_attention_sram(Stream& stream, KernelCache& cache, SramArena& sram,
                              AddrRef q,
                              AddrRef k_cache_a, AddrRef indices_a, AddrRef lengths_a,
                              AddrRef k_cache_b, AddrRef indices_b, AddrRef lengths_b,
                              AddrRef attn_sink, AddrRef out,
                              uint32_t num_tokens, uint32_t num_q_heads, uint32_t head_dim,
                              uint32_t num_slots_a, uint32_t k_a,
                              uint32_t num_slots_b, uint32_t k_b,
                              float scale,
                              AddrRef out_lse = AddrRef{},
                              KvFormat kv_format = KvFormat::BF16,
                              AddrRef k_scale_a = AddrRef{},
                              AddrRef k_scale_b = AddrRef{});

// Generic Q-Block Tiled Banded Sliding-Window MQA Attention in 48 MiB SRAM (0 HBM scratch, 0 LUTs):
// Processes contiguous Q-blocks of each sequence with shared window KV gather (up to 64x less HBM
// traffic) and full-height 2D MME GEMMs (M = Q_blk * H_q).
//   q             : [T, H_q, D] BF16 (D % 32 == 0)
//   k_cache       : [num_slots, D_stored] (`kv_format`; shared K=V pool)
//   kv_slots      : optional [total_kv] INT32 (AddrRef{} => identity slots 0..total_kv-1)
//   cu_seqlens_q  : host cumulative query offsets [batch_size + 1], ending at T
//   cu_seqlens_kv : host cumulative KV offsets [batch_size + 1] (kv_len_b >= q_len_b)
//   window_size   : causal sliding window width W >= 1 (0 => full causal within each sequence)
//   attn_sink     : optional [H_q] FP32
//   out           : [T, H_q, D] BF16
//   out_lse       : optional [T, H_q] FP32 (for exact online-softmax merge with another branch)
//   kv_format     : storage format of k_cache (default BF16; compute runs in BF16 SRAM)
//   k_scale       : required [num_slots, D/32] UINT8 OCP UE8M0 when kv_format != BF16
// Returns the peak SRAM reservation in bytes.
size_t sliding_window_attention_sram(Stream& stream, KernelCache& cache, SramArena& sram,
                                     AddrRef q, AddrRef k_cache, AddrRef kv_slots,
                                     const uint32_t* cu_seqlens_q, const uint32_t* cu_seqlens_kv,
                                     uint32_t batch_size,
                                     AddrRef attn_sink, AddrRef out, AddrRef out_lse,
                                     uint32_t num_tokens, uint32_t num_q_heads, uint32_t head_dim,
                                     uint32_t num_slots, uint32_t total_kv,
                                     uint32_t window_size, float scale,
                                     KvFormat kv_format = KvFormat::BF16,
                                     AddrRef k_scale = AddrRef{});

// Generic Online-Softmax Attention Output Merge (BF16, supports in-place out == out_a or out_b):
//   out[r, d] = bf16(sigmoid(lse_a[r] - lse_b[r]) * out_a[r, d] + sigmoid(lse_b[r] - lse_a[r]) * out_b[r, d])
void merge_attention_outputs(Stream& stream, KernelCache& cache,
                             AddrRef out_a, AddrRef lse_a,
                             AddrRef out_b, AddrRef lse_b,
                             AddrRef out,
                             uint32_t rows, uint32_t head_dim);

// Fused Weighted-ReLU Head Reduction (0 SFU LUTs, single HBM pass):
//   scores  : [rows, num_heads, width] BF16 (1 <= num_heads <= 128)
//   weights : [rows, num_heads] BF16 or FP32 (`weights_dtype`)
//   out     : [rows, width] FP32 = sum_h max(scores[r, h, c], 0) * weights[r, h]
void weighted_relu_reduce(Stream& stream, KernelCache& cache,
                          AddrRef scores, AddrRef weights, AddrRef out,
                          uint32_t rows, uint32_t num_heads, uint32_t width,
                          DType weights_dtype = DType::BF16);

// 24-core 0-LUT 2D Indirect Strided Table Gather:
//   table    : [num_table_rows, table_cols] INT32
//   row_ids  : [batch] INT32
//   col_ids  : [batch, out_cols] INT32 (< 0 -> -1)
//   row_lens : optional [batch] INT32 (if non-null, col_ids[b, j] >= row_lens[b] -> -1)
//   out      : [batch, out_cols] INT32, where valid entries compute
//              v = table[row_ids[b], col * col_stride], out = (v < 0) ? -1 : (v >> val_shift).
void gather_strided_2d(Stream& stream, KernelCache& cache,
                       AddrRef table, AddrRef row_ids, AddrRef col_ids,
                       AddrRef row_lens, AddrRef out,
                       uint32_t batch, uint32_t out_cols,
                       uint32_t num_table_rows, uint32_t table_cols,
                       uint32_t col_stride = 1u, uint32_t val_shift = 0u);

// 24-core 0-LUT 2D Paged Block-to-Element Expansion & Table Gather:
//   table         : [num_table_rows, table_cols] INT32 (num_table_rows == 1 when row_ids is null)
//   row_ids       : optional [batch] INT32
//   blocks        : [batch, k_blocks] INT32 (< 0 for invalid)
//   row_lens      : [batch] INT32
//   out_slots     : [batch, k_blocks * block_size] INT32 (-1 for invalid)
//   out_cols      : [batch, k_blocks * block_size] INT32 (invalid_col_val for invalid)
//   out_cand_lens : optional [batch] INT32 = min(ceil(min(row_lens[b], max_cols) / block_size), k_blocks) * block_size
void paged_block_expand_2d(Stream& stream, KernelCache& cache,
                           AddrRef table, AddrRef row_ids, AddrRef blocks, AddrRef row_lens,
                           AddrRef out_slots, AddrRef out_cols, AddrRef out_cand_lens,
                           uint32_t batch, uint32_t k_blocks, uint32_t block_size,
                           uint32_t max_cols, uint32_t num_table_rows, uint32_t table_cols,
                           uint32_t col_stride = 1u, uint32_t val_shift = 0u,
                           uint32_t page_size = 0u, int32_t invalid_col_val = -1);

// 24-core 0-LUT 2D Indexed Gather + In-VLM Ascending-Key Bitonic Sort (1 <= k <= 2048):
//   keys     : [batch, in_width] INT32 (>= invalid_key treated as invalid)
//   vals     : [batch, in_width] INT32
//   picks    : optional [batch, k] INT32 (< 0 or >= in_width treated as invalid; null => identity 0..k-1)
//   out_vals : [batch, k] INT32 (sorted ascending by key, invalid -1 at tail)
//   out_keys : optional [batch, k] INT32 (INT_MAX at tail)
size_t gather_sort_pairs_i32(Stream& stream, KernelCache& cache, SramArena* sram,
                             AddrRef keys, AddrRef vals, AddrRef picks,
                             AddrRef out_vals, AddrRef out_keys,
                             uint32_t batch, uint32_t in_width, uint32_t k,
                             int32_t invalid_key = 0x7fffffff);

// Unified SRAM MME-Tiled Paged Multi-Head Score, Block-Max Reduction, and
// Online Streaming Top-K with Hardware QMAN Predication (zero [batch, max_cols]
// score materialization in HBM or SRAM):
//   q             : [batch, num_heads, head_dim] BF16 (head_dim multiple of 16, <= 256)
//   weights       : [batch, num_heads] BF16 or FP32 (`weights_dtype`)
//   k_pool        : [num_pool_rows, head_dim] BF16
//   slot_table    : Indirect (`req_rows` non-null): [num_table_rows, table_cols] INT32
//                     slot(b, c) = slot_table[req_rows[b], c * slot_stride] >> slot_shift
//                   Direct (`req_rows` null):       [batch, max_cols] INT32
//                     slot(b, c) = slot_table[b, c]
//   row_lens      : optional [batch] INT32 (runtime device lengths in [0, max_cols]; null => max_cols)
//   out_topk_vals : optional [batch, k] FP32 (pass AddrRef{} when scores are not needed, enabling
//                     hardware-predicated zero-score short-circuit when block_size == 0 && row_len[b] <= k)
//   out_topk_idx  : [batch, k] INT32 (logical col c in [0, row_len[b]), ascending order,
//                     exact smallest-index tie-breaking, -1 past valid count; 1 <= k <= 1024)
//   out_block_max : optional [batch, ceil(max_cols / block_size)] FP32 when block_size > 0
//                     (power-of-2 block_size in {1,2,4,8,16,32,64}; strictly O(valid_blocks)
//                     written, caller must inspect only [0, ceil(row_len[b] / block_size)))
// Returns peak temporary SRAM bytes used.
size_t paged_weighted_score_topk(Stream& stream, KernelCache& cache, SramArena& sram,
                                 AddrRef q, AddrRef weights, AddrRef k_pool,
                                 AddrRef slot_table, AddrRef req_rows, AddrRef row_lens,
                                 AddrRef out_topk_vals, AddrRef out_topk_idx,
                                 AddrRef out_block_max,
                                 uint32_t batch, uint32_t num_heads, uint32_t head_dim,
                                 uint32_t num_pool_rows, uint32_t max_cols, uint32_t k,
                                 DType weights_dtype = DType::BF16,
                                 uint32_t num_table_rows = 0u, uint32_t table_cols = 0u,
                                 uint32_t slot_stride = 1u, uint32_t slot_shift = 0u,
                                 uint32_t block_size = 0u,
                                 KvFormat kv_format = KvFormat::BF16,
                                 AddrRef k_scale_pool = AddrRef{});

// Storage-orthogonal 2D row KV scatter store (BF16 / FP8_143+UE8M0 / MXFP4+UE8M0):
//   src       : [num_tokens, head_dim] BF16
//   slots     : [num_tokens] INT32 (negative or >= max_slots skipped cleanly)
//   dst_data  : [max_slots, D_stored] (`kv_format`, ReadWrite)
//   dst_scale : required [max_slots, head_dim / 32] UINT8 OCP UE8M0 when kv_format != BF16
void kv_store_rows(Stream& stream, KernelCache& cache,
                   AddrRef src, AddrRef slots,
                   AddrRef dst_data, AddrRef dst_scale,
                   uint32_t num_tokens, uint32_t head_dim, uint32_t max_slots,
                   KvFormat kv_format = KvFormat::BF16);

// Symmetric storage-orthogonal 2D row KV gather + dequant to BF16:
//   src_data  : [max_slots, D_stored] (`kv_format`, ReadOnly)
//   src_scale : required [max_slots, head_dim / 32] UINT8 OCP UE8M0 when kv_format != BF16
//   slots     : [num_tokens] INT32 (negative or >= max_slots zero-filled cleanly)
//   dst       : [num_tokens, head_dim] BF16
void kv_gather_rows(Stream& stream, KernelCache& cache,
                    AddrRef src_data, AddrRef src_scale,
                    AddrRef slots, AddrRef dst,
                    uint32_t num_tokens, uint32_t head_dim, uint32_t max_slots,
                    KvFormat kv_format = KvFormat::BF16);

// True in-place KV-cache scatter store (zero Synapse old_pool dummy tensor).
//   key, value : [num_tokens, num_kv_heads, head_dim] BF16
//   slots      : [num_tokens] INT32 (negative slots skipped cleanly):
//                  - NHD: slot = page * page_size + off (< max_slots)
//                  - HND (logical_slots == false, pre-scaled row_base):
//                      row_base = page * num_kv_heads * page_size + off
//                  - HND (logical_slots == true, layout-agnostic token slot):
//                      slot = page * page_size + off (< max_slots); kernel maps
//                      row = (slot / page_size) * num_kv_heads * page_size
//                            + h * page_size + (slot % page_size)
//                  (HND requires page_size > 0 && max_slots % page_size == 0)
//   k_cache, v_cache : NHD [max_slots, num_kv_heads, D_stored] or
//                      HND [num_pages, num_kv_heads, page_size, D_stored] (`kv_format`, ReadWrite)
//   k_scale_cache, v_scale_cache : required matching [..., head_dim / 32] UINT8 OCP UE8M0 when
//                      kv_format != KvFormat::BF16
void kv_store_inplace(Stream& stream, KernelCache& cache,
                      AddrRef key, AddrRef value, AddrRef slots,
                      AddrRef k_cache, AddrRef v_cache,
                      uint32_t num_tokens, uint32_t num_kv_heads,
                      uint32_t head_dim, uint32_t max_slots,
                      KvLayout kv_layout = KvLayout::NHD,
                      uint32_t page_size = 0,
                      bool logical_slots = false,
                      uint32_t k_tok_stride = 0u,
                      uint32_t v_tok_stride = 0u,
                      KvFormat kv_format = KvFormat::BF16,
                      AddrRef k_scale_cache = AddrRef{},
                      AddrRef v_scale_cache = AddrRef{});

// 3D Head-major KV gather: pool[capacity, head_dim] + indices[batch, kv_len] -> out[batch, kv_len, head_dim].
// `kv_len` must be a multiple of 64; `head_dim` in {64, 128, 256}.
void kv_gather_3d(Stream& stream, KernelCache& cache,
                  AddrRef pool, AddrRef indices, AddrRef out,
                  uint32_t head_dim, uint32_t capacity,
                  uint32_t kv_len, uint32_t batch);

// Two-stage exact Argmax (PyTorch first-tie and first-NaN semantics).
// `workspace` must hold at least `argmax_workspace_bytes(rows, cols)` bytes.
void argmax(Stream& stream, KernelCache& cache,
            AddrRef logits, AddrRef workspace, AddrRef out_indices,
            uint32_t rows, uint32_t cols,
            DType dtype = DType::BF16);

// Use only scoped SRAM for partials. Set wide for nonnegative INT64 results.
// Returns the SRAM reservation, including alignment.
size_t argmax_sram(Stream& stream, KernelCache& cache, SramArena& sram,
                   AddrRef logits, AddrRef out_indices, uint32_t rows, uint32_t cols,
                   DType dtype, bool wide);

// Packed INT32 vocabulary bitmask (bit=1 allowed, bit=0 -> -inf). Supports in-place.
void apply_vocab_bitmask(Stream& stream, KernelCache& cache,
                         AddrRef logits_in, AddrRef bitmask, AddrRef logits_out,
                         uint32_t rows, uint32_t vocab_size,
                         uint32_t mask_words, uint32_t active_cols,
                         bool mask_tail = true,
                         DType dtype = DType::FP32);

// Pure-VPU fused Top-K + Top-P + Min-P + Temperature + deterministic Philox-4x32-10 sampler.
//   logits           : [rows, vocab_size] (BF16 or FP32)
//   temperatures     : [rows] FP32
//   top_ps           : [rows] FP32
//   top_ks           : [rows] INT32
//   min_ps           : [rows] FP32
//   seeds            : [rows, 2] INT32 (seed0, seed1)
//   out_ids          : [rows] INT32
//   out_chosen_logit : optional [rows] FP32 (must be paired with out_logsumexp)
//   out_logsumexp    : optional [rows] FP32 (logsumexp of temperature-scaled or unscaled logits)
void sample_vocab(Stream& stream, KernelCache& cache,
                  AddrRef logits, AddrRef temperatures, AddrRef top_ps,
                  AddrRef top_ks, AddrRef min_ps, AddrRef seeds,
                  AddrRef out_ids,
                  uint32_t rows, uint32_t vocab_size,
                  DType dtype = DType::BF16,
                  bool nan_to_neg_inf = true,
                  AddrRef out_chosen_logit = AddrRef{},
                  AddrRef out_logsumexp = AddrRef{},
                  bool logprob_unscaled = false);

// Pure-VPU 0-LUT Top-K probability renormalization (zero sort, zero host sync):
//   probs_in  : [rows, vocab_size] (FP32 or BF16)
//   top_ks    : [rows] INT32
//   probs_out : [rows, vocab_size] (same dtype as probs_in; supports in-place)
void top_k_renorm_prob(Stream& stream, KernelCache& cache,
                       AddrRef probs_in, AddrRef top_ks, AddrRef probs_out,
                       uint32_t rows, uint32_t vocab_size,
                       DType dtype = DType::FP32);

// Pure-VPU 0-LUT Top-P (nucleus) probability renormalization (zero sort, zero host sync):
//   probs_in  : [rows, vocab_size] (FP32 or BF16)
//   top_ps    : [rows] FP32
//   probs_out : [rows, vocab_size] (same dtype as probs_in; supports in-place)
void top_p_renorm_prob(Stream& stream, KernelCache& cache,
                       AddrRef probs_in, AddrRef top_ps, AddrRef probs_out,
                       uint32_t rows, uint32_t vocab_size,
                       DType dtype = DType::FP32);

// Device-side verification tree builder (zero host sync, k in [1, 256]):
//   top_scores_index    : [bs, max(1, k - 1)] INT32
//   parent_list         : optional [bs, parent_len] INT32 (pass AddrRef{} / parent_len=0 if unused)
//   seq_lens            : [bs] INT32
//   out_positions       : [bs, k] INT32
//   out_retrieve_index  : [bs, k] INT32
//   out_retrieve_next   : [bs, k] INT32
//   out_retrieve_sib    : [bs, k] INT32
//   out_tree_mask       : optional [bs, k * k] UINT8 (pass AddrRef{} to omit)
void build_verify_tree(Stream& stream, KernelCache& cache,
                       AddrRef top_scores_index, AddrRef parent_list,
                       AddrRef seq_lens,
                       AddrRef out_positions, AddrRef out_retrieve_index,
                       AddrRef out_retrieve_next, AddrRef out_retrieve_sib,
                       AddrRef out_tree_mask,
                       uint32_t batch_size, uint32_t topk, uint32_t spec_steps,
                       uint32_t num_verify_tokens, uint32_t parent_len = 0u);

// Device-side general tree/chain greedy verification (zero host sync):
//   candidates          : [bs, k] INT32
//   retrieve_index      : [bs, k] INT32
//   retrieve_next_token : [bs, k] INT32
//   retrieve_next_sib   : [bs, k] INT32
//   target_predict      : [bs, k] INT32
//   out_predicts        : [bs * k] INT32
//   out_accept_index    : [bs, max_accept] INT32
//   out_accept_num      : [bs] INT32
void verify_tree_greedy(Stream& stream, KernelCache& cache,
                        AddrRef candidates, AddrRef retrieve_index,
                        AddrRef retrieve_next_token, AddrRef retrieve_next_sib,
                        AddrRef target_predict,
                        AddrRef out_predicts, AddrRef out_accept_index,
                        AddrRef out_accept_num,
                        uint32_t batch_size, uint32_t num_verify_tokens,
                        uint32_t max_accept);

// Device-side stochastic tree verification (target-only & rejection sampling, zero host sync):
//   candidates          : [bs, k] INT32
//   retrieve_index      : [bs, k] INT32
//   retrieve_next_token : [bs, k] INT32
//   retrieve_next_sib   : [bs, k] INT32
//   uniform_samples     : [bs, k] FP32
//   final_uniform       : [bs] FP32
//   target_probs        : [bs, k, vocab_size] FP32
//   uniform_samples     : [bs, uniform_cols] FP32
//                         (uniform_cols >= k for target-only; >= min(max_accept, k)-1 for rejection)
//   draft_probs         : [bs, draft_cols, vocab_size] FP32 (required iff use_rejection == true)
//   out_predicts        : [bs * k] INT32
//   out_accept_index    : [bs, max_accept] INT32
//   out_accept_num      : [bs] INT32
void verify_tree_sample(Stream& stream, KernelCache& cache,
                        AddrRef candidates, AddrRef retrieve_index,
                        AddrRef retrieve_next_token, AddrRef retrieve_next_sib,
                        AddrRef uniform_samples, AddrRef final_uniform,
                        AddrRef target_probs, AddrRef draft_probs,
                        AddrRef out_predicts, AddrRef out_accept_index,
                        AddrRef out_accept_num,
                        uint32_t batch_size, uint32_t num_verify_tokens,
                        uint32_t max_accept, uint32_t vocab_size,
                        uint32_t uniform_cols, uint32_t draft_cols,
                        float threshold_single, float threshold_acc,
                        bool use_rejection);

// =============================================================================
// 48 MiB On-Chip SRAM FlashAttention & Paged Attention
// =============================================================================
// All intermediates (Q/K/V tiles, FP32 scores, BF16 probs, FP32 PV, running max/sum/acc)
// stay strictly inside 48 MiB on-chip SRAM with ZERO HBM spills; SramArena mark is
// cleanly restored on return. Uses hardware MME 3D BMM stride_b=0 GQA broadcast.
void flash_attention_sram(Stream& stream, KernelCache& cache, SramArena& sram,
                          const AttentionPlan& plan,
                          AddrRef q, AddrRef k, AddrRef v, AddrRef out);

// Paged Attention: gathers paged NHD KV cache
// `[max_slots, num_kv_heads, head_dim]` straight into 48 MiB SRAM via `kv_gather_3d_bf16`
// using pre-planned `gather_indices` (`[num_kv_tiles, num_kv_heads, tile_k]` INT32).
void paged_attention_sram(Stream& stream, KernelCache& cache, SramArena& sram,
                          const AttentionPlan& plan,
                          AddrRef q,
                          AddrRef k_cache, AddrRef v_cache,
                          AddrRef gather_indices, uint32_t max_slots,
                          AddrRef out);

// Heterogeneous Ragged-Batch Paged Attention:
// executes all variable-length requests in `plan` over packed NHD `q_packed` / `out_packed`
// (`[total_q_tokens, num_q_heads, head_dim]`) sharing a common paged KV pool (`k_cache`, `v_cache`).
void batch_paged_attention_sram(Stream& stream, KernelCache& cache, SramArena& sram,
                                const BatchAttentionPlan& plan,
                                AddrRef q_packed,
                                AddrRef k_cache, AddrRef v_cache,
                                AddrRef flat_gather_indices, uint32_t max_slots,
                                AddrRef out_packed);

// Device-Dynamic Bucketed Paged Attention (parameterized device-graph compatible):
// reads `block_tables` (`[batch_size, max_blocks_per_seq]` INT32) and `seq_lens` (`[batch_size]`
// INT32) directly on device inside 48 MiB SRAM Attention. Graph topology depends ONLY on
// `(batch_size, bucket_plan.cfg.q_len, bucket_plan.cfg.kv_len)` — zero host index expansion
// and zero graph re-capture as `seq_lens` grow or physical page IDs change within the bucket.
// `bucket_plan.cfg.dynamic_kv_len` MUST be true. When `derive_q_start == true` (default),
// each request's causal/window query start position is derived dynamically as `max(0, seq_len - q_len)`.
void paged_attention_dynamic_sram(Stream& stream, KernelCache& cache, SramArena& sram,
                                  const AttentionPlan& bucket_plan,
                                  uint32_t batch_size,
                                  AddrRef q_packed,
                                  AddrRef k_cache, AddrRef v_cache,
                                  AddrRef block_tables, uint32_t max_blocks_per_seq,
                                  AddrRef seq_lens,
                                  uint32_t page_size, uint32_t max_num_pages,
                                  AddrRef out_packed,
                                  bool derive_q_start = true,
                                  KvFormat kv_format = KvFormat::BF16,
                                  AddrRef k_scale_cache = AddrRef{},
                                  AddrRef v_scale_cache = AddrRef{});

// Compiled standalone SRAM Attention executable spanning 1..N GraphExec segments.
// Automatically partitions work units across segments to satisfy Gaudi2 per-GraphExec
// Virtual SOB limits (kMaxGraphTpcOps=1023 and kMaxGraphMmeOps=8191 simultaneously),
// reusing the same 48 MiB SRAM workspace sequentially on a single Compute Stream.
//
// Logical Q/K/V/Out bindings are unified across segments while each GraphExec owns
// its own physical PatchSlots. Segments require zero caller-side sync between them;
// when a single launch exceeds Stream's 32 in-flight completion targets (e.g. 64K /
// 38 segments), Stream::launch() automatically applies host backpressure. Because
// Stream::launch() forbids nested launches during Stream Capture, CompiledAttention
// serves standalone (especially >=16K) Attention; whole-layer capture continues to
// call flash_attention_sram() / paged_attention_sram() directly.
class CompiledAttention {
 public:
  CompiledAttention() = default;
  CompiledAttention(CompiledAttention&&) noexcept = default;
  CompiledAttention& operator=(CompiledAttention&&) noexcept = default;
  CompiledAttention(const CompiledAttention&) = delete;
  CompiledAttention& operator=(const CompiledAttention&) = delete;

  static CompiledAttention compile_flash(Stream& stream, KernelCache& cache,
                                         SramArena& sram, const AttentionPlan& plan);
  static CompiledAttention compile_paged(Stream& stream, KernelCache& cache,
                                         SramArena& sram, const AttentionPlan& plan,
                                         uint32_t max_slots);
  static CompiledAttention compile_batch_paged(Stream& stream, KernelCache& cache,
                                               SramArena& sram, const BatchAttentionPlan& plan,
                                               uint32_t max_slots);

  void launch(Stream& stream, uint64_t q, uint64_t k, uint64_t v, uint64_t out);
  void launch_paged(Stream& stream, uint64_t q, uint64_t k_cache, uint64_t v_cache,
                    uint64_t gather_indices, uint64_t out);

  explicit operator bool() const { return !segments_.empty(); }
  size_t num_segments() const { return segments_.size(); }
  bool is_paged() const { return is_paged_; }
  size_t total_mme_ops() const;
  size_t total_tpc_ops() const;
  size_t total_virtual_sob_waits() const;
  size_t total_immutable_blob_bytes() const;
  size_t total_patched_blob_bytes() const;

 private:
  struct Segment {
    GraphExec exec;
    PatchSlot p_q{};
    PatchSlot p_k{};
    PatchSlot p_v{};
    PatchSlot p_gather{};
    PatchSlot p_out{};
  };
  std::vector<Segment> segments_;
  bool is_paged_ = false;
};

// 48 MiB On-Chip SRAM FP8 SwiGLU MLP Block (zero HBM intermediate scratch):
//   x_fp8, x_sc     = rms_norm_fp8_quant(x, gamma, eps, weight_offset, fp8_max)
//   gu_f32          = x_fp8 @ w_gate_up_fp8^T               (2xMME FP8_143 -> FP32)
//   act_bf16        = dequant_swiglu(gu_f32, x_sc, w_gate_up_scale)
//   act_fp8, act_sc = fp8_row_quant(act_bf16, fp8_max)
//   down_f32        = act_fp8 @ w_down_fp8^T                (2xMME FP8_143 -> FP32)
//   out             = down_f32 * act_sc * w_down_scale + [residual]
// Uses 1-slot SRAM for small rows (<= 256) and 2-slot software-pipelined MME || TPC
// Ping-Pong in SRAM for rows > 256; SramArena mark is cleanly restored on return.
// Pass AddrRef{} for unused `residual`. Works identically in Eager, Capture & PatchSlot.
// Returns the peak SRAM reservation in bytes.
size_t fp8_mlp_sram(Stream& stream, KernelCache& cache, SramArena& sram,
                  AddrRef x, AddrRef gamma,
                  AddrRef w_gate_up_fp8, AddrRef w_gate_up_scale,
                  AddrRef w_down_fp8, AddrRef w_down_scale,
                  AddrRef residual, AddrRef out,
                  uint32_t rows, uint32_t hidden_dim, uint32_t inter_dim,
                  float eps = 1e-6f, float weight_offset = 0.0f,
                  float fp8_max = 240.0f);

// =============================================================================
// Stage 2.5b: Mixture-of-Experts (MoE) Router + SRAM-First VPU Streaming Block
// =============================================================================
// Pure-VPU 0-LUT MoE Router Top-K (Softmax / Sigmoid / SqrtSoftplus + optional bias).
//   logits          : [rows, num_experts] (FP32 or BF16)
//   correction_bias : [num_experts] FP32 (pass AddrRef{} if unused)
//   out_weights     : [rows, top_k] FP32
//   out_ids         : [rows, top_k] INT32
//   valid_rows      : optional device scalar ({1} INT32 or INT64) masking rows >= *valid_rows
//                     to out_ids=-1 and out_weights=0.0f (pass AddrRef{} if unused)
void moe_router_topk(Stream& stream, KernelCache& cache,
                     AddrRef logits, AddrRef correction_bias,
                     AddrRef out_weights, AddrRef out_ids,
                     uint32_t rows, uint32_t num_experts, uint32_t top_k,
                     MoeScoringMode scoring_mode = MoeScoringMode::Softmax,
                     bool renormalize = true,
                     float routed_scale = 1.0f,
                     DType logits_dtype = DType::FP32,
                     AddrRef valid_rows = AddrRef{},
                     bool valid_rows_is_i64 = false);

// Routed Experts (group_pairs -> stream_up_act -> stream_down_acc -> group_acc):
// Uses 48 MiB on-chip SRAM automatically when `plan.workspace_bytes` fits in remaining
// SRAM (restoring SramArena mark on return), otherwise requires explicit `hbm_workspace`
// (>= plan.workspace_bytes) with zero silent hidden HBM allocations.
// Canonical weight layouts (FCD-first):
//   BF16 / BlockFP8_128:
//     w13       : {2*I, H, E_local} (BF16 or FP8_143)
//     w13_scale : {ceil(2*I/128), ceil(H/128), E_local} FP32 (BlockFP8_128 only; AddrRef{} for BF16)
//     w2        : {H, I, E_local} (BF16 or FP8_143)
//     w2_scale  : {ceil(H/128), ceil(I/128), E_local} FP32 (BlockFP8_128 only; AddrRef{} for BF16)
//   OCP MXFP4 (E2M1 nibbles paired along N: low nibble -> col 2*c, high nibble -> col 2*c+1;
//              group-32 E8M0 uint8 scales along K; requires H % 32 == 0 && I % 32 == 0):
//     w13       : {I,   H,    E_local} UINT8  (i.e. {N13/2, H, E_local} with N13 = 2*I)
//     w13_scale : {2*I, H/32, E_local} UINT8  (OCP E8M0: 0->2^-127, 1..254->2^(u-127), 255->NaN)
//     w2        : {H/2, I,    E_local} UINT8
//     w2_scale  : {H,   I/32, E_local} UINT8  (OCP E8M0)
//     Execution & numerical contract: zero-BF16 W4A8_E4M3 throughout (dynamic FP8_143 activations,
//     FP8_143 MME engine on HybridMme, 256-lane v_f8_mac_acc32_b on VpuStreaming/overflow, FP32
//     accumulation). DAZ-immune & overflow-immune E8M0 split scaling preserves the ENTIRE OCP E8M0
//     domain [0..254] (including u == 0 -> 2^-127 across all 16 E2M1 codes) + u == 255 NaN
//     consistently across VpuStreaming (T=1/2/4+) and HybridMme.
void moe_routed_experts(Stream& stream, KernelCache& cache, SramArena& sram,
                        const MoePlan& plan,
                        AddrRef x_bf16,
                        AddrRef topk_ids, AddrRef topk_weights,
                        AddrRef w13, AddrRef w13_scale,
                        AddrRef w2, AddrRef w2_scale,
                        AddrRef out,
                        AddrRef hbm_workspace = AddrRef{},
                        SrfArg valid_tokens = SrfArg(0u));

// Full End-to-End MoE Block (Router GEMM -> moe_router_topk -> moe_routed_experts
// with fused optional residual writeback), recorded cleanly into ONE Stream / GraphExec
// with PatchSlot hot-patching and 48 MiB SRAM intermediate residency.
//   w_router_bf16   : [num_experts, hidden_dim] BF16 (row-major, trans_b=true; hidden_dim % 8 == 0)
//   correction_bias : [num_experts] FP32 (pass AddrRef{} if unused)
//   residual        : [num_tokens, hidden_dim] plan.cfg.out_dtype (pass AddrRef{} if unused).
//                     In-place `residual == out` (and even `x_bf16 == residual == out`) is
//                     supported cleanly when sharing the same fixed address or the same PatchSlot.
//                     Distinct PatchSlots bound to overlapping residual/out addresses at launch()
//                     are rejected on both engines by L0's intra-op alias guard; on HybridMme
//                     plans with an active overflow x-backup (BF16 / unpruned BlockFP8), distinct
//                     PatchSlots for x_bf16/out bound to overlapping addresses are also rejected
//                     at launch() by L0's inter-op alias guard.
void moe_block(Stream& stream, KernelCache& cache, SramArena& sram,
               const MoePlan& plan,
               AddrRef x_bf16,
               AddrRef w_router_bf16, AddrRef correction_bias,
               AddrRef w13, AddrRef w13_scale,
               AddrRef w2, AddrRef w2_scale,
               AddrRef residual, AddrRef out,
               AddrRef hbm_workspace = AddrRef{});

// Generic EP deduplicated token-dispatch & combine primitives (model-agnostic, zero-drop).
//   moe_ep_dispatch_plan:
//     topk_ids      : [num_tokens, top_k] INT32 (global expert IDs in [0, num_experts) or <0 pad)
//     send_meta     : [3, ep_size] INT32 (row 0 = tok_counts, row 1 = pair_counts, row 2 = tok_offsets)
//     tok_rank_slot : [num_tokens, ep_size] INT32 (rank-local slot >= 0 or -1)
void moe_ep_dispatch_plan(Stream& stream, KernelCache& cache,
                          AddrRef topk_ids,
                          AddrRef send_meta,
                          AddrRef tok_rank_slot,
                          uint32_t num_tokens, uint32_t top_k,
                          uint32_t num_experts, uint32_t ep_size);

//   moe_ep_dispatch_pack:
//     x_bf16         : [num_tokens, hidden_dim] BF16
//     topk_ids       : [num_tokens, top_k] INT32
//     topk_weights   : [num_tokens, top_k] FP32
//     send_meta      : [3, ep_size] INT32
//     tok_rank_slot  : [num_tokens, ep_size] INT32
//     packed_x       : [total_sent, hidden_dim] BF16
//     packed_ids     : [total_sent, top_k] INT32 (remapped local [0, local_experts) or -1)
//     packed_weights : [total_sent, top_k] FP32 (0.0f for foreign slots)
void moe_ep_dispatch_pack(Stream& stream, KernelCache& cache,
                          AddrRef x_bf16,
                          AddrRef topk_ids, AddrRef topk_weights,
                          AddrRef send_meta, AddrRef tok_rank_slot,
                          AddrRef packed_x, AddrRef packed_ids, AddrRef packed_weights,
                          uint32_t num_tokens, uint32_t hidden_dim, uint32_t top_k,
                          uint32_t total_sent, uint32_t num_experts, uint32_t ep_size);

//   moe_ep_combine_unpack:
//     sent_out      : [total_sent, hidden_dim] BF16 (returned from EP AllToAllV combine)
//     send_meta     : [3, ep_size] INT32
//     tok_rank_slot : [num_tokens, ep_size] INT32
//     out_bf16      : [num_tokens, hidden_dim] BF16 (FP32-accumulated sum across routed ranks)
void moe_ep_combine_unpack(Stream& stream, KernelCache& cache,
                           AddrRef sent_out,
                           AddrRef send_meta, AddrRef tok_rank_slot,
                           AddrRef out_bf16,
                           uint32_t num_tokens, uint32_t hidden_dim,
                           uint32_t total_sent, uint32_t ep_size);

// =============================================================================
// Stage 2.5b: True In-Place Causal Conv1d (Prefill + Decode Update)
// =============================================================================
// Canonical FCD-first layouts (all 256B cache-line coalesced along `dim`):
//   x, out     : [num_tokens, dim] (prefill) or [batch_size, dim] (update) BF16
//                (must not alias each other)
//   weight     : [width, dim] FP32 or BF16 (`weight_dtype`)
//   bias       : [dim] same dtype as `weight` (pass AddrRef{} if unused)
//   conv_state : [num_slots, state_len, dim] BF16 (true in-place ReadWrite;
//                requires state_len >= width - 1; causal history occupies trailing
//                `width - 1` rows [state_len - (width - 1) .. state_len - 1])
// Valid non-pad slot indices within a single call must be distinct.
// Slots with `slot < 0 || slot == pad_slot_id || slot >= num_slots` never read or
// write `conv_state` and write 0 to `out`.
struct CausalConv1dConfig {
  uint32_t dim = 0;          // Channel dimension (FCD)
  uint32_t width = 4;        // Causal FIR kernel width in [2, 16]
  uint32_t state_len = 3;    // Stored history rows per slot in [width - 1, 64]
  uint32_t num_slots = 0;    // Total slots in conv_state pool
  bool apply_silu = true;    // Fused 0-LUT SiLU epilogue
  int32_t pad_slot_id = -1;  // Sentinel slot ID skipped cleanly
  DType weight_dtype = DType::FP32;  // FP32 or BF16 for weight (and optional bias)
};

// Variable-length packed causal Conv1d prefill with true in-place conv_state update:
//   query_start_loc   : [batch_size + 1] INT32 (cumulative token offsets in [0, num_tokens])
//   cache_indices     : [batch_size] INT32 (slot ID per sequence)
//   has_initial_state : [batch_size] INT32 (0 = zero-init history, != 0 = read conv_state[slot])
void causal_conv1d_prefill(Stream& stream, KernelCache& cache,
                           const CausalConv1dConfig& cfg,
                           AddrRef x, AddrRef weight, AddrRef bias,
                           AddrRef query_start_loc, AddrRef cache_indices,
                           AddrRef has_initial_state,
                           AddrRef conv_state, AddrRef out,
                           uint32_t num_tokens, uint32_t batch_size,
                           uint32_t x_row_stride = 0u);

// Single-step decode causal Conv1d with true in-place conv_state left-shift & update:
//   state_indices : [batch_size] INT32 (slot ID per request)
void causal_conv1d_update(Stream& stream, KernelCache& cache,
                          const CausalConv1dConfig& cfg,
                          AddrRef x, AddrRef weight, AddrRef bias,
                          AddrRef state_indices,
                          AddrRef conv_state, AddrRef out,
                          uint32_t batch_size,
                          uint32_t x_row_stride = 0u);

// Speculative-verify causal Conv1d (read-only persistent `conv_state`, writes per-step
// intermediate windows to `inter_conv [inter_slots, draft_tokens, state_len, dim]`):
//   x          : [batch_size * draft_tokens, dim] BF16 (strided via x_row_stride)
//   parent_idx : optional [batch_size, draft_tokens] INT32 (null = linear chain s - 1)
void causal_conv1d_verify(Stream& stream, KernelCache& cache,
                          const CausalConv1dConfig& cfg,
                          AddrRef x, AddrRef weight, AddrRef bias,
                          AddrRef state_indices,
                          AddrRef conv_state, AddrRef inter_conv,
                          AddrRef out, AddrRef parent_idx,
                          uint32_t batch_size, uint32_t draft_tokens,
                          uint32_t inter_slots,
                          uint32_t x_row_stride = 0u);

// =============================================================================
// Stage 2.5b: Unified DeltaRule Linear Attention (Scalar GDN & PerKey KDA)
// =============================================================================
// DeltaDecayMode, DeltaRuleConfig, DeltaWySramLayout, and DeltaRulePlan live in
// "gaudirt/ops/linear_attn_plan.hpp".

// Fused 0-LUT GDN gate preparation (Codegen-powered; Eager, Capture & PatchSlot):
//   out_log_decay[t, h] = -exp(a_log[h]) * softplus(a_raw[t, h] + dt_bias[h])  (FP32)
//   out_beta[t, h]      = sigmoid(b_raw[t, h])                                 (FP32)
//   a_raw, b_raw : [num_tokens, num_v_heads] (raw_dtype: FP32 or BF16)
//   a_log, dt_bias : [num_v_heads] (param_dtype: BF16 or FP32)
void delta_rule_prepare_gates(Stream& stream, KernelCache& cache,
                              AddrRef a_raw, AddrRef b_raw,
                              AddrRef a_log, AddrRef dt_bias,
                              AddrRef out_log_decay, AddrRef out_beta,
                              uint32_t num_tokens, uint32_t num_v_heads,
                              DType raw_dtype = DType::FP32,
                              DType param_dtype = DType::BF16,
                              uint32_t a_row_stride = 0u,
                              uint32_t b_row_stride = 0u);

// Unified variable-length DeltaRule token-by-token recurrence (Scalar GDN & PerKey KDA):
//   q, k              : [num_tokens, num_k_heads, head_k_dim] BF16
//   v, out            : [num_tokens, num_v_heads, head_v_dim] BF16 (out must not alias q/k/v)
//   log_decay         : Scalar -> [num_tokens, num_v_heads] FP32
//                       PerKey -> [num_tokens, num_v_heads, head_k_dim] FP32
//   beta              : [num_tokens, num_v_heads] FP32 (write gate / learning rate)
//   query_start_loc   : [batch_size + 1] INT32
//   cache_indices     : [batch_size] INT32 (distinct valid non-pad slot IDs)
//   has_initial_state : [batch_size] INT32 (0 = zero-init S_0, != 0 = read ssm_state[slot])
//   ssm_state         : [num_slots, num_v_heads, head_v_dim, head_k_dim] state_dtype (ReadWrite)
// Per-token update (h_qk = hv / (H_v / H_k)):
//   q_t = (l2_norm_qk ? q / sqrt(||q||^2 + 1e-6) : q) * effective_q_scale
//   k_t = (l2_norm_qk ? k / sqrt(||k||^2 + 1e-6) : k)
//   S_t = S_{t-1} * diag(exp(log_decay_t))
//   S_t = S_t + outer((v_t - S_t @ k_t) * beta_t, k_t)
//   o_t = S_t @ q_t
void delta_rule_recurrent(Stream& stream, KernelCache& cache,
                          const DeltaRuleConfig& cfg,
                          AddrRef q, AddrRef k, AddrRef v,
                          AddrRef log_decay, AddrRef beta,
                          AddrRef query_start_loc, AddrRef cache_indices,
                          AddrRef has_initial_state,
                          AddrRef ssm_state, AddrRef out,
                          uint32_t num_tokens, uint32_t batch_size,
                          uint32_t q_tok_stride = 0u,
                          uint32_t k_tok_stride = 0u,
                          uint32_t v_tok_stride = 0u);

// 48 MiB SRAM + 2xMME Scalar WY Chunked Prefill (C = 64, DeltaDecayMode::Scalar).
// Uses the exact same tensor layouts, varlen sequence isolation, and true in-place
// `ssm_state` contract as `delta_rule_recurrent()`, enabling seamless hybrid
// prefill -> recurrent decode continuity on the same state pool and Stream / GraphExec.
void delta_rule_prefill_wy(Stream& stream, KernelCache& cache, SramArena& sram,
                           const DeltaRulePlan& plan,
                           AddrRef q, AddrRef k, AddrRef v,
                           AddrRef log_decay, AddrRef beta,
                           AddrRef query_start_loc, AddrRef cache_indices,
                           AddrRef has_initial_state,
                           AddrRef ssm_state, AddrRef out,
                           uint32_t q_tok_stride = 0u,
                           uint32_t k_tok_stride = 0u,
                           uint32_t v_tok_stride = 0u);

// Speculative-verify DeltaRule (read-only persistent `ssm_state`, VRF-resident linear
// chain or tree via optional `parent_idx`, writes per-step snapshots to `inter_ssm`):
//   inter_ssm  : [inter_slots, draft_tokens, num_v_heads, head_v_dim, head_k_dim] state_dtype
//   parent_idx : optional [batch_size, draft_tokens] INT32 (null = linear chain s - 1)
void delta_rule_verify(Stream& stream, KernelCache& cache,
                       const DeltaRuleConfig& cfg,
                       AddrRef q, AddrRef k, AddrRef v,
                       AddrRef log_decay, AddrRef beta,
                       AddrRef cache_indices,
                       AddrRef ssm_state, AddrRef inter_ssm, AddrRef out,
                       AddrRef parent_idx,
                       uint32_t batch_size, uint32_t draft_tokens,
                       uint32_t inter_slots,
                       uint32_t q_tok_stride = 0u,
                       uint32_t k_tok_stride = 0u,
                       uint32_t v_tok_stride = 0u);

// Fused multi-layer post-verify state pool commit (256B cacheline-aligned raw copy):
//   dst_pool        : [num_layers, dst_num_slots, state_bytes] (any 4B-aligned dtype)
//   src_inter       : [num_layers, inter_num_slots, draft_tokens, state_bytes]
//   dst_slots       : [batch_size] INT32 (persistent destination slot, pad_slot_id skipped)
//   src_steps       : [batch_size] INT32 (last accepted step in [0, draft_tokens))
//   track_dst_slots : optional [batch_size] INT32 (radix extra-buffer track destination)
//   track_src_steps : optional [batch_size] INT32 (-1 = skip track copy for this request)
void state_pool_spec_commit(Stream& stream, KernelCache& cache,
                            AddrRef dst_pool, AddrRef src_inter,
                            AddrRef dst_slots, AddrRef src_steps,
                            AddrRef track_dst_slots, AddrRef track_src_steps,
                            uint32_t num_layers, uint32_t dst_num_slots,
                            uint32_t inter_num_slots, uint32_t draft_tokens,
                            uint32_t state_bytes, uint32_t batch_size,
                            int32_t pad_slot_id = -1);

// Block-wise FP4 (E2M1, round-to-nearest-even) fake quantization (0 SFU LUTs, 256B SIMD):
//   src, dst   : contiguous 1D [num_elems] BF16 or FP32 (`dtype`)
//   scale_mode : 0 = OCP UE8M0 per-32 power-of-two scale (num_elems % 32 == 0)
//                1 = E4M3FN per-16 scale clamped to [2^-9, 448] (num_elems % 16 == 0)
void fp4_fake_quant(Stream& stream, KernelCache& cache,
                    AddrRef src, AddrRef dst,
                    uint32_t num_elems, DType dtype, uint32_t scale_mode);

// Fused 2D checked index flatten (replaces wrap_neg + bounds checks + mul + add + where):
//   out[r, c] = (valid0 && valid1) ? (w0 * size1 + w1) : -1  (INT32, shape [rows, cols]).
//   mode0/mode1: 0=full [rows, cols], 1=col-bcast [rows, 1], 2=row-bcast [1, cols], 3=scalar [1, 1].
void flatten_2d_checked(Stream& stream, KernelCache& cache,
                        AddrRef idx0, AddrRef idx1, AddrRef out,
                        uint32_t rows, uint32_t cols,
                        uint32_t size0, uint32_t size1,
                        bool i0_wide, bool i1_wide,
                        uint32_t mode0, uint32_t mode1);

// Fused logits + optional bias + optional logits_out store + optional Philox4x32-10
// Gumbel-max / argmax partial reduction into cacheline-isolated [rows, parts * 64] FP32.
void logits_bias_sample_partial(Stream& stream, KernelCache& cache,
                                AddrRef base_logits, AddrRef bias,
                                AddrRef temperatures, AddrRef offset_buf,
                                AddrRef logits_out, AddrRef partials,
                                uint32_t rows, uint32_t width, uint32_t padded,
                                uint32_t vocab_start, uint32_t parts,
                                uint64_t key, uint32_t step,
                                DType base_dtype, DType bias_dtype, DType step_dtype,
                                bool has_bias, bool store_logits,
                                bool do_select, bool sample_enabled);

// Reduce gathered [world * rows, parts * 64] FP32 partials -> [rows] INT64 token IDs.
void logits_bias_sample_finish(Stream& stream, KernelCache& cache,
                               AddrRef gathered, AddrRef result,
                               uint32_t rows, uint32_t parts, uint32_t world);

}  // namespace gaudirt::ops
