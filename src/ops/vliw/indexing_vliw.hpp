// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "gaudirt/types.hpp"

#include <cstdint>
#include <vector>

namespace gaudirt::ops::vliw {

// Pure in-memory Gaudi2 VLIW emitters for general L2 indexing & sequence ops
// (zero tpc-clang subprocess, zero disk I/O, testable on pure host).

// Vectorized 256-byte row gather (`src_col_stride == 1 && rshift_i32 == 0`).
// `elems_per_vec` must be 256 / dtype_size(dtype) in {64, 128, 256}.
// Tensors: T0=src {src_row_stride, num_src_rows}, T1=indices ({N} or {2, N} INT32),
//          T2=out {row_elems, num_out_rows}, optional T3=oob_flag {64, 32} INT32 when check_oob=true.
std::vector<uint8_t> emit_row_gather_vec_vliw(uint32_t elems_per_vec,
                                              bool indices_are_i64,
                                              bool skip_negative,
                                              bool check_oob = false);

// Strided INT32 row gather with optional arithmetic right-shift `rshift_i32` in [0, 31].
// Tensors: T0=src {src_row_stride, num_src_rows} INT32, T1=indices ({N} or {2, N} INT32),
//          T2=out {row_elems, num_out_rows} INT32, optional T3=oob_flag {64, 32} INT32.
// SRFs: S0 = src_col_stride.
std::vector<uint8_t> emit_row_gather_strided_i32_vliw(bool indices_are_i64,
                                                      bool skip_negative,
                                                      uint32_t rshift_i32,
                                                      bool check_oob = false);

// Vectorized 256-byte row scatter (copy `src[r]` -> `dst[indices[r]]`, or zero `dst[indices[r]]`).
// `elems_per_vec` in {64, 128, 256}.
// When fill_zero=false: T0=src, T1=indices, T2=dst, optional T3=oob_flag.
// When fill_zero=true : T0=indices, T1=dst, optional T2=oob_flag.
std::vector<uint8_t> emit_row_scatter_vec_vliw(uint32_t elems_per_vec,
                                               bool indices_are_i64,
                                               bool fill_zero,
                                               bool check_oob = false);

// 2D dim=1 gather: out[r, c] = (0 <= idx < src_cols) ? src[r, idx] : 0.
// Tensors: T0=src {src_cols, rows}, T1=indices ({out_cols, rows} or {2, out_cols, rows} INT32),
//          T2=out {out_cols, rows}, optional T3=oob_flag {64, 32} INT32.
std::vector<uint8_t> emit_gather_dim1_vliw(bool indices_are_i64, bool check_oob = false);

// 2D dim=1 scatter: dst[r, idx] = fill_scalar ? scalar : src[r, c] (OOB skipped).
// When fill_scalar=false: T0=src, T1=indices, T2=dst, optional T3=oob_flag.
// When fill_scalar=true : T0=indices, T1=dst, optional T2=oob_flag, S0=scalar_lo (, S1=scalar_hi).
// When data_is_i64=true : src={2, src_cols, rows} INT32, dst={2, dst_cols, rows} INT32.
// Loop columns ALWAYS read from `indices` (so src_cols >= idx_cols uses src's true row stride).
std::vector<uint8_t> emit_scatter_dim1_vliw(bool indices_are_i64, bool fill_scalar,
                                            bool check_oob = false,
                                            bool data_is_i64 = false);

// Inclusive or exclusive prefix sum along the last dimension of [rows, cols].
// Supports DType::INT32, DType::FP32, DType::BF16. Tensors: T0=in, T1=out (may alias T0).
std::vector<uint8_t> emit_cumsum_last_dim_vliw(DType dtype, bool exclusive);

// Inclusive running maximum along the last dimension of [rows, cols].
// Supports DType::INT32, DType::FP32, DType::BF16.
// Tensors: T0=in, T1=out_values (may alias T0), T2=out_indices INT32 (ties keep later index).
std::vector<uint8_t> emit_cummax_last_dim_vliw(DType dtype);

// Per-row exact Top-K along the last dimension of [rows, cols] (BF16 or FP32).
// Tensors: T0=in {cols, rows}, T1=out_values {k, rows}, T2=out_indices {k, rows} INT32.
std::vector<uint8_t> emit_row_topk_vliw(DType dtype, bool largest);

// 1-core 0-LUT QMAN hardware predicate-line builder for dynamic-length KV tile skipping.
// Tensors: T0=seq_len {1} INT32, T1=pred_lines {64, num_pred_lines} INT32.
// SRFs: S0=tile_k, S1=max_kv_len, S2=n_pred_tiles (n_kv - 1), S3=num_pred_lines.
// Packs 14 (pred_id, comp_id) pairs per 256B line in lanes [3..30] (lanes 0..2 strictly 0).
std::vector<uint8_t> emit_dynamic_kv_pred_lines_vliw();

// Exact integer arange: out[i] = start + i * step for i32 (`is_i64=false`) or
// little-endian i64 pairs (`is_i64=true`, using native 64-bit `mul.u32 %D, %V, %S`).
// Tensors: T0=out {words} INT32. SRFs: S0=start_lo, S1=step_lo, S2=start_hi, S3=step_hi.
std::vector<uint8_t> emit_arange_vliw(bool is_i64);

// Exact in-register 64-element index cast: i32 -> i64 (`widen=true`) or i64 -> i32 (`widen=false`).
// Tensors: T0=src {in_words} INT32, T1=dst {out_words} INT32. Zero SRFs, zero temp buffers.
std::vector<uint8_t> emit_index_cast_vliw(bool widen);

// 64-bit row-vector broadcast: repeats each little-endian u64/i64 element src[r] C times.
// When `packed=true` (`shift_2c` in {2,3,4,5} for C in {2,4,8,16}), packs P = 64 >> shift_2c
// rows into each 256B vector store (`dst` is 1D {2*R*C} INT32).
// When `packed=false`, writes 2D `dst` {2*C, R} INT32 in 64-word (256B) stores.
// Tensors: T0=src {2*R} INT32, T1=dst INT32. SRFs: S0=R, S1=C.
std::vector<uint8_t> emit_bcast_row_u64_vliw(bool packed, uint32_t shift_2c = 0u);

// Conditional BF16 -> FP32 cast for overflow fallback; early-exits when ovf_group_meta[63,0] <= 0.
// Tensors: T0=x_bf16 {H, T} BF16, T1=ovf_group_meta {64, G} INT32, T2=x_dst {H, T} FP32.
std::vector<uint8_t> emit_moe_cast_bf16_to_f32_ovf_vliw();

// Stage contiguous sequence slice from HBM (HND [D, S, H] or NHD [D, H, S]) into SRAM
// head-major tile [D, pad_len, cur_H] BF16, branchlessly zero-padding [valid_len, pad_len).
// `d_mode`: 0 = d==128, 1 = d==256, 2 = general d.
// Tensors: T0=src BF16, T1=dst {D, pad_len, cur_H} BF16.
// SRFs: S0=seq_start, S1=valid_len, S2=head_offset.
std::vector<uint8_t> emit_sram_pack_tile_bf16_vliw(uint32_t d_mode, bool src_is_nhd);

// Final reduction across partial argmax partitions with deterministic tie-breaking and NaN priority.
// Tensors: T0=maxima {1, parts, rows} FP32, T1=indices {1, parts, rows} INT32,
//          T2=nan_indices {1, parts, rows} INT32, T3=result {wide?2:1, rows} INT32.
// SRFs: S0=parts.
std::vector<uint8_t> emit_argmax_finish_i32_vliw(bool wide);

}  // namespace gaudirt::ops::vliw
