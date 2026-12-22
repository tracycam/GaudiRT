// SPDX-License-Identifier: Apache-2.0
// Pure C11 L2 Operator, Planner, and Declarative VLIW Codegen ABI for GaudiRT v2.0 (L3a).
// Strictly self-contained C11 header: depends ONLY on "gaudirt/c_api.h" (<stddef.h>, <stdint.h>).
// Zero C++, Python, framework, or vendor headers.
#ifndef GAUDIRT_C_OPS_H_
#define GAUDIRT_C_OPS_H_

#include "gaudirt/c_api.h"

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// Pure-C11 Enumerations & Configuration PODs (1:1 with L2 C++ Definitions)
// =============================================================================

typedef enum grt_int32_op_t {
  GRT_I32_ADD         = 0,
  GRT_I32_SUB         = 1,
  GRT_I32_MUL         = 2,
  GRT_I32_MIN         = 3,
  GRT_I32_MAX         = 4,
  GRT_I32_WRAP_NEG    = 5,
  GRT_I32_BITWISE_AND = 6,
  GRT_I32_BITWISE_OR  = 7,
  GRT_I32_BITWISE_XOR = 8,
  GRT_I32_FLOOR_DIV   = 9,
  GRT_I32_TRUNC_DIV   = 10,
  GRT_I32_REMAINDER   = 11,
  GRT_I32_FILL        = 12,
  GRT_I32_ABS         = 13,
  GRT_I32_SHL         = 14,
  GRT_I32_ASHR        = 15,
} grt_int32_op_t;

typedef enum grt_int64_op_t {
  GRT_I64_ADD         = 0,
  GRT_I64_SUB         = 1,
  GRT_I64_MUL         = 2,
  GRT_I64_BITWISE_XOR = 3,
  GRT_I64_BITWISE_AND = 4,
  GRT_I64_BITWISE_OR  = 5,
  GRT_I64_REMAINDER   = 6,
  GRT_I64_MIN         = 7,
  GRT_I64_MAX         = 8,
  GRT_I64_FLOOR_DIV   = 9,
  GRT_I64_TRUNC_DIV   = 10,
  GRT_I64_FILL        = 11,
  GRT_I64_ABS         = 12,
  GRT_I64_SHL         = 13,
  GRT_I64_ASHR        = 14,
  GRT_I64_WRAP_NEG    = 15,
} grt_int64_op_t;

typedef enum grt_int_cmp_op_t {
  GRT_ICMP_EQ = 0,
  GRT_ICMP_NE = 1,
  GRT_ICMP_LT = 2,
  GRT_ICMP_LE = 3,
  GRT_ICMP_GT = 4,
  GRT_ICMP_GE = 5,
} grt_int_cmp_op_t;

typedef enum grt_byte_logic_op_t {
  GRT_BLOGIC_BOOL_NOT = 0,
  GRT_BLOGIC_BOOL_OR  = 1,
  GRT_BLOGIC_BOOL_AND = 2,
  GRT_BLOGIC_BOOL_XOR = 3,
  GRT_BLOGIC_U8_OR    = 4,
  GRT_BLOGIC_U8_AND   = 5,
  GRT_BLOGIC_U8_XOR   = 6,
} grt_byte_logic_op_t;

typedef enum grt_reduce_small_k_op_t {
  GRT_RSMK_MAX = 0,
  GRT_RSMK_MIN = 1,
  GRT_RSMK_SUM = 2,
} grt_reduce_small_k_op_t;

typedef enum grt_scan_op_t {
  GRT_SCAN_SUM  = 0,
  GRT_SCAN_PROD = 1,
  GRT_SCAN_MAX  = 2,
} grt_scan_op_t;

typedef enum grt_reduce_axis_op_t {
  GRT_REDUCE_SUM  = 0,
  GRT_REDUCE_MIN  = 1,
  GRT_REDUCE_MAX  = 2,
  GRT_REDUCE_PROD = 3,
  GRT_REDUCE_MEAN = 4,
} grt_reduce_axis_op_t;

typedef enum grt_kv_layout_t {
  GRT_KV_LAYOUT_HND = 0,
  GRT_KV_LAYOUT_NHD = 1,
} grt_kv_layout_t;

typedef enum grt_kv_format_t {
  GRT_KV_FORMAT_BF16    = 0,
  GRT_KV_FORMAT_FP8_143 = 1,
  GRT_KV_FORMAT_MXFP4   = 2,
} grt_kv_format_t;

typedef enum grt_table_quant_mode_t {
  GRT_TABLE_QUANT_BF16             = 0,
  GRT_TABLE_QUANT_FP8_E4M3_UE8M0   = 1,
  GRT_TABLE_QUANT_MXFP4_UE8M0      = 2,
  GRT_TABLE_QUANT_FP8_E4M3FN_UE8M0 = 3,
} grt_table_quant_mode_t;

typedef enum grt_moe_quant_mode_t {
  GRT_MOE_QUANT_BF16         = 0,
  GRT_MOE_QUANT_BLOCKFP8_128 = 1,
  GRT_MOE_QUANT_MXFP4        = 2,
} grt_moe_quant_mode_t;

typedef enum grt_moe_scoring_mode_t {
  GRT_MOE_SCORE_SOFTMAX       = 0,
  GRT_MOE_SCORE_SIGMOID       = 1,
  GRT_MOE_SCORE_SQRT_SOFTPLUS = 2,
} grt_moe_scoring_mode_t;

typedef enum grt_moe_act_mode_t {
  GRT_MOE_ACT_SILU      = 0,
  GRT_MOE_ACT_SILU_OAI  = 1,
  GRT_MOE_ACT_GELU_TANH = 2,
} grt_moe_act_mode_t;

typedef enum grt_moe_exec_mode_t {
  GRT_MOE_EXEC_AUTO          = 0,
  GRT_MOE_EXEC_VPU_STREAMING = 1,
  GRT_MOE_EXEC_HYBRID_MME    = 2,
} grt_moe_exec_mode_t;

typedef enum grt_delta_decay_mode_t {
  GRT_DELTA_DECAY_SCALAR  = 0,
  GRT_DELTA_DECAY_PER_KEY = 1,
} grt_delta_decay_mode_t;

// =============================================================================
// Declarative 0-LUT VLIW Codegen IR (Pointwise & RowReduce)
// =============================================================================

typedef enum grt_codegen_bcast_t {
  GRT_CG_FULL_2D    = 0,
  GRT_CG_ROW_VEC    = 1,
  GRT_CG_COL_VEC    = 2,
  GRT_CG_SPLIT_PAIR = 3,
} grt_codegen_bcast_t;

typedef enum grt_codegen_op_kind_t {
  GRT_CG_CONST         = 0,
  GRT_CG_ADD           = 1,
  GRT_CG_SUB           = 2,
  GRT_CG_MUL           = 3,
  GRT_CG_DIV           = 4,
  GRT_CG_MIN           = 5,
  GRT_CG_MAX           = 6,
  GRT_CG_NEG           = 7,
  GRT_CG_ABS           = 8,
  GRT_CG_EXP           = 9,
  GRT_CG_LOG           = 10,
  GRT_CG_RCP           = 11,
  GRT_CG_RSQRT         = 12,
  GRT_CG_SQRT          = 13,
  GRT_CG_SIGMOID       = 14,
  GRT_CG_TANH          = 15,
  GRT_CG_SILU          = 16,
  GRT_CG_GELU_TANH     = 17,
  GRT_CG_GELU_ERF      = 18,
  GRT_CG_RELU          = 19,
  GRT_CG_SOFTPLUS      = 20,
  GRT_CG_SIN           = 21,
  GRT_CG_COS           = 22,
  GRT_CG_CLAMP         = 23,
  GRT_CG_CMP_EQ        = 24,
  GRT_CG_CMP_NE        = 25,
  GRT_CG_CMP_LT        = 26,
  GRT_CG_CMP_LE        = 27,
  GRT_CG_CMP_GT        = 28,
  GRT_CG_CMP_GE        = 29,
  GRT_CG_WHERE         = 30,
  GRT_CG_CAST          = 31,  // imm_i32 holds grt_dtype_t
  GRT_CG_COLS_F32      = 32,  // RowReduce only
  GRT_CG_INV_COLS      = 33,  // RowReduce only
  GRT_CG_REDUCE_SUM    = 34,  // RowReduce only
  GRT_CG_REDUCE_SUM_SQ = 35,  // RowReduce only
  GRT_CG_REDUCE_MAX    = 36,  // RowReduce only
  GRT_CG_REDUCE_MIN    = 37,  // RowReduce only
  GRT_CG_REDUCE_ABSMAX = 38,  // RowReduce only
} grt_codegen_op_kind_t;

typedef struct grt_codegen_input_t {
  uint32_t dtype;  // grt_dtype_t
  uint32_t bcast;  // grt_codegen_bcast_t
} grt_codegen_input_t;

typedef struct grt_codegen_op_t {
  uint32_t op;     // grt_codegen_op_kind_t
  int32_t a;
  int32_t b;
  int32_t c;
  float imm_f32;
  int32_t imm_i32;
} grt_codegen_op_t;

typedef struct grt_codegen_output_t {
  int32_t val_idx;
  uint32_t dtype;          // grt_dtype_t
  uint32_t is_row_scalar;  // RowReduce only: 0 = 2D, 1 = 1D row scalar
} grt_codegen_output_t;

typedef struct grt_codegen_spec_t grt_codegen_spec_t;

int32_t grt_codegen_build(const char* name,
                          uint32_t is_row_reduce,
                          const grt_codegen_input_t* inputs,
                          size_t num_inputs,
                          uint32_t num_srfs,
                          const grt_codegen_op_t* ops,
                          size_t num_ops,
                          const grt_codegen_output_t* outputs,
                          size_t num_outputs,
                          uint32_t verify_vliw,
                          grt_codegen_spec_t** out_spec);

const char* grt_codegen_spec_hash(const grt_codegen_spec_t* spec);
#define GRT_CODEGEN_MAX_TENSORS       16u
#define GRT_CODEGEN_MAX_SRFS          20u
#define GRT_CODEGEN_MAX_REDUCE_STAGES 2u

typedef struct grt_codegen_limits_t {
  uint32_t max_tensors;
  uint32_t max_srfs;
  uint32_t max_reduce_stages;
} grt_codegen_limits_t;

// Authoritative hardware & direct-VLIW backend limits (single source of truth).
void grt_codegen_get_limits(grt_codegen_limits_t* out_limits);

size_t grt_codegen_spec_vliw_bytes(const grt_codegen_spec_t* spec);
void grt_codegen_spec_destroy(grt_codegen_spec_t* spec);

int32_t grt_codegen_launch(grt_context_t* ctx,
                           const grt_codegen_spec_t* spec,
                           const grt_addr_t* inputs,
                           size_t num_inputs,
                           const grt_addr_t* outputs,
                           size_t num_outputs,
                           uint32_t rows,
                           uint32_t cols,
                           const float* srfs,
                           size_t num_srfs);

// =============================================================================
// Pure-Host + Device Planners & Layout Queries
// =============================================================================

typedef struct grt_moe_config_t {
  uint32_t num_tokens;
  uint32_t hidden_dim;
  uint32_t inter_dim;
  uint32_t num_experts;
  uint32_t top_k;
  uint32_t local_begin;
  uint32_t local_experts;
  uint32_t quant_mode;     // grt_moe_quant_mode_t
  uint32_t scoring_mode;   // grt_moe_scoring_mode_t
  uint32_t act_mode;       // grt_moe_act_mode_t
  uint32_t exec_mode;      // grt_moe_exec_mode_t
  uint32_t mme_capacity;
  uint32_t renormalize;    // 0 or 1
  float routed_scale;
  float clamp_limit;
  uint32_t out_dtype;      // grt_dtype_t (BF16 or FP32)
} grt_moe_config_t;

typedef struct grt_moe_plan_info_t {
  uint32_t resolved_mode;        // grt_moe_exec_mode_t
  uint32_t local_experts;
  uint32_t max_pairs;
  uint32_t max_groups;
  uint32_t i_pad;
  uint32_t h_pad;
  uint32_t mme_cap;
  uint32_t mme_num_tiles;
  uint32_t mme_zero_overflow;
  uint32_t mme_chunk_experts;
  uint32_t mme_deq_w13_grp;
  uint32_t mme_deq_w2_grp;
  size_t workspace_bytes;
  size_t sram_workspace_bytes;
  uint32_t fits_in_sram;
  uint32_t uses_split_sram;
  uint32_t supports_valid_tokens;
} grt_moe_plan_info_t;

int32_t grt_moe_plan_compute(const grt_moe_config_t* cfg,
                             size_t sram_capacity_bytes,
                             grt_moe_plan_info_t* out_plan);

int32_t grt_moe_plan_compute_v2(const grt_moe_config_t* cfg,
                                uint32_t max_local_pairs,
                                size_t sram_capacity_bytes,
                                grt_moe_plan_info_t* out_plan);

uint32_t grt_kv_format_data_dim0(uint32_t kv_format, uint32_t head_dim);
size_t grt_argmax_workspace_bytes(uint32_t rows, uint32_t cols);
// Single source of truth for default on-chip data SRAM capacity (excludes resident TPC code pool).
uint64_t grt_default_data_sram_capacity(void);

// =============================================================================
// L2 Indexing, Integer, Reduction, Scan, Transpose & Quantization Primitives
// (Indexing ops accept `check_oob != 0` to arm the per-context sticky OOB flag.)
// =============================================================================

int32_t grt_op_embedding(grt_context_t* ctx,
                         grt_addr_t weight, grt_addr_t indices, grt_addr_t out,
                         uint32_t num_tokens, uint32_t vocab_size, uint32_t hidden_dim,
                         uint32_t indices_are_i64, uint32_t check_oob);

typedef struct grt_quantized_gather_cfg_t {
  uint64_t num_rows;
  uint64_t row_lo;
  uint32_t num_indices;
  uint32_t dim;
  uint32_t block_size;
  uint32_t mode;            // grt_table_quant_mode_t
  uint32_t indices_are_i64;
} grt_quantized_gather_cfg_t;

int32_t grt_op_quantized_embedding_gather(grt_context_t* ctx,
                                          grt_addr_t weight, grt_addr_t scale,
                                          grt_addr_t indices, grt_addr_t out,
                                          const grt_quantized_gather_cfg_t* cfg);

int32_t grt_op_row_gather(grt_context_t* ctx,
                          grt_addr_t src, grt_addr_t indices, grt_addr_t out,
                          uint32_t num_out_rows, uint32_t num_src_rows, uint32_t row_elems,
                          uint32_t dtype, uint32_t indices_are_i64, uint32_t skip_negative,
                          uint32_t src_col_stride, uint32_t src_row_stride,
                          uint32_t rshift_i32, uint32_t check_oob);

int32_t grt_op_row_scatter(grt_context_t* ctx,
                           grt_addr_t src, grt_addr_t indices, grt_addr_t dst,
                           uint32_t num_in_rows, uint32_t num_dst_rows, uint32_t row_elems,
                           uint32_t dtype, uint32_t indices_are_i64, uint32_t fill_zero,
                           uint32_t dst_row_stride, uint32_t check_oob);

int32_t grt_op_row_span_scatter_i32(grt_context_t* ctx,
                                    grt_addr_t src, grt_addr_t rows,
                                    grt_addr_t starts, grt_addr_t ends, grt_addr_t dst,
                                    uint32_t count, uint32_t spans,
                                    uint32_t height, uint32_t width,
                                    uint32_t src_i64, uint32_t rows_i64,
                                    size_t* out_sram_bytes);

int32_t grt_op_gather_dim1(grt_context_t* ctx,
                           grt_addr_t src, grt_addr_t indices, grt_addr_t out,
                           uint32_t rows, uint32_t src_cols, uint32_t out_cols,
                           uint32_t dtype, uint32_t indices_are_i64, uint32_t check_oob);

int32_t grt_op_scatter_dim1(grt_context_t* ctx,
                            grt_addr_t src, grt_addr_t indices, grt_addr_t dst,
                            uint32_t rows, uint32_t src_cols, uint32_t dst_cols,
                            uint32_t dtype, uint32_t indices_are_i64,
                            uint32_t fill_scalar, uint32_t scalar_bits, uint32_t check_oob);

// v20003+: supports explicit `idx_cols <= src_cols` row stride and exact 64-bit int64 data.
int32_t grt_op_scatter_dim1_v2(grt_context_t* ctx,
                               grt_addr_t src, grt_addr_t indices, grt_addr_t dst,
                               uint32_t rows, uint32_t idx_cols, uint32_t src_cols, uint32_t dst_cols,
                               uint32_t dtype, uint32_t data_is_i64, uint32_t indices_are_i64,
                               uint32_t fill_scalar, uint64_t scalar_bits64, uint32_t check_oob);

int32_t grt_op_gather_axis_block(grt_context_t* ctx,
                                 grt_addr_t src, grt_addr_t indices, grt_addr_t dst,
                                 uint32_t outer, uint32_t src_dim, uint32_t out_dim,
                                 uint32_t inner_bytes, uint32_t idx_is_i64, uint32_t check_oob);

int32_t grt_op_scatter_axis(grt_context_t* ctx,
                            grt_addr_t src, grt_addr_t indices, grt_addr_t dst,
                            uint32_t outer, uint32_t idx_len, uint32_t dim_size,
                            uint32_t inner_bytes, uint32_t idx_is_i64, uint32_t check_oob);

int32_t grt_op_scatter_add_axis(grt_context_t* ctx,
                                grt_addr_t dst, grt_addr_t indices, grt_addr_t src,
                                uint32_t outer, uint32_t dst_dim, uint32_t src_dim, uint32_t inner,
                                uint32_t data_dtype, uint32_t data_is_i64, uint32_t idx_is_i64,
                                uint32_t check_oob);

int32_t grt_op_bcast_row_u64(grt_context_t* ctx,
                             grt_addr_t src, grt_addr_t dst,
                             uint32_t rows, uint32_t cols);

int32_t grt_op_byte_logic_1d(grt_context_t* ctx,
                             grt_addr_t a, grt_addr_t b, grt_addr_t out,
                             uint32_t num_elems, uint32_t op);

int32_t grt_op_byte_logic_row_bcast(grt_context_t* ctx,
                                    grt_addr_t a, grt_addr_t b, grt_addr_t out,
                                    uint32_t rows, uint32_t cols, uint32_t op);

int32_t grt_op_i32_binary(grt_context_t* ctx,
                          grt_addr_t a, grt_addr_t b, grt_addr_t out,
                          uint32_t num_elems, uint32_t op,
                          uint32_t b_is_scalar, int32_t b_scalar, uint32_t scalar_on_lhs);

int32_t grt_op_i32_cmp(grt_context_t* ctx,
                       grt_addr_t a, grt_addr_t b, grt_addr_t out,
                       uint32_t num_elems, uint32_t op,
                       uint32_t b_is_scalar, int32_t b_scalar);

int32_t grt_op_i32_where(grt_context_t* ctx,
                         grt_addr_t cond, grt_addr_t a, grt_addr_t b, grt_addr_t out,
                         uint32_t num_elems,
                         uint32_t a_is_scalar, int32_t a_scalar,
                         uint32_t b_is_scalar, int32_t b_scalar);

int32_t grt_op_i64_binary(grt_context_t* ctx,
                          grt_addr_t a, grt_addr_t b, grt_addr_t out,
                          uint32_t num_elems, uint32_t op,
                          uint32_t b_is_scalar, int64_t b_scalar, uint32_t scalar_on_lhs);

int32_t grt_op_i64_cmp(grt_context_t* ctx,
                       grt_addr_t a, grt_addr_t b, grt_addr_t out,
                       uint32_t num_elems, uint32_t op,
                       uint32_t b_is_scalar, int64_t b_scalar);

int32_t grt_op_i64_to_f32(grt_context_t* ctx,
                          grt_addr_t src, grt_addr_t dst, uint32_t num_elems);

int32_t grt_op_index_cast(grt_context_t* ctx,
                          grt_addr_t src, grt_addr_t dst,
                          uint32_t count, uint32_t widen);

int32_t grt_op_integer_arange(grt_context_t* ctx,
                              grt_addr_t out, uint32_t count,
                              int64_t start, int64_t step, uint32_t wide);

int32_t grt_op_fp8_e4m3fn_cast(grt_context_t* ctx,
                               grt_addr_t src, grt_addr_t dst,
                               uint32_t num_elems, uint32_t to_fp8);

int32_t grt_op_searchsorted(grt_context_t* ctx,
                            grt_addr_t sorted_seq, grt_addr_t queries, grt_addr_t out,
                            uint32_t batch, uint32_t seq_len, uint32_t num_queries,
                            uint32_t seq_batched, uint32_t data_dtype, uint32_t data_is_i64,
                            uint32_t right, uint32_t out_i64);

int32_t grt_op_transpose_batched(grt_context_t* ctx,
                                 grt_addr_t src, grt_addr_t dst,
                                 uint32_t batch, uint32_t rows, uint32_t cols,
                                 uint32_t elem_bytes);

int32_t grt_op_residual_add(grt_context_t* ctx,
                            grt_addr_t a, grt_addr_t b, grt_addr_t out,
                            uint32_t rows, uint32_t cols, uint32_t dtype);

int32_t grt_op_bias_scale_residual_epilogue(grt_context_t* ctx,
                                            grt_addr_t x, grt_addr_t row_scale,
                                            grt_addr_t col_scale, grt_addr_t bias,
                                            grt_addr_t residual, grt_addr_t out,
                                            uint32_t rows, uint32_t cols,
                                            uint32_t in_dtype, uint32_t out_dtype,
                                            uint32_t bias_dtype);

int32_t grt_op_cumsum_last_dim(grt_context_t* ctx,
                               grt_addr_t in_addr, grt_addr_t out,
                               uint32_t rows, uint32_t cols,
                               uint32_t dtype, uint32_t exclusive);

int32_t grt_op_cummax_last_dim(grt_context_t* ctx,
                               grt_addr_t in_addr, grt_addr_t out_values, grt_addr_t out_indices,
                               uint32_t rows, uint32_t cols, uint32_t dtype);

int32_t grt_op_scan_last_dim(grt_context_t* ctx,
                             grt_addr_t in_addr, grt_addr_t out,
                             uint32_t rows, uint32_t cols,
                             uint32_t dtype, uint32_t is_i64,
                             uint32_t op, uint32_t exclusive,
                             size_t* out_sram_bytes);

int32_t grt_op_reduce_axis(grt_context_t* ctx,
                           grt_addr_t in_addr, grt_addr_t out,
                           uint32_t outer, uint32_t reduce_dim, uint32_t inner,
                           uint32_t dtype, uint32_t is_i64, uint32_t op,
                           size_t* out_sram_bytes);

int32_t grt_op_row_reduce_small_k(grt_context_t* ctx,
                                  grt_addr_t in_addr, grt_addr_t out,
                                  uint32_t rows, uint32_t cols,
                                  uint32_t dtype, uint32_t op);

int32_t grt_op_row_softmax(grt_context_t* ctx,
                           grt_addr_t in_addr, grt_addr_t out,
                           uint32_t rows, uint32_t cols,
                           uint32_t in_dtype, uint32_t out_dtype);

int32_t grt_op_row_topk(grt_context_t* ctx,
                        grt_addr_t in_addr, grt_addr_t out_values, grt_addr_t out_indices,
                        uint32_t rows, uint32_t cols, uint32_t k,
                        uint32_t dtype, uint32_t largest, uint32_t sorted,
                        size_t* out_sram_bytes);

int32_t grt_op_row_topk_dynamic(grt_context_t* ctx,
                                grt_addr_t in_addr, grt_addr_t row_lens,
                                grt_addr_t out_values, grt_addr_t out_indices,
                                uint32_t rows, uint32_t max_cols, uint32_t k,
                                uint32_t dtype, uint32_t sorted,
                                size_t* out_sram_bytes);

int32_t grt_op_argmax(grt_context_t* ctx,
                      grt_addr_t logits, grt_addr_t workspace, grt_addr_t out_indices,
                      uint32_t rows, uint32_t cols, uint32_t dtype);

int32_t grt_op_argmax_sram(grt_context_t* ctx,
                           grt_addr_t logits, grt_addr_t out_indices,
                           uint32_t rows, uint32_t cols,
                           uint32_t dtype, uint32_t wide,
                           size_t* out_sram_bytes);

int32_t grt_op_slice_copy_dynamic(grt_context_t* ctx,
                                  grt_addr_t src, grt_addr_t dst,
                                  grt_addr_t offset_dev, grt_addr_t size_dev,
                                  uint32_t src_rows, uint32_t dst_rows, uint32_t row_bytes,
                                  uint32_t offset_src, uint32_t offset_is_i64, uint32_t size_is_i64);

// =============================================================================
// L2 Transformer, Attention, KV, MoE, Linear-Attn, Mixing & Sampling Operators
// =============================================================================

int32_t grt_op_rms_norm(grt_context_t* ctx,
                        grt_addr_t x, grt_addr_t gamma, grt_addr_t out,
                        uint32_t rows, uint32_t cols,
                        float eps, float weight_offset, uint32_t x_row_stride);

int32_t grt_op_fused_add_rms_norm(grt_context_t* ctx,
                                  grt_addr_t x, grt_addr_t residual, grt_addr_t gamma,
                                  grt_addr_t residual_out, grt_addr_t norm_out,
                                  uint32_t rows, uint32_t cols,
                                  float eps, float weight_offset);

int32_t grt_op_rms_norm_gated(grt_context_t* ctx,
                              grt_addr_t x, grt_addr_t gate, grt_addr_t gamma, grt_addr_t out,
                              uint32_t rows, uint32_t cols, float eps,
                              uint32_t sigmoid_gate, uint32_t norm_before_gate, uint32_t gamma_f32,
                              uint32_t x_row_stride, uint32_t gate_row_stride);

int32_t grt_op_gated_norm_residual(grt_context_t* ctx,
                                   grt_addr_t x, grt_addr_t kv,
                                   grt_addr_t q_weight, grt_addr_t k_weight,
                                   grt_addr_t mask_ids, grt_addr_t out,
                                   uint32_t num_tokens, uint32_t num_streams, uint32_t dim,
                                   float eps, float clamp_value,
                                   int64_t skip_id, uint32_t mask_ids_are_i64);

int32_t grt_op_gated_mul_add(grt_context_t* ctx,
                             grt_addr_t x, grt_addr_t gate, grt_addr_t residual, grt_addr_t out,
                             uint32_t rows, uint32_t cols,
                             uint32_t sigmoid_gate, uint32_t gate_is_row_scalar,
                             uint32_t dtype, uint32_t gate_dtype,
                             uint32_t x_row_stride, uint32_t gate_row_stride);

int32_t grt_op_swiglu(grt_context_t* ctx,
                      grt_addr_t gate_up, grt_addr_t out,
                      uint32_t rows, uint32_t inter_dim,
                      uint32_t dtype, float clamp_limit);

int32_t grt_op_rotary_pos(grt_context_t* ctx,
                          grt_addr_t query, grt_addr_t key,
                          grt_addr_t positions, grt_addr_t cos_sin_cache,
                          grt_addr_t query_out, grt_addr_t key_out,
                          uint32_t num_tokens, uint32_t num_q_heads, uint32_t num_kv_heads,
                          uint32_t head_dim, uint32_t rotary_dim, uint32_t max_pos,
                          uint32_t is_neox, uint32_t q_tok_stride, uint32_t k_tok_stride);

int32_t grt_op_rotary_pos_tail(grt_context_t* ctx,
                               grt_addr_t x, grt_addr_t freqs_cos_sin,
                               grt_addr_t positions, grt_addr_t out,
                               uint32_t num_tokens, uint32_t num_heads, uint32_t head_dim,
                               uint32_t rope_dim, uint32_t max_pos,
                               uint32_t inverse, uint32_t positions_are_i64);

int32_t grt_op_fp8_row_quant(grt_context_t* ctx,
                             grt_addr_t x_bf16, grt_addr_t out_fp8, grt_addr_t out_row_scale,
                             uint32_t rows, uint32_t cols, float fp8_max);

int32_t grt_op_fp8_linear(grt_context_t* ctx,
                          grt_addr_t x, grt_addr_t x_scales, uint32_t scale_count,
                          grt_addr_t w, grt_addr_t scales, grt_addr_t bias,
                          grt_addr_t residual, grt_addr_t out,
                          uint32_t m, uint32_t n, uint32_t k,
                          uint32_t bias_dtype, float fp8_max,
                          size_t* out_sram_bytes);

int32_t grt_op_block_fp8_linear(grt_context_t* ctx,
                                grt_addr_t x_bf16, grt_addr_t w_fp8, grt_addr_t w_scale,
                                grt_addr_t bias, grt_addr_t residual, grt_addr_t out_bf16,
                                uint32_t m, uint32_t n, uint32_t k,
                                uint32_t block_n, uint32_t block_k,
                                uint32_t bias_dtype, float fp8_max,
                                size_t* out_sram_bytes);

int32_t grt_op_fp8_mlp_sram(grt_context_t* ctx,
                            grt_addr_t x, grt_addr_t gamma,
                            grt_addr_t w_gate_up_fp8, grt_addr_t w_gate_up_scale,
                            grt_addr_t w_down_fp8, grt_addr_t w_down_scale,
                            grt_addr_t residual, grt_addr_t out,
                            uint32_t rows, uint32_t hidden_dim, uint32_t inter_dim,
                            float eps, float weight_offset, float fp8_max,
                            size_t* out_sram_bytes);

int32_t grt_op_repack_mxfp4_nk_to_kn(grt_context_t* ctx,
                                     grt_addr_t w_nk, grt_addr_t w_kn,
                                     uint32_t batch, uint32_t n, uint32_t k,
                                     grt_addr_t s_nk, grt_addr_t s_kn, uint32_t block_k);

int32_t grt_op_pack_ue8m0_linear_fp8(grt_context_t* ctx,
                                     grt_addr_t src_fp8, grt_addr_t scale_u8,
                                     grt_addr_t dst_fp8, grt_addr_t channel_f32,
                                     uint32_t n, uint32_t k,
                                     uint32_t block_n, uint32_t block_k);

int32_t grt_op_moe_router_topk(grt_context_t* ctx,
                               grt_addr_t logits, grt_addr_t correction_bias,
                               grt_addr_t out_weights, grt_addr_t out_ids,
                               uint32_t rows, uint32_t num_experts, uint32_t top_k,
                               uint32_t scoring_mode, uint32_t renormalize,
                               float routed_scale, uint32_t logits_dtype);

int32_t grt_op_moe_router_topk_masked(grt_context_t* ctx,
                                      grt_addr_t logits, grt_addr_t correction_bias,
                                      grt_addr_t out_weights, grt_addr_t out_ids,
                                      uint32_t rows, uint32_t num_experts, uint32_t top_k,
                                      uint32_t scoring_mode, uint32_t renormalize,
                                      float routed_scale, uint32_t logits_dtype,
                                      grt_addr_t valid_rows, uint32_t valid_rows_is_i64);

int32_t grt_op_moe_routed_experts(grt_context_t* ctx,
                                  const grt_moe_config_t* cfg,
                                  grt_addr_t x_bf16,
                                  grt_addr_t topk_ids, grt_addr_t topk_weights,
                                  grt_addr_t w13, grt_addr_t w13_scale,
                                  grt_addr_t w2, grt_addr_t w2_scale,
                                  grt_addr_t out, grt_addr_t hbm_workspace);

int32_t grt_op_moe_routed_experts_v2(grt_context_t* ctx,
                                     const grt_moe_config_t* cfg,
                                     uint32_t max_local_pairs,
                                     grt_addr_t x_bf16,
                                     grt_addr_t topk_ids, grt_addr_t topk_weights,
                                     grt_addr_t w13, grt_addr_t w13_scale,
                                     grt_addr_t w2, grt_addr_t w2_scale,
                                     grt_addr_t out, grt_addr_t hbm_workspace);

int32_t grt_op_moe_routed_experts_v3(grt_context_t* ctx,
                                     const grt_moe_config_t* cfg,
                                     uint32_t max_local_pairs,
                                     grt_addr_t x_bf16,
                                     grt_addr_t topk_ids, grt_addr_t topk_weights,
                                     grt_addr_t w13, grt_addr_t w13_scale,
                                     grt_addr_t w2, grt_addr_t w2_scale,
                                     grt_addr_t out, grt_addr_t hbm_workspace,
                                     grt_patch_slot_t valid_tokens_srf,
                                     uint32_t valid_tokens_initial);

int32_t grt_op_moe_ep_dispatch_plan(grt_context_t* ctx,
                                    grt_addr_t topk_ids,
                                    grt_addr_t send_meta,
                                    grt_addr_t tok_rank_slot,
                                    uint32_t num_tokens, uint32_t top_k,
                                    uint32_t num_experts, uint32_t ep_size);

int32_t grt_op_moe_ep_dispatch_pack(grt_context_t* ctx,
                                    grt_addr_t x_bf16,
                                    grt_addr_t topk_ids, grt_addr_t topk_weights,
                                    grt_addr_t send_meta, grt_addr_t tok_rank_slot,
                                    grt_addr_t packed_x, grt_addr_t packed_ids,
                                    grt_addr_t packed_weights,
                                    uint32_t num_tokens, uint32_t hidden_dim, uint32_t top_k,
                                    uint32_t total_sent, uint32_t num_experts, uint32_t ep_size);

int32_t grt_op_moe_ep_combine_unpack(grt_context_t* ctx,
                                     grt_addr_t sent_out,
                                     grt_addr_t send_meta, grt_addr_t tok_rank_slot,
                                     grt_addr_t out_bf16,
                                     uint32_t num_tokens, uint32_t hidden_dim,
                                     uint32_t total_sent, uint32_t ep_size);

int32_t grt_op_moe_block(grt_context_t* ctx,
                         const grt_moe_config_t* cfg,
                         grt_addr_t x_bf16,
                         grt_addr_t w_router_bf16, grt_addr_t correction_bias,
                         grt_addr_t w13, grt_addr_t w13_scale,
                         grt_addr_t w2, grt_addr_t w2_scale,
                         grt_addr_t residual, grt_addr_t out,
                         grt_addr_t hbm_workspace);

int32_t grt_op_kv_store_rows(grt_context_t* ctx,
                             grt_addr_t src, grt_addr_t slots,
                             grt_addr_t dst_data, grt_addr_t dst_scale,
                             uint32_t num_tokens, uint32_t head_dim, uint32_t max_slots,
                             uint32_t kv_format);

int32_t grt_op_kv_gather_rows(grt_context_t* ctx,
                              grt_addr_t src_data, grt_addr_t src_scale,
                              grt_addr_t slots, grt_addr_t dst,
                              uint32_t num_tokens, uint32_t head_dim, uint32_t max_slots,
                              uint32_t kv_format);

int32_t grt_op_kv_store_inplace(grt_context_t* ctx,
                                grt_addr_t key, grt_addr_t value, grt_addr_t slots,
                                grt_addr_t k_cache, grt_addr_t v_cache,
                                uint32_t num_tokens, uint32_t num_kv_heads,
                                uint32_t head_dim, uint32_t max_slots,
                                uint32_t kv_layout, uint32_t page_size, uint32_t logical_slots,
                                uint32_t k_tok_stride, uint32_t v_tok_stride,
                                uint32_t kv_format,
                                grt_addr_t k_scale_cache, grt_addr_t v_scale_cache);

typedef struct grt_attention_config_t {
  uint32_t num_q_heads;
  uint32_t num_kv_heads;
  uint32_t head_dim;
  uint32_t q_len;
  uint32_t kv_len;
  uint32_t tile_q;
  uint32_t tile_k;
  float scale;
  uint32_t use_custom_scale;
  float softcap;
  uint32_t causal;
  int32_t window_size;
  uint32_t q_start_offset;
  uint32_t dynamic_kv_len;
  uint32_t q_layout;
  uint32_t kv_layout;
  uint32_t out_layout;
} grt_attention_config_t;

int32_t grt_op_paged_attention_dynamic_sram(grt_context_t* ctx,
                                            const grt_attention_config_t* cfg,
                                            uint32_t batch_size,
                                            grt_addr_t q_packed,
                                            grt_addr_t k_cache, grt_addr_t v_cache,
                                            grt_addr_t block_tables, uint32_t max_blocks_per_seq,
                                            grt_addr_t seq_lens,
                                            uint32_t page_size, uint32_t max_num_pages,
                                            grt_addr_t out_packed,
                                            uint32_t derive_q_start,
                                            uint32_t kv_format,
                                            grt_addr_t k_scale_cache, grt_addr_t v_scale_cache,
                                            size_t* out_sram_bytes);

int32_t grt_op_sparse_kv_attention_sram(grt_context_t* ctx,
                                        grt_addr_t q,
                                        grt_addr_t k_cache_a, grt_addr_t indices_a, grt_addr_t lengths_a,
                                        grt_addr_t k_cache_b, grt_addr_t indices_b, grt_addr_t lengths_b,
                                        grt_addr_t attn_sink, grt_addr_t out,
                                        uint32_t num_tokens, uint32_t num_q_heads, uint32_t head_dim,
                                        uint32_t num_slots_a, uint32_t k_a,
                                        uint32_t num_slots_b, uint32_t k_b,
                                        float scale, grt_addr_t out_lse,
                                        uint32_t kv_format,
                                        grt_addr_t k_scale_a, grt_addr_t k_scale_b,
                                        size_t* out_sram_bytes);

int32_t grt_op_sliding_window_attention_sram(grt_context_t* ctx,
                                             grt_addr_t q, grt_addr_t k_cache, grt_addr_t kv_slots,
                                             const uint32_t* cu_seqlens_q,
                                             const uint32_t* cu_seqlens_kv,
                                             uint32_t batch_size,
                                             grt_addr_t attn_sink, grt_addr_t out, grt_addr_t out_lse,
                                             uint32_t num_tokens, uint32_t num_q_heads,
                                             uint32_t head_dim, uint32_t num_slots,
                                             uint32_t total_kv, uint32_t window_size,
                                             float scale, uint32_t kv_format,
                                             grt_addr_t k_scale,
                                             size_t* out_sram_bytes);

int32_t grt_op_merge_attention_outputs(grt_context_t* ctx,
                                       grt_addr_t out_a, grt_addr_t lse_a,
                                       grt_addr_t out_b, grt_addr_t lse_b,
                                       grt_addr_t out, uint32_t rows, uint32_t head_dim);

int32_t grt_op_weighted_relu_reduce(grt_context_t* ctx,
                                    grt_addr_t scores, grt_addr_t weights, grt_addr_t out,
                                    uint32_t rows, uint32_t num_heads, uint32_t width,
                                    uint32_t weights_dtype);

int32_t grt_op_gather_strided_2d(grt_context_t* ctx,
                                 grt_addr_t table, grt_addr_t row_ids, grt_addr_t col_ids,
                                 grt_addr_t row_lens, grt_addr_t out,
                                 uint32_t batch, uint32_t out_cols,
                                 uint32_t num_table_rows, uint32_t table_cols,
                                 uint32_t col_stride, uint32_t val_shift);

int32_t grt_op_paged_block_expand_2d(grt_context_t* ctx,
                                     grt_addr_t table, grt_addr_t row_ids,
                                     grt_addr_t blocks, grt_addr_t row_lens,
                                     grt_addr_t out_slots, grt_addr_t out_cols,
                                     grt_addr_t out_cand_lens,
                                     uint32_t batch, uint32_t k_blocks, uint32_t block_size,
                                     uint32_t max_cols, uint32_t num_table_rows,
                                     uint32_t table_cols, uint32_t col_stride,
                                     uint32_t val_shift, uint32_t page_size,
                                     int32_t invalid_col_val);

int32_t grt_op_gather_sort_pairs_i32(grt_context_t* ctx,
                                     grt_addr_t keys, grt_addr_t vals, grt_addr_t picks,
                                     grt_addr_t out_vals, grt_addr_t out_keys,
                                     uint32_t batch, uint32_t in_width, uint32_t k,
                                     int32_t invalid_key,
                                     size_t* out_sram_bytes);

int32_t grt_op_paged_weighted_score_topk(grt_context_t* ctx,
                                         grt_addr_t q, grt_addr_t weights, grt_addr_t k_pool,
                                         grt_addr_t slot_table, grt_addr_t req_rows,
                                         grt_addr_t row_lens,
                                         grt_addr_t out_topk_vals, grt_addr_t out_topk_idx,
                                         grt_addr_t out_block_max,
                                         uint32_t batch, uint32_t num_heads, uint32_t head_dim,
                                         uint32_t num_pool_rows, uint32_t max_cols, uint32_t k,
                                         uint32_t weights_dtype,
                                         uint32_t num_table_rows, uint32_t table_cols,
                                         uint32_t slot_stride, uint32_t slot_shift,
                                         uint32_t block_size, uint32_t kv_format,
                                         grt_addr_t k_scale_pool,
                                         size_t* out_sram_bytes);

typedef struct grt_causal_conv1d_cfg_t {
  uint32_t dim;
  uint32_t width;
  uint32_t state_len;
  uint32_t num_slots;
  uint32_t apply_silu;
  int32_t pad_slot_id;
  uint32_t weight_dtype;  // grt_dtype_t (FP32 or BF16)
} grt_causal_conv1d_cfg_t;

int32_t grt_op_causal_conv1d_prefill(grt_context_t* ctx,
                                     const grt_causal_conv1d_cfg_t* cfg,
                                     grt_addr_t x, grt_addr_t weight, grt_addr_t bias,
                                     grt_addr_t query_start_loc, grt_addr_t cache_indices,
                                     grt_addr_t has_initial_state,
                                     grt_addr_t conv_state, grt_addr_t out,
                                     uint32_t num_tokens, uint32_t batch_size,
                                     uint32_t x_row_stride);

int32_t grt_op_causal_conv1d_update(grt_context_t* ctx,
                                    const grt_causal_conv1d_cfg_t* cfg,
                                    grt_addr_t x, grt_addr_t weight, grt_addr_t bias,
                                    grt_addr_t state_indices,
                                    grt_addr_t conv_state, grt_addr_t out,
                                    uint32_t batch_size, uint32_t x_row_stride);

int32_t grt_op_causal_conv1d_verify(grt_context_t* ctx,
                                    const grt_causal_conv1d_cfg_t* cfg,
                                    grt_addr_t x, grt_addr_t weight, grt_addr_t bias,
                                    grt_addr_t state_indices,
                                    grt_addr_t conv_state, grt_addr_t inter_conv,
                                    grt_addr_t out, grt_addr_t parent_idx,
                                    uint32_t batch_size, uint32_t draft_tokens,
                                    uint32_t inter_slots, uint32_t x_row_stride);

typedef struct grt_delta_rule_cfg_t {
  uint32_t num_k_heads;
  uint32_t num_v_heads;
  uint32_t head_k_dim;
  uint32_t head_v_dim;
  uint32_t num_slots;
  uint32_t decay_mode;   // grt_delta_decay_mode_t
  uint32_t state_dtype;  // grt_dtype_t
  uint32_t l2_norm_qk;
  uint32_t has_q_scale;
  float q_scale;
  int32_t pad_slot_id;
} grt_delta_rule_cfg_t;

int32_t grt_op_delta_rule_prepare_gates(grt_context_t* ctx,
                                        grt_addr_t a_raw, grt_addr_t b_raw,
                                        grt_addr_t a_log, grt_addr_t dt_bias,
                                        grt_addr_t out_log_decay, grt_addr_t out_beta,
                                        uint32_t num_tokens, uint32_t num_v_heads,
                                        uint32_t raw_dtype, uint32_t param_dtype,
                                        uint32_t a_row_stride, uint32_t b_row_stride);

int32_t grt_op_delta_rule_recurrent(grt_context_t* ctx,
                                    const grt_delta_rule_cfg_t* cfg,
                                    grt_addr_t q, grt_addr_t k, grt_addr_t v,
                                    grt_addr_t log_decay, grt_addr_t beta,
                                    grt_addr_t query_start_loc, grt_addr_t cache_indices,
                                    grt_addr_t has_initial_state,
                                    grt_addr_t ssm_state, grt_addr_t out,
                                    uint32_t num_tokens, uint32_t batch_size,
                                    uint32_t q_tok_stride, uint32_t k_tok_stride,
                                    uint32_t v_tok_stride);

int32_t grt_op_delta_rule_prefill_wy(grt_context_t* ctx,
                                     const grt_delta_rule_cfg_t* cfg,
                                     grt_addr_t q, grt_addr_t k, grt_addr_t v,
                                     grt_addr_t log_decay, grt_addr_t beta,
                                     grt_addr_t query_start_loc, grt_addr_t cache_indices,
                                     grt_addr_t has_initial_state,
                                     grt_addr_t ssm_state, grt_addr_t out,
                                     uint32_t num_tokens, uint32_t batch_size,
                                     uint32_t q_tok_stride, uint32_t k_tok_stride,
                                     uint32_t v_tok_stride,
                                     size_t* out_sram_bytes);

int32_t grt_op_delta_rule_verify(grt_context_t* ctx,
                                 const grt_delta_rule_cfg_t* cfg,
                                 grt_addr_t q, grt_addr_t k, grt_addr_t v,
                                 grt_addr_t log_decay, grt_addr_t beta,
                                 grt_addr_t cache_indices,
                                 grt_addr_t ssm_state, grt_addr_t inter_ssm,
                                 grt_addr_t out, grt_addr_t parent_idx,
                                 uint32_t batch_size, uint32_t draft_tokens,
                                 uint32_t inter_slots,
                                 uint32_t q_tok_stride, uint32_t k_tok_stride,
                                 uint32_t v_tok_stride);

int32_t grt_op_state_pool_spec_commit(grt_context_t* ctx,
                                      grt_addr_t dst_pool, grt_addr_t src_inter,
                                      grt_addr_t dst_slots, grt_addr_t src_steps,
                                      grt_addr_t track_dst_slots, grt_addr_t track_src_steps,
                                      uint32_t num_layers, uint32_t dst_num_slots,
                                      uint32_t inter_num_slots, uint32_t draft_tokens,
                                      uint32_t state_bytes, uint32_t batch_size,
                                      int32_t pad_slot_id);

int32_t grt_op_stream_mix_combine(grt_context_t* ctx,
                                  grt_addr_t x, grt_addr_t weights, grt_addr_t out,
                                  uint32_t num_tokens, uint32_t num_streams, uint32_t hidden_dim);

int32_t grt_op_stream_mix_post(grt_context_t* ctx,
                               grt_addr_t y, grt_addr_t residual,
                               grt_addr_t post_weights, grt_addr_t comb_matrix,
                               grt_addr_t out,
                               uint32_t num_tokens, uint32_t num_streams, uint32_t hidden_dim);

int32_t grt_op_stream_mix_sinkhorn(grt_context_t* ctx,
                                   grt_addr_t mixes, grt_addr_t scale, grt_addr_t base,
                                   grt_addr_t out_pre, grt_addr_t out_post, grt_addr_t out_comb,
                                   uint32_t num_tokens, uint32_t num_streams,
                                   uint32_t sinkhorn_iters, float eps);

int32_t grt_op_stream_mix_stats(grt_context_t* ctx,
                                grt_addr_t x_bf16, grt_addr_t proj_weight_f32,
                                grt_addr_t scale_f32, grt_addr_t base_f32,
                                grt_addr_t out_pre, grt_addr_t out_post, grt_addr_t out_comb,
                                uint32_t num_tokens, uint32_t num_streams, uint32_t hidden_dim,
                                uint32_t sinkhorn_iters, float rms_eps, float eps,
                                size_t* out_sram_bytes);

int32_t grt_op_apply_vocab_bitmask(grt_context_t* ctx,
                                   grt_addr_t logits_in, grt_addr_t bitmask, grt_addr_t logits_out,
                                   uint32_t rows, uint32_t vocab_size,
                                   uint32_t mask_words, uint32_t active_cols,
                                   uint32_t mask_tail, uint32_t dtype);

int32_t grt_op_sample_vocab(grt_context_t* ctx,
                            grt_addr_t logits, grt_addr_t temperatures, grt_addr_t top_ps,
                            grt_addr_t top_ks, grt_addr_t min_ps, grt_addr_t seeds,
                            grt_addr_t out_ids,
                            uint32_t rows, uint32_t vocab_size,
                            uint32_t dtype, uint32_t nan_to_neg_inf,
                            grt_addr_t out_chosen_logit, grt_addr_t out_logsumexp,
                            uint32_t logprob_unscaled);

int32_t grt_op_top_k_renorm_prob(grt_context_t* ctx,
                                 grt_addr_t probs_in, grt_addr_t top_ks, grt_addr_t probs_out,
                                 uint32_t rows, uint32_t vocab_size, uint32_t dtype);

int32_t grt_op_top_p_renorm_prob(grt_context_t* ctx,
                                 grt_addr_t probs_in, grt_addr_t top_ps, grt_addr_t probs_out,
                                 uint32_t rows, uint32_t vocab_size, uint32_t dtype);

int32_t grt_op_build_verify_tree(grt_context_t* ctx,
                                 grt_addr_t top_scores_index, grt_addr_t parent_list,
                                 grt_addr_t seq_lens,
                                 grt_addr_t out_positions, grt_addr_t out_retrieve_index,
                                 grt_addr_t out_retrieve_next, grt_addr_t out_retrieve_sib,
                                 grt_addr_t out_tree_mask,
                                 uint32_t batch_size, uint32_t topk, uint32_t spec_steps,
                                 uint32_t num_verify_tokens, uint32_t parent_len);

int32_t grt_op_verify_tree_greedy(grt_context_t* ctx,
                                  grt_addr_t candidates, grt_addr_t retrieve_index,
                                  grt_addr_t retrieve_next_token, grt_addr_t retrieve_next_sib,
                                  grt_addr_t target_predict,
                                  grt_addr_t out_predicts, grt_addr_t out_accept_index,
                                  grt_addr_t out_accept_num,
                                  uint32_t batch_size, uint32_t num_verify_tokens,
                                  uint32_t max_accept);

// Explicit uniform_cols entry (supports compact [bs, k-1] chain rejection).
int32_t grt_op_verify_tree_sample_v2(grt_context_t* ctx,
                                     grt_addr_t candidates, grt_addr_t retrieve_index,
                                     grt_addr_t retrieve_next_token, grt_addr_t retrieve_next_sib,
                                     grt_addr_t uniform_samples, grt_addr_t final_uniform,
                                     grt_addr_t target_probs, grt_addr_t draft_probs,
                                     grt_addr_t out_predicts, grt_addr_t out_accept_index,
                                     grt_addr_t out_accept_num,
                                     uint32_t batch_size, uint32_t num_verify_tokens,
                                     uint32_t max_accept, uint32_t vocab_size,
                                     uint32_t uniform_cols, uint32_t draft_cols,
                                     float threshold_single, float threshold_acc,
                                     uint32_t use_rejection);

// Block-wise FP4 (E2M1, RTNE) fake quantization:
//   scale_mode: 0 = UE8M0 per-32 (num_elems % 32 == 0), 1 = E4M3FN per-16 (num_elems % 16 == 0).
int32_t grt_op_fp4_fake_quant(grt_context_t* ctx,
                              grt_addr_t src, grt_addr_t dst,
                              uint32_t num_elems, uint32_t dtype,
                              uint32_t scale_mode);

// Fused 2D checked index flatten:
//   out[r, c] = (valid0 && valid1) ? (w0 * size1 + w1) : -1  (INT32).
//   mode0/mode1: 0=full [rows, cols], 1=col-bcast [rows, 1], 2=row-bcast [1, cols], 3=scalar [1, 1].
int32_t grt_op_flatten_2d_checked(grt_context_t* ctx,
                                  grt_addr_t idx0, grt_addr_t idx1, grt_addr_t out,
                                  uint32_t rows, uint32_t cols,
                                  uint32_t size0, uint32_t size1,
                                  uint32_t i0_wide, uint32_t i1_wide,
                                  uint32_t mode0, uint32_t mode1);

// Fused logits + optional bias + optional Philox4x32-10 Gumbel-max / argmax partial & finish.
int32_t grt_op_logits_bias_sample_partial(grt_context_t* ctx,
                                          grt_addr_t base_logits, grt_addr_t bias,
                                          grt_addr_t temperatures, grt_addr_t offset_buf,
                                          grt_addr_t logits_out, grt_addr_t partials,
                                          uint32_t rows, uint32_t width, uint32_t padded,
                                          uint32_t vocab_start, uint32_t parts,
                                          uint64_t key, uint32_t step,
                                          uint32_t base_dtype, uint32_t bias_dtype,
                                          uint32_t step_dtype,
                                          uint32_t has_bias, uint32_t store_logits,
                                          uint32_t do_select, uint32_t sample_enabled);

int32_t grt_op_logits_bias_sample_finish(grt_context_t* ctx,
                                         grt_addr_t gathered, grt_addr_t result,
                                         uint32_t rows, uint32_t parts, uint32_t world);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // GAUDIRT_C_OPS_H_
