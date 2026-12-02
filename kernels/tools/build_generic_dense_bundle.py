"""Build the generic dense TPC kernels as one Synapse provider."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


def verify_tpc_abi(obj, source, expected):
    # Tensor arguments determine TPC descriptor slots. An ELF and Glue with
    # different input counts write through unbound slots; verify both the
    # embedded source and the declared contract for the particular kernel.
    with tempfile.TemporaryDirectory() as temp:
        embedded = Path(temp) / "source.c"
        copied = Path(temp) / "object.o"
        subprocess.run(["objcopy", "--dump-section", f".source={embedded}", str(obj), str(copied)],
                       check=True)
        data = embedded.read_bytes()
    if data != source.read_bytes():
        raise RuntimeError("TPC object does not contain the requested source")
    match = re.search(rb"\bvoid\s+main\s*\((.*?)\)\s*\{", data, re.DOTALL)
    args = [b" ".join(arg.split()) for arg in match.group(1).split(b",")] if match else []
    if args != expected:
        raise RuntimeError("TPC ELF tensor arguments do not match its Glue contract")


def _newest_mtime(paths):
    newest = 0.0
    for p in paths:
        if p.exists():
            mt = p.stat().st_mtime
            if mt > newest:
                newest = mt
    return newest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None,
                        help="Output path for libgaudi_kernels_bundle.so (default: <output-dir>/libgaudi_kernels_bundle.so)")
    parser.add_argument("--tpc-clang", default=shutil.which("tpc-clang") or "/opt/habanalabs/bin/tpc-clang")
    parser.add_argument("--glue-include", default="/usr/include/habanalabs")
    parser.add_argument("--jobs", type=int, default=min(16, os.cpu_count() or 4))
    args = parser.parse_args()
    script_path = Path(__file__).resolve()
    root = script_path.parents[1]
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    bundle_out = args.output.resolve() if args.output else (out / "libgaudi_kernels_bundle.so")
    bundle_out.parent.mkdir(parents=True, exist_ok=True)

    tpc_headers_mtime = _newest_mtime([script_path, *(root / "csrc/tpc").rglob("*.h")])
    host_sources_mtime = _newest_mtime([script_path, *(root / "csrc/host").rglob("*")])

    kernel_specs = (("add_bf16", "generic_dense/add_bf16.c"),
                         ("hc_split_sinkhorn_f32", "generic_dense/hc_split_sinkhorn_f32.c"),
                         ("hc_pre_bf16", "generic_dense/hc_pre_bf16.c"),
                         ("hc_post_bf16", "generic_dense/hc_post_bf16.c"),
                         ("mhc_ms_bf16", "generic_dense/mhc_ms_bf16.c"),
                         ("mhc_sinkhorn_f32", "generic_dense/mhc_sinkhorn_f32.c"),
                         ("mhc_collapse_bf16", "generic_dense/mhc_collapse_bf16.c"),
                         ("mhc_post_bf16", "generic_dense/mhc_post_bf16.c"),
                         ("engram_gate_bf16", "generic_dense/engram_gate_bf16.c"),
                         ("fused_add_rms_norm_bf16", "generic_dense/fused_add_rms_norm_bf16.c"),
                         ("rms_norm_bf16", "generic_dense/rms_norm_bf16.c"),
                         ("silu_and_mul_bf16", "generic_dense/silu_and_mul_bf16.c"),
                         ("kv_store_head_major_bf16", "generic_dense/kv_store_head_major_bf16.c"),
                         ("kv_store_head_major64_bf16", "generic_dense/kv_store_head_major64_bf16.c"),
                         ("kv_store_head_major256_bf16", "generic_dense/kv_store_head_major256_bf16.c"),
                         ("kv_gather_3d_bf16", "generic_dense/kv_gather_3d_bf16.c"),
                         ("attn_batched_decode_softmax_bf16", "generic_dense/attn_batched_decode_softmax_bf16.c"),
                         ("rotary_bf16", "generic_dense/rotary_bf16.c"),
                         ("rotary_pos_bf16", "generic_dense/rotary_pos_bf16.c"),
                         ("ewise_unary_bf16", "generic_dense/ewise_unary.c"),
                         ("ewise_unary_f32", "generic_dense/ewise_unary.c"),
                         ("gelu_and_mul_bf16", "generic_dense/gelu_and_mul_bf16.c"),
                         ("sample_vocab_bf16", "generic_dense/sample_vocab.c"),
                         ("sample_vocab_f32", "generic_dense/sample_vocab.c"),
                         ("sample_vocab_mark_bf16", "generic_dense/sample_vocab_mark.c"),
                         ("sample_vocab_mark_f32", "generic_dense/sample_vocab_mark.c"),
                         ("sample_vocab_finish_bf16", "generic_dense/sample_vocab_finish.c"),
                         ("sample_vocab_finish_f32", "generic_dense/sample_vocab_finish.c"),
                         ("apply_vocab_bitmask_bf16", "generic_dense/apply_vocab_bitmask.c"),
                         ("apply_vocab_bitmask_f32", "generic_dense/apply_vocab_bitmask.c"),
                         ("rank_sum_bf16", "generic_dense/rank_sum.c"),
                         ("rank_sum_f32", "generic_dense/rank_sum.c"),
                         ("rank_sum_2d_bf16", "generic_dense/rank_sum_2d.c"),
                         ("rank_sum_2d_f32", "generic_dense/rank_sum_2d.c"),
                         ("paged_metadata_i32", "generic_dense/paged_metadata_i32.c"),
                         ("paged_alloc_i32", "generic_dense/paged_alloc_i32.c"),
                         ("paged_free_i32", "generic_dense/paged_free_i32.c"),
                         ("token_indices_i32", "generic_dense/token_indices_i32.c"),
                         ("cast_f32_to_bf16", "generic_dense/cast_f32_to_bf16.c"),
                         ("attn_tile_softmax_bf16", "generic_dense/attn_tile_softmax_bf16.c"),
                         ("attn_direct_softmax_bf16", "generic_dense/attn_direct_softmax_bf16.c"),
                         ("attn_sink_softmax_bf16", "generic_dense/attn_sink_softmax_bf16.c"),
                         ("window_keys_bf16", "generic_dense/window_keys_bf16.c"),
                         ("compressor_pool_f32", "generic_dense/compressor_pool_f32.c"),
                         ("compressor_index_i32", "generic_dense/compressor_index_i32.c"),
                         ("cache_write_rows_bf16", "generic_dense/cache_write_rows_bf16.c"),
                         ("packet_pack_bf16", "generic_dense/packet_pack_bf16.c"),
                         ("packet_unpack_bf16", "generic_dense/packet_unpack_bf16.c"),
                         ("packet_mask_router", "generic_dense/packet_mask_router.c"),
                         ("rope_last64_bf16", "generic_dense/rope_last64_bf16.c"),
                         ("index_rows_i32", "generic_dense/index_rows_i32.c"),
                         ("select_mask_i32", "generic_dense/select_mask_i32.c"),
                         ("topk_mark_bf16", "generic_dense/topk_mark_bf16.c"),
                         ("topk_emit_i32", "generic_dense/topk_emit_i32.c"),
                         ("topk_emit_base_i32", "generic_dense/topk_emit_base_i32.c"),
                         ("indexer_score_bf16", "generic_dense/indexer_score_bf16.c"),
                         ("attn_tile_indices_i32", "generic_dense/attn_tile_indices_i32.c"),
                         ("attn_decode_exp_f32", "generic_dense/attn_decode_exp_f32.c"),
                         ("attn_decode_normalize_bf16", "generic_dense/attn_decode_normalize_bf16.c"),
                         ("attn_online_merge_f32", "generic_dense/attn_online_merge_f32.c"),
                         ("attn_online_finalize_bf16", "generic_dense/attn_online_finalize_bf16.c"),
                         ("index_put_i64", "generic_dense/index_put_i64.c"),
                         ("gather_rows_u8", "generic_dense/gather_rows_u8.c"),
                         ("gather_rows_f32", "generic_dense/gather_rows_f32.c"),
                         ("argmax_parts_bf16", "generic_dense/argmax_parts_bf16.c"),
                         ("argmax_parts_f32", "generic_dense/argmax_parts_f32.c"),
                         ("argmax_finish_i32", "generic_dense/argmax_finish_i32.c"),
                         ("vocab_lse_parts_f32", "generic_dense/vocab_lse_parts_f32.c"),
                         ("vocab_lse_finish_f32", "generic_dense/vocab_lse_finish_f32.c"),
                         ("moe_router_topk_f32", "generic_dense/moe_router_topk.c"),
                         ("moe_router_topk_bf16", "generic_dense/moe_router_topk.c"),
                         ("mxfp4_dequant_bf16", "generic_dense/mxfp4_dequant_bf16.c"),
                         ("mxfp4_dequant_3d_lut_fp8", "generic_dense/mxfp4_dequant_3d_lut_fp8.c"),
                         ("mxfp4_col_exp_u8", "generic_dense/mxfp4_col_exp_u8.c"),
                         ("dequant_fp8_g32_bf16", "generic_dense/dequant_fp8_g32_bf16.c"),
                         ("moe_scale_act_quant_fp8", "generic_dense/moe_scale_act_quant_fp8.c"),
                         ("moe_final_acc_scaled_f32", "generic_dense/moe_final_acc_scaled.c"),
                         ("moe_final_acc_scaled_bf16", "generic_dense/moe_final_acc_scaled.c"),
                         ("fp8_row_quant_bf16", "generic_dense/fp8_row_quant_bf16.c"),
                         ("fp8_row_col_scale_bf16", "generic_dense/fp8_row_col_scale_bf16.c"),
                         ("fp8_row_col_scale_bias_bf16", "generic_dense/fp8_row_col_scale_bias_bf16.c"),
                         ("bf16_gather_3d", "generic_dense/bf16_gather_3d.c"),
                         ("fp8_gather_dequant_bf16", "generic_dense/fp8_gather_dequant_bf16.c"),
                         ("rms_norm_gated_bf16", "generic_dense/rms_norm_gated_bf16.c"),
                         ("rms_norm_gated_w32_bf16", "generic_dense/rms_norm_gated_bf16.c"),
                         ("causal_conv1d_update_bf16", "generic_dense/causal_conv1d_update_bf16.c"),
                         ("causal_conv1d_fn_bf16", "generic_dense/causal_conv1d_fn_bf16.c"),
                         ("gdn_recurrent_f32", "generic_dense/gdn_recurrent.c"),
                         ("gdn_recurrent_bf16", "generic_dense/gdn_recurrent.c"),
                         ("kda_recurrent_f32", "generic_dense/kda_recurrent.c"),
                         ("kda_recurrent_bf16", "generic_dense/kda_recurrent.c"),
                         ("gdn_wy_prep", "generic_dense/gdn_wy_prep.c"),
                         ("gdn_wy_prep_m", "generic_dense/gdn_wy_prep_m.c"),
                         ("gdn_wy_solve64", "generic_dense/gdn_wy_solve64.c"),
                         ("gdn_wy_scan_f32", "generic_dense/gdn_wy_scan.c"),
                         ("gdn_wy_scan_bf16", "generic_dense/gdn_wy_scan.c"),
                         ("moe_group_pairs_i32", "generic_dense/moe_group_pairs_i32.c"),
                         ("moe_stream_up_act_bf16", "generic_dense/moe_stream_up_act.c"),
                         ("moe_stream_up_act_fp8", "generic_dense/moe_stream_up_act.c"),
                         ("moe_stream_up_act_mxfp4_lut", "generic_dense/moe_stream_up_act_mxfp4_lut.c"),
                         ("moe_stream_down_acc_bf16", "generic_dense/moe_stream_down_acc.c"),
                         ("moe_stream_down_acc_fp8", "generic_dense/moe_stream_down_acc.c"),
                         ("moe_stream_down_acc_mxfp4_lut", "generic_dense/moe_stream_down_acc_mxfp4_lut.c"),
                         ("moe_group_acc_bf16", "generic_dense/moe_group_acc_bf16.c"),
                         ("moe_group_acc_f32", "generic_dense/moe_group_acc_bf16.c"),
                         ("moe_stripe_prepare_i32", "generic_dense/moe_stripe_prepare_i32.c"),
                         ("moe_tile_plan_i32", "generic_dense/moe_tile_plan_i32.c"),
                         ("moe_build_tables_i32", "generic_dense/moe_build_tables_i32.c"),
                         ("moe_final_acc_bf16", "generic_dense/moe_final_acc_bf16.c"),
                         ("mamba_slot_op_f32", "generic_dense/mamba_slot_op.c"),
                         ("mamba_slot_op_bf16", "generic_dense/mamba_slot_op.c"),
                         ("adaln_modulate_bf16", "generic_dense/adaln_modulate_bf16.c"),
                         ("gated_residual_add_bf16", "generic_dense/gated_residual_add_bf16.c"),
                         ("fp8_block_quant", "block_fp8_framework/activation_native.c"),
                         ("fp8_block_reduce", "block_fp8_framework/reduce_bias.c"),
                         ("act_qdq_fp8_g32_bf16", "generic_dense/act_qdq_fp8_g32_bf16.c"),
                         ("act_qdq_fp4_g32_bf16", "generic_dense/act_qdq_fp4_g32_bf16.c"),
                         ("act_qdq_fp4_g16_e4m3_bf16", "generic_dense/act_qdq_fp4_g16_e4m3_bf16.c"),
                         ("act_quant_fp8_fold", "generic_dense/act_quant_fp8_fold.c"),
                         ("scale_rows_cols_bf16", "generic_dense/scale_rows_cols_bf16.c"),
                         ("rope_tail_bf16", "generic_dense/rope_tail_bf16.c"),
                         ("swiglu_clamp_bf16", "generic_dense/swiglu_clamp_bf16.c"),
                         ("swiglu_oai_bf16", "generic_dense/swiglu_oai_bf16.c"),
                         ("fp8_act_row_scale", "block_fp8_framework/act_row_scale_f32.c"),
                         ("fp8_weight_blk_scale", "block_fp8_framework/weight_blk_scale_f32.c"),
                         ("fp8_quant_act_1k", "block_fp8_framework/quant_act_fp16_1k.c"),
                         ("fp8_dequant_weight_1k", "block_fp8_framework/dequant_weight_fp16_1k.c"),
                         ("fp8_epilogue", "block_fp8_framework/epilogue_bf16.c"),
                         ("fp8_epilogue_bias", "block_fp8_framework/epilogue_bias_bf16.c"))

    seen_names = set()
    for name, _ in kernel_specs:
        if name in seen_names:
            raise RuntimeError(f"duplicate kernel object name in bundle: {name}")
        seen_names.add(name)

    kv_prefix = [b"tensor key", b"tensor value", b"tensor locations", b"tensor metadata"]
    ewise_abi = [b"tensor input", b"tensor output", b"int op_code", b"float alpha", b"float beta"]
    sample_abi = [b"tensor logits", b"tensor temperatures", b"tensor top_ps", b"tensor top_ks",
                  b"tensor min_ps", b"tensor seeds", b"tensor output_ids",
                  b"int vocab_size", b"int nan_to_neg_inf"]
    sample_mark_abi = [b"tensor logits", b"tensor temperatures", b"tensor top_ps", b"tensor top_ks",
                       b"tensor min_ps", b"tensor slice_meta", b"tensor ge_bits", b"tensor ge_summary",
                       b"int vocab_size", b"int nan_to_neg_inf", b"int num_slices", b"int slice_tokens"]
    sample_finish_abi = [b"tensor logits", b"tensor temperatures", b"tensor top_ps", b"tensor top_ks",
                         b"tensor min_ps", b"tensor seeds", b"tensor slice_meta", b"tensor ge_bits",
                         b"tensor ge_summary", b"tensor output_ids",
                         b"int vocab_size", b"int nan_to_neg_inf", b"int num_slices", b"int slice_tokens"]
    bitmask_abi = [b"tensor logits_in", b"tensor bitmask", b"tensor logits_out",
                   b"int active_cols", b"int mask_tail", b"int num_workers"]
    rank_sum_abi = [b"tensor gathered", b"tensor dst", b"int world_size", b"int num_workers"]
    rank_sum_2d_abi = [b"tensor gathered", b"tensor row_count", b"tensor dst",
                       b"int world_size", b"int use_row_count", b"int num_workers"]
    packet_mask_router_abi = [b"tensor ids_in", b"tensor weights_in", b"tensor seq_slot",
                              b"tensor ids_out", b"tensor weights_out"]
    contracts = {
            "packet_pack_bf16": [b"tensor x", b"tensor ids", b"tensor weights", b"tensor packet"],
            "packet_unpack_bf16": [b"tensor packet", b"tensor x", b"tensor ids", b"tensor weights"],
            "packet_mask_router": packet_mask_router_abi,
            "hc_split_sinkhorn_f32": [b"tensor mixes_raw", b"tensor ms", b"tensor scale", b"tensor base",
                                      b"tensor pre", b"tensor post", b"tensor comb"],
            "hc_pre_bf16": [b"tensor x", b"tensor pre", b"tensor y", b"tensor ms"],
            "hc_post_bf16": [b"tensor x", b"tensor residual", b"tensor post", b"tensor comb", b"tensor out"],
            "mhc_ms_bf16": [b"tensor x", b"tensor ms"],
            "mhc_sinkhorn_f32": [b"tensor mixes_t", b"tensor ms", b"tensor scale", b"tensor base",
                                 b"tensor pre_t", b"tensor post_t", b"tensor comb_t",
                                 b"float rms_eps", b"float hc_pre_eps", b"float hc_sinkhorn_eps",
                                 b"float post_mult", b"int sinkhorn_iters"],
            "mhc_collapse_bf16": [b"tensor x", b"tensor pre_t", b"tensor y"],
            "mhc_post_bf16": [b"tensor x", b"tensor residual", b"tensor post", b"tensor comb", b"tensor out"],
            "engram_gate_bf16": [b"tensor streams", b"tensor kv", b"tensor product", b"tensor gate",
                                 b"tensor out", b"float epsilon", b"float clamp_value",
                                 b"float inv_sqrt_dim"],
            "kv_store_head_major_bf16": kv_prefix + [b"tensor old_pool", b"tensor pool"],
            "kv_store_head_major64_bf16": kv_prefix + [b"tensor old_pool", b"tensor pool"],
            "kv_store_head_major256_bf16": kv_prefix + [b"tensor old_pool", b"tensor pool"],
            "compressor_pool_f32": [b"tensor kv", b"tensor score", b"tensor seq_slot",
                                    b"tensor positions", b"tensor first_pos",
                                    b"tensor kv_state_in", b"tensor score_state_in",
                                    b"tensor kv_state_out", b"tensor score_state_out",
                                    b"tensor pooled", b"tensor emitted", b"tensor rope_pos",
                                    b"int ratio", b"int capacity"],
            "compressor_index_i32": [b"tensor positions", b"tensor seq_slot", b"tensor emitted",
                                     b"int capacity"],
            "cache_write_rows_bf16": [b"tensor src", b"tensor rows", b"tensor cache_in",
                                      b"tensor cache"],
            "rope_last64_bf16": [b"tensor input", b"tensor positions", b"tensor table",
                                 b"tensor output"],
            "index_rows_i32": [b"tensor positions", b"tensor seq_slot", b"tensor limits",
                               b"tensor base", b"tensor rows", b"int ratio", b"int capacity",
                               b"int bucket"],
            "topk_emit_base_i32": [b"tensor gt", b"tensor eq", b"tensor base", b"tensor out",
                                   b"int k", b"int offset"],
            "select_mask_i32": [b"tensor selection", b"tensor gather", b"tensor mask"],
            "rotary_pos_bf16": [b"tensor query", b"tensor key", b"tensor positions", b"tensor cache",
                                b"tensor query_out", b"tensor key_out",
                                b"int head_dim", b"int rotary_dim", b"int is_neox"],
            "ewise_unary_bf16": ewise_abi,
            "ewise_unary_f32": ewise_abi,
            "gelu_and_mul_bf16": [b"tensor input", b"tensor output", b"int approximate"],
            "sample_vocab_bf16": sample_abi,
            "sample_vocab_f32": sample_abi,
            "sample_vocab_mark_bf16": sample_mark_abi,
            "sample_vocab_mark_f32": sample_mark_abi,
            "sample_vocab_finish_bf16": sample_finish_abi,
            "sample_vocab_finish_f32": sample_finish_abi,
            "apply_vocab_bitmask_bf16": bitmask_abi,
            "apply_vocab_bitmask_f32": bitmask_abi,
            "rank_sum_bf16": rank_sum_abi,
            "rank_sum_f32": rank_sum_abi,
            "rank_sum_2d_bf16": rank_sum_2d_abi,
            "rank_sum_2d_f32": rank_sum_2d_abi,
            "paged_free_i32": [b"tensor indices", b"tensor metadata", b"tensor seen_bitset",
                               b"tensor pages", b"tensor result_count", b"int page_size"],
            "fp8_block_quant": [b"tensor input", b"tensor output", b"tensor scales"],
            "fp8_block_reduce": [b"tensor partial", b"tensor activation_scales", b"tensor weight_scales",
                                 b"tensor bias", b"tensor output"],
            "act_qdq_fp8_g32_bf16": [b"tensor input", b"tensor output"],
            "act_qdq_fp4_g32_bf16": [b"tensor input", b"tensor output"],
            "act_qdq_fp4_g16_e4m3_bf16": [b"tensor input", b"tensor output"],
            "act_quant_fp8_fold": [b"tensor input", b"tensor output", b"tensor scales"],
            "scale_rows_cols_bf16": [b"tensor input", b"tensor row_scales", b"tensor col_scales", b"tensor output"],
            "rope_tail_bf16": [b"tensor input", b"tensor positions", b"tensor table", b"tensor output", b"int inverse", b"int grouped", b"int rope_dim"],
            "swiglu_clamp_bf16": [b"tensor gate_up", b"tensor output", b"float limit"],
            "swiglu_oai_bf16": [b"tensor gate_up", b"tensor output", b"float alpha", b"float limit", b"float up_bias"],
            "fp8_act_row_scale": [b"tensor input", b"tensor row_scale", b"int tile_tag"],
            "fp8_weight_blk_scale": [b"tensor scales", b"tensor blk_scale", b"int tile_tag"],
            "fp8_quant_act_1k": [b"tensor input", b"tensor row_scale", b"tensor output",
                                 b"int col_offset", b"int tile_tag"],
            "fp8_dequant_weight_1k": [b"tensor input", b"tensor scales", b"tensor blk_scale",
                                      b"tensor output", b"int tile_tag"],
            "fp8_epilogue": [b"tensor c0", b"tensor row_scale", b"tensor blk_scale", b"tensor output"],
            "fp8_epilogue_bias": [b"tensor c0", b"tensor row_scale", b"tensor blk_scale",
                                  b"tensor bias", b"tensor output"],
            "moe_router_topk_f32": [b"tensor logits", b"tensor correction_bias", b"tensor topk_weights",
                                    b"tensor topk_ids", b"int top_k", b"int scoring_mode",
                                    b"int renormalize", b"int has_bias", b"float routed_scale"],
            "moe_router_topk_bf16": [b"tensor logits", b"tensor correction_bias", b"tensor topk_weights",
                                     b"tensor topk_ids", b"int top_k", b"int scoring_mode",
                                     b"int renormalize", b"int has_bias", b"float routed_scale"],
            "mxfp4_dequant_bf16": [b"tensor packed_w", b"tensor scales", b"tensor dst_bf16"],
            "mxfp4_dequant_3d_lut_fp8": [b"tensor packed_w", b"tensor scales", b"tensor lut",
                                         b"tensor tile_experts", b"tensor col_exp",
                                         b"tensor dst_fp8",
                                         b"int tile_offset", b"int tile_tag"],
            "mxfp4_col_exp_u8": [b"tensor scales", b"tensor col_exp"],
            "dequant_fp8_g32_bf16": [b"tensor weight_u8", b"tensor scales_u8", b"tensor dst_bf16"],
            "fp8_row_quant_bf16": [b"tensor x_bf16", b"tensor x_fp8", b"tensor x_row_scale",
                                   b"float max_val", b"float inv_max"],
            "fp8_row_col_scale_bf16": [b"tensor y_raw", b"tensor x_row_scale",
                                       b"tensor w_col_scale", b"tensor y_out"],
            "fp8_row_col_scale_bias_bf16": [b"tensor y_raw", b"tensor x_row_scale",
                                            b"tensor w_col_scale", b"tensor bias",
                                            b"tensor y_out"],
            "moe_scale_act_quant_fp8": [b"tensor h13_bf16", b"tensor x_row_scale",
                                        b"tensor pack_idx", b"tensor w13_col_exp",
                                        b"tensor tile_experts", b"tensor stripe_counts",
                                        b"tensor expert_tile_base", b"tensor act_fp8",
                                        b"tensor act_row_scale",
                                        b"int act_mode", b"float clamp_limit",
                                        b"int p_shift", b"int tile_offset"],
            "moe_final_acc_scaled_f32": [b"tensor mo_bf16", b"tensor act_row_scale",
                                         b"tensor w2_col_exp", b"tensor tile_experts",
                                         b"tensor src_rows", b"tensor topk_weights",
                                         b"tensor out_buf",
                                         b"int total_mme", b"int p_shift",
                                         b"int h_blocks_per_tile"],
            "moe_final_acc_scaled_bf16": [b"tensor mo_bf16", b"tensor act_row_scale",
                                          b"tensor w2_col_exp", b"tensor tile_experts",
                                          b"tensor src_rows", b"tensor topk_weights",
                                          b"tensor out_buf",
                                          b"int total_mme", b"int p_shift",
                                          b"int h_blocks_per_tile"],
            "gather_rows_u8": [b"tensor table", b"tensor indices", b"tensor output", b"int chunk"],
            "gather_rows_f32": [b"tensor table", b"tensor indices", b"tensor output"],
            "bf16_gather_3d": [b"tensor src_bf16", b"tensor tile_experts", b"tensor dst_bf16",
                               b"int tile_offset"],
            "kv_gather_3d_bf16": [b"tensor pool", b"tensor indices", b"tensor out"],
            "attn_batched_decode_softmax_bf16": [b"tensor scores", b"tensor valid_keys",
                                                 b"tensor probabilities", b"float scale",
                                                 b"float softcap"],
            "fp8_gather_dequant_bf16": [b"tensor weight_f8", b"tensor scales", b"tensor tile_experts",
                                        b"tensor dst_bf16", b"int tile_offset"],
            "rms_norm_gated_bf16": [b"tensor x", b"tensor gate", b"tensor gamma", b"tensor out",
                                    b"float epsilon", b"int gate_mode", b"int norm_before_gate"],
            "rms_norm_gated_w32_bf16": [b"tensor x", b"tensor gate", b"tensor gamma", b"tensor out",
                                        b"float epsilon", b"int gate_mode", b"int norm_before_gate"],
            "causal_conv1d_update_bf16": [b"tensor x", b"tensor weight_t", b"tensor bias",
                                          b"tensor state_indices", b"tensor state_in", b"tensor state_out",
                                          b"tensor out", b"int has_bias", b"int apply_silu", b"int pad_slot_id"],
            "causal_conv1d_fn_bf16": [b"tensor x", b"tensor weight_t", b"tensor bias",
                                      b"tensor query_start_loc", b"tensor cache_indices",
                                      b"tensor has_initial_state", b"tensor state_in", b"tensor state_out",
                                      b"tensor out", b"int batch_size", b"int has_bias",
                                      b"int apply_silu", b"int pad_slot_id", b"int num_workers"],
            "gdn_recurrent_f32": [b"tensor q", b"tensor k", b"tensor v", b"tensor a_or_g",
                                  b"tensor b_or_beta", b"tensor A_log", b"tensor dt_bias",
                                  b"tensor query_start_loc", b"tensor cache_indices",
                                  b"tensor has_initial_state", b"tensor ssm_in", b"tensor ssm_out",
                                  b"tensor out", b"int batch_size", b"int fuse_gating",
                                  b"int pad_slot_id", b"float q_scale", b"int b_stride"],
            "gdn_recurrent_bf16": [b"tensor q", b"tensor k", b"tensor v", b"tensor a_or_g",
                                   b"tensor b_or_beta", b"tensor A_log", b"tensor dt_bias",
                                   b"tensor query_start_loc", b"tensor cache_indices",
                                   b"tensor has_initial_state", b"tensor ssm_in", b"tensor ssm_out",
                                   b"tensor out", b"int batch_size", b"int fuse_gating",
                                   b"int pad_slot_id", b"float q_scale", b"int b_stride"],
            "kda_recurrent_f32": [b"tensor q", b"tensor k", b"tensor v", b"tensor a_or_g",
                                  b"tensor b_or_beta", b"tensor A_log", b"tensor dt_bias",
                                  b"tensor query_start_loc", b"tensor cache_indices",
                                  b"tensor has_initial_state", b"tensor ssm_in", b"tensor ssm_out",
                                  b"tensor out", b"int batch_size", b"int fuse_gating",
                                  b"int pad_slot_id", b"float q_scale", b"int b_stride",
                                  b"float lower_bound"],
            "kda_recurrent_bf16": [b"tensor q", b"tensor k", b"tensor v", b"tensor a_or_g",
                                   b"tensor b_or_beta", b"tensor A_log", b"tensor dt_bias",
                                   b"tensor query_start_loc", b"tensor cache_indices",
                                   b"tensor has_initial_state", b"tensor ssm_in", b"tensor ssm_out",
                                   b"tensor out", b"int batch_size", b"int fuse_gating",
                                   b"int pad_slot_id", b"float q_scale", b"int b_stride",
                                   b"float lower_bound"],
            "gdn_wy_prep": [b"tensor q", b"tensor k", b"tensor v", b"tensor a_or_g",
                            b"tensor b_or_beta", b"tensor A_log", b"tensor dt_bias",
                            b"tensor query_start_loc", b"tensor cache_indices",
                            b"tensor q_bf16", b"tensor k_bf16", b"tensor v_bf16",
                            b"tensor q_gamma", b"tensor k_tilde", b"tensor gate_meta",
                            b"tensor seq_meta", b"int batch_size", b"int fuse_gating",
                            b"int pad_slot_id", b"int num_slots", b"float q_scale"],
            "gdn_wy_prep_m": [b"tensor kkt_f32", b"tensor qkt_f32", b"tensor gate_meta",
                              b"tensor seq_meta", b"tensor m_strict", b"tensor a_causal"],
            "gdn_wy_solve64": [b"tensor m_strict", b"tensor gate_meta", b"tensor seq_meta",
                               b"tensor l_beta", b"tensor l_beta_g"],
            "gdn_wy_scan_f32": [b"tensor q_eff_f32", b"tensor w_f32", b"tensor k_tilde",
                                b"tensor u_f32", b"tensor o_intra_f32", b"tensor gate_meta",
                                b"tensor query_start_loc", b"tensor cache_indices",
                                b"tensor has_initial_state", b"tensor ssm_in",
                                b"tensor ssm_out", b"tensor out",
                                b"int batch_size", b"int pad_slot_id", b"int n_chunks"],
            "gdn_wy_scan_bf16": [b"tensor q_eff_f32", b"tensor w_f32", b"tensor k_tilde",
                                 b"tensor u_f32", b"tensor o_intra_f32", b"tensor gate_meta",
                                 b"tensor query_start_loc", b"tensor cache_indices",
                                 b"tensor has_initial_state", b"tensor ssm_in",
                                 b"tensor ssm_out", b"tensor out",
                                 b"int batch_size", b"int pad_slot_id", b"int n_chunks"],
            "moe_group_pairs_i32": [b"tensor topk_ids", b"tensor scratch", b"tensor group_meta",
                                    b"tensor pair_map", b"int local_begin", b"int local_experts",
                                    b"int max_cnt", b"int layout_mode"],
            "moe_stream_up_act_bf16": [b"tensor x", b"tensor w13", b"tensor w13_scale",
                                       b"tensor group_meta", b"tensor inter_act", b"int act_mode",
                                       b"float clamp_limit", b"int num_workers"],
            "moe_stream_up_act_fp8": [b"tensor x", b"tensor w13", b"tensor w13_scale",
                                      b"tensor group_meta", b"tensor inter_act", b"int act_mode",
                                      b"float clamp_limit", b"int num_workers"],
            "moe_stream_up_act_mxfp4_lut": [b"tensor x", b"tensor w13", b"tensor w13_scale",
                                            b"tensor lut", b"tensor group_meta",
                                            b"tensor topk_weights", b"tensor inter_act",
                                            b"int act_mode", b"float clamp_limit",
                                            b"int pre_weight", b"int num_workers",
                                            b"int step_g", b"int step_ib"],
            "moe_stream_down_acc_bf16": [b"tensor inter_act", b"tensor w2", b"tensor w2_scale",
                                         b"tensor group_meta", b"tensor topk_weights",
                                         b"tensor pair_out", b"int valid_inter", b"int num_workers"],
            "moe_stream_down_acc_fp8": [b"tensor inter_act", b"tensor w2", b"tensor w2_scale",
                                        b"tensor group_meta", b"tensor topk_weights",
                                        b"tensor pair_out", b"int valid_inter", b"int num_workers"],
            "moe_stream_down_acc_mxfp4_lut": [b"tensor inter_act", b"tensor w2", b"tensor w2_scale",
                                              b"tensor lut", b"tensor group_meta",
                                              b"tensor topk_weights", b"tensor pair_out",
                                              b"int valid_inter", b"int pre_weight",
                                              b"int num_workers", b"int step_g", b"int step_hb"],
            "moe_group_acc_bf16": [b"tensor pair_out", b"tensor pair_map", b"tensor out_buf",
                                   b"int h_blocks_per_tile"],
            "moe_group_acc_f32": [b"tensor pair_out", b"tensor pair_map", b"tensor out_buf",
                                  b"int h_blocks_per_tile"],
            "moe_stripe_prepare_i32": [b"tensor topk_ids", b"tensor stripe_counts",
                                       b"int local_begin", b"int local_experts",
                                       b"int num_stripes"],
            "moe_tile_plan_i32": [b"tensor stripe_counts", b"tensor expert_tile_base",
                                  b"tensor tile_experts", b"int local_experts", b"int p_cap",
                                  b"int num_stripes", b"int n_tiles"],
            "moe_build_tables_i32": [b"tensor topk_ids", b"tensor stripe_counts",
                                     b"tensor expert_tile_base", b"tensor pack_idx",
                                     b"tensor src_rows", b"int local_begin",
                                     b"int local_experts", b"int p_cap",
                                     b"int num_stripes", b"int n_tiles", b"int num_workers"],
            "moe_final_acc_bf16": [b"tensor mme_out", b"tensor src_rows", b"tensor topk_weights",
                                   b"tensor out_bf16", b"int active_mme_rows"],
            "mamba_slot_op_f32": [b"tensor indices", b"tensor staged_src", b"tensor state_in",
                                  b"tensor state_out", b"int valid_count", b"int mode",
                                  b"int parallel_layers"],
            "mamba_slot_op_bf16": [b"tensor indices", b"tensor staged_src", b"tensor state_in",
                                   b"tensor state_out", b"int valid_count", b"int mode",
                                   b"int parallel_layers"],
            "adaln_modulate_bf16": [b"tensor x", b"tensor mod_table", b"tensor adaln_idx",
                                    b"tensor gamma", b"tensor y", b"float epsilon",
                                    b"int shift_chunk", b"int scale_chunk", b"int has_gamma"],
            "gated_residual_add_bf16": [b"tensor residual", b"tensor sub", b"tensor mod_table",
                                        b"tensor adaln_idx", b"tensor out", b"int gate_chunk"],
    }

    flag_map = {
        "fp8_block_reduce": ["-DROWS=4", "-DOUTPUT_BF16=1"],
        "ewise_unary_bf16": ["-DEWISE_BF16"],
        "sample_vocab_bf16": ["-DSAMPLE_BF16"],
        "sample_vocab_mark_bf16": ["-DSAMPLE_BF16"],
        "sample_vocab_finish_bf16": ["-DSAMPLE_BF16"],
        "apply_vocab_bitmask_bf16": ["-DBITMASK_BF16"],
        "rank_sum_bf16": ["-DRANK_SUM_BF16"],
        "rank_sum_2d_bf16": ["-DRANK_SUM_BF16"],
        "moe_router_topk_bf16": ["-DMOE_TOPK_BF16"],
        "rms_norm_gated_w32_bf16": ["-DRMS_NORM_W_F32"],
        "gdn_recurrent_bf16": ["-DGDN_STATE_BF16"],
        "kda_recurrent_bf16": ["-DGDN_STATE_BF16"],
        "gdn_wy_scan_bf16": ["-DGDN_STATE_BF16"],
        "moe_stream_up_act_bf16": ["-DMOE_QUANT_MODE=0"],
        "moe_stream_down_acc_bf16": ["-DMOE_QUANT_MODE=0"],
        "moe_stream_up_act_fp8": ["-DMOE_QUANT_MODE=1"],
        "moe_stream_down_acc_fp8": ["-DMOE_QUANT_MODE=1"],
        "moe_group_acc_f32": ["-DMOE_ACC_F32"],
        "moe_final_acc_scaled_f32": ["-DMOE_ACC_F32"],
        "mamba_slot_op_bf16": ["-DSLOT_OP_BF16"],
    }

    def build_one(spec):
        name, source = spec
        src_path = root / f"csrc/tpc/{source}"
        tpc_obj = out / f"{name}.o"
        x86_obj = out / f"{name}_x86.o"
        req_mtime = max(src_path.stat().st_mtime, tpc_headers_mtime)
        if x86_obj.exists() and x86_obj.stat().st_mtime >= req_mtime:
            return (f"{name}_x86.o", False)
        flags = flag_map.get(name, [])
        subprocess.run([args.tpc_clang, "-O2", "-ffp-contract=off", "-mcpu=gaudi2",
                        "-fdebug-compilation-dir=.", "-fcoverage-compilation-dir=.",
                        "-c", *flags, str(src_path), "-o", f"{name}.o"],
                       cwd=out, check=True)
        if name in contracts:
            verify_tpc_abi(tpc_obj, src_path, contracts[name])
        subprocess.run(["objcopy", "-I", "binary", "-O", "elf64-x86-64", "-B", "i386:x86-64",
                        f"{name}.o", f"{name}_x86.o"], cwd=out, check=True)
        return (f"{name}_x86.o", True)

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        results = list(pool.map(build_one, kernel_specs))

    objects = [obj for obj, _ in results]
    rebuilt_count = sum(1 for _, rebuilt in results if rebuilt)
    objs_mtime = _newest_mtime(out / obj for obj in objects)
    need_link = (not bundle_out.exists() or
                 rebuilt_count > 0 or
                 bundle_out.stat().st_mtime < max(objs_mtime, host_sources_mtime))
    if need_link:
        tmp_so = bundle_out.with_suffix(".so.tmp")
        subprocess.run(["g++", "-O2", "-std=c++17", "-shared", "-fPIC", "-Wl,-z,defs",
                        "-Wl,-z,noexecstack", "-I" + args.glue_include,
                        str(root / "csrc/host/generic_dense_glue.cpp"), *objects,
                        "-o", str(tmp_so)], cwd=out, check=True)
        os.replace(tmp_so, bundle_out)
        print(f"[gaudi_kernels_bundle] compiled {rebuilt_count}/{len(objects)} kernels -> {bundle_out}")


if __name__ == "__main__":
    main()
