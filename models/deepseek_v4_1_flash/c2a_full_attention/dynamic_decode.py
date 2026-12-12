# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""普通布局下的动态行数路径，沿用按列分开的权重和 FP32 残差。"""

import pypto.language as pl
from config import FLASH as M, T_DYN, B_DYN, TABLE_DYN, Q_START_DYN
from compressor import c2a_compressor_project
from c2a_full_attention.compressed_rows import c2a_compressor_publish_layout
from c2a_full_attention.hc_fp32 import hc_head_norm, hc_project, hc_sinkhorn
from qkv_proj_rope import (
    DECODE_Q_M_TILE, DECODE_QA_N_TILE, DECODE_QA_K_TILE, qkv_quant, qa_proj, q_norm_quant, kv_proj, window_publish,
)
from c2a_full_attention.qb_columns import qb_proj
from c2a_full_attention.output_nz import (
    DECODE_O_M_TILE, O_A_K_TILE, O_A_N_TILE, O_B_K_TILE, O_B_N_TILE, O_PROJ_MAX_WORKERS,
    o_proj_a_mxfp8, o_proj_b_mxfp8_hc_post,
)
from c2a_full_attention.sparse_tiles import gather_sparse_attention_mxfp8_layout
from lightning_indexer import prepare_score_metadata
from c2a_full_attention.packed_index import decode_c2a_indexer

LOCAL_H = M.num_attention_heads
LOCAL_O_GROUPS = M.o_groups
LOCAL_O_WIDTH = M.o_groups * M.o_lora_rank
D = M.hidden_size
HEAD_DIM = M.head_dim
ROPE_DIM = M.qk_rope_head_dim
Q_LORA = M.q_lora_rank
O_LORA = M.o_lora_rank
O_GROUP_IN = M.num_attention_heads * M.head_dim // M.o_groups
HC_MULT = M.hc_mult
HC_DIM = M.hc_dim
MIX_HC = M.mix_hc
INDEX_H = M.index_n_heads
INDEX_DIM = M.index_head_dim
INDEX_TOPK = M.index_topk
MX_GROUP = M.weight_block_size[0]


@pl.jit.inline(auto_scope=False)
def _project_c2a_qkv(
    payload: pl.Tensor, scales: pl.Tensor, wq_a: pl.Tensor, wq_a_scale: pl.Tensor,
    q_norm_weight: pl.Tensor, wq_b: pl.Tensor, wq_b_scale: pl.Tensor,
    wkv: pl.Tensor, wkv_scale: pl.Tensor, cosine: pl.Tensor, sine: pl.Tensor,
    qr: pl.Tensor, query: pl.Tensor, kv: pl.Tensor, qb_payload: pl.Tensor, qb_scales: pl.Tensor,
    active: pl.Scalar[pl.INT32], q_m: pl.constexpr, qa_n: pl.constexpr, qa_k: pl.constexpr,
    kv_m: pl.constexpr,
):
    padded_rows = pl.tensor.dim(payload, 0)
    projected = pl.create_tensor([padded_rows, Q_LORA], dtype=pl.BF16)
    projected = qa_proj(payload, wq_a, scales, wq_a_scale, projected, active, 32, q_m, qa_n, qa_k)
    q_norm_quant(projected, q_norm_weight, qr, qb_payload, qb_scales, active)
    qb_proj(qb_payload, wq_b, qb_scales, wq_b_scale, query, cosine, sine,
            active, LOCAL_H * HEAD_DIM, 0, q_m, 256, 128, 32)
    kv_proj(payload, scales, wkv, wkv_scale, kv, active,
            m_tile=kv_m, n_tile=64, k_tile=256, max_workers=32, prefetch_four_panels=True)


@pl.jit.inline(auto_scope=False)
def _project_c2a_output(
    attn_payload: pl.Tensor, attn_scales: pl.Tensor, wo_a: pl.Tensor, wo_a_scale: pl.Tensor,
    wo_b: pl.Tensor, wo_b_scale: pl.Tensor, x_hc: pl.Tensor, post_mix: pl.Tensor,
    residual_mix: pl.Tensor, output: pl.Tensor, tokens: pl.Scalar[pl.INDEX],
    num_tokens: pl.Scalar[pl.INT32], padded_rows: pl.Scalar[pl.INDEX], tile_m: pl.constexpr,
):
    oa_payload, oa_scales = o_proj_a_mxfp8(
        attn_payload, attn_scales, wo_a, wo_a_scale, tokens, num_tokens, padded_rows,
        tile_m, O_A_N_TILE, O_A_K_TILE, tile_m, O_PROJ_MAX_WORKERS,
    )
    o_proj_b_mxfp8_hc_post(
        oa_payload, oa_scales, wo_b, wo_b_scale, x_hc, post_mix, residual_mix, output,
        tile_m, O_B_N_TILE, O_B_K_TILE, O_PROJ_MAX_WORKERS,
    )
    return output


@pl.jit.inline(auto_scope=False)
def decode_c2a_full(
    x_hc: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[D], pl.BF16],
    wq_a: pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[D // MX_GROUP, Q_LORA], pl.FP8E8M0, pl.MX_B_NN],
    q_norm_weight: pl.Tensor[[Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[Q_LORA // MX_GROUP, LOCAL_H * HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN],
    wkv: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[D // MX_GROUP, HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN],
    kv_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN // 32, O_LORA], pl.FP8E8M0],
    wo_b: pl.Tensor[[LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // MX_GROUP, D], pl.FP8E8M0, pl.MX_B_NN],
    rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[T_DYN], pl.INT64],
    window_indices: pl.Tensor[[T_DYN, 128], pl.INT32],
    window_cache: pl.Tensor,
    compressed_cache: pl.Tensor,
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    compressed_lens: pl.Tensor[[T_DYN], pl.INT32],
    index_cache: pl.Tensor,
    index_cache_scale: pl.Tensor,
    index_block_table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    compressed_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    compressor_wgate: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    state_cache: pl.Tensor,
    compressor_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN],
    index_wq_b_scale: pl.Tensor[[Q_LORA // MX_GROUP, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN],
    index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ],
    topk_indices: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    output: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    next_pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    num_tokens: pl.Scalar[pl.INT32],
    deepinfer_cache: pl.constexpr = False,
):
    metadata = prepare_score_metadata(token_to_req_indices, compressed_lens, num_tokens)
    tokens = pl.tensor.dim(x_hc, 0)
    x_norm = pl.create_tensor([tokens, D], dtype=pl.BF16)
    hc_head_norm(x_hc, pre_mix, attn_norm_weight, x_norm, worker_limit=64)
    inv_rms, partials = hc_project(x_hc, hc_attn_fn, rms_worker_limit=64)
    post_mix = pl.create_tensor([tokens, HC_MULT], dtype=pl.FP32)
    residual_mix = pl.create_tensor([tokens, HC_MULT, HC_MULT], dtype=pl.FP32)
    hc_sinkhorn(inv_rms, partials, hc_attn_scale, hc_attn_base, next_pre_mix, post_mix, residual_mix)
    qr = pl.create_tensor([tokens, Q_LORA], dtype=pl.BF16)
    query = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    kv_projection = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
    proj_payload, proj_scales, padded_rows = qkv_quant(x_norm, num_tokens, row_tile=DECODE_Q_M_TILE)
    qb_payload = pl.create_tensor([padded_rows, Q_LORA], dtype=pl.FP8E4M3FN)
    qb_scales = pl.create_tensor([1, padded_rows * (Q_LORA // MX_GROUP)], dtype=pl.FP8E8M0)
    # 16 个请求各有 6 个当前 token，一块覆盖完整的 M 维，权重只扫一遍。
    if deepinfer_cache and tokens == 96:
        _project_c2a_qkv(
            proj_payload, proj_scales, wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
            wkv, wkv_scale, rope_cos, rope_sin, qr, query, kv_projection, qb_payload, qb_scales,
            num_tokens, 96, 64, 128, 96,
        )
    else:
        _project_c2a_qkv(
            proj_payload, proj_scales, wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
            wkv, wkv_scale, rope_cos, rope_sin, qr, query, kv_projection, qb_payload, qb_scales,
            num_tokens, DECODE_Q_M_TILE, DECODE_QA_N_TILE, DECODE_QA_K_TILE, 80,
        )
    window_publish(
        kv_projection, kv_norm_weight, rope_cos, rope_sin,
        window_slots, window_cache,
        num_tokens,
    )

    compressor_kv = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.FP32)
    compressor_score = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.FP32)
    c2a_compressor_project(
        x_norm, compressor_wkv, compressor_wgate, compressor_kv, compressor_score, num_tokens,
        n_tile=64, weight_cache=pl.CachePolicy.NOT_ALLOC_KEEP,
    )
    latent = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
    c2a_compressor_publish_layout(
        compressor_kv, compressor_score, query_start_loc, position_ids, token_to_req_indices,
        state_block_table, state_cache, compressor_norm_weight, latent, num_tokens,
        compressed_rope_cos, compressed_rope_sin, compressed_slots, compressed_cache, partition="request",
        deepinfer_cache=deepinfer_cache,
    )

    decode_c2a_indexer(
        x_norm, qb_payload, qb_scales, latent, index_wk, index_norm_weight, index_wq_b, index_wq_b_scale,
        index_weights_proj, rope_cos, rope_sin, compressed_rope_cos, compressed_rope_sin,
        compressed_slots, index_cache, index_cache_scale, index_block_table, token_to_req_indices,
        compressed_lens, metadata, topk_indices, num_tokens, packed_pages=deepinfer_cache,
    )

    attn_rows = (tokens + DECODE_O_M_TILE - 1) // DECODE_O_M_TILE * DECODE_O_M_TILE
    if deepinfer_cache and tokens == 96:
        attn_rows = tokens
    attn_payload = pl.create_tensor([attn_rows, LOCAL_H * HEAD_DIM], dtype=pl.FP8E4M3FN)
    attn_scales = pl.create_tensor([attn_rows, LOCAL_H * (HEAD_DIM // 32)], dtype=pl.FP8E8M0)
    gather_sparse_attention_mxfp8_layout(
        query, window_indices, window_cache, topk_indices, compressed_cache,
        attn_sink, attn_payload, attn_scales, rope_cos, rope_sin, attn_rows, num_tokens, compressed_keys=INDEX_TOPK,
        deepinfer_cache=deepinfer_cache,
    )
    if deepinfer_cache and tokens == 96:
        _project_c2a_output(
            attn_payload, attn_scales, wo_a, wo_a_scale, wo_b, wo_b_scale, x_hc, post_mix,
            residual_mix, output, tokens, num_tokens, attn_rows, 96,
        )
    else:
        _project_c2a_output(
            attn_payload, attn_scales, wo_a, wo_a_scale, wo_b, wo_b_scale, x_hc, post_mix,
            residual_mix, output, tokens, num_tokens, attn_rows, DECODE_O_M_TILE,
        )
    return output, next_pre_mix
