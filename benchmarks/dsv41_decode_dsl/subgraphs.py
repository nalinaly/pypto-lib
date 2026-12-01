# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import pypto.language as pl
from decode_c1a_reuse import (
    T_DYN,
    D,
    Q_LORA,
    LOCAL_H,
    HEAD_DIM,
    ROPE_DIM,
    ORI_BLOCKS_DYN,
    CMP_BLOCKS_DYN,
    CACHE_ROWS_DYN,
    WINDOW_CACHE_BYTES,
    COMPRESSED_CACHE_BYTES,
    INDEX_TOPK,
    qkv_quant,
    q_proj_rope,
    kv_proj,
    window_publish,
    gather_sparse_attention,
)
from config import STATE_CAPACITY, B_DYN, STATE_BLOCKS_DYN, Q_START_DYN
from engram import _engram_gate_unmasked
from compressor import c2a_compressor_project, c2a_compressor_publish


@pl.jit
def reuse_main(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    qa: pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN],
    qa_sc: pl.Tensor[[D // 32, Q_LORA], pl.FP8E8M0, pl.MX_B_NN],
    qnorm: pl.Tensor[[Q_LORA], pl.BF16],
    qb: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    qb_sc: pl.Tensor[[Q_LORA // 32, LOCAL_H * HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN],
    kv: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN],
    kv_sc: pl.Tensor[[D // 32, HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN],
    kvnorm: pl.Tensor[[HEAD_DIM], pl.BF16],
    cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    slots: pl.Tensor[[T_DYN], pl.INT64],
    wi: pl.Tensor[[T_DYN, 128], pl.INT32],
    window: pl.InOut[pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    ci: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    compressed: pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    sink: pl.Tensor[[LOCAL_H], pl.FP32],
    output: pl.Out[pl.Tensor[[T_DYN, LOCAL_H * HEAD_DIM], pl.BF16]],
    num_tokens: pl.Scalar[pl.INT32],
):
    compressed.bind_dynamic(1, CACHE_ROWS_DYN)
    tokens = pl.tensor.dim(x, 0)
    qr = pl.create_tensor([tokens, Q_LORA], dtype=pl.BF16)
    q = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    kp = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
    payload, scales, pad = qkv_quant(x, num_tokens, row_tile=80)
    q_proj_rope(
        payload,
        scales,
        qa,
        qa_sc,
        qnorm,
        qb,
        qb_sc,
        cos,
        sin,
        qr,
        q,
        num_tokens,
        qa_worker_limit=32,
        qb_worker_limit=32,
        padded_rows=pad,
        qa_row_tile=80,
        qb_row_tile=80,
    )
    kv_proj(payload, scales, kv, kv_sc, kp, num_tokens, worker_limit=32, row_tile=80)
    window_publish(kp, kvnorm, cos, sin, slots, window, num_tokens)
    gather_sparse_attention(
        q, wi, window, ci, compressed, sink, output, num_tokens, compressed_keys=INDEX_TOPK
    )
    return output


@pl.jit
def cmp_main(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    wk: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    wg: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    cu: pl.Tensor[[Q_START_DYN], pl.INT32],
    pos: pl.Tensor[[T_DYN], pl.INT32],
    ids: pl.Tensor[[T_DYN], pl.INT32],
    stab: pl.Tensor[[B_DYN, 1], pl.INT32],
    state: pl.InOut[pl.Tensor[[STATE_BLOCKS_DYN, STATE_CAPACITY, 1024], pl.FP32]],
    gamma: pl.Tensor[[HEAD_DIM], pl.BF16],
    latent: pl.InOut[pl.Tensor[[T_DYN, HEAD_DIM], pl.BF16]],
    cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    pubslots: pl.Tensor[[T_DYN], pl.INT64],
    compressed: pl.InOut[pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    num_tokens: pl.Scalar[pl.INT32],
):
    compressed.bind_dynamic(1, CACHE_ROWS_DYN)
    t = pl.tensor.dim(x, 0)
    ck = pl.create_tensor([t, HEAD_DIM], dtype=pl.FP32)
    cs = pl.create_tensor([t, HEAD_DIM], dtype=pl.FP32)
    c2a_compressor_project(
        x, wk, wg, ck, cs, num_tokens, n_tile=64, weight_cache=pl.CachePolicy.NOT_ALLOC_KEEP
    )
    c2a_compressor_publish(
        ck,
        cs,
        cu,
        pos,
        ids,
        stab,
        state,
        gamma,
        latent,
        num_tokens,
        cos,
        sin,
        pubslots,
        compressed,
        partition="request",
    )
    return latent


@pl.jit
def engram_main(
    kv: pl.Tensor[[T_DYN, 5 * D], pl.BF16],
    weight: pl.Tensor[[4, D], pl.FP32],
    x: pl.Tensor[[T_DYN, 4, D], pl.FP32],
    output: pl.Out[pl.Tensor[[T_DYN, 4, D], pl.FP32]],
):
    return _engram_gate_unmasked(kv, weight, x, output, pl.tensor.dim(x, 0))
