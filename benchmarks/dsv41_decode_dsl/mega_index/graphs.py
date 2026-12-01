# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""复用模型的 C1A L20 和候选消费层算子，公开与 DSL 对齐的边界。"""

import pypto.language as pl
from config import B_DYN, CACHE_ROWS_DYN, INDEX_BLOCKS_DYN, INDEX_POOL_BLOCKS_DYN, TABLE_DYN, T_DYN
from decode_indexer import (
    c1a_index,
    prepare_score_metadata,
    project_index_key,
    publish_index_rows,
    score_reindex,
    select_qli,
)
from qkv_proj_rope import proj_q_a_pypto, q_norm_quant, qkv_quant


@pl.jit
def full(
    x: pl.Tensor[[T_DYN, 5120], pl.BF16],
    qr: pl.Tensor[[128, 1280], pl.FP8E4M3FN],
    qr_sc: pl.Tensor[[1, 5120], pl.FP8E8M0],
    wb: pl.Tensor[[1280, 4096], pl.FP8E4M3FN],
    wb_sc: pl.Tensor[[40, 4096], pl.FP8E8M0, pl.MX_B_NN],
    ww: pl.Tensor[[5120, 32], pl.BF16, pl.NZ],
    cos: pl.Tensor[[T_DYN, 32], pl.FP32],
    sin: pl.Tensor[[T_DYN, 32], pl.FP32],
    latent: pl.Tensor[[T_DYN, 512], pl.BF16],
    wk: pl.Tensor[[512, 128], pl.BF16, pl.NZ],
    gamma: pl.Tensor[[128], pl.BF16],
    slots: pl.Tensor[[T_DYN], pl.INT64],
    cache: pl.InOut[pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, 64], pl.UINT8]],
    scale: pl.InOut[pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, 4], pl.FP8E8M0]],
    table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    ids: pl.Tensor[[T_DYN], pl.INT32],
    lengths: pl.Tensor[[T_DYN], pl.INT32],
    indices: pl.Out[pl.Tensor[[T_DYN, 512], pl.INT32]],
    pool: pl.Out[pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32]],
    counts: pl.Out[pl.Tensor[[T_DYN], pl.INT32]],
    active: pl.Scalar[pl.INT32],
):
    x.bind_dynamic(0, T_DYN)
    cache.bind_dynamic(0, INDEX_BLOCKS_DYN)
    cache.bind_dynamic(1, CACHE_ROWS_DYN)
    scale.bind_dynamic(1, CACHE_ROWS_DYN)
    table.bind_dynamic(0, B_DYN)
    table.bind_dynamic(1, TABLE_DYN)
    pool.bind_dynamic(1, INDEX_POOL_BLOCKS_DYN)
    metadata = prepare_score_metadata(ids, lengths, active)
    projected = pl.create_tensor([pl.tensor.dim(x, 0), 128], dtype=pl.BF16)
    project_index_key(latent, wk, projected, active, max_workers=8)
    publish_index_rows(projected, gamma, cos, sin, slots, cache, scale, active)
    query, qscale, weights = c1a_index(x, wb, wb_sc, ww, cos, sin, active, qr, qr_sc)
    select_qli(
        query,
        qscale,
        weights,
        cache,
        scale,
        table,
        ids,
        lengths,
        metadata,
        indices,
        pool,
        counts,
        active,
        True,
        False,
    )
    return indices


@pl.jit
def reindex(
    x: pl.Tensor[[T_DYN, 5120], pl.BF16],
    wa: pl.Tensor[[5120, 1280], pl.FP8E4M3FN],
    wa_sc: pl.Tensor[[160, 1280], pl.FP8E8M0, pl.MX_B_NN],
    gamma: pl.Tensor[[1280], pl.BF16],
    wb: pl.Tensor[[1280, 4096], pl.FP8E4M3FN],
    wb_sc: pl.Tensor[[40, 4096], pl.FP8E8M0, pl.MX_B_NN],
    ww: pl.Tensor[[5120, 32], pl.BF16, pl.NZ],
    cos: pl.Tensor[[T_DYN, 32], pl.FP32],
    sin: pl.Tensor[[T_DYN, 32], pl.FP32],
    cache: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, 64], pl.UINT8],
    scale: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, 4], pl.FP8E8M0],
    table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    ids: pl.Tensor[[T_DYN], pl.INT32],
    lengths: pl.Tensor[[T_DYN], pl.INT32],
    pool: pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    counts: pl.Tensor[[T_DYN], pl.INT32],
    indices: pl.Out[pl.Tensor[[T_DYN, 512], pl.INT32]],
    active: pl.Scalar[pl.INT32],
):
    x.bind_dynamic(0, T_DYN)
    cache.bind_dynamic(0, INDEX_BLOCKS_DYN)
    cache.bind_dynamic(1, CACHE_ROWS_DYN)
    scale.bind_dynamic(1, CACHE_ROWS_DYN)
    table.bind_dynamic(0, B_DYN)
    table.bind_dynamic(1, TABLE_DYN)
    pool.bind_dynamic(1, INDEX_POOL_BLOCKS_DYN)
    payload, scales, padded = qkv_quant(x, active, row_tile=80)
    projected = pl.create_tensor([padded, 1280], dtype=pl.BF16)
    projected = proj_q_a_pypto(payload, wa, scales, wa_sc, projected, active, 32)
    latent = pl.create_tensor([pl.tensor.dim(x, 0), 1280], dtype=pl.BF16)
    qr = pl.create_tensor([padded, 1280], dtype=pl.FP8E4M3FN)
    qr_sc = pl.create_tensor([1, padded * 40], dtype=pl.FP8E8M0)
    q_norm_quant(projected, gamma, latent, qr, qr_sc, active)
    query, qscale, weights = c1a_index(x, wb, wb_sc, ww, cos, sin, active, qr, qr_sc)
    score_reindex(query, qscale, weights, cache, scale, table, ids, lengths, indices, pool, counts, active)
    return indices
