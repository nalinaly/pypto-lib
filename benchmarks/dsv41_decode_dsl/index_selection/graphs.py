# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import pypto.language as pl
from config import B_DYN, CACHE_ROWS_DYN, INDEX_BLOCKS_DYN, INDEX_POOL_BLOCKS_DYN, TABLE_DYN, T_DYN
from decode_indexer import score_reindex, select_qli
from lightning_indexer import prepare_score_metadata


@pl.jit
def full(
    query: pl.Tensor[[T_DYN, 2048], pl.UINT8],
    query_scale: pl.Tensor[[T_DYN, 128], pl.FP8E8M0],
    raw_weights: pl.Tensor[[T_DYN, 32], pl.BF16],
    key: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, 64], pl.UINT8],
    key_scale: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, 4], pl.FP8E8M0],
    table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    request_ids: pl.Tensor[[T_DYN], pl.INT32],
    lengths: pl.Tensor[[T_DYN], pl.INT32],
    physical: pl.InOut[pl.Tensor[[T_DYN, 512], pl.INT32]],
    pool_ids: pl.InOut[pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32]],
    pool_counts: pl.InOut[pl.Tensor[[T_DYN], pl.INT32]],
    num_tokens: pl.Scalar[pl.INT32],
):
    query.bind_dynamic(0, T_DYN)
    key.bind_dynamic(0, INDEX_BLOCKS_DYN)
    key.bind_dynamic(1, CACHE_ROWS_DYN)
    table.bind_dynamic(0, B_DYN)
    table.bind_dynamic(1, TABLE_DYN)
    pool_ids.bind_dynamic(1, INDEX_POOL_BLOCKS_DYN)
    metadata = prepare_score_metadata(request_ids, lengths, num_tokens)
    select_qli(
        query,
        query_scale,
        raw_weights,
        key,
        key_scale,
        table,
        request_ids,
        lengths,
        metadata,
        physical,
        pool_ids,
        pool_counts,
        num_tokens,
        True,
        False,
    )
    return physical


@pl.jit
def sparse(
    query: pl.Tensor[[T_DYN, 2048], pl.UINT8],
    query_scale: pl.Tensor[[T_DYN, 128], pl.FP8E8M0],
    raw_weights: pl.Tensor[[T_DYN, 32], pl.BF16],
    key: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, 64], pl.UINT8],
    key_scale: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, 4], pl.FP8E8M0],
    table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    request_ids: pl.Tensor[[T_DYN], pl.INT32],
    lengths: pl.Tensor[[T_DYN], pl.INT32],
    physical: pl.InOut[pl.Tensor[[T_DYN, 512], pl.INT32]],
    pool_ids: pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    pool_counts: pl.Tensor[[T_DYN], pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
):
    query.bind_dynamic(0, T_DYN)
    key.bind_dynamic(0, INDEX_BLOCKS_DYN)
    key.bind_dynamic(1, CACHE_ROWS_DYN)
    table.bind_dynamic(0, B_DYN)
    table.bind_dynamic(1, TABLE_DYN)
    pool_ids.bind_dynamic(1, INDEX_POOL_BLOCKS_DYN)
    score_reindex(
        query,
        query_scale,
        raw_weights,
        key,
        key_scale,
        table,
        request_ids,
        lengths,
        physical,
        pool_ids,
        pool_counts,
        num_tokens,
    )
    return physical
