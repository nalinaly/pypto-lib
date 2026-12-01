# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import pypto.language as pl
from config import T_DYN, ORI_BLOCKS_DYN
from decode_indexer import project_index_key, publish_index_rows, project_index_weights
from lightning_indexer import idx_q_pypto
from qkv_proj_rope import q_proj_rope, kv_proj, window_publish


@pl.jit
def prologue_k(
    latent: pl.Tensor[[T_DYN, 512], pl.BF16],
    wk: pl.Tensor[[512, 128], pl.BF16, pl.NZ],
    gamma: pl.Tensor[[128], pl.BF16],
    cos: pl.Tensor[[T_DYN, 32], pl.FP32],
    sin: pl.Tensor[[T_DYN, 32], pl.FP32],
    slots: pl.Tensor[[T_DYN], pl.INT64],
    payload: pl.InOut[pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, 64], pl.UINT8]],
    scales: pl.InOut[pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, 4], pl.FP8E8M0]],
    n: pl.Scalar[pl.INT32],
):
    t = pl.tensor.dim(latent, 0)
    projected = pl.create_tensor([t, 128], dtype=pl.BF16)
    project_index_key(latent, wk, projected, n, max_workers=8)
    publish_index_rows(projected, gamma, cos, sin, slots, payload, scales, n)
    return payload, scales


@pl.jit
def prologue_qw(
    x: pl.Tensor[[T_DYN, 5120], pl.BF16],
    qr: pl.Tensor[[320, 1280], pl.FP8E4M3FN],
    qrs: pl.Tensor[[1, 320 * 40], pl.FP8E8M0],
    wb: pl.Tensor[[1280, 4096], pl.FP8E4M3FN],
    ws: pl.Tensor[[40, 4096], pl.FP8E8M0, pl.MX_B_NN],
    ww: pl.Tensor[[5120, 32], pl.BF16, pl.NZ],
    cos: pl.Tensor[[T_DYN, 32], pl.FP32],
    sin: pl.Tensor[[T_DYN, 32], pl.FP32],
    q: pl.Out[pl.Tensor[[T_DYN, 2048], pl.UINT8]],
    ds: pl.Out[pl.Tensor[[T_DYN, 128], pl.FP8E8M0]],
    weights: pl.Out[pl.Tensor[[T_DYN, 32], pl.FP32]],
    n: pl.Scalar[pl.INT32],
):
    from_invalid = pl.system.task_invalid()
    from_q = pl.tensor.dim(x, 0)
    # 复用模型的投影与量化路径，最终输出同一缩放后的 FP32 权重。
    idx_q_pypto(qr, wb, qrs, ws, cos, sin, q, ds, n, from_invalid, worker_limit=16, route=qr, guarded=False)
    raw = pl.create_tensor([from_q, 32], dtype=pl.BF16)
    project_index_weights(x, ww, raw, n)
    with pl.spmd(18, name_hint="index_weight_to_fp32"):
        i = pl.tile.get_block_idx() * 16
        v = pl.load(raw, [i, 0], [16, 32])
        scaled = pl.mul(pl.cast(v, pl.FP32), 0.015625)
        pl.store(scaled, [i, 0], weights)
    return q, ds, weights


@pl.jit
def prologue_attn(
    xq: pl.Tensor[[320, 5120], pl.FP8E4M3FN],
    xs: pl.Tensor[[1, 320 * 160], pl.FP8E8M0],
    qa: pl.Tensor[[5120, 1280], pl.FP8E4M3FN],
    qas: pl.Tensor[[160, 1280], pl.FP8E8M0, pl.MX_B_NN],
    qnorm: pl.Tensor[[1280], pl.BF16],
    qb: pl.Tensor[[1280, 32768], pl.FP8E4M3FN],
    qbs: pl.Tensor[[40, 32768], pl.FP8E8M0, pl.MX_B_NN],
    wk: pl.Tensor[[5120, 512], pl.FP8E4M3FN],
    wks: pl.Tensor[[160, 512], pl.FP8E8M0, pl.MX_B_NN],
    knorm: pl.Tensor[[512], pl.BF16],
    cos: pl.Tensor[[T_DYN, 32], pl.FP32],
    sin: pl.Tensor[[T_DYN, 32], pl.FP32],
    slots: pl.Tensor[[T_DYN], pl.INT64],
    cache: pl.InOut[pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, 544], pl.UINT8]],
    q: pl.Out[pl.Tensor[[T_DYN, 32768], pl.BF16]],
    qr: pl.Out[pl.Tensor[[T_DYN, 1280], pl.BF16]],
    n: pl.Scalar[pl.INT32],
):
    t = pl.tensor.dim(cos, 0)
    kp = pl.create_tensor([t, 512], dtype=pl.BF16)
    q_proj_rope(
        xq,
        xs,
        qa,
        qas,
        qnorm,
        qb,
        qbs,
        cos,
        sin,
        qr,
        q,
        n,
        qa_worker_limit=32,
        qb_worker_limit=32,
        padded_rows=320,
        qa_row_tile=80,
        qb_row_tile=80,
    )
    kv_proj(xq, xs, wk, wks, kp, n, worker_limit=32, row_tile=80)
    window_publish(kp, knorm, cos, sin, slots, cache, n)
    return q, qr, cache
