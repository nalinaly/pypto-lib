# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""对 FP32 残差做 HC 投影、归一化和 Sinkhorn，保留原有的精度边界。"""

import pypto.language as pl
from config import FLASH as M
from rmsnorm import _rms_norm_rows

D = M.hidden_size
HC_MULT = M.hc_mult
HC_DIM = M.hc_dim
MIX_HC = M.mix_hc
HC_DIM_INV = 1.0 / HC_DIM
HC_SINKHORN_ITER = M.hc_sinkhorn_iters
HC_EPS = M.hc_eps
NORM_EPS = M.rms_norm_eps
MIX_PAD = 32
T_TILE = 8
LINEAR_T_TILE = 16
HF32_LINEAR_T_TILE = 80
HF32_LINEAR_K_L1_TILE = 512
HF32_LINEAR_K_L0_TILE = 64
SINKHORN_T_TILE = 6
SINKHORN_WORKER_TILE = 12
RMS_K_TILE = 1024
LINEAR_OK = 4
MOE_LINEAR_T_TILE = LINEAR_T_TILE
MOE_LINEAR_K_TILE = 128 if MOE_LINEAR_T_TILE > LINEAR_T_TILE else HF32_LINEAR_K_L0_TILE
D_TILE = 2560
PRE_NORM_T_TILE = 4
PRE_NORM_STORE_T_TILE = 2


@pl.jit.inline(auto_scope=False)
def hc_finish_rows(p0: pl.Tile[[192], pl.FP32, pl.Mem.Vec], p1: pl.Tile[[192], pl.FP32, pl.Mem.Vec],
                    p2: pl.Tile[[192], pl.FP32, pl.Mem.Vec], p3: pl.Tile[[192], pl.FP32, pl.Mem.Vec],
                    inverse: pl.Tile[[32], pl.FP32, pl.Mem.Vec], scale_flat: pl.Tensor, bias_flat: pl.Tensor,
                    start: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX], pre_mix: pl.Tensor,
                    post_mix: pl.Tensor, comb_flat: pl.Tensor, pair: pl.constexpr):
    bias = pl.load(bias_flat, [0, 0], [1, 32], valid_shape=[1, MIX_HC], target_memory=pl.MemorySpace.Vec)
    scales = pl.load(scale_flat, [0, 0], [1, 8], valid_shape=[1, 3], target_memory=pl.MemorySpace.Vec)
    scale_values = pl.reshape(scales, [8])
    # 两行使用紧凑写回，通用六行路径保留每行八列的 UB 步长。
    pre = pl.create_tile([48], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
    post = pl.create_tile([48], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
    comb = pl.create_tile([96], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=64)
        lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        mask = pl.reg.active_mask(rows * HC_MULT, lanes=64)
        token = pl.reg.shift_rights(lane, 2, full)
        low_bits = pl.reg.broadcast(3, lanes=64, dtype=pl.UINT32)
        column = pl.reg.bitwise_and(lane, low_bits, full)
        index = pl.reg.shift_lefts(token, 5, full)
        index = pl.reg.add(index, column, full)
        index4 = pl.reg.adds(index, 4, full)
        index8 = pl.reg.adds(index, 8, full)
        index12 = pl.reg.adds(index, 12, full)
        index16 = pl.reg.adds(index, 16, full)
        index20 = pl.reg.adds(index, 20, full)
        bias_index4 = pl.reg.adds(column, 4, full)
        bias_index8 = pl.reg.adds(column, 8, full)
        bias_index12 = pl.reg.adds(column, 12, full)
        bias_index16 = pl.reg.adds(column, 16, full)
        bias_index20 = pl.reg.adds(column, 20, full)
        if pair:
            pre_index = pl.reg.shift_lefts(token, 2, full)
        else:
            pre_index = pl.reg.shift_lefts(token, 3, full)
        pre_index = pl.reg.add(pre_index, column, full)
        comb_index = pl.reg.shift_lefts(token, 4, full)
        comb_index = pl.reg.add(comb_index, column, full)
        comb_index4 = pl.reg.adds(comb_index, 4, full)
        comb_index8 = pl.reg.adds(comb_index, 8, full)
        comb_index12 = pl.reg.adds(comb_index, 12, full)
        xor1 = pl.reg.broadcast(1, lanes=64, dtype=pl.UINT32)
        xor2 = pl.reg.broadcast(2, lanes=64, dtype=pl.UINT32)
        perm1 = pl.reg.bitwise_xor(lane, xor1, full)
        perm2 = pl.reg.bitwise_xor(lane, xor2, full)
        rms = pl.reg.gather(inverse, token, mask)
        s0 = pl.reg.broadcast(pl.reg.load(scale_values, 0, lanes=1), lanes=64, dtype=pl.FP32)
        s1 = pl.reg.broadcast(pl.reg.load(scale_values, 1, lanes=1), lanes=64, dtype=pl.FP32)
        s2 = pl.reg.broadcast(pl.reg.load(scale_values, 2, lanes=1), lanes=64, dtype=pl.FP32)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        pre_value = pl.reg.gather(p0, index, mask)
        part = pl.reg.gather(p1, index, mask)
        pre_value = pl.reg.add(pre_value, part, mask)
        part = pl.reg.gather(p2, index, mask)
        pre_value = pl.reg.add(pre_value, part, mask)
        part = pl.reg.gather(p3, index, mask)
        pre_value = pl.reg.add(pre_value, part, mask)
        pre_value = pl.reg.mul(pre_value, rms, mask)
        pre_value = pl.reg.mul(pre_value, s0, mask)
        bias_value = pl.reg.gather(bias, column, mask)
        pre_value = pl.reg.add(pre_value, bias_value, mask)
        post_value = pl.reg.gather(p0, index4, mask)
        part = pl.reg.gather(p1, index4, mask)
        post_value = pl.reg.add(post_value, part, mask)
        part = pl.reg.gather(p2, index4, mask)
        post_value = pl.reg.add(post_value, part, mask)
        part = pl.reg.gather(p3, index4, mask)
        post_value = pl.reg.add(post_value, part, mask)
        post_value = pl.reg.mul(post_value, rms, mask)
        post_value = pl.reg.mul(post_value, s1, mask)
        bias_value = pl.reg.gather(bias, bias_index4, mask)
        post_value = pl.reg.add(post_value, bias_value, mask)
        m0 = pl.reg.gather(p0, index8, mask)
        part = pl.reg.gather(p1, index8, mask)
        m0 = pl.reg.add(m0, part, mask)
        part = pl.reg.gather(p2, index8, mask)
        m0 = pl.reg.add(m0, part, mask)
        part = pl.reg.gather(p3, index8, mask)
        m0 = pl.reg.add(m0, part, mask)
        m0 = pl.reg.mul(m0, rms, mask)
        m0 = pl.reg.mul(m0, s2, mask)
        bias_value = pl.reg.gather(bias, bias_index8, mask)
        m0 = pl.reg.add(m0, bias_value, mask)
        m1 = pl.reg.gather(p0, index12, mask)
        part = pl.reg.gather(p1, index12, mask)
        m1 = pl.reg.add(m1, part, mask)
        part = pl.reg.gather(p2, index12, mask)
        m1 = pl.reg.add(m1, part, mask)
        part = pl.reg.gather(p3, index12, mask)
        m1 = pl.reg.add(m1, part, mask)
        m1 = pl.reg.mul(m1, rms, mask)
        m1 = pl.reg.mul(m1, s2, mask)
        bias_value = pl.reg.gather(bias, bias_index12, mask)
        m1 = pl.reg.add(m1, bias_value, mask)
        m2 = pl.reg.gather(p0, index16, mask)
        part = pl.reg.gather(p1, index16, mask)
        m2 = pl.reg.add(m2, part, mask)
        part = pl.reg.gather(p2, index16, mask)
        m2 = pl.reg.add(m2, part, mask)
        part = pl.reg.gather(p3, index16, mask)
        m2 = pl.reg.add(m2, part, mask)
        m2 = pl.reg.mul(m2, rms, mask)
        m2 = pl.reg.mul(m2, s2, mask)
        bias_value = pl.reg.gather(bias, bias_index16, mask)
        m2 = pl.reg.add(m2, bias_value, mask)
        m3 = pl.reg.gather(p0, index20, mask)
        part = pl.reg.gather(p1, index20, mask)
        m3 = pl.reg.add(m3, part, mask)
        part = pl.reg.gather(p2, index20, mask)
        m3 = pl.reg.add(m3, part, mask)
        part = pl.reg.gather(p3, index20, mask)
        m3 = pl.reg.add(m3, part, mask)
        m3 = pl.reg.mul(m3, rms, mask)
        m3 = pl.reg.mul(m3, s2, mask)
        bias_value = pl.reg.gather(bias, bias_index20, mask)
        m3 = pl.reg.add(m3, bias_value, mask)
        pre_value = pl.reg.muls(pre_value, -1.0, mask)
        pre_value = pl.reg.exp(pre_value, mask)
        pre_value = pl.reg.adds(pre_value, 1.0, mask)
        pre_value = pl.reg.div(one, pre_value, mask)
        pre_value = pl.reg.adds(pre_value, HC_EPS, mask)
        pre = pl.reg.scatter(pre, pre_index, pre_value, mask)
        post_value = pl.reg.muls(post_value, -1.0, mask)
        post_value = pl.reg.exp(post_value, mask)
        post_value = pl.reg.adds(post_value, 1.0, mask)
        post_value = pl.reg.div(one, post_value, mask)
        post_value = pl.reg.muls(post_value, 2.0, mask)
        post = pl.reg.scatter(post, pre_index, post_value, mask)
        # XOR1 pairs adjacent columns, XOR2 combines the two pairs.
        # This keeps the original (c0+c1)+(c2+c3) reduction order.
        adjacent = pl.reg.gather_lanes(m0, perm1)
        red = pl.reg.maximum(m0, adjacent, full)
        adjacent = pl.reg.gather_lanes(red, perm2)
        red = pl.reg.maximum(red, adjacent, full)
        m0 = pl.reg.sub(m0, red, mask)
        m0 = pl.reg.exp(m0, mask)
        adjacent = pl.reg.gather_lanes(m0, perm1)
        red = pl.reg.add(m0, adjacent, full)
        adjacent = pl.reg.gather_lanes(red, perm2)
        red = pl.reg.add(red, adjacent, full)
        m0 = pl.reg.div(m0, red, mask)
        m0 = pl.reg.adds(m0, HC_EPS, mask)
        adjacent = pl.reg.gather_lanes(m1, perm1)
        red = pl.reg.maximum(m1, adjacent, full)
        adjacent = pl.reg.gather_lanes(red, perm2)
        red = pl.reg.maximum(red, adjacent, full)
        m1 = pl.reg.sub(m1, red, mask)
        m1 = pl.reg.exp(m1, mask)
        adjacent = pl.reg.gather_lanes(m1, perm1)
        red = pl.reg.add(m1, adjacent, full)
        adjacent = pl.reg.gather_lanes(red, perm2)
        red = pl.reg.add(red, adjacent, full)
        m1 = pl.reg.div(m1, red, mask)
        m1 = pl.reg.adds(m1, HC_EPS, mask)
        adjacent = pl.reg.gather_lanes(m2, perm1)
        red = pl.reg.maximum(m2, adjacent, full)
        adjacent = pl.reg.gather_lanes(red, perm2)
        red = pl.reg.maximum(red, adjacent, full)
        m2 = pl.reg.sub(m2, red, mask)
        m2 = pl.reg.exp(m2, mask)
        adjacent = pl.reg.gather_lanes(m2, perm1)
        red = pl.reg.add(m2, adjacent, full)
        adjacent = pl.reg.gather_lanes(red, perm2)
        red = pl.reg.add(red, adjacent, full)
        m2 = pl.reg.div(m2, red, mask)
        m2 = pl.reg.adds(m2, HC_EPS, mask)
        adjacent = pl.reg.gather_lanes(m3, perm1)
        red = pl.reg.maximum(m3, adjacent, full)
        adjacent = pl.reg.gather_lanes(red, perm2)
        red = pl.reg.maximum(red, adjacent, full)
        m3 = pl.reg.sub(m3, red, mask)
        m3 = pl.reg.exp(m3, mask)
        adjacent = pl.reg.gather_lanes(m3, perm1)
        red = pl.reg.add(m3, adjacent, full)
        adjacent = pl.reg.gather_lanes(red, perm2)
        red = pl.reg.add(red, adjacent, full)
        m3 = pl.reg.div(m3, red, mask)
        m3 = pl.reg.adds(m3, HC_EPS, mask)
        total = pl.reg.add(m0, m1, mask)
        total = pl.reg.add(total, m2, mask)
        total = pl.reg.add(total, m3, mask)
        total = pl.reg.adds(total, HC_EPS, mask)
        m0 = pl.reg.div(m0, total, mask)
        m1 = pl.reg.div(m1, total, mask)
        m2 = pl.reg.div(m2, total, mask)
        m3 = pl.reg.div(m3, total, mask)
        for iteration, (m0, m1, m2, m3) in pl.hardware_loop(HC_SINKHORN_ITER - 1, init_values=(m0, m1, m2, m3)):
            adjacent = pl.reg.gather_lanes(m0, perm1)
            red = pl.reg.add(m0, adjacent, full)
            adjacent = pl.reg.gather_lanes(red, perm2)
            red = pl.reg.add(red, adjacent, full)
            red = pl.reg.adds(red, HC_EPS, mask)
            m0 = pl.reg.div(m0, red, mask)
            adjacent = pl.reg.gather_lanes(m1, perm1)
            red = pl.reg.add(m1, adjacent, full)
            adjacent = pl.reg.gather_lanes(red, perm2)
            red = pl.reg.add(red, adjacent, full)
            red = pl.reg.adds(red, HC_EPS, mask)
            m1 = pl.reg.div(m1, red, mask)
            adjacent = pl.reg.gather_lanes(m2, perm1)
            red = pl.reg.add(m2, adjacent, full)
            adjacent = pl.reg.gather_lanes(red, perm2)
            red = pl.reg.add(red, adjacent, full)
            red = pl.reg.adds(red, HC_EPS, mask)
            m2 = pl.reg.div(m2, red, mask)
            adjacent = pl.reg.gather_lanes(m3, perm1)
            red = pl.reg.add(m3, adjacent, full)
            adjacent = pl.reg.gather_lanes(red, perm2)
            red = pl.reg.add(red, adjacent, full)
            red = pl.reg.adds(red, HC_EPS, mask)
            m3 = pl.reg.div(m3, red, mask)
            total = pl.reg.add(m0, m1, mask)
            total = pl.reg.add(total, m2, mask)
            total = pl.reg.add(total, m3, mask)
            total = pl.reg.adds(total, HC_EPS, mask)
            m0 = pl.reg.div(m0, total, mask)
            m1 = pl.reg.div(m1, total, mask)
            m2 = pl.reg.div(m2, total, mask)
            m3 = pl.reg.div(m3, total, mask)
            m0, m1, m2, m3 = pl.yield_(m0, m1, m2, m3)
        comb = pl.reg.scatter(comb, comb_index, m0, mask)
        comb = pl.reg.scatter(comb, comb_index4, m1, mask)
        comb = pl.reg.scatter(comb, comb_index8, m2, mask)
        comb = pl.reg.scatter(comb, comb_index12, m3, mask)
    if pair:
        pl.store(pl.set_validshape(pl.reshape(pre, [1, 48]), 1, 8), [0, start * HC_MULT], pre_mix)
        pl.store(pl.set_validshape(pl.reshape(post, [1, 48]), 1, 8), [0, start * HC_MULT], post_mix)
        pl.store(pl.set_validshape(pl.reshape(comb, [1, 96]), 1, 32), [0, start * HC_MULT * HC_MULT], comb_flat)
    else:
        pre = pl.reshape(pre, [6, 8])
        post = pl.reshape(post, [6, 8])
        comb = pl.reshape(comb, [6, 16])
        pre = pl.set_validshape(pre, rows, HC_MULT)
        post = pl.set_validshape(post, rows, HC_MULT)
        comb = pl.set_validshape(comb, rows, HC_MULT * HC_MULT)
        pl.store(pre, [start, 0], pre_mix)
        pl.store(post, [start, 0], post_mix)
        pl.store(comb, [start, 0], comb_flat)
    return pre_mix, post_mix, comb_flat


@pl.jit.inline(auto_scope=False)
def hc_sinkhorn_worker(inv: pl.Tensor, partials: pl.Tensor, scale_flat: pl.Tensor, bias_flat: pl.Tensor,
                       pre_mix: pl.Tensor, post_mix: pl.Tensor, comb_flat: pl.Tensor,
                       tokens: pl.Scalar[pl.INDEX], padded_rows: pl.Scalar[pl.INDEX],
                       worker: pl.Scalar[pl.INDEX], workers: pl.Scalar[pl.INDEX]):
    blocks = (tokens + SINKHORN_T_TILE - 1) // SINKHORN_T_TILE
    for block in pl.range(worker, blocks, workers):
        start = block * SINKHORN_T_TILE
        rows = pl.min(SINKHORN_T_TILE, tokens - start)
        p0 = pl.load(partials, [start, 0], [6, 32], valid_shape=[rows, 32], target_memory=pl.MemorySpace.Vec)
        p1 = pl.load(partials, [padded_rows + start, 0], [6, 32], valid_shape=[rows, 32], target_memory=pl.MemorySpace.Vec)
        p2 = pl.load(partials, [2 * padded_rows + start, 0], [6, 32], valid_shape=[rows, 32], target_memory=pl.MemorySpace.Vec)
        p3 = pl.load(partials, [3 * padded_rows + start, 0], [6, 32], valid_shape=[rows, 32], target_memory=pl.MemorySpace.Vec)
        inverse = pl.load(inv, [0, start], [1, 32], valid_shape=[1, rows], target_memory=pl.MemorySpace.Vec)
        flat0 = pl.reshape(pl.set_validshape(p0, 6, 32), [192])
        flat1 = pl.reshape(pl.set_validshape(p1, 6, 32), [192])
        flat2 = pl.reshape(pl.set_validshape(p2, 6, 32), [192])
        flat3 = pl.reshape(pl.set_validshape(p3, 6, 32), [192])
        inv_flat = pl.reshape(pl.set_validshape(inverse, 1, 32), [32])
        _saved_pre, _saved_post, _saved_comb = hc_finish_rows(flat0, flat1, flat2, flat3, inv_flat, scale_flat, bias_flat,
                                                       start, rows, pre_mix, post_mix, comb_flat, False)
    return pre_mix, post_mix, comb_flat


@pl.jit.inline
def hc_sinkhorn(
    inv_rms: pl.Tensor, partials: pl.Tensor, scale: pl.Tensor, base: pl.Tensor,
    pre_mix: pl.Tensor, post_mix: pl.Tensor, residual_mix: pl.Tensor,
):
    """Normalize six HC matrices per worker, keeping all four rows in registers."""
    tokens = pl.tensor.dim(pre_mix, 0)
    padded_rows = pl.tensor.dim(inv_rms, 0)
    inverse_flat = pl.reshape(inv_rms, [1, padded_rows])
    scale_flat = pl.reshape(scale, [1, 3])
    bias_flat = pl.reshape(base, [1, MIX_HC])
    comb_flat = pl.reshape(residual_mix, [tokens, HC_MULT * HC_MULT])
    blocks = (tokens + SINKHORN_T_TILE - 1) // SINKHORN_T_TILE
    workers = pl.min(blocks, SINKHORN_WORKER_TILE)
    with pl.spmd(workers, name_hint="mhc_sinkhorn") as ready:
        worker = pl.tile.get_block_idx()
        pre_mix, post_mix, comb_flat = hc_sinkhorn_worker(inverse_flat, partials, scale_flat, bias_flat,
            pre_mix, post_mix, comb_flat, tokens, padded_rows, worker, workers)
    return ready


@pl.jit.inline
def hc_project(x_hc: pl.Tensor, function: pl.Tensor, rms_worker_limit: pl.constexpr):
    """Compute FP32 inverse RMS and split-K HC projection coefficients."""
    t_dim = pl.tensor.dim(x_hc, 0)
    t_linear = ((t_dim + LINEAR_T_TILE - 1) // LINEAR_T_TILE) * LINEAR_T_TILE
    x_flat = pl.reshape(x_hc, [t_dim, HC_DIM])

    inv_rms = pl.create_tensor([t_linear, 1], dtype=pl.FP32)
    rms_blocks = (t_dim + T_TILE - 1) // T_TILE
    rms_workers = pl.max(pl.min(rms_blocks, rms_worker_limit), 1)
    for worker in pl.spmd(rms_workers, name_hint="hc_rms"):
        for block in pl.range(worker, rms_blocks, rms_workers):
            t0 = block * T_TILE
            valid_rows = pl.min(T_TILE, t_dim - t0)
            sq_sum = pl.full([1, T_TILE], dtype=pl.FP32, value=0.0)
            for kb in pl.pipeline(HC_DIM // RMS_K_TILE, stage=4):
                k0 = kb * RMS_K_TILE
                rms_x_tile = pl.slice(
                    x_flat,
                    [T_TILE, RMS_K_TILE],
                    [t0, k0],
                    valid_shape=[valid_rows, RMS_K_TILE],
                )
                sq_sum = pl.add(sq_sum, pl.reshape(pl.row_sum(pl.mul(rms_x_tile, rms_x_tile)), [1, T_TILE]))
            rms_arg = pl.add(pl.mul(sq_sum, HC_DIM_INV), NORM_EPS)
            inv_rms[t0 : t0 + T_TILE, 0:1] = pl.reshape(
                pl.rsqrt(rms_arg, high_precision=True), [T_TILE, 1]
            )

    partials = hc_linear(x_hc, function, HF32_LINEAR_T_TILE, HF32_LINEAR_K_L0_TILE)
    return inv_rms, partials


@pl.jit.inline(auto_scope=False)
def hc_linear_worker(x_flat: pl.Tensor, function: pl.Tensor, mixes_partials: pl.Tensor,
                     t_dim: pl.Scalar[pl.INDEX], t_linear: pl.Scalar[pl.INDEX],
                     worker: pl.Scalar[pl.INDEX], tasks: pl.Scalar[pl.INDEX],
                     row_tile: pl.constexpr, k_tile: pl.constexpr, l1_tile: pl.constexpr):
    for task in pl.range(worker, tasks, pl.tile.get_block_num()):
        t0 = (task // LINEAR_OK) * row_tile
        split = task % LINEAR_OK
        k_base = split * (HC_DIM // LINEAR_OK)
        valid_rows = pl.min(row_tile, t_dim - t0)
        acc = pl.tile.create([row_tile, MIX_PAD], pl.FP32, target_memory=pl.Mem.Acc, compact=True)
        acc = pl.set_validshape(acc, valid_rows, MIX_HC)
        for kb in pl.pipeline((HC_DIM // LINEAR_OK) // l1_tile, stage=2):
            k0 = k_base + kb * l1_tile
            a_l1 = pl.load(
                x_flat, [t0, k0], [row_tile, l1_tile],
                valid_shape=[valid_rows, l1_tile], target_memory=pl.Mem.Mat,
            )
            b_l1 = pl.load(
                function, [0, k0], [MIX_PAD, l1_tile],
                valid_shape=[MIX_HC, l1_tile], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP
            )
            b_l1_t = pl.tile.transpose_view(b_l1)
            for inner in pl.pipeline(l1_tile // k_tile, stage=2):
                k_l0 = inner * k_tile
                left = pl.tile.extract(
                    a_l1, 0, k_l0, [row_tile, k_tile], target_memory=pl.Mem.Left,
                )
                right = pl.tile.extract(
                    b_l1_t, k_l0, 0, [k_tile, MIX_PAD], target_memory=pl.Mem.Right,
                )
                first = kb * (l1_tile // k_tile) + inner == 0
                acc = pl.tile.matmul_acc(acc, left, right, init_cond=first, tf32_mode="round_away")
        partial = split * t_linear + t0
        pl.store(acc, [partial, 0], mixes_partials)

    return mixes_partials


@pl.jit.inline
def hc_linear(
    x_hc: pl.Tensor, function: pl.Tensor, row_tile: pl.constexpr,
    k_tile: pl.constexpr,
):
    """Project HC coefficients in FP32 split-K tiles."""
    t_dim = pl.tensor.dim(x_hc, 0)
    t_linear = ((t_dim + LINEAR_T_TILE - 1) // LINEAR_T_TILE) * LINEAR_T_TILE
    x_flat = pl.reshape(x_hc, [t_dim, HC_DIM])
    mixes_partials = pl.create_tensor([LINEAR_OK * t_linear, MIX_PAD], dtype=pl.FP32)
    tasks = ((t_dim + row_tile - 1) // row_tile) * LINEAR_OK
    workers = pl.min(tasks, pl.system.available_cluster_count())
    for worker in pl.spmd(workers, name_hint="hc_linear"):
        mixes_partials = hc_linear_worker(x_flat, function, mixes_partials, t_dim, t_linear, worker, tasks,
                                         row_tile, k_tile, HF32_LINEAR_K_L1_TILE)
    return mixes_partials

_NORM_ONLY = 1
_NORM_COLLAPSED_AND_INV_RMS = 3
_NORM_MX = 4
HC_MX_SCALE_GROUPS = D // 32


@pl.jit.inline
def _hc_collapse_rows(
    x_hc: pl.Tensor,
    pre_mix: pl.Tensor,
    output: pl.Tensor,
    norm_weight: pl.Tensor,
    raw_output: pl.Tensor,
    active_rows: pl.Scalar[pl.INDEX],
    worker_limit: pl.constexpr,
    row_tile: pl.constexpr,
    outputs: pl.constexpr,
    cover_padding: pl.constexpr,
):
    """Normalize the BF16 collapse and optionally emit the raw collapse and the FP32 input inverse RMS."""
    tokens = pl.tensor.dim(x_hc, 0)
    if outputs == _NORM_COLLAPSED_AND_INV_RMS:
        padded = (tokens + LINEAR_T_TILE - 1) // LINEAR_T_TILE * LINEAR_T_TILE
        inv_rms = pl.create_tensor([padded, 1], dtype=pl.FP32)
    x_flat = pl.reshape(x_hc, [tokens, HC_DIM])
    mix_flat = pl.reshape(pre_mix, [1, tokens * HC_MULT])
    if cover_padding:
        work_rows = pl.tensor.dim(output, 0)
    else:
        work_rows = tokens
    workers = pl.min((work_rows + row_tile - 1) // row_tile, worker_limit)
    if outputs == _NORM_MX:
        workers = pl.min(workers, 2 * pl.system.available_cluster_count())
    with pl.spmd(
        pl.max(workers, 1),
        name_hint="hc_collapse_norm",
        allow_early_resolve=True,
    ):
        block = pl.tile.get_block_idx()
        gamma = pl.load(norm_weight, [0], [D], target_memory=pl.Mem.Vec)
        for start in pl.range(block * row_tile, tokens, pl.tile.get_block_num() * row_tile):
            rows = pl.min(row_tile, tokens - start)
            mix = pl.load(
                mix_flat, [0, start * HC_MULT], [1, MIX_PAD],
                valid_shape=[1, rows * HC_MULT], target_memory=pl.MemorySpace.Vec,
            )
            if outputs == _NORM_MX:
                sf_tile = pl.tile.full([16, HC_MX_SCALE_GROUPS], dtype=pl.UINT8, value=0)
            for local in pl.pipeline(rows, stage=2):
                row = start + local
                source = pl.load(x_flat, [row, 0], [1, HC_DIM], target_memory=pl.MemorySpace.Vec)
                source = pl.reshape(source, [HC_DIM])
                collapsed = pl.create_tile([D], dtype=pl.BF16, target_memory=pl.MemorySpace.Vec)
                rms_row = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                with pl.reg_scope():
                    full = pl.reg.full_mask(lanes=64)
                    square_sum = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
                    mix0 = pl.reg.load(mix, offset=local * HC_MULT, lanes=1)
                    mix1 = pl.reg.load(mix, offset=local * HC_MULT + 1, lanes=1)
                    mix2 = pl.reg.load(mix, offset=local * HC_MULT + 2, lanes=1)
                    mix3 = pl.reg.load(mix, offset=local * HC_MULT + 3, lanes=1)
                    p0 = pl.reg.broadcast(mix0, lanes=64, dtype=pl.FP32)
                    p1 = pl.reg.broadcast(mix1, lanes=64, dtype=pl.FP32)
                    p2 = pl.reg.broadcast(mix2, lanes=64, dtype=pl.FP32)
                    p3 = pl.reg.broadcast(mix3, lanes=64, dtype=pl.FP32)
                    for chunk in pl.hardware_loop(D // 64):
                        offset = chunk * 64
                        stream0 = pl.reg.load(source, offset=offset, lanes=64)
                        x0 = pl.reg.mul(stream0, p0, full)
                        stream1 = pl.reg.load(source, offset=D + offset, lanes=64)
                        x1 = pl.reg.mul(stream1, p1, full)
                        stream2 = pl.reg.load(source, offset=2 * D + offset, lanes=64)
                        x2 = pl.reg.mul(stream2, p2, full)
                        stream3 = pl.reg.load(source, offset=3 * D + offset, lanes=64)
                        x3 = pl.reg.mul(stream3, p3, full)
                        if outputs == _NORM_COLLAPSED_AND_INV_RMS:
                            sq0 = pl.reg.mul(stream0, stream0, full)
                            sq1 = pl.reg.mul(stream1, stream1, full)
                            sq2 = pl.reg.mul(stream2, stream2, full)
                            sq3 = pl.reg.mul(stream3, stream3, full)
                            sq01 = pl.reg.add(sq0, sq1, full)
                            sq23 = pl.reg.add(sq2, sq3, full)
                            square_sum = pl.reg.add(square_sum, pl.reg.add(sq01, sq23, full), full)
                        value = pl.reg.add(pl.reg.add(pl.reg.add(x0, x1, full), x2, full), x3, full)
                        rounded = pl.reg.convert(value, dtype=pl.BF16, rounding="R", saturate=False)
                        _stored = pl.reg.store(collapsed, offset=offset, value=rounded, mask=full)
                    if outputs == _NORM_COLLAPSED_AND_INV_RMS:
                        total = pl.reg.reduce_sum(square_sum, full, reassoc=True)
                        total = pl.reg.broadcast(total, lanes=64, dtype=pl.FP32)
                        mean = pl.reg.muls(total, HC_DIM_INV, full)
                        variance = pl.reg.adds(mean, NORM_EPS, full)
                        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
                        inverse = pl.reg.sqrt(pl.reg.div(one, variance, full), full)
                        _rms_written = pl.reg.store(rms_row, 0, inverse, full)
                if outputs == _NORM_COLLAPSED_AND_INV_RMS:
                    inverse_tile = pl.reshape(rms_row, [1, 64])
                    pl.store(pl.set_validshape(inverse_tile, 1, 1), [row, 0], inv_rms)
                collapsed = pl.reshape(collapsed, [1, D])
                if outputs != _NORM_MX:
                    if outputs != _NORM_ONLY:
                        pl.store(collapsed, [row, 0], raw_output)
                if row < active_rows:
                    normalized = _rms_norm_rows(collapsed, gamma, D, 1, D * 4 // 5)
                    normalized = pl.reshape(normalized, [1, D])
                    if outputs == _NORM_MX:
                        max_tmp = pl.create_tile([1, 256], dtype=pl.BF16)
                        max_tmp = pl.set_validshape(max_tmp, 1, D // 32)
                        scale_tmp = pl.create_tile([1, 256], dtype=pl.BF16)
                        scale_tmp = pl.set_validshape(scale_tmp, 1, D // 32)
                        payload, codes = pl.tile.quant_mx_raw(normalized, max_tmp, scale_tmp, group_axis=1)
                        pl.store(pl.reinterpret_view(payload, pl.FP8E4M3FN), [row, 0], output)
                        sf_flat = pl.reshape(sf_tile, [16 * HC_MX_SCALE_GROUPS])
                        code_row = pl.reshape(codes, [HC_MX_SCALE_GROUPS])
                        with pl.reg_scope():
                            for segment in pl.hardware_loop(HC_MX_SCALE_GROUPS // 32):
                                row_codes = pl.reg.load(code_row, segment * 32, lanes=32)
                                _sf = pl.reg.store(sf_flat, local * HC_MX_SCALE_GROUPS + segment * 32, row_codes)
                    else:
                        pl.store(normalized, [row, 0], output)
                else:
                    if outputs == _NORM_MX:
                        zero_bytes = pl.tile.full([1, D], dtype=pl.INT8, value=0)
                        pl.store(pl.reinterpret_view(zero_bytes, pl.FP8E4M3FN), [row, 0], output)
                    else:
                        zero = pl.tile.full([1, D], dtype=pl.BF16, value=0.0)
                        pl.store(zero, [row, 0], output)
            if outputs == _NORM_MX:
                flat_codes = pl.reshape(sf_tile, [1, 16 * HC_MX_SCALE_GROUPS])
                pack_scratch = pl.create_tile([1, 64 + HC_MX_SCALE_GROUPS], dtype=pl.UINT8)
                zz = pl.tmov_x2zz(flat_codes, pack_scratch, group_axis=1, dst_rows=16, dst_cols=HC_MX_SCALE_GROUPS)
                paired = pl.reshape(pl.reinterpret_view(zz, pl.FP8E8M0), [D // 64, 32])
                band = pl.tile.slice(paired, [D // 64, 32], [0, 0], valid_shape=[D // 64, row_tile * 2])
                pl.store(band, [start // 16 * (D // 64), (start % 16) * 2], raw_output)
        if cover_padding:
            # Keep each four-row payload and scale band on the same worker.
            for start in pl.range(block * row_tile, work_rows, pl.tile.get_block_num() * row_tile):
                if start >= tokens:
                    zero_payload = pl.tile.full([row_tile, D], dtype=pl.INT8, value=0)
                    pl.store(pl.reinterpret_view(zero_payload, pl.FP8E4M3FN), [start, 0], output)
                    zero_codes = pl.tile.full([D // 64, 32], dtype=pl.UINT8, value=0)
                    scale_band = pl.set_validshape(zero_codes, D // 64, row_tile * 2)
                    pl.store(pl.reinterpret_view(scale_band, pl.FP8E8M0), [start // 16 * (D // 64), (start % 16) * 2], raw_output)
                elif start + row_tile > tokens:
                    # The active producer already zero-padded the last scale band.
                    for row in pl.range(tokens, start + row_tile):
                        zero_row = pl.tile.full([1, D], dtype=pl.INT8, value=0)
                        pl.store(pl.reinterpret_view(zero_row, pl.FP8E4M3FN), [row, 0], output)
    if outputs == _NORM_COLLAPSED_AND_INV_RMS:
        return inv_rms
    else:
        return output


@pl.jit.inline(auto_scope=False)
def hc_head_norm(
    x_hc: pl.Tensor,
    pre_mix: pl.Tensor,
    norm_weight: pl.Tensor[[D], pl.BF16],
    output: pl.Tensor,
    worker_limit: pl.constexpr,
):
    """Collapse HC streams and normalize their rounded BF16 values."""
    tokens = pl.tensor.dim(x_hc, 0)
    return _hc_collapse_rows(
        x_hc, pre_mix, output, norm_weight, output, tokens, worker_limit, PRE_NORM_T_TILE,
        outputs=_NORM_ONLY, cover_padding=False,
    )


@pl.jit.inline(auto_scope=False)
def hc_pre_moe(
    x_hc: pl.Tensor, pre_mix: pl.Tensor, norm_weight: pl.Tensor, output: pl.Tensor,
    collapsed: pl.Tensor, num_tokens: pl.Scalar[pl.INT32], function: pl.Tensor,
    collapse_row_tile: pl.constexpr = PRE_NORM_STORE_T_TILE,
):
    """Collapse HC streams for routing and project their normalized coefficients."""
    tokens = pl.tensor.dim(x_hc, 0)
    active = pl.max(pl.min(pl.cast(num_tokens, pl.INDEX), tokens), 0)
    inv_rms = _hc_collapse_rows(
        x_hc, pre_mix, output, norm_weight, collapsed, active, 64, collapse_row_tile,
        outputs=_NORM_COLLAPSED_AND_INV_RMS, cover_padding=False,
    )
    partials = hc_linear(x_hc, function, MOE_LINEAR_T_TILE, MOE_LINEAR_K_TILE)
    return inv_rms, partials


@pl.jit.inline
def hc_post(
    x: pl.Tensor, residual: pl.Tensor, post: pl.Tensor,
    comb: pl.Tensor, output: pl.Tensor,
    deps: pl.Array[2, pl.TASK_ID], dep_count: pl.constexpr,
):
    """各路混合系数在进入向量循环前广播，保留分支对 FP32 残差的约定。"""
    tokens = pl.tensor.dim(x, 0)
    post = pl.reshape(post, [tokens, HC_MULT])
    comb = pl.reshape(comb, [tokens, HC_MULT * HC_MULT])
    residual = pl.reshape(residual, [tokens * HC_MULT, D])
    out = pl.reshape(output, [tokens * HC_MULT, D])
    workers = pl.min(tokens * (D // D_TILE), pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="hc_post", deps=[deps[i] for i in range(dep_count)]):
        block = pl.tile.get_block_idx()
        block_tiles = (tokens * (D // D_TILE) + workers - 1) // workers
        first = block * block_tiles
        last = pl.min(first + block_tiles, tokens * (D // D_TILE))
        for work in pl.pipeline(first, last, 1, stage=2):
            row = work % tokens
            col = work // tokens * D_TILE
            value = pl.reshape(pl.load(x, [row, col], [1, D_TILE], target_memory=pl.Mem.Vec), [D_TILE])
            streams = pl.load(residual, [row * HC_MULT, col], [HC_MULT, D_TILE], target_memory=pl.Mem.Vec)
            streams = pl.reshape(streams, [HC_MULT * D_TILE])
            mix = pl.reshape(pl.load(comb, [row, 0], [1, HC_MULT * HC_MULT], target_memory=pl.Mem.Vec), [HC_MULT * HC_MULT])
            weights = pl.load(post, [row, 0], [1, 8], valid_shape=[1, HC_MULT], target_memory=pl.Mem.Vec)
            weights = pl.reshape(weights, [8])
            result = pl.create_tile([HC_MULT * D_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            with pl.reg_scope():
                mask = pl.reg.full_mask(lanes=64)
                p0 = pl.reg.broadcast(pl.reg.load(weights, 0, lanes=1), lanes=64, dtype=pl.FP32)
                c00 = pl.reg.broadcast(pl.reg.load(mix, 0, lanes=1), lanes=64, dtype=pl.FP32)
                c10 = pl.reg.broadcast(pl.reg.load(mix, 4, lanes=1), lanes=64, dtype=pl.FP32)
                c20 = pl.reg.broadcast(pl.reg.load(mix, 8, lanes=1), lanes=64, dtype=pl.FP32)
                c30 = pl.reg.broadcast(pl.reg.load(mix, 12, lanes=1), lanes=64, dtype=pl.FP32)
                p1 = pl.reg.broadcast(pl.reg.load(weights, 1, lanes=1), lanes=64, dtype=pl.FP32)
                c01 = pl.reg.broadcast(pl.reg.load(mix, 1, lanes=1), lanes=64, dtype=pl.FP32)
                c11 = pl.reg.broadcast(pl.reg.load(mix, 5, lanes=1), lanes=64, dtype=pl.FP32)
                c21 = pl.reg.broadcast(pl.reg.load(mix, 9, lanes=1), lanes=64, dtype=pl.FP32)
                c31 = pl.reg.broadcast(pl.reg.load(mix, 13, lanes=1), lanes=64, dtype=pl.FP32)
                p2 = pl.reg.broadcast(pl.reg.load(weights, 2, lanes=1), lanes=64, dtype=pl.FP32)
                c02 = pl.reg.broadcast(pl.reg.load(mix, 2, lanes=1), lanes=64, dtype=pl.FP32)
                c12 = pl.reg.broadcast(pl.reg.load(mix, 6, lanes=1), lanes=64, dtype=pl.FP32)
                c22 = pl.reg.broadcast(pl.reg.load(mix, 10, lanes=1), lanes=64, dtype=pl.FP32)
                c32 = pl.reg.broadcast(pl.reg.load(mix, 14, lanes=1), lanes=64, dtype=pl.FP32)
                p3 = pl.reg.broadcast(pl.reg.load(weights, 3, lanes=1), lanes=64, dtype=pl.FP32)
                c03 = pl.reg.broadcast(pl.reg.load(mix, 3, lanes=1), lanes=64, dtype=pl.FP32)
                c13 = pl.reg.broadcast(pl.reg.load(mix, 7, lanes=1), lanes=64, dtype=pl.FP32)
                c23 = pl.reg.broadcast(pl.reg.load(mix, 11, lanes=1), lanes=64, dtype=pl.FP32)
                c33 = pl.reg.broadcast(pl.reg.load(mix, 15, lanes=1), lanes=64, dtype=pl.FP32)
                for part in pl.hardware_loop(D_TILE // 64):
                    i = part * 64
                    activation = pl.reg.convert(pl.reg.load(value, i, lanes=64), dtype=pl.FP32)
                    r0 = pl.reg.load(streams, i, lanes=64)
                    r1 = pl.reg.load(streams, D_TILE + i, lanes=64)
                    r2 = pl.reg.load(streams, 2 * D_TILE + i, lanes=64)
                    r3 = pl.reg.load(streams, 3 * D_TILE + i, lanes=64)
                    acc0 = pl.reg.mul(activation, p0, mask)
                    acc0 = pl.reg.mula(acc0, r0, c00, mask)
                    acc0 = pl.reg.mula(acc0, r1, c10, mask)
                    acc0 = pl.reg.mula(acc0, r2, c20, mask)
                    acc0 = pl.reg.mula(acc0, r3, c30, mask)
                    _store0 = pl.reg.store(result, 0 * D_TILE + i, acc0, mask)
                    acc1 = pl.reg.mul(activation, p1, mask)
                    acc1 = pl.reg.mula(acc1, r0, c01, mask)
                    acc1 = pl.reg.mula(acc1, r1, c11, mask)
                    acc1 = pl.reg.mula(acc1, r2, c21, mask)
                    acc1 = pl.reg.mula(acc1, r3, c31, mask)
                    _store1 = pl.reg.store(result, 1 * D_TILE + i, acc1, mask)
                    acc2 = pl.reg.mul(activation, p2, mask)
                    acc2 = pl.reg.mula(acc2, r0, c02, mask)
                    acc2 = pl.reg.mula(acc2, r1, c12, mask)
                    acc2 = pl.reg.mula(acc2, r2, c22, mask)
                    acc2 = pl.reg.mula(acc2, r3, c32, mask)
                    _store2 = pl.reg.store(result, 2 * D_TILE + i, acc2, mask)
                    acc3 = pl.reg.mul(activation, p3, mask)
                    acc3 = pl.reg.mula(acc3, r0, c03, mask)
                    acc3 = pl.reg.mula(acc3, r1, c13, mask)
                    acc3 = pl.reg.mula(acc3, r2, c23, mask)
                    acc3 = pl.reg.mula(acc3, r3, c33, mask)
                    _store3 = pl.reg.store(result, 3 * D_TILE + i, acc3, mask)
            pl.store(pl.reshape(result, [HC_MULT, D_TILE]), [row * HC_MULT, col], out)
    return output
