# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""按列分配 Q-B 投影，预打包路径可将部分列与索引选择重叠。"""

from __future__ import annotations

import pypto.language as pl
from config import FLASH as M

HEAD_DIM = M.head_dim
ROPE_DIM = M.qk_rope_head_dim
Q_LORA = M.q_lora_rank
Q_B_RECEIVER_READY = 7
PROJ_M_TILE = 80


@pl.jit.inline(auto_scope=False)
def _store_q_b_rope_tail(
    tail: pl.Tile[[M_TILE, ROPE_DIM], pl.FP32, pl.Mem.Acc],  # noqa: F821 - inline constexpr
    cos_tile: pl.Tile[[M_TILE, 32], pl.FP32, pl.Mem.Vec],  # noqa: F821
    sin_tile: pl.Tile[[M_TILE, 32], pl.FP32, pl.Mem.Vec],  # noqa: F821
    output: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
    col: pl.Scalar[pl.INDEX],
    valid_rows: pl.Scalar[pl.INDEX],
    M_TILE: pl.constexpr,
    N_TILE: pl.constexpr,
):
    """Round the full FIFO tile to BF16 and rotate each active row on AIV0."""
    cos_tile = pl.set_validshape(cos_tile, M_TILE, 32)
    sin_tile = pl.set_validshape(sin_tile, M_TILE, 32)
    cos_values = pl.reshape(cos_tile, [M_TILE * 32])
    sin_values = pl.reshape(sin_tile, [M_TILE * 32])
    raw = pl.tile.move(tail, target_memory=pl.Mem.Vec, blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.none_box)
    rounded = pl.cast(raw, pl.BF16, mode="rint")
    source = pl.reshape(rounded, [M_TILE * ROPE_DIM])
    rotated = pl.tile.create([M_TILE * ROPE_DIM], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=64)
        for pair_rows in pl.hardware_loop(M_TILE // 2):
            c = pl.reg.load(cos_values, offset=pair_rows * 64, lanes=64)
            s = pl.reg.load(sin_values, offset=pair_rows * 64, lanes=64)
            raw0 = pl.reg.load(source, offset=pair_rows * 128, lanes=64)
            raw1 = pl.reg.load(source, offset=pair_rows * 128 + 64, lanes=64)
            x0 = pl.reg.convert(raw0, dtype=pl.FP32)
            x1 = pl.reg.convert(raw1, dtype=pl.FP32)
            even, odd = pl.reg.dintlv(x0, x1, full)
            ec = pl.reg.mul(even, c, full)
            os = pl.reg.mul(odd, s, full)
            es = pl.reg.mul(even, s, full)
            oc = pl.reg.mul(odd, c, full)
            real = pl.reg.sub(ec, os, full)
            imag = pl.reg.add(es, oc, full)
            low, high = pl.reg.intlv(real, imag, full)
            bf0 = pl.reg.convert(low, dtype=pl.BF16, rounding="R", saturate=False)
            bf1 = pl.reg.convert(high, dtype=pl.BF16, rounding="R", saturate=False)
            _low = pl.reg.store(rotated, offset=pair_rows * 128, value=bf0)
            _high = pl.reg.store(rotated, offset=pair_rows * 128 + 64, value=bf1)
    result = pl.reshape(rotated, [M_TILE, ROPE_DIM])
    result = pl.set_validshape(result, valid_rows, ROPE_DIM)
    return pl.store(result, [row, col + N_TILE - ROPE_DIM], output)


@pl.jit.inline(auto_scope=False)
def qb_proj(
    payload: pl.Tensor,
    packed_weight: pl.Tensor,
    activation_scale: pl.Tensor,
    weight_scale: pl.Tensor,
    output: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    rows: pl.Scalar[pl.INDEX],
    width: pl.Scalar[pl.INDEX],
    row_start: pl.Scalar[pl.INDEX],
    M_TILE: pl.constexpr,
    N_TILE: pl.constexpr,
    K_TILE: pl.constexpr,
    max_workers: pl.constexpr,
):
    """按完整列网格完成 Q-B 投影。"""
    return qb_project_columns(payload, packed_weight, activation_scale, weight_scale, output, cosine, sine,
                              rows, width, row_start, M_TILE, N_TILE, K_TILE, max_workers, False, "proj_q_b")


@pl.jit.inline
def _qb_panel_column(panel: pl.Scalar[pl.INDEX], n_tile: pl.constexpr, defer_plain_tail: pl.constexpr):
    if defer_plain_tail:
        # 前 32 个头的 64 片连续排布，后 32 个头各跳过留给纯 AIC 的第一片。
        panel = panel + pl.max(panel - 63, 0)
    return pl.max(0, panel) * n_tile


@pl.jit.inline(auto_scope=False)
def qb_project_columns(
    payload: pl.Tensor,
    packed_weight: pl.Tensor,
    activation_scale: pl.Tensor,
    weight_scale: pl.Tensor,
    output: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    rows: pl.Scalar[pl.INDEX],
    width: pl.Scalar[pl.INDEX],
    row_start: pl.Scalar[pl.INDEX],
    M_TILE: pl.constexpr,
    N_TILE: pl.constexpr,
    K_TILE: pl.constexpr,
    max_workers: pl.constexpr,
    defer_plain_tail: pl.constexpr,
    name_hint: pl.constexpr,
):
    """按列分配 Q-B 投影，可将最后 32 个头的不旋转部分留给下一任务。"""
    weight: pl.Tensor[[Q_LORA, packed_weight.shape[1]], pl.FP8E4M3FN, pl.NZ] = packed_weight[:, :]
    scale_width = Q_LORA // 32
    scale_rows = pl.tensor.dim(activation_scale, 1) // scale_width
    scale_matrix = pl.reshape(activation_scale, [scale_rows, scale_width])
    b_bands = weight_scale.shape[1] // 16
    b_packed = pl.tensor.view(weight_scale, [b_bands, 16 * scale_width], layout=pl.ND)
    keep_first_fragments = M_TILE == PROJ_M_TILE or defer_plain_tail
    first_k_slot = 1
    odd_k_slot = 3
    if keep_first_fragments:
        # Pin K0/K128 in L0A slots 0 and 3. The remaining fragments alternate between slots 1 and 2.
        first_k_slot = 0
        odd_k_slot = 2
    capacity = pl.tensor.dim(payload, 0)
    row_tiles = (rows + M_TILE - 1) // M_TILE
    n_tiles = width // N_TILE
    if defer_plain_tail:
        # 后 32 个头各留一个不需要 RoPE 的面板，单独交给纯 AIC。
        n_tiles = n_tiles - 32
    tasks = row_tiles * n_tiles
    workers = pl.max(1, pl.min(tasks, pl.min(max_workers, pl.system.available_cluster_count())))
    lanes = workers
    if row_tiles > 1:
        lanes = pl.max(workers // row_tiles // 2 * 2, 2)
    base_waves = n_tiles // lanes
    extra_lanes = n_tiles % lanes
    for worker in pl.spmd(workers, name_hint=name_hint, sync_start=False, optimizations=[pl.cross_core_slot(slot_num=4)]):
        # AIV0 owns the full RoPE tail and releases its UB to FIX before the first push.
        if pl.tile.get_subblock_idx() == 0:
            pl.system.set_intra_block(Q_B_RECEIVER_READY, pipe=pl.PipeType.V, core_type=pl.KernelType.AIV)
        pl.system.wait_intra_block(Q_B_RECEIVER_READY, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)
        for task in pl.range(worker, row_tiles * lanes, workers):
            row = 0
            n_lane = worker
            if row_tiles > 1:
                row = task // lanes * M_TILE
                n_lane = task % lanes
            # The NZ view needs an explicit nonnegative bound after the lane selection.
            n_lane = pl.max(0, n_lane)
            angle_rows = pl.min(M_TILE, rows - row)
            load_rows = pl.min(M_TILE, capacity - row)
            full_a = pl.load(payload, [row, 0], [M_TILE, Q_LORA], valid_shape=[load_rows, Q_LORA], target_memory=pl.Mem.Mat)
            full_a = pl.set_validshape(full_a, M_TILE, Q_LORA)
            packed = pl.tensor.view(scale_matrix, [M_TILE, scale_width], offsets=[row, 0])
            sa = pl.tensor.view(packed, [M_TILE, scale_width], layout=pl.MX_A_ZZ)
            sa_full = pl.load(sa, [0, 0], [M_TILE, scale_width], valid_shape=[load_rows, scale_width], target_memory=pl.Mem.Mat)
            sa_full = pl.set_validshape(sa_full, M_TILE, scale_width)
            angle_start = row_start + row
            cos_tile = pl.load(cosine, [angle_start, 0], [M_TILE, 32], valid_shape=[angle_rows, 32], target_memory=pl.Mem.Vec)
            sin_tile = pl.load(sine, [angle_start, 0], [M_TILE, 32], valid_shape=[angle_rows, 32], target_memory=pl.Mem.Vec)
            n_stride = pl.max(lanes, 1)
            waves = base_waves
            if n_lane < extra_lanes:
                waves = base_waves + 1
            rope_even_wave = (n_lane * N_TILE + N_TILE) % HEAD_DIM == 0
            rope_odd_wave = ((n_lane + n_stride + 1) * N_TILE) % HEAD_DIM == 0
            for wave in pl.range((waves + 3) // 4):
                if wave * 4 + 3 < waves:
                    col_g0 = _qb_panel_column(n_lane + (wave * 4 + 0) * n_stride, N_TILE, defer_plain_tail)
                    col_g1 = _qb_panel_column(n_lane + (wave * 4 + 1) * n_stride, N_TILE, defer_plain_tail)
                    col_g2 = _qb_panel_column(n_lane + (wave * 4 + 2) * n_stride, N_TILE, defer_plain_tail)
                    col_g3 = _qb_panel_column(n_lane + (wave * 4 + 3) * n_stride, N_TILE, defer_plain_tail)
                    sb_bytes_g0 = pl.tensor.view(b_packed, [N_TILE // 16, 16 * scale_width], offsets=[col_g0 // 16, 0])
                    sb_view_g0 = pl.tensor.view(sb_bytes_g0, [scale_width, N_TILE], layout=pl.MX_B_NN)
                    sb_full_g0 = pl.load(sb_view_g0, [0, 0], [scale_width, N_TILE], target_memory=pl.Mem.Mat)
                    b_pre_0_g0: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[0], pl.Mem.Mat] = pl.load(weight, [0, col_g0], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    b_pre_1_g0: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[1], pl.Mem.Mat] = pl.load(weight, [(2 * K_TILE), col_g0], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    b_next_0_g0: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[2], pl.Mem.Mat] = pl.load(weight, [2 * (2 * K_TILE), col_g0], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    b_next_1_g0: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[3], pl.Mem.Mat] = pl.load(weight, [3 * (2 * K_TILE), col_g0], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    a_l0_0_g0: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[first_k_slot], pl.Mem.Left] = pl.tile.extract(full_a, 0, 0, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_0_g0: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_pre_0_g0, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_0_g0: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2 * first_k_slot], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 0, [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_0_g0: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g0, 0, 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g0: pl.Tile[[M_TILE, N_TILE], pl.FP32, pl.MemRef("qb_acc", slots=2)[0], pl.Mem.Acc] = pl.matmul_mx(a_l0_0_g0, sa_l0_0_g0, b_l0_0_g0, sb_l0_0_g0)
                    a_l0_1_g0: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[3], pl.Mem.Left] = pl.tile.extract(full_a, 0, K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_1_g0: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_pre_0_g0, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_1_g0: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[6], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_1_g0: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g0, (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g0 = pl.matmul_mx_acc(acc_g0, a_l0_1_g0, sa_l0_1_g0, b_l0_1_g0, sb_l0_1_g0)
                    b_next_2_g0: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[0], pl.Mem.Mat] = pl.load(weight, [4 * (2 * K_TILE), col_g0], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    a_l0_2_g0: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 2 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_2_g0: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_pre_1_g0, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_2_g0: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 2 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_2_g0: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g0, 2 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g0 = pl.matmul_mx_acc(acc_g0, a_l0_2_g0, sa_l0_2_g0, b_l0_2_g0, sb_l0_2_g0)
                    a_l0_3_g0: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[odd_k_slot], pl.Mem.Left] = pl.tile.extract(full_a, 0, 3 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_3_g0: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_pre_1_g0, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_3_g0: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2 * odd_k_slot], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 3 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_3_g0: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g0, 3 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g0 = pl.matmul_mx_acc(acc_g0, a_l0_3_g0, sa_l0_3_g0, b_l0_3_g0, sb_l0_3_g0)
                    b_pre_0_g1: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[1], pl.Mem.Mat] = pl.load(weight, [0, col_g1], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    a_l0_4_g0: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 4 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_4_g0: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_0_g0, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_4_g0: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 4 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_4_g0: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g0, 4 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g0 = pl.matmul_mx_acc(acc_g0, a_l0_4_g0, sa_l0_4_g0, b_l0_4_g0, sb_l0_4_g0)
                    a_l0_5_g0: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[odd_k_slot], pl.Mem.Left] = pl.tile.extract(full_a, 0, 5 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_5_g0: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_0_g0, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_5_g0: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2 * odd_k_slot], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 5 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_5_g0: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g0, 5 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g0 = pl.matmul_mx_acc(acc_g0, a_l0_5_g0, sa_l0_5_g0, b_l0_5_g0, sb_l0_5_g0)
                    b_pre_1_g1: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[2], pl.Mem.Mat] = pl.load(weight, [(2 * K_TILE), col_g1], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    sb_bytes_g1 = pl.tensor.view(b_packed, [N_TILE // 16, 16 * scale_width], offsets=[col_g1 // 16, 0])
                    sb_view_g1 = pl.tensor.view(sb_bytes_g1, [scale_width, N_TILE], layout=pl.MX_B_NN)
                    sb_full_g1 = pl.load(sb_view_g1, [0, 0], [scale_width, N_TILE], target_memory=pl.Mem.Mat)
                    a_l0_6_g0: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 6 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_6_g0: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_1_g0, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_6_g0: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 6 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_6_g0: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g0, 6 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g0 = pl.matmul_mx_acc(acc_g0, a_l0_6_g0, sa_l0_6_g0, b_l0_6_g0, sb_l0_6_g0)
                    a_l0_7_g0: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[odd_k_slot], pl.Mem.Left] = pl.tile.extract(full_a, 0, 7 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_7_g0: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_1_g0, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_7_g0: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2 * odd_k_slot], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 7 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_7_g0: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g0, 7 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g0 = pl.matmul_mx_acc(acc_g0, a_l0_7_g0, sa_l0_7_g0, b_l0_7_g0, sb_l0_7_g0)
                    b_next_0_g1: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[3], pl.Mem.Mat] = pl.load(weight, [2 * (2 * K_TILE), col_g1], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    a_l0_8_g0: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 8 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_8_g0: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_2_g0, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_8_g0: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 8 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_8_g0: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g0, 8 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g0 = pl.matmul_mx_acc(acc_g0, a_l0_8_g0, sa_l0_8_g0, b_l0_8_g0, sb_l0_8_g0)
                    a_l0_9_g0: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[odd_k_slot], pl.Mem.Left] = pl.tile.extract(full_a, 0, 9 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_9_g0: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_2_g0, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_9_g0: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2 * odd_k_slot], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 9 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_9_g0: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g0, 9 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g0 = pl.matmul_mx_acc(acc_g0, a_l0_9_g0, sa_l0_9_g0, b_l0_9_g0, sb_l0_9_g0)
                    b_next_1_g1: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[0], pl.Mem.Mat] = pl.load(weight, [3 * (2 * K_TILE), col_g1], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    if (defer_plain_tail and (col_g0 + N_TILE) % HEAD_DIM == 0) or (not defer_plain_tail and rope_even_wave):
                        tail = pl.tile.slice(acc_g0, [M_TILE, ROPE_DIM], [0, N_TILE - ROPE_DIM])
                        prefix = pl.set_validshape(acc_g0, angle_rows, N_TILE - ROPE_DIM)
                        output = pl.store(prefix, [row_start + row, col_g0], output)
                        output = _store_q_b_rope_tail(
                            tail, cos_tile, sin_tile, output, row_start + row, col_g0, angle_rows, M_TILE, N_TILE,
                        )
                    else:
                        valid_acc = pl.set_validshape(acc_g0, angle_rows, N_TILE)
                        output = pl.store(valid_acc, [row_start + row, col_g0], output)
                    a_l0_0_g1, sa_l0_0_g1 = a_l0_0_g0, sa_l0_0_g0
                    if not keep_first_fragments:
                        a_l0_0_g1: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 0, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_0_g1: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_pre_0_g1, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    if not keep_first_fragments:
                        sa_l0_0_g1: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 0, [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_0_g1: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g1, 0, 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g1: pl.Tile[[M_TILE, N_TILE], pl.FP32, pl.MemRef("qb_acc", slots=2)[1], pl.Mem.Acc] = pl.matmul_mx(a_l0_0_g1, sa_l0_0_g1, b_l0_0_g1, sb_l0_0_g1)
                    a_l0_1_g1, sa_l0_1_g1 = a_l0_1_g0, sa_l0_1_g0
                    if not keep_first_fragments:
                        a_l0_1_g1: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[3], pl.Mem.Left] = pl.tile.extract(full_a, 0, K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_1_g1: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_pre_0_g1, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    if not keep_first_fragments:
                        sa_l0_1_g1: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[6], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_1_g1: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g1, (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g1 = pl.matmul_mx_acc(acc_g1, a_l0_1_g1, sa_l0_1_g1, b_l0_1_g1, sb_l0_1_g1)
                    b_next_2_g1: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[1], pl.Mem.Mat] = pl.load(weight, [4 * (2 * K_TILE), col_g1], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    a_l0_2_g1: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 2 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_2_g1: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_pre_1_g1, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_2_g1: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 2 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_2_g1: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g1, 2 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g1 = pl.matmul_mx_acc(acc_g1, a_l0_2_g1, sa_l0_2_g1, b_l0_2_g1, sb_l0_2_g1)
                    a_l0_3_g1: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[odd_k_slot], pl.Mem.Left] = pl.tile.extract(full_a, 0, 3 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_3_g1: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_pre_1_g1, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_3_g1: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2 * odd_k_slot], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 3 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_3_g1: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g1, 3 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g1 = pl.matmul_mx_acc(acc_g1, a_l0_3_g1, sa_l0_3_g1, b_l0_3_g1, sb_l0_3_g1)
                    b_pre_0_g2: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[2], pl.Mem.Mat] = pl.load(weight, [0, col_g2], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    a_l0_4_g1: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 4 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_4_g1: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_0_g1, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_4_g1: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 4 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_4_g1: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g1, 4 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g1 = pl.matmul_mx_acc(acc_g1, a_l0_4_g1, sa_l0_4_g1, b_l0_4_g1, sb_l0_4_g1)
                    a_l0_5_g1: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[odd_k_slot], pl.Mem.Left] = pl.tile.extract(full_a, 0, 5 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_5_g1: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_0_g1, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_5_g1: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2 * odd_k_slot], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 5 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_5_g1: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g1, 5 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g1 = pl.matmul_mx_acc(acc_g1, a_l0_5_g1, sa_l0_5_g1, b_l0_5_g1, sb_l0_5_g1)
                    b_pre_1_g2: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[3], pl.Mem.Mat] = pl.load(weight, [(2 * K_TILE), col_g2], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    sb_bytes_g2 = pl.tensor.view(b_packed, [N_TILE // 16, 16 * scale_width], offsets=[col_g2 // 16, 0])
                    sb_view_g2 = pl.tensor.view(sb_bytes_g2, [scale_width, N_TILE], layout=pl.MX_B_NN)
                    sb_full_g2 = pl.load(sb_view_g2, [0, 0], [scale_width, N_TILE], target_memory=pl.Mem.Mat)
                    a_l0_6_g1: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 6 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_6_g1: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_1_g1, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_6_g1: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 6 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_6_g1: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g1, 6 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g1 = pl.matmul_mx_acc(acc_g1, a_l0_6_g1, sa_l0_6_g1, b_l0_6_g1, sb_l0_6_g1)
                    a_l0_7_g1: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[odd_k_slot], pl.Mem.Left] = pl.tile.extract(full_a, 0, 7 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_7_g1: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_1_g1, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_7_g1: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2 * odd_k_slot], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 7 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_7_g1: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g1, 7 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g1 = pl.matmul_mx_acc(acc_g1, a_l0_7_g1, sa_l0_7_g1, b_l0_7_g1, sb_l0_7_g1)
                    b_next_0_g2: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[0], pl.Mem.Mat] = pl.load(weight, [2 * (2 * K_TILE), col_g2], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    a_l0_8_g1: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 8 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_8_g1: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_2_g1, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_8_g1: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 8 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_8_g1: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g1, 8 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g1 = pl.matmul_mx_acc(acc_g1, a_l0_8_g1, sa_l0_8_g1, b_l0_8_g1, sb_l0_8_g1)
                    a_l0_9_g1: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[odd_k_slot], pl.Mem.Left] = pl.tile.extract(full_a, 0, 9 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_9_g1: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_2_g1, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_9_g1: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2 * odd_k_slot], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 9 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_9_g1: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g1, 9 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g1 = pl.matmul_mx_acc(acc_g1, a_l0_9_g1, sa_l0_9_g1, b_l0_9_g1, sb_l0_9_g1)
                    b_next_1_g2: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[1], pl.Mem.Mat] = pl.load(weight, [3 * (2 * K_TILE), col_g2], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    if (defer_plain_tail and (col_g1 + N_TILE) % HEAD_DIM == 0) or (not defer_plain_tail and rope_odd_wave):
                        tail = pl.tile.slice(acc_g1, [M_TILE, ROPE_DIM], [0, N_TILE - ROPE_DIM])
                        prefix = pl.set_validshape(acc_g1, angle_rows, N_TILE - ROPE_DIM)
                        output = pl.store(prefix, [row_start + row, col_g1], output)
                        output = _store_q_b_rope_tail(
                            tail, cos_tile, sin_tile, output, row_start + row, col_g1, angle_rows, M_TILE, N_TILE,
                        )
                    else:
                        valid_acc = pl.set_validshape(acc_g1, angle_rows, N_TILE)
                        output = pl.store(valid_acc, [row_start + row, col_g1], output)
                    a_l0_0_g2, sa_l0_0_g2 = a_l0_0_g0, sa_l0_0_g0
                    if not keep_first_fragments:
                        a_l0_0_g2: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 0, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_0_g2: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_pre_0_g2, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    if not keep_first_fragments:
                        sa_l0_0_g2: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 0, [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_0_g2: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g2, 0, 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g2: pl.Tile[[M_TILE, N_TILE], pl.FP32, pl.MemRef("qb_acc", slots=2)[0], pl.Mem.Acc] = pl.matmul_mx(a_l0_0_g2, sa_l0_0_g2, b_l0_0_g2, sb_l0_0_g2)
                    a_l0_1_g2, sa_l0_1_g2 = a_l0_1_g0, sa_l0_1_g0
                    if not keep_first_fragments:
                        a_l0_1_g2: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[3], pl.Mem.Left] = pl.tile.extract(full_a, 0, K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_1_g2: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_pre_0_g2, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    if not keep_first_fragments:
                        sa_l0_1_g2: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[6], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_1_g2: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g2, (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g2 = pl.matmul_mx_acc(acc_g2, a_l0_1_g2, sa_l0_1_g2, b_l0_1_g2, sb_l0_1_g2)
                    b_next_2_g2: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[2], pl.Mem.Mat] = pl.load(weight, [4 * (2 * K_TILE), col_g2], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    a_l0_2_g2: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 2 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_2_g2: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_pre_1_g2, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_2_g2: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 2 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_2_g2: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g2, 2 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g2 = pl.matmul_mx_acc(acc_g2, a_l0_2_g2, sa_l0_2_g2, b_l0_2_g2, sb_l0_2_g2)
                    a_l0_3_g2: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[odd_k_slot], pl.Mem.Left] = pl.tile.extract(full_a, 0, 3 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_3_g2: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_pre_1_g2, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_3_g2: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2 * odd_k_slot], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 3 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_3_g2: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g2, 3 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g2 = pl.matmul_mx_acc(acc_g2, a_l0_3_g2, sa_l0_3_g2, b_l0_3_g2, sb_l0_3_g2)
                    b_pre_0_g3: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[3], pl.Mem.Mat] = pl.load(weight, [0, col_g3], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    a_l0_4_g2: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 4 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_4_g2: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_0_g2, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_4_g2: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 4 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_4_g2: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g2, 4 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g2 = pl.matmul_mx_acc(acc_g2, a_l0_4_g2, sa_l0_4_g2, b_l0_4_g2, sb_l0_4_g2)
                    a_l0_5_g2: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[odd_k_slot], pl.Mem.Left] = pl.tile.extract(full_a, 0, 5 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_5_g2: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_0_g2, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_5_g2: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2 * odd_k_slot], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 5 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_5_g2: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g2, 5 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g2 = pl.matmul_mx_acc(acc_g2, a_l0_5_g2, sa_l0_5_g2, b_l0_5_g2, sb_l0_5_g2)
                    b_pre_1_g3: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[0], pl.Mem.Mat] = pl.load(weight, [(2 * K_TILE), col_g3], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    sb_bytes_g3 = pl.tensor.view(b_packed, [N_TILE // 16, 16 * scale_width], offsets=[col_g3 // 16, 0])
                    sb_view_g3 = pl.tensor.view(sb_bytes_g3, [scale_width, N_TILE], layout=pl.MX_B_NN)
                    sb_full_g3 = pl.load(sb_view_g3, [0, 0], [scale_width, N_TILE], target_memory=pl.Mem.Mat)
                    a_l0_6_g2: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 6 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_6_g2: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_1_g2, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_6_g2: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 6 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_6_g2: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g2, 6 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g2 = pl.matmul_mx_acc(acc_g2, a_l0_6_g2, sa_l0_6_g2, b_l0_6_g2, sb_l0_6_g2)
                    a_l0_7_g2: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[odd_k_slot], pl.Mem.Left] = pl.tile.extract(full_a, 0, 7 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_7_g2: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_1_g2, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_7_g2: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2 * odd_k_slot], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 7 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_7_g2: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g2, 7 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g2 = pl.matmul_mx_acc(acc_g2, a_l0_7_g2, sa_l0_7_g2, b_l0_7_g2, sb_l0_7_g2)
                    b_next_0_g3: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[1], pl.Mem.Mat] = pl.load(weight, [2 * (2 * K_TILE), col_g3], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    a_l0_8_g2: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 8 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_8_g2: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_2_g2, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_8_g2: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 8 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_8_g2: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g2, 8 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g2 = pl.matmul_mx_acc(acc_g2, a_l0_8_g2, sa_l0_8_g2, b_l0_8_g2, sb_l0_8_g2)
                    a_l0_9_g2: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[odd_k_slot], pl.Mem.Left] = pl.tile.extract(full_a, 0, 9 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_9_g2: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_2_g2, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_9_g2: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2 * odd_k_slot], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 9 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_9_g2: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g2, 9 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g2 = pl.matmul_mx_acc(acc_g2, a_l0_9_g2, sa_l0_9_g2, b_l0_9_g2, sb_l0_9_g2)
                    b_next_1_g3: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[2], pl.Mem.Mat] = pl.load(weight, [3 * (2 * K_TILE), col_g3], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    if (defer_plain_tail and (col_g2 + N_TILE) % HEAD_DIM == 0) or (not defer_plain_tail and rope_even_wave):
                        tail = pl.tile.slice(acc_g2, [M_TILE, ROPE_DIM], [0, N_TILE - ROPE_DIM])
                        prefix = pl.set_validshape(acc_g2, angle_rows, N_TILE - ROPE_DIM)
                        output = pl.store(prefix, [row_start + row, col_g2], output)
                        output = _store_q_b_rope_tail(
                            tail, cos_tile, sin_tile, output, row_start + row, col_g2, angle_rows, M_TILE, N_TILE,
                        )
                    else:
                        valid_acc = pl.set_validshape(acc_g2, angle_rows, N_TILE)
                        output = pl.store(valid_acc, [row_start + row, col_g2], output)
                    a_l0_0_g3, sa_l0_0_g3 = a_l0_0_g0, sa_l0_0_g0
                    if not keep_first_fragments:
                        a_l0_0_g3: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 0, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_0_g3: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_pre_0_g3, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    if not keep_first_fragments:
                        sa_l0_0_g3: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 0, [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_0_g3: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g3, 0, 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g3: pl.Tile[[M_TILE, N_TILE], pl.FP32, pl.MemRef("qb_acc", slots=2)[1], pl.Mem.Acc] = pl.matmul_mx(a_l0_0_g3, sa_l0_0_g3, b_l0_0_g3, sb_l0_0_g3)
                    a_l0_1_g3, sa_l0_1_g3 = a_l0_1_g0, sa_l0_1_g0
                    if not keep_first_fragments:
                        a_l0_1_g3: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[3], pl.Mem.Left] = pl.tile.extract(full_a, 0, K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_1_g3: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_pre_0_g3, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    if not keep_first_fragments:
                        sa_l0_1_g3: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[6], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_1_g3: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g3, (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g3 = pl.matmul_mx_acc(acc_g3, a_l0_1_g3, sa_l0_1_g3, b_l0_1_g3, sb_l0_1_g3)
                    b_next_2_g3: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[3], pl.Mem.Mat] = pl.load(weight, [4 * (2 * K_TILE), col_g3], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    a_l0_2_g3: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 2 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_2_g3: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_pre_1_g3, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_2_g3: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 2 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_2_g3: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g3, 2 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g3 = pl.matmul_mx_acc(acc_g3, a_l0_2_g3, sa_l0_2_g3, b_l0_2_g3, sb_l0_2_g3)
                    a_l0_3_g3: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[odd_k_slot], pl.Mem.Left] = pl.tile.extract(full_a, 0, 3 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_3_g3: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_pre_1_g3, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_3_g3: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2 * odd_k_slot], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 3 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_3_g3: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g3, 3 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g3 = pl.matmul_mx_acc(acc_g3, a_l0_3_g3, sa_l0_3_g3, b_l0_3_g3, sb_l0_3_g3)
                    a_l0_4_g3: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 4 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_4_g3: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_0_g3, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_4_g3: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 4 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_4_g3: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g3, 4 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g3 = pl.matmul_mx_acc(acc_g3, a_l0_4_g3, sa_l0_4_g3, b_l0_4_g3, sb_l0_4_g3)
                    a_l0_5_g3: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[odd_k_slot], pl.Mem.Left] = pl.tile.extract(full_a, 0, 5 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_5_g3: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_0_g3, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_5_g3: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2 * odd_k_slot], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 5 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_5_g3: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g3, 5 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g3 = pl.matmul_mx_acc(acc_g3, a_l0_5_g3, sa_l0_5_g3, b_l0_5_g3, sb_l0_5_g3)
                    a_l0_6_g3: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 6 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_6_g3: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_1_g3, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_6_g3: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 6 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_6_g3: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g3, 6 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g3 = pl.matmul_mx_acc(acc_g3, a_l0_6_g3, sa_l0_6_g3, b_l0_6_g3, sb_l0_6_g3)
                    a_l0_7_g3: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[odd_k_slot], pl.Mem.Left] = pl.tile.extract(full_a, 0, 7 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_7_g3: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_1_g3, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_7_g3: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2 * odd_k_slot], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 7 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_7_g3: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g3, 7 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g3 = pl.matmul_mx_acc(acc_g3, a_l0_7_g3, sa_l0_7_g3, b_l0_7_g3, sb_l0_7_g3)
                    a_l0_8_g3: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 8 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_8_g3: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_2_g3, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_8_g3: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 8 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_8_g3: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_g3, 8 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g3 = pl.matmul_mx_acc(acc_g3, a_l0_8_g3, sa_l0_8_g3, b_l0_8_g3, sb_l0_8_g3)
                    a_l0_9_g3: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[odd_k_slot], pl.Mem.Left] = pl.tile.extract(full_a, 0, 9 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                    b_l0_9_g3: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_2_g3, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                    sa_l0_9_g3: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2 * odd_k_slot], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 9 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                    sb_l0_9_g3: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_g3, 9 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                    acc_g3 = pl.matmul_mx_acc(acc_g3, a_l0_9_g3, sa_l0_9_g3, b_l0_9_g3, sb_l0_9_g3)
                    if (defer_plain_tail and (col_g3 + N_TILE) % HEAD_DIM == 0) or (not defer_plain_tail and rope_odd_wave):
                        tail = pl.tile.slice(acc_g3, [M_TILE, ROPE_DIM], [0, N_TILE - ROPE_DIM])
                        prefix = pl.set_validshape(acc_g3, angle_rows, N_TILE - ROPE_DIM)
                        output = pl.store(prefix, [row_start + row, col_g3], output)
                        output = _store_q_b_rope_tail(
                            tail, cos_tile, sin_tile, output, row_start + row, col_g3, angle_rows, M_TILE, N_TILE,
                        )
                    else:
                        valid_acc = pl.set_validshape(acc_g3, angle_rows, N_TILE)
                        output = pl.store(valid_acc, [row_start + row, col_g3], output)
                else:
                    for remainder in pl.range(4):
                        if wave * 4 + remainder < waves:
                            col_tail4 = _qb_panel_column(n_lane + (wave * 4 + remainder) * n_stride, N_TILE, defer_plain_tail)
                            sb_bytes_tail4 = pl.tensor.view(b_packed, [N_TILE // 16, 16 * scale_width], offsets=[col_tail4 // 16, 0])
                            sb_view_tail4 = pl.tensor.view(sb_bytes_tail4, [scale_width, N_TILE], layout=pl.MX_B_NN)
                            sb_full_tail4 = pl.load(sb_view_tail4, [0, 0], [scale_width, N_TILE], target_memory=pl.Mem.Mat)
                            b_pre_0_tail4: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[0], pl.Mem.Mat] = pl.load(weight, [0, col_tail4], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                            b_pre_1_tail4: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[1], pl.Mem.Mat] = pl.load(weight, [(2 * K_TILE), col_tail4], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                            a_l0_0_tail4: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 0, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                            b_l0_0_tail4: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_pre_0_tail4, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                            sa_l0_0_tail4: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 0, [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                            sb_l0_0_tail4: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_tail4, 0, 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                            acc_tail4: pl.Tile[[M_TILE, N_TILE], pl.FP32, pl.MemRef("qb_acc", slots=2)[0], pl.Mem.Acc] = pl.matmul_mx(a_l0_0_tail4, sa_l0_0_tail4, b_l0_0_tail4, sb_l0_0_tail4)
                            a_l0_1_tail4: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[3], pl.Mem.Left] = pl.tile.extract(full_a, 0, K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                            b_l0_1_tail4: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_pre_0_tail4, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                            sa_l0_1_tail4: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[6], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                            sb_l0_1_tail4: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_tail4, (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                            acc_tail4 = pl.matmul_mx_acc(acc_tail4, a_l0_1_tail4, sa_l0_1_tail4, b_l0_1_tail4, sb_l0_1_tail4)
                            b_next_0_tail4: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[0], pl.Mem.Mat] = pl.load(weight, [2 * (2 * K_TILE), col_tail4], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                            a_l0_2_tail4: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 2 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                            b_l0_2_tail4: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_pre_1_tail4, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                            sa_l0_2_tail4: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 2 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                            sb_l0_2_tail4: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_tail4, 2 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                            acc_tail4 = pl.matmul_mx_acc(acc_tail4, a_l0_2_tail4, sa_l0_2_tail4, b_l0_2_tail4, sb_l0_2_tail4)
                            a_l0_3_tail4: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[3], pl.Mem.Left] = pl.tile.extract(full_a, 0, 3 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                            b_l0_3_tail4: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_pre_1_tail4, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                            sa_l0_3_tail4: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[6], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 3 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                            sb_l0_3_tail4: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_tail4, 3 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                            acc_tail4 = pl.matmul_mx_acc(acc_tail4, a_l0_3_tail4, sa_l0_3_tail4, b_l0_3_tail4, sb_l0_3_tail4)
                            b_next_1_tail4: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[1], pl.Mem.Mat] = pl.load(weight, [3 * (2 * K_TILE), col_tail4], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                            a_l0_4_tail4: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 4 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                            b_l0_4_tail4: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_0_tail4, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                            sa_l0_4_tail4: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 4 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                            sb_l0_4_tail4: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_tail4, 4 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                            acc_tail4 = pl.matmul_mx_acc(acc_tail4, a_l0_4_tail4, sa_l0_4_tail4, b_l0_4_tail4, sb_l0_4_tail4)
                            a_l0_5_tail4: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[3], pl.Mem.Left] = pl.tile.extract(full_a, 0, 5 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                            b_l0_5_tail4: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_0_tail4, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                            sa_l0_5_tail4: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[6], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 5 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                            sb_l0_5_tail4: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_tail4, 5 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                            acc_tail4 = pl.matmul_mx_acc(acc_tail4, a_l0_5_tail4, sa_l0_5_tail4, b_l0_5_tail4, sb_l0_5_tail4)
                            b_next_2_tail4: pl.Tile[[(2 * K_TILE), N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l1", slots=4)[0], pl.Mem.Mat] = pl.load(weight, [4 * (2 * K_TILE), col_tail4], [(2 * K_TILE), N_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                            a_l0_6_tail4: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 6 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                            b_l0_6_tail4: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_1_tail4, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                            sa_l0_6_tail4: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 6 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                            sb_l0_6_tail4: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_tail4, 6 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                            acc_tail4 = pl.matmul_mx_acc(acc_tail4, a_l0_6_tail4, sa_l0_6_tail4, b_l0_6_tail4, sb_l0_6_tail4)
                            a_l0_7_tail4: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[3], pl.Mem.Left] = pl.tile.extract(full_a, 0, 7 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                            b_l0_7_tail4: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_1_tail4, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                            sa_l0_7_tail4: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[6], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 7 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                            sb_l0_7_tail4: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_tail4, 7 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                            acc_tail4 = pl.matmul_mx_acc(acc_tail4, a_l0_7_tail4, sa_l0_7_tail4, b_l0_7_tail4, sb_l0_7_tail4)
                            a_l0_8_tail4: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(full_a, 0, 8 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                            b_l0_8_tail4: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b_next_2_tail4, 0, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                            sa_l0_8_tail4: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[2], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 8 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                            sb_l0_8_tail4: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[0], pl.Mem.RightScale] = pl.tile.extract(sb_full_tail4, 8 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                            acc_tail4 = pl.matmul_mx_acc(acc_tail4, a_l0_8_tail4, sa_l0_8_tail4, b_l0_8_tail4, sb_l0_8_tail4)
                            a_l0_9_tail4: pl.Tile[[M_TILE, K_TILE], pl.FP8E4M3FN, pl.MemRef("a_l0", slots=4)[3], pl.Mem.Left] = pl.tile.extract(full_a, 0, 9 * K_TILE, [M_TILE, K_TILE], target_memory=pl.Mem.Left)
                            b_l0_9_tail4: pl.Tile[[K_TILE, N_TILE], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b_next_2_tail4, K_TILE, 0, [K_TILE, N_TILE], target_memory=pl.Mem.Right)
                            sa_l0_9_tail4: pl.Tile[[M_TILE, (K_TILE // 32)], pl.FP8E8M0, pl.MemRef("sa_l0", slots=8)[6], pl.Mem.LeftScale] = pl.tile.extract(sa_full, 0, 9 * (K_TILE // 32), [M_TILE, (K_TILE // 32)], target_memory=pl.Mem.LeftScale)
                            sb_l0_9_tail4: pl.Tile[[(K_TILE // 32), N_TILE], pl.FP8E8M0, pl.MemRef("sb_l0", slots=4)[2], pl.Mem.RightScale] = pl.tile.extract(sb_full_tail4, 9 * (K_TILE // 32), 0, [(K_TILE // 32), N_TILE], target_memory=pl.Mem.RightScale)
                            acc_tail4 = pl.matmul_mx_acc(acc_tail4, a_l0_9_tail4, sa_l0_9_tail4, b_l0_9_tail4, sb_l0_9_tail4)
                            if (col_tail4 + N_TILE) % HEAD_DIM == 0:
                                tail = pl.tile.slice(acc_tail4, [M_TILE, ROPE_DIM], [0, N_TILE - ROPE_DIM])
                                prefix = pl.set_validshape(acc_tail4, angle_rows, N_TILE - ROPE_DIM)
                                output = pl.store(prefix, [row_start + row, col_tail4], output)
                                output = _store_q_b_rope_tail(
                                    tail, cos_tile, sin_tile, output, row_start + row, col_tail4, angle_rows, M_TILE, N_TILE,
                                )
                            else:
                                valid_acc = pl.set_validshape(acc_tail4, angle_rows, N_TILE)
                                output = pl.store(valid_acc, [row_start + row, col_tail4], output)
    return output
