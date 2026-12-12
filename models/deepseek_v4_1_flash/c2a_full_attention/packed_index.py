# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""在同一物理页内分别存放索引 K 和量化因子，按页分配写回任务。"""

from __future__ import annotations

import pypto.language as pl
from config import B_DYN, FLASH, INDEX_CACHE_GROUP, TABLE_DYN, T_DYN
from lightning_indexer import idx_q_pypto
from decode_indexer import _select_qli_attention, project_index_key, project_index_weights

D = FLASH.hidden_size
HEAD_DIM = FLASH.head_dim
INDEX_H = FLASH.index_n_heads
INDEX_DIM = FLASH.index_head_dim
INDEX_TOPK = FLASH.index_topk
Q_LORA = FLASH.q_lora_rank
ROPE_DIM = FLASH.qk_rope_head_dim
INDEX_KEY_EPS = FLASH.rms_norm_eps
_SCALE_COUNT = INDEX_DIM // INDEX_CACHE_GROUP
INDEX_PROJ_K_TILE = 256
INDEX_KEY_BYTE_TILE = 256
INDEX_KEY_ROW_TILE = 8
INDEX_KEY_SLOT_TILE = 32


@pl.jit.inline(auto_scope=False)
def publish_index_rows(
    source: pl.Tensor[[T_DYN, INDEX_DIM], pl.BF16],
    weight: pl.Tensor[[INDEX_DIM], pl.BF16],
    cosine: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    sine: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    slots: pl.Tensor[[T_DYN], pl.INT64],
    cache: pl.Tensor,
    scales: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    packed_pages: pl.constexpr = False,
):
    return publish_index_pages(source, weight, cosine, sine, slots, cache, scales, num_tokens, packed_pages, 4, 128)


@pl.jit.inline
def _publish_index_worker(source: pl.Tensor, weight: pl.Tensor, cosine: pl.Tensor, sine: pl.Tensor,
                         slots_matrix: pl.Tensor, data_rows: pl.Tensor, scale_rows: pl.Tensor,
                         num_tokens: pl.Scalar[pl.INT32], page_rows: pl.Scalar[pl.INDEX],
                         worker: pl.Scalar[pl.INDEX], workers: pl.Scalar[pl.INDEX],
                         source_row_offset: pl.Scalar[pl.INDEX], packed_pages: pl.constexpr,
                         owner_rows: pl.constexpr, plan_capacity: pl.constexpr):
    """同一物理页由同一个向量核按原 token 次序写入。"""
    gamma_tile = pl.load(weight, [0], [INDEX_DIM], target_memory=pl.MemorySpace.Vec)
    source_batch = pl.tile.create(
        [INDEX_KEY_ROW_TILE, INDEX_DIM], pl.BF16,
        target_memory=pl.MemorySpace.Vec,
    )
    cosine_batch = pl.tile.create(
        [INDEX_KEY_ROW_TILE, ROPE_DIM // 2], pl.FP32,
        target_memory=pl.MemorySpace.Vec,
    )
    sine_batch = pl.tile.create(
        [INDEX_KEY_ROW_TILE, ROPE_DIM // 2], pl.FP32,
        target_memory=pl.MemorySpace.Vec,
    )
    payload_batch = pl.tile.full([INDEX_KEY_ROW_TILE, INDEX_KEY_BYTE_TILE], dtype=pl.UINT8, value=0)
    scale_batch = pl.tile.full([INDEX_KEY_ROW_TILE, INDEX_KEY_BYTE_TILE], dtype=pl.UINT8, value=0)
    slots_buffer = pl.tile.create([1, INDEX_KEY_SLOT_TILE], pl.INT64, target_memory=pl.MemorySpace.Vec)
    targets = pl.array.create(INDEX_KEY_ROW_TILE, pl.INT64)
    if plan_capacity > 0:
        # 在 AIC 投影期间选出本 AIV 的行，物理页内保持原 token 次序。
        all_slots = pl.load(slots_matrix, [0, 0], [1, plan_capacity], valid_shape=[1, num_tokens],
                            target_memory=pl.Mem.Vec)
        row_ids = pl.array.create(plan_capacity, pl.INT32)
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.S, 7)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.S, 7)
        for (scan, count) in pl.while_(init_values=(pl.cast(0, pl.INDEX), pl.cast(0, pl.INDEX))):
            pl.cond(scan < num_tokens)
            slot_id = pl.tile.read(all_slots, [0, scan])
            next_count = count
            if slot_id >= 0 and (pl.cast(slot_id, pl.INDEX) // owner_rows) % workers == worker:
                row_ids[count] = pl.cast(scan, pl.INT32)
                next_count = count + 1
            _scanned, scan_limit = pl.yield_(scan + 1, next_count)
        if pl.tile.get_subblock_idx() == 0:
            pl.system.wait_intra_block(2, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
        else:
            pl.system.wait_intra_block(18, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
    else:
        scan_limit = pl.cast(num_tokens, pl.INDEX)
    for (batch_cursor,) in pl.while_(init_values=(pl.cast(0, pl.INDEX),)):
        pl.cond(batch_cursor < scan_limit)
        for (scan_cursor, pending) in pl.while_(init_values=(batch_cursor, pl.cast(0, pl.INDEX))):
            pl.cond(scan_cursor < scan_limit and pending < INDEX_KEY_ROW_TILE)
            next_pending = pending
            if plan_capacity > 0:
                row_id = pl.cast(row_ids[scan_cursor], pl.INDEX)
                slot_i64 = pl.tile.read(all_slots, [0, row_id])
            else:
                row_id = scan_cursor
                slot_lane = scan_cursor % INDEX_KEY_SLOT_TILE
                if slot_lane == 0:
                    slot_count = pl.min(INDEX_KEY_SLOT_TILE, num_tokens - scan_cursor)
                    loaded_slots = pl.tile.gather_row(
                        slots_buffer, slots_matrix,
                        [0, 0], [0, scan_cursor], [1, INDEX_KEY_SLOT_TILE],
                        valid_shape=[1, slot_count],
                    )
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.S, 7)
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.S, 7)
                slot_i64 = pl.tile.read(slots_buffer, [0, slot_lane])
            if slot_i64 >= 0:
                slot = pl.cast(slot_i64, pl.INDEX)
                if plan_capacity > 0 or (slot // owner_rows) % workers == worker:
                    targets[pending] = slot_i64
                    loaded_source = pl.tile.gather_row(
                        source_batch, source,
                        [pending, 0], [source_row_offset + row_id, 0], [1, INDEX_DIM],
                    )
                    loaded_cosine = pl.tile.gather_row(
                        cosine_batch, cosine,
                        [pending, 0], [row_id, 0], [1, ROPE_DIM // 2],
                    )
                    loaded_sine = pl.tile.gather_row(
                        sine_batch, sine,
                        [pending, 0], [row_id, 0], [1, ROPE_DIM // 2],
                    )
                    next_pending = pending + 1
            next_scan = scan_cursor + 1
            final_scan, final_pending = pl.yield_(next_scan, next_pending)
        if final_pending > 0:
            source_values = pl.reshape(source_batch, [INDEX_KEY_ROW_TILE * INDEX_DIM])
            cosine_values = pl.reshape(cosine_batch, [INDEX_KEY_ROW_TILE * (ROPE_DIM // 2)])
            sine_values = pl.reshape(sine_batch, [INDEX_KEY_ROW_TILE * (ROPE_DIM // 2)])
            payload_values = pl.reshape(payload_batch, [INDEX_KEY_ROW_TILE * INDEX_KEY_BYTE_TILE])
            scale_values = pl.reshape(scale_batch, [INDEX_KEY_ROW_TILE * INDEX_KEY_BYTE_TILE])
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.S, 1)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.S, 1)
            with pl.reg_scope():
                full = pl.reg.full_mask(lanes=64)
                lower = pl.reg.active_mask(32, lanes=64)
                one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
                cos_index = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
                cos_mask = pl.reg.broadcast(31, lanes=64, dtype=pl.UINT32)
                cos_index = pl.reg.bitwise_and(cos_index, cos_mask)
                gamma0_bf = pl.reg.load(gamma_tile, offset=0, lanes=64)
                gamma0 = pl.reg.convert(gamma0_bf, dtype=pl.FP32)
                gamma1_bf = pl.reg.load(gamma_tile, offset=64, lanes=64)
                gamma1 = pl.reg.convert(gamma1_bf, dtype=pl.FP32)
                first_index = pl.reg.broadcast(0, lanes=64, dtype=pl.INT32)
                second_index = pl.reg.broadcast(32, lanes=64, dtype=pl.INT32)
                for row in pl.hardware_loop(final_pending):
                    cos_offset = pl.cast(row * (ROPE_DIM // 2), pl.UINT32)
                    row_cos_index = pl.reg.adds(cos_index, cos_offset, full)
                    cosv = pl.reg.gather(cosine_values, row_cos_index, full)
                    sinv = pl.reg.gather(sine_values, row_cos_index, full)

                    # Convert BF16 source values to FP32.
                    source0_bf = pl.reg.load(source_values, offset=row * INDEX_DIM, lanes=64)
                    source0 = pl.reg.convert(source0_bf, dtype=pl.FP32)
                    square0 = pl.reg.mul(source0, source0)
                    source1_bf = pl.reg.load(source_values, offset=row * INDEX_DIM + 64, lanes=64)
                    source1 = pl.reg.convert(source1_bf, dtype=pl.FP32)
                    square1 = pl.reg.mul(source1, source1)

                    # Reduce each 64-lane half before combining the two sums.
                    sum0 = pl.reg.reduce_sum(square0, full, reassoc=True)
                    sum1 = pl.reg.reduce_sum(square1, full, reassoc=True)
                    sum0_full = pl.reg.broadcast(sum0, lanes=64, dtype=pl.FP32)
                    sum1_full = pl.reg.broadcast(sum1, lanes=64, dtype=pl.FP32)
                    square_sum = pl.reg.add(sum0_full, sum1_full)
                    mean = pl.reg.muls(square_sum, 0.0078125, full)
                    shifted = pl.reg.adds(mean, INDEX_KEY_EPS, full)
                    denominator = pl.reg.sqrt(shifted)
                    inverse = pl.reg.div(one, denominator)

                    # Normalize segment 0 and round through BF16.
                    values0 = pl.reg.mul(source0, inverse)
                    values0 = pl.reg.mul(values0, gamma0)
                    values0_bf = pl.reg.convert(values0, dtype=pl.BF16, rounding="R", saturate=False)
                    values0 = pl.reg.convert(values0_bf, dtype=pl.FP32)
                    maximum0 = pl.reg.abs(values0)
                    group_max0 = pl.reg.reduce_max(maximum0, full, group_size=32)
                    maximum0 = pl.reg.group_broadcast(group_max0, lanes=64)
                    maximum0 = pl.reg.maximums(maximum0, 7.052966104933725e-38, full)
                    raw_scale0 = pl.reg.muls(maximum0, 0.16666666666666666, full)
                    scale_bits0 = pl.reg.interpret_cast(raw_scale0, dtype=pl.INT32)
                    scale_bits0 = pl.reg.adds(scale_bits0, 8388607, full)
                    exponent0 = pl.reg.shift_rights(scale_bits0, 23, full)
                    factor_bits0 = pl.reg.shift_lefts(exponent0, 23, full)
                    factor0 = pl.reg.interpret_cast(factor_bits0, dtype=pl.FP32)
                    normalized0 = pl.reg.div(values0, factor0)
                    magnitude0 = pl.reg.abs(normalized0)
                    codes0 = pl.reg.broadcast(0, lanes=64, dtype=pl.INT32)
                    selected0_1 = pl.reg.compares(magnitude0, 0.25, full, predicate="gt")
                    level0_1 = pl.reg.broadcast(1, lanes=64, dtype=pl.INT32)
                    codes0 = pl.reg.select(selected0_1, level0_1, codes0)
                    selected0_2 = pl.reg.compares(magnitude0, 0.75, full, predicate="ge")
                    level0_2 = pl.reg.broadcast(2, lanes=64, dtype=pl.INT32)
                    codes0 = pl.reg.select(selected0_2, level0_2, codes0)
                    selected0_3 = pl.reg.compares(magnitude0, 1.25, full, predicate="gt")
                    level0_3 = pl.reg.broadcast(3, lanes=64, dtype=pl.INT32)
                    codes0 = pl.reg.select(selected0_3, level0_3, codes0)
                    selected0_4 = pl.reg.compares(magnitude0, 1.75, full, predicate="ge")
                    level0_4 = pl.reg.broadcast(4, lanes=64, dtype=pl.INT32)
                    codes0 = pl.reg.select(selected0_4, level0_4, codes0)
                    selected0_5 = pl.reg.compares(magnitude0, 2.5, full, predicate="gt")
                    level0_5 = pl.reg.broadcast(5, lanes=64, dtype=pl.INT32)
                    codes0 = pl.reg.select(selected0_5, level0_5, codes0)
                    selected0_6 = pl.reg.compares(magnitude0, 3.5, full, predicate="ge")
                    level0_6 = pl.reg.broadcast(6, lanes=64, dtype=pl.INT32)
                    codes0 = pl.reg.select(selected0_6, level0_6, codes0)
                    selected0_7 = pl.reg.compares(magnitude0, 5.0, full, predicate="gt")
                    level0_7 = pl.reg.broadcast(7, lanes=64, dtype=pl.INT32)
                    codes0 = pl.reg.select(selected0_7, level0_7, codes0)
                    sign0 = pl.reg.interpret_cast(normalized0, dtype=pl.INT32)
                    sign0 = pl.reg.shift_rights(sign0, 28, full)
                    sign_mask0 = pl.reg.broadcast(8, lanes=64, dtype=pl.INT32)
                    sign0 = pl.reg.bitwise_and(sign0, sign_mask0)
                    codes0 = pl.reg.bitwise_or(codes0, sign0)
                    low0, high0 = pl.reg.dintlv(codes0, codes0, full)
                    high0 = pl.reg.shift_lefts(high0, 4, lower)
                    packed0 = pl.reg.bitwise_or(low0, high0)
                    packed0 = pl.reg.convert(packed0, dtype=pl.INT8, saturate=False)
                    packed0 = pl.reg.interpret_cast(packed0, dtype=pl.UINT8)
                    stored_payload0 = pl.reg.store(payload_values, offset=row * INDEX_KEY_BYTE_TILE, value=packed0, mask=lower)

                    # Normalize segment 1 and round through BF16.
                    values1 = pl.reg.mul(source1, inverse)
                    values1 = pl.reg.mul(values1, gamma1)
                    values1_bf = pl.reg.convert(values1, dtype=pl.BF16, rounding="R", saturate=False)
                    values1 = pl.reg.convert(values1_bf, dtype=pl.FP32)
                    # Rotate adjacent pairs in the trailing 64 lanes without FMA contraction.
                    even, odd = pl.reg.dintlv(values1, values1, full)
                    real_a = pl.reg.mul(even, cosv)
                    real_b = pl.reg.mul(odd, sinv)
                    imag_a = pl.reg.mul(even, sinv)
                    imag_b = pl.reg.mul(odd, cosv)
                    real = pl.reg.sub(real_a, real_b)
                    imag = pl.reg.add(imag_a, imag_b)
                    rotated, unused = pl.reg.intlv(real, imag, full)
                    rotated_bf = pl.reg.convert(rotated, dtype=pl.BF16, rounding="R", saturate=False)
                    rotated = pl.reg.convert(rotated_bf, dtype=pl.FP32)
                    maximum1 = pl.reg.abs(rotated)
                    group_max1 = pl.reg.reduce_max(maximum1, full, group_size=32)
                    maximum1 = pl.reg.group_broadcast(group_max1, lanes=64)
                    maximum1 = pl.reg.maximums(maximum1, 7.052966104933725e-38, full)
                    raw_scale1 = pl.reg.muls(maximum1, 0.16666666666666666, full)
                    scale_bits1 = pl.reg.interpret_cast(raw_scale1, dtype=pl.INT32)
                    scale_bits1 = pl.reg.adds(scale_bits1, 8388607, full)
                    exponent1 = pl.reg.shift_rights(scale_bits1, 23, full)
                    factor_bits1 = pl.reg.shift_lefts(exponent1, 23, full)
                    factor1 = pl.reg.interpret_cast(factor_bits1, dtype=pl.FP32)
                    normalized1 = pl.reg.div(rotated, factor1)
                    magnitude1 = pl.reg.abs(normalized1)
                    codes1 = pl.reg.broadcast(0, lanes=64, dtype=pl.INT32)
                    selected1_1 = pl.reg.compares(magnitude1, 0.25, full, predicate="gt")
                    level1_1 = pl.reg.broadcast(1, lanes=64, dtype=pl.INT32)
                    codes1 = pl.reg.select(selected1_1, level1_1, codes1)
                    selected1_2 = pl.reg.compares(magnitude1, 0.75, full, predicate="ge")
                    level1_2 = pl.reg.broadcast(2, lanes=64, dtype=pl.INT32)
                    codes1 = pl.reg.select(selected1_2, level1_2, codes1)
                    selected1_3 = pl.reg.compares(magnitude1, 1.25, full, predicate="gt")
                    level1_3 = pl.reg.broadcast(3, lanes=64, dtype=pl.INT32)
                    codes1 = pl.reg.select(selected1_3, level1_3, codes1)
                    selected1_4 = pl.reg.compares(magnitude1, 1.75, full, predicate="ge")
                    level1_4 = pl.reg.broadcast(4, lanes=64, dtype=pl.INT32)
                    codes1 = pl.reg.select(selected1_4, level1_4, codes1)
                    selected1_5 = pl.reg.compares(magnitude1, 2.5, full, predicate="gt")
                    level1_5 = pl.reg.broadcast(5, lanes=64, dtype=pl.INT32)
                    codes1 = pl.reg.select(selected1_5, level1_5, codes1)
                    selected1_6 = pl.reg.compares(magnitude1, 3.5, full, predicate="ge")
                    level1_6 = pl.reg.broadcast(6, lanes=64, dtype=pl.INT32)
                    codes1 = pl.reg.select(selected1_6, level1_6, codes1)
                    selected1_7 = pl.reg.compares(magnitude1, 5.0, full, predicate="gt")
                    level1_7 = pl.reg.broadcast(7, lanes=64, dtype=pl.INT32)
                    codes1 = pl.reg.select(selected1_7, level1_7, codes1)
                    sign1 = pl.reg.interpret_cast(normalized1, dtype=pl.INT32)
                    sign1 = pl.reg.shift_rights(sign1, 28, full)
                    sign_mask1 = pl.reg.broadcast(8, lanes=64, dtype=pl.INT32)
                    sign1 = pl.reg.bitwise_and(sign1, sign_mask1)
                    codes1 = pl.reg.bitwise_or(codes1, sign1)
                    low1, high1 = pl.reg.dintlv(codes1, codes1, full)
                    high1 = pl.reg.shift_lefts(high1, 4, lower)
                    packed1 = pl.reg.bitwise_or(low1, high1)
                    packed1 = pl.reg.convert(packed1, dtype=pl.INT8, saturate=False)
                    packed1 = pl.reg.interpret_cast(packed1, dtype=pl.UINT8)
                    stored_payload1 = pl.reg.store(stored_payload0, offset=row * INDEX_KEY_BYTE_TILE + 32, value=packed1, mask=lower)

                    # Pack four scale codes into one aligned 32-bit word.
                    exp0 = pl.reg.gather_lanes(exponent0, first_index)
                    exp1 = pl.reg.gather_lanes(exponent0, second_index)
                    exp2 = pl.reg.gather_lanes(exponent1, first_index)
                    exp3 = pl.reg.gather_lanes(exponent1, second_index)
                    exp1 = pl.reg.shift_lefts(exp1, 8, full)
                    exp2 = pl.reg.shift_lefts(exp2, 16, full)
                    exp3 = pl.reg.shift_lefts(exp3, 24, full)
                    lower_word = pl.reg.bitwise_or(exp0, exp1)
                    upper_word = pl.reg.bitwise_or(exp2, exp3)
                    scale_word = pl.reg.bitwise_or(lower_word, upper_word)
                    scale_value = pl.reg.interpret_cast(scale_word, dtype=pl.UINT8)
                    scale_mask = pl.reg.active_mask(4, lanes=256)
                    stored_scales = pl.reg.store(scale_values, offset=row * INDEX_KEY_BYTE_TILE, value=scale_value, mask=scale_mask)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            for write_row in pl.range(final_pending):
                target = pl.cast(targets[write_row], pl.INDEX)
                payload_row = pl.tile.slice(payload_batch, [1, INDEX_KEY_BYTE_TILE], [write_row, 0], valid_shape=[1, INDEX_DIM // 2])
                scale_row = pl.tile.slice(scale_batch, [1, INDEX_KEY_BYTE_TILE], [write_row, 0], valid_shape=[1, _SCALE_COUNT])
                if packed_pages:
                    page = target // page_rows
                    page_slot = target % page_rows
                    pl.store(payload_row, [page, page_slot * (INDEX_DIM // 2)], data_rows)
                    pl.store(scale_row, [page, page_rows * (INDEX_DIM // 2) + page_slot * _SCALE_COUNT], data_rows)
                else:
                    encoded = pl.reinterpret_view(scale_row, pl.FP8E8M0)
                    pl.store(payload_row, [target, 0], data_rows)
                    pl.store(encoded, [target, 0], scale_rows)
                # Serialize repeated slots and adjacent four-byte scale writes.
                pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.S, 7)
                pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.S, 7)
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 0)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 0)
        next_batch_cursor = pl.yield_(final_scan)
    pl.system.barrier(pipe=pl.PipeType.ALL)
    return data_rows, scale_rows


@pl.jit.inline
def publish_index_worker(source: pl.Tensor, weight: pl.Tensor, cosine: pl.Tensor, sine: pl.Tensor,
                         slots_matrix: pl.Tensor, data_rows: pl.Tensor, scale_rows: pl.Tensor,
                         num_tokens: pl.Scalar[pl.INT32], page_rows: pl.Scalar[pl.INDEX],
                         worker: pl.Scalar[pl.INDEX], workers: pl.Scalar[pl.INDEX],
                         source_row_offset: pl.Scalar[pl.INDEX], packed_pages: pl.constexpr,
                         owner_rows: pl.constexpr):
    """同一物理页由同一个向量核按原 token 次序写入。"""
    return _publish_index_worker(
        source, weight, cosine, sine, slots_matrix, data_rows, scale_rows, num_tokens,
        page_rows, worker, workers, source_row_offset, packed_pages, owner_rows, 0,
    )


@pl.jit.inline(auto_scope=False)
def publish_index_pages(
    source: pl.Tensor[[T_DYN, INDEX_DIM], pl.BF16],
    weight: pl.Tensor[[INDEX_DIM], pl.BF16],
    cosine: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    sine: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    slots: pl.Tensor[[T_DYN], pl.INT64],
    cache: pl.Tensor,
    scales: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    packed_pages: pl.constexpr = False,
    workers_per_group: pl.constexpr = 4,
    owner_rows: pl.constexpr = 128,
):
    """Publish normalized and rotated MXFP4 index keys with one writer per page."""
    slot_capacity = pl.tensor.dim(slots, 0)
    slots_matrix = pl.reshape(slots, [1, slot_capacity])
    row_groups = (num_tokens + 95) // 96
    workers = pl.max(1, pl.min(pl.min(num_tokens, row_groups * workers_per_group), pl.system.available_cluster_count()))
    pages = pl.tensor.dim(cache, 0)
    page_rows = pl.tensor.dim(cache, 1)
    if packed_pages:
        page_bytes = pl.reshape(cache, [pages, page_rows * (INDEX_DIM // 2 + _SCALE_COUNT)])
        with pl.spmd(workers, name_hint="idx_k_norm_rope_publish"):
            _written, _encoded = publish_index_worker(
                source, weight, cosine, sine, slots_matrix, page_bytes, page_bytes,
                num_tokens, page_rows, pl.tile.get_block_idx(), workers, 0, True, owner_rows,
            )
    else:
        cache_flat = pl.reshape(cache, [pages * page_rows, INDEX_DIM // 2])
        scale_flat = pl.reshape(scales, [pages * page_rows, _SCALE_COUNT])
        with pl.spmd(workers, name_hint="idx_k_norm_rope_publish"):
            _written, _encoded = publish_index_worker(
                source, weight, cosine, sine, slots_matrix, cache_flat, scale_flat,
                num_tokens, page_rows, pl.tile.get_block_idx(), workers, 0, False, owner_rows,
            )
    return cache, scales


@pl.jit.inline(auto_scope=False)
def c1a_index(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN],
    index_wq_b_scale: pl.Tensor[
        [Q_LORA // 32, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN
    ],
    index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ],
    cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    num_tokens: pl.Scalar[pl.INT32],
    projection_payload: pl.Tensor,
    projection_scale_backing: pl.Tensor,
) -> tuple[
    pl.Tensor[[T_DYN, INDEX_H * INDEX_DIM // 2], pl.UINT8],
    pl.Tensor[[T_DYN, INDEX_H * (INDEX_DIM // INDEX_CACHE_GROUP)], pl.FP8E8M0],
    pl.Tensor[[T_DYN, INDEX_H], pl.BF16],
]:
    tokens = pl.tensor.dim(x, 0)
    query = pl.create_tensor([tokens, INDEX_H * INDEX_DIM // 2], dtype=pl.UINT8)
    query_scale = pl.create_tensor([tokens, INDEX_H * (INDEX_DIM // INDEX_CACHE_GROUP)], dtype=pl.FP8E8M0)
    idx_q_pypto(
        projection_payload, index_wq_b, projection_scale_backing, index_wq_b_scale,
        cos, sin, query, query_scale,
        num_tokens, pl.system.task_invalid(),
        worker_limit=INDEX_H // 2, route=projection_payload, guarded=False,
    )
    weights = pl.create_tensor([tokens, INDEX_H], dtype=pl.BF16)
    project_index_weights(x, index_weights_proj, weights, num_tokens)
    return query, query_scale, weights


@pl.jit.inline(auto_scope=False)
def decode_c2a_indexer(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    projection_payload: pl.Tensor,
    projection_scales: pl.Tensor,
    latent: pl.Tensor[[T_DYN, HEAD_DIM], pl.BF16],
    index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN],
    index_wq_b_scale: pl.Tensor[[Q_LORA // 32, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN],
    index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ],
    rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_cache: pl.Tensor,
    index_cache_scale: pl.Tensor,
    index_block_table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    compressed_lens: pl.Tensor[[T_DYN], pl.INT32],
    metadata: pl.Tensor,
    topk_indices: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    packed_pages: pl.constexpr = False,
):
    """Publish C2A keys and select long histories through the shared MX scorer."""
    tokens = pl.tensor.dim(latent, 0)
    projected_key = pl.create_tensor([tokens, INDEX_DIM], dtype=pl.BF16)
    project_index_key(latent, index_wk, projected_key, num_tokens, max_workers=32)
    publish_index_rows(
        projected_key, index_norm_weight, compressed_rope_cos, compressed_rope_sin, compressed_slots,
        index_cache, index_cache_scale, num_tokens, packed_pages,
    )
    query, query_scale, raw_weights = c1a_index(
        x,
        index_wq_b, index_wq_b_scale, index_weights_proj,
        rope_cos, rope_sin,
        num_tokens,
        projection_payload, projection_scales,
    )
    _select_qli_attention(
        query, query_scale, raw_weights, index_cache, index_cache_scale,
        index_block_table, token_to_req_indices, compressed_lens, metadata,
        topk_indices, num_tokens, False,
    )
    return topk_indices
