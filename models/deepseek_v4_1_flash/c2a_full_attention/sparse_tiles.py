# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""动态行数下的分块稀疏注意力，在写回前合并分片并量化输出。"""
import pypto.language as pl
from config import FLASH as M

# 片上缓冲区行宽保留 32 字节对齐，GM 实际读取宽度为 528 和 288。
WINDOW_CACHE_BYTES = 544
COMPRESSED_CACHE_BYTES = 320

SPARSE_WINDOW_INDEX_ROWS_DYN = pl.DynVar("sparse_window_index_rows")
SPARSE_COMPRESSED_INDEX_ROWS_DYN = pl.DynVar("sparse_compressed_index_rows")
SPARSE_PLAN_ROWS_DYN = pl.DynVar("sparse_plan_rows")
SPARSE_QUERY_ROWS_DYN = pl.DynVar("sparse_query_rows")
SPARSE_PARTIAL_ROWS_DYN = pl.DynVar("sparse_partial_rows")
SPARSE_STATS_ROWS_DYN = pl.DynVar("sparse_stats_rows")
SPARSE_READY_ROWS_DYN = pl.DynVar("sparse_ready_rows")
SPARSE_OUTPUT_ROWS_DYN = pl.DynVar("sparse_mx_output_rows")
SPARSE_PADDED_ROWS_DYN = pl.DynVar("sparse_mx_padded_rows")
SPARSE_TRIG_ROWS_DYN = pl.DynVar("sparse_mx_trig_rows")
HEAD_DIM = M.head_dim
LOCAL_H = M.num_attention_heads
WINDOW_KEYS = M.sliding_window
INDEX_TOPK = M.index_topk
SCALE = HEAD_DIM ** -0.5
SPARSE_VF_WORKER_TILE = 32
SPARSE_PART_TILE = 128
SPARSE_RAW_ROW_TILE = 16
SPARSE_GATHER_ROW_TILE = 32
SPARSE_RAW_SLOTS = 3
SPARSE_RAW_BUFFER_ROW_TILE = SPARSE_GATHER_ROW_TILE * SPARSE_RAW_SLOTS
SPARSE_LANE_HEAD_TILE = LOCAL_H // 2
SPARSE_PV_COL_TILE = 256
SPARSE_MX_HEAD_TILE = SPARSE_LANE_HEAD_TILE
SPARSE_KV_SLOTS = 3
SPARSE_PLAN_QUERY_TILE = 8
SPARSE_PLAN_PACKET_TILE = 16
SPARSE_PLAN_HEADER = SPARSE_PLAN_PACKET_TILE
SPARSE_FLAG_KV_FREE = 0
SPARSE_FLAG_KV_READY = 4
SPARSE_FLAG_P_FREE = 3
SPARSE_FLAG_P_READY = 7
SPARSE_FLAG_PV_FREE = 8
SPARSE_FLAG_PV_READY = 10
SPARSE_FLAG_SCORE_FREE = 12
SPARSE_FLAG_SCORE_READY = 13
SPARSE_FLAG_FINISH_READY = 14
SPARSE_FLAG_FINISH_ACK = 15
SPARSE_AIV_BANK = 16
SPARSE_EV_SOFTMAX_IDS = 0
SPARSE_EV_SINK = 1
SPARSE_EV_RAW_BASE = 2
SPARSE_EV_NZ_LO = 5
SPARSE_EV_NZ_HI = 6
SPARSE_EV_P = 7


@pl.jit.inline(auto_scope=False)
def _sparse_work_plan(
    num_tokens: pl.Scalar[pl.INT32],
    worker: pl.Scalar[pl.INDEX],
    workers: pl.Scalar[pl.INDEX],
    balanced: pl.Scalar[pl.INT32],
    parts: pl.constexpr,
):
    """Assign whole queries or balanced intervals of 128-key tiles."""
    tokens = pl.cast(num_tokens, pl.INDEX)
    begin = pl.cast(0, pl.INDEX)
    queries = (tokens - worker + workers - 1) // workers
    tiles = queries * parts
    token_base = worker
    stride = workers
    if balanced != 0:
        begin = tokens * parts * worker // workers
        end = tokens * parts * (worker + 1) // workers
        tiles = end - begin
        token_base = begin // parts
        queries = (end - 1) // parts - token_base + 1
        stride = pl.cast(1, pl.INDEX)
    return begin, tiles, token_base, stride, queries


@pl.jit.inline(auto_scope=False)
def _sparse_plan_store(
    packet: pl.Tile[[1, SPARSE_PLAN_PACKET_TILE], pl.INT32, pl.Mem.Vec],
    plan: pl.Tensor,
    plan_base: pl.Scalar[pl.INDEX],
    offset: pl.Scalar[pl.INDEX],
):
    pl.system.set_flag(pl.PipeType.S, pl.PipeType.MTE3, 0)
    pl.system.wait_flag(pl.PipeType.S, pl.PipeType.MTE3, 0)
    pl.tile.store(packet, [plan_base + offset // SPARSE_PLAN_PACKET_TILE, 0], plan)
    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.S, 0)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.S, 0)


@pl.jit.inline(auto_scope=False)
def _sparse_plan_build(
    compressed_indices: pl.Tensor,
    plan: pl.Tensor,
    worker: pl.Scalar[pl.INDEX],
    workers: pl.Scalar[pl.INDEX],
    plan_base: pl.Scalar[pl.INDEX],
    queries: pl.Scalar[pl.INDEX],
    code_base: pl.Scalar[pl.INDEX],
    parts: pl.constexpr,
):
    """Publish one compact prefix per worker; stop once a full query is found."""
    # A worker owns whole cache lines: header, per-query counts, then packed
    # (query, part, last) codes. Both AIV lanes and the Cube consume this list.
    ids = pl.tile.create([SPARSE_PLAN_QUERY_TILE, INDEX_TOPK], pl.INT32, target_memory=pl.Mem.Vec)
    maxima = pl.tile.create([1, SPARSE_PLAN_QUERY_TILE * (INDEX_TOPK // SPARSE_PART_TILE)], pl.INT32, target_memory=pl.Mem.Vec)
    ids_flat = pl.tile.reshape(ids, [SPARSE_PLAN_QUERY_TILE * INDEX_TOPK])
    max_flat = pl.tile.reshape(maxima, [SPARSE_PLAN_QUERY_TILE * (INDEX_TOPK // SPARSE_PART_TILE)])
    counts = pl.tile.full([1, SPARSE_PLAN_PACKET_TILE], pl.INT32, 0)
    codes = pl.tile.full([1, SPARSE_PLAN_PACKET_TILE], pl.INT32, 0)
    header = pl.tile.full([1, SPARSE_PLAN_PACKET_TILE], pl.INT32, 0)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.S, 0)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.S, 0)
    used = pl.cast(0, pl.INDEX)
    planned = pl.cast(0, pl.INDEX)
    dense = pl.cast(0, pl.INT32)
    while planned < queries and dense == 0:
        batch = pl.min(queries - planned, SPARSE_PLAN_QUERY_TILE)
        token = worker + planned * workers
        # Successive queries for this worker are workers rows apart in GM and contiguous in the UB tile.
        source = pl.tensor.view(
            compressed_indices, [batch, INDEX_TOPK], offsets=[token, 0], steps=[workers, 1]
        )
        _load = pl.tile.gather_row(
            ids, source, [0, 0], [0, 0], [SPARSE_PLAN_QUERY_TILE, INDEX_TOPK], valid_shape=[batch, INDEX_TOPK]
        )
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
        with pl.reg_scope(auto_sync=False):
            full = pl.reg.full_mask(lanes=64)
            for row in pl.hardware_loop(batch):
                for group in pl.hardware_loop(parts - 1):
                    offset = row * INDEX_TOPK + group * SPARSE_PART_TILE
                    lower = pl.reg.load(ids_flat, offset, lanes=64)
                    upper = pl.reg.load(ids_flat, offset + 64, lanes=64)
                    peak = pl.reg.reduce_max(pl.reg.maximum(lower, upper, full), full)
                    _store = pl.reg.store(max_flat, row * (parts - 1) + group, peak)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.S, 0)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.S, 0)
        local = pl.cast(0, pl.INDEX)
        while local < batch and dense == 0:
            selected = pl.cast(1, pl.INDEX)
            count = pl.cast(1, pl.INDEX)
            for group in pl.unroll(parts - 1):
                if pl.tile.read(maxima, [0, local * (parts - 1) + group]) >= 0:
                    selected = selected + (1 << (group + 1))
                    count = count + 1
            if count == parts:
                dense = pl.cast(1, pl.INT32)
            else:
                pl.tile.write(counts, [0, planned % SPARSE_PLAN_PACKET_TILE], pl.cast(count, pl.INT32))
                if (planned + 1) % SPARSE_PLAN_PACKET_TILE == 0:
                    _sparse_plan_store(counts, plan, plan_base, SPARSE_PLAN_HEADER + planned + 1 - SPARSE_PLAN_PACKET_TILE)
                remaining = count
                for part in pl.unroll(parts):
                    if selected // (1 << part) % 2 != 0:
                        remaining = remaining - 1
                        code = planned * 16 + part
                        if remaining == 0:
                            code = code + 8
                        pl.tile.write(codes, [0, used % SPARSE_PLAN_PACKET_TILE], pl.cast(code, pl.INT32))
                        used = used + 1
                        if used % SPARSE_PLAN_PACKET_TILE == 0:
                            _sparse_plan_store(codes, plan, plan_base, code_base + used - SPARSE_PLAN_PACKET_TILE)
                planned = planned + 1
            local = local + 1
    if planned % SPARSE_PLAN_PACKET_TILE != 0:
        _sparse_plan_store(counts, plan, plan_base, SPARSE_PLAN_HEADER + planned // SPARSE_PLAN_PACKET_TILE * SPARSE_PLAN_PACKET_TILE)
    if used % SPARSE_PLAN_PACKET_TILE != 0:
        _sparse_plan_store(codes, plan, plan_base, code_base + used // SPARSE_PLAN_PACKET_TILE * SPARSE_PLAN_PACKET_TILE)
    pl.tile.write(header, [0, 0], pl.cast(used, pl.INT32))
    pl.tile.write(header, [0, 1], pl.cast(planned, pl.INT32))
    _sparse_plan_store(header, plan, plan_base, 0)
    pl.system.fence()


@pl.jit.inline(auto_scope=False)
def _sparse_task(
    plan: pl.Tensor,
    plan_base: pl.Scalar[pl.INDEX],
    begin: pl.Scalar[pl.INDEX],
    ordinal: pl.Scalar[pl.INDEX],
    tiles: pl.Scalar[pl.INDEX],
    code_base: pl.Scalar[pl.INDEX],
    planned_tiles: pl.Scalar[pl.INDEX],
    planned_queries: pl.Scalar[pl.INDEX],
    parts: pl.constexpr,
    compact: pl.constexpr,
):
    """Decode the same logical task on Cube and both Vector lanes."""
    qindex = (begin % parts + ordinal) // parts
    part = (begin + ordinal) % parts
    last = ordinal + 1 == tiles or part == parts - 1
    if compact:
        if ordinal < planned_tiles:
            packet = plan_base + (code_base + ordinal) // SPARSE_PLAN_PACKET_TILE
            code = pl.cast(pl.tensor.read(plan, [packet, ordinal % SPARSE_PLAN_PACKET_TILE]), pl.INDEX)
            qindex = code // 16
            part = code % 8
            last = code % 16 >= 8
        else:
            suffix = ordinal - planned_tiles
            qindex = planned_queries + suffix // parts
            part = suffix % parts
            last = part == parts - 1
    return qindex, part, last


@pl.jit.inline(auto_scope=False)
def _sparse_signal_both(event: pl.Scalar[pl.INDEX], pipe: pl.constexpr):
    pl.system.set_intra_block(pl.cast(event, pl.INT32), pipe=pipe)
    pl.system.set_intra_block(pl.cast(event + SPARSE_AIV_BANK, pl.INT32), pipe=pipe)


@pl.jit.inline(auto_scope=False)
def _sparse_wait_both(event: pl.Scalar[pl.INDEX], pipe: pl.constexpr):
    pl.system.wait_intra_block(pl.cast(event, pl.INT32), pipe=pipe)
    pl.system.wait_intra_block(pl.cast(event + SPARSE_AIV_BANK, pl.INT32), pipe=pipe)


@pl.jit.inline(auto_scope=False)
def _sparse_l0a_panels(q_stage: pl.Scalar[pl.INDEX], p_stage: pl.Scalar[pl.INDEX]):
    """Declare Q and P views of one four-slot L0A allocation."""
    q: pl.Tile[[LOCAL_H, 64], pl.BF16, pl.MemRef("qk_pv_left", slots=4)[q_stage], pl.Mem.Left] = pl.tile.create(
        [LOCAL_H, 64], pl.BF16, target_memory=pl.Mem.Left
    )
    p: pl.Tile[
        [LOCAL_H, SPARSE_PART_TILE], pl.BF16, pl.MemRef("qk_pv_left", slots=4)[p_stage], pl.Mem.Left
    ] = pl.tile.create([LOCAL_H, SPARSE_PART_TILE], pl.BF16, target_memory=pl.Mem.Left)
    return q, p


@pl.jit.inline(auto_scope=False)
def _sparse_qk_extract(
    q_wide: pl.Tile[[LOCAL_H, 384], pl.BF16, pl.Mem.Mat],
    q_tail: pl.Tile[[LOCAL_H, 128], pl.BF16, pl.Mem.Mat],
    key: pl.Tile[[HEAD_DIM, SPARSE_PART_TILE], pl.BF16, pl.Mem.Mat],
    chunk: pl.Scalar[pl.INDEX],
):
    stage = chunk % 4
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, stage)
    left, _p_unused = _sparse_l0a_panels(stage, (stage + 1) % 4)
    if chunk < 6:
        _left_wide = pl.tile.extract_into(left, q_wide, 0, pl.min(chunk, 5) * 64)
    else:
        _left_tail = pl.tile.extract_into(left, q_tail, 0, pl.max(chunk - 6, 0) * 64)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, stage)
    # Two Right slots per phase fit the 64 KiB L0B without allocation aliasing.
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, stage % 2 + 4)
    right: pl.Tile[
        [64, SPARSE_PART_TILE], pl.BF16, pl.MemRef("sparse_right", slots=2)[stage % 2], pl.Mem.Right
    ] = pl.tile.extract(key, chunk * 64, 0, [64, SPARSE_PART_TILE], target_memory=pl.Mem.Right)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, stage % 2 + 4)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, stage)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, stage % 2 + 4)
    return left, right


@pl.jit.inline(auto_scope=False)
def _sparse_qk_release(chunk: pl.Scalar[pl.INDEX]):
    stage = chunk % 4
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, stage)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, stage % 2 + 4)


@pl.jit.inline(auto_scope=False)
def _sparse_qk(
    q_wide: pl.Tile[[LOCAL_H, 384], pl.BF16, pl.Mem.Mat],
    q_tail: pl.Tile[[LOCAL_H, 128], pl.BF16, pl.Mem.Mat],
    kv: pl.Tile[[SPARSE_PART_TILE, HEAD_DIM], pl.BF16, pl.Mem.Mat],
    score: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PART_TILE], pl.FP32, pl.Mem.Vec],
    slot: pl.Scalar[pl.INDEX],
):
    """Issue QK with rotating L0 operand stages and one final FIX writeback."""
    _sparse_wait_both(slot + SPARSE_FLAG_KV_READY, pl.PipeType.MTE1)
    pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
    key = pl.tile.transpose_view(kv)
    left, right = _sparse_qk_extract(q_wide, q_tail, key, 0)
    acc: pl.Tile[[LOCAL_H, SPARSE_PART_TILE], pl.FP32, pl.MemRef("qk_acc"), pl.Mem.Acc] = pl.tile.matmul(
        left, right, acc_phase=pl.AccPhase.Partial
    )
    _sparse_qk_release(0)
    for chunk in pl.range(1, 7):
        left, right = _sparse_qk_extract(q_wide, q_tail, key, chunk)
        acc = pl.tile.matmul_acc(acc, left, right, acc_phase=pl.AccPhase.Partial)
        _sparse_qk_release(chunk)
    left, right = _sparse_qk_extract(q_wide, q_tail, key, 7)
    acc = pl.tile.matmul_acc(acc, left, right, acc_phase=pl.AccPhase.Final)
    _sparse_qk_release(7)
    _sparse_wait_both(SPARSE_FLAG_SCORE_FREE, pl.PipeType.FIX)
    pl.system.tpush_to_aiv(acc, split=1, dst=score, st_phase=pl.STPhase.Final)
    _sparse_signal_both(SPARSE_FLAG_SCORE_READY, pl.PipeType.FIX)
    pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0)


@pl.jit.inline(auto_scope=False)
def _sparse_pv(
    kv: pl.Tile[[SPARSE_PART_TILE, HEAD_DIM], pl.BF16, pl.Mem.Mat],
    p: pl.Tile[[LOCAL_H, SPARSE_PART_TILE], pl.BF16, pl.Mem.Mat],
    pv_lo: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    pv_hi: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    accum_lo: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    accum_hi: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    slot: pl.Scalar[pl.INDEX],
    p_stage: pl.Scalar[pl.INDEX],
    first: pl.Scalar[pl.BOOL],
):
    """Reuse one L0A P panel and issue one K=128 MMAD per 64-column PV panel."""
    _sparse_wait_both(SPARSE_FLAG_P_READY, pl.PipeType.MTE1)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, p_stage)
    _q_unused, weights = _sparse_l0a_panels((p_stage + 1) % 4, p_stage)
    _p_read = pl.tile.extract_into(weights, p, 0, 0)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, p_stage)
    _sparse_signal_both(SPARSE_FLAG_P_FREE, pl.PipeType.MTE1)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, p_stage)
    for chunk in pl.range(8):
        stage = chunk % 4
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, stage % 2 + 6)
        value: pl.Tile[
            [SPARSE_PART_TILE, 64], pl.BF16, pl.MemRef("sparse_right", slots=2)[stage % 2], pl.Mem.Right
        ] = pl.tile.extract(kv, 0, chunk * 64, [SPARSE_PART_TILE, 64], target_memory=pl.Mem.Right)
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, stage % 2 + 6)
        if chunk == 7:
            _sparse_signal_both(slot + SPARSE_FLAG_KV_FREE, pl.PipeType.MTE1)
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, stage % 2 + 6)
        lock = 14 + chunk
        pl.system.get_buf(lock, pipe=pl.PipeType.M)
        acc: pl.Tile[[LOCAL_H, 64], pl.FP32, pl.MemRef("pv_acc", slots=8)[chunk], pl.Mem.Acc] = (
            pl.tile.matmul(weights, value)
        )
        pl.system.rls_buf(lock, pipe=pl.PipeType.M)
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, stage % 2 + 6)
        if chunk == 0:
            _sparse_wait_both(SPARSE_FLAG_PV_FREE, pl.PipeType.FIX)
        elif chunk == 4:
            _sparse_wait_both(SPARSE_FLAG_PV_FREE + 1, pl.PipeType.FIX)
        pl.system.get_buf(lock, pipe=pl.PipeType.FIX)
        if chunk < 4:
            if first:
                pl.system.tpush_to_aiv(acc, split=1, dst=accum_lo, offset=[0, chunk * 64])
            else:
                pl.system.tpush_to_aiv(acc, split=1, dst=pv_lo, offset=[0, chunk * 64])
        else:
            if first:
                pl.system.tpush_to_aiv(acc, split=1, dst=accum_hi, offset=[0, (chunk - 4) * 64])
            else:
                pl.system.tpush_to_aiv(acc, split=1, dst=pv_hi, offset=[0, (chunk - 4) * 64])
        pl.system.rls_buf(lock, pipe=pl.PipeType.FIX)
        if chunk == 3:
            _sparse_signal_both(SPARSE_FLAG_PV_READY, pl.PipeType.FIX)
        elif chunk == 7:
            _sparse_signal_both(SPARSE_FLAG_PV_READY + 1, pl.PipeType.FIX)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, p_stage)


@pl.jit.inline(auto_scope=False)
def _sparse_prefetch_wide_query(
    next_wide: pl.Tile[[LOCAL_H, 384], pl.BF16, pl.Mem.Mat],
    query: pl.Tensor,
    token: pl.Scalar[pl.INDEX],
    next_slot: pl.Scalar[pl.INDEX],
):
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, next_slot)
    _prefetch = pl.tile.gather_row(next_wide, query, [0, 0], [token * LOCAL_H, 0], [LOCAL_H, 384])
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, next_slot)


@pl.jit.inline(auto_scope=False)
def _sparse_cube_body(
    query: pl.Tensor[[SPARSE_QUERY_ROWS_DYN, HEAD_DIM], pl.BF16],
    compressed_indices: pl.Tensor[[SPARSE_COMPRESSED_INDEX_ROWS_DYN, INDEX_TOPK], pl.INT32],
    plan: pl.Tensor[[SPARSE_PLAN_ROWS_DYN, SPARSE_PLAN_PACKET_TILE], pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    balanced: pl.Scalar[pl.INT32],
    parts: pl.constexpr,
    compact: pl.constexpr,
    late_wide_prefetch: pl.constexpr,
):
    p: pl.Tile[[LOCAL_H, SPARSE_PART_TILE], pl.BF16, pl.MemRef("compressed_p"), pl.Mem.Mat] = pl.tile.create(
        [LOCAL_H, SPARSE_PART_TILE], pl.BF16, target_memory=pl.Mem.Mat
    )
    score: pl.Tile[
        [SPARSE_LANE_HEAD_TILE, SPARSE_PART_TILE], pl.FP32, pl.MemRef("compressed_score"), pl.Mem.Vec
    ] = pl.tile.create([SPARSE_LANE_HEAD_TILE, SPARSE_PART_TILE], pl.FP32, target_memory=pl.Mem.Vec)
    pv_lo: pl.Tile[
        [SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.MemRef("compressed_pv_lo"), pl.Mem.Vec
    ] = pl.tile.create([SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, target_memory=pl.Mem.Vec)
    pv_hi: pl.Tile[
        [SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.MemRef("compressed_pv_hi"), pl.Mem.Vec
    ] = pl.tile.create([SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, target_memory=pl.Mem.Vec)
    accum_lo: pl.Tile[
        [SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.MemRef("compressed_accum_lo"), pl.Mem.Vec
    ] = pl.tile.create([SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, target_memory=pl.Mem.Vec)
    accum_hi: pl.Tile[
        [SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.MemRef("compressed_accum_hi"), pl.Mem.Vec
    ] = pl.tile.create([SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, target_memory=pl.Mem.Vec)
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    begin, tiles, token_base, stride, queries = _sparse_work_plan(
        num_tokens, worker, workers, balanced, parts
    )
    max_queries = (pl.cast(num_tokens, pl.INDEX) + workers - 1) // workers
    count_cols = (max_queries + SPARSE_PLAN_PACKET_TILE - 1) // SPARSE_PLAN_PACKET_TILE * SPARSE_PLAN_PACKET_TILE
    code_base = SPARSE_PLAN_HEADER + count_cols
    plan_base = worker * (pl.tensor.dim(plan, 0) // workers)
    planned_tiles = pl.cast(0, pl.INDEX)
    planned_queries = pl.cast(0, pl.INDEX)
    if compact:
        pl.system.cacheinvalid()
        pl.system.fence()
        if pl.tensor.read(compressed_indices, [worker, INDEX_TOPK - 1]) < 0:
            pl.system.wait_intra_block(SPARSE_FLAG_FINISH_ACK, pipe=pl.PipeType.S)
            pl.system.cacheinvalid()
            pl.system.fence()
            _sparse_signal_both(SPARSE_FLAG_FINISH_READY, pl.PipeType.S)
            planned_tiles = pl.cast(pl.tensor.read(plan, [plan_base, 0]), pl.INDEX)
            planned_queries = pl.cast(pl.tensor.read(plan, [plan_base, 1]), pl.INDEX)
            tiles = planned_tiles + (queries - planned_queries) * parts
    if queries > 0:
        cursor = pl.cast(0, pl.INDEX)
        previous_first = pl.cast(False, pl.BOOL)
        for event in pl.range(8):
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, event)
        for ev in pl.range(3):
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, ev)
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
        for i in pl.range(SPARSE_KV_SLOTS):
            _sparse_signal_both(i + SPARSE_FLAG_KV_FREE, pl.PipeType.MTE1)
        _sparse_signal_both(SPARSE_FLAG_P_FREE, pl.PipeType.MTE1)
        for qindex in pl.range(queries):
            token = token_base + qindex * stride
            first_part = pl.cast(0, pl.INDEX)
            last_part = pl.cast(parts, pl.INDEX)
            if qindex == 0:
                first_part = begin % parts
            if qindex + 1 == queries and (begin + tiles) % parts != 0:
                last_part = (begin + tiles) % parts
            if compact:
                if qindex < planned_queries:
                    packet = plan_base + (SPARSE_PLAN_HEADER + qindex) // SPARSE_PLAN_PACKET_TILE
                    last_part = pl.cast(pl.tensor.read(plan, [packet, qindex % SPARSE_PLAN_PACKET_TILE]), pl.INDEX)
                else:
                    last_part = pl.cast(parts, pl.INDEX)
            q_slot = qindex % 2
            q_wide: pl.Tile[[LOCAL_H, 384], pl.BF16, pl.MemRef("q_wide", slots=2)[q_slot], pl.Mem.Mat] = (
                pl.tile.create([LOCAL_H, 384], pl.BF16, target_memory=pl.Mem.Mat)
            )
            q_tail: pl.Tile[[LOCAL_H, 128], pl.BF16, pl.MemRef("q_tail"), pl.Mem.Mat] = pl.tile.create(
                [LOCAL_H, 128], pl.BF16, target_memory=pl.Mem.Mat
            )
            if qindex == 0:
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, q_slot)
                _load_wide = pl.tile.gather_row(q_wide, query, [0, 0], [token * LOCAL_H, 0], [LOCAL_H, 384])
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, q_slot)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2)
            _load_tail = pl.tile.gather_row(q_tail, query, [0, 0], [token * LOCAL_H, 384], [LOCAL_H, 128])
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 2)
            next_slot = (qindex + 1) % 2
            next_wide: pl.Tile[
                [LOCAL_H, 384], pl.BF16, pl.MemRef("q_wide", slots=2)[next_slot], pl.Mem.Mat
            ] = pl.tile.create([LOCAL_H, 384], pl.BF16, target_memory=pl.Mem.Mat)
            if not late_wide_prefetch:
                if qindex + 1 < queries:
                    _sparse_prefetch_wide_query(next_wide, query, token + stride, next_slot)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, q_slot)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 2)
            for part in pl.range(first_part, last_part):
                ordinal = qindex * parts + part - begin % parts
                if compact:
                    ordinal = cursor
                slot = ordinal % SPARSE_KV_SLOTS
                kv: pl.Tile[
                    [SPARSE_PART_TILE, HEAD_DIM],
                    pl.BF16,
                    pl.MemRef("compressed_kv", slots=SPARSE_KV_SLOTS)[slot],
                    pl.Mem.Mat,
                ] = pl.tile.create([SPARSE_PART_TILE, HEAD_DIM], pl.BF16, target_memory=pl.Mem.Mat)
                _sparse_qk(q_wide, q_tail, kv, score, slot)
                if ordinal > 0:
                    previous = (ordinal - 1) % SPARSE_KV_SLOTS
                    previous_kv: pl.Tile[
                        [SPARSE_PART_TILE, HEAD_DIM],
                        pl.BF16,
                        pl.MemRef("compressed_kv", slots=SPARSE_KV_SLOTS)[previous],
                        pl.Mem.Mat,
                    ] = pl.tile.create([SPARSE_PART_TILE, HEAD_DIM], pl.BF16, target_memory=pl.Mem.Mat)
                    is_first = ordinal == 1 or (begin + ordinal - 1) % parts == 0
                    if compact:
                        is_first = previous_first
                    _sparse_pv(
                        previous_kv,
                        p,
                        pv_lo,
                        pv_hi,
                        accum_lo,
                        accum_hi,
                        previous,
                        (ordinal - 1) % 4,
                        is_first,
                    )
                if compact:
                    previous_first = part == first_part
                    cursor = cursor + 1
            # On balanced full-cluster work, let the AIV gather its indices before the next wide query DMA.
            if late_wide_prefetch:
                if qindex + 1 < queries:
                    _sparse_prefetch_wide_query(next_wide, query, token + stride, next_slot)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, q_slot)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2)
        last = (tiles - 1) % SPARSE_KV_SLOTS
        last_kv: pl.Tile[
            [SPARSE_PART_TILE, HEAD_DIM],
            pl.BF16,
            pl.MemRef("compressed_kv", slots=SPARSE_KV_SLOTS)[last],
            pl.Mem.Mat,
        ] = pl.tile.create([SPARSE_PART_TILE, HEAD_DIM], pl.BF16, target_memory=pl.Mem.Mat)
        drain_first = tiles == 1 or (begin + tiles - 1) % parts == 0
        if compact:
            drain_first = previous_first
        _sparse_pv(last_kv, p, pv_lo, pv_hi, accum_lo, accum_hi, last, (tiles - 1) % 4, drain_first)
        for event in pl.range(8):
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, event)
        for ev in pl.range(3):
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, ev)
        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
        _sparse_wait_both(SPARSE_FLAG_SCORE_FREE, pl.PipeType.FIX)
        _sparse_wait_both(SPARSE_FLAG_PV_FREE, pl.PipeType.FIX)
        _sparse_wait_both(SPARSE_FLAG_PV_FREE + 1, pl.PipeType.FIX)
        _sparse_wait_both(SPARSE_FLAG_FINISH_ACK, pl.PipeType.MTE1)
        _sparse_signal_both(SPARSE_FLAG_FINISH_READY, pl.PipeType.FIX)


@pl.jit.incore(level=pl.Level.AIC)
def _sparse_mxfp8_cube(
    query: pl.Tensor[[SPARSE_QUERY_ROWS_DYN, HEAD_DIM], pl.BF16],
    output: pl.Out[pl.Tensor[[SPARSE_OUTPUT_ROWS_DYN, HEAD_DIM], pl.FP8E4M3FN]],
    compressed_indices: pl.Tensor[[SPARSE_COMPRESSED_INDEX_ROWS_DYN, INDEX_TOPK], pl.INT32],
    plan: pl.Tensor[[SPARSE_PLAN_ROWS_DYN, SPARSE_PLAN_PACKET_TILE], pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    balanced: pl.Scalar[pl.INT32],
    parts: pl.constexpr,
    compact: pl.constexpr,
    late_wide_prefetch: pl.constexpr,
    whole_queries: pl.constexpr,
):
    pl.func_attr({"split_aiv": True})
    schedule = balanced
    if whole_queries:
        schedule = pl.cast(0, pl.INT32)
    _sparse_cube_body(query, compressed_indices, plan, num_tokens, schedule, parts, compact, late_wide_prefetch)
    return output


@pl.jit.inline(auto_scope=False)
def _sparse_gather_raw(
    cache: pl.Tensor,
    indices: pl.Tensor,
    raw: pl.Tile[[SPARSE_RAW_BUFFER_ROW_TILE, WINDOW_CACHE_BYTES], pl.UINT8, pl.Mem.Vec],
    token: pl.Scalar[pl.INDEX],
    key_offset: pl.Scalar[pl.INDEX],
    raw_offset: pl.Scalar[pl.INDEX],
    row_bytes: pl.constexpr,
):
    """Gather one 32-key half with the original strided DMA coalescing."""
    raw_half = pl.tile.slice(raw, [SPARSE_GATHER_ROW_TILE, WINDOW_CACHE_BYTES], [raw_offset, 0])
    first = pl.tensor.read(indices, [token, key_offset])
    second = pl.tensor.read(indices, [token, key_offset + 1])
    step = pl.cast(second, pl.INDEX) - pl.cast(first, pl.INDEX)
    strided = first >= 0 and step > 0
    i = pl.cast(2, pl.INDEX)
    while i < 32 and strided:
        index = pl.tensor.read(indices, [token, key_offset + i])
        strided = pl.cast(index, pl.INDEX) == pl.cast(first, pl.INDEX) + i * step
        i = i + 1
    if strided:
        source = pl.tensor.view(
            cache, [32, row_bytes], offsets=[pl.cast(first, pl.INDEX), 0], steps=[step, 1]
        )
        _run = pl.tile.gather_row(raw_half, source, [0, 0], [0, 0], [32, ((row_bytes + 31) // 32) * 32], valid_shape=[32, row_bytes])
    else:
        for row in pl.range(0, 32, 2):
            a = pl.tensor.read(indices, [token, key_offset + row])
            b = pl.tensor.read(indices, [token, key_offset + row + 1])
            lo = pl.min(a, b)
            hi = pl.max(a, b)
            if lo >= 0 and hi > lo:
                source_pair = pl.tensor.view(
                    cache,
                    [2, row_bytes],
                    offsets=[pl.cast(lo, pl.INDEX), 0],
                    steps=[pl.cast(hi - lo, pl.INDEX), 1],
                )
                raw_pair = pl.tile.slice(raw_half, [2, WINDOW_CACHE_BYTES], [row, 0])
                _pair = pl.tile.gather_row(raw_pair, source_pair, [0, 0], [0, 0], [2, ((row_bytes + 31) // 32) * 32], valid_shape=[2, row_bytes])
            else:
                if a >= 0:
                    raw_a = pl.tile.slice(raw_half, [1, WINDOW_CACHE_BYTES], [row, 0])
                    _a = pl.tile.gather_row(raw_a, cache, [0, 0], [pl.cast(a, pl.INDEX), 0], [1, ((row_bytes + 31) // 32) * 32], valid_shape=[1, row_bytes])
                if b >= 0:
                    raw_b = pl.tile.slice(raw_half, [1, WINDOW_CACHE_BYTES], [row + 1, 0])
                    _b = pl.tile.gather_row(raw_b, cache, [0, 0], [pl.cast(b, pl.INDEX), 0], [1, ((row_bytes + 31) // 32) * 32], valid_shape=[1, row_bytes])
    return raw


@pl.jit.inline(auto_scope=False)
def _sparse_decode_chunk(
    raw: pl.Tile[[SPARSE_RAW_BUFFER_ROW_TILE, WINDOW_CACHE_BYTES], pl.UINT8, pl.Mem.Vec],
    ids: pl.Tile[[SPARSE_RAW_SLOTS, SPARSE_GATHER_ROW_TILE], pl.INT32, pl.Mem.Vec],
    nz: pl.Tile[
        [SPARSE_RAW_ROW_TILE, HEAD_DIM],
        pl.BF16,
        pl.Mem.Vec,
        pl.TileView(
            blayout=pl.TileLayout.col_major,
            slayout=pl.TileLayout.row_major,
            fractal=512,
            compact=pl.CompactMode.row_plus_one,
        ),
    ],
    key_offset: pl.Scalar[pl.INDEX],
    raw_offset: pl.Scalar[pl.INDEX],
    fp4: pl.constexpr,
    deepinfer_cache: pl.constexpr,
):
    """Native packed-cache conversion into the padded NZ transfer tile."""
    if fp4:
        payload = pl.tile.reinterpret_view(raw, pl.FP4E2M1X2)
        scale_base = HEAD_DIM // 4
    else:
        payload = pl.tile.reinterpret_view(pl.tile.reinterpret_view(raw, pl.INT8), pl.FP8E4M3FN)
        scale_base = HEAD_DIM // 2
    scale_flat = pl.tile.reshape(
        pl.tile.reinterpret_view(raw, pl.UINT16), [SPARSE_RAW_BUFFER_ROW_TILE * WINDOW_CACHE_BYTES // 2]
    )
    raw_bytes = pl.tile.reshape(raw, [SPARSE_RAW_BUFFER_ROW_TILE * WINDOW_CACHE_BYTES])
    e4m3 = pl.tile.reinterpret_view(pl.tile.reinterpret_view(raw_bytes, pl.INT8), pl.FP8E4M3FN)
    id_words = pl.tile.reshape(pl.tile.reinterpret_view(ids, pl.UINT16), [SPARSE_RAW_BUFFER_ROW_TILE * 2])
    with pl.reg_scope(auto_sync=False):
        full = pl.reg.full_mask(lanes=128)
        positions = pl.reg.index_gen(0, lanes=128, dtype=pl.UINT16)
        if fp4:
            group_indices = pl.reg.shift_rights(positions, 4, full)
        else:
            group_indices = pl.reg.shift_rights(positions, 5, full)
        for row in pl.hardware_loop(SPARSE_RAW_ROW_TILE):
            sign_word = pl.reg.load(id_words, (key_offset + row) * 2 + 1, lanes=1)
            sign_words = pl.reg.broadcast(sign_word, lanes=128, dtype=pl.UINT16)
            valid = pl.reg.compares(sign_words, 0x8000, full, predicate="lt")
            source = (raw_offset + row) * WINDOW_CACHE_BYTES
            scale = (raw_offset + row) * (WINDOW_CACHE_BYTES // 2) + scale_base
            if fp4:
                # One aligned load covers all 32 scale words; vselr expands
                # the four groups of eight scales entirely in registers.
                if deepinfer_cache:
                    # 前 32 个字节是存储的 E4M3 分组 scale，直接在寄存器中展开。
                    encoded_scales = pl.reg.load(e4m3, source + 256, lanes=128)
                    wide_scales = pl.reg.convert(encoded_scales, dtype=pl.FP32)
                    bf_scales = pl.reg.convert(wide_scales, dtype=pl.BF16, rounding="R", saturate=False)
                    scale_codes = pl.reg.interpret_cast(bf_scales, dtype=pl.UINT16)
                else:
                    scale_codes = pl.reg.load(scale_flat, scale, lanes=128)
                for chunk in pl.unroll(4):
                    destination = row * 16 + chunk * (SPARSE_RAW_ROW_TILE + 1) * 128
                    packed = pl.reg.load(payload, source + chunk * 64, lanes=64)
                    values = pl.reg.convert(packed, dtype=pl.BF16)
                    scales = pl.reg.interpret_cast(
                        pl.reg.gather_lanes(
                            scale_codes, pl.reg.adds(group_indices, pl.cast(chunk * 8, pl.UINT16), full)
                        ),
                        dtype=pl.BF16,
                    )
                    scaled = pl.reg.mul(values, scales, valid)
                    _write = pl.reg.store(nz, destination, scaled, full, block_stride=SPARSE_RAW_ROW_TILE + 1)
            else:
                # The FP8 scales occupy the last 16 words of the raw row.
                # Load the aligned 128-word window ending at the row boundary.
                if deepinfer_cache:
                    # UB 中从 32 字节对齐地址加载，将 UE8M0 还原为 BF16。
                    scale_index_base = 96
                    exponent_bytes = pl.reg.load(raw_bytes, source + 416, lanes=128)
                    exponent_words = pl.reg.convert(exponent_bytes, dtype=pl.UINT16)
                    scale_codes_fp8 = pl.reg.shift_lefts(exponent_words, 7, full)
                    underflow = pl.reg.compares(exponent_words, 0, full, predicate="eq")
                    nan = pl.reg.compares(exponent_words, 255, full, predicate="eq")
                    scale_codes_fp8 = pl.reg.select(underflow, pl.reg.broadcast(64, lanes=128, dtype=pl.UINT16), scale_codes_fp8)
                    scale_codes_fp8 = pl.reg.select(nan, pl.reg.broadcast(32704, lanes=128, dtype=pl.UINT16), scale_codes_fp8)
                else:
                    scale_index_base = 112
                    scale_codes_fp8 = pl.reg.load(scale_flat, scale - 112, lanes=128)
                for chunk in pl.hardware_loop(4):
                    destination = row * 16 + chunk * (SPARSE_RAW_ROW_TILE + 1) * 128
                    encoded = pl.reg.load(payload, source + chunk * 128, lanes=128)
                    widened = pl.reg.convert(encoded, dtype=pl.FP32)
                    # Keep both physical FP32 registers in one logical value so
                    # PTOAS can combine their BF16 conversions before the NZ store.
                    values = pl.reg.convert(widened, dtype=pl.BF16, rounding="R", saturate=False)
                    scales = pl.reg.interpret_cast(
                        pl.reg.gather_lanes(
                            scale_codes_fp8,
                            pl.reg.adds(group_indices, pl.cast(scale_index_base + chunk * 4, pl.UINT16), full),
                        ),
                        dtype=pl.BF16,
                    )
                    scaled = pl.reg.mul(values, scales, valid)
                    _write = pl.reg.store(nz, destination, scaled, full, block_stride=SPARSE_RAW_ROW_TILE + 1)
    return nz


@pl.jit.inline(auto_scope=False)
def _sparse_online_softmax(
    score: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PART_TILE], pl.FP32, pl.Mem.Vec],
    ids: pl.Tile[[1, SPARSE_PART_TILE], pl.INT32, pl.Mem.Vec],
    old_max: pl.Tile[[2, SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    old_den: pl.Tile[[2, SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    correction: pl.Tile[[2, SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    state_slot: pl.Scalar[pl.INDEX],
    alpha_slot: pl.Scalar[pl.INDEX],
):
    """Two register passes of the online softmax, with the original BF16 P boundary."""
    weights: pl.Tile[
        [SPARSE_LANE_HEAD_TILE, SPARSE_PART_TILE],
        pl.BF16,
        pl.Mem.Vec,
        pl.TileView(
            blayout=pl.TileLayout.col_major,
            slayout=pl.TileLayout.row_major,
            fractal=512,
            compact=pl.CompactMode.row_plus_one,
        ),
    ] = pl.tile.create([SPARSE_LANE_HEAD_TILE, SPARSE_PART_TILE], pl.BF16, target_memory=pl.Mem.Vec)
    maximum = old_max
    denominator = old_den
    ids_flat = pl.tile.reshape(ids, [SPARSE_PART_TILE])
    scores = pl.tile.reshape(score, [SPARSE_LANE_HEAD_TILE * SPARSE_PART_TILE])
    max_flat = pl.tile.reshape(maximum, [2 * SPARSE_LANE_HEAD_TILE])
    den_flat = pl.tile.reshape(denominator, [2 * SPARSE_LANE_HEAD_TILE])
    alpha_flat = pl.tile.reshape(correction, [2 * SPARSE_LANE_HEAD_TILE])
    prior_max = pl.tile.reshape(old_max, [2 * SPARSE_LANE_HEAD_TILE])
    prior_den = pl.tile.reshape(old_den, [2 * SPARSE_LANE_HEAD_TILE])
    with pl.reg_scope(auto_sync=False):
        # One selected state window; PTOAS folds this single-iteration loop.
        for state_window in pl.hardware_loop(1):
            state_offset = state_slot * SPARSE_LANE_HEAD_TILE
            full = pl.reg.full_mask(lanes=SPARSE_PART_TILE)
            heads = pl.reg.full_mask(lanes=SPARSE_LANE_HEAD_TILE)
            valid = pl.reg.compares(pl.reg.load(ids_flat, 0, lanes=SPARSE_PART_TILE), 0, full, predicate="ge")
            invalid = pl.reg.broadcast(-1e30, lanes=SPARSE_PART_TILE, dtype=pl.FP32)
            old_m = pl.reg.load(prior_max, state_offset, lanes=SPARSE_LANE_HEAD_TILE)
            old_l = pl.reg.load(prior_den, state_offset, lanes=SPARSE_LANE_HEAD_TILE)
            pl.reg.mem_bar("VLD_VST")
            for row in pl.hardware_loop(SPARSE_LANE_HEAD_TILE):
                value = pl.reg.muls(
                    pl.reg.load(scores, row * SPARSE_PART_TILE, lanes=SPARSE_PART_TILE), SCALE, full
                )
                value = pl.reg.select(valid, value, invalid)
                row_max = pl.reg.reduce_max(value, full)
                old = pl.reg.load(prior_max, state_offset + row, lanes=1)
                next_max = pl.reg.maximum(row_max, old, pl.reg.full_mask(lanes=1))
                _write_max = pl.reg.store(max_flat, state_offset + row, next_max)
            pl.reg.mem_bar("VST_VLD")
            next_m = pl.reg.load(max_flat, state_offset, lanes=SPARSE_LANE_HEAD_TILE)
            alpha = pl.reg.expdif(old_m, next_m, heads)
            _write_alpha = pl.reg.store(alpha_flat, alpha_slot * SPARSE_LANE_HEAD_TILE, alpha)
            for row in pl.hardware_loop(SPARSE_LANE_HEAD_TILE):
                value = pl.reg.muls(
                    pl.reg.load(scores, row * SPARSE_PART_TILE, lanes=SPARSE_PART_TILE), SCALE, full
                )
                mx = pl.reg.broadcast(
                    pl.reg.load(max_flat, state_offset + row, lanes=1), lanes=SPARSE_PART_TILE, dtype=pl.FP32
                )
                probability = pl.reg.expdif(value, mx, valid)
                tile_sum = pl.reg.reduce_sum(probability, full, reassoc=True)
                _write_den = pl.reg.store(den_flat, state_offset + row, tile_sum)
                bf = pl.reg.convert(probability, dtype=pl.BF16, rounding="R", saturate=False)
                _write_weight = pl.reg.store(weights, row * 16, bf, full, block_stride=SPARSE_LANE_HEAD_TILE + 1)
            pl.reg.mem_bar("VST_VLD")
            new_l = pl.reg.load(den_flat, state_offset, lanes=SPARSE_LANE_HEAD_TILE)
            total = pl.reg.add(pl.reg.mul(old_l, alpha, heads), new_l, heads)
            _total = pl.reg.store(den_flat, state_offset, total, heads)
    return weights


@pl.jit.inline(auto_scope=False)
def _sparse_normalize(
    maximum: pl.Tile[[2, SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    denominator: pl.Tile[[2, SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    sink: pl.Tile[[1, SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    multiplier: pl.Tile[[1, SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    state_slot: pl.Scalar[pl.INDEX],
):
    mf = pl.tile.reshape(maximum, [2 * SPARSE_LANE_HEAD_TILE])
    df = pl.tile.reshape(denominator, [2 * SPARSE_LANE_HEAD_TILE])
    sf = pl.tile.reshape(sink, [SPARSE_LANE_HEAD_TILE])
    nf = pl.tile.reshape(multiplier, [SPARSE_LANE_HEAD_TILE])
    with pl.reg_scope(auto_sync=False):
        # One selected state window; PTOAS folds this single-iteration loop.
        for state_window in pl.hardware_loop(1):
            state_offset = state_slot * SPARSE_LANE_HEAD_TILE
            mask = pl.reg.full_mask(lanes=SPARSE_LANE_HEAD_TILE)
            m = pl.reg.load(mf, state_offset, lanes=SPARSE_LANE_HEAD_TILE)
            d = pl.reg.load(df, state_offset, lanes=SPARSE_LANE_HEAD_TILE)
            s = pl.reg.load(sf, 0, lanes=SPARSE_LANE_HEAD_TILE)
            highest = pl.reg.maximum(m, s, mask)
            corr = pl.reg.expdif(m, highest, mask)
            d = pl.reg.mul(d, corr, mask)
            s = pl.reg.expdif(s, highest, mask)
            denom = pl.reg.add(d, s, mask)
            norm = pl.reg.div(corr, denom, mask)
            _write = pl.reg.store(nf, 0, norm, mask)
    return multiplier


@pl.jit.inline(auto_scope=False)
def _sparse_store_partial(
    value: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    partial: pl.Tensor,
    maximum: pl.Tile[[1, SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    denominator: pl.Tile[[1, SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    stats: pl.Tensor,
    partial_slot: pl.Scalar[pl.INDEX],
    lane: pl.Scalar[pl.INDEX],
    row: pl.Scalar[pl.INDEX],
    col: pl.constexpr,
    channel: pl.constexpr,
    whole_queries: pl.constexpr,
):
    if not whole_queries:
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, channel)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, channel)
        pl.tile.store(value, [row, col], partial)
        if channel == 0:
            pl.tile.store(maximum, [2 * partial_slot, lane * SPARSE_LANE_HEAD_TILE], stats)
            pl.tile.store(denominator, [2 * partial_slot + 1, lane * SPARSE_LANE_HEAD_TILE], stats)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, channel)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, channel)


@pl.jit.inline(auto_scope=False)
def _sparse_prefetch_angles(
    angles: pl.Tile[[2, 64], pl.FP32, pl.Mem.Vec],
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    token: pl.Scalar[pl.INDEX],
):
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 7)
    pl.tile.gather_row(angles, rope_cos, [0, 0], [token, 0], [1, 32])
    pl.tile.gather_row(angles, rope_sin, [1, 0], [token, 0], [1, 32])
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 7)


@pl.jit.inline(auto_scope=False)
def _sparse_emit_mxfp8(
    panel: pl.Tile[[SPARSE_MX_HEAD_TILE, SPARSE_PV_COL_TILE], pl.BF16, pl.Mem.Vec],
    result: pl.Tile[[2 * SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.BF16, pl.Mem.Vec],
    output: pl.Tensor,
    scales: pl.Tensor,
    angles: pl.Tile[[2, 64], pl.FP32, pl.Mem.Vec],
    row_start: pl.Scalar[pl.INDEX],
    col_start: pl.Scalar[pl.INDEX],
):
    """Store one normalized head half and its eight MX scale bytes per head."""
    token = row_start // LOCAL_H
    head = row_start % LOCAL_H
    src = pl.tile.reshape(panel, [SPARSE_MX_HEAD_TILE * SPARSE_PV_COL_TILE])
    if col_start != 0:
        cos_flat = pl.tile.reshape(pl.tile.slice(angles, [1, 64], [0, 0]), [64])
        sin_flat = pl.tile.reshape(pl.tile.slice(angles, [1, 64], [1, 0]), [64])
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 7)
        with pl.reg_scope():
            lower = pl.reg.active_mask(32, lanes=64)
            c = pl.reg.load(cos_flat, 0, lanes=64)
            s = pl.reg.load(sin_flat, 0, lanes=64)
            for row in pl.hardware_loop(SPARSE_MX_HEAD_TILE):
                offset = row * SPARSE_PV_COL_TILE + SPARSE_PV_COL_TILE - 64
                value = pl.reg.convert(pl.reg.load(src, offset, lanes=64), dtype=pl.FP32)
                even, odd = pl.reg.dintlv(value, value)
                real = pl.reg.add(pl.reg.mul(even, c, lower), pl.reg.mul(odd, s, lower), lower)
                imag = pl.reg.sub(pl.reg.mul(odd, c, lower), pl.reg.mul(even, s, lower), lower)
                rotated, _unused = pl.reg.intlv(real, imag)
                _rotated = pl.reg.store(src, offset, pl.reg.convert(rotated, dtype=pl.BF16, rounding="R", saturate=False))
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 7)
    maximum = pl.tile.slice(result, [1, SPARSE_MX_HEAD_TILE * 8], [SPARSE_LANE_HEAD_TILE, 0])
    reciprocal = pl.tile.slice(result, [1, SPARSE_MX_HEAD_TILE * 8], [SPARSE_LANE_HEAD_TILE + 1, 0])
    payload, exponents = pl.tile.quant_mx_raw(panel, maximum, reciprocal, group_axis=1)
    words = pl.reinterpret_view(payload, pl.UINT32, shape=[SPARSE_MX_HEAD_TILE * SPARSE_PV_COL_TILE // 4])
    code_words = pl.reinterpret_view(exponents, pl.UINT32, shape=[SPARSE_MX_HEAD_TILE * 2])
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=64)
        lower_codes = pl.reg.active_mask(32, lanes=64)
        lanes = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        index = pl.reg.bitwise_and(pl.reg.shift_rights(lanes, 3, full), pl.reg.broadcast(3, lanes=64, dtype=pl.UINT32), full)
        shifts = pl.reg.shift_lefts(index, 3, full)
        byte_mask = pl.reg.broadcast(0xff, lanes=64, dtype=pl.UINT32)
        keep = pl.reg.broadcast(0xffffffff, lanes=64, dtype=pl.UINT32)
        sign = pl.reg.broadcast(0x80808080, lanes=64, dtype=pl.UINT32)
        for code_row in pl.hardware_loop(SPARSE_MX_HEAD_TILE):
            low = pl.reg.broadcast(pl.reg.load(code_words, code_row * 2, lanes=1), lanes=64, dtype=pl.UINT32)
            high = pl.reg.broadcast(pl.reg.load(code_words, code_row * 2 + 1, lanes=1), lanes=64, dtype=pl.UINT32)
            code = pl.reg.bitwise_and(pl.reg.shift_right(pl.reg.select(lower_codes, low, high), shifts, full), byte_mask, full)
            nonzero = pl.reg.compares(code, 0, full, predicate="ne")
            values = pl.reg.load(words, code_row * 64, lanes=64)
            _cleared = pl.reg.store(words, code_row * 64, pl.reg.bitwise_and(values, pl.reg.select(nonzero, keep, sign), full))
    data = pl.tile.reinterpret_view(payload, pl.FP8E4M3FN)
    codes = pl.tile.reinterpret_view(exponents, pl.FP8E8M0)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
    pl.tile.store(data, [row_start, col_start], output)
    pl.tile.store(codes, [token, (col_start // SPARSE_PV_COL_TILE * LOCAL_H + head) * 8], scales)
    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)


@pl.jit.inline(auto_scope=False)
def _sparse_store_finished(
    result: pl.Tile[[2 * SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.BF16, pl.Mem.Vec],
    output: pl.Tensor,
    scales: pl.Tensor,
    angles: pl.Tile[[2, 64], pl.FP32, pl.Mem.Vec],
    row_start: pl.Scalar[pl.INDEX],
    col_start: pl.Scalar[pl.INDEX],
    fused: pl.constexpr,
):
    if fused:
        for half in pl.unroll(SPARSE_LANE_HEAD_TILE // SPARSE_MX_HEAD_TILE):
            row = half * SPARSE_MX_HEAD_TILE
            panel = pl.tile.slice(result, [SPARSE_MX_HEAD_TILE, SPARSE_PV_COL_TILE], [row, 0])
            _sparse_emit_mxfp8(panel, result, output, scales, angles, row_start + row, col_start)
    else:
        active = pl.tile.set_validshape(result, SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
        pl.tile.store(active, [row_start, col_start], output)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)


@pl.jit.inline(auto_scope=False)
def _sparse_finish_first(
    accumulator: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    norm: pl.Tile[[1, SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    result: pl.Tile[[2 * SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.BF16, pl.Mem.Vec],
    output: pl.Tensor,
    row_start: pl.Scalar[pl.INDEX],
    col_start: pl.constexpr,
    channel: pl.constexpr,
    scales: pl.Tensor,
    angles: pl.Tile[[2, 64], pl.FP32, pl.Mem.Vec],
    fused: pl.constexpr,
):
    """A window-only compact query has no previous PV to merge."""
    acc = pl.tile.reshape(accumulator, [SPARSE_LANE_HEAD_TILE * SPARSE_PV_COL_TILE])
    nf = pl.tile.reshape(norm, [SPARSE_LANE_HEAD_TILE])
    rf = pl.tile.reshape(result, [2 * SPARSE_LANE_HEAD_TILE * SPARSE_PV_COL_TILE])
    with pl.reg_scope(auto_sync=False):
        full = pl.reg.full_mask(lanes=128)
        for row in pl.hardware_loop(SPARSE_LANE_HEAD_TILE):
            weight = pl.reg.broadcast(pl.reg.load(nf, row, lanes=1), lanes=128, dtype=pl.FP32)
            for col in pl.hardware_loop(2):
                offset = row * SPARSE_PV_COL_TILE + col * 128
                value = pl.reg.mul(pl.reg.load(acc, offset, lanes=128), weight, full)
                converted = pl.reg.convert(value, dtype=pl.BF16, rounding="R", saturate=False)
                _write = pl.reg.store(rf, offset, converted)
    _sparse_store_finished(result, output, scales, angles, row_start, col_start, fused)


@pl.jit.inline(auto_scope=False)
def _sparse_update_channel(
    current: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    previous: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    alpha: pl.Tile[[2, SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    alpha_slot: pl.Scalar[pl.INDEX],
    norm: pl.Tile[[1, SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    result: pl.Tile[[2 * SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.BF16, pl.Mem.Vec],
    output: pl.Tensor,
    partial: pl.Tensor,
    maximum: pl.Tile[[1, SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    denominator: pl.Tile[[1, SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    stats: pl.Tensor,
    partial_slot: pl.Scalar[pl.INDEX],
    lane: pl.Scalar[pl.INDEX],
    row_start: pl.Scalar[pl.INDEX],
    partial_row: pl.Scalar[pl.INDEX],
    col_start: pl.constexpr,
    last: pl.Scalar[pl.BOOL],
    channel: pl.constexpr,
    scales: pl.Tensor,
    angles: pl.Tile[[2, 64], pl.FP32, pl.Mem.Vec],
    fused: pl.constexpr,
    whole_queries: pl.constexpr,
):
    """Online PV accumulation and final sink normalization in a single VF."""
    pl.system.wait_intra_block(SPARSE_FLAG_PV_READY + channel, pipe=pl.PipeType.V)
    pl.tile.mark_remote_written(current)
    curr = pl.tile.reshape(current, [SPARSE_LANE_HEAD_TILE * SPARSE_PV_COL_TILE])
    prev = pl.tile.reshape(previous, [SPARSE_LANE_HEAD_TILE * SPARSE_PV_COL_TILE])
    af = pl.tile.reshape(alpha, [2 * SPARSE_LANE_HEAD_TILE])
    nf = pl.tile.reshape(norm, [SPARSE_LANE_HEAD_TILE])
    if last and (whole_queries or partial_row < 0):
        rf = pl.tile.reshape(result, [2 * SPARSE_LANE_HEAD_TILE * SPARSE_PV_COL_TILE])
        with pl.reg_scope(auto_sync=False):
            all32 = pl.reg.full_mask(lanes=128)
            for row in pl.hardware_loop(SPARSE_LANE_HEAD_TILE):
                norm_reg = pl.reg.broadcast(pl.reg.load(nf, row, lanes=1), lanes=128, dtype=pl.FP32)
                corr = pl.reg.broadcast(
                    pl.reg.load(af, alpha_slot * SPARSE_LANE_HEAD_TILE + row, lanes=1), lanes=128, dtype=pl.FP32
                )
                for col in pl.hardware_loop(2):
                    offset = row * SPARSE_PV_COL_TILE + col * 128
                    value = pl.reg.load(curr, offset, lanes=128)
                    old = pl.reg.load(prev, offset, lanes=128)
                    value = pl.reg.add(pl.reg.mul(old, corr, all32), value, all32)
                    value = pl.reg.mul(value, norm_reg, all32)
                    converted = pl.reg.convert(value, dtype=pl.BF16, rounding="R", saturate=False)
                    _write = pl.reg.store(rf, offset, converted)
        _sparse_store_finished(result, output, scales, angles, row_start, col_start, fused)
    else:
        with pl.reg_scope(auto_sync=False):
            acc_all32 = pl.reg.full_mask(lanes=128)
            for acc_row in pl.hardware_loop(SPARSE_LANE_HEAD_TILE):
                acc_corr = pl.reg.broadcast(
                    pl.reg.load(af, alpha_slot * SPARSE_LANE_HEAD_TILE + acc_row, lanes=1),
                    lanes=128,
                    dtype=pl.FP32,
                )
                for acc_col in pl.hardware_loop(2):
                    acc_offset = acc_row * SPARSE_PV_COL_TILE + acc_col * 128
                    acc_value = pl.reg.load(curr, acc_offset, lanes=128)
                    acc_old = pl.reg.load(prev, acc_offset, lanes=128)
                    acc_value = pl.reg.add(pl.reg.mul(acc_old, acc_corr, acc_all32), acc_value, acc_all32)
                    _write_acc = pl.reg.store(prev, acc_offset, acc_value)
        if last:
            _sparse_store_partial(
                previous,
                partial,
                maximum,
                denominator,
                stats,
                partial_slot,
                lane,
                partial_row,
                col_start,
                channel, whole_queries,
            )
    pl.system.set_intra_block(SPARSE_FLAG_PV_FREE + channel, pipe=pl.PipeType.V)
    return previous


@pl.jit.inline(auto_scope=False)
def _sparse_merge_panel(
    partial: pl.Tensor,
    output: pl.Tensor,
    left: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    right: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    accum_lo: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    accum_hi: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    result: pl.Tile[[2 * SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.BF16, pl.Mem.Vec],
    wlf: pl.Tile[[SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    wrf: pl.Tile[[SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    head: pl.Scalar[pl.INDEX],
    left_slot: pl.Scalar[pl.INDEX],
    right_slot: pl.Scalar[pl.INDEX],
    cut: pl.Scalar[pl.INDEX],
    parts: pl.constexpr,
    panel: pl.Scalar[pl.INDEX],
    scales: pl.Tensor,
    angles: pl.Tile[[2, 64], pl.FP32, pl.Mem.Vec],
    fused: pl.constexpr,
):
    col = panel * SPARSE_PV_COL_TILE
    if fused:
        # The final fragment in this interval remains in its accumulated PV mailbox.
        if panel == 0:
            lf = pl.tile.reshape(accum_lo, [SPARSE_LANE_HEAD_TILE * SPARSE_PV_COL_TILE])
        else:
            lf = pl.tile.reshape(accum_hi, [SPARSE_LANE_HEAD_TILE * SPARSE_PV_COL_TILE])
    else:
        loaded_left = pl.tile.gather_row(
            left, partial, [0, 0], [left_slot * LOCAL_H + head, col], [SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE]
        )
        lf = pl.tile.reshape(loaded_left, [SPARSE_LANE_HEAD_TILE * SPARSE_PV_COL_TILE])
    loaded_right = pl.tile.gather_row(
        right, partial, [0, 0], [right_slot * LOCAL_H + head, col], [SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE]
    )
    rf = pl.tile.reshape(loaded_right, [SPARSE_LANE_HEAD_TILE * SPARSE_PV_COL_TILE])
    res = pl.tile.reshape(result, [2 * SPARSE_LANE_HEAD_TILE * SPARSE_PV_COL_TILE])
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
    with pl.reg_scope(auto_sync=False):
        full = pl.reg.full_mask(lanes=64)
        for row in pl.hardware_loop(SPARSE_LANE_HEAD_TILE):
            wa = pl.reg.broadcast(pl.reg.load(wlf, row, lanes=1), lanes=64, dtype=pl.FP32)
            wb = pl.reg.broadcast(pl.reg.load(wrf, row, lanes=1), lanes=64, dtype=pl.FP32)
            for chunk in pl.hardware_loop(SPARSE_PV_COL_TILE // 64):
                offset = row * SPARSE_PV_COL_TILE + chunk * 64
                va = pl.reg.mul(pl.reg.load(lf, offset, lanes=64), wa, full)
                vb = pl.reg.mul(pl.reg.load(rf, offset, lanes=64), wb, full)
                value = pl.reg.add(va, vb, full)
                _write = pl.reg.store(
                    res, offset, pl.reg.convert(value, dtype=pl.BF16, rounding="R", saturate=False)
                )
    _sparse_store_finished(result, output, scales, angles, cut // parts * LOCAL_H + head, col, fused)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)


@pl.jit.inline(auto_scope=False)
def _sparse_merge_boundary(
    partial: pl.Tensor[[SPARSE_PARTIAL_ROWS_DYN, HEAD_DIM], pl.FP32],
    stats: pl.Tensor[[SPARSE_STATS_ROWS_DYN, LOCAL_H], pl.FP32],
    sink: pl.Tensor[[1, LOCAL_H], pl.FP32],
    output: pl.Tensor,
    left: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    right: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    accum_lo: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    accum_hi: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    result: pl.Tile[[2 * SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.BF16, pl.Mem.Vec],
    boundary: pl.Scalar[pl.INDEX],
    head: pl.Scalar[pl.INDEX],
    cut: pl.Scalar[pl.INDEX],
    parts: pl.constexpr,
    scales: pl.Tensor,
    angles: pl.Tile[[2, 64], pl.FP32, pl.Mem.Vec],
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    fused: pl.constexpr,
):
    """Merge adjacent balanced intervals and include the sink exactly once."""
    left_slot = 2 * boundary - 1
    right_slot = 2 * boundary
    if fused:
        _sparse_prefetch_angles(angles, rope_cos, rope_sin, cut // parts)
    ml = pl.tile.load(stats, [2 * left_slot, head], [1, SPARSE_LANE_HEAD_TILE], target_memory=pl.Mem.Vec)
    ll = pl.tile.load(stats, [2 * left_slot + 1, head], [1, SPARSE_LANE_HEAD_TILE], target_memory=pl.Mem.Vec)
    mr = pl.tile.load(stats, [2 * right_slot, head], [1, SPARSE_LANE_HEAD_TILE], target_memory=pl.Mem.Vec)
    lr = pl.tile.load(stats, [2 * right_slot + 1, head], [1, SPARSE_LANE_HEAD_TILE], target_memory=pl.Mem.Vec)
    sk = pl.tile.load(sink, [0, head], [1, SPARSE_LANE_HEAD_TILE], target_memory=pl.Mem.Vec)
    wl = pl.tile.create([1, SPARSE_LANE_HEAD_TILE], pl.FP32, target_memory=pl.Mem.Vec)
    wr = pl.tile.create([1, SPARSE_LANE_HEAD_TILE], pl.FP32, target_memory=pl.Mem.Vec)
    mlf = pl.tile.reshape(ml, [SPARSE_LANE_HEAD_TILE])
    llf = pl.tile.reshape(ll, [SPARSE_LANE_HEAD_TILE])
    mrf = pl.tile.reshape(mr, [SPARSE_LANE_HEAD_TILE])
    lrf = pl.tile.reshape(lr, [SPARSE_LANE_HEAD_TILE])
    skf = pl.tile.reshape(sk, [SPARSE_LANE_HEAD_TILE])
    wlf = pl.tile.reshape(wl, [SPARSE_LANE_HEAD_TILE])
    wrf = pl.tile.reshape(wr, [SPARSE_LANE_HEAD_TILE])
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
    with pl.reg_scope(auto_sync=False):
        heads = pl.reg.full_mask(lanes=SPARSE_LANE_HEAD_TILE)
        m0 = pl.reg.load(mlf, 0, lanes=SPARSE_LANE_HEAD_TILE)
        m1 = pl.reg.load(mrf, 0, lanes=SPARSE_LANE_HEAD_TILE)
        l0 = pl.reg.load(llf, 0, lanes=SPARSE_LANE_HEAD_TILE)
        l1 = pl.reg.load(lrf, 0, lanes=SPARSE_LANE_HEAD_TILE)
        sink_reg = pl.reg.load(skf, 0, lanes=SPARSE_LANE_HEAD_TILE)
        maximum = pl.reg.maximum(pl.reg.maximum(m0, m1, heads), sink_reg, heads)
        a = pl.reg.expdif(m0, maximum, heads)
        b = pl.reg.expdif(m1, maximum, heads)
        den = pl.reg.add(pl.reg.mul(l0, a, heads), pl.reg.mul(l1, b, heads), heads)
        den = pl.reg.add(den, pl.reg.expdif(sink_reg, maximum, heads), heads)
        _left = pl.reg.store(wlf, 0, pl.reg.div(a, den, heads))
        _right = pl.reg.store(wrf, 0, pl.reg.div(b, den, heads))
    if fused:
        for panel in pl.unroll(2):
            _sparse_merge_panel(
                partial, output, left, right, accum_lo, accum_hi, result, wlf, wrf,
                head, left_slot, right_slot, cut, parts, panel, scales, angles, fused,
            )
    else:
        for panel in pl.range(2):
            _sparse_merge_panel(
                partial, output, left, right, accum_lo, accum_hi, result, wlf, wrf,
                head, left_slot, right_slot, cut, parts, panel, scales, angles, fused,
            )
    return output


@pl.jit.inline(auto_scope=False)
def _sparse_gather_half(
    window: pl.Tensor,
    compressed: pl.Tensor,
    window_indices: pl.Tensor,
    compressed_indices: pl.Tensor,
    raw: pl.Tile[[SPARSE_RAW_BUFFER_ROW_TILE, WINDOW_CACHE_BYTES], pl.UINT8, pl.Mem.Vec],
    ids: pl.Tile[[SPARSE_RAW_SLOTS, SPARSE_GATHER_ROW_TILE], pl.INT32, pl.Mem.Vec],
    ordinal: pl.Scalar[pl.INDEX],
    token: pl.Scalar[pl.INDEX],
    part: pl.Scalar[pl.INDEX],
    half: pl.Scalar[pl.INDEX],
    lane: pl.Scalar[pl.INDEX],
    deepinfer_cache: pl.constexpr,
):
    slot = (ordinal * 2 + half) % SPARSE_RAW_SLOTS
    event = SPARSE_EV_RAW_BASE + slot
    col = half * 64 + lane * SPARSE_GATHER_ROW_TILE
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, event)
    if part == 0:
        _ids_w = pl.tile.gather_row(ids, window_indices, [slot, 0], [token, col], [1, SPARSE_GATHER_ROW_TILE])
        _raw_w = _sparse_gather_raw(
            window, window_indices, raw, token, col, slot * SPARSE_GATHER_ROW_TILE, 528 if deepinfer_cache else WINDOW_CACHE_BYTES,
        )
    else:
        ccol = (part - 1) * SPARSE_PART_TILE + col
        _ids_c = pl.tile.gather_row(
            ids, compressed_indices, [slot, 0], [token, ccol], [1, SPARSE_GATHER_ROW_TILE]
        )
        _raw_c = _sparse_gather_raw(
            compressed, compressed_indices, raw, token, ccol, slot * SPARSE_GATHER_ROW_TILE, 288 if deepinfer_cache else COMPRESSED_CACHE_BYTES,
        )
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, event)


@pl.jit.inline(auto_scope=False)
def _sparse_dequant_half(
    raw: pl.Tile[[SPARSE_RAW_BUFFER_ROW_TILE, WINDOW_CACHE_BYTES], pl.UINT8, pl.Mem.Vec],
    ids: pl.Tile[[SPARSE_RAW_SLOTS, SPARSE_GATHER_ROW_TILE], pl.INT32, pl.Mem.Vec],
    nz_lo: pl.Tile[
        [SPARSE_RAW_ROW_TILE, HEAD_DIM],
        pl.BF16,
        pl.Mem.Vec,
        pl.TileView(
            blayout=pl.TileLayout.col_major,
            slayout=pl.TileLayout.row_major,
            fractal=512,
            compact=pl.CompactMode.row_plus_one,
        ),
    ],
    nz_hi: pl.Tile[
        [SPARSE_RAW_ROW_TILE, HEAD_DIM],
        pl.BF16,
        pl.Mem.Vec,
        pl.TileView(
            blayout=pl.TileLayout.col_major,
            slayout=pl.TileLayout.row_major,
            fractal=512,
            compact=pl.CompactMode.row_plus_one,
        ),
    ],
    kv: pl.Tile[[SPARSE_PART_TILE, HEAD_DIM], pl.BF16, pl.Mem.Mat],
    ordinal: pl.Scalar[pl.INDEX],
    part: pl.Scalar[pl.INDEX],
    half: pl.Scalar[pl.INDEX],
    lane: pl.Scalar[pl.INDEX],
    deepinfer_cache: pl.constexpr,
):
    slot = (ordinal * 2 + half) % SPARSE_RAW_SLOTS
    event = SPARSE_EV_RAW_BASE + slot
    raw_offset = slot * SPARSE_GATHER_ROW_TILE
    offset = half * 64 + lane * SPARSE_GATHER_ROW_TILE
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, event)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, SPARSE_EV_NZ_LO)
    if part == 0:
        _lo_w = _sparse_decode_chunk(raw, ids, nz_lo, raw_offset, raw_offset, False, deepinfer_cache)
    else:
        _lo_c = _sparse_decode_chunk(raw, ids, nz_lo, raw_offset, raw_offset, True, deepinfer_cache)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, SPARSE_EV_NZ_LO)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, SPARSE_EV_NZ_HI)
    if part == 0:
        _hi_w = _sparse_decode_chunk(raw, ids, nz_hi, raw_offset + 16, raw_offset + 16, False, deepinfer_cache)
    else:
        _hi_c = _sparse_decode_chunk(raw, ids, nz_hi, raw_offset + 16, raw_offset + 16, True, deepinfer_cache)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, SPARSE_EV_NZ_HI)
    # Raw payload is retired once both register decodes have consumed it.
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, event)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, SPARSE_EV_NZ_LO)
    kv = pl.tile.assemble(kv, nz_lo, [offset, 0])
    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, SPARSE_EV_NZ_LO)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, SPARSE_EV_NZ_HI)
    kv = pl.tile.assemble(kv, nz_hi, [offset + 16, 0])
    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, SPARSE_EV_NZ_HI)
    return kv


@pl.jit.inline(auto_scope=False)
def _sparse_compressed_vector_body(
    window: pl.Tensor,
    compressed: pl.Tensor,
    window_indices: pl.Tensor[[SPARSE_WINDOW_INDEX_ROWS_DYN, WINDOW_KEYS], pl.INT32],
    compressed_indices: pl.Tensor[[SPARSE_COMPRESSED_INDEX_ROWS_DYN, INDEX_TOPK], pl.INT32],
    sink: pl.Tensor[[1, LOCAL_H], pl.FP32],
    output: pl.Tensor,
    partial: pl.InOut[pl.Tensor[[SPARSE_PARTIAL_ROWS_DYN, HEAD_DIM], pl.FP32]],
    stats: pl.InOut[pl.Tensor[[SPARSE_STATS_ROWS_DYN, LOCAL_H], pl.FP32]],
    flags: pl.InOut[pl.Tensor[[SPARSE_READY_ROWS_DYN, 16], pl.INT32]],
    plan: pl.InOut[pl.Tensor[[SPARSE_PLAN_ROWS_DYN, SPARSE_PLAN_PACKET_TILE], pl.INT32]],
    num_tokens: pl.Scalar[pl.INT32],
    balanced: pl.Scalar[pl.INT32],
    parts: pl.constexpr,
    syncall_merge: pl.constexpr,
    compact: pl.constexpr,
    scales: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    fused: pl.constexpr,
    padded_rows: pl.Scalar[pl.INDEX],
    whole_queries: pl.constexpr,
    deepinfer_cache: pl.constexpr,
):
    p: pl.Tile[[LOCAL_H, SPARSE_PART_TILE], pl.BF16, pl.MemRef("compressed_p"), pl.Mem.Mat] = pl.tile.create(
        [LOCAL_H, SPARSE_PART_TILE], pl.BF16, target_memory=pl.Mem.Mat
    )
    score: pl.Tile[
        [SPARSE_LANE_HEAD_TILE, SPARSE_PART_TILE], pl.FP32, pl.MemRef("compressed_score"), pl.Mem.Vec
    ] = pl.tile.create([SPARSE_LANE_HEAD_TILE, SPARSE_PART_TILE], pl.FP32, target_memory=pl.Mem.Vec)
    pv_lo: pl.Tile[
        [SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.MemRef("compressed_pv_lo"), pl.Mem.Vec
    ] = pl.tile.create([SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, target_memory=pl.Mem.Vec)
    pv_hi: pl.Tile[
        [SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.MemRef("compressed_pv_hi"), pl.Mem.Vec
    ] = pl.tile.create([SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, target_memory=pl.Mem.Vec)
    accum_lo: pl.Tile[
        [SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.MemRef("compressed_accum_lo"), pl.Mem.Vec
    ] = pl.tile.create([SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, target_memory=pl.Mem.Vec)
    accum_hi: pl.Tile[
        [SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.MemRef("compressed_accum_hi"), pl.Mem.Vec
    ] = pl.tile.create([SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, target_memory=pl.Mem.Vec)
    # Narrowing writes behind unread FP32 values in the same peer mailbox.
    result_lo = pl.tile.reshape(
        pl.tile.reinterpret_view(pv_lo, pl.BF16), [2 * SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE]
    )
    result_hi = pl.tile.reshape(
        pl.tile.reinterpret_view(pv_hi, pl.BF16), [2 * SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE]
    )
    if fused:
        angles: pl.Tile[[2, 64], pl.FP32, pl.MemRef("sparse_mx_angles"), pl.Mem.Vec] = pl.tile.full(
            [2, 64], pl.FP32, 0.0
        )
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 7)
    else:
        angles = pl.tile.create([2, 64], pl.FP32, target_memory=pl.Mem.Vec)
    lane = pl.tile.get_subblock_idx()
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    begin, tiles, token_base, stride, queries = _sparse_work_plan(
        num_tokens, worker, workers, balanced, parts
    )
    max_queries = (pl.cast(num_tokens, pl.INDEX) + workers - 1) // workers
    count_cols = (max_queries + SPARSE_PLAN_PACKET_TILE - 1) // SPARSE_PLAN_PACKET_TILE * SPARSE_PLAN_PACKET_TILE
    code_base = SPARSE_PLAN_HEADER + count_cols
    plan_base = worker * (pl.tensor.dim(plan, 0) // workers)
    planned_tiles = pl.cast(0, pl.INDEX)
    planned_queries = pl.cast(0, pl.INDEX)
    if compact:
        pl.system.cacheinvalid()
        pl.system.fence()
        if pl.tensor.read(compressed_indices, [worker, INDEX_TOPK - 1]) < 0:
            if lane == 0:
                _sparse_plan_build(compressed_indices, plan, worker, workers, plan_base, queries, code_base, parts)
                pl.system.set_intra_block(SPARSE_FLAG_FINISH_ACK, pipe=pl.PipeType.S)
            pl.system.wait_intra_block(SPARSE_FLAG_FINISH_READY, pipe=pl.PipeType.S)
            pl.system.cacheinvalid()
            pl.system.fence()
            planned_tiles = pl.cast(pl.tensor.read(plan, [plan_base, 0]), pl.INDEX)
            planned_queries = pl.cast(pl.tensor.read(plan, [plan_base, 1]), pl.INDEX)
            tiles = planned_tiles + (queries - planned_queries) * parts
    if tiles > 0:
        # Both index tensors are read-only throughout this kernel. Refresh the
        # scalar GM cache once before starting the asynchronous DMA/VF pipeline.
        pl.system.cacheinvalid()
        pl.system.fence()
        pl.system.set_intra_block(SPARSE_FLAG_SCORE_FREE, pipe=pl.PipeType.V)
        pl.system.set_intra_block(SPARSE_FLAG_PV_FREE, pipe=pl.PipeType.V)
        pl.system.set_intra_block(SPARSE_FLAG_PV_FREE + 1, pipe=pl.PipeType.V)
        sink_tile = pl.tile.load(sink, [0, lane * SPARSE_LANE_HEAD_TILE], [1, SPARSE_LANE_HEAD_TILE])
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, SPARSE_EV_SINK)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, SPARSE_EV_SINK)
        maximum = pl.tile.full([2, SPARSE_LANE_HEAD_TILE], pl.FP32, -1e30)
        denominator = pl.tile.full([2, SPARSE_LANE_HEAD_TILE], pl.FP32, 0.0)
        alpha = pl.tile.full([2, SPARSE_LANE_HEAD_TILE], pl.FP32, 0.0)
        norm = pl.tile.full([1, SPARSE_LANE_HEAD_TILE], pl.FP32, 0.0)
        nz_lo: pl.Tile[
            [SPARSE_RAW_ROW_TILE, HEAD_DIM],
            pl.BF16,
            pl.MemRef("sparse_nz_lo"),
            pl.Mem.Vec,
            pl.TileView(
                blayout=pl.TileLayout.col_major,
                slayout=pl.TileLayout.row_major,
                fractal=512,
                compact=pl.CompactMode.row_plus_one,
            ),
        ] = pl.tile.create([SPARSE_RAW_ROW_TILE, HEAD_DIM], pl.BF16, target_memory=pl.Mem.Vec)
        nz_hi: pl.Tile[
            [SPARSE_RAW_ROW_TILE, HEAD_DIM],
            pl.BF16,
            pl.MemRef("sparse_nz_hi"),
            pl.Mem.Vec,
            pl.TileView(
                blayout=pl.TileLayout.col_major,
                slayout=pl.TileLayout.row_major,
                fractal=512,
                compact=pl.CompactMode.row_plus_one,
            ),
        ] = pl.tile.create([SPARSE_RAW_ROW_TILE, HEAD_DIM], pl.BF16, target_memory=pl.Mem.Vec)
        raw = pl.tile.full([SPARSE_RAW_BUFFER_ROW_TILE, WINDOW_CACHE_BYTES], pl.UINT8, 0)
        ids = pl.tile.full([SPARSE_RAW_SLOTS, SPARSE_GATHER_ROW_TILE], pl.INT32, -1)
        sm_ids = pl.tile.full([1, SPARSE_PART_TILE], pl.INT32, -1)
        maximum_flat = pl.tile.reshape(maximum, [2 * SPARSE_LANE_HEAD_TILE])
        denominator_flat = pl.tile.reshape(denominator, [2 * SPARSE_LANE_HEAD_TILE])
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, SPARSE_EV_SOFTMAX_IDS)
        for ev in pl.range(SPARSE_EV_RAW_BASE, SPARSE_EV_RAW_BASE + SPARSE_RAW_SLOTS):
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, ev)
        for ev in pl.range(SPARSE_EV_NZ_LO, SPARSE_EV_P + 1):
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, ev)
        # Gather t, dequant t-1, softmax t-3 and PV update t-4.
        # Double-buffer query statistics and correction factors, as in the C++ timeline.
        for tick in pl.range(tiles + 4):
            previous_ordinal = pl.max(0, tick - 1)
            _previous_query, previous_part, _previous_last = _sparse_task(
                plan, plan_base, begin, previous_ordinal, tiles, code_base, planned_tiles, planned_queries,
                parts, compact,
            )
            slot = previous_ordinal % SPARSE_KV_SLOTS
            if tick >= 1 and tick - 1 < tiles:
                pl.system.wait_intra_block(
                    pl.cast(slot + SPARSE_FLAG_KV_FREE, pl.INT32), pipe=pl.PipeType.MTE3
                )
            # Prioritize the score mailbox in whole-query workers. Split-query workers
            # first issue raw DMA so the other pipes can overlap its latency.
            for stage in pl.unroll(2):
                if (stage == 1 and whole_queries) or (stage == 0 and not whole_queries):
                    if tick < tiles:
                        gather_query, gather_part, _gather_last = _sparse_task(
                            plan, plan_base, begin, tick, tiles, code_base, planned_tiles, planned_queries, parts, compact,
                        )
                        gather_token = token_base + gather_query * stride
                        _sparse_gather_half(
                            window,
                            compressed,
                            window_indices,
                            compressed_indices,
                            raw,
                            ids,
                            tick,
                            gather_token,
                            gather_part,
                            0,
                            lane, deepinfer_cache,
                        )
                    if tick >= 1 and tick - 1 < tiles:
                        kv_first: pl.Tile[
                            [SPARSE_PART_TILE, HEAD_DIM],
                            pl.BF16,
                            pl.MemRef("compressed_kv", slots=SPARSE_KV_SLOTS)[slot],
                            pl.Mem.Mat,
                        ] = pl.tile.create([SPARSE_PART_TILE, HEAD_DIM], pl.BF16, target_memory=pl.Mem.Mat)
                        _kv_first = _sparse_dequant_half(
                            raw,
                            ids,
                            nz_lo,
                            nz_hi,
                            kv_first,
                            previous_ordinal,
                            previous_part,
                            0,
                            lane, deepinfer_cache,
                        )
                else:
                    if tick >= 3 and tick - 3 < tiles:
                        ordinal = tick - 3
                        softmax_query, softmax_part, _softmax_last = _sparse_task(
                            plan, plan_base, begin, ordinal, tiles, code_base, planned_tiles, planned_queries, parts, compact,
                        )
                        token = token_base + softmax_query * stride
                        state_slot = softmax_query % 2
                        alpha_slot = ordinal % 2
                        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, SPARSE_EV_SOFTMAX_IDS)
                        if softmax_part == 0:
                            _window_sm_ids = pl.tile.gather_row(
                                sm_ids, window_indices, [0, 0], [token, 0], [1, SPARSE_PART_TILE]
                            )
                        else:
                            _compressed_sm_ids = pl.tile.gather_row(
                                sm_ids,
                                compressed_indices,
                                [0, 0],
                                [token, (softmax_part - 1) * SPARSE_PART_TILE],
                                [1, SPARSE_PART_TILE],
                            )
                        if softmax_part == 0 or tick == 3:
                            with pl.reg_scope():
                                state_mask = pl.reg.full_mask(lanes=SPARSE_LANE_HEAD_TILE)
                                seed_m = pl.reg.broadcast(-1e30, lanes=SPARSE_LANE_HEAD_TILE, dtype=pl.FP32)
                                seed_l = pl.reg.broadcast(0.0, lanes=SPARSE_LANE_HEAD_TILE, dtype=pl.FP32)
                                for state_window in pl.hardware_loop(1):
                                    _seed_m = pl.reg.store(
                                        maximum_flat,
                                        (state_slot + state_window) * SPARSE_LANE_HEAD_TILE,
                                        seed_m,
                                        state_mask,
                                    )
                                    _seed_l = pl.reg.store(
                                        denominator_flat,
                                        (state_slot + state_window) * SPARSE_LANE_HEAD_TILE,
                                        seed_l,
                                        state_mask,
                                    )
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, SPARSE_EV_SOFTMAX_IDS)
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, SPARSE_EV_SOFTMAX_IDS)
                        pl.system.wait_intra_block(SPARSE_FLAG_SCORE_READY, pipe=pl.PipeType.V)
                        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, SPARSE_EV_P)
                        pl.tile.mark_remote_written(score)
                        weights = _sparse_online_softmax(
                            score, sm_ids, maximum, denominator, alpha, state_slot, alpha_slot
                        )
                        pl.system.set_intra_block(SPARSE_FLAG_SCORE_FREE, pipe=pl.PipeType.V)
                        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, SPARSE_EV_SOFTMAX_IDS)
                        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, SPARSE_EV_P)
                        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, SPARSE_EV_P)
                        pl.system.wait_intra_block(SPARSE_FLAG_P_FREE, pipe=pl.PipeType.MTE3)
                        p = pl.tile.assemble(p, weights, [lane * SPARSE_LANE_HEAD_TILE, 0])
                        pl.system.set_intra_block(SPARSE_FLAG_P_READY, pipe=pl.PipeType.MTE3)
                        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, SPARSE_EV_P)
            if tick < tiles:
                gather_query, gather_part, _gather_last = _sparse_task(
                    plan, plan_base, begin, tick, tiles, code_base, planned_tiles, planned_queries, parts, compact,
                )
                gather_token = token_base + gather_query * stride
                _sparse_gather_half(
                    window,
                    compressed,
                    window_indices,
                    compressed_indices,
                    raw,
                    ids,
                    tick,
                    gather_token,
                    gather_part,
                    1,
                    lane, deepinfer_cache,
                )
            if tick >= 1 and tick - 1 < tiles:
                kv_second: pl.Tile[
                    [SPARSE_PART_TILE, HEAD_DIM],
                    pl.BF16,
                    pl.MemRef("compressed_kv", slots=SPARSE_KV_SLOTS)[slot],
                    pl.Mem.Mat,
                ] = pl.tile.create([SPARSE_PART_TILE, HEAD_DIM], pl.BF16, target_memory=pl.Mem.Mat)
                _kv_second = _sparse_dequant_half(
                    raw,
                    ids,
                    nz_lo,
                    nz_hi,
                    kv_second,
                    previous_ordinal,
                    previous_part,
                    1,
                    lane, deepinfer_cache,
                )
                pl.system.set_intra_block(
                    pl.cast(slot + SPARSE_FLAG_KV_READY, pl.INT32), pipe=pl.PipeType.MTE3
                )
            if tick >= 4 and tick - 4 < tiles:
                ordinal = tick - 4
                update_query, update_part, last = _sparse_task(
                    plan, plan_base, begin, ordinal, tiles, code_base, planned_tiles, planned_queries, parts, compact,
                )
                token = token_base + update_query * stride
                state_slot = update_query % 2
                alpha_slot = ordinal % 2
                first = ordinal == 0 or update_part == 0
                row_start = token * LOCAL_H + lane * SPARSE_LANE_HEAD_TILE
                partial_slot = pl.cast(-1, pl.INDEX)
                if balanced != 0 and last:
                    if begin % parts != 0 and token == token_base:
                        partial_slot = 2 * worker
                    elif (begin + tiles) % parts != 0 and ordinal + 1 == tiles:
                        partial_slot = 2 * worker + 1
                partial_row = partial_slot * LOCAL_H + lane * SPARSE_LANE_HEAD_TILE
                max_row = pl.tile.slice(maximum, [1, SPARSE_LANE_HEAD_TILE], [state_slot, 0])
                den_row = pl.tile.slice(denominator, [1, SPARSE_LANE_HEAD_TILE], [state_slot, 0])
                if last and partial_slot < 0:
                    if fused:
                        _sparse_prefetch_angles(angles, rope_cos, rope_sin, token)
                    _norm = _sparse_normalize(maximum, denominator, sink_tile, norm, state_slot)
                if first:
                    pl.system.wait_intra_block(SPARSE_FLAG_PV_READY, pipe=pl.PipeType.V)
                    pl.tile.mark_remote_written(accum_lo)
                    if partial_slot >= 0:
                        _sparse_store_partial(
                            accum_lo, partial, max_row, den_row, stats, partial_slot, lane, partial_row, 0, 0, whole_queries
                        )
                    if compact or parts == 1:
                        if last and partial_slot < 0:
                            _sparse_finish_first(accum_lo, norm, result_lo, output, row_start, 0, 0, scales, angles, fused)
                    pl.system.set_intra_block(SPARSE_FLAG_PV_FREE, pipe=pl.PipeType.V)
                    pl.system.wait_intra_block(SPARSE_FLAG_PV_READY + 1, pipe=pl.PipeType.V)
                    pl.tile.mark_remote_written(accum_hi)
                    if partial_slot >= 0:
                        _sparse_store_partial(
                            accum_hi,
                            partial,
                            max_row,
                            den_row,
                            stats,
                            partial_slot,
                            lane,
                            partial_row,
                            SPARSE_PV_COL_TILE,
                            1, whole_queries,
                        )
                    if compact or parts == 1:
                        if last and partial_slot < 0:
                            _sparse_finish_first(
                                accum_hi, norm, result_hi, output, row_start, SPARSE_PV_COL_TILE, 1, scales, angles, fused,
                            )
                    pl.system.set_intra_block(SPARSE_FLAG_PV_FREE + 1, pipe=pl.PipeType.V)
                else:
                    # The first PV panel initialized both accumulators in an earlier tick.
                    pl.tile.mark_remote_written(accum_lo)
                    pl.tile.mark_remote_written(accum_hi)
                    _lo = _sparse_update_channel(
                        pv_lo,
                        accum_lo,
                        alpha,
                        alpha_slot,
                        norm,
                        result_lo,
                        output,
                        partial,
                        max_row,
                        den_row,
                        stats,
                        partial_slot,
                        lane,
                        row_start,
                        partial_row,
                        0,
                        last,
                        0,
                        scales, angles, fused, whole_queries,
                    )
                    _hi = _sparse_update_channel(
                        pv_hi,
                        accum_hi,
                        alpha,
                        alpha_slot,
                        norm,
                        result_hi,
                        output,
                        partial,
                        max_row,
                        den_row,
                        stats,
                        partial_slot,
                        lane,
                        row_start,
                        partial_row,
                        SPARSE_PV_COL_TILE,
                        last,
                        1,
                        scales, angles, fused, whole_queries,
                    )
                if not whole_queries:
                    if not syncall_merge and partial_slot >= 0 and partial_slot % 2 == 0:
                        # Publish the leading fragment as soon as both channels and
                        # statistics retire; the preceding worker can merge it.
                        ready_flag = pl.tile.full([1, 16], pl.INT32, 1)
                        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
                        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
                        pl.tile.store(ready_flag, [2 * worker + lane, 0], flags)
                        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.S, 0)
                        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.S, 0)
                        pl.system.fence()
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, SPARSE_EV_SOFTMAX_IDS)
        for ev in pl.range(SPARSE_EV_RAW_BASE, SPARSE_EV_RAW_BASE + SPARSE_RAW_SLOTS):
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, ev)
        for ev in pl.range(SPARSE_EV_NZ_LO, SPARSE_EV_P + 1):
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, ev)
        pl.system.wait_intra_block(SPARSE_FLAG_P_FREE, pipe=pl.PipeType.MTE3)
        for slot in pl.range(SPARSE_KV_SLOTS):
            pl.system.wait_intra_block(pl.cast(slot + SPARSE_FLAG_KV_FREE, pl.INT32), pipe=pl.PipeType.MTE3)
        pl.system.barrier(pipe=pl.PipeType.ALL)
        pl.system.set_intra_block(SPARSE_FLAG_FINISH_ACK, pipe=pl.PipeType.MTE3)
        pl.system.wait_intra_block(SPARSE_FLAG_FINISH_READY, pipe=pl.PipeType.V)
    if syncall_merge:
        # All AIVs must participate in the hard barrier. Publish the partial
        # numerators and statistics before merging adjacent worker intervals.
        pl.system.barrier(pipe=pl.PipeType.ALL)
        pl.system.cacheinvalid()
        pl.system.fence()
        pl.system.syncall(core_type=pl.KernelType.AIV)
        pl.system.cacheinvalid()
    if not whole_queries:
        if balanced != 0:
            boundary = worker + 1
            cut = pl.cast(num_tokens, pl.INDEX) * parts * boundary // workers
            if boundary < workers and cut % parts != 0:
                if not syncall_merge:
                    flag_row = 2 * boundary + lane
                    ready = pl.cast(0, pl.INT32)
                    while ready == 0:
                        pl.system.cacheinvalid(flags, [1, 1], [flag_row, 0])
                        pl.system.fence()
                        ready = pl.tensor.read(flags, [flag_row, 0])
                _merged = _sparse_merge_boundary(
                    partial,
                    stats,
                    sink,
                    output,
                    pv_lo,
                    pv_hi,
                    accum_lo,
                    accum_hi,
                    result_lo,
                    boundary,
                    lane * SPARSE_LANE_HEAD_TILE,
                    cut,
                    parts,
                    scales, angles, rope_cos, rope_sin, fused,
                )
    if fused:
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 7)
        for token in pl.range(num_tokens + worker, padded_rows, workers):
            pad_data = pl.tile.full([SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.INT8, 0)
            pad_scale = pl.tile.full([1, SPARSE_LANE_HEAD_TILE * 8], pl.UINT8, 0)
            pad_output = pl.tile.reinterpret_view(pad_data, pl.FP8E4M3FN)
            pad_codes = pl.tile.reinterpret_view(pad_scale, pl.FP8E8M0)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            for channel in pl.range(2):
                pl.tile.store(pad_output, [token * LOCAL_H + lane * SPARSE_LANE_HEAD_TILE, channel * SPARSE_PV_COL_TILE], output)
                pl.tile.store(pad_codes, [token, (channel * LOCAL_H + lane * SPARSE_LANE_HEAD_TILE) * 8], scales)
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
    return output, partial, stats, flags, plan, scales


@pl.jit.incore(level=pl.Level.AIV)
def _sparse_mxfp8_vector(
    window: pl.Tensor,
    compressed: pl.Tensor,
    window_indices: pl.Tensor[[SPARSE_WINDOW_INDEX_ROWS_DYN, WINDOW_KEYS], pl.INT32],
    compressed_indices: pl.Tensor[[SPARSE_COMPRESSED_INDEX_ROWS_DYN, INDEX_TOPK], pl.INT32],
    sink: pl.Tensor[[1, LOCAL_H], pl.FP32],
    output: pl.Out[pl.Tensor[[SPARSE_OUTPUT_ROWS_DYN, HEAD_DIM], pl.FP8E4M3FN]],
    partial: pl.InOut[pl.Tensor[[SPARSE_PARTIAL_ROWS_DYN, HEAD_DIM], pl.FP32]],
    stats: pl.InOut[pl.Tensor[[SPARSE_STATS_ROWS_DYN, LOCAL_H], pl.FP32]],
    flags: pl.InOut[pl.Tensor[[SPARSE_READY_ROWS_DYN, 16], pl.INT32]],
    plan: pl.InOut[pl.Tensor[[SPARSE_PLAN_ROWS_DYN, SPARSE_PLAN_PACKET_TILE], pl.INT32]],
    num_tokens: pl.Scalar[pl.INT32],
    balanced: pl.Scalar[pl.INT32],
    parts: pl.constexpr,
    syncall_merge: pl.constexpr,
    compact: pl.constexpr,
    scales: pl.Out[pl.Tensor[[SPARSE_PADDED_ROWS_DYN, LOCAL_H * (HEAD_DIM // 32)], pl.FP8E8M0]],
    rope_cos: pl.Tensor[[SPARSE_TRIG_ROWS_DYN, 32], pl.FP32],
    rope_sin: pl.Tensor[[SPARSE_TRIG_ROWS_DYN, 32], pl.FP32],
    padded_rows: pl.Scalar[pl.INDEX],
    whole_queries: pl.constexpr,
    deepinfer_cache: pl.constexpr,
):
    pl.func_attr({"split_aiv": True, "split": pl.SplitMode.NONE, "dual_aiv_dispatch": True})
    schedule = balanced
    if whole_queries:
        schedule = pl.cast(0, pl.INT32)
    output, partial, stats, flags, plan, scales = _sparse_compressed_vector_body(
        window, compressed, window_indices, compressed_indices, sink, output, partial, stats, flags, plan,
        num_tokens, schedule, parts, syncall_merge, compact, scales, rope_cos, rope_sin, True, padded_rows, whole_queries, deepinfer_cache,
    )
    return output, partial, stats, flags, plan, scales


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _sparse_mxfp8_group(
    query: pl.Tensor[[SPARSE_QUERY_ROWS_DYN, HEAD_DIM], pl.BF16],
    window: pl.Tensor,
    compressed: pl.Tensor,
    window_indices: pl.Tensor[[SPARSE_WINDOW_INDEX_ROWS_DYN, WINDOW_KEYS], pl.INT32],
    compressed_indices: pl.Tensor[[SPARSE_COMPRESSED_INDEX_ROWS_DYN, INDEX_TOPK], pl.INT32],
    sink: pl.Tensor[[1, LOCAL_H], pl.FP32],
    output: pl.Out[pl.Tensor[[SPARSE_OUTPUT_ROWS_DYN, HEAD_DIM], pl.FP8E4M3FN]],
    partial: pl.InOut[pl.Tensor[[SPARSE_PARTIAL_ROWS_DYN, HEAD_DIM], pl.FP32]],
    stats: pl.InOut[pl.Tensor[[SPARSE_STATS_ROWS_DYN, LOCAL_H], pl.FP32]],
    flags: pl.InOut[pl.Tensor[[SPARSE_READY_ROWS_DYN, 16], pl.INT32]],
    plan: pl.InOut[pl.Tensor[[SPARSE_PLAN_ROWS_DYN, SPARSE_PLAN_PACKET_TILE], pl.INT32]],
    num_tokens: pl.Scalar[pl.INT32],
    balanced: pl.Scalar[pl.INT32],
    parts: pl.constexpr,
    syncall_merge: pl.constexpr,
    compact: pl.constexpr,
    scales: pl.Out[pl.Tensor[[SPARSE_PADDED_ROWS_DYN, LOCAL_H * (HEAD_DIM // 32)], pl.FP8E8M0]],
    rope_cos: pl.Tensor[[SPARSE_TRIG_ROWS_DYN, 32], pl.FP32],
    rope_sin: pl.Tensor[[SPARSE_TRIG_ROWS_DYN, 32], pl.FP32],
    padded_rows: pl.Scalar[pl.INDEX],
    whole_queries: pl.constexpr,
    deepinfer_cache: pl.constexpr,
):
    output = _sparse_mxfp8_cube(
        query, output, compressed_indices, plan, num_tokens, balanced, parts, compact, syncall_merge, whole_queries,
    )
    output, partial, stats, flags, plan, scales = _sparse_mxfp8_vector(
        window,
        compressed,
        window_indices,
        compressed_indices,
        sink,
        output,
        partial,
        stats,
        flags,
        plan,
        num_tokens,
        balanced,
        parts,
        False,
        compact,
        scales, rope_cos, rope_sin, padded_rows, whole_queries, deepinfer_cache,
    )
    return output, partial, stats, flags, plan, scales


@pl.jit.inline(auto_scope=False)
def _attend_sparse_mxfp8(
    query: pl.Tensor,
    window_indices: pl.Tensor,
    window: pl.Tensor,
    compressed_indices: pl.Tensor,
    compressed: pl.Tensor,
    sink: pl.Tensor,
    output: pl.Tensor,
    scales: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    padded_rows: pl.Scalar[pl.INDEX],
    num_tokens: pl.Scalar[pl.INT32],
    compressed_keys: pl.constexpr,
    deepinfer_cache: pl.constexpr,
):
    """Fuse inverse RoPE and row-major MXFP8 quantization into sparse attention."""
    q = query[:num_tokens, :]
    flat_query = pl.reshape(q, [pl.tensor.dim(q, 0) * LOCAL_H, HEAD_DIM])
    flat_output = pl.reshape(output, [pl.tensor.dim(output, 0) * LOCAL_H, HEAD_DIM])
    sink_row = pl.reshape(sink, [1, LOCAL_H])
    wi = window_indices[:num_tokens, :]
    window_rows = pl.tensor.dim(window, 0) * pl.tensor.dim(window, 1)
    ci = compressed_indices[:num_tokens, :]
    compressed_rows = pl.tensor.dim(compressed, 0) * pl.tensor.dim(compressed, 1)
    flat_window = pl.reshape(window, [window_rows, pl.tensor.dim(window, 3)])
    flat_compressed = pl.reshape(compressed, [compressed_rows, pl.tensor.dim(compressed, 3)])
    if compressed_keys == 0:
        waves = pl.max(1, (num_tokens + SPARSE_VF_WORKER_TILE - 1) // SPARSE_VF_WORKER_TILE)
        workers = pl.max(1, (num_tokens + waves - 1) // waves)
    else:
        workers = pl.max(1, pl.min(num_tokens, SPARSE_VF_WORKER_TILE))
    workers = pl.min(workers, pl.system.available_cluster_count())
    parts = (WINDOW_KEYS + compressed_keys) // SPARSE_PART_TILE
    whole_tiles = (num_tokens + workers - 1) // workers * parts
    balanced_tiles = (num_tokens * parts + workers - 1) // workers
    balanced = pl.cast(0, pl.INT32)
    if num_tokens > workers and whole_tiles - balanced_tiles >= 3:
        balanced = pl.cast(1, pl.INT32)
    slots = pl.max(1, 2 * workers * balanced)
    partial = pl.create_tensor([slots * LOCAL_H, HEAD_DIM], dtype=pl.FP32)
    stats = pl.create_tensor([slots * 2, LOCAL_H], dtype=pl.FP32)
    flags = pl.create_tensor([slots, 16], dtype=pl.INT32)
    plan = pl.create_tensor([1, SPARSE_PLAN_PACKET_TILE], dtype=pl.INT32)
    if balanced != 0 and workers == pl.system.available_cluster_count():
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="sparse_mxfp8_full_reset") as reset:
            zeros = pl.tile.full([2 * SPARSE_VF_WORKER_TILE, 16], pl.INT32, 0)
            zeros = pl.tile.set_validshape(zeros, 2 * workers, 16)
            pl.tile.store(zeros, [0, 0], flags)
        with pl.spmd(pl.system.available_cluster_count(), name_hint="sparse_mxfp8_full", sync_start=True, deps=[reset]) as attended:
            flat_output, partial, stats, flags, plan, scales = _sparse_mxfp8_group(
                flat_query, flat_window, flat_compressed, wi, ci, sink_row, flat_output, partial, stats, flags, plan,
                num_tokens, balanced, (WINDOW_KEYS + compressed_keys) // SPARSE_PART_TILE, True, False, scales, rope_cos, rope_sin, padded_rows, False, deepinfer_cache,
            )
    elif balanced != 0:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="sparse_mxfp8_reset") as reset:
            zeros = pl.tile.full([2 * SPARSE_VF_WORKER_TILE, 16], pl.INT32, 0)
            zeros = pl.tile.set_validshape(zeros, 2 * workers, 16)
            pl.tile.store(zeros, [0, 0], flags)
        with pl.spmd(workers, name_hint="sparse_mxfp8", sync_start=True, deps=[reset]) as attended:
            flat_output, partial, stats, flags, plan, scales = _sparse_mxfp8_group(
                flat_query, flat_window, flat_compressed, wi, ci, sink_row, flat_output, partial, stats, flags, plan,
                num_tokens, balanced, (WINDOW_KEYS + compressed_keys) // SPARSE_PART_TILE, False, False, scales, rope_cos, rope_sin, padded_rows, False, deepinfer_cache,
            )
    else:
        with pl.spmd(workers, name_hint="sparse_mxfp8") as attended:
            flat_output, partial, stats, flags, plan, scales = _sparse_mxfp8_group(
                flat_query, flat_window, flat_compressed, wi, ci, sink_row, flat_output, partial, stats, flags, plan,
                num_tokens, balanced, (WINDOW_KEYS + compressed_keys) // SPARSE_PART_TILE, False, False, scales, rope_cos, rope_sin, padded_rows, True, deepinfer_cache,
            )
    return attended


@pl.jit.inline(auto_scope=False)
def gather_sparse_attention_mxfp8_layout(
    query: pl.Tensor,
    window_indices: pl.Tensor,
    window: pl.Tensor,
    compressed_indices: pl.Tensor,
    compressed: pl.Tensor,
    sink: pl.Tensor,
    output: pl.Tensor,
    scales: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    padded_rows: pl.Scalar[pl.INDEX],
    num_tokens: pl.Scalar[pl.INT32],
    compressed_keys: pl.constexpr,
    deepinfer_cache: pl.constexpr,
):
    return _attend_sparse_mxfp8(
        query, window_indices, window, compressed_indices, compressed, sink,
        output, scales, rope_cos, rope_sin, padded_rows, num_tokens, compressed_keys, deepinfer_cache,
    )
