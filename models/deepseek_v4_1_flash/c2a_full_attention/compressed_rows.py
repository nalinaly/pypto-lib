# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""复用隐藏层输入计算双投影，并按 gate 在前、KV 在后的布局更新环形状态。"""

import pypto.language as pl
from compressor import _pool_normalize, _rotate_quantize
from config import FLASH as M, STATE_CAPACITY, B_DYN, Q_START_DYN, T_DYN, C2A_STORAGE_ROWS

D = M.hidden_size
HEAD_DIM = M.head_dim
STATE_WIDTH = 2 * M.head_dim


@pl.jit.inline
def _current_hidden_tile(source: pl.Tensor, weight: pl.Tensor, output: pl.Tensor,
                         row: pl.Scalar[pl.INDEX], col: pl.Scalar[pl.INDEX],
                         rows: pl.Scalar[pl.INDEX], n: pl.constexpr, tile_rows: pl.constexpr):
    """在同一个 AIC 任务内按列选取一项投影，量化前保留 FP32 累加。"""
    a = pl.load(source, [row, 0], [tile_rows, 512], valid_shape=[rows, 512], target_memory=pl.Mem.Mat)
    b = pl.load(weight, [0, col], [512, n], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
    acc = pl.matmul(pl.set_validshape(a, tile_rows, 512), b)
    for k in pl.pipeline(512, D, 512, stage=2):
        a = pl.load(source, [row, k], [tile_rows, 512], valid_shape=[rows, 512], target_memory=pl.Mem.Mat)
        b = pl.load(weight, [k, col], [512, n], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        acc = pl.matmul_acc(acc, pl.set_validshape(a, tile_rows, 512), b)
    output = pl.store(pl.set_validshape(acc, rows, n), [row, col], output)
    return output


@pl.jit.inline
def _current_hidden_pair(x: pl.Tensor, wkv: pl.Tensor, wgate: pl.Tensor,
                         kv: pl.Tensor, gate: pl.Tensor, row: pl.Scalar[pl.INDEX],
                         col: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX], tile_rows: pl.constexpr):
    """同一个 BF16 输入列块同时供给两路 GEMM，分别保留各自的 FP32 K 累加链。"""
    a = pl.load(x, [row, 0], [tile_rows, 512], valid_shape=[rows, 512], target_memory=pl.Mem.Mat)
    left = pl.set_validshape(a, tile_rows, 512)
    wk = pl.load(wkv, [0, col], [512, 64], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
    wg = pl.load(wgate, [0, col], [512, 64], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
    sum_kv = pl.matmul(left, wk)
    sum_gate = pl.matmul(left, wg)
    for k in pl.pipeline(512, D, 512, stage=2):
        a = pl.load(x, [row, k], [tile_rows, 512], valid_shape=[rows, 512], target_memory=pl.Mem.Mat)
        left = pl.set_validshape(a, tile_rows, 512)
        wk = pl.load(wkv, [k, col], [512, 64], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        wg = pl.load(wgate, [k, col], [512, 64], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        sum_kv = pl.matmul_acc(sum_kv, left, wk)
        sum_gate = pl.matmul_acc(sum_gate, left, wg)
    kv = pl.store(pl.set_validshape(sum_kv, rows, 64), [row, col], kv)
    gate = pl.store(pl.set_validshape(sum_gate, rows, 64), [row, col], gate)
    return kv, gate


@pl.jit.inline
def c2a_current_hidden_project(x: pl.Tensor, wkv: pl.Tensor, wgate: pl.Tensor,
                               widx: pl.Tensor, kv: pl.Tensor, gate: pl.Tensor,
                               heads: pl.Tensor, num_tokens: pl.Scalar[pl.INT32], tile_rows: pl.constexpr):
    panels = HEAD_DIM // 64
    blocks = (num_tokens + tile_rows - 1) // tile_rows * (panels + 1)
    workers = pl.max(pl.min(blocks, pl.system.available_cluster_count()), 1)
    with pl.spmd(workers, name_hint="c2a_current_hidden_pair"):
        worker = pl.tile.get_block_idx()
        for tile in pl.range(worker, blocks, workers):
            row = tile // (panels + 1) * tile_rows
            panel = tile % (panels + 1)
            rows = pl.min(tile_rows, num_tokens - row)
            if panel < panels:
                kv, gate = _current_hidden_pair(x, wkv, wgate, kv, gate, row, panel * 64, rows, tile_rows)
            else:
                heads = _current_hidden_tile(x, widx, heads, row, 0, rows, 32, tile_rows)
    return kv, gate, heads


@pl.jit.inline(auto_scope=False)
def _pool_and_publish_row(kv_proj: pl.Tensor, score_proj: pl.Tensor, state_flat: pl.Tensor,
                          gamma: pl.Tile[[512], pl.BF16, pl.Mem.Vec], latent: pl.Tensor,
                          cosine: pl.Tensor, sine: pl.Tensor, cache_flat: pl.Tensor,
                          token: pl.Scalar[pl.INDEX], previous: pl.Scalar[pl.INDEX], target: pl.Scalar[pl.INT64],
                          deepinfer_cache: pl.constexpr):
    # 非负 previous 指向本次投影。负值以 -2-槽号编码上一轮的状态。
    if deepinfer_cache:
        kv_column = 512
        gate_column = 0
    else:
        kv_column = 0
        gate_column = 512
    current_kv_row = pl.load(kv_proj, [token, 0], [1, 512], target_memory=pl.Mem.Vec)
    ck = pl.reshape(current_kv_row, [512])
    current_score_row = pl.load(score_proj, [token, 0], [1, 512], target_memory=pl.Mem.Vec)
    cs = pl.reshape(current_score_row, [512])
    pk = pl.create_tile([512], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    ps = pl.create_tile([512], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    if previous >= 0:
        previous_kv_row = pl.load(kv_proj, [previous, 0], [1, 512], target_memory=pl.Mem.Vec)
        pk = pl.reshape(previous_kv_row, [512])
        previous_score_row = pl.load(
            score_proj, [previous, 0], [1, 512],
            target_memory=pl.Mem.Vec,
        )
        ps = pl.reshape(previous_score_row, [512])
    else:
        history = -2 - previous
        history_kv_row = pl.load(state_flat, [history, kv_column], [1, 512], target_memory=pl.Mem.Vec)
        pk = pl.reshape(history_kv_row, [512])
        history_score_row = pl.load(
            state_flat, [history, gate_column], [1, 512],
            target_memory=pl.Mem.Vec,
        )
        ps = pl.reshape(history_score_row, [512])
    pooled, rotated = _pool_normalize(ck, cs, pk, ps, gamma)
    latent_row = pl.reshape(pooled, [1, 512])
    pl.store(latent_row, [token, 0], latent)
    if target >= 0:
        cosine_row = pl.load(cosine, [token, 0], [1, 32], target_memory=pl.Mem.Vec)
        cosv = pl.reshape(cosine_row, [32])
        sine_row = pl.load(sine, [token, 0], [1, 32], target_memory=pl.Mem.Vec)
        sinv = pl.reshape(sine_row, [32])
        payload, factors = _rotate_quantize(rotated, cosv, sinv, round_even=True)
        pl.store(pl.reshape(payload, [1, 256]), [target, 0], cache_flat)
        scale_bytes = pl.tile.slice(pl.reshape(factors, [1, 64]), [1, 32], [0, 0])
        pl.store(scale_bytes, [target, 256], cache_flat)
    return latent, cache_flat


@pl.jit.incore
def _c2a_compress(
    kv_proj: pl.Tensor,
    score_proj: pl.Tensor,
    state_cache: pl.InOut[pl.Tensor],
    position_ids: pl.Tensor,
    norm_weight: pl.Tensor,
    latent: pl.InOut[pl.Tensor],
    query_start_loc: pl.Tensor,
    token_to_req_indices: pl.Tensor,
    state_block_table: pl.Tensor,
    slots: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    cache: pl.InOut[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
    num_state_blocks: pl.Scalar[pl.INT32],
    ring_size: pl.constexpr,
    phase_begin: pl.constexpr,
    phase_end: pl.constexpr,
    partition: pl.constexpr,
    deepinfer_cache: pl.constexpr,
):
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    requests = pl.tensor.dim(state_block_table, 0)
    state_flat = state_cache
    cache_flat = cache
    if deepinfer_cache:
        kv_column = 512
        gate_column = 0
    else:
        kv_column = 0
        gate_column = 512
    weight_row = pl.load(norm_weight, [0], [512], target_memory=pl.Mem.Vec)
    gamma = pl.reshape(weight_row, [512])
    for phase in pl.range(phase_begin, phase_end):
        for request in pl.range(requests + 2):
            block = -1
            start = 0
            end = pl.cast(num_tokens, pl.INDEX)
            if request < requests:
                block_id = pl.tensor.read(state_block_table, [request, 0])
                block = pl.cast(block_id, pl.INDEX)
                request_start = pl.tensor.read(query_start_loc, [request])
                start = pl.cast(request_start, pl.INDEX)
                request_end = pl.tensor.read(query_start_loc, [request + 1])
                end = pl.cast(request_end, pl.INDEX)
            elif request == requests:
                prefix_end = pl.tensor.read(query_start_loc, [0])
                end = pl.cast(prefix_end, pl.INDEX)
            else:
                suffix_start = pl.tensor.read(query_start_loc, [requests])
                start = pl.cast(suffix_start, pl.INDEX)
            valid_block = block >= 0 and block < num_state_blocks
            owner = request % workers
            if valid_block:
                owner = block % workers
            if partition == "token":
                owner = request % workers
            start = pl.max(start, 0)
            end = pl.min(end, num_tokens)
            if owner == worker:
                begin = start
                if phase == 1:
                    begin = pl.max(start, end - ring_size)
                for token in pl.range(begin, end):
                    position = pl.tensor.read(position_ids, [token])
                    req = pl.tensor.read(token_to_req_indices, [token])
                    valid = valid_block and req == request and (position >= 0)
                    if phase == 0:
                        if valid and position % 2 == 1:
                            target = pl.tensor.read(slots, [token])
                            for future in pl.range(token + 1, num_tokens):
                                future_slot = pl.tensor.read(slots, [future])
                                same_slot = future_slot == target
                                if same_slot and target >= 0:
                                    future_req = pl.tensor.read(token_to_req_indices, [future])
                                    future_pos = pl.tensor.read(position_ids, [future])
                                    if (
                                        future_req >= 0
                                        and future_req < requests
                                        and (future_pos >= 0)
                                        and (future_pos % 2 == 1)
                                    ):
                                        future_block = pl.tensor.read(state_block_table, [future_req, 0])
                                        future_start = pl.tensor.read(query_start_loc, [future_req])
                                        future_end = pl.tensor.read(query_start_loc, [future_req + 1])
                                        if (
                                            future_block >= 0
                                            and future_block < num_state_blocks
                                            and (future >= future_start)
                                            and (future < future_end)
                                        ):
                                            target = pl.cast(-1, pl.INT64)
                            previous = token - 1
                            if token == start:
                                history = block * ring_size + (position - 1) % ring_size
                                previous = -2 - history
                            latent, cache_flat = _pool_and_publish_row(
                                kv_proj, score_proj, state_flat, gamma, latent, cosine, sine, cache_flat,
                                token, previous, target, deepinfer_cache,
                            )
                        else:
                            zero = pl.tile.full([1, 512], dtype=pl.BF16, value=0.0)
                            pl.store(zero, [token, 0], latent)
                    elif valid:
                        row = block * ring_size + position % ring_size
                        kv = pl.load(kv_proj, [token, 0], [1, 512], target_memory=pl.Mem.Vec)
                        score = pl.load(score_proj, [token, 0], [1, 512], target_memory=pl.Mem.Vec)
                        pl.store(kv, [row, kv_column], state_flat)
                        pl.store(score, [row, gate_column], state_flat)
    return state_cache, latent, cache


@pl.jit.inline(auto_scope=False)
def c2a_compressor_publish_layout(
    kv_proj: pl.Tensor[[T_DYN, HEAD_DIM], pl.FP32],
    score_proj: pl.Tensor[[T_DYN, HEAD_DIM], pl.FP32],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    state_cache: pl.Tensor,
    norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    latent: pl.Tensor[[T_DYN, HEAD_DIM], pl.BF16],
    num_tokens: pl.Scalar[pl.INT32],
    cosine: pl.Tensor,
    sine: pl.Tensor,
    slots: pl.Tensor[[T_DYN], pl.INT64],
    cache: pl.Tensor,
    partition: pl.constexpr,
    deepinfer_cache: pl.constexpr,
):
    """Pool spans by request or token partition and publish the latest state slots."""
    active_tokens = pl.cast(num_tokens, pl.INT32)
    blocks = pl.cast(pl.tensor.dim(state_cache, 0), pl.INT32)
    requests = pl.tensor.dim(state_block_table, 0)
    tokens = pl.tensor.dim(kv_proj, 0)
    # Each request can add both a leading and a trailing partial four-position span.
    groups = (tokens + 3) // 4 + 2 * requests
    mapped_starts = pl.create_tensor([groups + 1], dtype=pl.INT32)
    mapped_requests = pl.create_tensor([tokens], dtype=pl.INT32)
    mapped_blocks = pl.create_tensor([groups, 1], dtype=pl.INT32)
    native_blocks = pl.tensor.dim(state_cache, 0) * (STATE_CAPACITY // 4)
    native_state = pl.reshape(state_cache, [native_blocks, 4, STATE_WIDTH])
    with pl.spmd(1, name_hint="c2a_four_slot_requests"):
        worker = pl.tile.get_block_idx()
        for row in pl.range(worker, tokens):
            pl.write(mapped_requests, [row], pl.cast(-1, pl.INT32))
        for group in pl.range(groups):
            pl.write(mapped_starts, [group], active_tokens)
            pl.write(mapped_blocks, [group, 0], pl.cast(-1, pl.INT32))
        pl.write(mapped_starts, [groups], active_tokens)
        count = pl.cast(0, pl.INT32)
        for request in pl.range(requests):
            start = pl.max(pl.min(pl.read(query_start_loc, [request]), active_tokens), 0)
            end = pl.max(pl.min(pl.read(query_start_loc, [request + 1]), active_tokens), start)
            if start < end:
                first_position = pl.max(pl.read(position_ids, [start]), 0)
                offset = first_position % 4
                chunks = (end - start + offset + 3) // 4
                block = pl.read(state_block_table, [request, 0])
                for chunk in pl.range(chunks):
                    begin = start + pl.max(chunk * 4 - offset, 0)
                    limit = pl.min(start + (chunk + 1) * 4 - offset, end)
                    position = first_position + begin - start
                    native_block = pl.cast(-1, pl.INT32)
                    if block >= 0 and block < blocks:
                        ring_group = position // 4 % (STATE_CAPACITY // 4)
                        native_block = pl.cast(block * (STATE_CAPACITY // 4) + ring_group, pl.INT32)
                    pl.write(mapped_starts, [count], pl.cast(begin, pl.INT32))
                    pl.write(mapped_starts, [count + 1], pl.cast(limit, pl.INT32))
                    pl.write(mapped_blocks, [count, 0], native_block)
                    for token in pl.range(begin, limit):
                        if pl.read(token_to_req_indices, [token]) == request:
                            pl.write(mapped_requests, [token], count)
                    count = pl.cast(count + 1, pl.INT32)
    workers = pl.max(pl.min(pl.tensor.dim(state_block_table, 0), pl.system.available_cluster_count()), 1)
    native_count = pl.cast(native_blocks, pl.INT32)
    native_rows = native_blocks * 4
    native_flat = pl.reshape(native_state, [native_rows, STATE_WIDTH])
    cache_blocks = pl.tensor.dim(cache, 0)
    cache_rows = cache_blocks * C2A_STORAGE_ROWS
    cache_flat = pl.reshape(cache, [cache_rows, pl.tensor.dim(cache, 3)])
    completed = pl.system.task_invalid()
    if partition == "token":
        token_workers = pl.max(1, pl.min((active_tokens + 15) // 16, 64))
        with pl.spmd(token_workers, name_hint="c2a_compress") as pooled:
            pooled_state, pooled_latent, pooled_cache = _c2a_compress(
                kv_proj, score_proj, native_flat, position_ids, norm_weight, latent,
                mapped_starts, mapped_requests, mapped_blocks,
                slots, cosine, sine, cache_flat, active_tokens, native_count,
                ring_size=4, phase_begin=0, phase_end=1, partition="token", deepinfer_cache=deepinfer_cache,
            )
        state_workers = pl.max(1, pl.min(native_rows, 64))
        # Pooling reads historical slots before state commit overwrites them.
        with pl.spmd(state_workers, name_hint="c2a_state_commit", deps=[pooled]) as branch_completed:
            commit_worker = pl.tile.get_block_idx()
            for state_row in pl.range(commit_worker, native_rows, state_workers):
                found = pl.cast(0, pl.INT32)
                for reverse_group in pl.range(groups):
                    commit_group = groups - 1 - reverse_group
                    commit_block = pl.read(mapped_blocks, [commit_group, 0])
                    if found == 0 and commit_block == state_row // 4:
                        commit_start = pl.max(0, pl.read(mapped_starts, [commit_group]))
                        commit_end = pl.min(active_tokens, pl.read(mapped_starts, [commit_group + 1]))
                        for commit_offset in pl.range(commit_end - commit_start):
                            commit_token = commit_end - 1 - commit_offset
                            commit_position = pl.read(position_ids, [commit_token])
                            commit_request = pl.read(mapped_requests, [commit_token])
                            valid_request = found == 0 and commit_request == commit_group
                            valid_position = commit_position >= 0 and commit_position % 4 == state_row % 4
                            if valid_request and valid_position:
                                commit_kv = pl.load(kv_proj, [commit_token, 0], [1, HEAD_DIM])
                                commit_score = pl.load(score_proj, [commit_token, 0], [1, HEAD_DIM])
                                if deepinfer_cache:
                                    pl.store(commit_kv, [state_row, HEAD_DIM], pooled_state)
                                    pl.store(commit_score, [state_row, 0], pooled_state)
                                else:
                                    pl.store(commit_kv, [state_row, 0], pooled_state)
                                    pl.store(commit_score, [state_row, HEAD_DIM], pooled_state)
                                found = pl.cast(1, pl.INT32)
        completed = branch_completed
    else:
        with pl.spmd(workers, name_hint="c2a_compress") as branch_completed:
            _c2a_compress(
                kv_proj, score_proj, native_flat, position_ids, norm_weight, latent,
                mapped_starts, mapped_requests, mapped_blocks,
                slots, cosine, sine, cache_flat, active_tokens, native_count,
                ring_size=4, phase_begin=0, phase_end=2, partition="request", deepinfer_cache=deepinfer_cache,
            )
        completed = branch_completed
    return completed
