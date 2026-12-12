# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A5 单卡第二层 C2A decode，从上一段 MoE 的残差更新至下一段 MoE 的 Sinkhorn。"""

import pypto.language as pl

from c2a_full_attention.dynamic_decode import (
    B_DYN, D, HC_DIM, HC_MULT, HEAD_DIM,
    INDEX_DIM, INDEX_H, INDEX_TOPK, LOCAL_H,
    LOCAL_O_GROUPS, LOCAL_O_WIDTH, MIX_HC, MX_GROUP, O_GROUP_IN, O_LORA, Q_LORA,
    Q_START_DYN, ROPE_DIM, TABLE_DYN, T_DYN,
    _project_c2a_output, decode_c2a_full,
)
from config import (
    C2A_STORAGE_ROWS, CMP_BLOCKS_DYN, COMPRESSED_CACHE_GROUP, INDEX_BLOCKS_DYN, INDEX_CACHE_GROUP,
    ORI_BLOCKS_DYN, STATE_BLOCKS_DYN, STATE_CAPACITY, WINDOW_CACHE_GROUP,
)
from c2a_full_attention.hc_tail import ffn_hc, ffn_hc_banded
from c2a_full_attention.hc_fp32 import PRE_NORM_STORE_T_TILE, hc_post, hc_pre_moe, hc_project, hc_sinkhorn
from c2a_full_attention.flash_attention import fused_sparse_attention
from c2a_full_attention.hc_front import collapsed_attention_input
from c2a_full_attention.compressed_rows import c2a_current_hidden_project
from c2a_full_attention.compressor_rows import prepare_compressor_rows, publish_compressor_rows
from c2a_full_attention.index_key import project_publish_key
from decode_indexer import _select_qli_attention
from lightning_indexer import _project_index_query_tiles, prepare_score_metadata
from qkv_proj_rope import prepare_qb_input, q_norm_quant, kv_proj, window_publish
from c2a_full_attention.qb_columns import qb_proj, qb_project_columns
from c2a_full_attention.wv_o import c2a_wv_o


# DeepInfer 的主缓存逐行存放数据和 scale，索引缓存在每页内分成两段。
WINDOW_BYTES = HEAD_DIM + HEAD_DIM // WINDOW_CACHE_GROUP
COMPRESSED_BYTES = HEAD_DIM // 2 + HEAD_DIM // COMPRESSED_CACHE_GROUP
INDEX_BYTES = INDEX_DIM // 2 + INDEX_DIM // INDEX_CACHE_GROUP


# 默认构建也需要一个可解析的 JIT 调用目标；静态分支会消去对该占位函数的调用。
@pl.jit.inline(auto_scope=False)
def _unused_native_tail(query: pl.Tensor, window_indices: pl.Tensor, window_cache: pl.Tensor, topk_indices: pl.Tensor,
    compressed_cache: pl.Tensor, attn_sink: pl.Tensor, rope_cos: pl.Tensor, rope_sin: pl.Tensor,
    wo_a: pl.Tensor, wo_a_scale: pl.Tensor, wo_b: pl.Tensor, wo_b_scale: pl.Tensor,
    x_hc: pl.Tensor, attn_post: pl.Tensor, attn_residual: pl.Tensor, attention_hidden: pl.Tensor,
    capacity: pl.Scalar[pl.INDEX], num_tokens: pl.Scalar[pl.INT32], function: pl.Tensor, partials: pl.Tensor,
):
    return attention_hidden


@pl.jit.inline(auto_scope=False)
def qb_plain_columns(payload: pl.Tensor, packed_weight: pl.Tensor, a_scales: pl.Tensor,
                     b_scales: pl.Tensor, query: pl.Tensor, ready: pl.Scalar[pl.TASK_ID], tile_rows: pl.constexpr):
    """对后 32 个头的非旋转列做完整投影，每个 AIC 负责一块 N256。"""
    scale_width = Q_LORA // 32
    weight: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN, pl.NZ] = packed_weight[:, :]
    packed_a = pl.tensor.view(a_scales, [tile_rows, scale_width], layout=pl.MX_A_ZZ)
    scale_bands = pl.tensor.view(b_scales, [LOCAL_H * HEAD_DIM // 16, 16 * scale_width], layout=pl.ND)
    workers = pl.min(32, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="qb_plain", deps=[ready]):
        worker = pl.tile.get_block_idx()
        for panel in pl.range(worker, 32, workers):
            col = (32 + pl.max(0, panel)) * HEAD_DIM
            b_bytes = pl.tensor.view(scale_bands, [256 // 16, 16 * scale_width], offsets=[col // 16, 0])
            packed_b = pl.tensor.view(b_bytes, [scale_width, 256], layout=pl.MX_B_NN)
            a = pl.load(payload, [0, 0], [tile_rows, Q_LORA], target_memory=pl.Mem.Mat)
            w = pl.load(weight, [0, col], [Q_LORA, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
            sa = pl.load(packed_a, [0, 0], [tile_rows, scale_width], target_memory=pl.Mem.Mat)
            sb = pl.load(packed_b, [0, 0], [scale_width, 256], target_memory=pl.Mem.Mat)
            left = pl.tile.extract(a, 0, 0, [tile_rows, 128], target_memory=pl.Mem.Left)
            right = pl.tile.extract(w, 0, 0, [128, 256], target_memory=pl.Mem.Right)
            left_scale = pl.tile.extract(sa, 0, 0, [tile_rows, 4], target_memory=pl.Mem.LeftScale)
            right_scale = pl.tile.extract(sb, 0, 0, [4, 256], target_memory=pl.Mem.RightScale)
            acc = pl.matmul_mx(left, left_scale, right, right_scale)
            for k in pl.pipeline(128, Q_LORA, 128, stage=2):
                left = pl.tile.extract(a, 0, k, [tile_rows, 128], target_memory=pl.Mem.Left)
                right = pl.tile.extract(w, k, 0, [128, 256], target_memory=pl.Mem.Right)
                left_scale = pl.tile.extract(sa, 0, k // 32, [tile_rows, 4], target_memory=pl.Mem.LeftScale)
                right_scale = pl.tile.extract(sb, k // 32, 0, [4, 256], target_memory=pl.Mem.RightScale)
                acc = pl.matmul_mx_acc(acc, left, left_scale, right, right_scale)
            query = pl.store(acc, [0, col], query)
    return query


def _make_program(finish_attention, prepacked_wvo, select_indices=_select_qli_attention, fast_rows=64):
    # 64 行预打包路径中，8 簇各做两轮索引 Q 投影，主 Q 的早期投影可并行使用其余 24 簇。
    index_q_workers = INDEX_H // 4 if prepacked_wvo and fast_rows == 64 else INDEX_H // 2

    @pl.jit
    def c2a_full_attention_program(
        prev_sublayer: pl.Tensor[[T_DYN, D], pl.BF16],
        prev_residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
        prev_post_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
        prev_residual_mix: pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32],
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
        window_cache: pl.InOut[pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_BYTES], pl.UINT8]],
        compressed_cache: pl.InOut[pl.Tensor[[CMP_BLOCKS_DYN, C2A_STORAGE_ROWS, 1, COMPRESSED_BYTES], pl.UINT8]],
        token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
        compressed_lens: pl.Tensor[[T_DYN], pl.INT32],
        index_cache: pl.InOut[pl.Tensor[[INDEX_BLOCKS_DYN, C2A_STORAGE_ROWS, 1, INDEX_BYTES], pl.UINT8]],
        index_block_table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
        position_ids: pl.Tensor[[T_DYN], pl.INT32],
        compressed_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
        compressed_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
        compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
        compressor_wgate: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
        query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
        state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
        state_cache: pl.InOut[pl.Tensor[[STATE_BLOCKS_DYN, STATE_CAPACITY, 2, HEAD_DIM], pl.FP32]],
        compressor_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
        compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
        index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
        index_norm_weight: pl.Tensor[[INDEX_DIM], pl.BF16],
        index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN],
        index_wq_b_scale: pl.Tensor[[Q_LORA // MX_GROUP, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN],
        index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ],
        topk_indices: pl.InOut[pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32]],
        hc_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
        hc_ffn_scale: pl.Tensor[[3], pl.FP32],
        hc_ffn_base: pl.Tensor[[MIX_HC], pl.FP32],
        ffn_norm_weight: pl.Tensor[[D], pl.BF16],
        attention_hidden: pl.Out[pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32]],
        ffn_input: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
        x_mixed: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
        next_pre_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT], pl.FP32]],
        post_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT], pl.FP32]],
        residual_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    ):
        prev_sublayer.bind_dynamic(0, T_DYN)
        window_cache.bind_dynamic(0, ORI_BLOCKS_DYN)
        compressed_cache.bind_dynamic(0, CMP_BLOCKS_DYN)
        index_cache.bind_dynamic(0, INDEX_BLOCKS_DYN)
        index_block_table.bind_dynamic(0, B_DYN)
        index_block_table.bind_dynamic(1, TABLE_DYN)
        query_start_loc.bind_dynamic(0, Q_START_DYN)
        state_cache.bind_dynamic(0, STATE_BLOCKS_DYN)
        capacity = pl.tensor.dim(prev_sublayer, 0)
        num_tokens = pl.cast(capacity, pl.INT32)
        x_hc = pl.create_tensor([capacity, HC_MULT, D], dtype=pl.FP32)
        attn_pre_mix = pl.create_tensor([capacity, HC_MULT], dtype=pl.FP32)
        if prepacked_wvo or capacity == fast_rows:
            metadata = prepare_score_metadata(token_to_req_indices, compressed_lens, num_tokens)
            compress_plan = prepare_compressor_rows(
                token_to_req_indices, position_ids, compressed_slots, query_start_loc,
                state_block_table, state_cache, num_tokens,
            )
            x_norm = pl.create_tensor([capacity, D], dtype=pl.BF16)
            payload = pl.create_tensor([capacity, D], dtype=pl.FP8E4M3FN)
            planes = pl.create_tensor([capacity // 16 * (D // 64), 32], dtype=pl.FP8E8M0)
            collapsed_attention_input(prev_sublayer, prev_residual, prev_post_mix, prev_residual_mix,
                                      pre_mix, attn_norm_weight, x_norm, payload, planes)
            packed = pl.reshape(planes, [1, capacity * (D // 32)])
            qr = pl.create_tensor([capacity, Q_LORA], dtype=pl.BF16)
            qa, qb, qb_scale = prepare_qb_input(payload, packed, wq_a, wq_a_scale, num_tokens, fast_rows, 64, 128, 32, fast_rows)
            q_norm_quant(qa, q_norm_weight, qr, qb, qb_scale, num_tokens)
            index_q = pl.create_tensor([capacity, INDEX_H * INDEX_DIM // 2], dtype=pl.UINT8)
            index_sf = pl.create_tensor([capacity, INDEX_H * (INDEX_DIM // INDEX_CACHE_GROUP)], dtype=pl.FP8E8M0)
            index_ready = pl.system.task_invalid()
            _project_index_query_tiles(
                qb, index_wq_b, qb_scale, index_wq_b_scale, rope_cos, rope_sin, index_q, index_sf,
                num_tokens, index_ready, fast_rows, index_q_workers, qb, False,
            )
            kv = pl.create_tensor([capacity, HEAD_DIM], dtype=pl.FP32)
            gate = pl.create_tensor([capacity, HEAD_DIM], dtype=pl.FP32)
            weights = pl.create_tensor([capacity, INDEX_H], dtype=pl.BF16)
            c2a_current_hidden_project(x_norm, compressor_wkv, compressor_wgate, index_weights_proj,
                                       kv, gate, weights, num_tokens, fast_rows)
            latent = pl.create_tensor([capacity, HEAD_DIM], dtype=pl.BF16)
            publish_compressor_rows(
                kv, gate, state_cache, compressor_norm_weight, latent, compressed_rope_cos,
                compressed_rope_sin, compressed_cache, compress_plan,
            )
            project_publish_key(
                latent, index_wk, index_norm_weight, compressed_rope_cos, compressed_rope_sin,
                compressed_slots, index_cache, num_tokens, fast_rows,
            )
            query = pl.create_tensor([capacity, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
            kv_projection = pl.create_tensor([capacity, HEAD_DIM], dtype=pl.BF16)
            if prepacked_wvo:
                qb_project_columns(qb, wq_b, qb_scale, wq_b_scale, query, rope_cos, rope_sin, num_tokens,
                                   LOCAL_H * HEAD_DIM, 0, fast_rows, 256, 128, 24, True, "qb_early")
                scored = select_indices(index_q, index_sf, weights, index_cache, index_cache, index_block_table,
                                        token_to_req_indices, compressed_lens, metadata, topk_indices, num_tokens, False)
                # 打分退出后，Top512 用 AIV；AIC 同时补齐主 Q，供后面的 FlashMLA 使用。
                qb_plain_columns(qb, wq_b, qb_scale, wq_b_scale, query, scored, fast_rows)
            else:
                select_indices(index_q, index_sf, weights, index_cache, index_cache, index_block_table,
                               token_to_req_indices, compressed_lens, metadata, topk_indices, num_tokens, False)
                qb_proj(qb, wq_b, qb_scale, wq_b_scale, query, rope_cos, rope_sin, num_tokens,
                        LOCAL_H * HEAD_DIM, 0, fast_rows, 256, 128, 24)
            kv_proj(payload, packed, wkv, wkv_scale, kv_projection, num_tokens, fast_rows, 64, 256, 32, True)
            window_publish(kv_projection, kv_norm_weight, rope_cos, rope_sin, window_slots, window_cache,
                                  num_tokens)
            hc_post(prev_sublayer, prev_residual, prev_post_mix, prev_residual_mix, x_hc, deps=None, dep_count=0)
            inv_attn, partial_attn = hc_project(x_hc, hc_attn_fn, rms_worker_limit=64)
            attn_post = pl.create_tensor([capacity, HC_MULT], dtype=pl.FP32)
            attn_residual = pl.create_tensor([capacity, HC_MULT, HC_MULT], dtype=pl.FP32)
            hc_sinkhorn(inv_attn, partial_attn, hc_attn_scale, hc_attn_base, attn_pre_mix, attn_post, attn_residual)
            if prepacked_wvo:
                ffn_partials = pl.create_tensor([32 * capacity, 32], dtype=pl.FP32)
                finish_attention(query, window_indices, window_cache, topk_indices, compressed_cache, attn_sink,
                                 rope_cos, rope_sin, wo_a, wo_a_scale, wo_b, wo_b_scale,
                                 x_hc, attn_post, attn_residual, attention_hidden, capacity, num_tokens, hc_ffn_fn, ffn_partials)
                ffn_hc_banded(attention_hidden, attn_pre_mix, ffn_norm_weight, ffn_partials, ffn_input, x_mixed,
                       hc_ffn_scale, hc_ffn_base, next_pre_mix, post_mix, residual_mix)
            else:
                attn_payload = pl.create_tensor([capacity, LOCAL_H * HEAD_DIM], dtype=pl.FP8E4M3FN)
                attn_scales = pl.create_tensor([capacity, LOCAL_H * (HEAD_DIM // 32)], dtype=pl.FP8E8M0)
                fused_sparse_attention(query, window_cache, window_indices, compressed_cache, topk_indices, attn_sink,
                                       rope_cos, rope_sin, attn_payload, attn_scales, capacity)
                if fast_rows == 96 and pl.system.available_cluster_count() == 32:
                    c2a_wv_o(attn_payload, attn_scales, wo_a, wo_a_scale, wo_b, wo_b_scale,
                             x_hc, attn_post, attn_residual, attention_hidden, num_tokens)
                else:
                    _project_c2a_output(attn_payload, attn_scales, wo_a, wo_a_scale, wo_b, wo_b_scale, x_hc, attn_post,
                                        attn_residual, attention_hidden, capacity, num_tokens, capacity, fast_rows)
        else:
            hc_post(prev_sublayer, prev_residual, prev_post_mix, prev_residual_mix, x_hc, deps=None, dep_count=0)
            decode_c2a_full(
                x_hc, pre_mix,
                hc_attn_fn, hc_attn_scale, hc_attn_base,
                attn_norm_weight,
                wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
                wkv, wkv_scale, kv_norm_weight,
                attn_sink,
                wo_a, wo_a_scale, wo_b, wo_b_scale,
                rope_cos, rope_sin,
                window_slots, window_indices,
                window_cache,
                compressed_cache,
                token_to_req_indices, compressed_lens,
                index_cache, index_cache, index_block_table,
                position_ids,
                compressed_rope_cos, compressed_rope_sin,
                compressor_wkv, compressor_wgate,
                query_start_loc, state_block_table, state_cache,
                compressor_norm_weight,
                compressed_slots,
                index_wk, index_norm_weight, index_wq_b, index_wq_b_scale, index_weights_proj,
                topk_indices,
                attention_hidden, attn_pre_mix,
                num_tokens, deepinfer_cache=True,
            )
        if prepacked_wvo or capacity == fast_rows:
            if not prepacked_wvo:
                ffn_hc(attention_hidden, attn_pre_mix, ffn_norm_weight, hc_ffn_fn, ffn_input, x_mixed,
                       hc_ffn_scale, hc_ffn_base, next_pre_mix, post_mix, residual_mix)
        else:
            inv_rms, partials = hc_pre_moe(
                attention_hidden, attn_pre_mix, ffn_norm_weight, ffn_input, x_mixed, num_tokens, hc_ffn_fn, PRE_NORM_STORE_T_TILE,
            )
            hc_sinkhorn(inv_rms, partials, hc_ffn_scale, hc_ffn_base, next_pre_mix, post_mix, residual_mix)
        return attention_hidden, ffn_input, x_mixed, next_pre_mix, post_mix, residual_mix
    return c2a_full_attention_program


c2a_full_attention_program = _make_program(_unused_native_tail, False)


def compile_program(output_dir, *, wv_o_layout="pypto", dspark=3):
    """编译 A5 程序。普通权重支持动态行数，预打包权重按 B16 和 Dspark 固定容量。"""
    import ctypes
    import inspect
    import json
    from pathlib import Path

    from pypto.pypto_core import passes
    from pypto.runtime import ExecutionMode, RunConfig
    from pypto.backend import BackendType

    directory = Path(output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if wv_o_layout not in ("pypto", "deepinfer_packed"):
        raise ValueError(f"未知的 WV/O 权重布局 {wv_o_layout}")
    prepacked = wv_o_layout == "deepinfer_packed"
    if dspark not in (3, 5):
        raise ValueError("Dspark 需为 3 或 5")
    fast_rows = 16 * (dspark + 1)
    program = c2a_full_attention_program
    if prepacked:
        from c2a_full_attention.wv_hc import native_attention_tail, select_batched_index

        program = _make_program(native_attention_tail, True, select_batched_index, fast_rows)
    elif dspark == 5:
        program = _make_program(_unused_native_tail, False, fast_rows=fast_rows)
    config = RunConfig(backend_type=BackendType.Ascend950, execution_mode=ExecutionMode.ONBOARD, save_kernels_dir=str(directory))
    runtime = passes.runtime_kind_from_name("host_build_graph_experimental")
    with passes.PassContext([], runtime=runtime):
        compiled = program.compile(config=config)
    kernel = compiled.chip_callable
    if compiled.runtime_name != "host_build_graph":
        raise RuntimeError(f"需要 A5 host_build_graph，当前产物为 {compiled.runtime_name}")
    directory = compiled.output_dir
    (directory / "c2a_callable.bin").write_bytes(ctypes.string_at(kernel.buffer_ptr(), kernel.buffer_size()))
    dtypes = {
        pl.BF16: "bfloat16", pl.FP32: "float32", pl.INT32: "int32", pl.INT64: "int64",
        pl.UINT8: "uint8", pl.FP8E4M3FN: "float8_e4m3fn", pl.FP8E8M0: "float8_e8m0fnu",
    }
    metadata = json.loads((directory / "compiled_meta.json").read_text())
    annotations = inspect.signature(program._func).parameters
    parameters = []
    for original, lowered in zip(metadata["params"], metadata["lowered_params"], strict=True):
        name = original["name"]
        if name != lowered["name"] or name not in annotations:
            raise ValueError(f"无法匹配降级后的参数 {name}")
        parameter = annotations[name]
        tensor = parameter.annotation
        shape = [value if isinstance(value, int) else value.name for value in tensor.shape]
        item = {"name": name, "dtype": dtypes[tensor.dtype], "shape": shape, "direction": original["direction"]}
        if original["shape"] != lowered["shape"]:
            if -1 in lowered["shape"]:
                raise ValueError(f"参数 {name} 的物理布局需要动态计算")
            item["storage_shape"] = lowered["shape"]
        parameters.append(item)
    abi = {"parameters": parameters}
    if prepacked:
        from c2a_full_attention.c2a_wvo_weights import NATIVE_WVO_PARAMETERS
        abi.update(wv_o_layout="deepinfer_packed", fixed_dimensions={"T_DYN": fast_rows}, required_clusters=32)
        for item in parameters:
            if item["name"] in NATIVE_WVO_PARAMETERS:
                shape, dtype = NATIVE_WVO_PARAMETERS[item["name"]]
                item["call_shape"], item["call_dtype"] = item["shape"], item["dtype"]
                item["shape"], item["dtype"] = list(shape), dtype
    (directory / "c2a_abi.json").write_text(json.dumps(abi, indent=2) + "\n")
    return directory


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--wv-o-layout", choices=("pypto", "deepinfer_packed"), default="pypto")
    parser.add_argument("--dspark", type=int, choices=(3, 5), default=3)
    args = parser.parse_args()
    print(compile_program(args.output_dir, wv_o_layout=args.wv_o_layout, dspark=args.dspark))
