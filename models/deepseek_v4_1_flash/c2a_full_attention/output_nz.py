# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""使用 NZ 格式的 WV 和 O 权重，保留与 HC post 融合的 FP32 残差输出。"""

from __future__ import annotations

from quant import MX_GROUP
import pypto.language as pl
from config import FLASH as M

LOCAL_H = M.num_attention_heads
LOCAL_O_GROUPS = M.o_groups
LOCAL_O_WIDTH = M.o_groups * M.o_lora_rank
D = M.hidden_size
HEAD_DIM = M.head_dim
O_LORA = M.o_lora_rank
O_GROUP_IN = M.num_attention_heads * M.head_dim // M.o_groups
HC_MULT = M.hc_mult
O_B_SCALE_COLS = LOCAL_O_WIDTH // MX_GROUP
O_A_N_TILE = 256
O_A_K_TILE = 128
O_B_K_TILE = 128
O_PROJ_MAX_WORKERS = 32
DECODE_O_M_TILE = 80
O_A_RECEIVER_READY = 14
O_B_RECEIVER_READY = 14
O_B_N_TILE = 160
POST_STRIDE = 8


@pl.jit.inline(auto_scope=False)
def _requantize_o_a_panel(
    tile_rows: pl.constexpr,
    rounded: pl.Tile[[tile_rows, 128], pl.BF16, pl.Mem.Vec],  # noqa: F821
    valid_rows: pl.Scalar[pl.INDEX],
    auto_vf_sync: pl.constexpr,
):
    """Requantize a BF16 panel and pack four E8M0 codes per row for O-B."""
    flat = pl.reshape(rounded, [tile_rows * 128])
    quant_bytes = pl.create_tile([tile_rows * 128], dtype=pl.INT8, target_memory=pl.Mem.Vec)
    scale_pairs = pl.create_tile([tile_rows * 128 // 64], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    scale_bytes = pl.reinterpret_view(scale_pairs, pl.UINT8, shape=[tile_rows * 128 // 32])
    quant_words = pl.reinterpret_view(quant_bytes, pl.UINT32, shape=[tile_rows * 128 // 4])
    row_codes = pl.create_tile([tile_rows * 4], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=auto_vf_sync):
        q_zero_row = pl.reg.broadcast(0, lanes=4, dtype=pl.UINT16)
        # Process two rows as eight independent 32-value MX groups.
        for q_pair in pl.hardware_loop((valid_rows + 1) // 2):
            q_values = pl.reg.load(flat, offset=q_pair * 256, lanes=256)
            q_bits = pl.reg.interpret_cast(q_values, dtype=pl.UINT16)
            q_wide_mask = pl.reg.full_mask(lanes=256)
            q_exp_mask_wide = pl.reg.broadcast(32640, lanes=256, dtype=pl.UINT16)
            q_exponents = pl.reg.bitwise_and(q_bits, q_exp_mask_wide)
            q_groups = pl.reg.reduce_max(q_exponents, q_wide_mask, group_size=32)
            q_group_mask = pl.reg.full_mask(lanes=8)
            q_group_maximum = pl.reg.maximums(q_groups, 1024, q_group_mask)
            q_group_floor = pl.reg.broadcast(1024, lanes=8, dtype=pl.UINT16)
            q_group_shared = pl.reg.sub(q_group_maximum, q_group_floor)
            q_group_bias = pl.reg.broadcast(32512, lanes=8, dtype=pl.UINT16)
            q_group_inverse = pl.reg.sub(q_group_bias, q_group_shared)
            q_group_nonzero = pl.reg.minimums(q_group_shared, 128, q_group_mask)
            q_group_nonzero = pl.reg.shift_rights(q_group_nonzero, 7, q_group_mask)
            q_group_zero = pl.reg.broadcast(0, lanes=8, dtype=pl.UINT16)
            q_group_keep = pl.reg.sub(q_group_zero, q_group_nonzero)
            q_group_inverse = pl.reg.bitwise_and(q_group_inverse, q_group_keep)
            q_wide_inverse = pl.reg.group_broadcast(q_group_inverse, lanes=256)
            q_wide_reciprocal = pl.reg.interpret_cast(q_wide_inverse, dtype=pl.BF16)
            q_wide_scaled = pl.reg.mul(q_values, q_wide_reciprocal)
            q_wide_float = pl.reg.convert(q_wide_scaled, dtype=pl.FP32)
            # Explicitly clamp to [-448, 448] until A5 CTRL[60] honors saturate=True
            # (hw-native-sys/pypto#3603).
            q_wide_float_mask = pl.reg.full_mask(lanes=256)
            q_wide_clipped = pl.reg.maximums(q_wide_float, -448.0, q_wide_float_mask)
            q_wide_clipped = pl.reg.minimums(q_wide_clipped, 448.0, q_wide_float_mask)
            q_wide_fp8 = pl.reg.convert(q_wide_clipped, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
            q_wide_words = pl.reg.interpret_cast(q_wide_fp8, dtype=pl.UINT32)
            _q_quant_written = pl.reg.store(quant_words, offset=q_pair * 64, value=q_wide_words)
            q_codes = pl.reg.shift_rights(q_group_shared, 7, q_group_mask)
            _row_written = pl.reg.store(row_codes, offset=q_pair * 8, value=q_codes)
        empty = pl.reg.broadcast(0, lanes=128, dtype=pl.INT8)
        if not auto_vf_sync:
            pl.reg.mem_bar("VST_VST")
        # Clear padded rows, including the upper half of an odd final pair.
        for inactive in pl.hardware_loop(tile_rows - valid_rows):
            pad_row = valid_rows + inactive
            _padding_written = pl.reg.store(quant_bytes, offset=pad_row * 128, value=empty)
            _scales_padded = pl.reg.store(row_codes, offset=pad_row * 4, value=q_zero_row)
        if not auto_vf_sync:
            pl.reg.mem_bar("VST_VLD")
        # Pack the four row codes into the two 16-row scale planes.
        q_lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT16)
        q_mask = pl.reg.full_mask(lanes=64)
        q_row_mask = pl.reg.broadcast(15, lanes=64, dtype=pl.UINT16)
        q_row_id = pl.reg.bitwise_and(q_lane, q_row_mask)
        q_row_offset = pl.reg.shift_lefts(q_row_id, 2, q_mask)
        q_plane_mask = pl.reg.broadcast(16, lanes=64, dtype=pl.UINT16)
        q_plane = pl.reg.bitwise_and(q_lane, q_plane_mask)
        q_plane = pl.reg.shift_rights(q_plane, 3, q_mask)
        q_lo_idx = pl.reg.bitwise_or(q_row_offset, q_plane)
        q_hi_idx = pl.reg.adds(q_lo_idx, 1, q_mask)
        q_valid = pl.reg.active_mask(32, lanes=64)
        for q_block in pl.hardware_loop(tile_rows // 16):
            q_src = pl.reg.load(row_codes, offset=q_block * 64, lanes=64)
            q_lo = pl.reg.gather_lanes(q_src, q_lo_idx)
            q_hi = pl.reg.gather_lanes(q_src, q_hi_idx)
            q_hi = pl.reg.shift_lefts(q_hi, 8, q_mask)
            q_packed = pl.reg.bitwise_or(q_lo, q_hi)
            _scales_stored = pl.reg.store(scale_pairs, offset=q_block * 32, value=q_packed, mask=q_valid)
    quantized = pl.reshape(quant_bytes, [tile_rows, 128])
    quantized = pl.reinterpret_view(quantized, pl.FP8E4M3FN)
    scale = pl.reshape(scale_bytes, [tile_rows // 16, 128 // 2])
    scale = pl.reinterpret_view(scale, pl.FP8E8M0)
    return quantized, scale


@pl.jit.inline(auto_scope=False)
def _o_proj_a_mixed(
    payload: pl.Tensor,
    weight: pl.Tensor,
    activation_scale: pl.Tensor,
    weight_scale: pl.Tensor,
    output: pl.Tensor,
    output_scale: pl.Tensor,
    output_width: pl.Scalar[pl.INDEX],
    active_rows: pl.Scalar[pl.INT32],
    padded_rows: pl.Scalar[pl.INDEX],
    row_tile: pl.constexpr,
    n_tile: pl.constexpr,
    k_tile: pl.constexpr,
    max_workers: pl.constexpr,
    row_major_input: pl.constexpr = False,
):
    scales = pl.reshape(output_scale, [pl.tensor.dim(output, 0) // 16, output_width // 2])
    # Each packed scale band holds 16 rows or columns and 128 E8M0 codes per row or column.
    if row_major_input:
        raw_a = pl.tensor.view(activation_scale, [padded_rows, LOCAL_H * (HEAD_DIM // 32)], layout=pl.MX_A_ND)
    else:
        raw_a = pl.reshape(activation_scale, [output_width // O_LORA * padded_rows // 16, 2048])
    raw_b = pl.reshape(weight_scale, [output_width // 16, 2048])
    w: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.FP8E4M3FN, pl.NZ] = weight[:, :, :]
    panels = output_width // n_tile
    workers = pl.max(1, pl.min(panels, pl.min(max_workers, pl.system.available_cluster_count())))
    for worker in pl.spmd(workers, name_hint="proj_o_a_quant", optimizations=[pl.cross_core_slot(slot_num=1)]):
        for panel in pl.range(worker, panels, pl.tile.get_block_num()):
            # Each Vector lane grants its initial UB slot when it owns the worker.
            if padded_rows >= row_tile:
                pl.system.set_intra_block(O_A_RECEIVER_READY, pipe=pl.PipeType.V, core_type=pl.KernelType.AIV)
            for cube_mt in pl.range(padded_rows // row_tile):
                cube_row = cube_mt * row_tile
                cube_group = panel // (O_LORA // n_tile)
                cube_nb = panel % (O_LORA // n_tile)
                cube_col = cube_nb * n_tile
                input_row = cube_group * padded_rows + cube_row
                acc = pl.create_tile([row_tile, n_tile], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                # Preload the first K256 panel.
                if row_major_input:
                    a = pl.load(payload, [cube_row, cube_group * O_GROUP_IN], [row_tile, (2 * k_tile)], target_memory=pl.Mem.Mat)
                    # Keep the physical stride in MX_A_ND partition lowering.
                    scale_rows = pl.min(row_tile, padded_rows - cube_row)
                else:
                    a = pl.load(payload, [input_row, 0], [row_tile, (2 * k_tile)], target_memory=pl.Mem.Mat)
                weight_panel = pl.load(w, [cube_group, 0, cube_col], [1, (2 * k_tile), n_tile], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                b = pl.reshape(weight_panel, [(2 * k_tile), n_tile])
                a_band = input_row // 16
                b_band = (cube_group * O_LORA + cube_col) // 16
                # Gather each K128 scale fragment into its flat L1 slot and mark its valid extent.
                if row_major_input:
                    a_buf_lo: pl.Tile[[row_tile, (k_tile // 32)], pl.FP8E8M0, pl.MemRef("oa_sa", slots=4)[0], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(raw_a, [cube_row, cube_group * 64], [row_tile, (k_tile // 32)], valid_shape=[scale_rows, (k_tile // 32)], target_memory=pl.Mem.Mat)
                    a_lo = a_buf_lo
                else:
                    a_buf_lo: pl.Tile[[row_tile // 16, (16 * k_tile // 32)], pl.FP8E8M0, pl.MemRef("oa_sa", slots=4)[0], pl.Mem.Mat] = pl.tile.create([row_tile // 16, (16 * k_tile // 32)], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                    a_dst_lo = pl.tile.reshape(a_buf_lo, [row_tile // 16, (16 * k_tile // 32)])
                    a_dst_lo = pl.tile.gather_row(a_dst_lo, raw_a, [0, 0], [a_band, 0], [row_tile // 16, (16 * k_tile // 32)])
                    pl.tile.set_validshape(a_dst_lo, row_tile // 16, (16 * k_tile // 32))
                b_buf_lo: pl.Tile[[n_tile // 16, (16 * k_tile // 32)], pl.FP8E8M0, pl.MemRef("oa_sb", slots=4)[0], pl.Mem.Mat] = pl.tile.create([n_tile // 16, (16 * k_tile // 32)], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                b_dst_lo = pl.tile.reshape(b_buf_lo, [n_tile // 16, (16 * k_tile // 32)])
                b_dst_lo = pl.tile.gather_row(b_dst_lo, raw_b, [0, 0], [b_band, 0], [n_tile // 16, (16 * k_tile // 32)])
                pl.tile.set_validshape(b_dst_lo, n_tile // 16, (16 * k_tile // 32))
                if row_major_input:
                    a_buf_hi: pl.Tile[[row_tile, (k_tile // 32)], pl.FP8E8M0, pl.MemRef("oa_sa", slots=4)[1], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(raw_a, [cube_row, cube_group * 64 + (k_tile // 32)], [row_tile, (k_tile // 32)], valid_shape=[scale_rows, (k_tile // 32)], target_memory=pl.Mem.Mat)
                    a_hi = a_buf_hi
                else:
                    a_buf_hi: pl.Tile[[row_tile // 16, (16 * k_tile // 32)], pl.FP8E8M0, pl.MemRef("oa_sa", slots=4)[1], pl.Mem.Mat] = pl.tile.create([row_tile // 16, (16 * k_tile // 32)], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                    a_dst_hi = pl.tile.reshape(a_buf_hi, [row_tile // 16, (16 * k_tile // 32)])
                    a_dst_hi = pl.tile.gather_row(a_dst_hi, raw_a, [0, 0], [a_band, (16 * k_tile // 32)], [row_tile // 16, (16 * k_tile // 32)])
                    pl.tile.set_validshape(a_dst_hi, row_tile // 16, (16 * k_tile // 32))
                b_buf_hi: pl.Tile[[n_tile // 16, (16 * k_tile // 32)], pl.FP8E8M0, pl.MemRef("oa_sb", slots=4)[1], pl.Mem.Mat] = pl.tile.create([n_tile // 16, (16 * k_tile // 32)], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                b_dst_hi = pl.tile.reshape(b_buf_hi, [n_tile // 16, (16 * k_tile // 32)])
                b_dst_hi = pl.tile.gather_row(b_dst_hi, raw_b, [0, 0], [b_band, (16 * k_tile // 32)], [n_tile // 16, (16 * k_tile // 32)])
                pl.tile.set_validshape(b_dst_hi, n_tile // 16, (16 * k_tile // 32))
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                for step in pl.unroll(O_GROUP_IN // (2 * k_tile)):
                    panel_slot = step % 2
                    next_slot = (step + 1) % 2
                    a_next = a
                    b_next = b
                    if row_major_input:
                        a_lo_next = a_lo
                        a_hi_next = a_hi
                    # Refill the alternate L1 slot after its last MTE1 read.
                    if step + 1 < O_GROUP_IN // (2 * k_tile):
                        if step >= 1:
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, next_slot, core_type=pl.KernelType.AIC)
                        next_k = (step + 1) * (2 * k_tile)
                        scale_byte = (step + 1) * k_tile
                        if row_major_input:
                            a_next = pl.load(payload, [cube_row, cube_group * O_GROUP_IN + next_k], [row_tile, (2 * k_tile)], target_memory=pl.Mem.Mat)
                        else:
                            a_next = pl.load(payload, [input_row, next_k], [row_tile, (2 * k_tile)], target_memory=pl.Mem.Mat)
                        weight_panel_next = pl.load(w, [cube_group, next_k, cube_col], [1, (2 * k_tile), n_tile], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                        b_next = pl.reshape(weight_panel_next, [(2 * k_tile), n_tile])
                        if row_major_input:
                            a_buf_lo_next: pl.Tile[[row_tile, (k_tile // 32)], pl.FP8E8M0, pl.MemRef("oa_sa", slots=4)[2 * next_slot], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(raw_a, [cube_row, cube_group * 64 + (step + 1) // 2 * 8 + (step + 1) % 2 * (LOCAL_H * 8)], [row_tile, (k_tile // 32)], valid_shape=[scale_rows, (k_tile // 32)], target_memory=pl.Mem.Mat)
                            a_lo_next = a_buf_lo_next
                        else:
                            a_buf_lo_next: pl.Tile[[row_tile // 16, (16 * k_tile // 32)], pl.FP8E8M0, pl.MemRef("oa_sa", slots=4)[2 * next_slot], pl.Mem.Mat] = pl.tile.create([row_tile // 16, (16 * k_tile // 32)], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                            a_dst_lo_next = pl.tile.reshape(a_buf_lo_next, [row_tile // 16, (16 * k_tile // 32)])
                            a_dst_lo_next = pl.tile.gather_row(a_dst_lo_next, raw_a, [0, 0], [a_band, scale_byte], [row_tile // 16, (16 * k_tile // 32)])
                            pl.tile.set_validshape(a_dst_lo_next, row_tile // 16, (16 * k_tile // 32))
                        b_buf_lo_next: pl.Tile[[n_tile // 16, (16 * k_tile // 32)], pl.FP8E8M0, pl.MemRef("oa_sb", slots=4)[2 * next_slot], pl.Mem.Mat] = pl.tile.create([n_tile // 16, (16 * k_tile // 32)], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                        b_dst_lo_next = pl.tile.reshape(b_buf_lo_next, [n_tile // 16, (16 * k_tile // 32)])
                        b_dst_lo_next = pl.tile.gather_row(b_dst_lo_next, raw_b, [0, 0], [b_band, scale_byte], [n_tile // 16, (16 * k_tile // 32)])
                        pl.tile.set_validshape(b_dst_lo_next, n_tile // 16, (16 * k_tile // 32))
                        if row_major_input:
                            a_buf_hi_next: pl.Tile[[row_tile, (k_tile // 32)], pl.FP8E8M0, pl.MemRef("oa_sa", slots=4)[2 * next_slot + 1], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(raw_a, [cube_row, cube_group * 64 + (step + 1) // 2 * 8 + (step + 1) % 2 * (LOCAL_H * 8) + (k_tile // 32)], [row_tile, (k_tile // 32)], valid_shape=[scale_rows, (k_tile // 32)], target_memory=pl.Mem.Mat)
                            a_hi_next = a_buf_hi_next
                        else:
                            a_buf_hi_next: pl.Tile[[row_tile // 16, (16 * k_tile // 32)], pl.FP8E8M0, pl.MemRef("oa_sa", slots=4)[2 * next_slot + 1], pl.Mem.Mat] = pl.tile.create([row_tile // 16, (16 * k_tile // 32)], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                            a_dst_hi_next = pl.tile.reshape(a_buf_hi_next, [row_tile // 16, (16 * k_tile // 32)])
                            a_dst_hi_next = pl.tile.gather_row(a_dst_hi_next, raw_a, [0, 0], [a_band, scale_byte + (16 * k_tile // 32)], [row_tile // 16, (16 * k_tile // 32)])
                            pl.tile.set_validshape(a_dst_hi_next, row_tile // 16, (16 * k_tile // 32))
                        b_buf_hi_next: pl.Tile[[n_tile // 16, (16 * k_tile // 32)], pl.FP8E8M0, pl.MemRef("oa_sb", slots=4)[2 * next_slot + 1], pl.Mem.Mat] = pl.tile.create([n_tile // 16, (16 * k_tile // 32)], pl.FP8E8M0, target_memory=pl.Mem.Mat, flat_layout=True)
                        b_dst_hi_next = pl.tile.reshape(b_buf_hi_next, [n_tile // 16, (16 * k_tile // 32)])
                        b_dst_hi_next = pl.tile.gather_row(b_dst_hi_next, raw_b, [0, 0], [b_band, scale_byte + (16 * k_tile // 32)], [n_tile // 16, (16 * k_tile // 32)])
                        pl.tile.set_validshape(b_dst_hi_next, n_tile // 16, (16 * k_tile // 32))
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, next_slot, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, panel_slot, core_type=pl.KernelType.AIC)
                    # Stage both K128 operand sets before their two matrix operations.
                    if step > 0:
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                    left_lo: pl.Tile[[row_tile, k_tile], pl.FP8E4M3FN, pl.MemRef("oa_left", slots=2)[0], pl.Mem.Left] = pl.tile.extract(a, 0, 0, [row_tile, k_tile], target_memory=pl.Mem.Left)
                    right_lo: pl.Tile[[k_tile, n_tile], pl.FP8E4M3FN, pl.MemRef("oa_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(b, 0, 0, [k_tile, n_tile], target_memory=pl.Mem.Right)
                    # Read each L1 slot through its fixed A or B MX layout.
                    if row_major_input:
                        left_scale_lo = pl.tile.move(a_lo, target_memory=pl.Mem.LeftScale)
                    if panel_slot == 0:
                        a_scale_lo: pl.Tile[[row_tile, (k_tile // 32)], pl.FP8E8M0, pl.MemRef("oa_sa", slots=4)[0], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([row_tile, (k_tile // 32)], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                        if not row_major_input:
                            left_scale_lo = pl.tile.move(a_scale_lo, target_memory=pl.Mem.LeftScale)
                        b_scale_lo: pl.Tile[[(k_tile // 32), n_tile], pl.FP8E8M0, pl.MemRef("oa_sb", slots=4)[0], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([(k_tile // 32), n_tile], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                        right_scale_lo = pl.tile.move(b_scale_lo, target_memory=pl.Mem.RightScale)
                    else:
                        a_scale_lo: pl.Tile[[row_tile, (k_tile // 32)], pl.FP8E8M0, pl.MemRef("oa_sa", slots=4)[2], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([row_tile, (k_tile // 32)], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                        if not row_major_input:
                            left_scale_lo = pl.tile.move(a_scale_lo, target_memory=pl.Mem.LeftScale)
                        b_scale_lo: pl.Tile[[(k_tile // 32), n_tile], pl.FP8E8M0, pl.MemRef("oa_sb", slots=4)[2], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([(k_tile // 32), n_tile], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                        right_scale_lo = pl.tile.move(b_scale_lo, target_memory=pl.Mem.RightScale)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                    if step > 0:
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    left_hi: pl.Tile[[row_tile, k_tile], pl.FP8E4M3FN, pl.MemRef("oa_left", slots=2)[1], pl.Mem.Left] = pl.tile.extract(a, 0, k_tile, [row_tile, k_tile], target_memory=pl.Mem.Left)
                    right_hi: pl.Tile[[k_tile, n_tile], pl.FP8E4M3FN, pl.MemRef("oa_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(b, k_tile, 0, [k_tile, n_tile], target_memory=pl.Mem.Right)
                    if row_major_input:
                        left_scale_hi = pl.tile.move(a_hi, target_memory=pl.Mem.LeftScale)
                    if panel_slot == 0:
                        a_scale_hi: pl.Tile[[row_tile, (k_tile // 32)], pl.FP8E8M0, pl.MemRef("oa_sa", slots=4)[1], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([row_tile, (k_tile // 32)], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                        if not row_major_input:
                            left_scale_hi = pl.tile.move(a_scale_hi, target_memory=pl.Mem.LeftScale)
                        b_scale_hi: pl.Tile[[(k_tile // 32), n_tile], pl.FP8E8M0, pl.MemRef("oa_sb", slots=4)[1], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([(k_tile // 32), n_tile], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                        right_scale_hi = pl.tile.move(b_scale_hi, target_memory=pl.Mem.RightScale)
                    else:
                        a_scale_hi: pl.Tile[[row_tile, (k_tile // 32)], pl.FP8E8M0, pl.MemRef("oa_sa", slots=4)[3], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([row_tile, (k_tile // 32)], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                        if not row_major_input:
                            left_scale_hi = pl.tile.move(a_scale_hi, target_memory=pl.Mem.LeftScale)
                        b_scale_hi: pl.Tile[[(k_tile // 32), n_tile], pl.FP8E8M0, pl.MemRef("oa_sb", slots=4)[3], pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([(k_tile // 32), n_tile], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                        right_scale_hi = pl.tile.move(b_scale_hi, target_memory=pl.Mem.RightScale)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                    if step + 2 < O_GROUP_IN // (2 * k_tile):
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, panel_slot, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                    if step == 0:
                        acc = pl.matmul_mx(left_lo, left_scale_lo, right_lo, right_scale_lo)
                    else:
                        acc = pl.matmul_mx_acc(acc, left_lo, left_scale_lo, right_lo, right_scale_lo)
                    if step + 1 < O_GROUP_IN // (2 * k_tile):
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                    acc = pl.matmul_mx_acc(acc, left_hi, left_scale_hi, right_hi, right_scale_hi)
                    if step + 1 < O_GROUP_IN // (2 * k_tile):
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    a = a_next
                    b = b_next
                    if row_major_input:
                        a_lo = a_lo_next
                        a_hi = a_hi_next
                # Publish the completed accumulator to the two quantization lanes.
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                if cube_mt == 0:
                    pl.system.wait_intra_block(O_A_RECEIVER_READY, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)
                    pl.system.wait_intra_block(O_A_RECEIVER_READY + 16, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)
                for lane in pl.split_aiv(2, mode=pl.SplitMode.LEFT_RIGHT):
                    row = cube_row
                    group = cube_group
                    nb = cube_nb
                    col = cube_col + lane * (n_tile // 2)
                    received = pl.aiv_shard(acc)
                    rounded = pl.tile.cast(received, pl.BF16, mode="rint")
                    valid_rows = pl.max(0, pl.min(row_tile, active_rows - row))
                    # The rounded tile owns its storage while Cube computes the next row block.
                    if cube_mt + 1 < padded_rows // row_tile:
                        pl.system.set_intra_block(4, pipe=pl.PipeType.V, core_type=pl.KernelType.AIV)
                        pl.system.wait_intra_block(5, pipe=pl.PipeType.V, core_type=pl.KernelType.AIV)
                    quantized, packed = _requantize_o_a_panel(row_tile, rounded, valid_rows, auto_vf_sync=True)
                    output = pl.store(quantized, [row, group * 1024 + col], output)
                    scales = pl.store(packed, [row // 16, group * 512 + nb * (n_tile // 2) + lane * (n_tile // 4)], scales)
                    # Drain the last pair of vector stores.
                    if padded_rows > row_tile and cube_mt + 1 == padded_rows // row_tile:
                        pl.system.set_intra_block(4, pipe=pl.PipeType.MTE3, core_type=pl.KernelType.AIV)
                        pl.system.wait_intra_block(5, pipe=pl.PipeType.V, core_type=pl.KernelType.AIV)
                if padded_rows > row_tile:
                    pl.system.wait_intra_block(4, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)
                    pl.system.wait_intra_block(20, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)
                    pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIC)
                    pl.system.set_intra_block(5, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)
                    pl.system.set_intra_block(21, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)
            # Finish all L1 reads before a new worker can overwrite these slots.
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 7, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 7, core_type=pl.KernelType.AIC)
    return output, output_scale


@pl.jit.inline(auto_scope=False)
def _oa_stream_vec_rows(
    output: pl.Tensor, output_scale: pl.Tensor, panel: pl.Scalar[pl.INDEX],
    output_width: pl.Scalar[pl.INDEX], active_rows: pl.Scalar[pl.INT32], padded_rows: pl.Scalar[pl.INDEX],
    row_begin: pl.Scalar[pl.INDEX], row_end: pl.Scalar[pl.INDEX], tile_m: pl.constexpr, n_tile: pl.constexpr,
):
    lane = pl.tile.get_subblock_idx()
    scales = pl.tensor.view(output_scale, [padded_rows // 16, output_width // 2])
    for row in pl.range(row_begin, row_end, tile_m):
        group = panel // (O_LORA // n_tile)
        nb = panel % (O_LORA // n_tile)
        col = nb * n_tile + lane * (n_tile // 2)
        received = pl.tpop_from_aic(shape=[tile_m, (n_tile // 2)], dtype=pl.FP32, split=2)
        rounded = pl.tile.cast(received, pl.BF16, mode="rint")
        pl.tfree_to_aic(received)
        valid_rows = pl.max(0, pl.min(tile_m, active_rows - row))
        quantized, packed = _requantize_o_a_panel(tile_m, rounded, valid_rows, auto_vf_sync=False)
        output = pl.store(quantized, [row, group * 1024 + col], output)
        scales = pl.store(packed, [row // 16, group * 512 + nb * (n_tile // 2) + lane * (n_tile // 4)], scales)
    return output, output_scale


@pl.jit.inline(auto_scope=False)
def _o_b_hc_decode(
    payload: pl.Tensor, weight: pl.Tensor, activation_scale: pl.Tensor, weight_scale: pl.Tensor,
    residual: pl.Tensor, post_mix: pl.Tensor, residual_mix: pl.Tensor, output: pl.Tensor,
    rows: pl.Scalar[pl.INDEX], workers: pl.Scalar[pl.INDEX],
    row_tile: pl.constexpr, n_tile: pl.constexpr, cube_k: pl.constexpr, hc_rows: pl.constexpr,
):
    """Project the decode rows with one 160-column tile per worker step."""
    weight_nz: pl.Tensor[[LOCAL_O_WIDTH, D], pl.FP8E4M3FN, pl.NZ] = weight[:, :]
    scale_width = pl.tensor.dim(activation_scale, 1)
    packed_scales = pl.reshape(activation_scale, [scale_width])
    residual_count = pl.tensor.dim(residual, 0)
    mix_count = pl.tensor.dim(residual_mix, 0)
    out_count = pl.tensor.dim(output, 0)
    residual_rows = pl.reshape(residual, [residual_count * HC_MULT, D])
    mix_rows = pl.reshape(residual_mix, [mix_count, HC_MULT * HC_MULT])
    output_rows = pl.reshape(output, [out_count * HC_MULT, D])
    with pl.spmd(workers, name_hint="proj_o_b_hc_post", optimizations=[pl.cross_core_slot(slot_num=1)]) as ready:
        # Each Vector lane grants its initial UB slot when it owns the worker.
        pl.system.set_intra_block(O_B_RECEIVER_READY, pipe=pl.PipeType.V, core_type=pl.KernelType.AIV)
        pl.system.wait_intra_block(O_B_RECEIVER_READY, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)
        pl.system.wait_intra_block(O_B_RECEIVER_READY + 16, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)
        worker = pl.tile.get_block_idx()
        group_count = pl.tile.get_block_num()
        column_limit = ((D // n_tile + group_count - 1 - worker) // group_count) * n_tile
        if group_count == D // n_tile:
            column_limit = n_tile
        for row in pl.range(0, rows, row_tile):
            row_scales = pl.tensor.view(packed_scales, [row_tile * O_B_SCALE_COLS], offsets=[row * O_B_SCALE_COLS])
            a_scale = pl.tensor.view(row_scales, [row_tile, O_B_SCALE_COLS], layout=pl.MX_A_ZZ)
            for offset in pl.range(0, column_limit, n_tile):
                col = (offset // n_tile * group_count + worker) * n_tile
                # Preload 4 K256 payload panels and keep both full-K scale tiles in L1.
                resident_a = pl.load(a_scale, [0, 0], [row_tile, O_B_SCALE_COLS], target_memory=pl.Mem.Mat)
                resident_b = pl.load(weight_scale, [0, col], [O_B_SCALE_COLS, n_tile], target_memory=pl.Mem.Mat)
                acc = pl.tile.create([row_tile, n_tile], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
                a0: pl.Tile[[row_tile, (2 * cube_k)], pl.FP8E4M3FN, pl.MemRef("ob_l1_a", slots=4)[0], pl.Mem.Mat] = pl.load(payload, [row, 0], [row_tile, (2 * cube_k)], target_memory=pl.Mem.Mat)
                b0: pl.Tile[[(2 * cube_k), n_tile], pl.FP8E4M3FN, pl.MemRef("ob_l1_b", slots=4)[0], pl.Mem.Mat] = pl.load(weight_nz, [0, col], [(2 * cube_k), n_tile], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
                a1: pl.Tile[[row_tile, (2 * cube_k)], pl.FP8E4M3FN, pl.MemRef("ob_l1_a", slots=4)[1], pl.Mem.Mat] = pl.load(payload, [row, 2 * cube_k], [row_tile, (2 * cube_k)], target_memory=pl.Mem.Mat)
                b1: pl.Tile[[(2 * cube_k), n_tile], pl.FP8E4M3FN, pl.MemRef("ob_l1_b", slots=4)[1], pl.Mem.Mat] = pl.load(weight_nz, [2 * cube_k, col], [(2 * cube_k), n_tile], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
                a2: pl.Tile[[row_tile, (2 * cube_k)], pl.FP8E4M3FN, pl.MemRef("ob_l1_a", slots=4)[2], pl.Mem.Mat] = pl.load(payload, [row, 4 * cube_k], [row_tile, (2 * cube_k)], target_memory=pl.Mem.Mat)
                b2: pl.Tile[[(2 * cube_k), n_tile], pl.FP8E4M3FN, pl.MemRef("ob_l1_b", slots=4)[2], pl.Mem.Mat] = pl.load(weight_nz, [4 * cube_k, col], [(2 * cube_k), n_tile], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 2, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3, core_type=pl.KernelType.AIC)
                a3: pl.Tile[[row_tile, (2 * cube_k)], pl.FP8E4M3FN, pl.MemRef("ob_l1_a", slots=4)[3], pl.Mem.Mat] = pl.load(payload, [row, 6 * cube_k], [row_tile, (2 * cube_k)], target_memory=pl.Mem.Mat)
                b3: pl.Tile[[(2 * cube_k), n_tile], pl.FP8E4M3FN, pl.MemRef("ob_l1_b", slots=4)[3], pl.Mem.Mat] = pl.load(weight_nz, [6 * cube_k, col], [(2 * cube_k), n_tile], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 3, core_type=pl.KernelType.AIC)
                for panel in pl.unroll(LOCAL_O_WIDTH // (2 * cube_k)):
                    bank = panel % 4
                    panel_a = a0
                    panel_b = b0
                    if bank == 1:
                        panel_a = a1
                        panel_b = b1
                    if bank == 2:
                        panel_a = a2
                        panel_b = b2
                    if bank == 3:
                        panel_a = a3
                        panel_b = b3
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                    for fragment in pl.unroll(2):
                        slot = fragment % 2
                        scale_col = (panel * (2 * cube_k) + fragment * cube_k) // MX_GROUP
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
                        al: pl.Tile[[row_tile, cube_k], pl.FP8E4M3FN, pl.MemRef("ob_l0_a", slots=2)[slot], pl.Mem.Left] = pl.tile.extract(panel_a, 0, fragment * cube_k, [row_tile, cube_k], target_memory=pl.Mem.Left)
                        br: pl.Tile[[cube_k, n_tile], pl.FP8E4M3FN, pl.MemRef("ob_l0_b", slots=2)[slot], pl.Mem.Right] = pl.tile.extract(panel_b, fragment * cube_k, 0, [cube_k, n_tile], target_memory=pl.Mem.Right)
                        # On A5 the MX address is the L0 operand byte offset divided by 16.
                        # A K128 FP8 panel therefore spans two group-32 E8M0 fragments in scale memory.
                        sal: pl.Tile[[row_tile, (cube_k // MX_GROUP)], pl.FP8E8M0, pl.MemRef("ob_scale_a", slots=3)[2 * slot], pl.Mem.LeftScale] = pl.tile.extract(resident_a, 0, scale_col, [row_tile, (cube_k // MX_GROUP)], target_memory=pl.Mem.LeftScale)
                        sbr: pl.Tile[[(cube_k // MX_GROUP), n_tile], pl.FP8E8M0, pl.MemRef("ob_scale_b", slots=3)[2 * slot], pl.Mem.RightScale] = pl.tile.extract(resident_b, scale_col, 0, [(cube_k // MX_GROUP), n_tile], target_memory=pl.Mem.RightScale)
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, slot, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, slot, core_type=pl.KernelType.AIC)
                        if panel == 0 and fragment == 0:
                            acc = pl.matmul_mx(al, sal, br, sbr)
                        else:
                            acc = pl.matmul_mx_acc(acc, al, sal, br, sbr)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, slot, core_type=pl.KernelType.AIC)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, bank, core_type=pl.KernelType.AIC)
                    if panel + 4 < LOCAL_O_WIDTH // (2 * cube_k):
                        next_k = (panel + 4) * (2 * cube_k)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, bank, core_type=pl.KernelType.AIC)
                        if bank == 0:
                            a0: pl.Tile[[row_tile, (2 * cube_k)], pl.FP8E4M3FN, pl.MemRef("ob_l1_a", slots=4)[0], pl.Mem.Mat] = pl.load(payload, [row, next_k], [row_tile, (2 * cube_k)], target_memory=pl.Mem.Mat)
                            b0: pl.Tile[[(2 * cube_k), n_tile], pl.FP8E4M3FN, pl.MemRef("ob_l1_b", slots=4)[0], pl.Mem.Mat] = pl.load(weight_nz, [next_k, col], [(2 * cube_k), n_tile], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                        if bank == 1:
                            a1: pl.Tile[[row_tile, (2 * cube_k)], pl.FP8E4M3FN, pl.MemRef("ob_l1_a", slots=4)[1], pl.Mem.Mat] = pl.load(payload, [row, next_k], [row_tile, (2 * cube_k)], target_memory=pl.Mem.Mat)
                            b1: pl.Tile[[(2 * cube_k), n_tile], pl.FP8E4M3FN, pl.MemRef("ob_l1_b", slots=4)[1], pl.Mem.Mat] = pl.load(weight_nz, [next_k, col], [(2 * cube_k), n_tile], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                        if bank == 2:
                            a2: pl.Tile[[row_tile, (2 * cube_k)], pl.FP8E4M3FN, pl.MemRef("ob_l1_a", slots=4)[2], pl.Mem.Mat] = pl.load(payload, [row, next_k], [row_tile, (2 * cube_k)], target_memory=pl.Mem.Mat)
                            b2: pl.Tile[[(2 * cube_k), n_tile], pl.FP8E4M3FN, pl.MemRef("ob_l1_b", slots=4)[2], pl.Mem.Mat] = pl.load(weight_nz, [next_k, col], [(2 * cube_k), n_tile], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                        if bank == 3:
                            a3: pl.Tile[[row_tile, (2 * cube_k)], pl.FP8E4M3FN, pl.MemRef("ob_l1_a", slots=4)[3], pl.Mem.Mat] = pl.load(payload, [row, next_k], [row_tile, (2 * cube_k)], target_memory=pl.Mem.Mat)
                            b3: pl.Tile[[(2 * cube_k), n_tile], pl.FP8E4M3FN, pl.MemRef("ob_l1_b", slots=4)[3], pl.Mem.Mat] = pl.load(weight_nz, [next_k, col], [(2 * cube_k), n_tile], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                    start = row + lane * (row_tile // 2)
                    valid = pl.max(0, pl.min(row_tile // 2, rows - start))
                    streams = pl.tile.load(residual_rows, [start * HC_MULT, col], [hc_rows * HC_MULT, n_tile], valid_shape=[valid * HC_MULT, n_tile], target_memory=pl.Mem.Vec)
                    post = pl.tile.load(post_mix, [start, 0], [hc_rows, POST_STRIDE], valid_shape=[valid, HC_MULT], target_memory=pl.Mem.Vec)
                    matrix = pl.tile.load(mix_rows, [start, 0], [hc_rows, HC_MULT * HC_MULT], valid_shape=[valid, HC_MULT * HC_MULT], target_memory=pl.Mem.Vec)
                    half = pl.aiv_shard(acc)
                    rounded = pl.cast(half, target_type=pl.BF16, mode="rint")
                    flat = pl.tile.reshape(rounded, [row_tile // 2 * n_tile])
                    # Process eight rows per vector call and keep all four HC results in the hardware loop.
                    for group in pl.unroll(hc_rows // 8):
                        if valid >= (group + 1) * 8:
                            with pl.reg_scope():
                                mask = pl.reg.full_mask(lanes=64)
                                for local in pl.hardware_loop(8):
                                    local_row = group * 8 + local
                                    row_offset = local_row * HC_MULT * n_tile
                                    # Load all inputs for columns 0:64, 64:128 and 96:160 before the overlapping stores.
                                    raw_low = pl.reg.load(flat, local_row * n_tile, lanes=64)
                                    x_low = pl.reg.convert(raw_low, dtype=pl.FP32)
                                    r0_low = pl.reg.load(streams, row_offset, lanes=64)
                                    r1_low = pl.reg.load(streams, row_offset + n_tile, lanes=64)
                                    r2_low = pl.reg.load(streams, row_offset + 2 * n_tile, lanes=64)
                                    r3_low = pl.reg.load(streams, row_offset + 3 * n_tile, lanes=64)
                                    raw_mid = pl.reg.load(flat, local_row * n_tile + 64, lanes=64)
                                    x_mid = pl.reg.convert(raw_mid, dtype=pl.FP32)
                                    r0_mid = pl.reg.load(streams, row_offset + 64, lanes=64)
                                    r1_mid = pl.reg.load(streams, row_offset + n_tile + 64, lanes=64)
                                    r2_mid = pl.reg.load(streams, row_offset + 2 * n_tile + 64, lanes=64)
                                    r3_mid = pl.reg.load(streams, row_offset + 3 * n_tile + 64, lanes=64)
                                    raw_high = pl.reg.load(flat, local_row * n_tile + 96, lanes=64)
                                    x_high = pl.reg.convert(raw_high, dtype=pl.FP32)
                                    r0_high = pl.reg.load(streams, row_offset + 96, lanes=64)
                                    r1_high = pl.reg.load(streams, row_offset + n_tile + 96, lanes=64)
                                    r2_high = pl.reg.load(streams, row_offset + 2 * n_tile + 96, lanes=64)
                                    r3_high = pl.reg.load(streams, row_offset + 3 * n_tile + 96, lanes=64)
                                    for h in pl.hardware_loop(HC_MULT):
                                        post_weight = pl.reg.broadcast(pl.reg.load(post, local_row * POST_STRIDE + h, lanes=1), lanes=64, dtype=pl.FP32)
                                        out_low = pl.reg.mul(x_low, post_weight, mask)
                                        out_mid = pl.reg.mul(x_mid, post_weight, mask)
                                        out_high = pl.reg.mul(x_high, post_weight, mask)
                                        mix0_weight = pl.reg.broadcast(pl.reg.load(matrix, local_row * HC_MULT * HC_MULT + h, lanes=1), lanes=64, dtype=pl.FP32)
                                        out_low = pl.reg.mula(out_low, r0_low, mix0_weight, mask)
                                        out_mid = pl.reg.mula(out_mid, r0_mid, mix0_weight, mask)
                                        out_high = pl.reg.mula(out_high, r0_high, mix0_weight, mask)
                                        mix1_weight = pl.reg.broadcast(pl.reg.load(matrix, local_row * HC_MULT * HC_MULT + HC_MULT + h, lanes=1), lanes=64, dtype=pl.FP32)
                                        out_low = pl.reg.mula(out_low, r1_low, mix1_weight, mask)
                                        out_mid = pl.reg.mula(out_mid, r1_mid, mix1_weight, mask)
                                        out_high = pl.reg.mula(out_high, r1_high, mix1_weight, mask)
                                        mix2_weight = pl.reg.broadcast(pl.reg.load(matrix, local_row * HC_MULT * HC_MULT + 2 * HC_MULT + h, lanes=1), lanes=64, dtype=pl.FP32)
                                        out_low = pl.reg.mula(out_low, r2_low, mix2_weight, mask)
                                        out_mid = pl.reg.mula(out_mid, r2_mid, mix2_weight, mask)
                                        out_high = pl.reg.mula(out_high, r2_high, mix2_weight, mask)
                                        mix3_weight = pl.reg.broadcast(pl.reg.load(matrix, local_row * HC_MULT * HC_MULT + 3 * HC_MULT + h, lanes=1), lanes=64, dtype=pl.FP32)
                                        out_low = pl.reg.mula(out_low, r3_low, mix3_weight, mask)
                                        out_mid = pl.reg.mula(out_mid, r3_mid, mix3_weight, mask)
                                        out_high = pl.reg.mula(out_high, r3_high, mix3_weight, mask)
                                        _stored = pl.reg.store(streams, row_offset + h * n_tile, out_low)
                                        _stored = pl.reg.store(streams, row_offset + h * n_tile + 64, out_mid)
                                        _stored = pl.reg.store(streams, row_offset + h * n_tile + 96, out_high)
                    # Finish the active rows beyond the last full group.
                    if valid % 8 != 0:
                        with pl.reg_scope():
                            mask_tail = pl.reg.full_mask(lanes=n_tile)
                            for extra in pl.hardware_loop(valid % 8):
                                rr_tail = valid // 8 * 8 + extra
                                r_off_tail = rr_tail * HC_MULT * n_tile
                                projection_tail = pl.reg.load(flat, rr_tail * n_tile, lanes=n_tile)
                                x_tail = pl.reg.convert(projection_tail, dtype=pl.FP32)
                                r0_tail = pl.reg.load(streams, r_off_tail, lanes=n_tile)
                                r1_tail = pl.reg.load(streams, r_off_tail + n_tile, lanes=n_tile)
                                r2_tail = pl.reg.load(streams, r_off_tail + 2 * n_tile, lanes=n_tile)
                                r3_tail = pl.reg.load(streams, r_off_tail + 3 * n_tile, lanes=n_tile)
                                for h_tail in pl.unroll(HC_MULT):
                                    c0_tail = pl.reg.broadcast(pl.reg.load(post, rr_tail * POST_STRIDE + h_tail, lanes=1), lanes=n_tile, dtype=pl.FP32)
                                    c1_tail = pl.reg.broadcast(pl.reg.load(matrix, rr_tail * HC_MULT * HC_MULT + h_tail, lanes=1), lanes=n_tile, dtype=pl.FP32)
                                    c2_tail = pl.reg.broadcast(pl.reg.load(matrix, rr_tail * HC_MULT * HC_MULT + HC_MULT + h_tail, lanes=1), lanes=n_tile, dtype=pl.FP32)
                                    c3_tail = pl.reg.broadcast(pl.reg.load(matrix, rr_tail * HC_MULT * HC_MULT + 2 * HC_MULT + h_tail, lanes=1), lanes=n_tile, dtype=pl.FP32)
                                    c4_tail = pl.reg.broadcast(pl.reg.load(matrix, rr_tail * HC_MULT * HC_MULT + 3 * HC_MULT + h_tail, lanes=1), lanes=n_tile, dtype=pl.FP32)
                                    value_tail = pl.reg.mul(x_tail, c0_tail, mask_tail)
                                    value_tail = pl.reg.mula(value_tail, r0_tail, c1_tail, mask_tail)
                                    value_tail = pl.reg.mula(value_tail, r1_tail, c2_tail, mask_tail)
                                    value_tail = pl.reg.mula(value_tail, r2_tail, c3_tail, mask_tail)
                                    value_tail = pl.reg.mula(value_tail, r3_tail, c4_tail, mask_tail)
                                    _stored_tail = pl.reg.store(streams, r_off_tail + h_tail * n_tile, value_tail)
                    result = pl.tile.reshape(streams, [hc_rows * HC_MULT, n_tile])
                    result = pl.set_validshape(result, valid * HC_MULT, n_tile)
                    pl.tile.store(result, [start * HC_MULT, col], output_rows)
                # Finish the FIFO transfer before reusing the accumulator.
                pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIC)
    return output, ready


@pl.jit.inline(auto_scope=False)
def o_proj_a_mxfp8(
    payload_all: pl.Tensor,
    scales_all: pl.Tensor,
    wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN // 32, O_LORA], pl.FP8E8M0],
    rows: pl.Scalar[pl.INDEX],
    tokens: pl.Scalar[pl.INT32],
    padded_rows: pl.Scalar[pl.INDEX],
    oa_m_tile: pl.constexpr,
    oa_n_tile: pl.constexpr,
    oa_k_tile: pl.constexpr,
    ob_m_tile: pl.constexpr,
    max_workers: pl.constexpr,
):
    """Run O-A on row-major MXFP8 attention outputs."""
    payload = pl.create_tensor([padded_rows, LOCAL_O_WIDTH], dtype=pl.FP8E4M3FN)
    activation_scale = pl.create_tensor([1, padded_rows * (LOCAL_O_WIDTH // 32)], dtype=pl.FP8E8M0)
    return _o_proj_a_mixed(
        payload_all, wo_a, scales_all, wo_a_scale, payload, activation_scale,
        LOCAL_O_WIDTH, tokens, padded_rows, oa_m_tile, oa_n_tile, oa_k_tile, max_workers,
        row_major_input=True,
    )


@pl.jit.inline(auto_scope=False)
def o_proj_b_mxfp8_hc_post(
    payload: pl.Tensor,
    activation_scale: pl.Tensor,
    wo_b: pl.Tensor[[LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // 32, D], pl.FP8E8M0, pl.MX_B_NN],
    residual: pl.Tensor,
    post_mix: pl.Tensor,
    residual_mix: pl.Tensor,
    output: pl.Tensor,
    ob_m_tile: pl.constexpr,
    ob_n_tile: pl.constexpr,
    ob_k_tile: pl.constexpr,
    max_workers: pl.constexpr,
):
    """Run O-B and HC-post on quantized O-A outputs."""
    total_rows = pl.tensor.dim(output, 0)
    workers = pl.min(max_workers, pl.system.available_cluster_count())
    output, ready = _o_b_hc_decode(
        payload, wo_b, activation_scale, wo_b_scale, residual, post_mix, residual_mix, output,
        total_rows, workers, ob_m_tile, ob_n_tile, ob_k_tile, ob_m_tile // 2,
    )
    return output, ready
