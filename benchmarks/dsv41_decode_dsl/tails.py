# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""复用 PyPTO-lib 的 hc_dsl 与 compressor_vector_dsl 核内逻辑。"""

import cannbotdsl as cb
from cannbotdsl import reg as rr
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.lang.jit import jit

D, HC_MULT, HC_DIM, VECTOR_TILE = 5120, 4, 20480, 64
HEAD_DIM, ROPE_DIM, CACHE_GROUP = 512, 64, 16
FP4_THRESHOLDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


@jit
def _expand_row(
    sublayer: cb.Tensor, residual: cb.Tensor, post_mix: cb.Tensor, residual_mix: cb.Tensor, output: cb.Tensor
):
    """按模型顺序执行四次 FP32 融合乘加，将一行展开为四路残差。"""
    hidden = Buffer(cb.MemLoc.UB, cb.dtypes.bfloat16, cb.make_layout((1, D)))
    raw = Buffer(cb.MemLoc.UB, cb.dtypes.float32, cb.make_layout((1, HC_DIM)))
    result = Buffer(cb.MemLoc.UB, cb.dtypes.float32, cb.make_layout((1, D)))
    cb.mem_copy(hidden, sublayer)
    cb.mem_copy(raw, residual)
    for out_h in cb.range(HC_MULT):
        post = post_mix[0, out_h]
        r0 = residual_mix[0, out_h]
        r1 = residual_mix[0, HC_MULT + out_h]
        r2 = residual_mix[0, 2 * HC_MULT + out_h]
        r3 = residual_mix[0, 3 * HC_MULT + out_h]
        with cb.vf():
            full = rr.full_mask()
            for col in range(0, D, VECTOR_TILE):
                x16 = rr.vload_unpack(hidden, col, unpack_mode=rr.UnpackMode.B16_TO_B32)
                value = rr.vmuls(rr.vcast(x16, cb.dtypes.float32, mask=full), post, mask=full)
                value = rr.vmula(value, rr.vload(raw, col), rr.vdups(r0, cb.dtypes.float32), mask=full)
                value = rr.vmula(value, rr.vload(raw, D + col), rr.vdups(r1, cb.dtypes.float32), mask=full)
                value = rr.vmula(
                    value, rr.vload(raw, 2 * D + col), rr.vdups(r2, cb.dtypes.float32), mask=full
                )
                value = rr.vmula(
                    value, rr.vload(raw, 3 * D + col), rr.vdups(r3, cb.dtypes.float32), mask=full
                )
                rr.vstore(result, col, value, full)
        cb.mem_copy(cb.tile_slice(output, (1, D), (0, out_h)), result)


@cb.kernel
def expand_grid(sublayer: cb.Tensor, residual: cb.Tensor, post: cb.Tensor, mix: cb.Tensor, output: cb.Tensor):
    """按 token 分配四路残差展开。"""
    for row in cb.range(cb.get_block_idx(), output.shape[0], cb.get_block_num()):
        hidden = sublayer[row : row + 1, None]
        skip = residual[row : row + 1, None]
        post_row = post[row : row + 1, None]
        mix_row = mix[row : row + 1, None]
        dst = output[row : row + 1, None]
        _expand_row(hidden, skip, post_row, mix_row, dst)


class CompressedRow:
    """一行 latent 的 RoPE、FP4 payload 和 BF16 scale 片上工作区。"""

    def __init__(self):
        self.values = Buffer(cb.MemLoc.UB, cb.dtypes.float32, cb.make_layout((HEAD_DIM + VECTOR_TILE,)))
        self.normalized = Buffer(cb.MemLoc.UB, cb.dtypes.float32, cb.make_layout((HEAD_DIM,)))
        self.cosine = Buffer(cb.MemLoc.UB, cb.dtypes.float32, cb.make_layout((1, VECTOR_TILE)))
        self.sine = Buffer(cb.MemLoc.UB, cb.dtypes.float32, cb.make_layout((1, VECTOR_TILE)))
        self.payload = Buffer(cb.MemLoc.UB, cb.dtypes.uint8, cb.make_layout((1, HEAD_DIM // 2)))
        self.scale = Buffer(cb.MemLoc.UB, cb.dtypes.bfloat16, cb.make_layout((1, HEAD_DIM // CACHE_GROUP)))

    @jit
    def encode(self, latent, cosine, sine, round_even):
        """保持 BF16 RoPE 舍入，C1A 中点取偶数，C2A 中点取较小幅值。"""
        cos_dst = cb.tile_slice(self.cosine, (1, ROPE_DIM // 2), (0, 0))
        sin_dst = cb.tile_slice(self.sine, (1, ROPE_DIM // 2), (0, 0))
        cb.mem_copy(cos_dst, cosine)
        cb.mem_copy(sin_dst, sine)
        with cb.vf():
            full = rr.full_mask()
            pair_mask = rr.update_mask(ROPE_DIM // 2, elem_bits=32)[0]
            group_mask = rr.update_mask(CACHE_GROUP, elem_bits=32)[0]
            for column in range(0, HEAD_DIM, VECTOR_TILE):
                raw = rr.vload_unpack(latent, column, unpack_mode=rr.UnpackMode.B16_TO_B32)
                value = rr.vcast(raw, cb.dtypes.float32, mask=full)
                rr.vstore(self.values, column, value, full)
            rr.vmem_bar("vst_vld")
            real, imag = rr.vload_deinterleave(self.values, HEAD_DIM - ROPE_DIM, width="b32")
            cos = rr.vload(self.cosine)
            sin = rr.vload(self.sine)
            real_cos = rr.vmul(real, cos, mask=pair_mask)
            imag_sin = rr.vmul(imag, sin, mask=pair_mask)
            real_sin = rr.vmul(real, sin, mask=pair_mask)
            imag_cos = rr.vmul(imag, cos, mask=pair_mask)
            rotated_real = rr.vsub(real_cos, imag_sin, mask=pair_mask)
            rotated_imag = rr.vadd(real_sin, imag_cos, mask=pair_mask)
            bf_real = rr.vcast(rotated_real, cb.dtypes.bfloat16, mask=pair_mask, rounding="rn")
            bf_imag = rr.vcast(rotated_imag, cb.dtypes.bfloat16, mask=pair_mask, rounding="rn")
            real = rr.vcast(bf_real, cb.dtypes.float32, mask=pair_mask)
            imag = rr.vcast(bf_imag, cb.dtypes.float32, mask=pair_mask)
            rr.vstore_interleave(self.values, HEAD_DIM - ROPE_DIM, real, imag, width="b32")
            rr.vmem_bar("vst_vld")
            for group in range(HEAD_DIM // CACHE_GROUP):
                value = rr.vload(self.values, group * CACHE_GROUP)
                absolute = rr.vabs(value, mask=group_mask)
                maximum = rr.vreduce_max(absolute, mask=group_mask)
                scale = rr.vmuls(maximum, 1.0 / 6.0, mask=group_mask)
                scale = rr.vmaxs(scale, 2.0**-9, mask=group_mask)
                scale16 = rr.vcast(scale, cb.dtypes.bfloat16, mask=group_mask, rounding="rn")
                rr.vstore_first(self.scale, group, scale16)
                scale32 = rr.vcast(scale16, cb.dtypes.float32, mask=group_mask)
                scale32 = rr.vdup(scale32, mask=group_mask)
                value = rr.vdiv(value, scale32, mask=group_mask)
                rr.vstore(self.normalized, group * CACHE_GROUP, value, group_mask)
            rr.vmem_bar("vst_vld")
            for column in range(0, HEAD_DIM, VECTOR_TILE):
                value = rr.vload(self.normalized, column)
                magnitude = rr.vabs(value, mask=full)
                codes = rr.vdups(0, cb.dtypes.uint32, mask=full)
                for code in range_constexpr(1, 8):
                    threshold = FP4_THRESHOLDS[code - 1]
                    if const_expr(round_even and code % 2 == 0):
                        selected = rr.vges(magnitude, threshold, mask=full)
                    else:
                        selected = rr.vgts(magnitude, threshold, mask=full)
                    level = rr.vdups(code, cb.dtypes.uint32, mask=full)
                    codes = rr.vselect(level, codes, cond_mask=selected)
                bits = rr.vreinterpret(value, cb.dtypes.uint32)
                sign = rr.vshr(bits, 28, mask=full)
                sign_mask = rr.vdups(8, cb.dtypes.uint32, mask=full)
                sign = rr.vbitwise_and(sign, sign_mask, mask=full)
                codes = rr.vbitwise_or(codes, sign, mask=full)
                even, odd = rr.vdeinterleave(codes, codes)
                high = rr.vshl(odd, 4, mask=pair_mask)
                byte = rr.vbitwise_or(even, high, mask=pair_mask)
                rr.vstore_pack(self.payload, column // 2, byte, pair_mask, pack_mode=rr.PackMode.B32_TO_B8)


@cb.kernel
def publish(
    compact: cb.Tensor,
    cos: cb.Tensor,
    sin: cb.Tensor,
    slots: cb.Tensor,
    latent: cb.Tensor,
    cache: cb.Tensor,
    factors: cb.Tensor,
):
    row_ub = Buffer(cb.MemLoc.UB, cb.dtypes.bfloat16, cb.make_layout((1, 512)))
    code = CompressedRow()
    for i in cb.range(cb.get_block_idx(), compact.shape[0], cb.get_block_num()):
        t = i * 2 + 1
        slot = slots[t]
        cb.mem_copy(row_ub, compact[i : i + 1, None])
        cb.mem_copy(latent[t : t + 1, None], row_ub)
        code.encode(row_ub, cos[t : t + 1, None], sin[t : t + 1, None], False)
        cb.mem_copy(cache[slot : slot + 1, 0:256], code.payload)
        cb.mem_copy(factors[slot : slot + 1, 128:160], code.scale)


@cb.host
def run_hc(x: cb.Tensor, r: cb.Tensor, p: cb.Tensor, m: cb.Tensor, y: cb.Tensor):
    expand_grid[64](x, r, p, m, y)


@cb.host
def run_publish(
    x: cb.Tensor, c: cb.Tensor, s: cb.Tensor, sl: cb.Tensor, l: cb.Tensor, k: cb.Tensor, f: cb.Tensor
):
    publish[64](x, c, s, sl, l, k, f)
