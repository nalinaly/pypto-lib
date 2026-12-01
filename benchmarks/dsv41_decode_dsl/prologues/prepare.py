# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import os
import sys
from pathlib import Path

import torch
from decode_indexer import golden_index_key
from gemm import golden_gemm_bf16_via_mxfp8_to_bf16_sequential
from qkv_proj_rope import golden_rms_norm
from quant import (
    _quantize_mxfp8_activation,
    encode_e8m0,
    generate_mxfp8_weight_kn,
    pack_bf16_nz,
    pack_fp8_nz,
    pack_mx_a_scale,
    quantize_mxfp4_cache,
    unpack_fp8_nz,
    unpack_mx_b_scale,
)
from shared import T, open_data, save

sys.path.insert(0, str(Path(os.environ["DSL"]) / "test/attention/indexer_prologue_qw"))
from ipqw_verify import IndexerPrologueQwInputs, indexer_prologue_qw_golden


def activation(value, name):
    q, sc = _quantize_mxfp8_activation(value, scale_alg=0)
    q = q.flatten(-2)
    s = encode_e8m0(sc)
    out = torch.zeros((320, q.shape[1]), dtype=torch.uint8)
    out[:T] = q.view(torch.uint8)
    scale = torch.zeros((320, s.shape[1]), dtype=torch.uint8)
    scale[:T] = s
    save(name + "pad", out.view(torch.float8_e4m3fn))
    save(name + "spad", pack_mx_a_scale(scale).view(1, -1).view(torch.float8_e8m0fnu))
    save(name + "s_dsl", s.reshape(T, -1, 2))
    return q, s.reshape(T, -1, 2)


def main():
    torch.manual_seed(921)
    torch.set_num_threads(8)
    x, cos, sin = (open_data(k) for k in ("x", "cos", "sin"))
    latent = torch.randn(T, 512).bfloat16()
    wk = (torch.randn(512, 128) / 512**0.5).bfloat16()
    gamma = (1 + 0.08 * torch.randn(128)).bfloat16()
    packed = pack_bf16_nz(wk)
    for name, value in [("latentk", latent), ("wk_b", packed), ("pro_wk_dsl", wk.T), ("gn", gamma)]:
        save(name, value)
    key = golden_index_key(latent, packed, gamma, cos, sin)
    kp, ks = quantize_mxfp4_cache(key, 32, "e8m0", round_to_even=True)
    save("pro_k_ref", kp)
    save("pro_ks_ref", ks)
    low, _ = quantize_mxfp4_cache(key, 32, "e8m0", round_to_even=False)
    save("pro_k_lower_ref", low)
    activation(x, "x")
    projected = golden_gemm_bf16_via_mxfp8_to_bf16_sequential(
        x, unpack_fp8_nz(open_data("qa")), open_data("qa_sc")
    )
    qr = golden_rms_norm(projected, open_data("qnorm"))
    save("pro_qr_ref", qr)
    qrf, qrs = activation(qr, "qr")
    wb, ws = generate_mxfp8_weight_kn(4096, 1280, 1280**-0.5, seed=431)
    ww = (torch.randn(5120, 32) / 5120**0.5).bfloat16()
    sc = unpack_mx_b_scale(ws).T.contiguous().view(torch.uint8).reshape(4096, 20, 2)
    for name, value in [
        ("wb", pack_fp8_nz(wb)),
        ("ws", ws),
        ("ww", pack_bf16_nz(ww)),
        ("pro_wb_dsl", wb.T),
        ("pro_ws_dsl", sc),
        ("pro_ww_dsl", ww.T),
    ]:
        save(name, value)
    gold = indexer_prologue_qw_golden(
        IndexerPrologueQwInputs(
            x,
            qrf,
            wb.T.contiguous(),
            ww.T.contiguous(),
            qrs,
            sc,
            sin.repeat_interleave(2, -1),
            cos.repeat_interleave(2, -1),
            1 / 64,
        )
    )
    save("pro_iq_ref", gold.q)
    save("pro_ids_ref", gold.descale_q)
    save("pro_iw_ref", gold.w)


if __name__ == "__main__":
    main()
