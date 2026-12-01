# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import torch

from compressor import golden_c2a_compressor
from qkv_proj_rope import golden_rope_tail
from quant import pack_bf16_nz, pack_quantized_cache, quantize_mxfp4_cache
from shared import COMPRESSOR_BATCH, COMPRESSOR_ROWS_PER_REQUEST, COMPRESSOR_TOKENS, L, S, open_data, save


def main():
    torch.manual_seed(8201)
    batch = COMPRESSOR_BATCH
    tokens = COMPRESSOR_TOKENS
    positions = torch.arange(L, L + S).repeat(batch).int()
    request_ids = torch.arange(batch).repeat_interleave(S).int()
    state = torch.randn(batch + 1, 8, 1024)
    table = torch.randperm(batch).add_(1).int().reshape(batch, 1)
    wk = (torch.randn(5120, 512) / 5120**0.5).bfloat16()
    wg = (torch.randn_like(wk.float()) / 5120**0.5).bfloat16()
    gamma = (1 + 0.08 * torch.randn(512)).bfloat16()
    slots = torch.where(
        positions % 2 == 1, (request_ids.long() + 1) * COMPRESSOR_ROWS_PER_REQUEST + positions.long() // 2, -1
    )
    for name, tensor in {
        "pos": positions,
        "ids": request_ids,
        "stab": table,
        "state": state,
        "wk": pack_bf16_nz(wk),
        "wg": pack_bf16_nz(wg),
        "wk_dsl": wk.T,
        "wg_dsl": wg.T,
        "gamma": gamma,
        "pubslots": slots,
    }.items():
        save(name, tensor)
    latent, published = golden_c2a_compressor(
        open_data("x")[:tokens],
        open_data("cu")[: batch + 1],
        positions,
        request_ids,
        table,
        state,
        open_data("wk"),
        open_data("wg"),
        gamma,
    )
    rotated = golden_rope_tail(
        latent[published], open_data("cos")[:tokens][published], open_data("sin")[:tokens][published]
    )
    save("cmp_ref", latent)
    save("cmp_rows", pack_quantized_cache(*quantize_mxfp4_cache(rotated, 16, "bf16", round_to_even=False)))
    save("state_ref", state)


if __name__ == "__main__":
    main()
