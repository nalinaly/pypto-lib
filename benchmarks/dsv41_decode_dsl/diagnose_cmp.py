# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import json

import torch

from qkv_proj_rope import golden_rope_tail
from quant import pack_quantized_cache, quantize_mxfp4_cache
from shared import COMPRESSOR_TOKENS, L, ROOT, S, open_data


def republish(latent, published):
    """从设备的 BF16 latent 重算发布行，用于区分前级舍入和缓存编码差异。"""
    cosine = open_data("cos")[:COMPRESSOR_TOKENS][published]
    sine = open_data("sin")[:COMPRESSOR_TOKENS][published]
    rotated = golden_rope_tail(latent[published], cosine, sine)
    return pack_quantized_cache(*quantize_mxfp4_cache(rotated, 16, "bf16", round_to_even=False))


def main():
    out = ROOT / "results"
    actual = torch.load(out / "A-cmp-written-rows.pt", weights_only=True)
    expected = open_data("cmp_rows")
    latent = torch.load(out / "A-cmp-latent.pt", weights_only=True)
    latent_reference = open_data("cmp_ref")
    published = open_data("pubslots") >= 0
    tokens = torch.where(published)[0]
    differences = []
    for row, byte in torch.nonzero(actual != expected).tolist():
        token = int(tokens[row])
        group = (byte - 256) // 2 if byte >= 256 else None
        differences.append(
            {
                "request": token // S,
                "token": token,
                "position": L + token % S,
                "published_row": row,
                "byte": byte,
                "actual": int(actual[row, byte]),
                "expected": int(expected[row, byte]),
                "bf16_scale_group": group,
                "written_scale": float(actual[row, 256:].view(torch.bfloat16)[group])
                if group is not None
                else None,
                "golden_scale": float(expected[row, 256:].view(torch.bfloat16)[group])
                if group is not None
                else None,
                "latent_values_differ": int((latent[token] != latent_reference[token]).sum()),
            }
        )
    result = {
        "total_bytes": actual.numel(),
        "golden_mismatches": differences,
        "republish_mismatches": int((actual != republish(latent, published)).sum()),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
