# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import torch
from shared import B, T, P, L, S, open_data

if (B, S, L) != (48, 6, 262144):
    raise ValueError("前处理对比要求 B48、S6、256K 历史")

PAGES = 1 + B * ((L + 6 + P - 1) // P)
LAYOUTS = {
    "x": ([T, 5120], torch.bfloat16),
    "latentk": ([T, 512], torch.bfloat16),
    "wk_b": ([512, 128], torch.bfloat16),
    "gn": ([128], torch.bfloat16),
    "cos": ([T, 32], torch.float32),
    "sin": ([T, 32], torch.float32),
    "slots": ([T], torch.int64),
    "kcache": ([PAGES, P, 1, 64], torch.uint8),
    "kscale": ([PAGES, P, 1, 4], torch.float8_e8m0fnu),
    "qrpad": ([320, 1280], torch.float8_e4m3fn),
    "qrspad": ([1, 320 * 40], torch.float8_e8m0fnu),
    "wb": ([1280, 4096], torch.float8_e4m3fn),
    "ws": ([40, 4096], torch.float8_e8m0fnu),
    "ww": ([5120, 32], torch.bfloat16),
    "iq": ([T, 2048], torch.uint8),
    "ids": ([T, 128], torch.float8_e8m0fnu),
    "iw": ([T, 32], torch.float32),
    "xpad": ([320, 5120], torch.float8_e4m3fn),
    "xspad": ([1, 320 * 160], torch.float8_e8m0fnu),
    "qa": ([5120, 1280], torch.float8_e4m3fn),
    "qa_sc": ([160, 1280], torch.float8_e8m0fnu),
    "qnorm": ([1280], torch.bfloat16),
    "qb": ([1280, 32768], torch.float8_e4m3fn),
    "qb_sc": ([40, 32768], torch.float8_e8m0fnu),
    "kv": ([5120, 512], torch.float8_e4m3fn),
    "kv_sc": ([160, 512], torch.float8_e8m0fnu),
    "kvnorm": ([512], torch.bfloat16),
    "window": ([PAGES, P, 1, 544], torch.uint8),
    "qout": ([T, 32768], torch.bfloat16),
    "qrout": ([T, 1280], torch.bfloat16),
}
SIGNATURE = {
    "k": (
        "latentk wk_b gn cos sin slots kcache kscale".split(),
        "latent wk gamma cos sin slots payload scales".split(),
    ),
    "qw": (
        "x qrpad qrspad wb ws ww cos sin iq ids iw".split(),
        "x qr qrs wb ws ww cos sin q ds weights".split(),
    ),
    "attn": (
        "xpad xspad qa qa_sc qnorm qb qb_sc kv kv_sc kvnorm cos sin slots window qout qrout".split(),
        "xq xs qa qas qnorm qb qbs wk wks knorm cos sin slots cache q qr".split(),
    ),
}
EMPTY = {"kcache", "kscale", "iq", "ids", "iw", "qout", "qrout"}


def inputs(name):
    if name in EMPTY:
        shape, dtype = LAYOUTS[name]
        return torch.zeros(shape, dtype=dtype)
    return open_data(name)
