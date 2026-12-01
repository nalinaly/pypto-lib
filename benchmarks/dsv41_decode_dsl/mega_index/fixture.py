# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""正投影和分级 K 使 Top512 与候选池的集合边界唯一，允许两边输出顺序不同。"""

import os
from pathlib import Path
import torch

RUN = Path(os.environ["RUN"])
HISTORY, S, PAGE = 262144, 6, 128
PAGES = (HISTORY + S + PAGE - 1) // PAGE
BATCH = {"full": 4, "reindex": 48}
NAMES = {
    "full": "x qr qr_sc wb wb_sc ww cos sin latent wk gamma slots cache scale table ids lengths indices pool counts".split(),
    "reindex": "x wa wa_sc gamma wb wb_sc ww cos sin cache scale table ids lengths pool counts indices".split(),
}


def layout(case):
    b = BATCH[case]
    t = b * S
    bf, f32, i32, u8 = torch.bfloat16, torch.float32, torch.int32, torch.uint8
    fp8, e8 = torch.float8_e4m3fn, torch.float8_e8m0fnu
    return {
        "x": ((t, 5120), bf),
        "qr": ((128, 1280), fp8),
        "qr_sc": ((1, 5120), e8),
        "wa": ((5120, 1280), fp8),
        "wa_sc": ((160, 1280), e8),
        "gamma": ((128 if case == "full" else 1280,), bf),
        "wb": ((1280, 4096), fp8),
        "wb_sc": ((40, 4096), e8),
        "ww": ((5120, 32), bf),
        "cos": ((t, 32), f32),
        "sin": ((t, 32), f32),
        "latent": ((t, 512), bf),
        "wk": ((512, 128), bf),
        "slots": ((t,), torch.int64),
        "cache": ((b * PAGES, PAGE, 1, 64), u8),
        "scale": ((b * PAGES, PAGE, 1, 4), e8),
        "table": ((b, PAGES), i32),
        "ids": ((t,), i32),
        "lengths": ((t,), i32),
        "indices": ((t, 512), i32),
        "pool": ((t, 2048), i32),
        "counts": ((t,), i32),
    }


def block_ids(request):
    gen = torch.Generator().manual_seed(20261201 + request)
    return torch.randperm(HISTORY // 8, generator=gen)[:2047]


def input_tensor(case, name):
    shape, dtype = layout(case)[name]
    b, t = BATCH[case], BATCH[case] * S
    if name in ("wa", "wb", "ww", "wk"):
        # 常量矩阵对两侧的 NZ 预处理均不改变位模式；投影为正且精确。
        return torch.full(shape, 1 / 64, dtype=torch.float32).to(dtype)
    if name in ("qr_sc", "wa_sc", "wb_sc", "scale"):
        v = torch.full(shape, 127, dtype=torch.uint8)
        if name == "scale":
            rows = v.reshape(b, -1, 4)
            for r in range(b):
                blocks = block_ids(r)
                rows[r, blocks * 8] = 130
                rows[r, blocks[:512] * 8] = 133
        return v.view(dtype)
    if name == "qr":
        return torch.ones(shape).to(dtype)
    if name in ("x", "cos", "gamma", "latent"):
        return torch.ones(shape, dtype=dtype)
    if name == "cache":
        return torch.full(shape, 0x22, dtype=dtype)
    if name == "table":
        return torch.arange(b * PAGES, dtype=dtype).view(shape)
    if name == "ids":
        return torch.arange(b, dtype=dtype).repeat_interleave(S)
    if name == "lengths":
        return (torch.arange(S, dtype=dtype) + HISTORY + 1).repeat(b)
    if name == "slots":
        return (torch.arange(b)[:, None] * PAGES * PAGE + torch.arange(S) + HISTORY).reshape(-1)
    if name == "pool" and case == "reindex":
        pool = torch.stack(
            [torch.cat((block_ids(r), torch.tensor([HISTORY // 8]))).sort().values for r in range(b)]
        )
        return pool.to(dtype).repeat_interleave(S, 0)
    if name == "counts" and case == "reindex":
        return torch.full((t,), 2048, dtype=dtype)
    return torch.zeros(shape, dtype=dtype)


def validate(case, indices, *, physical=False, pool=None, counts=None, key_rows=None, scale_rows=None):
    b = BATCH[case]
    indices = indices.reshape(b, S, 512).cpu().long()
    if physical:
        indices = indices - torch.arange(b)[:, None, None] * (PAGES * PAGE)
    expected = torch.stack([(block_ids(r)[:512] * 8).sort().values for r in range(b)])[:, None, :]
    actual = indices.sort(dim=-1).values
    checks = {"top512_rows": int((actual == expected).all(dim=-1).sum()), "total_rows": b * S}
    if case == "full":
        expected_pool = torch.stack(
            [torch.cat((block_ids(r), torch.tensor([HISTORY // 8]))).sort().values for r in range(b)]
        )[:, None, :]
        actual_pool = pool.cpu().reshape(b, S, 2048)
        checks["candidate_rows"] = int((actual_pool.sort(dim=-1).values == expected_pool).all(dim=-1).sum())
        checks["candidate_rows_sorted"] = int((actual_pool == expected_pool).all(dim=-1).sum())
        checks["count_rows"] = int((counts.cpu().reshape(-1) == 2048).sum())
        # 常量 K 经归一化后为 1，E8M0 scale=1/4，E2M1 编码 4 为 0x6。
        checks["cache_data_bytes"] = int((key_rows.cpu() == 0x66).sum())
        checks["cache_scale_bytes"] = int((scale_rows.cpu().view(torch.uint8) == 125).sum())
    checks["passed"] = checks["top512_rows"] == b * S and (
        case != "full"
        or (
            checks["candidate_rows"] == b * S
            and checks["count_rows"] == b * S
            and checks["cache_data_bytes"] == b * S * 64
            and checks["cache_scale_bytes"] == b * S * 4
        )
    )
    return checks


def validate_cache(key, scale, verdict):
    slots = input_tensor("full", "slots")
    for name, actual, value in (("cache", key, 0x66), ("scale", scale, 125)):
        gold = input_tensor("full", name).view(torch.uint8)
        gold.reshape(-1, gold.shape[-1])[slots] = value
        actual = actual.cpu().view(torch.uint8).reshape_as(gold)
        errors = int((gold != actual).sum())
        verdict[name + "_mismatches"] = errors
        verdict["passed"] &= errors == 0
