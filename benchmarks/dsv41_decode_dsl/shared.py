# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import ctypes
import json
import os
from math import prod
from pathlib import Path

import torch

ROOT = Path(os.environ["RUN"]).resolve()
DATA = ROOT / "inputs"
shape_file = ROOT / "shape.json"
geometry = json.loads(shape_file.read_text()) if shape_file.exists() else {}
B, S, L = (geometry.get("batch", 48), geometry.get("sequence", 6), geometry.get("history", 262144))
if B < 1 or S < 1 or L < 512:
    raise ValueError("需要正的批量、序列长度和至少 512 个历史位置")
T, H, D, P = B * S, 64, 512, 128
COMPRESSOR_BATCH = 32
COMPRESSOR_TOKENS = COMPRESSOR_BATCH * S
COMPRESSOR_PAGE_ROWS = 64
# 每个请求为两倍压缩后的前缀和本次追加行预留完整的物理页。
COMPRESSOR_ROWS_PER_REQUEST = ((L // 2 + P - 1) // P + 1) * P
COMPRESSOR_POOL_ROWS = (COMPRESSOR_BATCH + 1) * COMPRESSOR_ROWS_PER_REQUEST


def save(name, value):
    value = value.detach().cpu().contiguous()
    value.view(torch.uint8).numpy().tofile(DATA / f"{name}.bin")
    (DATA / f"{name}.json").write_text(json.dumps([list(value.shape), str(value.dtype).split(".")[-1]]))


def read_layout(name):
    shape, dtype_name = json.loads((DATA / f"{name}.json").read_text())
    return shape, getattr(torch, dtype_name)


def open_data(name):
    shape, dtype = read_layout(name)
    path = DATA / f"{name}.bin"
    length = prod(shape) * torch.empty((), dtype=dtype).element_size()
    if path.stat().st_size != length:
        raise ValueError(f"{name} 数据长度与张量形状不匹配")
    # 私有映射允许两个执行器共享原始页池，当前进程回填滑窗时只复制写入页。
    return torch.from_file(str(path), shared=False, size=length, dtype=torch.uint8).view(dtype).reshape(shape)


def prelaunch_restore(case, primary_ptr, state_ptr=None):
    """只恢复子图对调用方可见的写入区域，恢复在计时开始前完成。"""
    memcpy = ctypes.CDLL("libascendcl.so").aclrtMemcpy
    memcpy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    memcpy.restype = ctypes.c_int
    chunks = []
    if case == "reuse":
        reference = open_data("window").reshape(-1, 544)
        for row in open_data("slots").reshape(B, S).long():
            start = row[0].item()
            if not torch.equal(row, torch.arange(start, start + S)):
                raise ValueError("滑窗恢复要求同一请求写入连续行")
            chunks.append((int(primary_ptr) + start * 544, reference[row].clone()))
    elif case == "cmp":
        for row in open_data("pubslots").reshape(COMPRESSOR_BATCH, S):
            valid = row[row >= 0]
            start = valid[0].item()
            if not torch.equal(valid, torch.arange(start, start + valid.numel())):
                raise ValueError("压缩缓存恢复要求同一请求写入连续行")
            chunks.append((int(primary_ptr) + start * 320, torch.zeros(len(valid), 320, dtype=torch.uint8)))
        chunks.append((int(state_ptr), open_data("state").clone()))
    else:
        raise ValueError(f"没有为 {case} 定义可恢复写入区域")

    def restore():
        for addr, data in chunks:
            size = data.numel() * data.element_size()
            code = memcpy(addr, size, data.data_ptr(), size, 1)
            if code:
                raise RuntimeError(f"aclrtMemcpy 恢复输入失败，返回码 {code}")

    return restore


def validation_score(actual, expected, case, key="output"):
    if actual.numel() != expected.numel():
        raise ValueError(f"{case}/{key} 输出元素数与参考结果不符")
    actual = actual.reshape(-1).float()
    expected = expected.reshape(-1).float()
    difference = (actual - expected).abs()
    limits = {
        "engram": (0.02, 0.02, 0.0),
        "swa": (0.003, 0.03, 0.0),
        "dual": (0.003, 0.03, 0.0),
        "epi": (0.01, 1 / 128, 0.005),
        "reuse": (0.01, 0.01, 0.01),
        "cmp": (0.001, 0.001, 0.005),
    }
    atol, rtol, allowed = (2e-5, 2e-4, 0.0) if key == "state" else limits[case]
    mismatches = int((difference > (atol + rtol * expected.abs())).sum())
    nonfinite = int((~(torch.isfinite(actual) & torch.isfinite(expected))).sum())
    return {
        "passed": nonfinite == 0 and mismatches <= allowed * actual.numel(),
        "max_abs": difference.max().item(),
        "mae": difference.mean().item(),
        "outside_count": mismatches,
        "elements": actual.numel(),
        "nonfinite": nonfinite,
        "atol": atol,
        "rtol": rtol,
        "allowed_fraction": allowed,
    }


def window_scores(allrows):
    slots = open_data("slots").long()
    initial = open_data("window").reshape(-1, 544)
    actual = allrows.reshape(-1, 544)
    expected = open_data("newkv")
    rows = actual[slots]
    payload = rows[:, :512].contiguous().view(torch.float8_e4m3fn).float()
    ref_payload = expected[:, :512].contiguous().view(torch.float8_e4m3fn).float()
    scales = rows[:, 512:].contiguous().view(torch.bfloat16).float()
    ref_scales = expected[:, 512:].contiguous().view(torch.bfloat16).float()
    bad_payload = int((~torch.isclose(payload, ref_payload, atol=2**-9, rtol=2**-3)).sum())
    bad_scales = int((~torch.isclose(scales, ref_scales, atol=0.0, rtol=2**-7)).sum())
    actual[slots] = initial[slots]
    try:
        untouched = torch.equal(actual, initial)
    finally:
        actual[slots] = rows
    return {
        "passed": bad_payload == 0 and bad_scales == 0 and untouched,
        "payload_outside": bad_payload,
        "scale_outside": bad_scales,
        "unwritten_equal": untouched,
        "changed_bytes_vs_golden": int((rows != expected).sum()),
    }
