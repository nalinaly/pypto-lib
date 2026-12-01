# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""生成可逐行验证 TopK 和候选块的 MXFP4 分页索引数据。"""

import os
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ["INDEX_RUN"])
B = int(os.getenv("INDEX_BATCH", "48"))
S = int(os.getenv("INDEX_STEP", "6"))
PREFIX = int(os.getenv("INDEX_HISTORY", "262144"))
PAGE = 128
PAGES = (PREFIX + S + PAGE - 1) // PAGE
T = B * S
POOL = 2048
TOPK = 512
NAMES = "query query_scale raw_weights key key_scale table request_ids lengths physical pool_ids pool_counts".split()


def shapes():
    return (
        (T, 2048),
        (T, 128),
        (T, 32),
        (PAGES * B, PAGE, 1, 64),
        (PAGES * B, PAGE, 1, 4),
        (B, PAGES),
        (T,),
        (T,),
        (T, TOPK),
        (T, POOL),
        (T,),
    )


def load():
    f = torch.load(ROOT / "fixture.pt", weights_only=True)
    if tuple(f["table"].shape) != (B, PAGES) or int(f["lengths"][0]) != PREFIX + 1:
        raise ValueError("样本规格与运行参数不一致")
    return f


def cache(f):
    codes = f["codes"].long()
    return (f["dictionary"][codes].view(-1, PAGE, 1, 64), f["dict_scales"][codes].view(-1, PAGE, 1, 4))


def prepare():
    from quant import dequantize_mxfp4_cache

    # 复用随机键字典可精确算出每一行的 CPU 参考；设备仍扫描实际分配的完整 K 缓存。
    generator = torch.Generator().manual_seed(20261201)

    def u8(shape, low=0, high=256):
        return torch.randint(low, high, shape, dtype=torch.uint8, generator=generator)

    n = 8192
    f = {
        "query": u8((T, 2048)),
        "query_scale": u8((T, 128), 125, 129),
        "raw_weights": torch.randn((T, 32), generator=generator).bfloat16(),
        "dictionary": u8((n, 64)),
        "dict_scales": u8((n, 4), 125, 129),
        "codes": torch.randint(n, (B * PAGES, PAGE), dtype=torch.int16, generator=generator),
        "table": torch.randperm(B * PAGES, generator=generator).reshape(B, PAGES).int(),
        "request_ids": torch.arange(B, dtype=torch.int32).repeat_interleave(S),
        "lengths": torch.arange(PREFIX + 1, PREFIX + S + 1, dtype=torch.int32).repeat(B),
    }
    q = dequantize_mxfp4_cache(f["query"].reshape(T, 32, 64), f["query_scale"].reshape(T, 32, 4), 32, "e8m0")
    keys = dequantize_mxfp4_cache(f["dictionary"], f["dict_scales"], 32, "e8m0")
    weights = (f["raw_weights"].float() / 64).bfloat16()
    scores = torch.empty((T, n), dtype=torch.bfloat16)
    pool = torch.full((T, POOL), -1, dtype=torch.int32)
    counts = torch.zeros(T, dtype=torch.int32)
    for row in range(T):
        dots = (q[row] @ keys.T).bfloat16().relu()
        acc = torch.zeros(n, dtype=torch.bfloat16)
        for head in range(32):
            acc = (dots[head].double() * weights[row, head].double() + acc.double()).bfloat16()
        scores[row] = acc
        logical = logical_scores(f, row, acc)
        blocks = block_scores(logical)
        k = min(POOL, len(blocks))
        # 固定分数相同的候选块选择，使两套 reindex 获得同一份有效输入。
        pool[row, :k] = torch.from_numpy(np.sort(np.argsort(-blocks, kind="stable")[:k]).astype("int32"))
        counts[row] = k
    f.update(scores=scores, pool_ids=pool, pool_counts=counts)
    torch.save(f, ROOT / "fixture.pt")


def logical_scores(f, row, scores):
    codes = f["codes"][f["table"][row // S].long()].view(-1)[: int(f["lengths"][row])]
    return scores.float().numpy()[codes.numpy()]


def block_scores(scores):
    padded = np.pad(scores, (0, -len(scores) % 8), constant_values=-np.inf)
    blocks = padded.reshape(-1, 8).max(axis=1)
    blocks[-1] = np.inf
    return blocks


def correct_topk(indices, scores, count):
    if (
        len(indices) != count
        or len(set(indices.tolist())) != count
        or min(indices) < 0
        or max(indices) >= len(scores)
    ):
        return False
    cutoff = np.partition(scores, -count)[-count]
    selected = scores[indices]
    return bool(np.min(selected) >= cutoff and (selected > cutoff).sum() == (scores > cutoff).sum())


def validate(f, case, selected, pool, counts, physical=False):
    selected = selected.int().view(T, TOPK).numpy()
    inverse = np.argsort(f["table"].numpy().ravel())
    bad_rows, bad_pools = [], []
    sorted_candidate_rows = 0
    for row in range(T):
        ids = selected[row]
        if physical:
            if min(ids) < 0 or max(ids) >= B * PAGES * PAGE:
                bad_rows.append(row)
                continue
            pages = inverse[ids // PAGE]
            if np.any(pages // PAGES != row // S):
                bad_rows.append(row)
                continue
            ids = (pages % PAGES) * PAGE + ids % PAGE
        scores = logical_scores(f, row, f["scores"][row])
        if case == "qsli":
            allowed = np.zeros((len(scores) + 7) // 8, dtype=bool)
            allowed[f["pool_ids"][row, : int(f["pool_counts"][row])].numpy()] = True
            scores[~np.repeat(allowed, 8)[: len(scores)]] = -np.inf
        if not correct_topk(ids, scores, TOPK):
            bad_rows.append(row)
        if case == "qli":
            block = block_scores(scores)
            k = min(POOL, len(block))
            got = pool.view(T, -1)[row, :k].numpy()
            sorted_candidate_rows += int(np.all(np.diff(got) > 0))
            if int(counts.view(-1)[row]) != k or not correct_topk(got, block, k):
                bad_pools.append(row)
    return {
        "rows": T,
        "invalid_topk": bad_rows,
        "invalid_candidates": bad_pools,
        "sorted_candidate_rows": sorted_candidate_rows if case == "qli" else None,
        "passed": not (bad_rows or bad_pools),
    }


if __name__ == "__main__":
    prepare()
