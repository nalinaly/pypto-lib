# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""从四类基准的紧凑记录复算全部 DSV4.1 算子的设备时间。"""

import json
from pathlib import Path
from statistics import mean

from report import SEGMENTS, timed_readings

DIRECTORY = Path(__file__).resolve().parent


def load(relative_path):
    return json.loads((DIRECTORY / relative_path).read_text())


def observations(record, name):
    for segment in SEGMENTS:
        row = record["segments"][segment]
        if "readings_us" in row:
            values = row["readings_us"]
        elif "device_us" in row:
            values = row["device_us"]
        elif "device_replays" in row:
            if any(replay["kernel_count"] != 1 for replay in row["device_replays"]):
                raise ValueError(f"{name} 的设备重放含额外业务核")
            values = [replay["span_us"] for replay in row["device_replays"]]
        elif "aicore_wall_ns" in row:
            values = [ns / 1000 for ns in row["aicore_wall_ns"]]
        else:
            raise ValueError(f"无法识别 {name} / {segment} 的计时记录")
        yield list(values)


def cases():
    for case, name, batch, notes, source in (
        ("swa", "mixed_quant_sparse_flash_mla · SWA", 48, "attention 输出通过", "records"),
        ("dual", "mixed_quant_sparse_flash_mla · 双路", 48, "attention 输出通过", "records"),
        ("epi", "attn_epilogue + HC post", 48, "更新后的 residual 通过", "records"),
        ("cmp", "mega_compressor + 缓存发布", 32, "A 的缓存差 1 字节", "records"),
        ("reuse", "mega_mla", 1, "单位方差历史 KV 通过", "records/mega_mla_b1"),
        ("engram", "engram_gate", 48, "残差门输出通过", "records/engram"),
    ):
        rec = load(source + "/segments.json")
        segments = rec["cases"][case]
        yield name, batch, rec["device"], notes, [
            list(map(float, timed_readings(segments[s], case, s))) for s in SEGMENTS
        ]

    for tag, name, notes in (
        ("qw", "indexer_prologue_qw", "Q、scale、权重通过"),
        ("k", "indexer_prologue_k", "诊断：FP4 半值舍入不同"),
        ("attn", "attn_prologue", "诊断：Q 和 KV 超共同阈值"),
    ):
        rec = load(f"prologues/records/{tag}.json")
        yield name, rec["B"], rec["device"], notes, list(observations(rec, name))

    for tag, name in (("qli", "quant_lightning_indexer"), ("qsli", "quant_sparse_lightning_indexer")):
        rec = load(f"index_selection/{tag}-results.json")
        notes = "Top512、候选集合通过" if tag == "qli" else "候选重选 Top512 通过"
        yield name, 48, rec["device"], notes, list(observations(rec, name))

    index = load("mega_index/records.json")
    for case, name, batch in (("full", "mega_full_index", 4), ("reindex", "mega_reindex", 48)):
        rec = index[case]
        notes = "候选集合、计数、K 缓存通过" if case == "full" else "Top512 通过"
        yield name, batch, rec["device"], notes, list(observations(rec, name))


def main():
    print("| 算子或实测子图 | B | 卡 | A1 | B1 | B2 | A2 | PyPTO | DSL | DSL 耗时变化 | 校验边界 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for name, batch, device, note, samples in cases():
        if len(samples) != 4 or any(len(values) != 5 or min(values) <= 0 for values in samples):
            raise ValueError(f"{name} 缺少有效的四段设备读数")
        a = mean(samples[0] + samples[3])
        b = mean(samples[1] + samples[2])
        means = " | ".join(f"{mean(values):.2f}" for values in samples)
        print(f"| {name} | {batch} | {device} | {means} | {a:.2f} | {b:.2f} | {100*(b/a-1):+.2f}% | {note} |")


if __name__ == "__main__":
    main()
