# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""汇总实测的同卡四段读数，也可使用仓库内的 records.json 离线回放。"""

import argparse
import json
import re
from pathlib import Path
from statistics import mean

SEGMENTS = ("A1", "B1", "B2", "A2")
CASES = ("full", "reindex")
LOCAL = Path(__file__).resolve().parent


def collect(case, job):
    device = int((job / "logs" / "device").read_text())
    record = {"case": case, "device": device, "job": job.name, "segments": {}}
    for seg in SEGMENTS:
        item = json.loads((job / "results" / f"{case}-{seg}.json").read_text())
        if (item["device"], item["job"], item["case"], item["segment"]) != (device, job.name, case, seg):
            raise ValueError(f"{case}-{seg} 设备、任务或分段不匹配")
        if not item["validation"]["passed"] or not item["replay_validation"]["passed"]:
            raise ValueError(f"{case}-{seg} 精度未通过")
        out = {"validation": item["validation"], "replay_validation": item["replay_validation"]}
        if seg.startswith("A"):
            raw = (job / "logs" / f"{case}-{seg}").read_text()
            wall = re.findall(r"\bname=chip\.run\.runner_run\.aicore_wall ts=\d+ dur=(\d+)\b", raw)
            if len(wall) != 6:
                raise ValueError(f"{case}-{seg} 需要一次预热、五次实测，实际 {len(wall)} 次")
            out["aicore_wall_ns"] = list(map(int, wall[1:]))
        else:
            out["device_replays"] = item["device_replays"]
        record["segments"][seg] = out
    return record


def table(record):
    print("| 用例 | 实际卡号 | A1 µs | B1 µs | B2 µs | A2 µs | PyPTO µs | DSL µs | DSL / PyPTO − 1 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for case in CASES:
        item = record[case]
        readings = {}
        for seg in SEGMENTS:
            row = item["segments"][seg]
            if seg.startswith("A"):
                values = [value / 1000 for value in row["aicore_wall_ns"]]
            else:
                if any(replay["kernel_count"] != 1 for replay in row["device_replays"]):
                    raise ValueError(f"{case}-{seg} 正式 trace 的融合核计数变化")
                values = [replay["span_us"] for replay in row["device_replays"]]
            if len(values) != 5 or min(values) <= 0:
                raise ValueError(f"{case}-{seg} 需要五次有效设备读数")
            readings[seg] = values
        a = mean(readings["A1"] + readings["A2"])
        b = mean(readings["B1"] + readings["B2"])
        cells = " | ".join(f"{mean(readings[seg]):.3f}" for seg in SEGMENTS)
        print(f"| {case} | {item['device']} | {cells} | {a:.3f} | {b:.3f} | {(b / a - 1) * 100:+.2f}% |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-job", type=Path, help="L20 同卡四段作业目录")
    parser.add_argument("--reindex-job", type=Path, help="reindex 同卡四段作业目录")
    parser.add_argument("--output", type=Path, help="将新采集的紧凑记录另存为 JSON")
    args = parser.parse_args()
    if args.full_job and args.reindex_job:
        records = {case: collect(case, path) for case, path in zip(CASES, (args.full_job, args.reindex_job))}
    elif args.full_job or args.reindex_job:
        parser.error("从新作业汇总时需要提供两个作业目录")
    else:
        records = json.loads((LOCAL / "records.json").read_text())
    table(records)
    if args.output:
        args.output.write_text(json.dumps(records, indent=2) + "\n")
