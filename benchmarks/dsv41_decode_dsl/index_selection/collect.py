# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""提取相同设备上 A5/B5/B5/A5 的设备读数，并保留逐段的输出校验记录。"""

import json
import re
import statistics
import sys
from decimal import Decimal

from fixture import ROOT


def kernel_durations(path, case):
    trace = json.loads(path.read_text())
    events = trace if isinstance(trace, list) else trace["traceEvents"]
    events = [
        e for e in events if e.get("ph") == "X" and e.get("args", {}).get("Model Id", 2**32 - 1) != 2**32 - 1
    ]
    starts = sorted((e for e in events if e["name"] == "MODEL_EXECUTE"), key=lambda e: Decimal(str(e["ts"])))
    if len(starts) != 5:
        raise ValueError(f"{path} 的图重放次数为 {len(starts)}")
    name = "QuantSparseLightning" if case == "qsli" else "Quant_lightning_indexer"
    values = []
    for i, start in enumerate(starts):
        begin = Decimal(str(start["ts"]))
        end = Decimal(str(starts[i + 1]["ts"])) if i + 1 < len(starts) else Decimal("Infinity")
        kernels = [
            e
            for e in events
            if e["pid"] == start["pid"]
            and e["args"]["Model Id"] == start["args"]["Model Id"]
            and e["args"].get("Task Type", "").startswith("KERNEL")
            and begin <= Decimal(str(e["ts"])) < end
        ]
        if len(kernels) != 1 or name not in kernels[0]["name"]:
            raise ValueError(f"{path} 的第 {i + 1} 次图重放包含意外设备核 {kernels}")
        values.append(float(kernels[0]["dur"]))
    return values


def collect(case):
    segments = {}
    devices, jobs = set(), set()
    for segment in ("A1", "B1", "B2", "A2"):
        path = ROOT / f"{case}-{segment}.json"
        data = json.loads(path.read_text())
        devices.add(data["device"])
        jobs.add(data["task"])
        if data["case"] != case or data["segment"] != segment or not data["validation"]["passed"]:
            raise ValueError(f"{path} 未通过本段校验")
        if segment.startswith("A"):
            log = (ROOT / "logs" / f"{data['task']}-{case}-{segment}").read_text()
            ns = re.findall(r"\bname=chip\.run\.runner_run\.aicore_wall ts=\d+ dur=(\d+)\b", log)
            if len(ns) != 6:
                raise ValueError(f"{segment} 期望一次预热和五次正式读数")
            samples = [int(x) / 1000 for x in ns[1:]]
        else:
            samples = kernel_durations(path.with_suffix(".trace.json"), case)
        if len(samples) != 5 or min(samples) <= 0:
            raise ValueError(samples)
        segments[segment] = dict(
            device_us=samples, mean_us=statistics.mean(samples), validation=data["validation"]
        )
    if len(devices) != 1 or len(jobs) != 1:
        raise ValueError("各段需要同一次单卡分配")
    a = statistics.mean(segments["A1"]["device_us"] + segments["A2"]["device_us"])
    b = statistics.mean(segments["B1"]["device_us"] + segments["B2"]["device_us"])
    result = dict(
        case=case,
        device=devices.pop(),
        task=jobs.pop(),
        segments=segments,
        a_mean_us=a,
        b_mean_us=b,
        change_percent=100 * (b / a - 1),
    )
    out = ROOT / f"{case}-results.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    collect(sys.argv[1])
