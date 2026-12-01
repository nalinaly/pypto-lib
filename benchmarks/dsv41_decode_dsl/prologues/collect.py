# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import argparse
import json
import re
from decimal import Decimal
from pathlib import Path
from statistics import mean
from shared import ROOT


def dsl_readings(path, case):
    data = json.loads(path.read_text())
    rows = data if isinstance(data, list) else data["traceEvents"]
    events = [
        e for e in rows if e.get("ph") == "X" and e.get("args", {}).get("Model Id", 2**32 - 1) != 2**32 - 1
    ]
    starts = sorted((e for e in events if e["name"] == "MODEL_EXECUTE"), key=lambda e: Decimal(str(e["ts"])))
    if len(starts) != 5:
        raise ValueError(f"{path} 缺少完整的五次重放")
    replays = []
    for i, start in enumerate(starts):
        begin = Decimal(str(start["ts"]))
        end = Decimal(str(starts[i + 1]["ts"])) if i + 1 < len(starts) else Decimal("Infinity")
        group = sorted(
            (
                e
                for e in events
                if e["pid"] == start["pid"]
                and e["args"]["Model Id"] == start["args"]["Model Id"]
                and e["args"].get("Task Type", "").startswith("KERNEL")
                and begin <= Decimal(str(e["ts"])) < end
            ),
            key=lambda e: Decimal(str(e["ts"])),
        )
        if len(group) != {"k": 2, "qw": 1, "attn": 1}[case]:
            raise ValueError(f"{case} 第 {i + 1} 次重放的业务核数异常")
        origin = Decimal(str(group[0]["ts"]))
        parts = []
        for e in group:
            symbol = e["name"]
            match = re.match(r"_Z(\d+)", symbol)
            if match:
                symbol = symbol[match.end() : match.end() + int(match[1])]
            parts.append(
                dict(
                    kernel=symbol.split("_cbd_")[0],
                    offset_us=float(Decimal(str(e["ts"])) - origin),
                    duration_us=float(e["dur"]),
                )
            )
        replays.append(parts)
    return replays


def collect(case, job, dest):
    segments = {}
    device = None
    for label in ["A1", "B1", "B2", "A2"]:
        log = (ROOT / "logs" / job / f"{case}-{label}.log").read_text()
        raw = json.loads(next(row for row in log.splitlines() if row.startswith('{"device":')))
        if device is None:
            device = raw["device"]
        if device != raw["device"] or raw["segment"] != label or raw["case"] != case:
            raise ValueError("分段归属异常")
        if not all(x["passed"] for x in raw.get("native_validation", raw["validation"]).values()):
            raise ValueError("实现自身参考校验未通过")
        seg = {"validation": raw["validation"]}
        if "native_validation" in raw:
            seg["native_validation"] = raw["native_validation"]
        if label.startswith("A"):
            ns = [
                int(x)
                for x in re.findall(r"\bname=chip\.run\.runner_run\.aicore_wall ts=\d+ dur=(\d+)\b", log)
            ]
            if len(ns) != 6:
                raise ValueError("应包含一次预热和五次正式调用")
            seg["aicore_wall_ns"] = ns[1:]
            us = [n / 1000 for n in ns[1:]]
        else:
            trace = ROOT / "results" / f"{label}-{case}.trace.json"
            seg["graph_replays"] = dsl_readings(trace, case)
            us = [max(x["offset_us"] + x["duration_us"] for x in replay) for replay in seg["graph_replays"]]
        seg["readings_us"] = us
        seg["mean_us"] = mean(us)
        segments[label] = seg
    equivalent = all(v["passed"] for seg in segments.values() for v in seg["validation"].values())
    a = mean(segments["A1"]["readings_us"] + segments["A2"]["readings_us"])
    b = mean(segments["B1"]["readings_us"] + segments["B2"]["readings_us"])
    output = dict(
        case=case,
        job=job,
        device=device,
        B=48,
        S=6,
        T=288,
        kv_cache_len=262144,
        segments=segments,
        common_reference_passed=equivalent,
        baseline_mean_us=a,
        candidate_mean_us=b,
        change_pct=100 * (b / a - 1),
    )
    dest.mkdir(exist_ok=True, parents=True)
    (dest / (case + ".json")).write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    print(
        case,
        device,
        equivalent,
        *(round(segments[l]["mean_us"], 3) for l in segments),
        round(a, 3),
        round(b, 3),
        round(output["change_pct"], 2),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=("k", "qw", "attn"))
    parser.add_argument("job")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    collect(args.case, args.job, args.out)
