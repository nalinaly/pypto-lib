# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import argparse
import csv
import json
import os
import re
from decimal import Decimal
from pathlib import Path
from statistics import mean


RECORDS = Path(__file__).resolve().parent / "records"
# 每次图重放的业务核数，额外的 MTE、事件和 ACLGraph 控制任务单独处理。
KERNEL_COUNT = {"epi": 2, "reuse": 1, "cmp": 2, "dual": 1, "swa": 1, "engram": 1}
SEGMENTS = ("A1", "B1", "B2", "A2")
READINGS = 5


def decimal_us(value):
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError(f"Invalid profiler time: {value}")
    return result


def kernel_name(symbol):
    # 去除 C++ 参数类型与生成器后缀，保留 profiler 记录的设备核名。
    prefix = re.match(r"_Z(\d+)", symbol)
    if prefix:
        symbol = symbol[prefix.end() : prefix.end() + int(prefix[1])]
    return symbol.split("_cbd_")[0]


def read_graph_replays(path, case):
    trace = json.loads(path.read_text())
    events = trace if isinstance(trace, list) else trace["traceEvents"]
    model_events = [
        event
        for event in events
        if event.get("ph") == "X" and event.get("args", {}).get("Model Id", 2**32 - 1) != 2**32 - 1
    ]
    starts = sorted(
        (event for event in model_events if event["name"] == "MODEL_EXECUTE"),
        key=lambda event: decimal_us(event["ts"]),
    )
    if len(starts) != READINGS:
        raise ValueError(f"{path}: expected {READINGS} MODEL_EXECUTE events, got {len(starts)}")
    replays = []
    for i, start in enumerate(starts):
        begin = decimal_us(start["ts"])
        end = decimal_us(starts[i + 1]["ts"]) if i + 1 < len(starts) else Decimal("Infinity")
        kernels = sorted(
            (
                event
                for event in model_events
                if event["pid"] == start["pid"]
                and event["args"]["Model Id"] == start["args"]["Model Id"]
                and event["args"].get("Task Type", "").startswith("KERNEL")
                and begin <= decimal_us(event["ts"]) < end
            ),
            key=lambda event: decimal_us(event["ts"]),
        )
        if len(kernels) != KERNEL_COUNT[case]:
            raise ValueError(
                f"{path}: replay {i + 1} has {len(kernels)} kernels, expected {KERNEL_COUNT[case]}"
            )
        first = decimal_us(kernels[0]["ts"])
        replays.append(
            [
                {
                    "kernel": kernel_name(event["name"]),
                    "start_us": str(decimal_us(event["ts"]) - first),
                    "duration_us": str(decimal_us(event["dur"])),
                }
                for event in kernels
            ]
        )
    return replays


def read_run(run, job):
    log_dir = run / "logs" / job
    device = int((log_dir / "device").read_text())
    cases = {}
    for case in KERNEL_COUNT:
        segments = {}
        for segment in SEGMENTS:
            side = segment[0]
            path = run / "results" / f"{segment}-{side}-{case}.json"
            if not path.is_file():
                continue
            result = json.loads(path.read_text())
            if result["device"] != device or result["case"] != case:
                raise ValueError(f"{path}: case or allocated device mismatch")
            record = {"validation": result["validation"]}
            if side == "A":
                text = (log_dir / f"{case}-{segment}.log").read_text()
                record["aicore_wall_ns"] = [
                    int(x)
                    for x in re.findall(
                        r"\bname=chip\.run\.runner_run\.aicore_wall ts=\d+ dur=(\d+)\b",
                        text,
                    )
                ]
            else:
                record["graph_replays"] = read_graph_replays(path.with_suffix(".trace.json"), case)
                record["replay_validation"] = result["replay_validation"]
            segments[segment] = record
        if segments or list(log_dir.glob(f"{case}-*.log")):
            cases[case] = segments
    if not any(cases.values()):
        raise ValueError(f"No segment result files found in {run / 'results'}")
    shape = run / "shape.json"
    return {"job": job, "device": device, "cases": cases, "shape": json.loads(shape.read_text()) if shape.exists() else {}}


def timed_readings(record, case, segment):
    if segment[0] == "A":
        wall = record["aicore_wall_ns"]
        if len(wall) != READINGS + 1 or any(ns <= 0 for ns in wall):
            raise ValueError(
                f"{case} {segment}: expected one validation launch and {READINGS} timed launches"
            )
        return [Decimal(ns) / 1000 for ns in wall[1:]]
    replays = record["graph_replays"]
    if len(replays) != READINGS:
        raise ValueError(f"{case} {segment}: expected {READINGS} profiler replays")
    spans = []
    for kernels in replays:
        if len(kernels) != KERNEL_COUNT[case]:
            raise ValueError(f"{case} {segment}: incomplete kernel trace")
        starts = [decimal_us(event["start_us"]) for event in kernels]
        durations = [decimal_us(event["duration_us"]) for event in kernels]
        if min(starts) != 0 or min(durations) <= 0:
            raise ValueError(f"{case} {segment}: invalid kernel interval")
        spans.append(max(start + duration for start, duration in zip(starts, durations)))
    return spans


def validation_notes(value, path=""):
    notes = []
    if isinstance(value, dict):
        if value.get("passed") is False or value.get("nonfinite", 0) > 0:
            notes.append(path)
        if "cache_byte_match" in value and value["cache_byte_match"] < 1:
            notes.append(path + ".cache_byte_match")
        for key, item in value.items():
            if isinstance(item, dict):
                notes.extend(validation_notes(item, f"{path}.{key}"))
    return notes


def summarize(run):
    samples = []
    table = {}
    for case, segments in run["cases"].items():
        missing = [key for key in SEGMENTS if key not in segments]
        if missing:
            table[case] = {"missing_segments": missing}
            continue
        readings = {seg: timed_readings(segments[seg], case, seg) for seg in SEGMENTS}
        a = mean(readings["A1"] + readings["A2"])
        b = mean(readings["B1"] + readings["B2"])
        table[case] = {
            "validation_exceptions": [
                item
                for seg in SEGMENTS
                for key in ("validation", "replay_validation")
                for item in validation_notes(segments[seg].get(key), f"{seg}.{key}")
            ],
            "segment_mean_us": {s: float(mean(readings[s])) for s in SEGMENTS},
            "pypto_us": float(a),
            "dsl_us": float(b),
            "change_pct": float(100 * (b / a - 1)),
        }
        for segment, values in readings.items():
            for index, elapsed in enumerate(values, start=1):
                samples.append(
                    [case, 32 if case == "cmp" else run.get("shape", {}).get("batch", 48),
                     "" if case == "engram" else run.get("shape", {}).get("history", 262144), segment, index, elapsed.normalize()]
                )
    return table, samples


def main():
    parser = argparse.ArgumentParser(description="复算 A5 ABBA 的设备时间。")
    parser.add_argument("--run", type=Path, help="新任务输出目录，和 --job 一起使用，也可以通过 RUN 指定")
    parser.add_argument("--job", help="RUN/logs 下的任务编号")
    parser.add_argument("--output", type=Path, help="写出 samples.csv、summary.json 和 segments.json 的目录")
    parser.add_argument("--records", type=Path, default=RECORDS / "segments.json", help="从归档的分段 JSON 复算")
    args = parser.parse_args()
    if args.run is not None and not args.job:
        parser.error("--run requires --job")
    run_path = args.run or (Path(os.environ["RUN"]) if args.job and os.environ.get("RUN") else None)
    if args.job and run_path is None:
        parser.error("--job requires --run or RUN")
    run = read_run(run_path, args.job) if args.job else json.loads(args.records.read_text())
    table, samples = summarize(run)
    print(f"{run['job']}  device={run['device']}  us")
    print(f"{'case':8s} {'A1':>9} {'B1':>9} {'B2':>9} {'A2':>9} {'PyPTO':>9} {'DSL':>9} {'change':>9}")
    for case, row in table.items():
        if "missing_segments" in row:
            print(f"{case:8s} incomplete ({', '.join(row['missing_segments'])})")
            continue
        columns = [row["segment_mean_us"][s] for s in SEGMENTS] + [row["pypto_us"], row["dsl_us"]]
        note = "  " + ", ".join(row["validation_exceptions"]) if row["validation_exceptions"] else ""
        print(f"{case:8s} " + " ".join(f"{v:9.2f}" for v in columns) + f" {row['change_pct']:+8.2f}%{note}")
    if args.output:
        args.output.mkdir(exist_ok=True, parents=True)
        with (args.output / "samples.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(
                ["case", "batch", "history_tokens_per_request", "segment", "reading", "device_us"]
            )
            writer.writerows(samples)
        (args.output / "summary.json").write_text(json.dumps(table, indent=2) + "\n")
        (args.output / "segments.json").write_text(json.dumps(run, indent=2) + "\n")


if __name__ == "__main__":
    main()
