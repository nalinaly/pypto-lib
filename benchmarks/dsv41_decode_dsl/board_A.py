# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import argparse
import ctypes
import json
import os
import re
import time

import torch

from pypto.ir import CompiledProgram
from pypto.runtime import ChipWorker, RunConfig
from diagnose_cmp import republish
from pypto_cases import CASES, host_input, signature
from shared import ROOT, open_data, prelaunch_restore, validation_score, window_scores


def validate(case, worker, handles, destination):
    def download(name):
        buffer = handles[name]
        host = torch.empty(buffer.shape, dtype=buffer.dtype)
        worker.copy_from(host.data_ptr(), buffer.data_ptr, buffer.nbytes)
        return host

    checks = {}
    if case == "cmp":
        published = open_data("pubslots") >= 0
        latent = download("latent")
        checks["latent"] = validation_score(latent[published], open_data("cmp_ref")[published], case)
        checks["state"] = validation_score(download("state"), open_data("state_ref"), case, "state")
        actual = download("compressed").reshape(-1, 320)[open_data("pubslots")[published].long()]
        expected = open_data("cmp_rows")
        torch.save(actual, destination / "A-cmp-written-rows.pt")
        torch.save(latent, destination / "A-cmp-latent.pt")
        checks["cache_byte_match"] = (actual == expected).float().mean().item()
        mismatches = int((actual != expected).sum())
        checks["cache_exact"] = {
            "passed": mismatches == 0,
            "mismatches": mismatches,
            "total_bytes": actual.numel(),
        }
        if mismatches:
            republished = republish(latent, published)
            encoder_mismatches = int((actual != republished).sum())
            checks["from_device_latent"] = {
                "passed": encoder_mismatches == 0,
                "mismatches": encoder_mismatches,
            }
    else:
        reference = {"swa": "swa_ref", "dual": "dual_ref", "epi": "epi_ref", "reuse": "dual_ref", "engram": "gate_ref"}[case]
        checks["output"] = validation_score(download("output"), open_data(reference), case)
        if case == "reuse":
            checks["window"] = window_scores(download("window"))
    return checks


def run_segment(case, rounds, label):
    allocation = os.environ["TASK_DEVICE"]
    if not re.fullmatch(r"[0-9]+", allocation):
        raise ValueError(f"期望一张自动分配的设备，TASK_DEVICE={allocation!r}")
    device = int(allocation)
    program = CompiledProgram.from_dir((ROOT / f"{case}.path").read_text().strip(), platform="a5")
    runtime = (ROOT / f"{case}.runtime").read_text().strip()
    if runtime != "host_build_graph":
        raise ValueError(f"期望 A5 HBG，实际为 {runtime}")
    destination = ROOT / "results"
    destination.mkdir(parents=True, exist_ok=True)
    config = RunConfig(platform="a5", device_id=device)
    _, inputs, scalars = signature(case)
    print(f"A {case} TASK_DEVICE={device} {runtime}", flush=True)
    with ChipWorker(config=config, runtime=runtime) as worker:
        arguments = []
        handles = {}
        for name, key in inputs:
            host = host_input(case, key)
            handle = worker.alloc_tensor(host.shape, host.dtype)
            worker.copy_to(handle.data_ptr, host.data_ptr(), handle.nbytes)
            arguments.append(handle)
            handles[name] = handle
        arguments.extend(ctypes.c_int32(value) for _, value in scalars)
        restore = None
        if case == "reuse":
            restore = prelaunch_restore(case, handles["window"].data_ptr)
        elif case == "cmp":
            restore = prelaunch_restore(case, handles["compressed"].data_ptr, handles["state"].data_ptr)
        with worker.register(program) as invoke:
            invoke(*arguments, config=config)
            checks = validate(case, worker, handles, destination)
            print(f"validation {checks}", flush=True)
            # 精确字节比较单独归档。仅当前级 latent 通过数值校验且其编码可解释差异时保留性能读数。
            numeric_ok = all(
                value["passed"]
                for name, value in checks.items()
                if isinstance(value, dict) and name != "cache_exact"
            )
            samples = []
            if numeric_ok:
                for _ in range(rounds):
                    if restore is not None:
                        restore()
                    start = time.perf_counter_ns()
                    invoke(*arguments, config=config)
                    samples.append((time.perf_counter_ns() - start) / 1000)
            result = {"device": device, "case": case, "validation": checks, "host_synchronous_us": samples}
            (destination / f"{label}-A-{case}.json").write_text(json.dumps(result, indent=2))
            if not numeric_ok:
                raise RuntimeError(f"{case} 数值校验失败，详见 {label}-A-{case}.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=CASES)
    parser.add_argument("rounds", type=int)
    parser.add_argument("label")
    args = parser.parse_args()
    if args.rounds < 0:
        parser.error("轮数必须为非负数")
    run_segment(args.case, args.rounds, args.label)
