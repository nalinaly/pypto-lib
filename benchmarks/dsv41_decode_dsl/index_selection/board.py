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

from fixture import B, NAMES, PAGE, PAGES, POOL, PREFIX, ROOT, S, T, TOPK, cache, load, validate


def output(case, label, validation, samples):
    result = {
        "task": os.environ["TASKQUEUE_TASK_ID"],
        "device": int(os.environ["TASK_DEVICE"]),
        "case": case,
        "segment": label,
        "validation": validation,
        "host_sync_us": samples,
    }
    (ROOT / f"{case}-{label}.json").write_text(json.dumps(result, indent=2))
    print("检查", {k: (len(v) if isinstance(v, list) else v) for k, v in validation.items()}, flush=True)
    if not validation["passed"]:
        raise ValueError(f"{case}/{label} 输出未通过校验")


def pypto_run(case, label, fixture, device, rounds):
    from pypto.ir import CompiledProgram
    from pypto.runtime import ChipWorker, RunConfig

    f = fixture.copy()
    f["key"], f["key_scale"] = cache(fixture)
    f["key_scale"] = f["key_scale"].view(torch.float8_e8m0fnu)
    f["query_scale"] = f["query_scale"].view(torch.float8_e8m0fnu)
    f["physical"] = torch.full((T, TOPK), -1, dtype=torch.int32)
    if case == "qli":
        f["pool_ids"] = torch.full((T, POOL), -1, dtype=torch.int32)
        f["pool_counts"] = torch.full((T,), -1, dtype=torch.int32)
    config = RunConfig(platform="a5", device_id=device)
    program = CompiledProgram.from_dir((ROOT / f"{case}.path").read_text().strip(), platform="a5")
    with ChipWorker(config=config, runtime="host_build_graph") as worker:
        handles = {}
        for name in NAMES:
            host = f[name]
            dev = worker.alloc_tensor(host.shape, host.dtype)
            worker.copy_to(dev.data_ptr, host.data_ptr(), dev.nbytes)
            handles[name] = dev
        args = [*handles.values(), ctypes.c_int32(T)]
        with worker.register(program) as fn:
            fn(*args, config=config)
            samples = []
            for _ in range(rounds):
                start = time.perf_counter_ns()
                fn(*args, config=config)
                samples.append((time.perf_counter_ns() - start) / 1000)
            for name in ["physical", "pool_ids", "pool_counts"][: 3 if case == "qli" else 1]:
                dev = handles[name]
                worker.copy_from(f[name].data_ptr(), dev.data_ptr, dev.nbytes)
    result = validate(fixture, case, f["physical"], f["pool_ids"], f["pool_counts"], physical=True)
    if not result["passed"]:
        torch.save(
            {k: f[k] for k in ("physical", "pool_ids", "pool_counts")}, ROOT / f"{case}-{label}-failed.pt"
        )
    output(case, label, result, samples)


def dsl_run(case, label, f, device, rounds):
    import torch_npu  # noqa: F401  注册 torch.npu 后端。

    from compat import modules

    torch.npu.set_device(device)
    operator, metadata = modules(case)
    key, kscale = cache(f)
    q = f["query"].view(T, 32, 64).npu()
    qscale = f["query_scale"].view(T, 32, 2, 2).npu()
    weights = (f["raw_weights"].float() / 64).npu()
    cu = (torch.arange(B + 1, dtype=torch.int32) * S).npu()
    used_q = torch.full((B,), S, dtype=torch.int32).npu()
    used_k = torch.full((B,), PREFIX + S, dtype=torch.int32).npu()
    table = f["table"].npu()
    shared = dict(
        cu_seqlens_q=cu,
        seqused_q=used_q,
        seqused_k=used_k,
        max_seqlen_q=S,
        mask_mode=3,
        cmp_ratio=1,
        layout_q="TND",
        layout_k="PA_BBND",
        topk=TOPK,
        candidate_block_size=8,
    )
    meta = dict(shared, max_seqlen_k=PREFIX + S, num_heads_q=32, num_heads_k=1, head_dim=128)
    if case == "qli":
        md = metadata(**meta, candidate_topk_blocks=POOL)
        args = (q, key.npu(), weights, qscale, kscale.view(B * PAGES, PAGE, 1, 2, 2).npu())
        shared["candidate_topk_blocks"] = POOL
    else:
        ids, counts = f["pool_ids"][:, None, :].npu(), f["pool_counts"][:, None].npu()
        md = metadata(counts, **meta, quant_mode=1)
        packed = torch.cat((key.reshape(-1, PAGE // 8, 512), kscale.reshape(-1, PAGE // 8, 32)), dim=2)
        args = q, packed.npu(), weights, qscale, ids, counts
    kwargs = dict(shared, quant_mode=1, block_table=table, metadata=md)
    print("运行", case, flush=True)
    result = operator(*args, **kwargs)
    torch.npu.synchronize()
    samples = []
    if rounds:
        from torch_npu.profiler import ProfilerActivity, profile

        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            result = operator(*args, **kwargs)
        graph.replay()
        torch.npu.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.NPU]) as prof:
            for _ in range(rounds):
                start = time.perf_counter_ns()
                graph.replay()
                torch.npu.synchronize()
                samples.append((time.perf_counter_ns() - start) / 1000)
        prof.export_chrome_trace(str(ROOT / f"{case}-{label}.trace.json"))
    idx = result[0].cpu()
    pool, counts = (result[2].cpu(), result[3].cpu()) if case == "qli" else (None, None)
    check = validate(f, case, idx, pool, counts)
    if not check["passed"]:
        torch.save({"logical": idx, "pool": pool, "counts": counts}, ROOT / f"{case}-{label}-failed.pt")
    output(case, label, check, samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=("qli", "qsli"))
    parser.add_argument("label")
    parser.add_argument("rounds", type=int)
    a = parser.parse_args()
    allocation = os.environ["TASK_DEVICE"]
    if not re.fullmatch(r"[0-9]+", allocation):
        raise ValueError(allocation)
    print(f"TASK_DEVICE={allocation}", flush=True)
    (pypto_run if a.label[0] == "A" else dsl_run)(a.case, a.label, load(), int(allocation), a.rounds)
