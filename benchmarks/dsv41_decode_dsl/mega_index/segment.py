# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""运行单个分段，按同一组逻辑输入验证索引、候选池和完整缓存。"""

import ctypes
import json
import os
import re
import sys
import time

import torch
from fixture import BATCH, HISTORY, NAMES, PAGE, PAGES, RUN, S, input_tensor, validate, validate_cache


def run_a(case, device):
    from pypto.ir import CompiledProgram
    from pypto.runtime import ChipWorker, RunConfig

    program = CompiledProgram.from_dir((RUN / f"{case}.path").read_text().strip(), platform="a5")
    cfg = RunConfig(platform="a5", device_id=device)
    with ChipWorker(config=cfg, runtime="host_build_graph") as worker:
        handles = {}
        for name in NAMES[case]:
            value = input_tensor(case, name)
            h = worker.alloc_tensor(value.shape, value.dtype)
            worker.copy_to(h.data_ptr, value.data_ptr(), h.nbytes)
            handles[name] = h

        def download(name):
            h = handles[name]
            out = torch.empty(h.shape, dtype=h.dtype)
            worker.copy_from(out.data_ptr(), h.data_ptr, h.nbytes)
            return out

        invocation = [*handles.values(), ctypes.c_int32(BATCH[case] * S)]
        with worker.register(program) as invoke:

            def check():
                if case == "reindex":
                    return validate(case, download("indices"), physical=True)
                cache = download("cache")
                scale = download("scale").view(torch.uint8)
                slots = input_tensor(case, "slots")
                verdict = validate(
                    case,
                    download("indices"),
                    physical=True,
                    pool=download("pool"),
                    counts=download("counts"),
                    key_rows=cache.reshape(-1, 64)[slots],
                    scale_rows=scale.reshape(-1, 4)[slots],
                )
                validate_cache(cache, scale, verdict)
                return verdict

            def restore():
                if case == "full":
                    for request in range(BATCH[case]):
                        first = request * PAGES * PAGE + HISTORY
                        for name, width, byte in (("cache", 64, 0x22), ("scale", 4, 127)):
                            raw = torch.full((S, width), byte, dtype=torch.uint8)
                            memcpy = ctypes.CDLL("libascendcl.so").aclrtMemcpy
                            memcpy.argtypes = [
                                ctypes.c_void_p,
                                ctypes.c_size_t,
                                ctypes.c_void_p,
                                ctypes.c_size_t,
                                ctypes.c_int,
                            ]
                            code = memcpy(
                                handles[name].data_ptr + first * width,
                                raw.numel(),
                                raw.data_ptr(),
                                raw.numel(),
                                1,
                            )
                            if code:
                                raise RuntimeError(f"缓存恢复失败，ACL 返回 {code}")

            invoke(*invocation, config=cfg)
            checks = check()
            result = {"validation": checks, "host_synchronous_us": []}
            if checks["passed"]:
                for _ in range(5):
                    restore()
                    start = time.perf_counter_ns()
                    invoke(*invocation, config=cfg)
                    result["host_synchronous_us"].append((time.perf_counter_ns() - start) / 1000)
                result["replay_validation"] = check()
            return result


def build_b(case, device):
    import torch_npu

    sample_dir = RUN / "compatibility"
    if not (sample_dir / ("mega_full_index" if case == "full" else "mega_reindex")).is_dir():
        raise FileNotFoundError("缺少 DSL API 适配副本")
    sys.path.insert(0, str(sample_dir))
    b, t = BATCH[case], BATCH[case] * S

    def host(name):
        return input_tensor(case, name)

    def put(x):
        if isinstance(x, str):
            x = host(x)
        return x.contiguous().view(torch.uint8).to(device).view(x.dtype)

    def nz(weight):
        return torch_npu.npu_format_cast(put(weight), 29)

    def ds(shape):
        return put(torch.full(shape, 127, dtype=torch.uint8))

    x = put("x")
    wb = nz(host("wb").T.contiguous())
    ww = nz(host("ww").T.contiguous())
    wb_sc = ds((4096, 20, 2))
    cu = put(torch.arange(b + 1, dtype=torch.int32) * S)
    usedq = put(torch.full((b,), S, dtype=torch.int32))
    usedk = put(torch.full((b,), HISTORY + S, dtype=torch.int32))
    table = put("table")
    if case == "full":
        from mega_full_index.mega_full_index import prepare_mega_full_index

        cache = put("cache")
        scale = put(host("scale").view(torch.uint8))
        cos = put(host("cos").repeat_interleave(2, -1))
        sin = put(host("sin").repeat_interleave(2, -1))
        stage = prepare_mega_full_index(
            x,
            put(host("qr")[:t]),
            wb,
            ww,
            ds((t, 20, 2)),
            wb_sc,
            sin,
            cos,
            put("latent"),
            nz(host("wk").T.contiguous()),
            put(host("gamma").float()),
            sin,
            cos,
            cache,
            scale,
            put("slots"),
            cu_seqlens_q=cu,
            seqused_q=usedq,
            seqused_k=usedk,
            block_table=table,
            softmax_scale=1 / 64,
            norm_eps=1e-20,
            storage_mode=0,
        )

        def check():
            data = cache.cpu()
            scales = scale.cpu()
            slots = host("slots")
            verdict = validate(
                case,
                stage.outputs[4].cpu(),
                pool=stage.outputs[6].cpu(),
                counts=stage.outputs[7].cpu(),
                key_rows=data.reshape(-1, 64)[slots],
                scale_rows=scales.reshape(-1, 4)[slots],
            )
            validate_cache(data, scales, verdict)
            return verdict

        def restore():
            for request in range(b):
                first = request * PAGES * PAGE + HISTORY
                cache.view(-1, 64)[first : first + S].fill_(0x22)
                scale.view(-1, 4)[first : first + S].fill_(127)
            torch.npu.synchronize()

        return stage.run, check, restore
    from mega_reindex.mega_reindex import prepare_mega_reindex

    packed = torch.cat(
        (host("cache").view(-1, 16, 512), host("scale").view(torch.uint8).reshape(-1, 16, 32)), dim=-1
    )
    program, args, _, tail = prepare_mega_reindex(
        x,
        nz(host("wa")),
        ds((80, 1280, 2)),
        ww,
        put("gamma"),
        wb,
        wb_sc,
        put(torch.stack((host("cos"), host("sin")), dim=-1)),
        k=put(packed),
        candidate_block_indices=put(host("pool")[:, None]),
        candidate_block_length=put(host("counts")[:, None]),
        cu_seqlens_q=cu,
        seqused_q=usedq,
        seqused_k=usedk,
        layout_k="PA_BBND",
        block_table=table,
    )
    return lambda: program(*args), lambda: validate(case, tail.indices.cpu()), lambda: None


def run_b(case, device, segment):
    import torch_npu  # noqa: F401
    from torch_npu.profiler import ProfilerActivity, profile

    torch.npu.set_device(device)
    torch.npu.set_op_timeout_ms(60000)
    invoke, check, restore = build_b(case, f"npu:{device}")
    invoke()
    torch.npu.synchronize()
    checks = check()
    result = {"validation": checks}
    if not checks["passed"]:
        return result
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        invoke()
    graph.replay()
    torch.npu.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.NPU]) as prof:
        for _ in range(5):
            restore()
            graph.replay()
            torch.npu.synchronize()
    trace = RUN / "results" / f"{case}-{segment}.trace.json"
    prof.export_chrome_trace(str(trace))
    result["replay_validation"] = check()
    events = json.loads(trace.read_text())
    events = events if isinstance(events, list) else events["traceEvents"]
    markers = sorted(
        (e for e in events if e.get("ph") == "X" and e["name"] == "MODEL_EXECUTE"),
        key=lambda e: float(e["ts"]),
    )
    assert len(markers) == 5, len(markers)
    rows = []
    for i, mark in enumerate(markers):
        end = float(markers[i + 1]["ts"]) if i + 1 < len(markers) else float("inf")
        kernels = [
            e
            for e in events
            if e.get("ph") == "X"
            and e.get("pid") == mark["pid"]
            and e.get("args", {}).get("Model Id") == mark["args"]["Model Id"]
            and str(e.get("args", {}).get("Task Type", "")).startswith("KERNEL")
            and float(mark["ts"]) <= float(e["ts"]) < end
        ]
        assert kernels
        from decimal import Decimal

        start = min(Decimal(str(e["ts"])) for e in kernels)
        stop = max(Decimal(str(e["ts"])) + Decimal(str(e["dur"])) for e in kernels)
        rows.append({"span_us": float(stop - start), "kernel_count": len(kernels)})
    result["device_replays"] = rows
    return result


if __name__ == "__main__":
    case, segment = sys.argv[1:3]
    if (
        case not in NAMES
        or segment not in ("A1", "B1", "B2", "A2")
        or not re.fullmatch(r"\d+", os.environ["TASK_DEVICE"])
    ):
        raise ValueError("用例、分段或自动分配的单卡号无效")
    device = int(os.environ["TASK_DEVICE"])
    result = run_a(case, device) if segment.startswith("A") else run_b(case, device, segment)
    result.update(case=case, segment=segment, device=device, job=os.environ["TASKQUEUE_TASK_ID"])
    dest = RUN / "results" / f"{case}-{segment}.json"
    dest.write_text(json.dumps(result, indent=2))
    print(result, flush=True)
    if not result["validation"]["passed"] or not result.get("replay_validation", {}).get("passed"):
        raise SystemExit(1)
