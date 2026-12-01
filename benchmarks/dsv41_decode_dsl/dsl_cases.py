# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""在队列分配的单张 A5 上校验 DSL 输出并采集 ACLGraph trace。"""

import argparse
import json
import os
from pathlib import Path
import re
import sys
import time

import torch


def upload(host, device):
    # 按原始字节传输，保留量化元素的位模式。
    return host.contiguous().view(torch.uint8).to(device).view(host.dtype)


def setup_control(case, device):
    from shared import T, open_data

    import mixed_quant_sparse_flash_mla as attention
    import mixed_quant_sparse_flash_mla_metadata as metadata

    dev = f"npu:{device}"

    def put(name):
        return upload(open_data(name), dev)

    dual = case == "dual"
    window = open_data("window")
    window.reshape(-1, 544)[open_data("slots").long()] = open_data("newkv")
    query = put("q")
    window_lengths = upload(torch.full((T, 1), 128, dtype=torch.int32), dev)
    compressed_lengths = upload(torch.full((T, 1), 512 if dual else 0, dtype=torch.int32), dev)
    query_offsets = put("cu")
    out = torch.empty_like(query)
    meta = metadata.mixed_quant_sparse_flash_mla_metadata(
        window_lengths,
        compressed_lengths,
        cu_seqlens_q=query_offsets,
        num_heads_q=64,
        num_heads_kv=1,
        head_dim=512,
        quant_mode=1,
        has_cmp_kv=dual,
    )
    torch.npu.synchronize()
    kwargs = dict(
        ori_kv=upload(window, dev),
        ori_sparse_indices=put("wi_logic").reshape(T, 1, 128),
        ori_block_table=put("window_table"),
        ori_topk_length=window_lengths,
        sinks=put("sink"),
        cu_seqlens_q=query_offsets,
        metadata=meta,
        quant_mode=1,
        out=out,
        lse=torch.empty((0,), dtype=torch.float32, device=dev),
        return_softmax_lse=False,
    )
    if dual:
        kwargs.update(
            cmp_kv=put("compressed"),
            cmp_sparse_indices=put("ci_logic").reshape(T, 1, 512),
            cmp_block_table=put("compressed_table"),
            cmp_topk_length=compressed_lengths,
        )

    def invoke():
        attention.mixed_quant_sparse_flash_mla(query, **kwargs)

    def validate():
        actual = out.cpu().reshape(-1).float()
        expected = open_data(case + "_ref").reshape(-1).float()
        error = (actual - expected).abs()
        return dict(
            passed=torch.allclose(actual, expected, atol=0.003, rtol=0.03),
            max_abs=error.max().item(),
            mae=error.mean().item(),
            max_ref=expected.abs().max().item(),
            nonfinite=int((~torch.isfinite(actual)).sum()),
        )

    return invoke, validate, None


def require_valid(scores):
    for key, value in scores.items():
        if isinstance(value, dict):
            require_valid(value)
        elif (key == "passed" and not value) or (key == "cache_byte_match" and value != 1):
            raise ValueError(f"DSL validation failed: {scores}")


def run(case, rounds, label, reuse_entry):
    import torch_npu  # noqa: F401
    from shared import ROOT

    allocation = os.environ["TASK_DEVICE"]
    if not re.fullmatch(r"[0-9]+", allocation):
        raise ValueError(f"Expected one allocated device in TASK_DEVICE, got {allocation!r}")
    if rounds < 0 or not re.fullmatch(r"[a-zA-Z0-9_.-]+", label):
        raise ValueError("Expected nonnegative rounds and a filename-safe segment label")

    samples = Path(os.environ["DSL"]).resolve() / "samples" / "attention"
    compatibility = ROOT / "compatibility"
    if case in ("dual", "swa") and not (compatibility / "mixed_quant_sparse_flash_mla.py").is_file():
        raise FileNotFoundError("Run prepare_dsl.py to stage the MQSMLA 0.8.4 API adaptation")
    sys.path[:0] = list(
        map(str, (compatibility, samples / "mixed_quant_sparse_flash_mla", samples / "mega_mla", samples))
    )

    if case == "engram":
        sys.path.insert(0, str(samples.parent / "vector" / "engram_gate"))
    device = int(allocation)
    torch.npu.set_device(device)
    if case == "reuse" and reuse_entry == "equal_length":
        torch.npu.set_op_timeout_ms(30000)
    print("running", case, "TASK_DEVICE", device, flush=True)
    if case in ("swa", "dual"):
        invoke, validate, restore = setup_control(case, device)
    else:
        from fused_dsl import setup

        invoke, validate, restore = setup(case, device, reuse_entry, upload)

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{label}-B-{case}"
    output = results_dir / f"{stem}.json"
    trace = results_dir / f"{stem}.trace.json"
    # 重试同名分段时，清掉上一轮样本，以免新一轮超时后读到旧结果。
    output.unlink(missing_ok=True)
    trace.unlink(missing_ok=True)

    invoke()
    torch.npu.synchronize()
    scores = validate()
    result = dict(device=device, case=case, validation=scores, host_synchronous_us=[], graph_event_us=[])
    if case == "reuse":
        result["reuse_entry"] = reuse_entry
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    require_valid(scores)
    if not rounds:
        return

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        invoke()
    graph.replay()
    torch.npu.synchronize()
    for _ in range(rounds):
        if restore:
            restore()
        start = torch.npu.Event(enable_timing=True)
        finish = torch.npu.Event(enable_timing=True)
        start.record()
        host_start = time.perf_counter_ns()
        graph.replay()
        finish.record()
        finish.synchronize()
        result["host_synchronous_us"].append((time.perf_counter_ns() - host_start) / 1000)
        result["graph_event_us"].append(start.elapsed_time(finish) * 1000)

    result["replay_validation"] = validate()
    output.write_text(json.dumps(result, indent=2))
    require_valid(result["replay_validation"])

    # 独立采集五次图重放。正式设备耗时由 trace 中业务核的起止时间计算。
    from torch_npu.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.NPU]) as prof:
        for _ in range(rounds):
            graph.replay()
            torch.npu.synchronize()
    prof.export_chrome_trace(str(trace))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("swa", "dual", "epi", "cmp", "reuse", "engram"))
    parser.add_argument("rounds", type=int)
    parser.add_argument("label")
    parser.add_argument("--reuse-entry", choices=("equal_length", "packed"), default="equal_length")
    args = parser.parse_args()
    run(args.case, args.rounds, args.label, args.reuse_entry)
