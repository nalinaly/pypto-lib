# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""用固定样例版本的中间张量，复核 mega_mla 的 Q 舍入与 attention 输出差异。"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch

from shared import D, H, ROOT, T, open_data


def capture():
    import torch_npu  # noqa: F401
    from dsl_cases import upload
    from fused_dsl import setup

    sys.path.insert(0, str(Path(os.environ["DSL"]) / "samples/attention/mega_mla"))
    import mega_mla

    device = int(os.environ["TASK_DEVICE"])
    torch.npu.set_device(device)
    invoke, _, _ = setup("reuse", device, "equal_length", upload)
    output = invoke()
    torch.npu.synchronize()
    # 单次正式入口调用只创建一个 launcher。保存设备中间值用于离线重算。
    ((_, launcher),) = mega_mla._FUNCTION_STATE.launchers.values()
    tensors = {name: launcher._workspace[name].cpu() for name in ("qr", "qfull", "qb", "kg")}
    tensors["output"] = output.cpu()
    torch.save(tensors, ROOT / "results" / "mla_intermediates.pt")


def compare():
    from gemm import golden_gemm_bf16_via_mxfp8_to_bf16_sequential as project
    from quant import dequantize_mxfp4_cache, dequantize_mxfp8_cache, unpack_fp8_nz, unpack_quantized_cache
    from rmsnorm import golden_rms_norm

    torch.set_num_threads(8)
    captured = torch.load(ROOT / "results" / "mla_intermediates.pt", map_location="cpu", weights_only=True)
    metrics = {}

    def measure(name, actual, expected):
        delta = (actual.float() - expected.float()).abs()
        metrics[name] = {
            "mae": delta.mean().item(),
            "max_abs": delta.max().item(),
            "different": delta.count_nonzero().item(),
            "elements": delta.numel(),
        }

    qr = captured["qr"].bfloat16()
    gamma = open_data("qnorm").float()
    normalized = qr.float() * torch.rsqrt(qr.float().square().mean(-1, keepdim=True) + 1e-20) * gamma
    for label, latent in (
        ("pypto", golden_rms_norm(qr, gamma)),
        ("dsl_fp32", normalized),
        ("dsl_with_bf16_round", normalized.bfloat16()),
    ):
        qfull = project(latent, unpack_fp8_nz(open_data("qb")), open_data("qb_sc"))
        measure("qfull_" + label, qfull, captured["qfull"])

    window = open_data("window").reshape(-1, 544)
    window[open_data("slots").long()] = open_data("newkv")
    packed_w = window[open_data("wi").long()]
    packed_c = open_data("compressed").reshape(-1, 320)[open_data("ci").long()]
    window_kv = dequantize_mxfp8_cache(*unpack_quantized_cache(packed_w, False)).bfloat16()
    compressed_kv = dequantize_mxfp4_cache(*unpack_quantized_cache(packed_c, True), 16, "bf16").bfloat16()
    kg = captured["kg"]
    measure("window_gather", kg[:, :128], window_kv)
    measure("compressed_gather", kg[:, 128:], compressed_kv)

    def attend(q):
        logits = q.float() @ kg.float().transpose(-1, -2)
        sink = open_data("sink")[None, :, None].expand(T, -1, 1)
        prob = torch.cat((logits, sink), -1).softmax(-1)[..., :-1].bfloat16()
        return (prob.float() @ kg.float()).bfloat16()

    scaled_model_q = (open_data("q").reshape(T, H, D).float() * D**-0.5).bfloat16()
    measure("device_vs_replayed_attention", captured["output"], attend(captured["qb"]))
    measure("substituting_model_query", attend(captured["qb"]), attend(scaled_model_q))
    result = {
        "device": int(os.environ["TASK_DEVICE"]),
        "job": os.environ["TASKQUEUE_TASK_ID"],
        "metrics": metrics,
    }
    report = ROOT / "results" / "rounding.json"
    report.write_text(json.dumps(result, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("capture", "compare"))
    if parser.parse_args().action == "capture":
        capture()
    else:
        compare()
