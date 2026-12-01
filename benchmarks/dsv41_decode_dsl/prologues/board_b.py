# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import json
import os
import sys
from pathlib import Path
import torch
import torch_npu
from common import PAGES
from shared import ROOT, T
from dsl_cases import upload
from shared import open_data
from verify import evaluate, evaluate_native


def setup(case, device):
    dev = f"npu:{device}"
    samples = Path(os.environ["DSL"]) / "samples/attention"
    sys.path.insert(0, str(samples))

    def put(name):
        return upload(open_data(name), dev)

    def weight(name):
        return torch_npu.npu_format_cast(put(name), 29)

    sin, cos = (put(key).repeat_interleave(2, -1) for key in ["sin", "cos"])
    if case == "k":
        from indexer_prologue_k.indexer_prologue_k import indexer_prologue_k

        latent, w, norm, slots = put("latentk"), weight("pro_wk_dsl"), put("gn").float(), put("slots")
        cache = torch.zeros((PAGES, 128, 1, 64), dtype=torch.uint8, device=dev)
        scales = torch.zeros((PAGES, 128, 1, 4), dtype=torch.uint8, device=dev)

        def call():
            indexer_prologue_k(
                latent, w, norm, sin, cos, cache, scales, cache_index=slots, storage_mode=0, norm_eps=1e-6
            )
            return {"cache": cache, "scales": scales}
    elif case == "qw":
        from indexer_prologue_qw import indexer_prologue_qw

        x, qr, wb, ww = put("x"), put("qrpad")[:T], weight("pro_wb_dsl"), weight("pro_ww_dsl")
        qrs = put("qrs_dsl").view(torch.float8_e8m0fnu)
        ws = put("pro_ws_dsl").view(torch.float8_e8m0fnu)

        def call():
            q, ds, w = indexer_prologue_qw(x, qr, wb, ww, qrs, ws, sin, cos, softmax_scale=1 / 64)
            return {"q": q, "ds": ds.view(torch.uint8), "w": w}
    else:
        from attn_prologue.attn_prologue import prepare_attn_prologue

        x = put("xpad")[:T]
        weights = [weight(n + "_dsl_w") for n in ("qa", "qb", "kv")]
        scales = [
            put(n).view(torch.float8_e8m0fnu) for n in ["xs_dsl", "qa_dsl_sc", "qb_dsl_sc", "kv_dsl_sc"]
        ]
        cache = put("window")
        op = prepare_attn_prologue(
            x, *weights, *scales, put("qnorm").float(), put("kvnorm").float(), sin, cos, put("slots"), cache
        )

        def call():
            q, qr, dqr = op.run()
            return {"q": q, "qr": qr, "dqr": dqr.view(torch.uint8), "cache": cache}

    return call


def main(case, rounds, label):
    os.chdir(ROOT / "tmp")
    dev = os.environ["TASK_DEVICE"]
    if not dev.isdecimal():
        raise ValueError(dev)
    dev = int(dev)
    torch.npu.set_device(dev)
    invoke = setup(case, dev)
    initial = invoke()
    torch.npu.synchronize()
    if rounds:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            outputs = invoke()
        graph.replay()
        torch.npu.synchronize()
        from torch_npu.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.NPU]) as prof:
            for _ in range(rounds):
                graph.replay()
                torch.npu.synchronize()
        prof.export_chrome_trace(str(ROOT / "results" / f"{label}-{case}.trace.json"))
    else:
        outputs = initial
    values = {k: v.cpu() for k, v in outputs.items()}
    scores = evaluate(case, values)
    native = evaluate_native(case, values, scores)
    result = {
        "device": dev,
        "case": case,
        "revision": "B",
        "segment": label,
        "validation": scores,
        "native_validation": native,
    }
    (ROOT / "results" / f"{label}-{case}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    if not all(v["passed"] for v in native.values()):
        sys.exit(2)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
