# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import torch
from shared import open_data, window_scores


def evaluate(case, outputs):
    checks = {}

    def check(key, actual, name, atol=0, rtol=0):
        expected = open_data(name).reshape(actual.shape)
        a, e = actual.float(), expected.float()
        delta = (a - e).abs()
        bad = ~torch.isclose(a, e, atol=atol, rtol=rtol)
        checks[key] = dict(
            passed=not bool(bad.any()),
            outside=int(bad.sum()),
            elements=a.numel(),
            max_abs=delta.max().item(),
            mae=delta.mean().item(),
            atol=atol,
            rtol=rtol,
        )

    if case == "k":
        slots = open_data("slots").long()
        for key, ref in [("cache", "pro_k_ref"), ("scales", "pro_ks_ref")]:
            full = outputs[key].view(torch.uint8)
            flat = full.reshape(-1, full.shape[-1])
            rows = flat[slots]
            check(key, rows, ref)
            flat[slots] = 0
            checks[key + "_unwritten"] = {"passed": int(torch.count_nonzero(flat)) == 0}
            flat[slots] = rows
    elif case == "qw":
        check("query", outputs["q"].view(torch.uint8), "pro_iq_ref")
        check("scale", outputs["ds"].view(torch.uint8), "pro_ids_ref")
        check("weight", outputs["w"], "pro_iw_ref", 0.02, 0.02)
    else:
        check("q", outputs["q"], "q", 0.02, 0.02)
        check("qr", outputs["qr"], "pro_qr_ref", 0.02, 0.02)
        checks["window"] = window_scores(outputs["cache"])
    return checks


def evaluate_native(case, values, common):
    if case == "qw":
        return common
    slots = open_data("slots").long()
    if case == "k":
        written = values["cache"].reshape(-1, 64)[slots]
        expected = open_data("pro_k_lower_ref")
        outside = int((written != expected).sum())
        return {
            **common,
            "cache": {
                "passed": outside == 0,
                "outside": outside,
                "elements": written.numel(),
                "midpoint": "lower",
            },
        }
    checks = {}
    for key in ["q", "qr", "dqr"]:
        actual = values[key].reshape(open_data("pro_attn_dsl_" + key).shape)
        expected = open_data("pro_attn_dsl_" + key)
        if key == "dqr":
            same = actual.view(torch.uint8) == expected.view(torch.uint8)
        else:
            same = torch.isclose(actual.float(), expected.float(), atol=0.02, rtol=0.02)
        checks[key] = {"passed": bool(same.all()), "outside": int((~same).sum()), "elements": same.numel()}
    rows = values["cache"].reshape(-1, 544)[slots]
    expected = open_data("pro_attn_dsl_window")
    for key, section, dtype, atol, rtol in [
        ("kv_payload", slice(0, 512), torch.float8_e4m3fn, 2**-9, 2**-3),
        ("kv_scale", slice(512, None), torch.bfloat16, 0, 2**-7),
    ]:
        a = rows[:, section].contiguous().view(dtype).float()
        b = expected[:, section].contiguous().view(dtype).float()
        ok = torch.isclose(a, b, atol=atol, rtol=rtol)
        checks[key] = {
            "passed": bool(ok.all()),
            "outside": int((~ok).sum()),
            "elements": ok.numel(),
            "atol": atol,
            "rtol": rtol,
        }
    checks["unwritten"] = {"passed": common["window"]["unwritten_equal"]}
    return checks
