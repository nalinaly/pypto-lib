# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from shared import T, open_data, save


def prepare_attn_reference():
    sys.path.insert(0, str(Path(os.environ["DSL"]) / "test/attention/attn_prologue"))
    from test_attn_prologue import TARGET_PROFILE, dequantize_mxfp8, golden_chunks

    weights = {
        n: dequantize_mxfp8(open_data(n2 + "_dsl_w"), open_data(n2 + "_dsl_sc"))
        for n, n2 in [("wqa", "qa"), ("wqb", "qb"), ("wkv", "kv")]
    }
    ref = SimpleNamespace(profile=TARGET_PROFILE, dequantized=lambda: weights)
    args = SimpleNamespace(
        x=open_data("xpad")[:T],
        descale_x=open_data("xs_dsl"),
        norm_weight_qr=open_data("qnorm").float(),
        norm_weight_kv=open_data("kvnorm").float(),
        rope_sin=open_data("sin").repeat_interleave(2, -1),
        rope_cos=open_data("cos").repeat_interleave(2, -1),
    )
    outputs = {k: [] for k in ["q", "qr", "dqr", "window"]}
    for _, row in golden_chunks(args, ref):
        outputs["q"].append(row["q"])
        outputs["qr"].append(row["qr"])
        outputs["dqr"].append(row["descale_qr"].view(torch.uint8))
        outputs["window"].append(torch.cat((row["kv_bytes"], row["kv_scale"].flatten(1)), dim=-1))
    for k, parts in outputs.items():
        save("pro_attn_dsl_" + k, torch.cat(parts))


if __name__ == "__main__":
    torch.set_num_threads(8)
    prepare_attn_reference()
