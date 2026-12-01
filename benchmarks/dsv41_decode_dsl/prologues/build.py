# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import sys
from golden import run, TensorSpec, ScalarSpec
from pypto.runtime import device_runner
import torch
from shared import ROOT, T
from common import SIGNATURE, LAYOUTS
from graphs import prologue_k, prologue_qw, prologue_attn

c = sys.argv[1]
names, params = SIGNATURE[c]
specs = [TensorSpec(p, *LAYOUTS[k], init_value=0) for k, p in zip(names, params)]
specs.append(ScalarSpec("n", torch.int32, T))
res = run(
    {"k": prologue_k, "qw": prologue_qw, "attn": prologue_attn}[c],
    specs,
    config={"backend_type": "a5", "execution_mode": False},
    compile_only=True,
    a5_default_runtime="host_build_graph_experimental",
)
if not res.passed:
    raise RuntimeError(res.error)
call, runtime, _ = device_runner._compile_and_assemble(res.work_dir, "a5")
assert runtime == "host_build_graph"
(ROOT / ("prologue-" + c + ".path")).write_text(str(res.work_dir))
