# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import sys
from pathlib import Path

import torch

from fixture import NAMES, ROOT, T, shapes
from golden import ScalarSpec, TensorSpec, run
from graphs import full, sparse
from pypto.runtime import device_runner

case = sys.argv[1]
dtypes = [torch.uint8, torch.float8_e8m0fnu, torch.bfloat16, torch.uint8, torch.float8_e8m0fnu] + [
    torch.int32
] * 6
specs = [
    TensorSpec(key, shape, dtype, init_value=0)
    for key, shape, dtype in zip(NAMES, shapes(), dtypes, strict=True)
]
specs += [ScalarSpec("num_tokens", torch.int32, T)]
result = run(
    {"qli": full, "qsli": sparse}[case],
    specs,
    config={"backend_type": "a5", "execution_mode": False},
    a5_default_runtime="host_build_graph_experimental",
    compile_only=True,
)
if not result.passed:
    raise RuntimeError(result.error)
work = Path(result.work_dir).resolve()
_, runtime, _ = device_runner._compile_and_assemble(work, "a5")
if runtime != "host_build_graph":
    raise RuntimeError(runtime)
(ROOT / f"{case}.path").write_text(str(work))
