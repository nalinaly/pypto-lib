# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import ctypes
import json
import os
import sys
import torch
from pypto.ir import CompiledProgram
from pypto.runtime import RunConfig, ChipWorker
from common import inputs, SIGNATURE
from shared import ROOT, T
from verify import evaluate


def main(case, rounds, label):
    device = os.environ["TASK_DEVICE"]
    if not device.isdecimal():
        raise ValueError(device)
    device = int(device)
    program = CompiledProgram.from_dir((ROOT / f"prologue-{case}.path").read_text(), platform="a5")
    cfg = RunConfig(platform="a5", device_id=device)
    with ChipWorker(config=cfg, runtime="host_build_graph") as worker:
        args = []
        handles = {}
        for name in SIGNATURE[case][0]:
            host = inputs(name)
            dt = worker.alloc_tensor(host.shape, host.dtype)
            worker.copy_to(dt.data_ptr, host.data_ptr(), dt.nbytes)
            args.append(dt)
            handles[name] = dt
        args.append(ctypes.c_int32(T))

        def data(name):
            dt = handles[name]
            out = torch.empty(dt.shape, dtype=dt.dtype)
            worker.copy_from(out.data_ptr(), dt.data_ptr, dt.nbytes)
            return out

        with worker.register(program) as call:
            call(*args, config=cfg)
            for _ in range(rounds):
                call(*args, config=cfg)
            keys = {
                "k": {"cache": "kcache", "scales": "kscale"},
                "qw": {"q": "iq", "ds": "ids", "w": "iw"},
                "attn": {"q": "qout", "qr": "qrout", "cache": "window"},
            }[case]
            scores = evaluate(case, {k: data(v) for k, v in keys.items()})
            out = {"device": device, "case": case, "revision": "A", "segment": label, "validation": scores}
            (ROOT / "results" / f"{label}-{case}.json").write_text(json.dumps(out, indent=2))
            print(json.dumps(out), flush=True)
            if not all(v["passed"] for v in scores.values()):
                sys.exit(2)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
