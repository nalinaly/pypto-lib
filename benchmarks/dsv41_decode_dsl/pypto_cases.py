# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import argparse
from pathlib import Path

import torch

from golden import ScalarSpec, TensorSpec, run
from o_proj import o_proj_hc_post_validation
from pypto.runtime import device_runner
from shared import (
    COMPRESSOR_BATCH,
    COMPRESSOR_PAGE_ROWS,
    COMPRESSOR_POOL_ROWS,
    COMPRESSOR_TOKENS,
    D,
    H,
    ROOT,
    T,
    open_data,
    read_layout,
)
from sparse_attention import l2_gather_sparse_attention
from subgraphs import cmp_main, engram_main, reuse_main

CASES = ("swa", "dual", "epi", "cmp", "reuse", "engram")
WORKSPACE_LAYOUTS = {
    "zero_out": ((T, H * D), torch.bfloat16),
    "epi_out": ((T, 4, 5120), torch.float32),
    "latent": ((COMPRESSOR_TOKENS, D), torch.bfloat16),
    "cmp_pool": ((COMPRESSOR_POOL_ROWS // COMPRESSOR_PAGE_ROWS, COMPRESSOR_PAGE_ROWS, 1, 320), torch.uint8),
}


def signature(case):
    """按模型函数参数顺序列出数据文件、输出缓冲和运行时标量。"""
    if case in ("swa", "dual"):
        inputs = [
            ("query", "q"),
            ("window_indices", "wi"),
            ("window", "window"),
            ("compressed_indices", "ci"),
            ("compressed", "compressed"),
            ("sink", "sink"),
            ("output", "zero_out"),
        ]
        return (
            l2_gather_sparse_attention,
            inputs,
            [("num_tokens", T), ("start", 0), ("compressed_keys", 512 if case == "dual" else 0)],
        )
    if case == "epi":
        inputs = [
            ("attn_out", "dual_ref"),
            ("wo_a", "wo_a"),
            ("wo_a_scale", "wo_a_scale"),
            ("wo_b", "wo_b"),
            ("wo_b_scale", "wo_b_scale"),
            ("rope_cos", "cos"),
            ("rope_sin", "sin"),
            ("residual", "residual"),
            ("post_mix", "post_mix"),
            ("residual_mix", "residual_mix"),
            ("output", "epi_out"),
        ]
        return o_proj_hc_post_validation, inputs, [("num_tokens", T)]
    if case == "engram":
        inputs = [("kv", "gate_kv"), ("weight", "gate_weight"), ("x", "gate_x"), ("output", "epi_out")]
        return engram_main, inputs, []
    if case == "reuse":
        names = "x qa qa_sc qnorm qb qb_sc kv kv_sc kvnorm cos sin slots wi window ci compressed sink".split()
        return reuse_main, [(n, n) for n in names] + [("output", "zero_out")], [("num_tokens", T)]
    if case == "cmp":
        names = "x wk wg cu pos ids stab state gamma latent cos sin pubslots".split()
        return (
            cmp_main,
            [(n, n) for n in names] + [("compressed", "cmp_pool")],
            [("num_tokens", COMPRESSOR_TOKENS)],
        )
    raise ValueError(f"未知子图 {case}")


def input_layout(case, name):
    if name in WORKSPACE_LAYOUTS:
        return WORKSPACE_LAYOUTS[name]
    shape, dtype = read_layout(name)
    if name in ("q", "dual_ref"):
        shape = (T, H * D)
    elif case == "cmp" and name in ("x", "cos", "sin"):
        shape[0] = COMPRESSOR_TOKENS
    elif case == "cmp" and name == "cu":
        shape[0] = COMPRESSOR_BATCH + 1
    return shape, torch.float32 if name == "gate_x" else dtype


def host_input(case, name):
    shape, dtype = input_layout(case, name)
    if name in WORKSPACE_LAYOUTS:
        return torch.zeros(shape, dtype=dtype)
    value = open_data(name)
    if case == "cmp":
        value = value[: shape[0]]
    if name == "window" and case in ("swa", "dual"):
        value.reshape(-1, 544)[open_data("slots").long()] = open_data("newkv")
    return value.to(dtype).reshape(shape)


def build(case):
    function, inputs, scalars = signature(case)
    specs = [TensorSpec(arg, *input_layout(case, name), init_value=0) for arg, name in inputs]
    specs += [ScalarSpec(arg, torch.int32, value) for arg, value in scalars]
    result = run(
        function,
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
        raise RuntimeError(f"{case} 需要 A5 HBG，实际编译后端为 {runtime}")
    (ROOT / f"{case}.path").write_text(str(work))
    (ROOT / f"{case}.runtime").write_text(runtime)
    print(f"{case} {runtime} {work}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=CASES)
    build(parser.parse_args().case)
