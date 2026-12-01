# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""构造三个融合子图的 DSL 调用、数值校验和状态恢复。"""

import torch
import torch_npu
import cannbotdsl as cb

from shared import (
    B,
    D,
    H,
    S,
    T,
    COMPRESSOR_BATCH,
    COMPRESSOR_TOKENS,
    COMPRESSOR_POOL_ROWS,
    open_data,
    prelaunch_restore,
    validation_score,
    window_scores,
)
from tails import run_hc, run_publish


def _spec(tensor):
    types = {
        torch.bfloat16: cb.dtypes.bfloat16,
        torch.float32: cb.dtypes.float32,
        torch.int64: cb.dtypes.int64,
        torch.uint8: cb.dtypes.uint8,
    }
    return cb.TensorSpec(tuple(tensor.shape), types[tensor.dtype])


def epilogue(device, put, load):
    from attn_epilogue.attn_epilogue import _compile

    x = load("dual_ref")
    # NZ 权重以 K、N 顺序布局。转置和打包在预热前完成。
    wa = put(open_data("wo_a_dsl").transpose(-1, -2).contiguous().view(torch.uint8))
    wb = put(open_data("wo_b_dsl").T.contiguous().view(torch.uint8))
    nd, nz = torch_npu.Format.ND, torch_npu.Format.FRACTAL_NZ
    wa = torch_npu.npu_format_cast(wa, nz)
    wb = torch_npu.npu_format_cast(wb, nz)
    scale = torch.float8_e8m0fnu
    wa_scale = put(open_data("wo_a_s_dsl").permute(0, 2, 1, 3).contiguous()).view(scale)
    wb_scale = put(open_data("wo_b_s_dsl").permute(1, 0, 2).contiguous()).view(scale)
    sin = put(open_data("sin").repeat_interleave(2, dim=-1))
    cos = put(open_data("cos").repeat_interleave(2, dim=-1))
    tensors = (x, wa, wb, wa_scale, wb_scale, sin, cos)
    fp8 = torch.float8_e4m3fn
    block_count = cb.get_platform_info(stream=torch.npu.current_stream(device)).cube_core_num
    project, workspace_specs = _compile(
        tuple(tuple(v.shape) for v in tensors),
        (torch.bfloat16, fp8, fp8, scale, scale, torch.float32, torch.float32),
        (nd, nz, nz, nd, nd, nd, nd),
        device=x.device,
        block_num=block_count,
    )
    workspace = tuple(torch.empty(shape, dtype=dtype, device=device) for shape, dtype, _ in workspace_specs)
    args = (*tensors, *workspace)
    output = torch.empty((T, 4 * 5120), dtype=torch.float32, device=device)
    tail_args = (
        workspace[-1],
        load("residual").view(T, -1),
        load("post_mix"),
        load("residual_mix").view(T, 16),
        output,
    )
    post = cb.compile(run_hc, *map(_spec, tail_args))

    def invoke():
        project(*args)
        post(*tail_args)

    def validate():
        return dict(
            output=validation_score(output.cpu(), open_data("epi_ref"), "epi"),
            projection=validation_score(workspace[-1].cpu(), open_data("proj_ref"), "epi"),
        )

    return invoke, validate, None


def reuse(device, put, load, entry):
    import mega_mla

    x = load("x")
    q_norm = put(open_data("qnorm").float().reshape(1, -1))
    kv_norm = put(open_data("kvnorm").float().reshape(1, -1))
    projections = ("qa", "kv", "qb")
    weights = [
        torch_npu.npu_format_cast(load(n + "_dsl_w"), torch_npu.Format.FRACTAL_NZ) for n in projections
    ]
    scales = [load(n + "_dsl_sc").view(torch.float8_e8m0fnu) for n in projections]
    window = load("window")
    args = (
        x,
        q_norm,
        kv_norm,
        *weights,
        *scales,
        window,
        load("compressed"),
        load("wi"),
        load("ci"),
        load("sink").reshape(1, H),
        load("cos"),
        load("sin"),
        put(open_data("slots").int()),
    )
    output = torch.empty((T, H, D), dtype=torch.bfloat16, device=device)
    options = (
        {"cu_seqlens_qo": load("cu")}
        if entry == "packed"
        else {
            "topk_length": put(torch.full((B,), 128, dtype=torch.int32)),
            "extra_topk_length": put(torch.full((B,), 512, dtype=torch.int32)),
        }
    )

    def invoke():
        return mega_mla.mega_mla(*args, out=output, **options)

    def validate():
        return dict(
            output=validation_score(output.cpu(), open_data("dual_ref"), "reuse"),
            window=window_scores(window.cpu()),
        )

    return invoke, validate, prelaunch_restore("reuse", window.data_ptr())


def compressor(device, put, load):
    from mega_compressor.mega_compressor import prepare_mega_compressor

    batch = COMPRESSOR_BATCH
    tokens = COMPRESSOR_TOKENS
    state = load("state")
    compress = prepare_mega_compressor(
        put(open_data("x")[:tokens].reshape(batch, S, 5120)),
        load("wk_dsl"),
        load("wg_dsl"),
        state,
        load("gamma"),
        cmp_ratio=2,
        state_block_table=load("stab").flatten(),
        start_pos=put(open_data("start")[:batch]),
        norm_eps=1e-6,
    )
    print("compressor backend", compress.backend, flush=True)
    # 与 PyPTO 共用扁平槽号。保留前置保护空间，以及每请求追加本轮 token 的一页。
    cache = put(torch.zeros((COMPRESSOR_POOL_ROWS, 320), dtype=torch.uint8))
    latent = put(torch.zeros((tokens, 512), dtype=torch.bfloat16))
    slots = load("pubslots")
    args = (
        compress.output.reshape(-1, 512),
        put(open_data("cos")[:tokens]),
        put(open_data("sin")[:tokens]),
        slots,
        latent,
        cache,
        cache.view(torch.bfloat16),
    )
    publish = cb.compile(run_publish, *map(_spec, args))

    def invoke():
        compress()
        publish(*args)

    def validate():
        published_slots = open_data("pubslots")
        valid = published_slots >= 0
        written = cache.cpu()[published_slots[valid]]
        expected = open_data("cmp_rows")
        return dict(
            latent=validation_score(latent.cpu()[valid], open_data("cmp_ref")[valid], "cmp"),
            state=validation_score(state.cpu(), open_data("state_ref"), "cmp", "state"),
            cache_byte_match=(written == expected).float().mean().item(),
        )

    return invoke, validate, prelaunch_restore("cmp", cache.data_ptr(), state.data_ptr())


def setup(case, device_id, reuse_entry, upload):
    device = torch.device(f"npu:{device_id}")

    def put(tensor):
        return upload(tensor, device)

    def load(name):
        return put(open_data(name))

    if case == "engram":
        import engram_gate

        kv = open_data("gate_kv")
        x, weight = load("gate_x"), load("gate_weight")
        keys = put(kv[:, :4 * 5120].reshape(T, 4, 5120))
        value = put(kv[:, 4 * 5120:])
        output = torch.empty_like(x)
        fn = engram_gate._get_run_callable(1e-6, 1e-6, 5120, 4, engram_gate._vector_core_count(), T, False)

        def invoke():
            fn(x, keys, value, weight, output)

        def validate():
            return {"output": validation_score(output.cpu(), open_data("gate_ref"), "engram")}

        return invoke, validate, None
    if case == "epi":
        return epilogue(device, put, load)
    if case == "reuse":
        return reuse(device, put, load, reuse_entry)
    if case == "cmp":
        return compressor(device, put, load)
    raise ValueError(f"Unknown fused subgraph {case!r}")
