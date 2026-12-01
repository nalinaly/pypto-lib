# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import argparse
import json

import numpy as np
import torch

from hc import golden_hc_post
from o_proj import build_o_proj_hc_post_specs, golden_o_proj
from qkv_proj_rope import golden_qkv_proj_rope
from quant import (
    generate_mxfp8_weight_kn,
    pack_fp8_nz,
    pack_quantized_cache,
    quantize_mxfp8_cache,
    quantize_mxfp4_cache,
    unpack_fp8_nz,
    unpack_mx_b_scale,
)
from shared import B, D, DATA, H, L, P, S, T, geometry, open_data, save
from sparse_attention import golden_gather_sparse_attention
from utils import window_metadata


def make_pool(name, pages, width, group, payload_bytes, rng):
    # 0 号页留空；每个请求拥有 256K 前缀以及 6 行追加位置的物理页。
    shape = (1 + B * pages, P, 1, width)
    mapped = np.memmap(DATA / f"{name}.bin", mode="w+", dtype="uint8", shape=shape)
    distribution = geometry.get("cache_distribution", "encoded")
    if distribution not in ("encoded", "normal"):
        raise ValueError(f"未知 KV 历史数据分布 {distribution}")
    chunk = 8 if distribution == "normal" else 512
    for start in range(0, shape[0], chunk):
        rows = mapped[start : start + chunk].reshape(-1, width)
        if distribution == "normal":
            # 从单位方差 BF16 历史激活生成记录，双方读取相同的已量化页池。
            source = torch.from_numpy(rng.standard_normal((len(rows), D), dtype=np.float32)).bfloat16()
            fields = (quantize_mxfp8_cache(source) if payload_bytes == D
                      else quantize_mxfp4_cache(source, 16, "bf16"))
            rows[:] = pack_quantized_cache(*fields).numpy()
            continue
        payload = rng.integers(0, 256, (len(rows), payload_bytes), dtype="uint8")
        if payload_bytes == 512:
            payload = (payload & 128) | (44 + (payload & 127) % 30)
        rows[:, :payload_bytes] = payload
        scale_bits = rng.integers(124, 129, (len(rows), D // group), dtype=np.uint16) << 7
        rows[:, payload_bytes:] = scale_bits.view("uint8")
    mapped.flush()
    (DATA / f"{name}.json").write_text(json.dumps([shape, "uint8"]))
    table = torch.randperm(B * pages, dtype=torch.int64).add_(1).reshape(B, pages).int()
    save(name + "_table", table)
    return open_data(name), table


def prepare_attention():
    rng = np.random.default_rng(17)
    positions = torch.arange(L, L + S, dtype=torch.int64).repeat(B)
    request_ids = torch.arange(B).repeat_interleave(S)
    pages = (L + S + P - 1) // P
    window, window_table = make_pool("window", pages, 544, 32, 512, rng)
    compressed, compressed_table = make_pool("compressed", pages, 320, 16, 256, rng)
    slots, window_indices, _ = window_metadata(positions, request_ids, window_table)
    window_logical = positions[:, None] - (P - 1) + torch.arange(P)
    compressed_logical = torch.from_numpy(
        np.stack([np.sort(rng.choice(L, 512, replace=False)) for _ in range(T)])
    ).int()
    compressed_indices = (
        compressed_table[request_ids[:, None], compressed_logical.long() // P] * P + compressed_logical % P
    )
    sink = torch.linspace(-2, 2, H)
    for name, tensor in {
        "wi": window_indices,
        "ci": compressed_indices.int(),
        "wi_logic": window_logical.int(),
        "ci_logic": compressed_logical,
        "slots": slots,
        "cu": torch.arange(B + 1, dtype=torch.int32) * S,
        "sink": sink,
        "start": torch.full((B,), L, dtype=torch.int32),
    }.items():
        save(name, tensor)

    x = torch.randn(T, 5120).bfloat16()
    query_norm = (1 + 0.08 * torch.randn(1280)).bfloat16()
    kv_norm = (1 + 0.08 * torch.randn(512)).bfloat16()
    angles = positions[:, None].float() * (10000 ** (-torch.arange(0, 64, 2).float() / 64))
    cosine, sine = angles.cos(), angles.sin()
    for name, tensor in {"x": x, "qnorm": query_norm, "kvnorm": kv_norm, "cos": cosine, "sin": sine}.items():
        save(name, tensor)
    weights = []
    for name, output_width, inner_width in (("qa", 1280, 5120), ("qb", 32768, 1280), ("kv", 512, 5120)):
        kn, scale = generate_mxfp8_weight_kn(
            output_width, inner_width, inner_width**-0.5, seed=17 + output_width
        )
        packed = pack_fp8_nz(kn)
        weights.append((packed, scale))
        save(name, packed)
        save(name + "_sc", scale)
        save(name + "_dsl_w", kn.T)
        raw_scale = unpack_mx_b_scale(scale).T.contiguous().view(torch.uint8)
        save(name + "_dsl_sc", raw_scale.reshape(output_width, inner_width // 64, 2))

    query, kv, _ = golden_qkv_proj_rope(
        x,
        *weights[0],
        query_norm,
        *weights[1],
        *weights[2],
        kv_norm,
        cosine,
        sine,
        sequential_query=True,
    )
    save("q", query)
    new_kv = pack_quantized_cache(*quantize_mxfp8_cache(kv))
    save("newkv", new_kv)
    window.reshape(-1, 544)[slots.long()] = new_kv
    for name, key_count in (("swa", 0), ("dual", 512)):
        outputs = [
            golden_gather_sparse_attention(
                query[i : i + 8],
                window_indices[i : i + 8],
                window,
                compressed_indices[i : i + 8],
                compressed,
                sink,
                compressed_keys=key_count,
            )
            for i in range(0, T, 8)
        ]
        save(name + "_ref", torch.cat(outputs))


def prepare_epilogue():
    specs = {item.name: item for item in build_o_proj_hc_post_specs(T, pad_to_tile=False)}
    values = {}
    for name in ("wo_a", "wo_a_scale", "wo_b", "wo_b_scale", "residual", "post_mix", "residual_mix"):
        initial = specs[name].init_value
        values[name] = initial() if callable(initial) else initial
        save(name, values[name])
    for name in ("wo_a", "wo_b"):
        save(name + "_dsl", unpack_fp8_nz(values[name]).transpose(-1, -2))
        scale = unpack_mx_b_scale(values[name + "_scale"]).transpose(-1, -2).contiguous().view(torch.uint8)
        save(name + "_s_dsl", scale.reshape(*scale.shape[:-1], -1, 2))
    projected = golden_o_proj(
        open_data("dual_ref"),
        open_data("cos"),
        open_data("sin"),
        values["wo_a"],
        values["wo_b"],
        values["wo_b_scale"],
        wo_a_scale=values["wo_a_scale"],
        sequential_projection=True,
    )
    save("proj_ref", projected)
    save("epi_ref", golden_hc_post(projected, values["residual"], values["post_mix"], values["residual_mix"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attention-only", action="store_true")
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(17)
    torch.set_num_threads(8)
    prepare_attention()
    if not args.attention_only:
        prepare_epilogue()
