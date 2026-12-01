# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import torch

from shared import T, save


def main():
    torch.manual_seed(17)
    torch.set_num_threads(8)
    hidden = torch.randn(T, 4, 5120).bfloat16()
    kv = torch.randn(T, 5 * 5120).bfloat16()
    weight = 1 + 0.2 * torch.randn(4, 5120)
    x = hidden.float()
    keys = kv[:, : 4 * 5120].reshape(T, 4, 5120).float()
    value = kv[:, 4 * 5120 :].float()
    inverse = torch.rsqrt(x.square().mean(-1) + 1e-6) * torch.rsqrt(keys.square().mean(-1) + 1e-6)
    dot = (x * weight * keys).sum(-1) * inverse * 5120**-0.5
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    save("gate_ref", (x + gate.unsqueeze(-1) * value.unsqueeze(1)).bfloat16())
    save("gate_x", hidden)
    save("gate_kv", kv)
    save("gate_weight", weight)


if __name__ == "__main__":
    main()
