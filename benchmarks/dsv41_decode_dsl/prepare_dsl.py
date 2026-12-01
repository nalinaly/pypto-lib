# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""将 MQSMLA 样例的两处寄存器调用适配到 CANNBotDSL 0.8.4。"""

import os
import subprocess
import tempfile
from pathlib import Path


def main():
    filename = "mixed_quant_sparse_flash_mla.py"
    source = (
        Path(os.environ["DSL"]).resolve()
        / "samples"
        / "attention"
        / "mixed_quant_sparse_flash_mla"
        / filename
    )
    output = Path(os.environ["RUN"]).resolve() / "compatibility" / filename
    patch = Path(__file__).with_name("mqsmla-0.8.4.patch")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        patched = Path(temp) / filename
        subprocess.run(
            [
                "patch",
                "--batch",
                "--fuzz=0",
                "--no-backup-if-mismatch",
                "--output",
                str(patched),
                str(source),
                str(patch),
            ],
            cwd=temp,
            check=True,
        )
        patched.replace(output)
    print(output)


if __name__ == "__main__":
    main()
