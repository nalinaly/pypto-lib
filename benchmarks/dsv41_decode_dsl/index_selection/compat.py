# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""将样例中的三步向量压缩写 API 适配至公开 0.8.4，保留每次写入的掩码与偏移。"""

import ast
import difflib
import os
from pathlib import Path

from fixture import ROOT


def adapt(source):
    lines = source.splitlines(keepends=True)
    changes = []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if not isinstance(body, list):
            continue
        for first, second in zip(body, body[1:]):
            if not isinstance(first, ast.Assign) or not isinstance(second, ast.Expr):
                continue
            a, b = first.value, second.value
            if not isinstance(a, ast.Call) or not isinstance(b, ast.Call):
                continue
            if (
                ast.unparse(a.func) != "rr.vsqueeze_and_storeunalign_init"
                or ast.unparse(b.func) != "rr.vsqueeze_and_storeunalign"
            ):
                continue
            if len(a.args) != 1 or len(a.keywords) != 1 or a.keywords[0].arg != "mask":
                raise ValueError(ast.unparse(a))
            if ast.unparse(b.args[2]) != ast.unparse(first.targets[0]):
                raise ValueError(ast.unparse(b))
            b.args[2] = a.args[0]
            b.keywords = a.keywords
            changes.append(
                (first.lineno - 1, second.end_lineno, " " * first.col_offset + ast.unparse(b) + "\n")
            )
    for lo, hi, replacement in sorted(changes, reverse=True):
        lines[lo:hi] = [replacement]
    text = "".join(lines)
    return text.replace("rr.vstore_unalign_begin(", "rr.vsqueeze_and_storeunalign_init(").replace(
        "rr.vstore_unalign_post(", "rr.vsqueeze_and_storeunalign_finalize("
    )


def modules(case):
    from cannbotdsl.ops import reg
    import importlib.util

    name = "quant_" + ("sparse_" if case == "qsli" else "") + "lightning_indexer"
    base = Path(os.environ["DSL"]) / "samples" / "attention"
    loaded = []
    for module in (name, name + "_metadata"):
        path = base / module / (module + ".py")
        if module == name and not hasattr(reg, "vstore_unalign_begin"):
            source = path.read_text()
            result = adapt(source)
            path = ROOT / (module + ".py")
            path.write_text(result)
            (ROOT / (module + ".diff")).write_text(
                "".join(difflib.unified_diff(source.splitlines(True), result.splitlines(True)))
            )
        spec = importlib.util.spec_from_file_location(module, path)
        obj = importlib.util.module_from_spec(spec)
        import sys

        sys.modules[module] = obj
        spec.loader.exec_module(obj)
        loaded.append(getattr(obj, module))
    return loaded
