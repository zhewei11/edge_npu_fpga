#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""ops.py > model_ops.inc: the TFLite operators of all models that scripts/*.txt name and that are there, for the resolver in app.cc (gen_ops.py for several models).
Runs with build/npu_venv/bin/python."""
import pathlib, re, subprocess, sys
HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import run

lines = set()
for script in sorted((HERE / "scripts").glob("*.txt")):
    for name in re.findall(r"^(?:model\s+)?([\w.]+)", script.read_text(), re.M):
        path = run.model(name, False)
        if path:
            lines |= set(subprocess.run([sys.executable, str(run.ROOT / "npu_soc/model/gen_ops.py"), str(path), str(run.ROOT / "npu_soc/sw/npu_kernels.h")],
                                        check=True, capture_output=True, text=True).stdout.splitlines())
print("\n".join(sorted(lines)))
