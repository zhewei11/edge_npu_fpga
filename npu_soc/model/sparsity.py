#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""How many weights and activations of an INT8 model are zero, weighted by MACs: the most that a sparse accelerator could skip.

  sparsity.py model.tflite ...      runs each model on its test input (<model>.in, one image) with the TFLite reference kernels
"""
import pathlib
import sys

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType


def measure(f):
    it = Interpreter(str(f), experimental_preserve_all_tensors=True, num_threads=1,
                     experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    info, i = {t["index"]: t for t in it.get_tensor_details()}, it.get_input_details()[0]
    raw, n = f.with_suffix(".in").read_bytes(), int(np.prod(i["shape"])) * np.dtype(i["dtype"]).itemsize
    it.set_tensor(i["index"], np.frombuffer(raw[:n], i["dtype"]).reshape(i["shape"]))
    it.invoke()
    total = zero_w = zero_a = both = 0
    for o in it._get_ops_details():
        if o["op_name"] not in ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"):
            continue
        x, w, y = int(o["inputs"][0]), int(o["inputs"][1]), int(o["outputs"][0])
        try:
            W, X = it.get_tensor(w), it.get_tensor(x)
        except ValueError:
            continue
        if W.dtype != np.int8 or X.dtype != np.int8:
            continue
        s, dw = info[y]["shape"], o["op_name"] == "DEPTHWISE_CONV_2D"
        macs = int(W.size * (s[1] * s[2] if len(s) == 4 else np.prod(s[:-1])))
        nw, nx = W != 0, X != info[x]["quantization_parameters"]["zero_points"][0]
        if X.shape[-1] == W.shape[-1]:                        # zeros of both may fall on the same channels
            work = float(np.dot(nw.reshape(-1, W.shape[-1]).mean(0), nx.reshape(-1, X.shape[-1]).mean(0)) / W.shape[-1])
        else:
            work = float(nw.mean() * nx.mean())
        total, zero_w, zero_a, both = total + macs, zero_w + macs * (1 - nw.mean()), zero_a + macs * (1 - nx.mean()), both + macs * work
    print(f"{f.stem:44} zero weights {100 * zero_w / total:4.1f}%  zero activations {100 * zero_a / total:4.1f}%  "
          f"MACs left {100 * both / total:4.1f}%  at most {total / both:.2f}x")


for name in sys.argv[1:]:
    try:
        measure(pathlib.Path(name))
    except Exception as e:                                    # noqa: BLE001  (one bad model must not hide the others)
        print(f"{pathlib.Path(name).stem:44} not measured: {str(e).splitlines()[0][:80]}")
