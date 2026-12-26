#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""fix_model.py in.tflite out.tflite [--int8]    Prepare a detection model (TFLite_Detection_PostProcess) for TFLite Micro.

Converters leave the output shapes of this operator empty because TensorFlow Lite sets them at run time. TFLite Micro
allocates memory from the shapes in the file, gives each output 4 bytes, and the kernel then writes past them: the
shapes are added. --int8 also removes the DEQUANTIZE operators in front of it, because the kernel in npu_kernels_detect.cc
takes INT8 (upstream does not); the results are the same. Other models are copied unchanged."""
import sys
import flatbuffers
import numpy as np
from flatbuffers import flexbuffers
from ai_edge_litert import schema_py_generated as S


DEQUANTIZE = S.BuiltinOperator.DEQUANTIZE


def fix(data, int8=False):
    m, changed = S.ModelT.InitFromObj(S.Model.GetRootAs(data, 0)), False
    code = lambda o: max(m.operatorCodes[o.opcodeIndex].builtinCode, m.operatorCodes[o.opcodeIndex].deprecatedBuiltinCode)
    for g in m.subgraphs:
        for o in list(g.operators):
            if m.operatorCodes[o.opcodeIndex].customCode != b"TFLite_Detection_PostProcess":
                continue
            p = flexbuffers.Loads(bytes(o.customOptions))
            n = p["max_detections"] * (1 if p.get("use_regular_nms") else p["max_classes_per_detection"])
            for t, shape in zip(o.outputs, ([1, n, 4], [1, n], [1, n], [1])):
                t = g.tensors[t]
                if t.shape is None or list(t.shape) != shape:
                    t.shape, t.shapeSignature, changed = np.array(shape, np.int32), None, True
            if not int8 or p.get("use_regular_nms") or p["max_classes_per_detection"] != 1:
                continue
            o.inputs = np.array(o.inputs)               # the unpacked array is read-only
            for k in (0, 1):
                q = next((q for q in g.operators if code(q) == DEQUANTIZE and q.outputs[0] == o.inputs[k]), None)
                if q is None or g.tensors[q.inputs[0]].type != S.TensorType.INT8:
                    continue
                o.inputs[k], changed = q.inputs[0], True
                if q.outputs[0] not in g.outputs and not any(q.outputs[0] in r.inputs for r in g.operators):
                    g.operators.remove(q)
    if not changed:
        return data
    b = flatbuffers.Builder(len(data) + 4096)
    b.Finish(m.Pack(b), b"TFL3")
    return bytes(b.Output())


if __name__ == "__main__":
    data = open(sys.argv[1], "rb").read()
    out = fix(data, "--int8" in sys.argv)
    open(sys.argv[2], "wb").write(out)
    print(f"{sys.argv[2]}: {'changed' if out is not data else 'unchanged'}")
