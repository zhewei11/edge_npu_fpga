#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""gen_ops.py model.tflite npu_kernels.h [reference] > model_ops.inc    the resolver.Add...() lines a model needs, so that the firmware contains
only the kernels it uses. Operators with an NPU version use it, the others the TFLite Micro reference kernel.
"reference" is for the PC build that results are compared with: upstream kernels only, except where upstream has none."""
import re, sys
from ai_edge_litert import schema_py_generated as S

SPECIAL = {"CONV_2D": "Conv2D", "DEPTHWISE_CONV_2D": "DepthwiseConv2D", "MAX_POOL_2D": "MaxPool2D", "AVERAGE_POOL_2D": "AveragePool2D",
           "BATCH_MATMUL": "BatchMatMul", "UNIDIRECTIONAL_SEQUENCE_LSTM": "UnidirectionalSequenceLSTM", "PADV2": "PadV2", "L2_NORMALIZATION": "L2Normalization"}
header = open(sys.argv[2]).read()                       # npu_kernels.h: which operators have an NPU version
NPU = set(re.findall(r"^TFLMRegistration (\w+)\(\);", header, re.M))
names = {v: k for k, v in vars(S.BuiltinOperator).items() if isinstance(v, int)}
m = S.ModelT.InitFromObj(S.Model.GetRootAs(open(sys.argv[1], "rb").read(), 0))
if "reference" in sys.argv[3:]:
    NPU = {"Cast", "FloorDiv", "FloorMod"}              # UINT8 input, INT32: not in upstream
CUSTOM = {b"TFLite_Detection_PostProcess": "tflite::Register_DETECTION_POSTPROCESS()" if "reference" in sys.argv[3:] else "npu::DetectionPostprocess()"}
for name in sorted({o.customCode for o in m.operatorCodes if o.customCode}):
    print(f'ops.AddCustom("{name.decode()}", {CUSTOM[name]});')
for c in sorted({max(o.builtinCode, o.deprecatedBuiltinCode) for o in m.operatorCodes if not o.customCode}):
    n = SPECIAL.get(names[c]) or "".join(w.capitalize() for w in names[c].split("_"))
    if n != "Gelu":                                     # npu::Resolver always has GELU
        print(f"ops.Add{n}({f'npu::{n}()' if n in NPU else ''});")
