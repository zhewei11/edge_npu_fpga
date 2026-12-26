#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Small INT8 .tflite files for what no trained model here has. Random numbers instead of trained weights.   make_computed.py <out dir>
  computed_filter   filters and slopes are results of other operators, as in trackers that correlate two images and in dynamic convolutions. The queue of the
                    coprocessor's driver (sw/npu_fuse.h) follows tensors, not parameters, so npu_fuser.h must keep these operators out.
  computed_causal   the same along time: model/stream_convert.cc has to refuse it
  multiplier_causal two layers with a depth multiplier, whose filters the kernels write out into one buffer: model/stream_convert.cc needs both"""
import sys
import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as S

rng = np.random.default_rng(5)
O, T, B = S.BuiltinOperator, S.TensorType, S.BuiltinOptions


def new():
    global model, graph
    model, graph = S.ModelT(), S.SubGraphT()
    model.version, model.description, model.buffers, model.operatorCodes, model.subgraphs = 3, "test", [S.BufferT()], [], [graph]
    graph.tensors, graph.operators, graph.inputs, graph.outputs, graph.name = [], [], [], [], "main"


def save(name, *outputs):
    graph.outputs = list(outputs)
    b = flatbuffers.Builder(1024)
    b.Finish(model.Pack(b), b"TFL3")
    open(f"{sys.argv[1]}/{name}.tflite", "wb").write(bytes(b.Output()))


def tensor(name, shape, scale, zero=0, data=None, kind=T.INT8):
    t = S.TensorT()
    t.name, t.shape, t.type, t.buffer, t.quantization = name, list(shape), kind, 0, S.QuantizationParametersT()
    scale = np.atleast_1d(np.asarray(scale, np.float32))
    t.quantization.scale, t.quantization.zeroPoint, t.quantization.quantizedDimension = scale, np.full(len(scale), zero, np.int64), 0
    if data is not None:
        b = S.BufferT()
        b.data = np.frombuffer(data.tobytes(), np.uint8)
        t.buffer = len(model.buffers)
        model.buffers.append(b)
    graph.tensors.append(t)
    return len(graph.tensors) - 1


def op(code, inputs, output, kind=B.NONE, options=None, **values):
    codes = [c.builtinCode for c in model.operatorCodes]
    if code not in codes:
        c = S.OperatorCodeT()
        c.builtinCode, c.deprecatedBuiltinCode, c.version = code, min(code, 127), 1
        model.operatorCodes.append(c)
        codes.append(code)
    o = S.OperatorT()
    o.opcodeIndex, o.inputs, o.outputs, o.builtinOptionsType, o.builtinOptions = codes.index(code), inputs, [output], kind, options
    for k, v in values.items():
        setattr(options, k, v)
    graph.operators.append(o)
    return output


def conv(x, f, bias, out, stride=1):
    return op(O.CONV_2D, [x, f, bias], out, B.Conv2DOptions, S.Conv2DOptionsT(), padding=S.Padding.SAME, strideH=stride, strideW=stride, dilationHFactor=1, dilationWFactor=1)


def depthwise(x, f, bias, out):
    return op(O.DEPTHWISE_CONV_2D, [x, f, bias], out, B.DepthwiseConv2DOptions, S.DepthwiseConv2DOptionsT(), padding=S.Padding.SAME, strideH=1, strideW=1,
              depthMultiplier=1, dilationHFactor=1, dilationWFactor=1)


def pool(x, out, size=2):
    return op(O.MAX_POOL_2D, [x], out, B.Pool2DOptions, S.Pool2DOptionsT(), padding=S.Padding.VALID, strideH=size, strideW=size, filterHeight=size, filterWidth=size)


def bias(name, n, scale):
    return tensor(name, [n], scale, data=rng.integers(-2000, 2000, n, dtype=np.int32), kind=T.INT32)


new()
search, template = tensor("search", [1, 24, 24, 8], 0.02, -3), tensor("template", [1, 10, 10, 8], 0.02, -3)
graph.inputs = [search, template]
scales = np.linspace(0.002, 0.004, 32)
w = tensor("weights", [32, 3, 3, 8], scales, data=rng.integers(-127, 128, (32, 3, 3, 8), dtype=np.int8))
wide = conv(search, w, bias("b1", 32, 0.02 * scales), tensor("wide", [1, 24, 24, 32], 0.03))
part = conv(template, w, bias("b2", 32, 0.02 * scales), tensor("part", [1, 10, 10, 32], 0.03))
kernel = pool(part, tensor("kernel", [1, 5, 5, 32], 0.03))
match = depthwise(wide, kernel, bias("b3", 32, 0.03 * 0.03), tensor("match", [1, 24, 24, 32], 0.1, 5))                  # filters: results of the template
less = pool(match, tensor("less", [1, 12, 12, 32], 0.1, 5))
slopes = pool(kernel, tensor("slopes", [1, 1, 1, 32], 0.03), 5)
bent = op(O.PRELU, [less, slopes], tensor("bent", [1, 12, 12, 32], 0.1, -9))                                            # slopes, too
score = conv(less, kernel, bias("b4", 1, 0.1 * 0.03), tensor("score", [1, 12, 12, 1], 1.0))
again = depthwise(bent, kernel, bias("b5", 32, 0.1 * 0.03), tensor("again", [1, 12, 12, 32], 0.2, 1))
save("computed_filter", score, again)

new()
x = tensor("x", [1, 64, 1, 16], 1 / 64)
graph.inputs = [x]
y = op(O.TANH, [x], tensor("y", [1, 64, 1, 16], 1 / 128))
f = op(O.RESHAPE, [y, tensor("shape", [4], 1, data=np.array([64, 1, 1, 16], np.int32), kind=T.INT32)], tensor("f", [64, 1, 1, 16], 1 / 128),
       B.ReshapeOptions, S.ReshapeOptionsT(), newShape=[64, 1, 1, 16])
save("computed_causal", conv(x, f, bias("b", 64, 1 / 64 / 128), tensor("out", [1, 64, 1, 64], 1 / 32)))       # every time step times every other

new()
x, n = tensor("x", [1, 128, 1, 4], 0.02, -3), 4
graph.inputs = [x]
for i, (k, mult) in enumerate(((5, 4), (3, 2))):
    pads = tensor(f"pads{i}", [4, 2], 1, data=np.array([[0, 0], [k - 1, 0], [0, 0], [0, 0]], np.int32), kind=T.INT32)
    x = op(O.PAD, [x, pads], tensor(f"padded{i}", [1, 127 + k, 1, n], 0.02, -3), B.PadOptions, S.PadOptionsT())
    n *= mult
    scales = np.linspace(0.004, 0.008, n)
    f = tensor(f"w{i}", [1, k, 1, n], scales, data=rng.integers(-127, 128, (1, k, 1, n), dtype=np.int8))
    graph.tensors[f].quantization.quantizedDimension = 3
    x = op(O.DEPTHWISE_CONV_2D, [x, f, bias(f"b{i}", n, 0.02 * scales)], tensor(f"x{i}", [1, 128, 1, n], 0.02, -3), B.DepthwiseConv2DOptions,
           S.DepthwiseConv2DOptionsT(), padding=S.Padding.VALID, strideH=1, strideW=1, depthMultiplier=mult, dilationHFactor=1, dilationWFactor=1)
save("multiplier_causal", x)
