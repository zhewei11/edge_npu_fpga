#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""MediaPipe BlazeFace (Apache-2.0, float16) -> fully INT8 .tflite for TFLite Micro + the NPU.

  1. fold the fp16 constants (DEQUANTIZE ops) into fp32 and fuse stand-alone RELU ops
  2. static INT8 quantisation with LiteRT Quantizer, calibrated on augmented face crops
  3. compare float / INT8 detections on every test image

    build/npu_venv/bin/python npu_soc/model/make_model.py --out build/npu --calib a.jpg ... --test x.jpg ...
"""
import argparse, os, urllib.request
import cv2
import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as S
from ai_edge_litert.interpreter import Interpreter, OpResolverType
from litert_quantizer import quantizer, recipe
import blazeface as bf

URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
       "blaze_face_short_range/float16/1/blaze_face_short_range.tflite")


def fold(src, dst):
    m = S.ModelT.InitFromObj(S.Model.GetRootAs(open(src, "rb").read(), 0))
    g = m.subgraphs[0]
    for c in m.operatorCodes:  # old file: only the deprecated field is set, the quantizer reads the new one
        c.builtinCode = max(c.builtinCode, c.deprecatedBuiltinCode)
    code = lambda o: m.operatorCodes[o.opcodeIndex].builtinCode
    O, ops, ren, prod = S.BuiltinOperator, [], {}, {}
    for op in g.operators:
        op.inputs = [ren.get(int(i), int(i)) for i in op.inputs]
        c = code(op)
        if c == O.DEQUANTIZE and m.buffers[g.tensors[op.inputs[0]].buffer].data is not None:
            t, o = g.tensors[op.inputs[0]], g.tensors[op.outputs[0]]
            f = np.frombuffer(bytes(m.buffers[t.buffer].data), np.float16).astype(np.float32)
            b = S.BufferT(); b.data = np.frombuffer(f.tobytes(), np.uint8)
            m.buffers.append(b); o.buffer = len(m.buffers) - 1
            continue
        if c == O.RELU and op.inputs[0] in prod:
            p = prod[op.inputs[0]]
            uses = sum(list(map(int, x.inputs)).count(op.inputs[0]) for x in g.operators)
            if uses == 1 and p.builtinOptions.fusedActivationFunction == 0:
                p.builtinOptions.fusedActivationFunction = S.ActivationFunctionType.RELU
                p.outputs = op.outputs
                prod[int(op.outputs[0])] = p
                continue
        ops.append(op)
        if c in (O.ADD, O.CONV_2D, O.DEPTHWISE_CONV_2D):
            prod[int(op.outputs[0])] = op
    g.operators = ops
    used = sorted({int(i) for o in ops for i in list(o.inputs) + list(o.outputs) if i >= 0}
                  | set(map(int, g.inputs)) | set(map(int, g.outputs)))
    idx = {o: n for n, o in enumerate(used)}
    g.tensors = [g.tensors[i] for i in used]
    live = {t.buffer for t in g.tensors} | {x.buffer for x in m.metadata or []}
    for n, b in enumerate(m.buffers):  # drop the fp16 originals
        if n not in live: b.data = None
    for o in ops:
        o.inputs = [idx.get(int(i), -1) for i in o.inputs]; o.outputs = [idx[int(i)] for i in o.outputs]
    g.inputs, g.outputs = [idx[int(i)] for i in g.inputs], [idx[int(i)] for i in g.outputs]
    for sd in m.signatureDefs or []:
        for tm in list(sd.inputs) + list(sd.outputs):
            tm.tensorIndex = idx[tm.tensorIndex]
    b = flatbuffers.Builder(1 << 20); b.Finish(m.Pack(b), b"TFL3")
    open(dst, "wb").write(bytes(b.Output()))


def run(model, rgb):
    it = Interpreter(model, experimental_op_resolver_type=OpResolverType.BUILTIN_REF); it.allocate_tensors()
    i = it.get_input_details()[0]
    x = rgb[None].astype(np.float32) / 127.5 - 1
    if i["dtype"] == np.int8:
        s, z = i["quantization"]; x = np.clip(np.round(x / s) + z, -128, 127).astype(np.int8)
    it.set_tensor(i["index"], x); it.invoke()
    out = {}
    for d in it.get_output_details():
        y = it.get_tensor(d["index"])
        if d["dtype"] == np.int8:
            s, z = d["quantization"]; y = (y.astype(np.float32) - z) * s
        out[d["shape"][-1]] = y
    return out[16], out[1]


def augment(paths, n, rng):
    imgs = [cv2.imread(p) for p in paths]
    for k in range(n):
        im = imgs[k % len(imgs)]
        rgb, (sc, px, py) = bf.letterbox(im)
        if k >= len(imgs):  # random crop / flip / brightness
            h, w = im.shape[:2]; s = int(min(h, w) * rng.uniform(0.45, 1.0))
            y, x = rng.integers(0, h - s + 1), rng.integers(0, w - s + 1)
            c = im[y:y + s, x:x + s]
            if rng.random() < .5: c = c[:, ::-1]
            c = np.clip(c * rng.uniform(.6, 1.4) + rng.uniform(-20, 20), 0, 255).astype(np.uint8)
            rgb, _ = bf.letterbox(np.ascontiguousarray(c))
        yield rgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="build/npu"); ap.add_argument("--calib", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True); ap.add_argument("--n", type=int, default=120)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    f16, f32, i8 = (os.path.join(a.out, f"blazeface_{x}.tflite") for x in ("f16", "f32", "int8"))
    if not os.path.exists(f16): urllib.request.urlretrieve(URL, f16)
    fold(f16, f32)
    it = Interpreter(f32); sig = next(iter(it.get_signature_list().items())) if it.get_signature_list() else None
    key, inp = (sig[0], sig[1]["inputs"][0]) if sig else (None, it.get_input_details()[0]["name"])
    data = {key: [{inp: r[None].astype(np.float32) / 127.5 - 1} for r in augment(a.calib, a.n, np.random.default_rng(1))]}
    q = quantizer.Quantizer(f32, recipe.static_wi8_ai8())
    # calibrate() keeps a moving average of min/max, which clips the rare positive logits (scores would
    # saturate at 0.5). Calibrate image by image and merge into the true global range instead.
    qsv = {}
    for sample in data[key]:
        for t, r in q.calibrate({key: [sample]}).items():
            if t not in qsv: qsv[t] = dict(r)
            elif r:
                qsv[t]["min"] = np.minimum(qsv[t]["min"], r["min"]); qsv[t]["max"] = np.maximum(qsv[t]["max"], r["max"])
    open(i8, "wb").write(q.quantize(qsv).quantized_model)
    print(f"sizes: f16 {os.path.getsize(f16)}  int8 {os.path.getsize(i8)} bytes")
    for p in a.test:
        rgb, _ = bf.letterbox(cv2.imread(p)); F = bf.decode(*run(f16, rgb)); F2 = bf.decode(*run(f32, rgb)); Q = bf.decode(*run(i8, rgb))
        ious = [max([bf.iou(f, x) for x in Q], default=0) for f in F]
        print(f"{os.path.basename(p):28s} float {len(F)} (folded {len(F2)})  int8 {len(Q)}  IoU " + " ".join(f"{i:.3f}" for i in ious)
              + "  score " + " ".join(f"{f[4]:.2f}/{x[4]:.2f}" for f, x in zip(F, Q)))


if __name__ == "__main__":
    main()
