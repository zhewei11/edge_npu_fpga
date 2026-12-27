#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""What a model costs on the NPU: weights, MACs, tensor memory, SDRAM traffic, time per inference.

  survey.py            all models (build/npu/zoo, build/npu/survey, and graphs rebuilt from papers)
  survey.py --check    cycle model against the full-system simulations in build/npu/bench

The cycle model follows npu_core.v (one 64-bit memory port, 8 bytes a cycle) plus the CPU time per operator
measured in simulation. Models whose tensors do not fit on chip are processed in parts through SDRAM. Where a
full-system simulation exists (make npu-zoo, npu-arch, npu-public) its time is used and compared with the cycle
model; the others are projections. The cycle model leaves out float post-processing and is optimistic for models
with many operators on the CPU.
"""
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
NPU = ROOT / "build/npu"
CLK = 50e6
CHIP_TENSORS = 512 * 1024      # what 896 KB leaves for tensors next to code, buffers and stack
DRAM_BPC = 2.7                 # bytes per cycle, measured: person_detect and ad_autoencoder with weights in SDRAM
CPU_OP = dict(CONV=3400, DW=3400, FC=3400, ADD=2200, MUL=2200, LUT=2200, POOL=2600, COPY=1500)
CPU_ELEM = dict(SOFTMAX=900, OTHER=12)           # cycles per output value


class Graph:
    """ops: (kind, input tensors, output tensor, parameters); tensors: name -> bytes"""

    def __init__(self, name):
        self.name, self.ops, self.t, self.inputs, self.outputs = name, [], {}, [], []

    def op(self, kind, ins, out, size, **p):
        self.t[out] = size
        self.ops.append((kind, ins, out, p))
        return out


def cycles(kind, p, size):
    """NPU cycles of one operator, 0 if it runs on the CPU"""
    up8 = lambda n: (n + 7) // 8
    if kind in ("CONV", "FC"):
        kw = p["kh"] * p["kw"] * up8(p["ic"])
        g = up8(p["oc"])
        return p["oc"] * kw + 3 * p["oc"] // 2 + p["oh"] * p["ow"] * g * (kw + 2) + 150         # +2: writing a result word stalls two reads
    if kind == "DW":
        g = up8(p["oc"])
        return g * p["kh"] * p["kw"] + 3 * p["oc"] // 2 + p["oh"] * p["ow"] * g * (p["kh"] * p["kw"] + 2) + 150
    if kind == "POOL":
        return p["oh"] * p["ow"] * up8(p["oc"]) * (p["kh"] * p["kw"] + 1)
    if kind in ("ADD", "MUL"):
        return size * 5 // 8                      # two operand reads and a write per 8 values, 2 values a cycle
    if kind == "LUT":
        return size * 5 // 8
    if kind == "COPY":
        return size // 4
    return 0


def analyse(g, bench=None):
    last = {}
    for i, (_, ins, out, _) in enumerate(g.ops):
        for x in ins:
            last[x] = i
        last.setdefault(out, i)
    for x in g.outputs:
        last[x] = len(g.ops)
    born = {x: -1 for x in g.inputs} | {op[2]: i for i, op in enumerate(g.ops)}
    macs = weights = npu = cpu = post = spill = peak = 0
    kinds = {}
    lastmac = max(i for i, op in enumerate(g.ops) if op[0] in ("CONV", "DW", "FC"))
    for i, (kind, ins, out, p) in enumerate(g.ops):
        if kind == "OTHER" and i > lastmac:       # float post-processing: would be done on the few boxes above a threshold
            continue
        live = sum(g.t[x] for x in born if born[x] <= i <= last.get(x, -1))
        peak = max(peak, live)
        m = p.get("macs", 0)
        c = cycles(kind, p, g.t[out])
        macs, weights, npu = macs + m, weights + p.get("wt", 0), npu + c
        if kind in CPU_OP:
            cpu += CPU_OP[kind]
        else:
            post += CPU_ELEM.get(kind, CPU_ELEM["OTHER"]) * g.t[out]        # softmax, box decoding, resizing
        k = kinds.setdefault(kind, [0, 0])
        k[0], k[1] = k[0] + 1, k[1] + c
        if live > CHIP_TENSORS:
            spill += sum(g.t[x] for x in ins) + g.t[out]
    return dict(name=g.name, macs=macs, weights=weights, peak=peak, npu=npu, cpu=cpu, post=post, spill=spill, kinds=kinds, input=sum(g.t[x] for x in g.inputs))


# ---------------------------------------------------------------- .tflite files
def tflite(path, name):
    from ai_edge_litert import schema_py_generated as S
    m = S.ModelT.InitFromObj(S.Model.GetRootAs(open(path, "rb").read(), 0))
    sg = m.subgraphs[0]
    ops = {v: k for k, v in vars(S.BuiltinOperator).items() if isinstance(v, int)}
    size = {S.TensorType.FLOAT32: 4, S.TensorType.INT32: 4, S.TensorType.INT16: 2, S.TensorType.INT64: 8, S.TensorType.BOOL: 1}
    const = lambda t: m.buffers[sg.tensors[t].buffer].data is not None and len(m.buffers[sg.tensors[t].buffer].data) > 0
    shape = lambda t: [int(x) for x in sg.tensors[t].shape] if sg.tensors[t].shape is not None else []

    def bytes_of(t):
        n = size.get(sg.tensors[t].type, 1)
        for d in shape(t):
            n *= d
        return n
    g = Graph(name)
    g.inputs = [int(t) for t in sg.inputs]
    for t in g.inputs:
        g.t[t] = bytes_of(t)
    g.outputs = [int(t) for t in sg.outputs]
    unary = {"LOGISTIC", "TANH", "HARD_SWISH", "RELU", "RELU6", "LEAKY_RELU", "QUANTIZE", "ELU"}
    for o in sg.operators:
        c = m.operatorCodes[o.opcodeIndex]
        op = ops[max(c.builtinCode, c.deprecatedBuiltinCode)]
        ins = [int(t) for t in o.inputs if t >= 0]
        act = [t for t in ins if not const(t) and t in g.t]
        out, s = int(o.outputs[0]), shape(int(o.outputs[0]))
        for extra in o.outputs[1:]:
            g.t[int(extra)] = bytes_of(int(extra))
        p, kind = {}, "OTHER"
        if op in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            w = shape(ins[1])
            n = w[0] * w[1] * w[2] * w[3]
            dw = op != "CONV_2D"
            p = dict(kh=w[1], kw=w[2], oh=s[1], ow=s[2], oc=s[3], ic=1 if dw else w[3], wt=n + 4 * s[3],
                     macs=s[1] * s[2] * (w[1] * w[2] * w[3] if dw else n))
            kind = "DW" if dw and shape(ins[0])[3] == s[3] else "CONV"
        elif op == "FULLY_CONNECTED":
            w = shape(ins[1])
            batch = max(1, bytes_of(out) // w[0]) if const(ins[1]) else 1
            p = dict(kh=1, kw=1, oh=1, ow=batch, oc=w[0], ic=w[1], wt=w[0] * w[1] + 4 * w[0] if const(ins[1]) else 0, macs=w[0] * w[1] * batch)
            kind = "FC"
        elif op in ("MAX_POOL_2D", "AVERAGE_POOL_2D"):
            b = o.builtinOptions
            p = dict(kh=b.filterHeight, kw=b.filterWidth, oh=s[1], ow=s[2], oc=s[3])
            kind = "POOL"
        elif op in ("ADD", "SUB", "MUL"):
            kind = "ADD" if op != "MUL" else "MUL"
        elif op in unary:
            kind = "LUT"
        elif op in ("PAD", "CONCATENATION", "RESIZE_NEAREST_NEIGHBOR"):
            kind = "COPY"
        elif op == "RESHAPE":
            kind = "COPY"
        elif op == "SOFTMAX":
            kind = "SOFTMAX"
        g.op(kind, act, out, bytes_of(out), **p)
    return g


# ---------------------------------------------------------------- graphs rebuilt from their publications
class Net:
    def __init__(self, name, h, w, c):
        self.g, self.n = Graph(name), 0
        self.g.inputs, self.g.t["in"] = ["in"], h * w * c
        self.x = ("in", h, w, c)

    def _add(self, kind, ins, h, w, c, **p):
        self.n += 1
        return (self.g.op(kind, [i[0] for i in ins], f"t{self.n}", h * w * c, **p), h, w, c)

    def conv(self, x, c, k=1, s=1, act=True, dw=False, valid=False, bn=True):
        n, h, w, ic = x
        oh, ow = ((h - k) // s + 1, (w - k) // s + 1) if valid else (-(-h // s), -(-w // s))
        ci = 1 if dw else ic
        wt = k * k * ci * c
        self.params = getattr(self, "params", 0) + wt + (2 * c if bn else c)
        y = self._add("DW" if dw else "CONV", [x], oh, ow, c, kh=k, kw=k, oh=oh, ow=ow, oc=c, ic=ci, wt=wt + 4 * c, macs=wt * oh * ow)
        return self._add("LUT", [y], oh, ow, c) if act else y

    def cat(self, *xs):
        return self._add("COPY", xs, xs[0][1], xs[0][2], sum(x[3] for x in xs))

    def add(self, a, b):
        return self._add("ADD", [a, b], *a[1:])

    def split(self, x):
        return [self._add("COPY", [x], x[1], x[2], x[3] // 2) for _ in range(2)]

    def up(self, x):
        return self._add("COPY", [x], 2 * x[1], 2 * x[2], x[3])

    def pool(self, x, k):
        return self._add("POOL", [x], *x[1:], kh=k, kw=k, oh=x[1], ow=x[2], oc=x[3])


def yolov8n(size):
    m = Net(f"Object detection YOLOv8n {size}", size, size, 3)

    def c2f(x, c, n, short):
        y = m.split(m.conv(x, c))
        for _ in range(n):
            z = m.conv(m.conv(y[-1], c // 2, 3), c // 2, 3)
            y.append(m.add(y[-1], z) if short else z)
        return m.conv(m.cat(*y), c)
    x = m.conv(m.x, 16, 3, 2)
    x = c2f(m.conv(x, 32, 3, 2), 32, 1, True)
    p3 = c2f(m.conv(x, 64, 3, 2), 64, 2, True)
    p4 = c2f(m.conv(p3, 128, 3, 2), 128, 2, True)
    x = c2f(m.conv(p4, 256, 3, 2), 256, 1, True)
    y = [m.conv(x, 128)]
    for _ in range(3):
        y.append(m.pool(y[-1], 5))
    p5 = m.conv(m.cat(*y), 256)
    n4 = c2f(m.cat(m.up(p5), p4), 128, 1, False)
    n3 = c2f(m.cat(m.up(n4), p3), 64, 1, False)
    o4 = c2f(m.cat(m.conv(n3, 64, 3, 2), n4), 128, 1, False)
    o5 = c2f(m.cat(m.conv(o4, 128, 3, 2), p5), 256, 1, False)
    for f in (n3, o4, o5):
        for c, last in ((64, 64), (80, 80)):
            m.g.outputs.append(m.conv(m.conv(m.conv(f, c, 3), c, 3), last, act=False, bn=False)[0])
    return m


def mobilefacenet():
    m = Net("Face recognition MobileFaceNet 112", 112, 112, 3)
    x = m.conv(m.x, 64, 3, 2)
    x = m.conv(x, 64, 3, dw=True)
    for t, c, n, s in ((2, 64, 5, 2), (4, 128, 1, 2), (2, 128, 6, 1), (4, 128, 1, 2), (2, 128, 2, 1)):
        for i in range(n):
            st = s if i == 0 else 1
            h = x[3] * t
            y = m.conv(m.conv(m.conv(x, h), h, 3, st, dw=True), c, act=False)
            x = m.add(x, y) if st == 1 and x[3] == c else y
    x = m.conv(x, 512)
    x = m.conv(x, 512, 7, act=False, dw=True, valid=True)
    m.g.outputs = [m.conv(x, 128, act=False)[0]]
    return m


# ---------------------------------------------------------------- reports
def measured(name):
    f = NPU / "bench" / name / "soc.txt"
    t = f.read_text(errors="replace") if f.exists() else ""
    r = re.search(r"^time infer (\d+) npu (\d+)", t, re.M)
    return (int(r[1]), int(r[2])) if r else None


def measured_face():
    """BlazeFace: first frame of the newest run of make npu-sim"""
    for f in sorted((NPU / "fw").glob("run_*/soc.txt"), key=lambda f: f.stat().st_mtime, reverse=True):
        r = re.search(r"^time pre \d+ infer (\d+) npu (\d+)", f.read_text(errors="replace"), re.M)
        if r:
            return int(r[1]), int(r[2])
    return None


# file under build/npu and name in the table (None: only used by --check), simulation in build/npu/bench
ZOO = [("ad_autoencoder", "Anomalous sound AutoEncoder"), ("kws_ds_cnn", "Keyword spotting DS-CNN"), ("ic_resnet8", None),
       ("person_detect", None), ("vww_mobilenet", "Person presence MobileNetV1 0.25")]
FILES = [("tf2_mobilenet_v2_1.0_224_ptq", "Image classification MobileNetV2 224"), ("movenet_single_pose_lightning_ptq", "Human pose MoveNet Lightning 192"),
         ("tf2_ssd_mobilenet_v2_coco17_ptq", "Object detection SSD-MobileNetV2 300"), ("tfhub_tf2_resnet_50_imagenet_ptq", "Image classification ResNet-50 224")]
# inferences per second that count as real time
RATE = {"Anomalous sound AutoEncoder": 10, "Keyword spotting DS-CNN": 10, "Face recognition MobileFaceNet 112": 5}      # others: 30 per second


# simulated with the same layers and random weights (make npu-arch)
SAME_LAYERS = {"Face recognition MobileFaceNet 112": "mobilefacenet_112_sdram", "Object detection YOLOv8n 320": "yolov8n_320_sdram"}


def llm(name, dim, hidden, layers, kv, vocab, rate):
    """Llama decoder, one token: every weight is used once"""
    n = vocab * dim + layers * (2 * dim * dim + 2 * dim * kv + 3 * dim * hidden)
    return dict(name=name, input=4, macs=n, weights=n, peak=0, npu=n / 8 * 1.12, dram=n, cycles=n / 2.57, rate=rate, fits=False)   # 1.12, 2.57: stories15M simulation


def check():
    rows = [(analyse(tflite(NPU / f"zoo/{f}.tflite", f)), measured(f)) for f, _ in ZOO]
    if measured_face():
        rows.append((analyse(tflite(NPU / "blazeface_int8.tflite", "blazeface")), measured_face()))
    for r, (tot, npu) in rows:
        print(f"{r['name']:16s} NPU model {r['npu']:8d} sim {npu:8d} {100 * r['npu'] / npu - 100:+5.1f}% | total model {r['npu'] + r['cpu'] + r['post']:8d} sim {tot:8d} "
              f"{100 * (r['npu'] + r['cpu'] + r['post']) / tot - 100:+5.1f}%  {r['kinds']}")


def main():
    if "--check" in sys.argv:
        return check()
    graphs = [(tflite(NPU / f"zoo/{f}.tflite", n), measured(f)) for f, n in ZOO if n]
    graphs.append((tflite(NPU / "blazeface_int8.tflite", "Face detection BlazeFace 128"), measured_face()))
    graphs += [(tflite(NPU / f"survey/{f}.tflite", n), measured(f + "_sdram")) for f, n in FILES]
    for net in (mobilefacenet(), yolov8n(320), yolov8n(640)):
        print(f"{net.g.name}: rebuilt with {net.params / 1e6:.2f} M parameters, {sum(o[3].get('macs', 0) for o in net.g.ops) / 1e6:.0f} M MACs")
        graphs.append((net.g, measured(SAME_LAYERS.get(net.g.name, "-"))))
    out = []
    for g, sim in graphs:
        r = analyse(g)
        r["fits"] = r["peak"] <= CHIP_TENSORS
        r["dram"] = (r["weights"] if not r["fits"] else 0) + r["spill"]
        r["model_cycles"] = r["npu"] + r["cpu"] + (r["post"] if r["fits"] else 0) + r["dram"] / DRAM_BPC
        r["cycles"] = sim[0] if sim else r["model_cycles"]
        r["simulated"] = bool(sim)
        r["rate"] = RATE.get(g.name, 30)
        out.append(r)
    out.append(llm("LLM stories15M", 288, 768, 6, 288, 32000, 5) | dict(cycles=6.11e6, simulated=True))
    out.append(llm("LLM SmolLM2-135M", 576, 1536, 30, 192, 49152, 5) | dict(simulated=False))
    print(f"{'':38s} {'input':>8s} {'weights':>8s} {'MMAC':>7s} {'tensors':>8s} {'SDRAM/inf':>9s} | {'ms':>7s} {'per s':>6s} | rate  MB/s   MMAC/s  MACs@100MHz")
    for r in out:
        r["ms"] = 1e3 * r["cycles"] / CLK
        r["per_s"] = 1e3 / r["ms"]
        r["need_mbs"] = r["dram"] * r["rate"] / 1e6
        r["need_macs"] = r["npu"] * 64 * r["rate"] / 100e6       # MAC units at 100 MHz, at the same utilisation
        print(f"{r['name']:38s} {r['input'] / 1e3:7.0f}K {r['weights'] / 1e6:7.2f}M {r['macs'] / 1e6:7.1f} {r['peak'] / 1e6:7.2f}M {r['dram'] / 1e6:8.2f}M | "
              f"{r['ms']:7.1f} {r['per_s']:6.1f} | {r['rate']:3d} {r['need_mbs']:6.0f} {r['macs'] * r['rate'] / 1e6:8.0f} {r['need_macs']:8.0f}  {'simulated' if r['simulated'] else 'projected'}"
              + (f" (cycle model {100 * r['model_cycles'] / r['cycles'] - 100:+.0f}%)" if r['simulated'] and 'model_cycles' in r else ''))
    (NPU / "survey.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
