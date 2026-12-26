#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""How much of the MAC array the models use.

  utilization.py [model ...]            the coprocessor (rtl/cop) in every size that was simulated (make npu-cop-models [N= CORES= ..]), against npu_core.v
  utilization.py --why [model ...]      npu_core.v: where the rest goes, and what a cycle model expected from the changes that led to rtl/cop

Needs build/npu/bench (make npu-zoo npu-arch npu-public). Measured: MACs of the .tflite file / (multipliers x simulated cycles in which an
engine is busy). The columns of --why come from a cycle model per layer; "model" shows how well it matches the simulation.
"""
import pathlib
import re
import sys

from ai_edge_litert import schema_py_generated as S

ROOT = pathlib.Path(__file__).resolve().parents[2]
NPU = ROOT / "build/npu"
OPS = {v: k for k, v in vars(S.BuiltinOperator).items() if isinstance(v, int)}
up8 = lambda n: (n + 7) // 8
ELEMENT = {"ADD": 2, "SUB": 2, "MUL": 2, "SQUARED_DIFFERENCE": 2}
UNARY = {"LOGISTIC", "TANH", "HARD_SWISH", "RELU", "RELU6", "LEAKY_RELU", "QUANTIZE", "ELU", "GELU", "EXP", "SQRT", "RSQRT"}
COPY = {"PAD", "PADV2", "CONCATENATION", "TRANSPOSE", "SPLIT", "SPLIT_V", "STRIDED_SLICE", "SLICE", "PACK", "RESIZE_NEAREST_NEIGHBOR", "SPACE_TO_DEPTH", "DEPTH_TO_SPACE"}


def layers(path):
    """(operator, MACs, parameters) of every operator"""
    m = S.ModelT.InitFromObj(S.Model.GetRootAs(open(path, "rb").read(), 0))
    sg = m.subgraphs[0]
    shape = lambda t: [int(x) for x in sg.tensors[t].shape] if sg.tensors[t].shape is not None else []
    size = lambda s: int(__import__("math").prod(s))
    for o in sg.operators:
        c = m.operatorCodes[o.opcodeIndex]
        op = OPS[max(c.builtinCode, c.deprecatedBuiltinCode)]
        i, s, b = [int(t) for t in o.inputs], shape(int(o.outputs[0])), o.builtinOptions
        if op in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            w, x = shape(i[1]), shape(i[0])
            dw = op[0] == "D"
            yield op, size(s) * w[1] * w[2] * (1 if dw else w[3]), dict(kh=w[1], kw=w[2], px=s[0] * s[1] * s[2], oc=s[3], ic=w[3], s=b.strideW, multi=dw and x[3] != s[3])
        elif op == "TRANSPOSE_CONV":
            w, x = shape(i[1]), shape(i[2])
            yield op, size(x) * w[0] * w[1] * w[2], dict(kh=w[1], kw=w[2], px=s[1] * s[2], oc=s[3], ic=w[3], s=1, share=b.strideH * b.strideW)
        elif op == "FULLY_CONNECTED":
            w = shape(i[1])
            px = max(1, size(s) // w[0])
            yield op, w[0] * w[1] * px, dict(kh=1, kw=1, px=px, oc=w[0], ic=w[1], s=1)
        elif op == "BATCH_MATMUL":
            a = shape(i[0])
            k = a[-2] if b.adjX else a[-1]
            yield op, size(s) * k, dict(kh=1, kw=1, px=size(s) // s[-1], oc=s[-1], ic=k, s=1, batch=size(s[:-2]))
        elif op in ("MAX_POOL_2D", "AVERAGE_POOL_2D"):
            yield op, 0, dict(kh=b.filterHeight, kw=b.filterWidth, px=s[1] * s[2], oc=s[3], s=b.strideW)
        else:
            yield op, 0, dict(n=size(s) if op not in ("SPLIT", "SPLIT_V") else size(shape(i[-1] if op == "SPLIT" else i[0])))


def cycles(op, p, new=(), n=8, parts=False):
    """Core cycles of a layer on an n x n array with an n-byte memory port (n = 8: npu_core.v).
    new: "dw"    window registers for depthwise: one kernel row a cycle, older pixels of the row come from registers
         "out"   n results a cycle and a write port of its own (now: n / 4, and writes stall reads)
         "wt"    weights are loaded while the layer before is computed (now: on the same port, before the layer)
         "elem"  n lanes for element-wise operators and copies (now: n / 4, n / 2)
    parts: (loading weights, computing) instead of the sum"""
    up = lambda v: -(-v // n)
    drain, stall = (1, 0) if "out" in new else (4, 2)
    load = work = 0
    if op in ("CONV_2D", "FULLY_CONNECTED", "TRANSPOSE_CONV", "BATCH_MATMUL"):
        kw = p["kh"] * p["kw"] * up(p["ic"])
        load = p.get("batch", 1) * (p["oc"] * kw + 1.5 * p["oc"] * 8 / n + 150)
        if "share" in p:                                      # kernel positions between the input pixels do not exist
            kw = max(1, -(-kw // p["share"]))
        work = p["px"] * up(p["oc"]) * max(kw + stall, drain)
    elif op in ("DEPTHWISE_CONV_2D", "AVERAGE_POOL_2D", "MAX_POOL_2D"):
        k = p["kh"] * p["kw"]
        load = 150 + (up(p["oc"]) * k + 1.5 * p["oc"] * 8 / n if op[0] == "D" else 0)
        if "dw" in new and p["kw"] <= 8:
            k = p["kh"] * min(p["s"], p["kw"])
        work = p["px"] * up(p["oc"]) * max(k + stall, drain)
    elif op in ELEMENT:
        work = p["n"] / n * (2 if "elem" in new else 5)
    elif op in UNARY:
        work = p["n"] / n * (1 if "elem" in new else 5)
    elif op in COPY:
        work = p["n"] / n * (1 if "elem" in new else 2)
    if parts:
        return load, work
    return max(load, work) if "wt" in new else load + work


ALL = ("dw", "out", "wt", "elem")


def simulated(name):
    f = next((p for p in (NPU / "bench" / f"{name}_sdram/soc.txt", NPU / "bench" / name / "soc.txt") if p.exists()), None)
    if not f:
        return {}                                                     # not run on the LiteX SoC
    return {q[1]: int(q[2]) for q in re.finditer(r"^  (\w+)\s+x\d+\s+\d+ cycles, NPU (\d+)", f.read_text(errors="ignore"), re.M)}


def models(names):
    runs = sorted((NPU / "bench_cop").glob("n8c1r8*/*/cop.txt"))
    for n in names or sorted({f.parent.name for f in runs}):
        path = next((p for p in (*(f.parent / "model.tflite" for f in runs if f.parent.name == n), *(NPU / d / f"{n}.tflite" for d in ("arch", "survey", "zoo", "apps", "made"))) if p.exists()), None)
        if path:
            yield n, list(layers(path)), simulated(n)


def measured(names):
    """array use, speed-up of the engines over npu_core.v and all cycles (with DRAM), for every size in build/npu/bench_cop"""
    sizes = sorted((d for d in (NPU / "bench_cop").iterdir() if re.match(r"n\d+c\d+r\d+k", d.name)), key=lambda d: [int(x) for x in re.findall(r"\d+", d.name)[:2]][::-1])
    print(f"{'':38}{'MACs':>7} | old core |" + "|".join(f" {d.name:^31}" for d in sizes) + f"\n{'model':38}{'M':>7} | in use   |" + "|".join(" in use  engines   all cycles   " for _ in sizes))
    for n, L, sim in models(names):
        macs, old, cells = sum(m for _, m, _ in L), sum(sim.values()), []
        for d in sizes:
            f = d / n / "cop.txt"
            t = f.read_text(errors="ignore") if f.exists() else ""
            q, frames = re.search(r"^cop: (\d+) cycles, core busy (\d+)", t, re.M), 1 + len(re.findall(r"^frame \d+:", t, re.M))    # COP_FRAMES
            total, busy = (int(q[1]) / frames, int(q[2]) / frames) if q else (0, 0)
            size, cores = (int(x) for x in re.findall(r"\d+", d.name)[:2])
            cells.append(f"  {100 * macs / (size * size * cores) / busy:3.0f}%   {f'{old / busy:5.2f}x' if old else '   -  '}  {total:11,.0f}   " if busy else " " * 32)
        print(f"{n[:37]:38}{macs / 1e6:7.1f} | {f'{100 * macs / 64 / old:4.0f}%' if old else '   - '}    |" + "|".join(cells))


def main():
    names = [a for a in sys.argv[1:] if a != "--why"]
    if "--why" not in sys.argv:
        return measured(names)
    print(f"{'':38}{'MACs':>7} | array used, simulated     | model |  lost cycles, % of all (model)              | speed-up of the core, 64 MACs")
    print(f"{'model':38}{'M':>7} | all   conv depthw. matmul | error | depthw. output weights shape  no-MAC  other | dw    +output +weights +8 lanes | limit")
    for n, L, sim in models(names):
        if not sim:                                           # this comparison needs a run on the LiteX SoC
            continue
        total, macs = sum(sim.values()), sum(m for _, m, _ in L)
        used = lambda *k: (lambda c, m: f"{100 * m / 64 / c:4.0f}%" if c and m else "    -")(sum(sim.get(x, 0) for x in k), sum(m for o, m, _ in L if o in k))
        base = sum(cycles(o, p) for o, _, p in L)
        err = (base - total) / total
        lost = dict(dw=0, out=0, wt=0, shape=0, none=0)
        for o, m, p in L:
            load, work = cycles(o, p, parts=True)
            if not m:
                lost["none"] += load + work
            elif o == "DEPTHWISE_CONV_2D":
                lost["dw"] += load + work - m / 64
            else:
                w1 = cycles(o, p, ("out",), parts=True)[1]
                lost["wt"] += load
                lost["out"] += work - w1
                lost["shape"] += w1 - m / 64
        row = f"{n[:37]:38}{macs / 1e6:7.1f} | {100 * macs / 64 / total:3.0f}% {used('CONV_2D', 'TRANSPOSE_CONV')} {used('DEPTHWISE_CONV_2D')}  {used('FULLY_CONNECTED', 'BATCH_MATMUL')} | {100 * err:+4.0f}% | "
        if abs(err) > 0.1:                                    # LSTM, PRELU, dilated layers: not in the cycle model
            print(row + f"{'(not modelled well enough)':43} |{'':33}| {total / (macs / 64) if macs else 0:5.1f}x")
            continue
        steps = [base / sum(cycles(o, p, ALL[:k]) for o, _, p in L) for k in (1, 2, 3, 4)]
        print(row + " ".join(f"{100 * v / base:5.0f}%" for v in lost.values()) + f" {100 * abs(err):5.0f}%  | {steps[0]:4.2f}x {steps[1]:5.2f}x  {steps[2]:5.2f}x   {steps[3]:5.2f}x  | {total / (macs / 64):5.1f}x")
    print("\nLarger arrays (cycle model): share of the MACs in use, and speed-up over today's core\n"
          f"{'model':38}| 1 x 16x16 as is | 1 x 16x16 changed | 1 x 32x32 as is | 1 x 32x32 changed | 4 x 16x16 changed")
    for n, L, sim in models(names):
        base, macs = sum(cycles(o, p) for o, _, p in L), sum(m for _, m, _ in L)
        if not sim or abs(base / sum(sim.values()) - 1) > 0.1:
            continue
        cells = []
        for size, new, cores in ((16, (), 1), (16, ALL, 1), (32, (), 1), (32, ALL, 1), (16, ALL, 4)):
            c = sum(cycles(o, p, new, size) for o, _, p in L) / cores        # cores share the rows of a layer evenly
            cells.append(f"{100 * macs / (size * size * cores) / c:4.0f}%  {base / c:5.1f}x")
        print(f"{n[:37]:38}|  " + "    | ".join(cells))


if __name__ == "__main__":
    main()
