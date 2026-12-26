#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stimulus generator + result checker for the NVDLA co-simulation (hw/tb/nvdla_ss).

  prep   : camera frames (raw 320x240 RGB), per-network int8 FEATURE_X8 input tensors taken
           from real MTCNN traffic, fp32 reference outputs of the rewritten networks and
           fp32 reference face boxes.
  net    : compare the tensors dumped by `Vnvdla_subsystem +net=...` against the fp32 reference.
  app    : compare the faces found by the C application on NVDLA (+json=...) against the
           fp32 python pipeline.

  python tools/sim/cosim_check.py prep
  python tools/sim/cosim_check.py net --net pnet_s0 --outdir build/sim/out
  python tools/sim/cosim_check.py app --json build/sim/nvdla_ss/result.json --ref build/sim/cases/test1.ref.json
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "model"))
import caffe_net as CN  # noqa: E402
import mtcnn_ref as M  # noqa: E402
from caffe_net import CaffeNet  # noqa: E402

KIND_OUTS = {"pnet": ("conv4-1", "conv4-2"), "rnet": ("conv5-1", "conv5-2"),
             "onet": ("conv6-1", "conv6-2", "conv6-3")}
# largest accepted 99th percentile of |nvdla - INT8 model|: (face logits, box and landmark offsets in box widths);
# not 0, because the INT8 model below is not bit-exact
TOLERANCE = {"pnet": (1.0, 0.08), "rnet": (0.5, 0.04), "onet": (0.25, 0.025)}


# ---------------------------------------------------------------------------
# FEATURE_X8 helpers: element (c, y, x) at (c//8)*surf_stride + y*line_stride + x*8 + c%8
# ---------------------------------------------------------------------------
def pack_x8(t: np.ndarray, d: dict) -> bytes:
    """t: int8 (C, H, W) -> bytes of size d['size']."""
    c, h, w = t.shape
    buf = np.zeros(d["size"], np.int8)
    for ci in range(c):
        base = (ci // 8) * d["surf_stride"] + ci % 8
        for y in range(h):
            o = base + y * d["line_stride"]
            buf[o: o + w * 8: 8] = t[ci, y]
    return buf.tobytes()


def unpack_x8(raw: bytes, d: dict) -> np.ndarray:
    a = np.frombuffer(raw, np.int8)
    out = np.zeros((d["c"], d["h"], d["w"]), np.int8)
    for ci in range(d["c"]):
        base = (ci // 8) * d["surf_stride"] + ci % 8
        for y in range(d["h"]):
            o = base + y * d["line_stride"]
            out[ci, y] = a[o: o + d["w"] * 8: 8]
    return out


def load_frame(path: str, fw: int, fh: int) -> np.ndarray:
    bgr = cv2.imread(path)
    if bgr is None:
        raise SystemExit(f"cannot read {path}")
    return np.ascontiguousarray(M.resize_bilinear_u8_fast(np.ascontiguousarray(bgr[:, :, ::-1]), fh, fw))


def load_nets(models: str, manifest: dict) -> dict:
    nets = {}
    for n in manifest["networks"]:
        d = os.path.join(models, n["name"])
        nets[n["name"]] = CaffeNet.load(os.path.join(d, n["name"] + ".prototxt"),
                                        os.path.join(d, n["name"] + ".caffemodel"))
    return nets


def fp32_runners(nets: dict, manifest: dict):
    """Runners on the rewritten networks with the int8-style input the MCU produces."""
    s_in = manifest["input_scale"]
    pnets = [n["name"] for n in manifest["networks"] if n["kind"] == "pnet"]

    def inp(im):
        return M.to_net_input_int8(im).astype(np.float32) * s_in

    def run_pnet(si, im):
        r = nets[pnets[si]].forward({"data": inp(im)}, keep_all=False)
        return r["conv4-1"][0].transpose(0, 2, 1), r["conv4-2"][0].transpose(0, 2, 1)

    def run_rnet(im):
        r = nets["rnet"].forward({"data": inp(im)}, keep_all=False)
        return r["conv5-1"].reshape(-1), r["conv5-2"].reshape(-1)

    def run_onet(im):
        r = nets["onet"].forward({"data": inp(im)}, keep_all=False)
        return tuple(r[o].reshape(-1) for o in KIND_OUTS["onet"])

    return {"pnet": run_pnet, "rnet": run_rnet, "onet": run_onet}


def cfg_from(manifest: dict) -> M.MtcnnConfig:
    return M.MtcnnConfig(min_size=manifest["min_size"], factor=manifest["factor"],
                         thresholds=tuple(manifest["thresholds"]))


def fake_quant_forward(net: CaffeNet, calib: dict, x: np.ndarray) -> dict:
    """INT8 emulation of what the NVDLA compiler builds: weights per-kernel (output channel)
    symmetric int8, every layer output rounded/clipped to its calibration scale.
    Not bit-exact (NVDLA uses int16 scale + shift requantisation), but tracks it closely."""
    blobs = {"data": x}
    for l in net.layers:
        w = net.weights.get(l.name, [])
        if l.type in ("Convolution", "InnerProduct") and w:
            W = w[0]
            s = np.abs(W.reshape(W.shape[0], -1)).max(1) / 127.0
            s[s == 0] = 1.0
            s = s.reshape((-1,) + (1,) * (W.ndim - 1))
            w = [(np.round(W / s) * s).astype(np.float32)] + list(w[1:])
        out = CN._LAYER_FWD[l.type](l, [blobs[b] for b in l.bottom], w)[0]
        if l.name in calib:
            sc = calib[l.name]["scale"]
            out = np.clip(np.round(out / sc), -128, 127) * sc
        blobs[l.top[0]] = out.astype(np.float32)
    return blobs


# ---------------------------------------------------------------------------
def cmd_prep(a):
    image = json.load(open(a.image_json))
    manifest = dict(image["manifest"], networks=[n["meta"] for n in image["networks"]])
    fw, fh = manifest["frame"]
    nets = load_nets(a.models, manifest)
    runners = fp32_runners(nets, manifest)
    cfg = cfg_from(manifest)
    os.makedirs(a.out, exist_ok=True)
    descs = {n["name"]: n for n in image["networks"]}

    for p in a.images:
        tag = os.path.splitext(os.path.basename(p))[0]
        frame = load_frame(p, fw, fh)
        frame.tofile(os.path.join(a.out, tag + ".rgb"))
        trace = M.StageTrace()
        boxes, pts = M.detect_faces(frame, runners, cfg, trace)
        json.dump({"faces": [{"box": b.tolist(), "pts": q.tolist()} for b, q in zip(boxes, pts)],
                   "pnet_boxes": 0 if trace.pnet_boxes is None else int(len(trace.pnet_boxes)),
                   "rnet_boxes": 0 if trace.rnet_boxes is None else int(len(trace.rnet_boxes))},
                  open(os.path.join(a.out, tag + ".ref.json"), "w"), indent=1)
        print(f"[prep] {tag}: frame {fw}x{fh}, fp32 reference: {len(boxes)} faces")
        if p != a.images[0]:
            continue
        # per-network stimuli from the first image's real traffic
        stim = {f"pnet_s{i}": im for i, (_, im) in enumerate(trace.pnet_inputs)}
        if trace.rnet_inputs:
            stim["rnet"] = trace.rnet_inputs[0]
        if trace.onet_inputs:
            stim["onet"] = trace.onet_inputs[0]
        for name, im in stim.items():
            d = descs[name]
            tin = [t for t in d["tensors"] if t["kind"] == "input"][0]
            x8 = M.to_net_input_int8(im)[0]  # (3, W, H) transposed
            assert x8.shape == (tin["c"], tin["h"], tin["w"]), (name, x8.shape, tin)
            open(os.path.join(a.out, name + ".in.bin"), "wb").write(pack_x8(x8, tin))
            xin = x8[None].astype(np.float32) * manifest["input_scale"]
            r = nets[name].forward({"data": xin}, keep_all=False)
            calib = json.load(open(os.path.join(a.models, name, name + ".calib.json")))
            fq = fake_quant_forward(nets[name], calib, xin)
            outs = d["meta"]["outputs"]
            np.savez(os.path.join(a.out, name + ".ref.npz"), **{o: r[o][0] for o in outs},
                     **{"fq:" + o: fq[o][0] for o in outs})
            print(f"[prep]   {name}: input {x8.shape} -> {name}.in.bin")


def cmd_net(a):
    """PASS criterion: NVDLA output vs the INT8 fake-quant model (does the hardware compute what
    the quantised network says?). The fp32 numbers show the INT8 accuracy cost for information.
    The error is judged in the unit of the output (logits, box widths): one output LSB depends on
    the calibration photos. The cosine only counts for outputs with enough values."""
    image = json.load(open(a.image_json))
    d = {n["name"]: n for n in image["networks"]}[a.net]
    ref = np.load(os.path.join(a.cases, a.net + ".ref.npz"))
    ok = True

    def cos(x, y):
        return float((x * y).sum() / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))

    for t in d["tensors"]:
        if t["kind"] != "output":
            continue
        q = unpack_x8(open(os.path.join(a.outdir, f"{a.net}.{t['name']}.bin"), "rb").read(), t)
        got = q.astype(np.float32) * t["scale"]
        exp = ref[t["name"]].reshape(got.shape)
        fq = ref["fq:" + t["name"]].reshape(got.shape)
        e_fq = np.abs(got - fq) / t["scale"]
        e_fp = np.abs(got - exp) / t["scale"]
        err, tol = np.percentile(e_fq, 99) * t["scale"], TOLERANCE[d["meta"]["kind"]][t["name"] != d["meta"]["outputs"][0]]
        good = err <= tol and (got.size < 100 or cos(got, fq) > 0.98)
        ok &= good
        print(f"[net] {a.net}.{t['name']:8s} {str(tuple(got.shape)):12s} vs INT8 model: cos {cos(got, fq):.4f} "
              f"p99 {np.percentile(e_fq, 99):4.1f} LSB = {err:.3f} (max {tol}) | vs fp32: cos {cos(got, exp):.4f} "
              f"p99 {np.percentile(e_fp, 99) * t['scale']:.3f}  {'PASS' if good else 'FAIL'}")
        if t["name"] == d["meta"]["outputs"][0]:
            # the decision MTCNN actually takes: face probability above the stage threshold
            th = image["manifest"]["thresholds"][{"pnet": 0, "rnet": 1, "onet": 2}[d["meta"]["kind"]]]
            pg, pe = M.softmax2(got[0], got[1]) > th, M.softmax2(exp[0], exp[1]) > th
            print(f"[net]   face/no-face agreement with fp32 at thr {th}: {np.mean(pg == pe):.2%} "
                  f"(nvdla {int(pg.sum())} / fp32 {int(pe.sum())} positives)")
    return 0 if ok else 1


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]) + 1)
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]) + 1)
    inter = ix * iy
    ua = (a[2] - a[0] + 1) * (a[3] - a[1] + 1) + (b[2] - b[0] + 1) * (b[3] - b[1] + 1) - inter
    return inter / ua


def parse_uart_faces(path):
    """FACE lines printed by sw/apps/face_detect/main.c (integers: px*10, score*1e4)."""
    faces = []
    for line in open(path, errors="replace"):
        f = line.split()
        if len(f) >= 7 and f[0] == "FACE":
            v = [int(x) for x in f[2:]]
            box = [v[0] / 10, v[1] / 10, v[2] / 10, v[3] / 10, v[4] / 1e4]
            faces.append({"box": box, "pts": [x / 10 for x in v[5:15]] if len(v) >= 15 else None})
    return faces


def cmd_app(a):
    if (a.json is None) == (a.uart is None):
        sys.exit("app: give exactly one of --json (L2 testbench) or --uart (L3 sim / board log)")
    got = json.load(open(a.json))["faces"] if a.json else parse_uart_faces(a.uart)
    ref = json.load(open(a.ref))["faces"]
    print(f"[app] NVDLA: {len(got)} faces, fp32 reference: {len(ref)} faces")
    ok = len(got) == len(ref)
    for i, r in enumerate(ref):
        best = max(((iou(g["box"], r["box"]), j) for j, g in enumerate(got)), default=(0.0, -1))
        lm = (np.abs(np.array(got[best[1]]["pts"]) - np.array(r["pts"])).max()
              if best[1] >= 0 and got[best[1]]["pts"] is not None else float("nan"))
        good = best[0] >= a.min_iou
        ok &= good
        print(f"[app]   ref face {i} {np.round(r['box'][:4], 1).tolist()} score {r['box'][4]:.3f} -> "
              f"best IoU {best[0]:.3f} (nvdla #{best[1]}), landmark max|d| {lm:.2f}px  {'PASS' if good else 'FAIL'}")
    print("[app] RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image-json", default=os.path.join(ROOT, "build/dla_image/dla_image.json"))
    ap.add_argument("--cases", default=os.path.join(ROOT, "build/sim/cases"))
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prep")
    p.add_argument("--models", default=os.path.join(ROOT, "build/models/mtcnn"))
    p.add_argument("--images", nargs="*", default=sorted(glob.glob(os.path.join(ROOT, "models/mtcnn/src/*.jpg"))))
    p.add_argument("--out", default=os.path.join(ROOT, "build/sim/cases"))
    p = sp.add_parser("net")
    p.add_argument("--net", required=True)
    p.add_argument("--outdir", required=True)
    p = sp.add_parser("app")
    p.add_argument("--json", help="faces JSON written by the L2 testbench (+json=)")
    p.add_argument("--uart", help="UART log of the RISC-V app (L3 simulation or FPGA board)")
    p.add_argument("--ref", required=True)
    p.add_argument("--min-iou", type=float, default=0.7)
    a = ap.parse_args()
    return {"prep": cmd_prep, "net": cmd_net, "app": cmd_app}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
