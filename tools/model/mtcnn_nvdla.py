#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prepare the MTCNN Caffe models for the open-source NVDLA compiler (nv_small, INT8).

What it does
------------
1. PReLU is not accepted by the NVDLA Caffe parser, so every
       Conv/IP(W,b) -> PReLU(s)
   is rewritten with layers the compiler supports (exact identity), z = Wx+b:
       y = max(z,0) + s*min(z,0) = (1-s)*ReLU(z) + s*z
         = Eltwise_SUM( Scale(1-s)(ReLU(z)), Scale(s)(z) )
   (see prelu_layers() for the alternative "dup" form).
2. Softmax heads are removed (the MCU computes P(face) = sigmoid(l1-l0)).
3. The MCU feeds int8 = pixel-128 with scale 1/128, while MTCNN was trained on
   (pixel-127.5)/128, so the 0.5/128 offset is folded into the first conv bias.
4. Per-layer INT8 calibration (max-abs) on real MTCNN traffic: P-Net on the
   image pyramid, R-Net/O-Net on the candidate crops the fp32 pipeline produces.
5. Emits one (prototxt, caffemodel, calib.json) per network *instance*; P-Net is
   fully convolutional so one instance is emitted per pyramid scale.

Usage
-----
    python tools/model/mtcnn_nvdla.py --src models/mtcnn/src --out build/models/mtcnn \
        --frame 320x240 --min-size 40 --images models/mtcnn/src/*.jpg
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caffe_net import CaffeNet, cpb  # noqa: E402
import mtcnn_ref as M  # noqa: E402

OUTPUTS = {
    "pnet": ["conv4-1", "conv4-2"],
    "rnet": ["conv5-1", "conv5-2"],
    "onet": ["conv6-1", "conv6-2", "conv6-3"],
}
SRC_FILES = {"pnet": "det1", "rnet": "det2", "onet": "det3"}
INPUT_SCALE = 1.0 / 128.0
INPUT_OFFSET = 0.5 / 128.0  # (p-127.5)/128 = (p-128)/128 + 0.5/128


# ---------------------------------------------------------------------------
# graph rewrite
# ---------------------------------------------------------------------------
def _new_layer(name, type_, bottoms, tops):
    l = cpb.LayerParameter()
    l.name, l.type = name, type_
    l.bottom.extend(bottoms)
    l.top.extend(tops)
    return l


def _clean_scale(v: np.ndarray) -> np.ndarray:
    # The compiler quantises a per-channel Scale as int16 * 2^-t with one shared t, so
    # values < max|s| * 2^-14 round to 0 and it reports "Scale value is 0". Zero them
    # explicitly (|s| < 1e-4 * max|s| has no measurable effect on the output).
    v = v.reshape(-1).astype(np.float32).copy()
    v[np.abs(v) < np.abs(v).max() * 2.0 ** -14] = 0.0
    return v


def _scale_layer(name, bottom, top):
    # NOTE: leave scale_param.bias_term *unset* (Caffe default = no bias). The NVDLA
    # parser tests has_bias_term() instead of bias_term(), so an explicit "false"
    # makes it read a non-existent bias blob and abort.
    return _new_layer(name, "Scale", [bottom], [top])


def prelu_layers(conv, base, prelu_top, prelu_name, slope, weights, mode):
    """Replace Conv/IP(W,b) -> PReLU(s) by NVDLA-compilable layers.

    mode "shared" (default, no weight duplication):
        z = Conv(W,b);  y = Scale(1-s)(ReLU(z)) + Scale(s)(z)
    mode "dup" (two convs, fewer SDP passes, 2x weights):
        y = ReLU(Conv(W,b)) + Scale(-s)(ReLU(Conv(-W,-b)))
    """
    sum_ = lambda bots: _eltwise_sum(prelu_name, bots, prelu_top)
    if mode == "shared":
        c = cpb.LayerParameter(); c.CopyFrom(conv)
        del c.top[:]; c.top.append(base)
        relu = _new_layer(base + "_relu", "ReLU", [base], [base + "_relu"])
        ps = _scale_layer(base + "_ps", base + "_relu", base + "_ps")
        ns = _scale_layer(base + "_ns", base, base + "_ns")
        weights[ps.name] = [_clean_scale(1.0 - slope)]
        weights[ns.name] = [_clean_scale(slope)]
        return [c, relu, ps, ns, sum_([base + "_ps", base + "_ns"])]
    W, b = weights.pop(base)
    pos = cpb.LayerParameter(); pos.CopyFrom(conv)
    pos.name = base + "_p"; del pos.top[:]; pos.top.append(base + "_p")
    weights[pos.name] = [W.copy(), b.copy()]
    relu_p = _new_layer(base + "_p_relu", "ReLU", [base + "_p"], [base + "_p_relu"])
    neg = cpb.LayerParameter(); neg.CopyFrom(conv)
    neg.name = base + "_n"; del neg.top[:]; neg.top.append(base + "_n")
    weights[neg.name] = [-W, -b]
    relu_n = _new_layer(base + "_n_relu", "ReLU", [base + "_n"], [base + "_n_relu"])
    scl = _scale_layer(base + "_n_scale", base + "_n_relu", base + "_n_scale")
    weights[scl.name] = [_clean_scale(-slope)]
    return [pos, relu_p, neg, relu_n, scl, sum_([base + "_p_relu", base + "_n_scale"])]


def _eltwise_sum(name, bottoms, top):
    add = _new_layer(name, "Eltwise", bottoms, [top])
    add.eltwise_param.operation = cpb.EltwiseParameter.SUM
    return add


def rewrite_for_nvdla(net: CaffeNet, input_name: str = "data", mode: str = "shared") -> CaffeNet:
    out = net.copy()
    # Dropout is an identity at inference time (and in-place in MTCNN): drop it.
    layers = [l for l in out.layers if l.type != "Dropout"]
    weights = out.weights
    producer = {}  # blob -> index of layer producing it (last writer)
    new_layers = []
    i = 0
    first_conv_done = False
    while i < len(layers):
        l = layers[i]
        if l.type == "Softmax":
            i += 1
            continue
        if l.type in ("Convolution", "InnerProduct") and not first_conv_done and input_name in l.bottom:
            # fold the input offset into the bias of the layer(s) reading the raw input
            W, b = weights[l.name][0], weights[l.name][1].reshape(-1)
            b = b + INPUT_OFFSET * W.reshape(W.shape[0], -1).sum(axis=1)
            weights[l.name][1] = b.reshape(weights[l.name][1].shape).astype(np.float32)
        nxt = layers[i + 1] if i + 1 < len(layers) else None
        if (l.type in ("Convolution", "InnerProduct") and nxt is not None and nxt.type == "PReLU"
                and list(nxt.bottom) == list(l.top)):
            base = l.name
            prelu_top = nxt.top[0]
            slope = weights[nxt.name][0].reshape(-1).astype(np.float32)
            new_layers += prelu_layers(l, base, prelu_top, nxt.name, slope, weights, mode)
            del weights[nxt.name]
            i += 2
            continue
        if l.type == "PReLU":
            raise RuntimeError(f"PReLU {l.name} not directly after Conv/IP: unsupported")
        new_layers.append(l)
        i += 1
    # in-place blobs (top == bottom) are fine for Caffe but make names ambiguous;
    # rename so that every layer has a unique top.
    rename = {}
    for l in new_layers:
        for j, b in enumerate(l.bottom):
            if b in rename:
                l.bottom[j] = rename[b]
        for j, t in enumerate(l.top):
            if t in l.bottom or t in rename.values() or t in producer:
                nt = l.name
                rename[t] = nt
                l.top[j] = nt
            producer[l.top[j]] = l.name
    del out.layers[:]
    out.layers = new_layers
    out.weights = weights
    return out


def output_blob_names(net: CaffeNet, wanted: list) -> list:
    """Map original output names to the (possibly renamed) blobs in the rewritten net."""
    tops = {}
    for l in net.layers:
        for t in l.top:
            tops[l.name] = t
            tops[t] = t
    return [tops[w] for w in wanted]


# ---------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------
class Stats:
    def __init__(self):
        self.amax = {}

    def update(self, blobs: dict):
        for k, v in blobs.items():
            if not k.startswith("layer:"):
                continue
            m = float(np.abs(v).max())
            self.amax[k[6:]] = max(self.amax.get(k[6:], 0.0), m)

    def calib_table(self, net: CaffeNet, input_name="data") -> dict:
        """Max calibration with *scale ties*.

        The NVDLA compiler (nvdla-sw v1.2) does not rescale in every op: PDP pooling and SDP
        activation pass int8 values through, and the element-wise SUM adds the second operand
        without rescaling it (SDPEltWiseOp.cpp only uses input 0's scale; the graph pass that
        should equalise them covers only some topologies). Verified in RTL co-simulation:
        untied scales cost up to ~30 LSB. So tensors that must share a scale are put in one
        group and the group gets the largest range of its members.
        """
        producer = {input_name: input_name}
        for l in net.layers:
            for tp in l.top:
                producer[tp] = l.name
        parent = {}

        def find(a):
            parent.setdefault(a, a)
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def union(a, b):
            parent[find(a)] = find(b)

        for l in net.layers:
            find(l.name)
            if l.type in ("Eltwise", "ReLU", "Pooling", "Dropout", "Concat"):
                for b in l.bottom:
                    union(l.name, producer[b])
        gmax = {}
        for l in net.layers:
            r = find(l.name)
            gmax[r] = max(gmax.get(r, 0.0), self.amax.get(l.name, 0.0))
        r_in = find(input_name)
        t = {input_name: {"scale": INPUT_SCALE, "min": 0, "max": 0, "offset": 0}}
        for l in net.layers:
            r = find(l.name)
            scale = INPUT_SCALE if r == r_in else max(gmax[r], 1e-6) / 127.0
            t[l.name] = {"scale": scale, "min": 0, "max": 0, "offset": 0}
        return t


def make_calib_runners(nets: dict, outs: dict, stats: dict):
    """Runners for mtcnn_ref.detect_faces on the rewritten nets (int8-style input)."""

    def inp(im):
        return (M.to_net_input_int8(im).astype(np.float32)) * INPUT_SCALE

    def run_pnet(si, im):
        x = inp(im)
        nets["pnet"].set_input_shape("data", x.shape)
        r = nets["pnet"].forward({"data": x})
        stats["pnet"].update(r)
        return r[outs["pnet"][0]][0].transpose(0, 2, 1), r[outs["pnet"][1]][0].transpose(0, 2, 1)

    def run_rnet(im):
        r = nets["rnet"].forward({"data": inp(im)})
        stats["rnet"].update(r)
        return r[outs["rnet"][0]].reshape(-1), r[outs["rnet"][1]].reshape(-1)

    def run_onet(im):
        r = nets["onet"].forward({"data": inp(im)})
        stats["onet"].update(r)
        return tuple(r[o].reshape(-1) for o in outs["onet"])

    return {"pnet": run_pnet, "rnet": run_rnet, "onet": run_onet}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="models/mtcnn/src")
    ap.add_argument("--out", default="build/models/mtcnn")
    ap.add_argument("--frame", default="320x240", help="camera frame WxH the pyramid is built for")
    ap.add_argument("--min-size", type=int, default=40)
    ap.add_argument("--images", nargs="*", default=None, help="calibration images (RGB photos with faces)")
    ap.add_argument("--prelu", choices=["shared", "dup"], default="shared",
                    help="PReLU decomposition (see prelu_layers)")
    args = ap.parse_args()

    fw, fh = (int(v) for v in args.frame.lower().split("x"))
    cfg = M.MtcnnConfig(min_size=args.min_size)
    os.makedirs(args.out, exist_ok=True)

    orig, nets, outs = {}, {}, {}
    for k, f in SRC_FILES.items():
        orig[k] = CaffeNet.load(os.path.join(args.src, f + ".prototxt"), os.path.join(args.src, f + ".caffemodel"))
        nets[k] = rewrite_for_nvdla(orig[k], mode=args.prelu)
        outs[k] = output_blob_names(nets[k], OUTPUTS[k])

    # ---- 1. equivalence check: rewritten(int8-style input) == original(float input)
    rng = np.random.RandomState(1)
    for k, shape in (("pnet", (1, 3, 31, 27)), ("rnet", (1, 3, 24, 24)), ("onet", (1, 3, 48, 48))):
        pix = rng.randint(0, 256, size=shape).astype(np.float32)
        ref_in = (pix - 127.5) * 0.0078125
        new_in = (pix - 128.0) * INPUT_SCALE
        orig[k].set_input_shape("data", shape)
        nets[k].set_input_shape("data", shape)
        a = orig[k].forward({"data": ref_in}, keep_all=False)
        b = nets[k].forward({"data": new_in}, keep_all=False)
        err = max(float(np.abs(a[o] - b[n]).max()) for o, n in zip(OUTPUTS[k], outs[k]))
        print(f"[check] {k}: rewritten vs original max |diff| = {err:.3e}")
        if err > 1e-3:
            raise SystemExit("rewrite is not equivalent!")

    # ---- 2. calibration on real traffic
    images = args.images or sorted(glob.glob(os.path.join(args.src, "*.jpg")))
    stats = {k: Stats() for k in nets}
    runners = make_calib_runners(nets, outs, stats)
    for p in images:
        bgr = cv2.imread(p)
        for flip in (False, True):
            img = bgr[:, :, ::-1]
            if flip:
                img = img[:, ::-1]
            img = np.ascontiguousarray(M.resize_bilinear_u8_fast(np.ascontiguousarray(img), fh, fw))
            boxes, _ = M.detect_faces(img, runners, cfg)
            print(f"[calib] {os.path.basename(p)} flip={flip}: {len(boxes)} faces")

    # ---- 3. emit compiler inputs
    manifest = {"frame": [fw, fh], "min_size": args.min_size, "factor": cfg.factor,
                "thresholds": list(cfg.thresholds), "input_scale": INPUT_SCALE, "networks": []}

    def emit(kind, inst, shape):
        n = nets[kind].copy()
        n.name = inst
        n.set_input_shape("data", shape)
        d = os.path.join(args.out, inst)
        os.makedirs(d, exist_ok=True)
        n.save(os.path.join(d, inst + ".prototxt"), os.path.join(d, inst + ".caffemodel"))
        with open(os.path.join(d, inst + ".calib.json"), "w") as f:
            json.dump(stats[kind].calib_table(n), f, indent=1)
        # output scales (needed by the MCU to de-quantise)
        tab = stats[kind].calib_table(n)
        producers = {l.top[0]: l.name for l in n.layers}
        oscale = {o: tab[producers[o]]["scale"] for o in outs[kind]}
        manifest["networks"].append({"name": inst, "kind": kind, "input": list(shape),
                                     "outputs": outs[kind], "output_scales": oscale})

    for si, (scale, hs, ws) in enumerate(M.pyramid_scales(fh, fw, cfg)):
        # network sees the transposed image: (1, 3, W, H)
        emit("pnet", f"pnet_s{si}", (1, 3, ws, hs))
        manifest["networks"][-1]["scale"] = scale
        manifest["networks"][-1]["image_hw"] = [hs, ws]
    emit("rnet", "rnet", (1, 3, 24, 24))
    emit("onet", "onet", (1, 3, 48, 48))
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"[done] {len(manifest['networks'])} network instances -> {args.out}")


if __name__ == "__main__":
    main()
