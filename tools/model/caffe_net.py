# SPDX-License-Identifier: Apache-2.0
"""Minimal Caffe model I/O + NumPy reference forward pass.

No Caffe installation is needed: prototxt/caffemodel are parsed with the
protobuf schema shipped in nvdla/sw (ditcaffe.proto, wire-compatible with
BVLC caffe.proto).

Supported layer types (enough for MTCNN and for the layer set accepted by the
open-source NVDLA compiler):
  Input, Convolution, Pooling, InnerProduct, ReLU, PReLU, Scale, BatchNorm,
  Eltwise, Power, Softmax, Concat, Dropout, Flatten
"""
from __future__ import annotations

import copy
import math
import os
import sys
from collections import OrderedDict

import numpy as np
from google.protobuf import text_format

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "caffe_pb"))
import ditcaffe_pb2 as cpb  # noqa: E402


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------
def blob_to_np(blob) -> np.ndarray:
    if blob.HasField("shape") and len(blob.shape.dim) > 0:
        shape = tuple(int(d) for d in blob.shape.dim)
    else:  # legacy 4-D blob
        shape = tuple(int(x) for x in (blob.num, blob.channels, blob.height, blob.width))
    data = np.asarray(blob.data, dtype=np.float32)
    return data.reshape(shape)


def np_to_blob(arr: np.ndarray, blob) -> None:
    blob.Clear()
    blob.shape.dim.extend(int(d) for d in arr.shape)
    blob.data.extend(arr.astype(np.float32).ravel().tolist())


class CaffeNet:
    """A deploy network: list of layer protos + weights dict (layer name -> [np arrays])."""

    def __init__(self, name: str, inputs: "OrderedDict[str, tuple]", layers: list, weights: dict):
        self.name = name
        self.inputs = inputs  # blob name -> NCHW shape
        self.layers = layers  # list of LayerParameter (deploy, no weights)
        self.weights = weights

    # ---------------------------------------------------------------- load
    @classmethod
    def load(cls, prototxt: str, caffemodel: str | None = None) -> "CaffeNet":
        net = cpb.NetParameter()
        with open(prototxt) as f:
            text_format.Merge(f.read(), net)
        inputs = OrderedDict()
        if len(net.input) > 0:
            dims = list(net.input_dim)
            if not dims and len(net.input_shape) > 0:
                for i, name in enumerate(net.input):
                    inputs[name] = tuple(int(d) for d in net.input_shape[i].dim)
            else:
                for i, name in enumerate(net.input):
                    inputs[name] = tuple(int(d) for d in dims[4 * i: 4 * i + 4])
        layers = []
        for l in net.layer:
            if l.type == "Input":
                for i, top in enumerate(l.top):
                    inputs[top] = tuple(int(d) for d in l.input_param.shape[i].dim)
                continue
            lc = cpb.LayerParameter()
            lc.CopyFrom(l)
            del lc.blobs[:]
            layers.append(lc)
        weights = {}
        if caffemodel:
            model = cpb.NetParameter()
            with open(caffemodel, "rb") as f:
                model.ParseFromString(f.read())
            src_layers = list(model.layer) if len(model.layer) else list(model.layers)
            for l in src_layers:
                if len(l.blobs):
                    weights[l.name] = [blob_to_np(b) for b in l.blobs]
        return cls(net.name, inputs, layers, weights)

    # ---------------------------------------------------------------- save
    def to_proto(self, with_weights: bool) -> "cpb.NetParameter":
        net = cpb.NetParameter()
        net.name = self.name
        for name, shape in self.inputs.items():
            net.input.append(name)
            net.input_dim.extend(int(d) for d in shape)
        for l in self.layers:
            lc = net.layer.add()
            lc.CopyFrom(l)
            if with_weights and l.name in self.weights:
                for arr in self.weights[l.name]:
                    np_to_blob(arr, lc.blobs.add())
        return net

    def save(self, prototxt: str, caffemodel: str) -> None:
        with open(prototxt, "w") as f:
            f.write(text_format.MessageToString(self.to_proto(False)))
        with open(caffemodel, "wb") as f:
            f.write(self.to_proto(True).SerializeToString())

    def set_input_shape(self, name: str, shape: tuple) -> None:
        self.inputs[name] = tuple(int(d) for d in shape)

    def copy(self) -> "CaffeNet":
        return CaffeNet(self.name, OrderedDict(self.inputs), [copy.deepcopy(l) for l in self.layers],
                        {k: [a.copy() for a in v] for k, v in self.weights.items()})

    # ---------------------------------------------------------------- forward
    def forward(self, feeds: dict, keep_all: bool = True) -> "OrderedDict[str, np.ndarray]":
        """Run the network. Returns blob name -> array (and 'layer:<name>' -> layer output)."""
        blobs: "OrderedDict[str, np.ndarray]" = OrderedDict()
        for k, v in feeds.items():
            blobs[k] = np.asarray(v, dtype=np.float32)
        for l in self.layers:
            if l.include and any(r.phase == cpb.TRAIN for r in l.include):
                continue
            bottoms = [blobs[b] for b in l.bottom]
            outs = _LAYER_FWD[l.type](l, bottoms, self.weights.get(l.name, []))
            for top, arr in zip(l.top, outs):
                blobs[top] = arr
            if keep_all:
                blobs["layer:" + l.name] = outs[0]
        return blobs


# --------------------------------------------------------------------------
# layer implementations (NCHW, float32)
# --------------------------------------------------------------------------
def _pair(rep, single, h, w, default):
    if h is not None and w is not None and (h or w):
        return int(h), int(w)
    if len(rep):
        v = list(rep)
        return (int(v[0]), int(v[0])) if len(v) == 1 else (int(v[0]), int(v[1]))
    if single is not None and single:
        return int(single), int(single)
    return default, default


def _conv(l, bottoms, w):
    p = l.convolution_param
    x = bottoms[0]
    W = w[0]
    b = w[1].reshape(-1) if (p.bias_term and len(w) > 1) else None
    kh, kw = _pair(p.kernel_size, None, p.kernel_h if p.HasField("kernel_h") else None,
                   p.kernel_w if p.HasField("kernel_w") else None, 1)
    sh, sw = _pair(p.stride, None, p.stride_h if p.HasField("stride_h") else None,
                   p.stride_w if p.HasField("stride_w") else None, 1)
    ph, pw = _pair(p.pad, None, p.pad_h if p.HasField("pad_h") else None,
                   p.pad_w if p.HasField("pad_w") else None, 0)
    dh, dw = _pair(p.dilation, None, None, None, 1)
    g = int(p.group) if p.group else 1
    return [conv2d(x, W, b, (sh, sw), (ph, pw), (dh, dw), g)]


def conv2d(x, W, b, stride, pad, dil=(1, 1), group=1):
    n, c, h, wd = x.shape
    oc, icg, kh, kw = W.shape
    sh, sw = stride
    ph, pw = pad
    dh, dw = dil
    xp = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    ekh, ekw = (kh - 1) * dh + 1, (kw - 1) * dw + 1
    oh = (h + 2 * ph - ekh) // sh + 1
    ow = (wd + 2 * pw - ekw) // sw + 1
    out = np.zeros((n, oc, oh, ow), dtype=np.float64)
    ocg = oc // group
    for gi in range(group):
        xs = xp[:, gi * icg:(gi + 1) * icg]
        # im2col: (n, icg, kh, kw, oh, ow)
        cols = np.empty((n, icg, kh, kw, oh, ow), dtype=np.float64)
        for i in range(kh):
            for j in range(kw):
                cols[:, :, i, j] = xs[:, :, i * dh: i * dh + sh * oh: sh, j * dw: j * dw + sw * ow: sw]
        Wg = W[gi * ocg:(gi + 1) * ocg].reshape(ocg, -1).astype(np.float64)
        out[:, gi * ocg:(gi + 1) * ocg] = np.einsum("ok,nkhw->nohw", Wg, cols.reshape(n, -1, oh, ow))
    if b is not None:
        out += b.reshape(1, -1, 1, 1)
    return out.astype(np.float32)


def _pool(l, bottoms, w):
    p = l.pooling_param
    x = bottoms[0]
    n, c, h, wd = x.shape
    if p.global_pooling:
        kh, kw = h, wd
    else:
        kh, kw = _pair([], p.kernel_size, p.kernel_h if p.HasField("kernel_h") else None,
                       p.kernel_w if p.HasField("kernel_w") else None, 1)
    sh, sw = _pair([], p.stride if p.HasField("stride") else 1,
                   p.stride_h if p.HasField("stride_h") else None, p.stride_w if p.HasField("stride_w") else None, 1)
    ph, pw = _pair([], p.pad, p.pad_h if p.HasField("pad_h") else None, p.pad_w if p.HasField("pad_w") else None, 0)
    # Caffe uses ceil() for pooling output size
    oh = int(math.ceil((h + 2 * ph - kh) / sh)) + 1
    ow = int(math.ceil((wd + 2 * pw - kw) / sw)) + 1
    if ph or pw:
        if (oh - 1) * sh >= h + ph:
            oh -= 1
        if (ow - 1) * sw >= wd + pw:
            ow -= 1
    is_max = p.pool == cpb.PoolingParameter.MAX
    out = np.empty((n, c, oh, ow), dtype=np.float32)
    for i in range(oh):
        for j in range(ow):
            hs, ws = i * sh - ph, j * sw - pw
            he, we = min(hs + kh, h + ph), min(ws + kw, wd + pw)
            pool_size = (he - hs) * (we - ws)
            hs, ws = max(hs, 0), max(ws, 0)
            he, we = min(he, h), min(we, wd)
            win = x[:, :, hs:he, ws:we]
            if is_max:
                out[:, :, i, j] = win.max(axis=(2, 3))
            else:
                out[:, :, i, j] = win.sum(axis=(2, 3)) / pool_size
    return [out]


def _ip(l, bottoms, w):
    p = l.inner_product_param
    x = bottoms[0].reshape(bottoms[0].shape[0], -1)
    W = w[0].reshape(w[0].shape[-2], w[0].shape[-1]) if w[0].ndim >= 2 else w[0]
    y = x.astype(np.float64) @ W.T.astype(np.float64)
    if p.bias_term and len(w) > 1:
        y += w[1].reshape(1, -1)
    return [y.reshape(y.shape[0], -1, 1, 1).astype(np.float32)]


def _relu(l, bottoms, w):
    s = l.relu_param.negative_slope
    x = bottoms[0]
    return [np.where(x > 0, x, x * s).astype(np.float32)]


def _prelu(l, bottoms, w):
    x = bottoms[0]
    a = w[0].reshape(1, -1, 1, 1)
    return [np.where(x > 0, x, x * a).astype(np.float32)]


def _scale(l, bottoms, w):
    x = bottoms[0]
    s = w[0].reshape(1, -1, 1, 1)
    y = x * s
    if l.scale_param.bias_term and len(w) > 1:
        y = y + w[1].reshape(1, -1, 1, 1)
    return [y.astype(np.float32)]


def _bn(l, bottoms, w):
    x = bottoms[0]
    sf = w[2].reshape(-1)[0] if len(w) > 2 else 1.0
    sf = 0.0 if sf == 0 else 1.0 / sf
    mean = (w[0] * sf).reshape(1, -1, 1, 1)
    var = (w[1] * sf).reshape(1, -1, 1, 1)
    eps = l.batch_norm_param.eps if l.batch_norm_param.HasField("eps") else 1e-5
    return [((x - mean) / np.sqrt(var + eps)).astype(np.float32)]


def _eltwise(l, bottoms, w):
    p = l.eltwise_param
    op = p.operation if p.HasField("operation") else cpb.EltwiseParameter.SUM
    if op == cpb.EltwiseParameter.SUM:
        coeff = list(p.coeff) or [1.0] * len(bottoms)
        y = sum(c * b for c, b in zip(coeff, bottoms))
    elif op == cpb.EltwiseParameter.PROD:
        y = bottoms[0].copy()
        for b in bottoms[1:]:
            y = y * b
    else:
        y = bottoms[0].copy()
        for b in bottoms[1:]:
            y = np.maximum(y, b)
    return [y.astype(np.float32)]


def _power(l, bottoms, w):
    p = l.power_param
    power = p.power if p.HasField("power") else 1.0
    scale = p.scale if p.HasField("scale") else 1.0
    shift = p.shift if p.HasField("shift") else 0.0
    return [np.power(shift + scale * bottoms[0], power).astype(np.float32)]


def _softmax(l, bottoms, w):
    x = bottoms[0]
    axis = l.softmax_param.axis if l.softmax_param.HasField("axis") else 1
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return [(e / e.sum(axis=axis, keepdims=True)).astype(np.float32)]


def _concat(l, bottoms, w):
    axis = l.concat_param.axis if l.concat_param.HasField("axis") else 1
    return [np.concatenate(bottoms, axis=axis)]


def _identity(l, bottoms, w):
    return [bottoms[0]]


_LAYER_FWD = {
    "Convolution": _conv,
    "Pooling": _pool,
    "InnerProduct": _ip,
    "ReLU": _relu,
    "PReLU": _prelu,
    "Scale": _scale,
    "BatchNorm": _bn,
    "Eltwise": _eltwise,
    "Power": _power,
    "Softmax": _softmax,
    "Concat": _concat,
    "Dropout": _identity,
    "Flatten": _identity,
}
