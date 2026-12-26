# SPDX-License-Identifier: Apache-2.0
"""MTCNN face detection reference pipeline (NumPy).

This is the *golden model* for the bare-metal C implementation that runs on
X-HEEP (sw/apps/face_detect).  Every CPU-side step (pyramid, resize, NMS,
bbox regression, crop) is written so it can be reproduced bit-for-bit-ish in
C; the three CNNs are pluggable "runners":

  * fp32 CaffeNet forward (tools/model/caffe_net.py)
  * results produced by NVDLA (RTL simulation / FPGA), fed back from files

Conventions follow the original MTCNN (Zhang et al. 2016, MIT licence):
  * RGB input, normalised (x - 127.5) / 128
  * networks see the image *transposed* (H <-> W), as the Caffe models were
    trained from MATLAB (column-major)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

PNET_STRIDE = 2
PNET_CELL = 12


@dataclass
class MtcnnConfig:
    min_size: int = 40
    factor: float = 0.709
    thresholds: tuple = (0.6, 0.7, 0.7)
    nms_pnet_scale: float = 0.5
    nms_pnet_all: float = 0.7
    nms_rnet: float = 0.7
    nms_onet: float = 0.7
    max_rnet_boxes: int = 32   # cap work on the MCU
    max_onet_boxes: int = 8


# ---------------------------------------------------------------------------
# pyramid
# ---------------------------------------------------------------------------
def pyramid_scales(h: int, w: int, cfg: MtcnnConfig) -> list:
    """Returns [(scale, hs, ws)] exactly like detect_face.m."""
    m = 12.0 / cfg.min_size
    minl = min(h, w) * m
    out = []
    k = 0
    while minl >= 12:
        s = m * (cfg.factor ** k)
        out.append((s, int(math.ceil(h * s)), int(math.ceil(w * s))))
        minl *= cfg.factor
        k += 1
    return out


# ---------------------------------------------------------------------------
# bilinear resize (same arithmetic as sw/apps/face_detect/img.c)
#   half-pixel centres, edge clamp, Q8 fixed-point weights, uint8 in/out
# ---------------------------------------------------------------------------
def resize_bilinear_u8(img: np.ndarray, oh: int, ow: int) -> np.ndarray:
    ih, iw = img.shape[:2]
    out = np.empty((oh, ow) + img.shape[2:], dtype=np.uint8)
    # Q16 source coordinates
    sy_q16 = (ih << 16) // oh
    sx_q16 = (iw << 16) // ow
    for y in range(oh):
        fy = ((2 * y + 1) * sy_q16 >> 1) - (1 << 15)
        if fy < 0:
            fy = 0
        y0 = fy >> 16
        wy = (fy >> 8) & 0xFF
        y1 = min(y0 + 1, ih - 1)
        y0 = min(y0, ih - 1)
        for x in range(ow):
            fx = ((2 * x + 1) * sx_q16 >> 1) - (1 << 15)
            if fx < 0:
                fx = 0
            x0 = fx >> 16
            wx = (fx >> 8) & 0xFF
            x1 = min(x0 + 1, iw - 1)
            x0 = min(x0, iw - 1)
            p00 = img[y0, x0].astype(np.int32)
            p01 = img[y0, x1].astype(np.int32)
            p10 = img[y1, x0].astype(np.int32)
            p11 = img[y1, x1].astype(np.int32)
            top = p00 * (256 - wx) + p01 * wx
            bot = p10 * (256 - wx) + p11 * wx
            out[y, x] = ((top * (256 - wy) + bot * wy + (1 << 15)) >> 16).astype(np.uint8)
    return out


def resize_bilinear_u8_fast(img: np.ndarray, oh: int, ow: int) -> np.ndarray:
    """Vectorised version of resize_bilinear_u8 (identical results)."""
    ih, iw = img.shape[:2]
    sy_q16 = (ih << 16) // oh
    sx_q16 = (iw << 16) // ow
    fy = np.maximum(((2 * np.arange(oh) + 1) * sy_q16 >> 1) - (1 << 15), 0)
    fx = np.maximum(((2 * np.arange(ow) + 1) * sx_q16 >> 1) - (1 << 15), 0)
    y0 = fy >> 16
    x0 = fx >> 16
    wy = ((fy >> 8) & 0xFF)[:, None, None]
    wx = ((fx >> 8) & 0xFF)[None, :, None]
    y1 = np.minimum(y0 + 1, ih - 1)
    x1 = np.minimum(x0 + 1, iw - 1)
    y0 = np.minimum(y0, ih - 1)
    x0 = np.minimum(x0, iw - 1)
    im = img.astype(np.int64)
    if im.ndim == 2:
        im = im[:, :, None]
    p00 = im[y0][:, x0]
    p01 = im[y0][:, x1]
    p10 = im[y1][:, x0]
    p11 = im[y1][:, x1]
    top = p00 * (256 - wx) + p01 * wx
    bot = p10 * (256 - wx) + p11 * wx
    out = ((top * (256 - wy) + bot * wy + (1 << 15)) >> 16).astype(np.uint8)
    return out.reshape((oh, ow) + img.shape[2:])


def to_net_input(rgb_u8: np.ndarray) -> np.ndarray:
    """HxWx3 uint8 RGB -> (1,3,W,H) float, transposed + normalised."""
    x = (rgb_u8.astype(np.float32) - 127.5) * 0.0078125
    return np.ascontiguousarray(x.transpose(2, 1, 0)[None])


def to_net_input_int8(rgb_u8: np.ndarray) -> np.ndarray:
    """What the MCU feeds NVDLA: int8 = pixel - 128 (scale 1/128), (1,3,W,H)."""
    x = rgb_u8.astype(np.int16) - 128
    return np.ascontiguousarray(x.transpose(2, 1, 0)[None]).astype(np.int8)


# ---------------------------------------------------------------------------
# box utilities (match detect_face.m / facenet detect_face.py)
# ---------------------------------------------------------------------------
def nms(boxes: np.ndarray, thr: float, method: str = "union") -> np.ndarray:
    if boxes.size == 0:
        return np.empty((0,), dtype=np.int64)
    x1, y1, x2, y2, s = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3], boxes[:, 4]
    area = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = np.argsort(s, kind="stable")
    pick = []
    while order.size > 0:
        i = order[-1]
        pick.append(i)
        idx = order[:-1]
        xx1 = np.maximum(x1[i], x1[idx])
        yy1 = np.maximum(y1[i], y1[idx])
        xx2 = np.minimum(x2[i], x2[idx])
        yy2 = np.minimum(y2[i], y2[idx])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        if method == "min":
            o = inter / np.minimum(area[i], area[idx])
        else:
            o = inter / (area[i] + area[idx] - inter)
        order = idx[o <= thr]
    return np.asarray(pick, dtype=np.int64)


def generate_bbox(prob: np.ndarray, reg: np.ndarray, scale: float, thr: float) -> np.ndarray:
    """prob: (h, w) face probability map; reg: (4, h, w) in *image* orientation."""
    ys, xs = np.where(prob >= thr)
    if ys.size == 0:
        return np.empty((0, 9), dtype=np.float32)
    score = prob[ys, xs]
    dx1, dy1, dx2, dy2 = reg[0, ys, xs], reg[1, ys, xs], reg[2, ys, xs], reg[3, ys, xs]
    q1x = np.floor((PNET_STRIDE * xs + 1) / scale)
    q1y = np.floor((PNET_STRIDE * ys + 1) / scale)
    q2x = np.floor((PNET_STRIDE * xs + PNET_CELL) / scale)
    q2y = np.floor((PNET_STRIDE * ys + PNET_CELL) / scale)
    return np.stack([q1x, q1y, q2x, q2y, score, dx1, dy1, dx2, dy2], axis=1).astype(np.float32)


def rerec(b: np.ndarray) -> np.ndarray:
    b = b.copy()
    h = b[:, 3] - b[:, 1]
    w = b[:, 2] - b[:, 0]
    l = np.maximum(w, h)
    b[:, 0] = b[:, 0] + w * 0.5 - l * 0.5
    b[:, 1] = b[:, 1] + h * 0.5 - l * 0.5
    b[:, 2] = b[:, 0] + l
    b[:, 3] = b[:, 1] + l
    return b


def bbreg(b: np.ndarray, reg: np.ndarray) -> np.ndarray:
    b = b.copy()
    w = b[:, 2] - b[:, 0] + 1
    h = b[:, 3] - b[:, 1] + 1
    b[:, 0] += reg[:, 0] * w
    b[:, 1] += reg[:, 1] * h
    b[:, 2] += reg[:, 2] * w
    b[:, 3] += reg[:, 3] * h
    return b


def crop_resize(img: np.ndarray, box: np.ndarray, size: int) -> np.ndarray:
    """Crop box (x1,y1,x2,y2 inclusive, may exceed image -> zero pad), resize to size x size."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box[:4]]
    tw, th = x2 - x1 + 1, y2 - y1 + 1
    tmp = np.zeros((th, tw, 3), dtype=np.uint8)
    sx1, sy1 = max(x1, 0), max(y1, 0)
    sx2, sy2 = min(x2, w - 1), min(y2, h - 1)
    if sx2 >= sx1 and sy2 >= sy1:
        tmp[sy1 - y1: sy2 - y1 + 1, sx1 - x1: sx2 - x1 + 1] = img[sy1:sy2 + 1, sx1:sx2 + 1]
    return resize_bilinear_u8_fast(tmp, size, size)


def softmax2(l0: np.ndarray, l1: np.ndarray) -> np.ndarray:
    """P(face) from the two logits = sigmoid(l1 - l0)."""
    return 1.0 / (1.0 + np.exp(-(l1 - l0)))


# ---------------------------------------------------------------------------
# full pipeline
# ---------------------------------------------------------------------------
@dataclass
class StageTrace:
    """Everything the C implementation should reproduce, for debugging."""
    pnet_inputs: list = field(default_factory=list)   # (scale, uint8 HxWx3 resized image)
    rnet_inputs: list = field(default_factory=list)   # uint8 24x24x3
    onet_inputs: list = field(default_factory=list)   # uint8 48x48x3
    pnet_boxes: np.ndarray | None = None
    rnet_boxes: np.ndarray | None = None


def detect_faces(img_rgb: np.ndarray, runners: dict, cfg: MtcnnConfig = MtcnnConfig(),
                 trace: StageTrace | None = None):
    """runners: {'pnet': f(scale_idx, uint8 HxWx3) -> (logits(2,h,w), reg(4,h,w)) in image orientation,
                 'rnet': f(uint8 24x24x3) -> (logits(2,), reg(4,)),
                 'onet': f(uint8 48x48x3) -> (logits(2,), reg(4,), landmarks(10,))}
    Returns (boxes Nx5 [x1,y1,x2,y2,score], landmarks Nx10 [x1..x5, y1..y5])."""
    h, w = img_rgb.shape[:2]
    total = []
    for si, (scale, hs, ws) in enumerate(pyramid_scales(h, w, cfg)):
        im = resize_bilinear_u8_fast(img_rgb, hs, ws)
        if trace is not None:
            trace.pnet_inputs.append((scale, im))
        logits, reg = runners["pnet"](si, im)
        prob = softmax2(logits[0], logits[1])
        boxes = generate_bbox(prob, reg, scale, cfg.thresholds[0])
        if boxes.shape[0]:
            boxes = boxes[nms(boxes, cfg.nms_pnet_scale, "union")]
            total.append(boxes)
    if not total:
        return np.empty((0, 5), np.float32), np.empty((0, 10), np.float32)
    tb = np.concatenate(total, axis=0)
    tb = tb[nms(tb, cfg.nms_pnet_all, "union")]
    regw = tb[:, 2] - tb[:, 0]
    regh = tb[:, 3] - tb[:, 1]
    tb = np.stack([tb[:, 0] + tb[:, 5] * regw, tb[:, 1] + tb[:, 6] * regh,
                   tb[:, 2] + tb[:, 7] * regw, tb[:, 3] + tb[:, 8] * regh, tb[:, 4]], axis=1)
    tb = rerec(tb)
    tb[:, :4] = np.trunc(tb[:, :4])
    tb = tb[np.argsort(-tb[:, 4], kind="stable")][: cfg.max_rnet_boxes]
    if trace is not None:
        trace.pnet_boxes = tb.copy()

    # ---- R-Net
    keep, regs = [], []
    for b in tb:
        crop = crop_resize(img_rgb, b, 24)
        if trace is not None:
            trace.rnet_inputs.append(crop)
        logits, reg = runners["rnet"](crop)
        score = float(softmax2(logits[0], logits[1]))
        if score > cfg.thresholds[1]:
            keep.append(np.r_[b[:4], score])
            regs.append(reg)
    if not keep:
        return np.empty((0, 5), np.float32), np.empty((0, 10), np.float32)
    tb = np.asarray(keep, np.float32)
    regs = np.asarray(regs, np.float32)
    pick = nms(tb, cfg.nms_rnet, "union")
    tb = bbreg(tb[pick], regs[pick])
    tb = rerec(tb)
    tb[:, :4] = np.trunc(tb[:, :4])
    tb = tb[np.argsort(-tb[:, 4], kind="stable")][: cfg.max_onet_boxes]
    if trace is not None:
        trace.rnet_boxes = tb.copy()

    # ---- O-Net
    keep, regs, lms = [], [], []
    for b in tb:
        crop = crop_resize(img_rgb, b, 48)
        if trace is not None:
            trace.onet_inputs.append(crop)
        logits, reg, lm = runners["onet"](crop)
        score = float(softmax2(logits[0], logits[1]))
        if score > cfg.thresholds[2]:
            bw = b[2] - b[0] + 1
            bh = b[3] - b[1] + 1
            pts = np.r_[lm[0:5] * bw + b[0] - 1, lm[5:10] * bh + b[1] - 1]
            keep.append(np.r_[b[:4], score])
            regs.append(reg)
            lms.append(pts)
    if not keep:
        return np.empty((0, 5), np.float32), np.empty((0, 10), np.float32)
    tb = bbreg(np.asarray(keep, np.float32), np.asarray(regs, np.float32))
    lms = np.asarray(lms, np.float32)
    pick = nms(tb, cfg.nms_onet, "min")
    return tb[pick], lms[pick]


# ---------------------------------------------------------------------------
# fp32 runners built on CaffeNet
# ---------------------------------------------------------------------------
def make_fp32_runners(pnet, rnet, onet, out_names=None):
    """pnet/rnet/onet: CaffeNet objects. Networks run with transposed input."""
    on = out_names or {"pnet": ("conv4-1", "conv4-2"), "rnet": ("conv5-1", "conv5-2"),
                       "onet": ("conv6-1", "conv6-2", "conv6-3")}

    def run_pnet(si, im):
        x = to_net_input(im)
        pnet.set_input_shape("data", x.shape)
        r = pnet.forward({"data": x}, keep_all=False)
        logits = r[on["pnet"][0]][0].transpose(0, 2, 1)  # back to image orientation
        reg = r[on["pnet"][1]][0].transpose(0, 2, 1)
        return logits, reg

    def run_rnet(im):
        r = rnet.forward({"data": to_net_input(im)}, keep_all=False)
        return r[on["rnet"][0]].reshape(-1), r[on["rnet"][1]].reshape(-1)

    def run_onet(im):
        r = onet.forward({"data": to_net_input(im)}, keep_all=False)
        return (r[on["onet"][0]].reshape(-1), r[on["onet"][1]].reshape(-1), r[on["onet"][2]].reshape(-1))

    return {"pnet": run_pnet, "rnet": run_rnet, "onet": run_onet}
