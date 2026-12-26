# SPDX-License-Identifier: Apache-2.0
"""BlazeFace short-range pre/post-processing shared by the model tools and the SoC checks.

Input 128x128x3, value = pixel / 127.5 - 1 (int8 model: scale 1/127.5, zero point -1 => q = pixel - 128).
Output: regressors [896,16] (dx dy w h + 6 keypoints, pixels) and classificators [896,1] (logit).
"""
import cv2
import numpy as np

SIZE = 128


def anchors():
    a = []
    for grid, n in ((16, 2), (8, 6)):  # strides 8, 16 (MediaPipe ssd_anchors: fixed 1x1 anchors)
        for y in range(grid):
            for x in range(grid):
                a += [((x + 0.5) / grid, (y + 0.5) / grid)] * n
    return np.array(a, np.float32)


ANCHORS = anchors()


def letterbox(bgr):
    """-> uint8 RGB 128x128x3, plus (scale, padx, pady) to map model pixels back to the image."""
    h, w = bgr.shape[:2]
    s = max(h, w)
    px, py = (s - w) // 2, (s - h) // 2
    sq = np.zeros((s, s, 3), np.uint8)
    sq[py:py + h, px:px + w] = bgr
    img = cv2.resize(sq, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (s / SIZE, px, py)


def decode(reg, cls, thr=0.5, nms=0.3):
    """-> list of (x1,y1,x2,y2,score,keypoints[6,2]) in 128x128 model pixels."""
    reg, cls = reg.reshape(-1, 16), cls.reshape(-1)
    score = 1 / (1 + np.exp(-np.clip(cls, -100, 100)))
    keep = np.nonzero(score >= thr)[0]
    c = reg[keep, :2] + ANCHORS[keep] * SIZE
    wh = reg[keep, 2:4]
    box = np.concatenate([c - wh / 2, c + wh / 2], 1)
    kp = reg[keep, 4:].reshape(-1, 6, 2) + ANCHORS[keep][:, None] * SIZE
    out, order = [], list(np.argsort(-score[keep], kind="stable"))
    while order:  # weighted NMS as MediaPipe does
        i = order[0]
        ov = np.array([iou(box[i], box[j]) for j in order])
        grp = [j for j, o in zip(order, ov) if o > nms or j == i]
        w = score[keep][grp]
        out.append((*np.average(box[grp], 0, w), float(score[keep][i]), np.average(kp[grp], 0, w)))
        order = [j for j in order if j not in grp]
    return out


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    ar = lambda r: max(0, r[2] - r[0]) * max(0, r[3] - r[1])
    return ix * iy / (ar(a) + ar(b) - ix * iy + 1e-9)
