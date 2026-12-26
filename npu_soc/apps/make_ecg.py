#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The ECG networks of the qtrobot project as fully INT8 .tflite files, and what INT8 costs in accuracy.

Rebuilds them from the PyTorch weights, checks the rebuilt float network against PyTorch's own answers, calibrates with
records of the training set (DS1) and measures on the test set (DS2). Both .npz files come from ecg_data.py.
Needs TensorFlow:   python make_ecg.py <dir with the weights as *.npz> <cal.npz> <test.npz> <out dir> <cnn|cnn_pre|cnn_repvgg|unet>
"""
import os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf
from tensorflow import keras as K
L = K.layers
W, CAL, TEST, OUT, NAME = sys.argv[1:6]
w = np.load(f"{W}/{dict(cnn='icentia_mitbih_ds1_finetuned_73_93', cnn_pre='icentia_only_171431', cnn_repvgg='icentia_repvgg_8771', unet='icentia_unet_rpeak_wo_skip')[NAME]}.npz")
cal, test = np.load(CAL), np.load(TEST)


def conv(x, conv, bn=None, dilation=1, relu=False, groups=1):
    """PyTorch Conv1d (padding 'same': the odd sample goes to the right) and its BatchNorm folded in, as Conv2D of height 1."""
    k = w[conv + ".weight"].transpose(2, 1, 0)                                  # out, in / groups, k -> k, in / groups, out
    b = w[conv + ".bias"] if conv + ".bias" in w else np.zeros(k.shape[2], np.float32)
    if bn:
        s = w[bn + ".weight"] / np.sqrt(w[bn + ".running_var"] + 1e-5)
        k, b = k * s, (b - w[bn + ".running_mean"]) * s + w[bn + ".bias"]
    total = dilation * (k.shape[0] - 1)
    if total:
        x = L.ZeroPadding2D(((0, 0), (total // 2, total - total // 2)))(x)
    if groups > 1:
        layer, k = L.DepthwiseConv2D((1, k.shape[0]), dilation_rate=(1, dilation)), k.transpose(0, 2, 1)
    else:
        layer = L.Conv2D(k.shape[2], (1, k.shape[0]), dilation_rate=(1, dilation))
    y = layer(x)
    layer.set_weights([k[None], b])
    return L.ReLU()(y) if relu else y


def dense(x, name, **kw):
    layer = L.Dense(w[name + ".weight"].shape[0], **kw)
    y = layer(x)
    layer.set_weights([w[name + ".weight"].T, w[name + ".bias"]])
    return y


def classifier():
    i = L.Input((1, 360, 2), batch_size=1)
    x = L.MaxPool2D((1, 4))(conv(i, "stage1.dw_conv1", "stage1.bn_dw1", 2))
    x = conv(x, "stage1.pw_conv1", "stage1.bn_pw1", relu=True)
    x = L.MaxPool2D((1, 2))(conv(x, "stage1.dw_conv2", "stage1.bn_dw2", 2, groups=32))
    x = conv(x, "stage1.pw_conv2", "stage1.bn_pw2", relu=True)
    x = L.MaxPool2D((1, 2))(conv(x, "stage1.dw_conv3", "stage1.bn_dw3", 2, groups=128))
    x = conv(x, "stage1.pw_conv3", "stage1.bn_pw3", relu=True)
    x = L.Concatenate()([L.GlobalAveragePooling2D()(x), L.Flatten()(L.MaxPool2D((1, x.shape[2]))(x))])
    return K.Model(i, dense(dense(x, "classifier.0", activation="relu"), "classifier.3"))


def repvgg():
    """The three branches of each block (3 taps, 1 tap, identity, each with its BatchNorm) added up into one convolution, as RepVGG is meant to be used."""
    i = L.Input((1, 360, 2), batch_size=1)
    x = i
    for n in range(7):
        kernel = bias = 0
        for b in ("branch_3", "branch_1", "identity"):
            bn = f"layer{n}.{b}" + ("" if b == "identity" else ".1")
            if bn + ".weight" not in w:
                continue
            k = np.eye(x.shape[-1], dtype=np.float32)[None] if b == "identity" else w[f"layer{n}.{b}.0.weight"].transpose(2, 1, 0)
            s = w[bn + ".weight"] / np.sqrt(w[bn + ".running_var"] + 1e-5)
            kernel = kernel + np.pad(k * s, (((3 - len(k)) // 2,) * 2, (0, 0), (0, 0)))
            bias = bias + w[bn + ".bias"] - w[bn + ".running_mean"] * s
        layer = L.Conv2D(kernel.shape[2], (1, 3), activation="relu")
        x = layer(L.ZeroPadding2D(((0, 0), (1, 1)))(x))
        layer.set_weights([kernel[None], bias])
        if n in (1, 3, 5):
            x = L.MaxPool2D((1, 2))(x)
    x = L.Concatenate()([L.GlobalAveragePooling2D()(x), L.Flatten()(L.MaxPool2D((1, x.shape[2]))(x))])
    return K.Model(i, dense(x, "classifier.1"))


class Nearest(L.Layer):
    """F.interpolate(mode='nearest') to a given length. Twice as long: a plain resize; else (225 from 112): the same, then the end repeated or cut."""
    def __init__(self, size):
        super().__init__()
        self.size = size

    def call(self, x):
        n = x.shape[2]
        if self.size == 2 * n:
            return tf.compat.v1.image.resize_nearest_neighbor(x, [1, self.size])
        return tf.gather(x, (np.arange(self.size) * n // self.size).astype(np.int32), axis=2)


def rpeak():
    i = L.Input((1, 1800, 1), batch_size=1)
    x, size = i, []
    for n in range(1, 6):
        x = conv(x, f"enc{n}.conv", f"enc{n}.bn", relu=True)
        size.append(x.shape[2])
        x = L.MaxPool2D((1, 2))(x)
    x = conv(x, "bottle.conv", "bottle.bn", relu=True)
    for n in range(1, 6):
        x = conv(Nearest(size[5 - n])(x), f"dec{n}.conv", f"dec{n}.bn", relu=True)
    return K.Model(i, conv(x, "out_conv"))


def run(path, x):
    t = tf.lite.Interpreter(path, num_threads=1, experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    t.allocate_tensors()
    a, b = t.get_input_details()[0], t.get_output_details()[0]
    s, z = a["quantization"]
    x, out = np.clip(np.round(x / s) + z, -128, 127).astype(np.int8), []
    for v in x:
        t.set_tensor(a["index"], v[None])
        t.invoke()
        out.append(t.get_tensor(b["index"])[0])
    s, z = b["quantization"]
    return (np.array(out, np.float32) - z) * s


def scores(p, y):
    k = y < 3
    return "accuracy %.2f %%, " % (100 * (p[k] == y[k]).mean()) + ", ".join(
        "%s sensitivity %.1f %% precision %.1f %%" % (n, 100 * (p[y == c] == c).mean(), 100 * (y[k & (p == c)] == c).mean()) for c, n in enumerate("NSV"))


rng = np.random.default_rng(1)
if NAME == "unet":
    m = rpeak()
    x, c, ref = test["chunk"][:, None, :, None], cal["chunk"][:, None, :, None], test["unet"]
else:
    m = repvgg() if NAME == "cnn_repvgg" else classifier()
    x, c, ref = test["x"].transpose(0, 2, 1)[:, None], cal["x"].transpose(0, 2, 1)[:, None], test[NAME]
some = rng.permutation(len(x))[:64]
f = np.concatenate([m(x[j:j + 1]).numpy() for j in some]).reshape(len(some), -1)
print(NAME, "float: largest difference from PyTorch %.2g (values up to %.1f)" % (np.abs(f - ref[some]).max(), np.abs(ref[some]).max()))
conv_ = tf.lite.TFLiteConverter.from_keras_model(m)
conv_.optimizations = [tf.lite.Optimize.DEFAULT]
pick = rng.permutation(len(c))[:400]
if NAME != "unet":                                                               # every class, not only the common one
    pick = np.concatenate([rng.permutation(np.flatnonzero(cal["y"] == k))[:150] for k in range(4)])
conv_.representative_dataset = lambda: ([c[j:j + 1]] for j in pick)
conv_.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv_.inference_input_type = conv_.inference_output_type = tf.int8
os.makedirs(OUT, exist_ok=True)
path = f"{OUT}/ecg_{NAME}_int8.tflite"
open(path, "wb").write(conv_.convert())
q = run(path, x).reshape(len(x), -1)
print(path, os.path.getsize(path), "bytes")
np.save(f"{OUT}/ecg_{NAME}_answers.npy", q)
if NAME != "unet":
    y = test["y"]
    print("float", scores(ref.argmax(1), y))
    print("INT8 ", scores(q.argmax(1), y))
    print("same class as float: %.2f %% of %d beats" % (100 * (q.argmax(1) == ref.argmax(1)).mean(), len(y)))
else:
    for name, logits in (("float", ref), ("INT8 ", q)):
        hit = found = beats = 0
        for r in np.unique(test["chunk_record"]):
            p = 1 / (1 + np.exp(-logits[test["chunk_record"] == r]))
            full, count = np.zeros((len(p) - 1) * 720 + 1800), np.zeros((len(p) - 1) * 720 + 1800)
            for j, v in enumerate(p):
                full[j * 720:j * 720 + 1800] += v
                count[j * 720:j * 720 + 1800] += 1
            band, on = test[f"band_{r}"], np.flatnonzero(full / count > .5)
            peaks = []
            for g in np.split(on, np.flatnonzero(np.diff(on) > 1) + 1) if len(on) else []:
                a = max(0, g[len(g) // 2] - 18)
                s = band[a:min(len(band), g[len(g) // 2] + 19)]
                if not len(s):
                    continue
                d = np.diff(s)
                e = np.flatnonzero(d[:-1] * d[1:] <= 0) + 1
                v = a + (e[s[e].argmax()] if len(e) else s.argmax())
                if not peaks or v - peaks[-1] >= 72:
                    peaks.append(v)
            peaks, true = np.array(peaks), test[f"peaks_{r}"]
            near = np.abs(peaks[np.clip(np.searchsorted(peaks, true)[:, None] + [-1, 0], 0, len(peaks) - 1)] - true[:, None]).min(1)
            back = np.abs(true[np.clip(np.searchsorted(true, peaks)[:, None] + [-1, 0], 0, len(true) - 1)] - peaks[:, None]).min(1)
            hit, beats, found = hit + (near <= 54).sum(), beats + len(true), found + np.array([len(peaks), (back <= 54).sum()])
        print(name, "R peaks within 150 ms: sensitivity %.2f %%, precision %.2f %% (%d beats)" % (100 * hit / beats, 100 * found[1] / found[0], beats))
