#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""What the ECG classifier loses when its RR channel may only use beats up to now.   python ecg_causal.py model_int8.tflite test.npz   (TensorFlow)

The qtrobot project averages up to 31 intervals before and 30 after the beat; a live system does not have the later ones.
"""
import os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf
d = np.load(sys.argv[2])
x, y, rec = d["x"].copy(), d["y"], d["record"]


def reference(rr, a, b):
    v = np.sort(rr[max(0, a):b])
    return v[:-5].mean() if len(v) > 5 else v.mean()


def channel(after):
    out = np.zeros(len(x), np.float32)
    for r in np.unique(rec):
        p = d[f"peaks_{r}"]
        rr = np.diff(p).astype(float)
        i = [k for k in range(1, len(p)) if 180 <= p[k] <= len(d[f"band_{r}"]) - 180]
        out[rec == r] = [10 * (m - rr[k - 1]) / m if (m := reference(rr, k - 31, min(len(rr), k + after))) > 0 else 0 for k in i]
    return out


t = tf.lite.Interpreter(sys.argv[1], num_threads=1, experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
t.allocate_tensors()
a, b = t.get_input_details()[0], t.get_output_details()[0]
s, z = a["quantization"]
assert np.abs(channel(30) - x[:, 1, 0]).max() < 1e-4                  # the project's own channel
for name, after in (("RR of 30 later beats too (as now)", 30), ("RR up to this beat only", 0)):
    x[:, 1] = channel(after)[:, None]
    q, p = np.clip(np.round(x.transpose(0, 2, 1)[:, None] / s) + z, -128, 127).astype(np.int8), []
    for v in q:
        t.set_tensor(a["index"], v[None])
        t.invoke()
        p.append(int(t.get_tensor(b["index"]).argmax()))
    p, k = np.array(p), y < 3
    print("%-34s accuracy %.2f %%" % (name, 100 * (p[k] == y[k]).mean()),
          ", ".join("%s sensitivity %.1f precision %.1f" % (n, 100 * (p[y == c] == c).mean(), 100 * (y[k & (p == c)] == c).mean()) for c, n in enumerate("NSV")))
