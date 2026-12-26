#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""A small MLP that answers like the hand project's thumb QP, as a fully INT8 .tflite file.

    python train_retarget.py <dir with the .npz of retarget_teacher.py> <out dir> [name:256,256,128] [epochs]

In (51): angle mapping q_ref (20), fingertip targets (15), thumb -> fingertip vectors (12) and their weights (4), all known before the QP runs.
A name that starts with "state" adds the previous answer (16): the QP starts from it as well. Those are tested in closed loop, on their own answers.
Out (16): how far the QP moves the joints away from q_ref; the 4 finger rolls are locked. The caller scales both (retarget_scale.npz).
Whole recordings are kept for the test. Needs TensorFlow.
"""
import glob, os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf
from tensorflow import keras as K
L = K.layers
DATA, OUT = sys.argv[1:3]
NAME, HIDDEN = (sys.argv[3] if len(sys.argv) > 3 else "mlp:128,128").split(":")
HIDDEN = [int(v) for v in HIDDEN.split(",")]
EPOCHS = int(sys.argv[4]) if len(sys.argv) > 4 else 40
TEST = ("20261118_173421", "20261223_180705", "20261223_204017", "20261224_131933", "20261224_190616", "20261217_144402")
VAL = ("20261202_125409", "20261119_211903", "20261207_170520")
STATE = NAME.startswith("state")
USED = [i for i in range(20) if i not in (4, 8, 12, 16)]


def features(d):
    n = len(d["q"])
    return np.concatenate([d["q_ref"], 10 * d["targets"].reshape(n, 15), 10 * d["rel"].reshape(n, 12), d["w"] / 40], 1).astype(np.float32)


def load(keep):
    d = [np.load(f) for f in sorted(glob.glob(DATA + "/*.npz")) if keep(f)]
    r = [np.concatenate(v) for v in zip(*((features(r), (r["q"] - r["q_ref"])[:, USED], r["J"][:, :, USED].astype(np.float32), r["q"][:, USED], r["reset"]) for r in d))]
    if STATE:
        before = np.where(r[4][:, None] > 0, 0, np.roll(r[3], 1, 0)).astype(np.float32)
        r[0] = np.concatenate([r[0], before], 1)
    return r


has = lambda f, names: any(n in f for n in names)
xt, yt, jt, _, _ = load(lambda f: not has(f, TEST + VAL))
xv, yv, jv, qv, rv = load(lambda f: has(f, VAL))
xs, ys, js, qs, rs = load(lambda f: has(f, TEST))
mean, std, ymean, ystd = xt.mean(0), np.maximum(xt.std(0), 1e-3), yt.mean(0), np.maximum(yt.std(0), .02)
norm = lambda x: np.clip((x - mean) / std, -5, 5).astype(np.float32)
print("frames: training %d, validation %d, test %d" % (len(xt), len(xv), len(xs)))
K.utils.set_random_seed(1)
i = L.Input((xt.shape[1],))
x = i
for h in HIDDEN:
    x = L.Dense(h, activation="relu")(x)
m = K.Model(i, L.Dense(len(USED))(x))
print("parameters", m.count_params())
opt = K.optimizers.Adam(K.optimizers.schedules.CosineDecay(3e-3, EPOCHS * (len(xt) // 512)))


@tf.function
def step(x, y, j):
    with tf.GradientTape() as t:
        noise = tf.random.normal(tf.shape(x), stddev=.02)
        if STATE:                                                                 # wrong previous answers must lead back to the right one
            wrong = tf.random.normal((tf.shape(x)[0], len(USED))) * tf.random.uniform((tf.shape(x)[0], 1), 0, 1) ** 2 * .3 / std[51:]
            noise += tf.concat([tf.zeros((tf.shape(x)[0], 51)), wrong], 1)
        e = m(x + noise) * ystd - y                                               # rad
        tips = 1000 * tf.einsum("bij,bj->bi", j, e)                               # mm at the 5 fingertips, first order
        rel = tips[:, 3:] - tf.tile(tips[:, :3], [1, 4])                          # thumb relative to each finger
        h = lambda v, d: tf.reduce_mean(tf.where(tf.abs(v) < d, v * v / (2 * d), tf.abs(v) - d / 2))
        loss = h(57.3 * e, 2.) + h(tips, 2.) + .5 * h(rel, 2.)
        if "pinch" in NAME:                                                       # the finger that is being pinched counts more
            loss += 4 * h(rel * tf.repeat((x * std + mean)[:, 47:51], 3, axis=1), 1.)
    opt.apply_gradients(zip(t.gradient(loss, m.trainable_variables), m.trainable_variables))
    return loss


y0 = yt
rng, best = np.random.default_rng(1), (1e9, None)
a, b, c = tf.constant(norm(xt)), tf.constant(yt.astype(np.float32)), tf.constant(jt)
ystd, ymean = ystd.astype(np.float32), 0 * ymean
for epoch in range(EPOCHS):
    order = rng.permutation(len(xt))
    for s in range(0, len(order) - 511, 512):
        k = order[s:s + 512]
        step(tf.gather(a, k), tf.gather(b, k), tf.gather(c, k))
    if epoch % 5 == 4 or epoch == EPOCHS - 1:
        e = m(norm(xv)).numpy() * ystd - yv
        v = np.abs(e).mean() * 57.3 + np.linalg.norm(1000 * np.einsum("bij,bj->bi", jv, e).reshape(-1, 5, 3), axis=2).mean()
        best = min(best, (v, [w.copy() for w in m.get_weights()]), key=lambda t: t[0])
m.set_weights(best[1])


def closed(answer, x, y, reset):
    """Answers when the previous answer is the network's own. x: features with the QP's previous answer, y: correction."""
    x, out, q = x.copy(), np.zeros(y.shape, np.float32), np.zeros(len(USED), np.float32)
    ref = x[:, USED]
    for k in range(len(x)):
        x[k, 51:] = 0 if reset[k] else q
        out[k] = answer(norm(x[k]))
        q = ref[k] + out[k]
    return out, x


def by_numpy(x):
    for k, b in weights[:-1]:
        x = np.maximum(x @ k + b, 0)
    return (x @ weights[-1][0] + weights[-1][1]) * ystd


def report(name, e, j):
    tips = np.linalg.norm(1000 * np.einsum("bij,bj->bi", j, e).reshape(-1, 5, 3), axis=2)
    print("%-22s joints mean %.2f p95 %.2f deg; fingertips mean %.1f p95 %.1f mm (thumb mean %.1f p95 %.1f)" % (
        name, *(57.3 * v for v in (np.abs(e).mean(), np.percentile(np.abs(e), 95))), tips.mean(), np.percentile(tips, 95), tips[:, 0].mean(), np.percentile(tips[:, 0], 95)))


report("test, no MLP (q_ref)", -ys, js)
report("validation, float", m(norm(xv)).numpy() * ystd - yv, jv)
report("test, float", m(norm(xs)).numpy() * ystd - ys, js)
if STATE:
    weights = [l.get_weights() for l in m.layers if l.get_weights()]
    report("test, float, closed", closed(by_numpy, xs, ys, rs)[0] - ys, js)
conv = tf.lite.TFLiteConverter.from_keras_model(K.Model(*(lambda n: (n, m(n)))(L.Input((xt.shape[1],), batch_size=1))))
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = lambda: ([norm(xt[k:k + 1])] for k in rng.permutation(len(xt))[:3000])
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = conv.inference_output_type = tf.int8
os.makedirs(OUT, exist_ok=True)
path = f"{OUT}/retarget_{NAME}_int8.tflite"
open(path, "wb").write(conv.convert())
t = tf.lite.Interpreter(path, experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
t.allocate_tensors()
p, o = t.get_input_details()[0], t.get_output_details()[0]


def int8(x):
    t.set_tensor(p["index"], np.clip(np.round(x / p["quantization"][0]) + p["quantization"][1], -128, 127).astype(np.int8)[None])
    t.invoke()
    return (t.get_tensor(o["index"])[0].astype(np.float32) - o["quantization"][1]) * o["quantization"][0] * ystd


if STATE:
    e, xs = closed(int8, xs, ys, rs)
else:
    e = np.array([int8(v) for v in norm(xs)])
report("test, INT8" + ", closed" * STATE, e - ys, js)
print(path, os.path.getsize(path), "bytes")
np.clip(np.round(norm(xs[len(xs) // 2]) / p["quantization"][0]) + p["quantization"][1], -128, 127).astype(np.int8).tofile(path[:-7] + ".in")
np.savez(f"{OUT}/retarget_{NAME}_scale.npz", mean=mean, std=std, out=ystd, used=USED)
np.savez(f"{OUT}/retarget_{NAME}_test.npz", correction=e, true=ys)
