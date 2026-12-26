#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The LSTM R-peak detector of the qtrobot project (ybc/ecg2rr) as an INT8 .tflite file, and what INT8 costs in accuracy.

The project's own code cuts the windows and turns the probabilities into peaks (ybc/main.py, ecg2rr/detector.py); only the
network in the middle is replaced. MIT-BIH records are given as <dir>/<name> without extension; <work> takes one file per record.
  python -B ecg_lstm.py windows <.../qt_ai_assistant/ecg/src> <work> records...     needs wfdb, scipy
  python ecg_lstm.py convert <src> <work with the windows of the calibration records> <out.tflite>      TensorFlow and tf_keras 2.22
  python ecg_lstm.py predict <src> <work> <out.tflite> records...                   the same; float and INT8 answers
  python -B ecg_lstm.py peaks <src> <work> records...                               needs wfdb, scipy
"""
import glob, os, sys, types
import numpy as np

MODE, SRC, WORK = sys.argv[1:4]
REST = sys.argv[4:]


def detector(predict):
    """ecg2rr.detector.ECG_detector with our predict(windows) instead of the Keras model."""
    def module(name, **kw):
        m = sys.modules[name] = types.ModuleType(name)
        m.__dict__.update(kw)
        return m
    net = types.SimpleNamespace(predict=lambda x, verbose=0: predict(x))
    layers, models = module("tensorflow.keras.layers", LSTM=object), module("tensorflow.keras.models", load_model=lambda path: net)
    utils = types.SimpleNamespace(register_keras_serializable=lambda: lambda c: c)
    module("tensorflow", keras=module("tensorflow.keras", layers=layers, models=models, utils=utils))
    sys.path.insert(0, SRC + "/ybc")
    from ecg2rr import detector as d
    return d.ECG_detector(sampling_rate=360, model="none", stride=250, threshold=.05)


def signal_of(path):
    """As main.py: 1-40 Hz only to find the seconds that are flat or saturated; they are set to zero in the raw signal."""
    import wfdb
    from scipy import signal
    r = wfdb.rdrecord(path)
    x = r.p_signal[:, r.sig_name.index("MLII")]
    band = signal.filtfilt(signal.firwin(257, [1, 40], pass_zero=False, fs=360), 1, x)
    y = x.copy()
    for s in range(0, len(x), 360):
        if not .1 <= np.ptp(band[s:s + 360]) <= 3:
            y[s:s + 360] = 0
    return y


name = lambda path: os.path.basename(path)
if MODE == "windows":
    class Stop(Exception):
        pass

    def keep(x):
        flat = ~np.isfinite(x).all((1, 2))                                  # nothing in 4 s: the project's scaling divides 0 by 0
        np.savez(f"{WORK}/{name(path)}.npz", x=np.where(flat[:, None, None], 0, x).astype(np.float32), flat=flat)
        raise Stop
    for path in REST:
        try:
            detector(keep).find_peaks(signal_of(path))
        except Stop:
            pass
elif MODE == "convert":
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    import tensorflow as tf
    import tf_keras as K
    m = K.models.load_model(SRC + "/ybc/ecg2rr/lstm.h5", compile=False)
    i = K.Input((1000, 1), batch_size=1)
    rng = np.random.default_rng(1)
    some = []
    for f in sorted(glob.glob(WORK + "/*.npz")):
        d = np.load(f)
        some += [d["x"][j:j + 1] for j in rng.permutation(np.flatnonzero(~d["flat"]))[:20]]
    c = tf.lite.TFLiteConverter.from_keras_model(K.Model(i, m(i)))
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = lambda: ([x] for x in some)
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c.inference_input_type = c.inference_output_type = tf.int8
    open(REST[0], "wb").write(c.convert())
    t = tf.lite.Interpreter(REST[0])
    s, z = t.get_input_details()[0]["quantization"]
    np.clip(np.round(some[5] / s) + z, -128, 127).astype(np.int8).tofile(REST[0][:-7] + ".in")
    print(REST[0], os.path.getsize(REST[0]), "bytes, calibrated with", len(some), "windows")
elif MODE == "predict":
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    import tensorflow as tf
    import tf_keras as K
    tf.config.threading.set_intra_op_parallelism_threads(1), tf.config.threading.set_inter_op_parallelism_threads(1)
    m = K.models.load_model(SRC + "/ybc/ecg2rr/lstm.h5", compile=False)
    t = tf.lite.Interpreter(REST[0], num_threads=1, experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    t.allocate_tensors()
    a, b = t.get_input_details()[0], t.get_output_details()[0]
    for path in REST[1:]:
        x = np.load(f"{WORK}/{name(path)}.npz")["x"]
        s, z = a["quantization"]
        q, out = np.clip(np.round(x / s) + z, -128, 127).astype(np.int8), []
        for v in q:
            t.set_tensor(a["index"], v[None])
            t.invoke()
            out.append(t.get_tensor(b["index"])[0])
        s, z = b["quantization"]
        np.savez(f"{WORK}/{name(path)}.answers.npz", float=m.predict(x, batch_size=128, verbose=0), int8=(np.array(out, np.float32) - z) * s)
else:
    import wfdb
    from wfdb.io.annotation import ann_label_table  # noqa: F401  (fails early with a wfdb that is too old)
    total = {k: np.zeros(4, int) for k in ("float", "int8")}
    same = []
    for path in REST:
        ann = wfdb.rdann(path, "atr")
        true = ann.sample[np.isin(ann.symbol, list("NLRejAaJSVEF/fQ"))]
        answers, x = np.load(f"{WORK}/{name(path)}.answers.npz"), signal_of(path)
        found = {}
        for k in total:
            d = detector(lambda w: answers[k])
            p = d.remove_close(*d.find_peaks(x), threshold_ms=200)
            near = lambda u, v: np.abs(v[np.clip(np.searchsorted(v, u)[:, None] + [-1, 0], 0, len(v) - 1)] - u[:, None]).min(1)
            total[k] += [(near(true, p) <= 54).sum(), len(true), (near(p, true) <= 54).sum(), len(p)]
            found[k] = p
        same.append((near(found["float"], found["int8"]) <= 1).mean())
        print(name(path), {k: (v[0], v[1], v[2], v[3]) for k, v in total.items()}, "same peaks %.4f" % same[-1], flush=True)
    print("TOTAL", *(f"{k} {v[0]} {v[1]} {v[2]} {v[3]}" for k, v in total.items()))
