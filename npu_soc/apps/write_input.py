#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""<model>.in from one row of an .npz array:   python write_input.py model.tflite file.npz key row [transpose]   (needs TensorFlow)"""
import os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf
model, file, key, row = sys.argv[1:5]
d = tf.lite.Interpreter(model).get_input_details()[0]
x = np.load(file)[key][int(row)]
if len(sys.argv) > 5:
    x = x.T
s, z = d["quantization"]
np.clip(np.round(x.reshape(d["shape"]) / s) + z, -128, 127).astype(np.int8).tofile(model[:-7] + ".in")
