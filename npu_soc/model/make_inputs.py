# SPDX-License-Identifier: Apache-2.0
"""One raw input file per .tflite: a resized photo for image models, seeded noise for the others.
    make_inputs.py <photo> <model.tflite> ...      -> <model>.in (all input tensors, concatenated)
An input that is newer than its model is kept: make_arch.py writes its own for pretrained models."""
import os
import sys
import cv2
import numpy as np
from ai_edge_litert import schema_py_generated as S

DTYPE = {S.TensorType.FLOAT32: np.float32, S.TensorType.INT8: np.int8, S.TensorType.INT16: np.int16, S.TensorType.INT32: np.int32, S.TensorType.UINT8: np.uint8}
photo = cv2.imread(sys.argv[1])
for f in sys.argv[2:]:
    name = f.replace(".tflite", ".in")
    if os.path.exists(name) and os.path.getmtime(name) >= os.path.getmtime(f):
        continue
    g = S.ModelT.InitFromObj(S.Model.GetRootAs(open(f, "rb").read(), 0)).subgraphs[0]
    blob, rng = b"", np.random.default_rng(1)
    for i in g.inputs:
        s, t = g.tensors[i].shape, DTYPE[g.tensors[i].type]
        if len(s) == 4 and s[1] == s[2] and s[3] in (1, 3):
            im = cv2.resize(photo, (int(s[2]), int(s[1])), interpolation=cv2.INTER_AREA)
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if s[3] == 3 else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[..., None]
            x = (im.astype(int) - 128).astype(np.int8) if t == np.int8 else im.astype(t)
        elif np.issubdtype(t, np.integer):
            hi = 60 if t == np.int8 else 3000
            x = rng.integers(-hi, hi, s, dtype=t)
        else:
            x = rng.normal(0, 1, s).astype(t)
        blob += x.tobytes()
    open(name, "wb").write(blob)
