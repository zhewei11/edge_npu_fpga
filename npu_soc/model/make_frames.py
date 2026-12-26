# SPDX-License-Identifier: Apache-2.0
"""Letterbox images to the 128x128 RGB888 frames the firmware takes: <out>/<name>.rgb"""
import pathlib, sys
import cv2
from blazeface import letterbox

out = pathlib.Path(sys.argv[1])
for f in map(pathlib.Path, sys.argv[2:]):
    (out / (f.stem + ".rgb")).write_bytes(letterbox(cv2.imread(str(f)))[0].tobytes())
