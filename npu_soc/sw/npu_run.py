#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Send images to the board over the UART and print / draw the detected faces.

  build/npu_venv/bin/python npu_soc/sw/npu_run.py --port /dev/ttyUSB0 photo.jpg [--out faces.jpg]
"""
import argparse
import pathlib
import sys

import cv2
import serial

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "model"))
from blazeface import letterbox  # noqa: E402


def request(port, rgb):
    port.reset_input_buffer()
    port.write(b"I" + rgb.tobytes())
    faces = []
    while True:
        line = port.readline().decode("ascii", "replace").strip()
        if not line:
            raise SystemExit("no answer from the board (check port, baud rate, reset)")
        if line.startswith("TRAP"):
            raise SystemExit(line)
        if line.startswith("face "):
            f = line.split()
            faces.append(([int(v) / 10 for v in f[1:5]], int(f[6]) / 1000))
        if line.startswith("time "):
            timing = line
        if line.startswith("done "):
            return faces, timing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=1_000_000)
    ap.add_argument("--out", help="write the (last) annotated image here")
    a = ap.parse_args()
    with serial.Serial(a.port, a.baud, timeout=5) as port:
        for name in a.images:
            img = cv2.imread(name)
            if img is None:
                raise SystemExit(f"cannot read {name}")
            rgb, (s, px, py) = letterbox(img)
            faces, timing = request(port, rgb)
            print(f"{name}: {len(faces)} face(s); {timing}")
            for (x1, y1, x2, y2), score in faces:
                p = [round(x1 * s - px), round(y1 * s - py), round(x2 * s - px), round(y2 * s - py)]
                print(f"  {p} score {score:.3f}")
                cv2.rectangle(img, p[:2], p[2:], (0, 255, 0), 2)
            if a.out:
                cv2.imwrite(a.out, img)


if __name__ == "__main__":
    main()
